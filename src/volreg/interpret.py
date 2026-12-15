"""Interpretation: permutation importance and partial dependence for a fitted model.

The model is fit once on data before `cutoff` (respecting the h-day target gap) with the usual
gapped walk-forward tuning; importance and PDP are computed on out-of-sample rows after it.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import feature_columns
from .models.base import TunedEstimator
from .models.registry import build_specs
from .regimes import assign_regimes


def permutation_importance(model, X: np.ndarray, y: np.ndarray, cols: list[str], n_repeats: int = 10,
                           seed: int = 0) -> pd.DataFrame:
    """Increase in MSE when one column is shuffled (breaks its link to the target)."""
    rng = np.random.default_rng(seed)
    base = np.mean((y - model.predict(X)) ** 2)
    rows = []
    for j, c in enumerate(cols):
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            inc.append(np.mean((y - model.predict(Xp)) ** 2) - base)
        rows.append({"feature": c, "importance": np.mean(inc), "std": np.std(inc)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def partial_dependence(model, X: np.ndarray, j: int, grid_points: int = 25) -> pd.DataFrame:
    """1-D partial dependence over the 5th-95th percentile range of feature j."""
    grid = np.quantile(X[:, j], np.linspace(0.05, 0.95, grid_points))
    vals = []
    for v in grid:
        Xv = X.copy(); Xv[:, j] = v
        vals.append(model.predict(Xv).mean())
    return pd.DataFrame({"value": grid, "pd": vals})


def run_interpretation(ds: pd.DataFrame, cfg: dict, out_dir: str | Path, asset: str,
                       model_name: str = "gbm", fset: str = "full", cutoff: str = "2015-01-01",
                       end: str | None = None) -> dict:
    out = Path(out_dir) / "interpretation"; out.mkdir(parents=True, exist_ok=True)
    ev = cfg["evaluation"]
    spec = next(s for s in build_specs({**cfg, "models": {**cfg["models"], "ml": [model_name],
                                                            "ml_feature_sets": [fset],
                                                            "ablation_models": [], "baselines": []}}))
    cols = feature_columns(fset, ds.columns)
    X = ds[cols].to_numpy(float)
    reg = assign_regimes(ds["vix"], ev["regime_window"], ev["regime_min_periods"], tuple(ev["regime_quantiles"]))
    res = {}
    for h in cfg["horizons"]:
        y = ds[f"y_h{h}"].to_numpy(float)
        c0 = int(np.searchsorted(ds.index, pd.Timestamp(cutoff)))
        tr = np.arange(0, c0 - h + 1)
        test = np.arange(c0, len(ds) if end is None else int(np.searchsorted(ds.index, pd.Timestamp(end))))
        test = test[~np.isnan(y[test])]
        est = TunedEstimator(spec.base, spec.grid, h=h, n_folds=ev["inner_folds"],
                             val_size=ev["inner_val_size"]).fit(X[tr], y[tr])
        for label, mask in {"all": np.ones(len(test), bool), "high_vol": (reg.iloc[test] == "high").to_numpy()}.items():
            if mask.sum() < 30:
                continue
            imp = permutation_importance(est, X[test][mask], y[test][mask], cols)
            imp.to_csv(out / f"{asset}_{model_name}_{fset}_h{h}_perm_{label}.csv", index=False)
            res[(h, label)] = imp
        for c in [c for c in ("log_vix", "log_rv_d", "log_rv_m", "ret_l0", "credit_spread") if c in cols]:
            j = cols.index(c)
            partial_dependence(est, X[test], j).to_csv(out / f"{asset}_{model_name}_{fset}_h{h}_pdp_{c}.csv", index=False)
        _plot(out, asset, model_name, fset, h, cols, res, est, X[test])
    return res


def _plot(out, asset, model_name, fset, h, cols, res, est, Xt):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for lab, ax in zip(("all", "high_vol"), axes[:2]):
        if (h, lab) in res:
            t = res[(h, lab)].head(10)[::-1]
            ax.barh(t["feature"], t["importance"]); ax.set_title(f"perm. importance ({lab}), h={h}")
    for c, st in (("log_vix", "-"), ("log_rv_d", "--")):
        if c in cols:
            d = partial_dependence(est, Xt, cols.index(c))
            axes[2].plot((d["value"] - d["value"].mean()) / (d["value"].std() + 1e-12), d["pd"], st, label=c)
    axes[2].set_title("partial dependence (x standardised)"); axes[2].legend()
    plt.tight_layout(); plt.savefig(out / f"{asset}_{model_name}_{fset}_h{h}.png", dpi=140); plt.close()
