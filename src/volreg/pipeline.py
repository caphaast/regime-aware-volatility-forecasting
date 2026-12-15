"""Walk-forward forecasting engine: one code path for every model, asset and horizon."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .features import feature_columns
from .models.base import TunedEstimator, predict_range
from .models.garch import garch_variance_forecasts
from .models.registry import ModelSpec, build_specs
from .regimes import assign_regimes
from .splits import refit_groups, train_positions


def _frame(asset, h, spec, dates, y, yhat, var_hat):
    return pd.DataFrame({"asset": asset, "horizon": h, "model": spec.name, "fset": spec.fset,
                         "key": spec.key, "date": dates, "y": y, "yhat": yhat, "var_hat": var_hat})


def run_log_model(asset: str, ds: pd.DataFrame, h: int, spec: ModelSpec, cfg: dict,
                  groups: list[np.ndarray]) -> pd.DataFrame:
    ev = cfg["evaluation"]
    cols = feature_columns(spec.fset, ds.columns)
    X = ds[cols].to_numpy(float)
    y = ds[f"y_h{h}"].to_numpy(float)
    est = (TunedEstimator(spec.base, spec.grid, h=h, n_folds=ev["inner_folds"],
                          val_size=ev["inner_val_size"]) if spec.tuned else spec.base)
    parts = []
    for k, g in enumerate(groups):
        valid = g[~np.isnan(y[g])]
        if len(valid) == 0:
            continue
        tr = train_positions(int(g[0]), h)
        if len(tr) < ev["min_train"]:
            raise ValueError(f"{asset}: only {len(tr)} training rows at first refit (min {ev['min_train']})")
        if spec.tuned:
            est.fit(X[tr], y[tr], retune=(k % ev["tune_every"] == 0))
        else:
            est.fit(X[tr], y[tr])
        p = predict_range(est, X, int(valid[0]), int(valid[-1]) + 1)
        p = p[np.isin(np.arange(valid[0], valid[-1] + 1), valid)]
        bias = est.log_bias_ if ev["bias_correction"] else 0.0
        parts.append(_frame(asset, h, spec, ds.index[valid], y[valid], p, np.exp(p + bias)))
    return pd.concat(parts, ignore_index=True)


def run_garch(asset: str, ds: pd.DataFrame, spec: ModelSpec, cfg: dict, groups, horizons) -> list[pd.DataFrame]:
    fc = garch_variance_forecasts(ds["ret"].to_numpy(), groups, spec.name, horizons,
                                  rv=ds["rv"].to_numpy(), rescale=cfg["evaluation"]["garch_rescale"])
    out = []
    for j, h in enumerate(horizons):
        y = ds[f"y_h{h}"].to_numpy(float)
        pos = np.concatenate(groups)
        pos = pos[~np.isnan(y[pos]) & ~np.isnan(fc[pos, j])]
        v = fc[pos, j]
        out.append(_frame(asset, h, spec, ds.index[pos], y[pos], np.log(v), v))
    return out


def config_hash(cfg: dict) -> str:
    """Hash of everything that changes a model's forecasts (not which models are selected)."""
    c = json.loads(json.dumps(cfg, default=str))
    c.pop("n_jobs", None)
    for k in ("baselines", "ml", "ml_feature_sets", "ablation_models", "ablation_ladder"):
        c["models"].pop(k, None)
    c["evaluation"].pop("mcs_boot", None); c["evaluation"].pop("mcs_alpha", None)
    c["evaluation"].pop("episodes", None)
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]


def run_asset(asset: str, ds: pd.DataFrame, cfg: dict, specs: list[ModelSpec] | None = None,
              verbose: bool = True, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Forecast every spec for one asset. With `cache_dir`, finished models are saved and
    re-used on the next call, so interrupted runs resume where they stopped."""
    specs = specs or build_specs(cfg)
    cdir = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / config_hash(cfg) / asset
        cdir.mkdir(parents=True, exist_ok=True)
    horizons = cfg["horizons"]
    groups = refit_groups(ds.index, cfg["evaluation"]["test_start"])
    if not groups:
        raise ValueError(f"{asset}: no test origins after {cfg['evaluation']['test_start']}")
    out = []
    t0 = time.time()
    for spec in specs:
        f = cdir / (spec.key.replace("|", "__") + "__h" + "_".join(map(str, horizons)) + ".parquet") if cdir else None
        if f is not None and f.exists():
            out.append(pd.read_parquet(f))
            if verbose:
                print(f"[{asset}] {spec.key:<28s} cached", flush=True)
            continue
        if spec.kind == "garch":
            parts = run_garch(asset, ds, spec, cfg, groups, horizons)
        else:
            parts = [run_log_model(asset, ds, h, spec, cfg, groups) for h in horizons]
        res = pd.concat(parts, ignore_index=True)
        if f is not None:
            res.to_parquet(f)
        out.append(res)
        if verbose:
            print(f"[{asset}] {spec.key:<28s} done  ({time.time() - t0:6.0f}s)", flush=True)
    return pd.concat(out, ignore_index=True)


def run_all(datasets: dict[str, pd.DataFrame], cfg: dict, out_dir: str | Path,
            n_jobs: int | None = None, resume: bool = True) -> pd.DataFrame:
    """Run every asset (in parallel), saving per-asset predictions and the regime labels."""
    out_dir = Path(out_dir); (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    specs = build_specs(cfg)
    n_jobs = n_jobs or cfg.get("n_jobs", 1)

    def _one(a, ds):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = run_asset(a, ds, cfg, specs, cache_dir=out_dir / "cache" if resume else None)
        pred.to_parquet(out_dir / "predictions" / f"{a}.parquet")
        return pred

    preds = Parallel(n_jobs=n_jobs)(delayed(_one)(a, ds) for a, ds in datasets.items())

    ev = cfg["evaluation"]
    ref = datasets[cfg["data"]["index_asset"]] if cfg["data"]["index_asset"] in datasets else next(iter(datasets.values()))
    reg = assign_regimes(ref["vix"], ev["regime_window"], ev["regime_min_periods"], tuple(ev["regime_quantiles"]))
    pd.DataFrame({"vix": ref["vix"], "regime": reg}).to_csv(out_dir / "regimes.csv")
    for a, ds in datasets.items():
        ds[["rv", "ret", "vix"]].to_parquet(out_dir / f"proxy_{a}.parquet")
    return pd.concat(preds, ignore_index=True)
