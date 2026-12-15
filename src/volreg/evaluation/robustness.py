"""Robustness of the conclusions to the volatility estimator (Garman-Klass vs intraday RV).

Both targets are run through the identical pipeline on the SAME rows: the intersection of dates
where both proxies (and all features) exist. That gives both the same training window, test
origins and regime labels, so any difference in conclusions comes from the target. Absolute
losses are not comparable across targets (different noise levels, different scale); the
comparison is on benchmark-relative skill (R^2_OOS vs HAR of the same target), model rankings,
DM-test conclusions and MCS membership.
"""
from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .report import (add_losses, attach_regimes, dm_vs_bench, episode_table, load_predictions,
                     mcs_tables, run_report, skill_table)


def common_sample(ds_a: pd.DataFrame, ds_b: pd.DataFrame, min_rows: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Restrict both frames to their common dates. Reports what was lost."""
    idx = ds_a.index.intersection(ds_b.index)
    if len(idx) < min_rows:
        raise ValueError(f"only {len(idx)} common rows (< {min_rows})")
    a, b = ds_a.loc[idx], ds_b.loc[idx]
    # interior gaps: trading days of A missing from B between the common start and end
    span = ds_a.loc[idx[0]:idx[-1]].index
    info = {"start": idx[0], "end": idx[-1], "n_common": len(idx),
            "n_dropped_interior": int(len(span) - len(idx)),
            "n_dropped_total_a": int(len(ds_a) - len(idx)), "n_dropped_total_b": int(len(ds_b) - len(idx))}
    return a, b, info


def run_robustness(cfg: dict, rv_path: str, out_dir: str | Path, assets: list[str] | None = None,
                   n_jobs: int | None = None, with_mcs: bool = True) -> dict:
    """Matched-sample GK vs intraday-RV experiment. Writes out_dir/{gk,rv5}/... and out_dir/robustness/."""
    from ..data import build_datasets, load_rv_override
    from ..pipeline import run_all

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ov = load_rv_override(rv_path)
    if ov is None:
        raise ValueError("rv_path is required")
    avail = [a for a in ov.columns if ov[a].notna().any()]
    want = assets or cfg.get("robustness", {}).get("assets") or [cfg["data"]["index_asset"]]
    use = [a for a in want if a in avail]
    if not use:
        raise ValueError(f"no requested asset has intraday RV (file has {avail})")
    # SPY first: it is the priority asset
    use = sorted(use, key=lambda a: a != cfg["data"]["index_asset"])

    base = copy.deepcopy(cfg)
    base["data"]["assets"] = use
    mt = cfg.get("robustness", {}).get("min_train")
    if mt:   # matched samples start where the intraday data start, so the training window is shorter
        base["evaluation"]["min_train"] = int(mt)
    cfg_gk = copy.deepcopy(base); cfg_gk["data"]["rv_override_path"] = None
    cfg_rv = copy.deepcopy(base); cfg_rv["data"]["rv_override_path"] = rv_path
    ds_gk, ds_rv = build_datasets(cfg_gk), build_datasets(cfg_rv)

    info, g, r = {}, {}, {}
    for a in use:
        g[a], r[a], info[a] = common_sample(ds_gk[a], ds_rv[a], min_rows=base["evaluation"]["min_train"] + 250)
        print(f"[robustness] {a}: {info[a]['n_common']} common rows "
              f"{info[a]['start'].date()}..{info[a]['end'].date()} "
              f"(interior days lost: {info[a]['n_dropped_interior']})")
    pd.DataFrame(info).T.to_csv(out / "common_sample.csv")

    run_all(g, base, out / "gk", n_jobs=n_jobs)
    run_all(r, base, out / "rv5", n_jobs=n_jobs)
    t_gk = run_report(out / "gk", base, with_mcs=with_mcs)
    t_rv = run_report(out / "rv5", base, with_mcs=with_mcs)
    res = compare(out, base, with_mcs=with_mcs)
    return {"info": info, **res}


def _prep(d: Path) -> pd.DataFrame:
    return attach_regimes(add_losses(load_predictions(d)), d)


def compare(out_dir: str | Path, cfg: dict, with_mcs: bool = True) -> dict:
    out = Path(out_dir)
    rdir = out / "robustness"; rdir.mkdir(exist_ok=True, parents=True)
    pg, pr = _prep(out / "gk"), _prep(out / "rv5")
    ep = cfg["evaluation"]["episodes"]
    tabs: dict[str, pd.DataFrame] = {}

    def side(tg, tr, by):
        m = tg.merge(tr, on=by + ["key"], suffixes=("_gk", "_rv5"))
        m["d_r2_mse"] = m["r2_oos_mse_rv5"] - m["r2_oos_mse_gk"]
        return m[by + ["key", "n_gk", "r2_oos_mse_gk", "r2_oos_mse_rv5", "d_r2_mse",
                       "r2_oos_qlike_gk", "r2_oos_qlike_rv5"]]

    tabs["overall"] = side(skill_table(pg, ["horizon"]), skill_table(pr, ["horizon"]), ["horizon"])
    tabs["by_regime"] = side(skill_table(pg.dropna(subset=["regime"]), ["horizon", "regime"]),
                             skill_table(pr.dropna(subset=["regime"]), ["horizon", "regime"]), ["horizon", "regime"])
    eg, er = episode_table(pg, ep), episode_table(pr, ep)
    if len(eg) and len(er):
        tabs["by_episode"] = side(eg, er, ["horizon", "episode"])

    # agreement statistics
    rows = []
    def agree(df, grp):
        for k, g in df.groupby(grp):
            g = g[g["key"] != "har|har"]
            if len(g) < 3:
                continue
            rho = spearmanr(g["r2_oos_mse_gk"], g["r2_oos_mse_rv5"]).statistic
            sign = np.mean(np.sign(g["r2_oos_mse_gk"]) == np.sign(g["r2_oos_mse_rv5"]))
            best_gk, best_rv = g.loc[g["r2_oos_mse_gk"].idxmax(), "key"], g.loc[g["r2_oos_mse_rv5"].idxmax(), "key"]
            rows.append({"slice": str(k), "n_models": len(g), "spearman_rank": rho, "sign_agreement": sign,
                         "best_gk": best_gk, "best_rv5": best_rv,
                         "mean_abs_diff_r2": float(np.mean(np.abs(g["d_r2_mse"])))})
    agree(tabs["overall"], "horizon")
    agree(tabs["by_regime"], ["horizon", "regime"])
    if "by_episode" in tabs:
        agree(tabs["by_episode"], ["horizon", "episode"])
    tabs["agreement"] = pd.DataFrame(rows)

    # DM conclusions (5% level, MSE of log variance, vs each target's own HAR)
    dg, dr = dm_vs_bench(pg), dm_vs_bench(pr)
    dm = dg.merge(dr, on=["asset", "horizon", "key"], suffixes=("_gk", "_rv5"))
    def cls(stat, p):
        return np.where(p < 0.05, np.where(stat < 0, "better", "worse"), "ns")
    dm["verdict_gk"] = cls(dm["stat_gk"].to_numpy(), dm["p_value_gk"].to_numpy())
    dm["verdict_rv5"] = cls(dm["stat_rv5"].to_numpy(), dm["p_value_rv5"].to_numpy())
    tabs["dm_agreement"] = dm[["asset", "horizon", "key", "stat_gk", "p_value_gk", "stat_rv5", "p_value_rv5",
                               "verdict_gk", "verdict_rv5"]]
    tabs["dm_confusion"] = (dm.groupby(["horizon", "verdict_gk", "verdict_rv5"]).size().rename("n").reset_index())

    if with_mcs:
        primary = cfg["data"]["index_asset"] if cfg["data"]["index_asset"] in set(pg.asset) else pg.asset.iloc[0]
        mg = mcs_tables(pg, primary, cfg["evaluation"]["mcs_alpha"], cfg["evaluation"]["mcs_boot"])
        mr = mcs_tables(pr, primary, cfg["evaluation"]["mcs_alpha"], cfg["evaluation"]["mcs_boot"])
        jac = []
        for (loss, h), a in mg.groupby(["loss", "horizon"]):
            b = mr[(mr["loss"] == loss) & (mr["horizon"] == h)]
            sa, sb = set(a[a.in_mcs]["key"]), set(b[b.in_mcs]["key"])
            jac.append({"asset": primary, "loss": loss, "horizon": h, "n_gk": len(sa), "n_rv5": len(sb),
                        "jaccard": len(sa & sb) / max(1, len(sa | sb)),
                        "only_gk": ", ".join(sorted(sa - sb)), "only_rv5": ", ".join(sorted(sb - sa))})
        tabs["mcs_overlap"] = pd.DataFrame(jac)

    for k, t in tabs.items():
        t.to_csv(rdir / f"{k}.csv", index=False)
    _scatter(tabs, rdir)
    _summary(tabs, cfg, rdir)
    return tabs


def _scatter(tabs, rdir: Path):
    hs = sorted(tabs["overall"]["horizon"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4.4 * len(hs), 4.2))
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, hs):
        t = tabs["by_regime"][tabs["by_regime"].horizon == h] if "by_regime" in tabs else None
        o = tabs["overall"][tabs["overall"].horizon == h]
        ax.scatter(o["r2_oos_mse_gk"], o["r2_oos_mse_rv5"], s=18, label="overall")
        if t is not None:
            hi = t[t.regime == "high"]
            ax.scatter(hi["r2_oos_mse_gk"], hi["r2_oos_mse_rv5"], s=18, marker="x", label="high-vol regime")
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, "k--", lw=0.8); ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
        ax.set_xlabel("R² vs HAR, Garman-Klass target"); ax.set_ylabel("R² vs HAR, intraday-RV target")
        ax.set_title(f"h={h}d"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(rdir / "r2_gk_vs_rv5.png", dpi=140); plt.close()


def _summary(tabs, cfg, rdir: Path):
    L = ["# Robustness: Garman-Klass vs intraday RV target", "",
         "Both targets evaluated on the same dates, training window and regimes. Skill is R² vs the HAR "
         "model of the SAME target. Spearman = agreement of the model ranking; sign agreement = share of "
         "models whose better/worse-than-HAR verdict matches.", ""]
    a = tabs["agreement"]
    L += ["## Agreement", a.to_markdown(index=False, floatfmt=".3f"), ""]
    if "dm_confusion" in tabs:
        L += ["## DM verdicts (5%, vs HAR): GK (rows) vs RV5 (cols) counts", tabs["dm_confusion"].to_markdown(index=False), ""]
    if "mcs_overlap" in tabs:
        L += ["## MCS overlap", tabs["mcs_overlap"].to_markdown(index=False, floatfmt=".3f"), ""]
    (rdir / "robustness_summary.md").write_text("\n".join(L))
