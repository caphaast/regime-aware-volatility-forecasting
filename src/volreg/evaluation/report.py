"""Turn saved predictions into the tables and figures for the write-up."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dm import dm_test
from .mcs import model_confidence_set
from .metrics import qlike

BENCH = "har|har"
REGIME_ORDER = ["low", "medium", "high"]


# ----------------------------------------------------------------------------- loading
def load_predictions(results_dir: str | Path) -> pd.DataFrame:
    files = sorted((Path(results_dir) / "predictions").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no predictions in {results_dir}/predictions")
    pred = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"])
    return pred


def add_losses(pred: pd.DataFrame, bench: str = BENCH) -> pd.DataFrame:
    p = pred.copy()
    p["mse"] = (p["y"] - p["yhat"]) ** 2
    p["qlike"] = qlike(p["var_hat"], np.exp(p["y"]))
    b = (p[p["key"] == bench][["asset", "horizon", "date", "mse", "qlike"]]
         .rename(columns={"mse": "bench_mse", "qlike": "bench_qlike"}))
    if b.empty:
        raise ValueError(f"benchmark {bench!r} not found in predictions")
    return p.merge(b, on=["asset", "horizon", "date"], how="inner")


def attach_regimes(p: pd.DataFrame, results_dir: str | Path) -> pd.DataFrame:
    reg = pd.read_csv(Path(results_dir) / "regimes.csv", index_col=0, parse_dates=True)["regime"]
    return p.merge(reg.rename("regime").reset_index().rename(columns={reg.index.name or "index": "date"}),
                   on="date", how="left")


# ----------------------------------------------------------------------------- tables
def skill_table(p: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = p.groupby(by + ["key"], observed=True)
    t = g.agg(n=("mse", "size"), mse=("mse", "mean"), qlike=("qlike", "mean"),
              s_mse=("mse", "sum"), s_bmse=("bench_mse", "sum"),
              s_q=("qlike", "sum"), s_bq=("bench_qlike", "sum")).reset_index()
    t["r2_oos_mse"] = 1 - t["s_mse"] / t["s_bmse"]
    t["r2_oos_qlike"] = 1 - t["s_q"] / t["s_bq"]
    return t.drop(columns=["s_mse", "s_bmse", "s_q", "s_bq"])


def episode_table(p: pd.DataFrame, episodes: dict[str, list[str]]) -> pd.DataFrame:
    parts = []
    for name, (a, b) in episodes.items():
        m = (p["date"] >= pd.Timestamp(a)) & (p["date"] <= pd.Timestamp(b))
        if m.any():
            parts.append(skill_table(p[m].assign(episode=name), ["horizon", "episode"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def dm_vs_bench(p: pd.DataFrame, loss: str = "mse") -> pd.DataFrame:
    rows = []
    for (a, h, k), g in p.groupby(["asset", "horizon", "key"]):
        if k == BENCH:
            continue
        g = g.sort_values("date")
        r = dm_test(g[loss].to_numpy(), g[f"bench_{loss}"].to_numpy(), h=int(h))
        rows.append({"asset": a, "horizon": h, "key": k, "loss": loss, **r})
    return pd.DataFrame(rows)


def mcs_tables(p: pd.DataFrame, asset: str, alpha: float, n_boot: int) -> pd.DataFrame:
    rows = []
    for loss in ("mse", "qlike"):
        for h, g in p[p.asset == asset].groupby("horizon"):
            w = g.pivot(index="date", columns="key", values=loss).dropna().sort_index()
            res = model_confidence_set(w, alpha=alpha, n_boot=n_boot, block=max(10, int(h)))
            res = res.reset_index().rename(columns={"index": "key"})
            res.insert(0, "horizon", h); res.insert(0, "loss", loss); res.insert(0, "asset", asset)
            rows.append(res)
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- figures
def _bars(table: pd.DataFrame, x: str, order: list[str], keys: list[str], title: str, path: Path,
          value="r2_oos_mse"):
    piv = table[table["key"].isin(keys)].pivot(index="key", columns=x, values=value)
    piv = piv.reindex(columns=[c for c in order if c in piv.columns]).reindex([k for k in keys if k in piv.index])
    ax = piv.plot.bar(figsize=(9, 4.5), width=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("OOS R² vs HAR (log-variance MSE)")
    ax.set_title(title)
    ax.set_xlabel("")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def make_figures(p: pd.DataFrame, tables: dict, cfg: dict, out: Path, primary: str) -> None:
    fig = out / "figures"; fig.mkdir(exist_ok=True, parents=True)
    ml_full = [k for k in tables["overall"]["key"].unique()
               if k.endswith("|full") or k in ("har_x|har_x", "garch|returns", "gjr_garch|returns")]
    for h in cfg["horizons"]:
        t = tables["by_regime"][tables["by_regime"].horizon == h]
        if len(t):
            _bars(t, "regime", REGIME_ORDER, ml_full, f"OOS R² vs HAR by volatility regime (h={h}d)",
                  fig / f"r2_by_regime_h{h}.png")
        e = tables["by_episode"]
        e = e[e.horizon == h] if len(e) else e
        if len(e):
            _bars(e, "episode", list(cfg["evaluation"]["episodes"]), ml_full,
                  f"OOS R² vs HAR by episode (h={h}d)", fig / f"r2_by_episode_h{h}.png")
    # ablation ladder
    ladder = cfg["models"]["ablation_ladder"]
    abl = tables["overall"]
    fig_, axes = plt.subplots(1, len(cfg["horizons"]), figsize=(4.6 * len(cfg["horizons"]), 4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, cfg["horizons"]):
        for m in cfg["models"].get("ablation_models", []):
            v = [abl[(abl.horizon == h) & (abl.key == f"{m}|{fs}")]["r2_oos_mse"].mean() for fs in ladder]
            ax.plot(range(len(ladder)), v, marker="o", label=m)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ladder))); ax.set_xticklabels(ladder, rotation=30, ha="right")
        ax.set_title(f"h={h}d")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    axes[0].set_ylabel("OOS R² vs HAR")
    fig_.suptitle("Feature-group ablation (HAR → full)")
    plt.tight_layout(); plt.savefig(fig / "ablation_ladder.png", dpi=140); plt.close()
    # cumulative loss difference vs HAR on the primary asset, best full-feature ML model per horizon
    ml_keys = [k for k in ml_full if k.endswith("|full")]
    fig_, axes = plt.subplots(len(cfg["horizons"]), 1, figsize=(9, 3 * len(cfg["horizons"])), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, cfg["horizons"]):
        g = p[(p.asset == primary) & (p.horizon == h) & (p.key.isin(ml_keys))]
        if g.empty:
            continue
        best = g.groupby("key")["mse"].mean().idxmin()
        s = g[g.key == best].sort_values("date")
        ax.plot(s["date"], (s["bench_mse"] - s["mse"]).cumsum(), label=f"{best} vs HAR")
        for a, (x0, x1) in cfg["evaluation"]["episodes"].items():
            ax.axvspan(pd.Timestamp(x0), pd.Timestamp(x1), alpha=0.12, color="red")
        ax.axhline(0, color="k", lw=0.8); ax.set_ylabel(f"h={h}"); ax.legend(loc="upper left")
    axes[0].set_title(f"{primary}: cumulative squared-error reduction vs HAR (up = ML better)")
    plt.tight_layout(); plt.savefig(fig / "cumulative_gain_vs_har.png", dpi=140); plt.close()


# ----------------------------------------------------------------------------- driver
def run_report(results_dir: str | Path, cfg: dict, with_mcs: bool = True) -> dict:
    out = Path(results_dir); (out / "tables").mkdir(exist_ok=True, parents=True)
    p = attach_regimes(add_losses(load_predictions(out)), out)
    primary = cfg["data"]["index_asset"] if cfg["data"]["index_asset"] in set(p.asset) else p.asset.iloc[0]
    tables = {
        "overall": skill_table(p, ["horizon"]),
        "overall_by_asset": skill_table(p, ["asset", "horizon"]),
        "by_regime": skill_table(p.dropna(subset=["regime"]), ["horizon", "regime"]),
        "by_episode": episode_table(p, cfg["evaluation"]["episodes"]),
        "dm_mse": dm_vs_bench(p, "mse"),
        "dm_qlike": dm_vs_bench(p, "qlike"),
    }
    if with_mcs:
        tables["mcs"] = mcs_tables(p, primary, cfg["evaluation"]["mcs_alpha"], cfg["evaluation"]["mcs_boot"])
    for name, t in tables.items():
        t.to_csv(out / "tables" / f"{name}.csv", index=False)
    make_figures(p, tables, cfg, out, primary)
    _write_summary(tables, cfg, out, primary)
    return tables


def _fmt(t: pd.DataFrame) -> str:
    return t.to_markdown(index=False, floatfmt=".4f")


def _write_summary(tables: dict, cfg: dict, out: Path, primary: str) -> None:
    L = ["# Results summary", "",
         "Skill = OOS R² against HAR (>0 means better than HAR). Pooled across assets unless stated.", ""]
    for h in cfg["horizons"]:
        o = tables["overall"]; o = o[o.horizon == h].sort_values("mse")
        L += [f"## Horizon {h}d: overall", _fmt(o[["key", "n", "mse", "qlike", "r2_oos_mse", "r2_oos_qlike"]]), ""]
        r = tables["by_regime"]; r = r[r.horizon == h]
        piv = r.pivot(index="key", columns="regime", values="r2_oos_mse")
        piv = piv.reindex(columns=[c for c in REGIME_ORDER if c in piv.columns]).reset_index()
        L += [f"### Horizon {h}d: R² vs HAR by regime", _fmt(piv), ""]
        if "mcs" in tables:
            m = tables["mcs"]; m = m[(m.horizon == h) & m.in_mcs]
            for loss in ("mse", "qlike"):
                keys = ", ".join(m[m["loss"] == loss]["key"])
                L += [f"MCS ({primary}, {loss}, alpha={cfg['evaluation']['mcs_alpha']}): {keys}", ""]
    (out / "summary.md").write_text("\n".join(L))
