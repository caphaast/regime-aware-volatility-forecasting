"""Command line interface:  volreg {download|run|report|interpret|demo}."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import deep_update, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="volreg")
    ap.add_argument("command", choices=["download", "run", "report", "interpret", "all", "wrds-rv", "trades-rv", "robustness"])
    ap.add_argument("--config", default=None, help="YAML layered over configs/default.yaml")
    ap.add_argument("--out", default="results")
    ap.add_argument("--source", choices=["yfinance", "cache", "synthetic"], default=None)
    ap.add_argument("--assets", nargs="+", default=None)
    ap.add_argument("--horizons", nargs="+", type=int, default=None)
    ap.add_argument("--test-start", default=None)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--no-mcs", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="ignore cached per-model results")
    ap.add_argument("--rv-path", default=None, help="CSV (date,asset,rv) of intraday RV")
    ap.add_argument("--rv-start", default=None); ap.add_argument("--rv-end", default=None)
    ap.add_argument("--symbols", nargs="+", default=None)
    ap.add_argument("--trades", default=None, help="trades-rv: CSV/parquet with columns ts,price (Eastern time)")
    ap.add_argument("--asset", default=None, help="trades-rv: asset label for the output")
    ap.add_argument("--interp-model", default="gbm")
    ap.add_argument("--interp-cutoff", default="2015-01-01")
    a = ap.parse_args(argv)

    ov: dict = {}
    if a.source: ov = deep_update(ov, {"data": {"source": a.source}})
    if a.assets: ov = deep_update(ov, {"data": {"assets": a.assets}})
    if a.horizons: ov["horizons"] = a.horizons
    if a.test_start: ov = deep_update(ov, {"evaluation": {"test_start": a.test_start}})
    if a.n_jobs: ov["n_jobs"] = a.n_jobs
    cfg = load_config(a.config, ov)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.command == "wrds-rv":
        import pandas as pd
        from .wrds_rv import build_rv, connect
        w = cfg["wrds"]
        syms = a.symbols or [cfg["data"]["index_asset"]]
        cal = Path(cfg["data"]["raw_dir"]) / f"{syms[0]}.csv"
        start, end = a.rv_start or cfg["data"]["start"], a.rv_end or cfg["data"]["end"]
        if cal.exists():   # use the real trading calendar so holidays are not queried
            idx = pd.read_csv(cal, index_col=0, parse_dates=True).index
            dates = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
        else:
            dates = pd.bdate_range(start, end)
        build_rv(connect(w.get("username")), syms, dates, a.rv_path or w["out_csv"], w)
        return
    if a.command == "trades-rv":
        import pandas as pd
        from .intraday import daily_rv_from_trades, write_rv_csv
        if not (a.trades and a.asset):
            ap.error("trades-rv needs --trades and --asset")
        t = pd.read_parquet(a.trades) if a.trades.endswith(".parquet") else pd.read_csv(a.trades, parse_dates=["ts"])
        write_rv_csv(daily_rv_from_trades(t, cfg["wrds"]["freq_minutes"], cfg["wrds"]["min_bins"]), a.asset,
                     a.rv_path or cfg["wrds"]["out_csv"])
        return
    if a.command == "robustness":
        import yaml
        from .evaluation.robustness import run_robustness
        (out / "config_used.yaml").write_text(yaml.safe_dump(cfg))
        run_robustness(cfg, a.rv_path or cfg["robustness"]["rv_path"], out, assets=a.assets,
                       n_jobs=cfg.get("n_jobs"), with_mcs=not a.no_mcs)
        return
    if a.command == "download":
        from .data import download_all
        download_all(cfg)
        return
    if a.command in ("run", "all"):
        import yaml
        from .data import build_datasets
        from .pipeline import run_all
        (out / "config_used.yaml").write_text(yaml.safe_dump(cfg))
        ds = build_datasets(cfg)
        run_all(ds, cfg, out, resume=not a.no_resume)
    if a.command in ("report", "all"):
        from .evaluation.report import run_report
        run_report(out, cfg, with_mcs=not a.no_mcs)
    if a.command in ("interpret", "all"):
        from .data import build_datasets
        from .interpret import run_interpretation
        ds = build_datasets(cfg)
        asset = cfg["data"]["index_asset"] if cfg["data"]["index_asset"] in ds else next(iter(ds))
        run_interpretation(ds[asset], cfg, out, asset, a.interp_model, "full", a.interp_cutoff)


if __name__ == "__main__":
    main()
