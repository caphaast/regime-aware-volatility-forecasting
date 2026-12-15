"""Data acquisition (Yahoo Finance + FRED), local caching, and dataset assembly."""
from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .synthetic import make_synthetic_market

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


# ----------------------------------------------------------------------------- download
def _fix_yf(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def download_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    df = _fix_yf(df)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df[["Open", "High", "Low", "Close", "Volume"]]


def download_fred(series_id: str) -> pd.Series:
    import requests

    r = requests.get(FRED_URL.format(sid=series_id), timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    date_col = df.columns[0]  # 'DATE' (old) or 'observation_date' (new)
    s = pd.to_numeric(df[series_id], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s.name = series_id
    return s.dropna()


def download_all(cfg: dict, force: bool = False) -> None:
    d = cfg["data"]
    raw = Path(d["raw_dir"]); raw.mkdir(parents=True, exist_ok=True)
    for asset in d["assets"]:
        p = raw / f"{asset}.csv"
        if p.exists() and not force:
            continue
        print(f"downloading {asset} ...")
        download_yahoo(asset, d["start"], d["end"]).to_csv(p)
    p = raw / "VIX.csv"
    if force or not p.exists():
        print("downloading VIX ...")
        download_yahoo(d["vix_ticker"], d["start"], d["end"])[["Close"]].to_csv(p)
    for name, sid in d["fred"].items():
        p = raw / f"FRED_{sid}.csv"
        if force or not p.exists():
            print(f"downloading FRED {sid} ...")
            download_fred(sid).rename(name).to_csv(p)


# ----------------------------------------------------------------------------- loading
def _read_series_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, index_col=0, parse_dates=True)


def load_cached(cfg: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    d = cfg["data"]; raw = Path(d["raw_dir"])
    assets = {}
    for a in d["assets"]:
        p = raw / f"{a}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run `volreg download` first")
        assets[a] = _read_series_csv(p)
    mk = pd.DataFrame()
    mk["vix"] = _read_series_csv(raw / "VIX.csv")["Close"]
    names = {"dgs10": "dgs10", "term_spread": "term_spread", "credit_spread": "credit_spread"}
    for name, sid in d["fred"].items():
        p = raw / f"FRED_{sid}.csv"
        if p.exists():
            mk = mk.join(_read_series_csv(p).iloc[:, 0].rename(names[name]), how="outer")
        else:
            warnings.warn(f"{p} missing: macro feature {name} will be NaN and rows dropped")
    return assets, mk


def load_fomc(path: str | None) -> list[pd.Timestamp] | None:
    if not path or not Path(path).exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "date" not in df:
        return None
    return list(pd.to_datetime(df["date"]))


def load_rv_override(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    return df.pivot(index="date", columns="asset", values="rv")


def build_datasets(cfg: dict) -> dict[str, pd.DataFrame]:
    """Return {asset: modelling frame} according to cfg['data']['source']."""
    d, f = cfg["data"], cfg["features"]
    if d["source"] == "synthetic":
        assets, market = make_synthetic_market(d["start"], d["end"], d["assets"], seed=cfg.get("seed", 0))
        fomc = None
    else:
        assets, market = load_cached(cfg)
        fomc = load_fomc(d.get("fomc_path"))
    override = load_rv_override(d.get("rv_override_path"))
    out = {}
    for a, ohlcv in assets.items():
        ov = override[a].dropna() if override is not None and a in override else None
        out[a] = build_features(
            ohlcv, market, fomc_dates=fomc, n_return_lags=f["n_return_lags"],
            volume_detrend_window=f["volume_detrend_window"], macro_lag=f["macro_lag"],
            rv_estimator=f["rv_estimator"], rv_override=ov)
    return out
