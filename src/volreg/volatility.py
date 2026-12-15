"""Range-based daily variance proxies and OHLC cleaning."""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def parkinson_variance(high, low):
    """Parkinson (1980) range estimator of daily variance."""
    return np.log(high / low) ** 2 / (4.0 * LN2)


def garman_klass_variance(open_, high, low, close):
    """Garman-Klass (1980) OHLC estimator of daily variance."""
    return 0.5 * np.log(high / low) ** 2 - (2.0 * LN2 - 1.0) * np.log(close / open_) ** 2


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-positive prices and enforce High >= max(O,C,L), Low <= min(O,C,H)."""
    df = df.copy()
    px = ["Open", "High", "Low", "Close"]
    df[px] = df[px].where(df[px] > 0)
    df = df.dropna(subset=px)
    hi = df[["Open", "High", "Low", "Close"]].max(axis=1)
    lo = df[["Open", "High", "Low", "Close"]].min(axis=1)
    df["High"], df["Low"] = hi, lo
    return df


def realized_variance_proxy(df: pd.DataFrame, estimator: str = "garman_klass") -> pd.Series:
    """Daily variance proxy from OHLC. Always strictly positive or NaN.

    Garman-Klass can be (rarely) negative on days with a large open-close move relative to
    the range; those days fall back to Parkinson. Days with zero range are NaN (dropped later).
    """
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    park = parkinson_variance(h, l)
    if estimator == "parkinson":
        rv = park
    elif estimator == "garman_klass":
        rv = garman_klass_variance(o, h, l, c)
        rv = rv.where(rv > 0, park)
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    return rv.where(rv > 0).rename("rv")
