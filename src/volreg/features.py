"""Feature and target construction.

Everything at row t uses information available at the close of day t only. Targets look
forward: y_h[t] = log mean(RV[t+1..t+h]).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .volatility import clean_ohlc, realized_variance_proxy

HAR_WINDOWS = (1, 5, 22)

GROUPS: dict[str, list[str]] = {
    "har": ["log_rv_d", "log_rv_w", "log_rv_m"],
    "returns": [f"ret_l{k}" for k in range(5)] + ["abs_ret_l0", "neg_ret_l0"],
    "vix": ["log_vix", "d_log_vix"],
    "market_other": ["log_volume_dt", "overnight_gap", "abs_overnight_gap"],
    "macro": ["dgs10", "term_spread", "credit_spread"],
    "calendar": ["dow_next_0", "dow_next_1", "dow_next_2", "dow_next_3", "fomc_next"],
}

FEATURE_SETS: dict[str, list[str]] = {
    "rw": ["log_rv_d"],
    "har": GROUPS["har"],
    "har_x": GROUPS["har"] + GROUPS["vix"],
    "har_ret": GROUPS["har"] + GROUPS["returns"],
    "har_ret_vix": GROUPS["har"] + GROUPS["returns"] + GROUPS["vix"],
    "har_ret_vix_macro": GROUPS["har"] + GROUPS["returns"] + GROUPS["vix"] + GROUPS["macro"],
    "full": [c for g in GROUPS.values() for c in g],
}


def feature_columns(fset: str, available: list[str] | pd.Index) -> list[str]:
    """Columns of a named feature set that exist in the dataset (e.g. fomc_next may be absent)."""
    avail = set(available)
    return [c for c in FEATURE_SETS[fset] if c in avail]


def build_features(ohlcv: pd.DataFrame, market: pd.DataFrame, fomc_dates=None,
                   n_return_lags: int = 5, volume_detrend_window: int = 252,
                   macro_lag: int = 1, rv_estimator: str = "garman_klass",
                   rv_override: pd.Series | None = None) -> pd.DataFrame:
    """Build the modelling frame for one asset (rows = trading days of the asset).

    ohlcv:  columns Open, High, Low, Close, Volume, DatetimeIndex.
    market: columns vix, dgs10, term_spread, credit_spread (any may be missing), DatetimeIndex.
    """
    df = clean_ohlc(ohlcv)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    idx = df.index

    rv = realized_variance_proxy(df, rv_estimator)
    if rv_override is not None:
        rv = rv_override.reindex(idx).where(lambda s: s > 0)
    ret = np.log(df["Close"] / df["Close"].shift(1))

    out = pd.DataFrame(index=idx)
    out["rv"] = rv
    out["ret"] = ret

    # HAR block: log of trailing mean RV over 1/5/22 days
    for name, w in zip(("d", "w", "m"), HAR_WINDOWS):
        out[f"log_rv_{name}"] = np.log(rv.rolling(w, min_periods=w).mean())

    # returns block
    for k in range(n_return_lags):
        out[f"ret_l{k}"] = ret.shift(k)
    out["abs_ret_l0"] = ret.abs()
    out["neg_ret_l0"] = (ret < 0).astype(float).where(ret.notna())

    # market block
    mk = market.reindex(idx.union(market.index)).sort_index()
    vix = mk["vix"].ffill(limit=5).reindex(idx) if "vix" in mk else pd.Series(np.nan, index=idx)
    out["vix"] = vix
    out["log_vix"] = np.log(vix / 100.0)
    out["d_log_vix"] = out["log_vix"].diff()
    lv = np.log(df["Volume"].where(df["Volume"] > 0))
    out["log_volume_dt"] = lv - lv.rolling(volume_detrend_window, min_periods=volume_detrend_window // 2).mean()
    gap = np.log(df["Open"] / df["Close"].shift(1))
    out["overnight_gap"] = gap
    out["abs_overnight_gap"] = gap.abs()

    # macro block (FRED publishes with a lag: shift to stay conservative)
    for col in GROUPS["macro"]:
        if col in mk:
            out[col] = mk[col].ffill().shift(macro_lag).reindex(idx) if macro_lag else mk[col].ffill().reindex(idx)
        else:
            out[col] = np.nan

    # calendar block: properties of the NEXT trading day (known in advance)
    nxt = pd.Series(idx[1:].append(pd.DatetimeIndex([idx[-1] + pd.offsets.BDay(1)])), index=idx)
    dow = nxt.dt.dayofweek
    for d in range(4):
        out[f"dow_next_{d}"] = (dow == d).astype(float)
    fset_dates = pd.DatetimeIndex(pd.to_datetime(list(fomc_dates))) if fomc_dates is not None and len(fomc_dates) else None
    if fset_dates is not None:
        out["fomc_next"] = nxt.isin(fset_dates).astype(float)
    else:
        warnings.warn("No FOMC dates supplied: dropping the fomc_next feature "
                      "(fill data/fomc_dates.csv to enable it).", stacklevel=2)

    # targets
    for h in (1, 5, 22):
        out[f"y_h{h}"] = np.log(rv.rolling(h, min_periods=h).mean().shift(-h))

    feat_cols = [c for c in FEATURE_SETS["full"] if c in out.columns]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=feat_cols + ["rv", "ret"])
    return out
