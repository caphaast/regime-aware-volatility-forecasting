"""5-minute realized variance from intraday prices.

Convention (used identically for raw trades and for the WRDS SQL path):
  * regular session 09:30:00 <= t < 16:00:00 US/Eastern, bins of `freq_minutes`;
  * the price for bin k is the LAST trade in bin k (previous-tick sampling), the anchor price
    is the FIRST trade of the session;
  * empty bins are forward-filled (stale price => zero return) up to the last observed bin of the
    day, so early-close days simply have a shorter session;
  * RV_day = sum of squared log returns between consecutive grid prices, in decimal variance units;
  * days with fewer than `min_bins` non-empty bins are NaN (not enough data to trust).
This is an open-to-(near-)close measure, like the range-based Garman-Klass proxy, so both targets
exclude the overnight return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_SECONDS = 6.5 * 3600


def n_bins(freq_minutes: int = 5) -> int:
    return int(round(SESSION_SECONDS / (freq_minutes * 60)))


def rv_from_bins(anchor: float, bin_prices: np.ndarray, min_bins: int = 40) -> float:
    """RV for one day. bin_prices[k] = last trade price in bin k (NaN if empty)."""
    p = np.asarray(bin_prices, float)
    obs = ~np.isnan(p)
    if obs.sum() < min_bins or not np.isfinite(anchor) or anchor <= 0:
        return np.nan
    last = np.max(np.nonzero(obs)[0])
    p = p[: last + 1].copy()
    # forward fill (stale prices); a leading gap inherits the anchor
    if np.isnan(p[0]):
        p[0] = anchor
    s = pd.Series(p).ffill().to_numpy()
    grid = np.concatenate([[anchor], s])
    r = np.diff(np.log(grid))
    return float(np.sum(r ** 2))


def bins_from_trades(ts: pd.Series | pd.DatetimeIndex, price, freq_minutes: int = 5):
    """Turn one day of trades (time-sorted, Eastern wall-clock timestamps) into (anchor, bin_prices)."""
    ts = pd.DatetimeIndex(ts)
    price = np.asarray(price, float)
    secs = (ts - ts.normalize()).total_seconds().to_numpy() - 9.5 * 3600
    keep = (secs >= 0) & (secs < SESSION_SECONDS) & np.isfinite(price) & (price > 0)
    secs, price = secs[keep], price[keep]
    nb = n_bins(freq_minutes)
    out = np.full(nb, np.nan)
    if len(price) == 0:
        return np.nan, out
    order = np.argsort(secs, kind="stable")
    secs, price = secs[order], price[order]
    b = (secs // (freq_minutes * 60)).astype(int)
    out[b] = price  # later trades overwrite earlier ones => last trade per bin
    return float(price[0]), out


def daily_rv_from_trades(trades: pd.DataFrame, freq_minutes: int = 5, min_bins: int = 40) -> pd.Series:
    """trades: columns ['ts', 'price'] (Eastern wall-clock datetimes). Returns daily RV Series."""
    t = trades.copy()
    t["date"] = pd.to_datetime(t["ts"]).dt.normalize()
    res = {}
    for d, g in t.groupby("date"):
        anchor, bins = bins_from_trades(g["ts"], g["price"], freq_minutes)
        res[d] = rv_from_bins(anchor, bins, min_bins)
    return pd.Series(res, name="rv").sort_index()


def write_rv_csv(rv: pd.Series, asset: str, path: str) -> None:
    """Write the `date,asset,rv` file consumed by data.rv_override_path."""
    df = rv.dropna().rename("rv").rename_axis("date").reset_index()
    df.insert(1, "asset", asset)
    df.to_csv(path, index=False)
