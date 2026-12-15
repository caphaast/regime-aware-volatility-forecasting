"""Volatility regimes defined from information available at the forecast date only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def trailing_percentile(x: pd.Series, window: int = 1260, min_periods: int = 252) -> pd.Series:
    """Percentile rank (0-1) of x_t within its own trailing `window` observations (incl. x_t)."""

    def _rank(w: np.ndarray) -> float:
        past, last = w[:-1], w[-1]
        if len(past) == 0:
            return np.nan
        return (np.sum(past < last) + 0.5 * np.sum(past == last)) / len(past)

    return x.rolling(window, min_periods=min_periods).apply(_rank, raw=True)


def assign_regimes(vix: pd.Series, window: int = 1260, min_periods: int = 252,
                   quantiles=(1 / 3, 2 / 3)) -> pd.Series:
    """low / medium / high by where VIX sits in its trailing 5-year distribution."""
    pct = trailing_percentile(vix, window, min_periods)
    lo, hi = quantiles
    out = pd.Series(np.where(pct < lo, "low", np.where(pct < hi, "medium", "high")),
                    index=vix.index, name="regime", dtype=object)
    out[pct.isna()] = np.nan
    return out


def episode_mask(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return np.asarray((index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end)))
