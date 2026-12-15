"""Diebold-Mariano test with Newey-West HAC variance and the Harvey-Leybourne-Newbold correction."""
from __future__ import annotations

import numpy as np
from scipy import stats


def hac_variance(d: np.ndarray, lags: int) -> float:
    """Long-run variance of the sample mean of d (Bartlett kernel), returned for the *mean*."""
    d = np.asarray(d, float)
    T = len(d)
    e = d - d.mean()
    lrv = float(e @ e) / T
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * float(e[k:] @ e[:-k]) / T
    return lrv / T


def default_lags(T: int, h: int) -> int:
    """At least h-1 (forecast-error MA order), and at least the Newey-West plug-in rule."""
    return int(max(h - 1, np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))


def dm_test(loss_model, loss_bench, h: int = 1, lags: int | None = None, hln: bool = True) -> dict:
    """H0: equal expected loss. d_t = loss_model - loss_bench, so a NEGATIVE statistic means the
    model beats the benchmark. Two-sided p-value from Student-t(T-1) (HLN) or N(0,1)."""
    d = np.asarray(loss_model, float) - np.asarray(loss_bench, float)
    T = len(d)
    lags = default_lags(T, h) if lags is None else lags
    var = hac_variance(d, lags)
    if var <= 0:
        return {"stat": np.nan, "p_value": np.nan, "mean_diff": float(d.mean()), "lags": lags}
    stat = d.mean() / np.sqrt(var)
    if hln:
        stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        p = 2 * stats.t.sf(abs(stat), df=T - 1)
    else:
        p = 2 * stats.norm.sf(abs(stat))
    return {"stat": float(stat), "p_value": float(p), "mean_diff": float(d.mean()), "lags": lags}
