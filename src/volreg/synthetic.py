"""Synthetic market generator for tests and offline pipeline demos.

NOT for research conclusions. Log-volatility is a sum of AR(1) components (long memory-ish),
has a leverage effect, level-dependent mean reversion, and injected crisis shocks around
2008, 2020 and 2022. VIX is a noisy function of expected volatility, so richer feature sets
carry genuine extra information. Intraday paths are simulated so OHLC are internally consistent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_market(start="1999-06-01", end="2025-12-31", assets=("SPY",), seed=0,
                          n_intraday=48, return_rv=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)

    # shared market volatility factor
    phis = np.array([0.2, 0.9, 0.995])
    sds = np.array([0.35, 0.12, 0.05])
    comps = np.zeros((n, 3))
    eps = rng.standard_normal((n, 3))
    shocks = np.zeros(n)
    for date, mag in [("2008-09-15", 1.2), ("2020-03-12", 1.4), ("2022-03-01", 0.5), ("2011-08-08", 0.6)]:
        i = idx.searchsorted(pd.Timestamp(date))
        if i < n:
            shocks[i] = mag
    mkt_ret = np.zeros(n)
    logv = np.full(n, np.log(0.01))
    base = np.log(0.009)
    for t in range(1, n):
        comps[t] = phis * comps[t - 1] + sds * eps[t]
        comps[t, 2] += shocks[t]
        level = base + comps[t].sum()
        # leverage: negative returns raise next-day vol; level-dependent persistence
        lev = -4.0 * min(mkt_ret[t - 1], 0.0)
        logv[t] = level + lev
        mkt_ret[t] = np.exp(logv[t]) * rng.standard_normal()
    sig_m = np.exp(logv)

    # VIX: noisy annualised forward-looking vol
    fwd = pd.Series(sig_m).rolling(22, min_periods=1).mean().shift(-10).ffill().values
    vix = 100 * np.sqrt(252) * fwd * np.exp(0.08 * rng.standard_normal(n)) * 1.1 + 2
    # macro
    def ar(mu, phi, sd):
        x = np.zeros(n); x[0] = mu
        for t in range(1, n):
            x[t] = mu + phi * (x[t - 1] - mu) + sd * rng.standard_normal()
        return x
    dgs10 = np.clip(ar(3.5, 0.999, 0.03), 0.3, None)
    term = ar(1.0, 0.998, 0.02)
    credit = ar(2.0, 0.998, 0.03) + 0.6 * (sig_m / sig_m.mean() - 1)
    market = pd.DataFrame({"vix": vix, "dgs10": dgs10, "term_spread": term, "credit_spread": credit}, index=idx)

    data, rv_intraday = {}, {}
    for a_i, asset in enumerate(assets):
        beta = 1.0 if asset == "SPY" else rng.uniform(0.7, 1.4)
        idio = ar(0.0, 0.97, 0.05)
        sig = np.exp(np.log(sig_m) * beta * 0.9 + idio + (0.0 if asset == "SPY" else 0.35))
        dt = 1.0 / n_intraday
        z = rng.standard_normal((n, n_intraday)) * (sig[:, None] * np.sqrt(dt))
        paths = np.cumsum(z, axis=1)
        rv_intraday[asset] = pd.Series((z ** 2).sum(axis=1), index=idx, name="rv")  # 'realized variance' from the simulated path
        gap = 0.3 * sig * rng.standard_normal(n)
        c = 100.0 * np.exp(np.cumsum(gap + paths[:, -1]))
        prev_c = np.concatenate([[100.0], c[:-1]])
        open_ = prev_c * np.exp(gap)
        hi = open_ * np.exp(paths.max(axis=1).clip(min=0))
        lo = open_ * np.exp(paths.min(axis=1).clip(max=0))
        vol = np.exp(15 + 3 * np.log(sig / sig.mean()) + 0.3 * rng.standard_normal(n))
        data[asset] = pd.DataFrame({"Open": open_, "High": np.maximum(hi, np.maximum(open_, c)),
                                    "Low": np.minimum(lo, np.minimum(open_, c)), "Close": c,
                                    "Volume": vol}, index=idx)
    return (data, market, rv_intraday) if return_rv else (data, market)
