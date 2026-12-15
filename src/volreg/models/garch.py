"""GARCH(1,1) and GJR-GARCH(1,1): monthly re-estimation, daily filtering, analytic h-step variance."""
from __future__ import annotations

import warnings

import numpy as np
from arch import arch_model


def _spec(r, kind):
    o = 1 if kind == "gjr_garch" else 0
    return arch_model(r, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist="normal", rescale=False)


def garch_variance_forecasts(ret: np.ndarray, groups: list[np.ndarray], kind: str,
                             horizons=(1, 5, 22), rv: np.ndarray | None = None,
                             rescale: bool = True) -> np.ndarray:
    """Forecast mean daily variance over the next h days for every origin in `groups`.

    For each monthly group: estimate by ML on returns up to the group's first origin, then
    filter forward with those parameters held fixed (so parameters are never fit on the future).
    Returns an array (len(ret), len(horizons)) of variances in decimal units (NaN outside groups).
    If `rescale`, forecasts are multiplied by mean(rv)/mean(r^2) over the estimation window to put
    close-to-close GARCH variance on the scale of the range-based proxy.
    """
    r_pct = np.asarray(ret, float) * 100.0
    out = np.full((len(ret), len(horizons)), np.nan)
    hmax = max(horizons)
    params = None
    for g in groups:
        t0, t1 = int(g[0]), int(g[-1])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = _spec(r_pct[: t0 + 1], kind).fit(disp="off", show_warning=False)
            params = res.params
        except Exception:  # keep last good parameters if a fit fails
            if params is None:
                continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = _spec(r_pct[: t1 + 1], kind).fix(params)
            f = fixed.forecast(horizon=hmax, start=t0, reindex=False)
        var = np.asarray(f.variance)  # rows: origins t0..t1, cols: h=1..hmax
        scale = 1.0
        if rescale and rv is not None:
            scale = float(np.nanmean(rv[: t0 + 1]) / np.mean((np.asarray(ret[: t0 + 1])) ** 2))
        for j, h in enumerate(horizons):
            out[t0: t1 + 1, j] = var[:, :h].mean(axis=1) / 1e4 * scale
    return out
