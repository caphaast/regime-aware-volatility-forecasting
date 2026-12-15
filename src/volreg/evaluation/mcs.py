"""Model Confidence Set (Hansen, Lunde & Nason 2011): T_max statistic, moving-block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _block_indices(T: int, B: int, block: int, rng) -> np.ndarray:
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :T]
    return idx % T


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, n_boot: int = 1000,
                         block: int = 10, seed: int = 0) -> pd.DataFrame:
    """losses: T x M frame (rows = time, columns = models, lower = better).

    Returns per-model MCS p-value (the model survives at level alpha if p >= alpha) and the
    elimination order. Equal predictive ability is tested by T_max over relative-to-average
    loss differentials; the worst model is dropped until the null is not rejected.
    """
    L = losses.to_numpy(float)
    T, M = L.shape
    rng = np.random.default_rng(seed)
    idx = _block_indices(T, n_boot, block, rng)
    Lbar = L.mean(0)
    Lstar = np.empty((n_boot, M))
    for b in range(n_boot):
        Lstar[b] = L[idx[b]].mean(0)

    alive = list(range(M))
    pvals = np.ones(M)
    order = np.zeros(M, dtype=int)
    p_run, rank = 0.0, 0
    while len(alive) > 1:
        lb, ls = Lbar[alive], Lstar[:, alive]
        dbar = lb - lb.mean()
        dstar = ls - ls.mean(axis=1, keepdims=True)
        se = dstar.std(axis=0, ddof=1) + 1e-300
        t = dbar / se
        tmax = t.max()
        tstar = ((dstar - dbar) / se).max(axis=1)
        p = float(np.mean(tstar >= tmax))
        p_run = max(p_run, p)
        worst = alive[int(np.argmax(t))]
        pvals[worst] = p_run
        rank += 1
        order[worst] = rank
        alive.remove(worst)
    pvals[alive[0]] = 1.0
    order[alive[0]] = rank + 1
    out = pd.DataFrame({"mean_loss": Lbar, "mcs_p": pvals, "elim_order": order}, index=losses.columns)
    out["in_mcs"] = out["mcs_p"] >= alpha
    return out.sort_values("elim_order", ascending=False)
