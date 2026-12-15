"""Time-ordered splitting utilities (outer monthly refits, inner gapped walk-forward)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def refit_groups(index: pd.DatetimeIndex, test_start: str) -> list[np.ndarray]:
    """Positions of forecast origins from `test_start` on, grouped by calendar month.

    One model refit per group; the first origin of the group is when the model is fit.
    """
    pos = np.where(index >= pd.Timestamp(test_start))[0]
    if len(pos) == 0:
        return []
    ym = index[pos].year * 100 + index[pos].month
    groups, start = [], 0
    for i in range(1, len(pos) + 1):
        if i == len(pos) or ym[i] != ym[start]:
            groups.append(pos[start:i])
            start = i
    return groups


def train_positions(first_origin: int, h: int, start: int = 0) -> np.ndarray:
    """Training rows available when forecasting from `first_origin`.

    Row i has target covering days i+1..i+h, so it is usable only if i + h <= first_origin
    (the target is fully realised by the time of the first forecast).
    """
    return np.arange(start, first_origin - h + 1)


def inner_walkforward_folds(n: int, h: int, n_folds: int = 3, val_size: int = 126,
                            min_train: int = 250) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward folds over the tail of a training window of n rows.

    Validation blocks are the last n_folds*val_size rows. Each fold trains on rows i with
    i + h <= val_start, i.e. a gap of h days so overlapping targets cannot leak.
    """
    folds = []
    k = n_folds
    while k > 1 and n - k * val_size - h < min_train:
        k -= 1
    if n - k * val_size - h < min_train:
        raise ValueError(f"training window of {n} rows too short for inner CV")
    for j in range(k):
        v0 = n - (k - j) * val_size
        v1 = v0 + val_size
        folds.append((np.arange(0, v0 - h + 1), np.arange(v0, v1)))
    return folds
