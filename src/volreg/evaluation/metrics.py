"""Loss functions and relative-skill measures."""
from __future__ import annotations

import numpy as np


def qlike(var_hat, var_true):
    """QLIKE(sigma2_hat, sigma2) = s/h - ln(s/h) - 1  (Patton 2011); 0 at a perfect forecast."""
    ratio = np.asarray(var_true, float) / np.asarray(var_hat, float)
    return ratio - np.log(ratio) - 1.0


def sq_log_error(y, yhat):
    return (np.asarray(y, float) - np.asarray(yhat, float)) ** 2


def r2_oos(loss_model, loss_bench) -> float:
    """1 - sum(loss_model)/sum(loss_bench): positive = better than the benchmark (HAR)."""
    return 1.0 - float(np.sum(loss_model)) / float(np.sum(loss_bench))
