"""Shared estimator machinery: history-aware prediction and the gapped-CV tuning wrapper."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import ParameterGrid

from ..splits import inner_walkforward_folds


def predict_range(est, X_all: np.ndarray, start: int, end: int) -> np.ndarray:
    """Predict rows [start, end) of X_all. Sequence models get extra rows of history."""
    hist = getattr(est, "history", 0)
    s = max(0, start - hist)
    pred = est.predict(X_all[s:end])
    return np.asarray(pred)[-(end - start):]


class TunedEstimator(BaseEstimator, RegressorMixin):
    """Hyperparameter search by gapped walk-forward CV, plus a variance-scale bias term.

    - Candidates in `grid` are scored by MSE on pooled inner validation folds.
    - `log_bias_` = log mean(exp(resid)) on the best candidate's validation residuals
      (Duan smearing), used to map a log-variance forecast to a variance forecast.
    - `fit(..., retune=False)` re-uses the previously chosen params and bias term
      (used to refit every month but re-tune only every `tune_every` refits).
    """

    def __init__(self, base, grid: dict | None = None, h: int = 1, n_folds: int = 3,
                 val_size: int = 126, min_train: int = 250):
        self.base = base
        self.grid = grid or {}
        self.h = h
        self.n_folds = n_folds
        self.val_size = val_size
        self.min_train = min_train
        self.best_params_ = None
        self.log_bias_ = 0.0
        self.model_ = None

    @property
    def history(self) -> int:
        return getattr(self.base, "history", 0)

    def _candidates(self):
        return list(ParameterGrid(self.grid)) if self.grid else [{}]

    def fit(self, X, y, retune: bool = True):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if retune or self.best_params_ is None:
            folds = inner_walkforward_folds(len(X), self.h, self.n_folds, self.val_size, self.min_train)
            best_mse, best_params, best_res = np.inf, None, None
            for params in self._candidates():
                res = []
                for tr, va in folds:
                    m = clone(self.base).set_params(**params).fit(X[tr], y[tr])
                    res.append(y[va] - predict_range(m, X, va[0], va[-1] + 1))
                r = np.concatenate(res)
                mse = float(np.mean(r ** 2))
                if np.isfinite(mse) and mse < best_mse:
                    best_mse, best_params, best_res = mse, params, r
            if best_params is None:
                raise RuntimeError("all candidates produced non-finite validation loss")
            self.best_params_ = best_params
            self.log_bias_ = float(np.log(np.mean(np.exp(np.clip(best_res, -5, 5)))))
        self.model_ = clone(self.base).set_params(**self.best_params_).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float))


class RandomWalkRegressor(BaseEstimator, RegressorMixin):
    """Forecast = last observed log RV (single input column)."""

    def __init__(self):
        self.log_bias_ = 0.0

    def fit(self, X, y):
        r = np.asarray(y) - np.asarray(X)[:, 0]
        self.log_bias_ = float(np.log(np.mean(np.exp(np.clip(r, -5, 5)))))
        return self

    def predict(self, X):
        return np.asarray(X)[:, 0].astype(float)


class ExpandingMeanRegressor(BaseEstimator, RegressorMixin):
    """Forecast = mean of training targets (expanding window)."""

    def __init__(self):
        self.log_bias_ = 0.0

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.mean_ = float(y.mean())
        self.log_bias_ = float(np.log(np.mean(np.exp(np.clip(y - self.mean_, -5, 5)))))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)
