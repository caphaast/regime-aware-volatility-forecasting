"""Model registry: maps model names from the config onto estimators, grids and feature sets."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import ExpandingMeanRegressor, RandomWalkRegressor


@dataclass
class ModelSpec:
    name: str                 # e.g. "gbm"
    fset: str                 # feature-set name from features.FEATURE_SETS
    kind: str                 # "log" (predicts log-variance) or "garch"
    base: object = None
    grid: dict = field(default_factory=dict)
    tuned: bool = True        # wrap in TunedEstimator

    @property
    def key(self) -> str:
        return f"{self.name}|{self.fset}"


def _pipe(model, scale=True):
    steps = ([("scale", StandardScaler())] if scale else []) + [("model", model)]
    return Pipeline(steps)


def _have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def _gbm(backend: str, seed: int):
    if backend == "auto":
        backend = "lightgbm" if _have("lightgbm") else "xgboost" if _have("xgboost") else "sklearn"
    if backend == "lightgbm":
        from lightgbm import LGBMRegressor
        est = LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=8,
                            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            random_state=seed, n_jobs=1, verbose=-1)
        grid = {"model__n_estimators": [100, 300], "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 4]}
        return _pipe(est, scale=False), grid
    if backend == "xgboost":
        from xgboost import XGBRegressor
        est = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                           colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0)
        grid = {"model__n_estimators": [100, 300], "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 4]}
        return _pipe(est, scale=False), grid
    from sklearn.ensemble import HistGradientBoostingRegressor
    est = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, random_state=seed)
    grid = {"model__max_iter": [100, 300], "model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 4]}
    return _pipe(est, scale=False), grid


def _mlp(backend: str, seed: int):
    if backend == "auto":
        backend = "torch" if _have("torch") else "sklearn"
    if backend == "torch":
        from .nn import TorchMLPRegressor
        return TorchMLPRegressor(seed=seed), {"hidden": [(32,), (64, 32)], "weight_decay": [1e-4, 1e-2]}
    est = MLPRegressor(hidden_layer_sizes=(32,), max_iter=300, early_stopping=False, random_state=seed)
    return _pipe(est), {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__alpha": [1e-4, 1e-2]}


def _ml_base(name: str, cfg: dict, seed: int):
    m = cfg["models"]
    if name == "ols":
        return _pipe(LinearRegression(), scale=False), {}
    if name == "ridge":
        return _pipe(Ridge()), {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
    if name == "lasso":
        return _pipe(Lasso(max_iter=5000)), {"model__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}
    if name == "enet":
        return (_pipe(ElasticNet(max_iter=5000)),
                {"model__alpha": [1e-4, 1e-3, 1e-2, 1e-1], "model__l1_ratio": [0.2, 0.5, 0.8]})
    if name == "rf":
        est = RandomForestRegressor(n_estimators=m.get("rf_n_estimators", 200), max_features=0.5,
                                    random_state=seed, n_jobs=1)
        return _pipe(est, scale=False), {"model__max_depth": [4, 8], "model__min_samples_leaf": [20, 50]}
    if name == "gbm":
        return _gbm(m.get("gbm_backend", "auto"), seed)
    if name == "mlp":
        return _mlp(m.get("mlp_backend", "auto"), seed)
    if name == "lstm":
        from .nn import TorchLSTMRegressor
        return TorchLSTMRegressor(seed=seed), {"hidden": [16, 32], "weight_decay": [1e-4, 1e-2]}
    raise ValueError(f"unknown ML model {name!r}")


def build_specs(cfg: dict) -> list[ModelSpec]:
    """All (model, feature-set) combinations implied by the config."""
    seed = cfg.get("seed", 0)
    m = cfg["models"]
    specs: list[ModelSpec] = []
    base = m["baselines"]
    if "rw" in base:
        specs.append(ModelSpec("rw", "rw", "log", RandomWalkRegressor(), tuned=False))
    if "exp_mean" in base:
        specs.append(ModelSpec("exp_mean", "rw", "log", ExpandingMeanRegressor(), tuned=False))
    for g in ("garch", "gjr_garch"):
        if g in base:
            specs.append(ModelSpec(g, "returns", "garch", tuned=False))
    if "har" in base:
        b, grid = _ml_base("ols", cfg, seed)
        specs.append(ModelSpec("har", "har", "log", b, grid))
    if "har_x" in base:
        b, grid = _ml_base("ols", cfg, seed)
        specs.append(ModelSpec("har_x", "har_x", "log", b, grid))
    for name in m["ml"]:
        fsets = list(m["ml_feature_sets"])
        if name in m.get("ablation_models", []):
            fsets += [f for f in m["ablation_ladder"] if f not in fsets]
        for fs in fsets:
            b, grid = _ml_base(name, cfg, seed)
            specs.append(ModelSpec(name, fs, "log", b, grid))
    return specs
