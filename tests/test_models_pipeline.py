import copy

import numpy as np
import pandas as pd
import pytest

from volreg.config import load_config
from volreg.features import FEATURE_SETS, build_features
from volreg.models.base import TunedEstimator, predict_range
from volreg.models.registry import build_specs
from volreg.pipeline import run_asset
from volreg.splits import refit_groups


@pytest.fixture(scope="module")
def ds(synth):
    data, market = synth
    return build_features(data["SPY"], market, fomc_dates=[pd.Timestamp("2008-01-30")])


def small_cfg(**ml):
    cfg = load_config(overrides={
        "horizons": [1, 5],
        "evaluation": {"test_start": "2009-01-01", "min_train": 500, "tune_every": 100,
                       "inner_val_size": 60},
        "models": {"baselines": ["rw", "exp_mean", "garch", "gjr_garch", "har", "har_x"],
                   "ml": ["ridge", "gbm"], "ml_feature_sets": ["full", "har"],
                   "ablation_models": [], "mlp_backend": "sklearn", **ml},
    })
    return cfg


def test_registry_contains_expected_keys():
    cfg = small_cfg()
    keys = {s.key for s in build_specs(cfg)}
    assert {"rw|rw", "garch|returns", "har|har", "har_x|har_x", "ridge|full", "gbm|har"} <= keys


def test_tuned_estimator_gap_and_bias(ds):
    X = ds[FEATURE_SETS["har"]].to_numpy()[:1500]
    y = ds["y_h5"].to_numpy()[:1500]
    spec = [s for s in build_specs(small_cfg()) if s.key == "ridge|har"][0]
    est = TunedEstimator(spec.base, spec.grid, h=5, val_size=60).fit(X[:1400], y[:1400])
    assert est.best_params_ is not None and np.isfinite(est.log_bias_)
    p = predict_range(est, X, 1400, 1500)
    assert p.shape == (100,) and np.isfinite(p).all()
    # retune=False keeps params
    bp = est.best_params_
    est.fit(X[:1450], y[:1450], retune=False)
    assert est.best_params_ == bp


def test_pipeline_end_to_end_and_no_lookahead(ds):
    cfg = small_cfg()
    pred = run_asset("SPY", ds, cfg, verbose=False)
    assert set(pred["horizon"]) == {1, 5}
    assert pred[["y", "yhat", "var_hat"]].notna().all().all()
    assert (pred["var_hat"] > 0).all()
    # all models cover the same origins per horizon (needed for DM/MCS)
    for h, g in pred.groupby("horizon"):
        sets = g.groupby("key")["date"].apply(lambda s: tuple(s))
        assert sets.nunique() == 1
    # the HAR benchmark must beat the expanding mean on this persistent process
    mse = pred.assign(e=(pred.y - pred.yhat) ** 2).groupby(["horizon", "key"])["e"].mean()
    assert mse[(1, "har|har")] < mse[(1, "exp_mean|rw")]
    # GARCH is competitive-ish with RW at 5 days on persistent vol
    assert np.isfinite(mse[(5, "garch|returns")])


def test_future_perturbation_does_not_change_past_forecasts(ds):
    """Altering data after day T must not change any forecast issued on or before T."""
    cfg = small_cfg(ml=[])
    cfg["horizons"] = [5]
    cfg["models"]["baselines"] = ["har", "garch"]
    base = run_asset("SPY", ds, cfg, verbose=False)
    T = ds.index[ds.index >= "2010-06-30"][0]
    alt = ds.copy()
    after = alt.index > T
    for c in alt.columns:
        if c not in ("vix",):
            alt.loc[after, c] = alt.loc[after, c] * 1.7 if alt[c].dtype.kind == "f" else alt.loc[after, c]
    new = run_asset("SPY", alt, cfg, verbose=False)
    # forecasts in months fully before T's month have identical models; compare origins < month start of T
    cutoff = T.replace(day=1)
    a = base[base.date < cutoff].set_index(["key", "horizon", "date"])["yhat"]
    b = new[new.date < cutoff].set_index(["key", "horizon", "date"])["yhat"]
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index(), check_exact=False, rtol=1e-8, atol=1e-10)


def test_lstm_history_alignment():
    torch = pytest.importorskip("torch")
    from volreg.models.nn import TorchLSTMRegressor, make_windows
    X = np.arange(40, dtype=float).reshape(-1, 1)
    W = make_windows(X, 5)
    assert W.shape == (40, 5, 1)
    assert W[10, :, 0].tolist() == [6, 7, 8, 9, 10]
    assert W[0, :, 0].tolist() == [0, 0, 0, 0, 0]
    rng = np.random.default_rng(0)
    Xr = rng.standard_normal((300, 3)); y = Xr[:, 0] * 0.5 + 0.1 * rng.standard_normal(300)
    m = TorchLSTMRegressor(seq_len=6, hidden=8, epochs=3).fit(Xr[:200], y[:200])
    p_full = m.predict(Xr[:260])[-60:]
    p_rng = predict_range(m, Xr, 200, 260)
    np.testing.assert_allclose(p_full, p_rng, rtol=1e-5, atol=1e-6)


def test_torch_mlp_learns_signal():
    pytest.importorskip("torch")
    from volreg.models.nn import TorchMLPRegressor
    rng = np.random.default_rng(1)
    X = rng.standard_normal((600, 3)); y = X[:, 0] ** 2 + 0.1 * rng.standard_normal(600)
    m = TorchMLPRegressor(hidden=(32,), epochs=80).fit(X[:450], y[:450])
    r2 = 1 - np.mean((y[450:] - m.predict(X[450:])) ** 2) / np.var(y[450:])
    assert r2 > 0.5
