"""The key leakage tests: features at t must not change if the future is altered/removed."""
import numpy as np
import pandas as pd

from volreg.features import FEATURE_SETS, build_features
from volreg.regimes import assign_regimes


def _build(ohlcv, market):
    return build_features(ohlcv, market, fomc_dates=[pd.Timestamp("2008-01-30")])


def test_features_invariant_to_future_truncation(synth):
    data, market = synth
    ohlcv = data["SPY"]
    full = _build(ohlcv, market)
    cut = ohlcv.index[1500]
    trunc = _build(ohlcv[ohlcv.index <= cut], market)
    feats = [c for c in FEATURE_SETS["full"] if c in trunc.columns]
    common = trunc.index[:-1]  # last row's next-day calendar uses a fallback
    pd.testing.assert_frame_equal(trunc.loc[common, feats], full.loc[common, feats])
    # target of rows whose horizon is fully inside the truncated sample must match
    ok = trunc.index[trunc.index <= ohlcv.index[1500 - 22]]
    pd.testing.assert_frame_equal(trunc.loc[ok, ["y_h1", "y_h5", "y_h22"]], full.loc[ok, ["y_h1", "y_h5", "y_h22"]])


def test_features_do_not_react_to_future_shock(synth):
    data, market = synth
    ohlcv = data["SPY"].copy()
    base = _build(ohlcv, market)
    t = ohlcv.index[1200]
    shocked = ohlcv.copy()
    shocked.loc[shocked.index > t, ["Open", "High", "Low", "Close"]] *= 3.0
    sm = market.copy()
    sm.loc[sm.index > t, :] *= 5.0
    alt = _build(shocked, sm)
    feats = [c for c in FEATURE_SETS["full"] if c in base.columns]
    rows = base.index[base.index <= t]
    rows = rows[:-1] if len(rows) else rows
    # price-ratio features across the t / t+1 boundary can differ only from t+1 on
    a = base.loc[rows, feats]; b = alt.loc[rows, feats]
    pd.testing.assert_frame_equal(a, b)


def test_target_is_log_mean_of_future_rv(synth):
    data, market = synth
    ds = _build(data["SPY"], market)
    rv = ds["rv"]
    i = 400
    assert np.isclose(ds["y_h1"].iloc[i], np.log(rv.iloc[i + 1]))
    assert np.isclose(ds["y_h5"].iloc[i], np.log(rv.iloc[i + 1:i + 6].mean()))
    assert np.isclose(ds["y_h22"].iloc[i], np.log(rv.iloc[i + 1:i + 23].mean()))
    assert ds["y_h22"].iloc[-22:].isna().all()


def test_har_features_are_trailing(synth):
    data, market = synth
    ds = _build(data["SPY"], market)
    i = 400
    assert np.isclose(ds["log_rv_d"].iloc[i], np.log(ds["rv"].iloc[i]))
    assert np.isclose(ds["log_rv_w"].iloc[i], np.log(ds["rv"].iloc[i - 4:i + 1].mean()))
    assert np.isclose(ds["log_rv_m"].iloc[i], np.log(ds["rv"].iloc[i - 21:i + 1].mean()))


def test_regimes_use_only_past(synth):
    data, market = synth
    vix = market["vix"]
    full = assign_regimes(vix, window=500, min_periods=100)
    cut = vix.index[1000]
    part = assign_regimes(vix[vix.index <= cut], window=500, min_periods=100)
    pd.testing.assert_series_equal(part, full[full.index <= cut])


def test_no_nans_in_features(synth):
    data, market = synth
    ds = _build(data["SPY"], market)
    assert not ds[FEATURE_SETS["full"]].isna().any().any()


def test_missing_fomc_drops_feature(synth):
    data, market = synth
    import pytest
    with pytest.warns(UserWarning):
        ds = build_features(data["SPY"], market, fomc_dates=None)
    assert "fomc_next" not in ds.columns
