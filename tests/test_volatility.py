import numpy as np
import pandas as pd

from volreg.volatility import (clean_ohlc, garman_klass_variance, parkinson_variance,
                               realized_variance_proxy)


def test_parkinson_known_value():
    # H/L = e => ln^2 = 1 => 1/(4 ln2)
    assert np.isclose(parkinson_variance(np.e, 1.0), 1 / (4 * np.log(2)))


def test_gk_flat_day_with_range():
    # open == close: GK = 0.5 ln(H/L)^2
    assert np.isclose(garman_klass_variance(1.0, np.e, 1.0, 1.0), 0.5)


def test_proxy_positive_and_fallback():
    df = pd.DataFrame({"Open": [100, 100, 100], "High": [101, 100, 110], "Low": [99, 100, 99],
                       "Close": [100, 100, 109]}, index=pd.bdate_range("2020-01-01", periods=3))
    rv = realized_variance_proxy(df)
    assert rv.iloc[1] != rv.iloc[1]  # zero range -> NaN
    assert (rv.dropna() > 0).all()


def test_clean_ohlc_enforces_consistency():
    df = pd.DataFrame({"Open": [10.0], "High": [9.0], "Low": [11.0], "Close": [10.5]},
                      index=pd.bdate_range("2020-01-01", periods=1))
    c = clean_ohlc(df)
    assert c["High"].iloc[0] >= c["Low"].iloc[0]
    assert c["High"].iloc[0] == 11.0 and c["Low"].iloc[0] == 9.0
