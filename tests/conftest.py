import numpy as np
import pandas as pd
import pytest

from volreg.synthetic import make_synthetic_market


@pytest.fixture(scope="session")
def synth():
    data, market = make_synthetic_market("2003-01-01", "2012-12-31", ["SPY", "AAA"], seed=1)
    return data, market
