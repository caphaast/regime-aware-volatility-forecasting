import numpy as np
import pandas as pd

from volreg.evaluation.dm import dm_test, hac_variance
from volreg.evaluation.mcs import model_confidence_set
from volreg.evaluation.metrics import qlike, r2_oos


def test_qlike_zero_at_truth_and_asymmetric():
    assert np.isclose(qlike(2.0, 2.0), 0.0)
    # under-forecasting variance is penalised more than over-forecasting by the same factor
    assert qlike(0.5, 1.0) > qlike(2.0, 1.0)
    assert (qlike(np.array([0.5, 1, 2]), 1.0) >= 0).all()


def test_r2_oos_sign():
    assert r2_oos([1, 1], [2, 2]) == 0.5
    assert r2_oos([3, 3], [2, 2]) < 0


def test_hac_matches_iid_variance_with_zero_lags():
    d = np.random.default_rng(0).standard_normal(5000)
    assert np.isclose(hac_variance(d, 0), d.var() / len(d))


def test_dm_size_and_power():
    rng = np.random.default_rng(0)
    rej = 0
    for _ in range(300):
        a, b = rng.standard_normal(500) ** 2, rng.standard_normal(500) ** 2
        rej += dm_test(a, b, h=1)["p_value"] < 0.05
    assert rej / 300 < 0.10                      # roughly correct size
    a = rng.standard_normal(2000) ** 2
    res = dm_test(a, a + 0.3 + 0.2 * rng.standard_normal(2000), h=1)  # model better by ~0.3
    assert res["stat"] < 0 and res["p_value"] < 1e-6


def test_dm_hac_handles_autocorrelated_differentials():
    rng = np.random.default_rng(2)
    rej = 0
    for _ in range(200):
        e = rng.standard_normal(1100)
        d = np.convolve(e, np.ones(5) / 5, mode="valid")  # MA(4) differential, mean 0
        rej += dm_test(d, np.zeros_like(d), h=5)["p_value"] < 0.05
    assert rej / 200 < 0.12


def test_mcs_excludes_clearly_worse_models():
    rng = np.random.default_rng(3)
    T = 1500
    base = rng.standard_normal(T) ** 2
    losses = pd.DataFrame({
        "good1": base + 0.00 + 0.05 * rng.standard_normal(T),
        "good2": base + 0.00 + 0.05 * rng.standard_normal(T),
        "bad": base + 0.6 + 0.05 * rng.standard_normal(T),
    })
    res = model_confidence_set(losses, alpha=0.10, n_boot=500, block=5, seed=0)
    assert set(res.index[res.in_mcs]) == {"good1", "good2"}
    assert res.loc["bad", "mcs_p"] < 0.10


def test_mcs_keeps_all_when_equal():
    rng = np.random.default_rng(4)
    T = 1500
    losses = pd.DataFrame({f"m{i}": rng.standard_normal(T) ** 2 for i in range(4)})
    res = model_confidence_set(losses, alpha=0.10, n_boot=500, block=5, seed=1)
    assert res["in_mcs"].sum() >= 3
