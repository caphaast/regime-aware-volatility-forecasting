import numpy as np
import pandas as pd

from volreg.evaluation.report import add_losses, dm_vs_bench, skill_table
from volreg.pipeline import config_hash, run_asset
from tests.test_models_pipeline import small_cfg  # noqa: F401


def _fake_pred():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2010-01-01", periods=400)
    rows = []
    y = rng.standard_normal(400)
    for key, noise in [("har|har", 0.5), ("good|full", 0.3), ("bad|full", 1.0)]:
        yhat = y + noise * rng.standard_normal(400)
        rows.append(pd.DataFrame({"asset": "X", "horizon": 1, "model": key.split("|")[0], "fset": "f",
                                  "key": key, "date": dates, "y": y, "yhat": yhat, "var_hat": np.exp(yhat)}))
    return pd.concat(rows, ignore_index=True)


def test_skill_table_benchmark_is_zero_and_ordering():
    p = add_losses(_fake_pred())
    t = skill_table(p, ["horizon"]).set_index("key")
    assert abs(t.loc["har|har", "r2_oos_mse"]) < 1e-12
    assert t.loc["good|full", "r2_oos_mse"] > 0 > t.loc["bad|full", "r2_oos_mse"]
    dm = dm_vs_bench(p).set_index("key")
    assert dm.loc["good|full", "stat"] < 0 < dm.loc["bad|full", "stat"]


def test_config_hash_ignores_model_selection_but_not_settings():
    a, b = small_cfg(), small_cfg()
    b["models"]["ml"] = ["ridge"]
    assert config_hash(a) == config_hash(b)
    b["evaluation"]["inner_val_size"] = 61
    assert config_hash(a) != config_hash(b)


def test_resume_cache_reproduces_results(tmp_path, synth):
    from volreg.features import build_features
    data, market = synth
    ds = build_features(data["SPY"], market, fomc_dates=[pd.Timestamp("2008-01-30")])
    cfg = small_cfg(ml=["ridge"])
    cfg["horizons"] = [5]
    cfg["models"]["baselines"] = ["har", "garch"]
    first = run_asset("SPY", ds, cfg, verbose=False, cache_dir=tmp_path)
    second = run_asset("SPY", ds, cfg, verbose=False, cache_dir=tmp_path)  # served from cache
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))
    assert any(tmp_path.rglob("*.parquet"))
