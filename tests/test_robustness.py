import numpy as np
import pandas as pd
import pytest

from volreg.config import load_config
from volreg.evaluation.robustness import common_sample, compare, run_robustness
from volreg.synthetic import make_synthetic_market


def test_common_sample_intersects_and_reports_gaps():
    ia = pd.bdate_range("2010-01-01", periods=100)
    a = pd.DataFrame({"x": 1.0}, index=ia)
    b = pd.DataFrame({"x": 2.0}, index=ia[20:].delete([30, 31]))
    ca, cb, info = common_sample(a, b)
    assert ca.index.equals(cb.index) and info["start"] == ia[20] and info["n_dropped_interior"] == 2
    assert info["n_dropped_total_a"] == 22


def test_default_config_has_covid_shock_and_keeps_other_episodes():
    ep = load_config()["evaluation"]["episodes"]
    assert {"2008-09", "2020", "2022", "2020_shock"} <= set(ep)
    assert ep["2020_shock"] == ["2020-02-01", "2020-04-30"]


def test_robustness_end_to_end_on_synthetic(tmp_path):
    start, end, cov = "2000-01-01", "2012-12-31", "2003-09-01"
    _, _, rv = make_synthetic_market(start, end, ["SPY"], seed=7, return_rv=True)
    s = rv["SPY"]; s = s[s.index >= cov]
    path = tmp_path / "rv.csv"
    pd.DataFrame({"date": s.index, "asset": "SPY", "rv": s.values}).to_csv(path, index=False)
    cfg = load_config(overrides={
        "seed": 7, "n_jobs": 1, "horizons": [1, 22],
        "data": {"source": "synthetic", "start": start, "end": end, "assets": ["SPY"]},
        "evaluation": {"test_start": "2009-01-01", "min_train": 800, "tune_every": 100, "inner_val_size": 60,
                       "mcs_boot": 100, "episodes": {"2009": ["2009-01-01", "2009-06-30"],
                                                     "2011_shock": ["2011-07-15", "2011-10-31"]}},
        "models": {"baselines": ["rw", "garch", "har", "har_x"], "ml": ["ridge", "gbm"],
                   "ml_feature_sets": ["full"], "ablation_models": [], "mlp_backend": "sklearn"},
    })
    res = run_robustness(cfg, str(path), tmp_path / "out")
    info = res["info"]["SPY"]
    assert info["start"] >= pd.Timestamp(cov)                     # matched sample starts where RV coverage starts
    # identical test origins under both targets
    g = pd.read_parquet(tmp_path / "out/gk/predictions/SPY.parquet")
    r = pd.read_parquet(tmp_path / "out/rv5/predictions/SPY.parquet")
    for h in (1, 22):
        dg = g[(g.horizon == h) & (g.key == "har|har")]["date"].to_numpy()
        dr = r[(r.horizon == h) & (r.key == "har|har")]["date"].to_numpy()
        assert (dg == dr).all()
    # the two targets are genuinely different series
    assert not np.allclose(g[g.key == "har|har"]["y"].to_numpy(), r[r.key == "har|har"]["y"].to_numpy())
    a = res["agreement"]
    assert len(a) and a["spearman_rank"].notna().all()
    assert (tmp_path / "out/robustness/robustness_summary.md").exists()
    assert (tmp_path / "out/robustness/r2_gk_vs_rv5.png").exists()
    assert "2011_shock" in set(res["by_episode"]["episode"])
