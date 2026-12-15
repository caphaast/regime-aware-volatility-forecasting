import numpy as np
import pandas as pd

from volreg.intraday import daily_rv_from_trades
from volreg.wrds_rv import DEFAULT_WRDS, build_rv, day_sql, rv_for_day
from tests.test_intraday import _day_trades


class MockDB:
    """Mimics db.raw_sql: aggregates raw trades the way the SQL does, so the python path is exercised."""
    def __init__(self, trades_by_day):
        self.t = trades_by_day
        self.queries = []

    def raw_sql(self, sql, params=None):
        self.queries.append(sql)
        d = pd.Timestamp(sql.split("ctm_")[1][:8])
        if d not in self.t:
            raise Exception('relation "taqm_2015.ctm_x" does not exist')
        df = self.t[d].copy()
        secs = (df["ts"] - d).dt.total_seconds() - 9.5 * 3600
        df = df[(secs >= 0) & (secs < 6.5 * 3600)].assign(secs=secs).sort_values("secs")
        out = [(-1, df["price"].iloc[0])]
        df["bin"] = (df["secs"] // 300).astype(int)
        last = df.groupby("bin")["price"].last()
        out += list(last.items())
        return pd.DataFrame(out, columns=["bin", "price"])


def test_sql_contains_expected_filters():
    s = day_sql(DEFAULT_WRDS, pd.Timestamp("2015-03-02"))
    assert "taqm_2015.ctm_20150302" in s and "sym_root = %(sym)s" in s
    assert "tr_corr = '00'" in s and "DISTINCT ON" in s and "< '16:00:00'" in s
    assert "/ 300" in s


def test_rv_for_day_matches_trade_level_rv_and_missing_table_is_nan():
    a, _ = _day_trades("2015-03-02", 0.0008)
    db = MockDB({pd.Timestamp("2015-03-02"): a})
    ref = daily_rv_from_trades(a).iloc[0]
    assert np.isclose(rv_for_day(db, DEFAULT_WRDS, "SPY", pd.Timestamp("2015-03-02")), ref)
    assert np.isnan(rv_for_day(db, DEFAULT_WRDS, "SPY", pd.Timestamp("2015-03-07")))


def test_build_rv_writes_csv_and_resumes(tmp_path):
    days = {pd.Timestamp(f"2015-03-0{i}"): _day_trades(f"2015-03-0{i}", 0.0008 + 1e-4 * i, seed=i)[0] for i in (2, 3, 4)}
    db = MockDB(days)
    out = tmp_path / "rv.csv"
    dates = pd.bdate_range("2015-03-02", "2015-03-06")
    res = build_rv(db, ["SPY"], dates, out, checkpoint_every=2, verbose=False)
    assert len(res) == 3 and set(res.columns) == {"date", "asset", "rv"}
    n_q = len(db.queries)
    res2 = build_rv(db, ["SPY"], dates, out, verbose=False)
    # resume: the 3 stored days are skipped; only the 2 days that had no data are re-queried
    assert len(db.queries) - n_q == 2
    pd.testing.assert_frame_equal(res.reset_index(drop=True), res2.reset_index(drop=True), check_dtype=False)
