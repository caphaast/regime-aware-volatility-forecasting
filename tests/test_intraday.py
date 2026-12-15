import numpy as np
import pandas as pd

from volreg.intraday import bins_from_trades, daily_rv_from_trades, n_bins, rv_from_bins


def _day_trades(date, sigma_per_bin, n=78, ticks_per_bin=20, seed=0, close_secs=6.5 * 3600):
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal(n) * sigma_per_bin
    logp = np.log(100) + np.concatenate([[0], np.cumsum(steps)])
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=9, minutes=30)
    rows = []
    for k in range(n):
        for j in range(ticks_per_bin):
            frac = (j + 1) / ticks_per_bin
            rows.append((t0 + pd.Timedelta(seconds=300 * k + 299 * frac * 0.99), np.exp(logp[k] + frac * steps[k])))
    # first trade right at the open anchors the day at logp[0]
    rows.insert(0, (t0, np.exp(logp[0])))
    df = pd.DataFrame(rows, columns=["ts", "price"])
    return df, float(np.sum(steps ** 2))


def test_n_bins():
    assert n_bins(5) == 78 and n_bins(15) == 26


def test_rv_matches_known_sum_of_squares():
    df, truth = _day_trades("2015-03-02", 0.0008)
    rv = daily_rv_from_trades(df)
    assert np.isclose(rv.iloc[0], truth, rtol=1e-6)  # last trade of each bin sits exactly on the grid path


def test_ignores_premarket_and_afterhours():
    df, truth = _day_trades("2015-03-02", 0.0008)
    extra = pd.DataFrame({"ts": [pd.Timestamp("2015-03-02 08:00"), pd.Timestamp("2015-03-02 16:30")],
                          "price": [1.0, 1e6]})
    rv = daily_rv_from_trades(pd.concat([extra, df]).sort_values("ts"))
    assert np.isclose(rv.iloc[0], truth, rtol=1e-6)


def test_stale_bins_forward_filled_and_early_close():
    # early close at 13:00: only the first 42 bins have trades; later bins are not counted
    df, _ = _day_trades("2015-11-27", 0.0008, n=42)
    anchor, bins = bins_from_trades(df["ts"], df["price"])
    assert np.isnan(bins[42:]).all() and not np.isnan(bins[:42]).any()
    assert np.isfinite(rv_from_bins(anchor, bins, min_bins=40))
    # an interior gap is filled with the previous price (zero return), not skipped
    b = bins.copy(); b[10] = np.nan
    rv_gap = rv_from_bins(anchor, b, 40)
    manual = np.diff(np.log(np.concatenate([[anchor], pd.Series(b[:42]).ffill().to_numpy()])))
    assert np.isclose(rv_gap, np.sum(manual ** 2))


def test_too_few_bins_is_nan():
    df, _ = _day_trades("2015-03-02", 0.0008, n=30)
    assert np.isnan(daily_rv_from_trades(df).iloc[0])


def test_multi_day_output_index():
    a, _ = _day_trades("2015-03-02", 0.0008)
    b, _ = _day_trades("2015-03-03", 0.0012, seed=1)
    rv = daily_rv_from_trades(pd.concat([a, b]))
    assert list(rv.index) == [pd.Timestamp("2015-03-02"), pd.Timestamp("2015-03-03")]
    assert rv.iloc[1] > rv.iloc[0]
