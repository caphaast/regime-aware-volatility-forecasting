"""Compute daily 5-minute RV from WRDS TAQ, aggregating in SQL (<= 79 rows per symbol-day).

!! NOT TESTED AGAINST A LIVE WRDS ACCOUNT !!  The table and column names below follow the TAQ
millisecond schema (taqm_YYYY.ctm_YYYYMMDD with sym_root, sym_suffix, time_m, price, tr_corr) as
I understand it. Check them in the WRDS schema browser and adjust `wrds:` in the config if your
subscription differs (e.g. legacy `taq` tables, which have other column names and may be needed
for dates before the millisecond data start). Everything downstream of the SQL result
(binning, RV, checkpointing) is unit-tested with a mock connection.

Sampling matches volreg.intraday: last trade per 5-min bin over 09:30-16:00 ET, first trade of
the session as anchor, forward-filled empty bins.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .intraday import n_bins, rv_from_bins

DEFAULT_WRDS = {
    "username": None,
    "table_pattern": "taqm_{yyyy}.ctm_{yyyymmdd}",
    "sym_col": "sym_root",
    "suffix_col": "sym_suffix",     # set to null if the table has no suffix column
    "time_col": "time_m",
    "price_col": "price",
    "corr_col": "tr_corr",          # set to null to skip the correction filter
    "corr_ok": "'00'",              # SQL literal for an uncorrected/valid trade
    "freq_minutes": 5,
    "min_bins": 40,
}


def day_sql(w: dict, date: pd.Timestamp) -> str:
    """One query returning (bin, price): bin -1 = first trade of the session, 0..77 = last trade per bin."""
    tbl = w["table_pattern"].format(yyyy=date.strftime("%Y"), yyyymmdd=date.strftime("%Y%m%d"))
    step = int(w["freq_minutes"]) * 60
    t, p = w["time_col"], w["price_col"]
    where = [f"{w['sym_col']} = %(sym)s", f"{t} >= '09:30:00'", f"{t} < '16:00:00'", f"{p} > 0"]
    if w.get("suffix_col"):
        where.append(f"{w['suffix_col']} IS NULL")
    if w.get("corr_col"):
        where.append(f"{w['corr_col']} = {w['corr_ok']}")
    wh = " AND ".join(where)
    binx = f"FLOOR(EXTRACT(EPOCH FROM ({t} - TIME '09:30:00')) / {step})::int"
    return (
        f"(SELECT -1 AS bin, {p} AS price FROM {tbl} WHERE {wh} ORDER BY {t} ASC LIMIT 1) "
        f"UNION ALL "
        f"(SELECT DISTINCT ON ({binx}) {binx} AS bin, {p} AS price FROM {tbl} WHERE {wh} "
        f"ORDER BY {binx}, {t} DESC) ORDER BY bin"
    )


def rv_for_day(db, w: dict, symbol: str, date: pd.Timestamp) -> float:
    """RV for one symbol-day, NaN if the table is missing or has too little data."""
    try:
        df = db.raw_sql(day_sql(w, date), params={"sym": symbol})
    except Exception as e:  # missing table (holiday / no data) or permission problem
        msg = str(e).lower()
        if "does not exist" in msg or "relation" in msg or "undefined" in msg:
            return np.nan
        raise
    if df is None or len(df) == 0:
        return np.nan
    anchor = df.loc[df["bin"] == -1, "price"]
    bins = np.full(n_bins(w["freq_minutes"]), np.nan)
    b = df[df["bin"] >= 0]
    bins[b["bin"].astype(int).clip(upper=len(bins) - 1).to_numpy()] = b["price"].to_numpy(float)
    return rv_from_bins(float(anchor.iloc[0]) if len(anchor) else np.nan, bins, w["min_bins"])


def build_rv(db, symbols, dates, out_csv: str | Path, wrds_cfg: dict | None = None,
             checkpoint_every: int = 100, verbose: bool = True) -> pd.DataFrame:
    """Loop over trading days for each symbol, resuming from `out_csv` if it exists.

    The CSV has columns date,asset,rv (the format volreg expects in data.rv_override_path).
    Days already present (even if NaN placeholders were dropped) are re-queried only if missing.
    """
    w = {**DEFAULT_WRDS, **(wrds_cfg or {})}
    out_csv = Path(out_csv)
    done = pd.read_csv(out_csv, parse_dates=["date"]) if out_csv.exists() else pd.DataFrame(columns=["date", "asset", "rv"])
    seen = set(zip(done["asset"], pd.to_datetime(done["date"])))
    rows = done.to_dict("records")
    n_new = 0
    for sym in symbols:
        for d in pd.DatetimeIndex(dates):
            if (sym, d) in seen:
                continue
            rv = rv_for_day(db, w, sym, d)
            if np.isfinite(rv):
                rows.append({"date": d, "asset": sym, "rv": rv})
            seen.add((sym, d))
            n_new += 1
            if n_new % checkpoint_every == 0:
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                if verbose:
                    print(f"[wrds] {sym} {d.date()}  ({len(rows)} rv rows saved)", flush=True)
    res = pd.DataFrame(rows, columns=["date", "asset", "rv"]).sort_values(["asset", "date"])
    res.to_csv(out_csv, index=False)
    return res


def connect(username: str | None = None):
    """Open a WRDS connection (needs `pip install wrds` and a WRDS account; prompts for a password
    unless a ~/.pgpass entry exists)."""
    import wrds
    return wrds.Connection(wrds_username=username) if username else wrds.Connection()
