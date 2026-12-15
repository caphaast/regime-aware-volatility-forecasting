"""Write a SYNTHETIC intraday-RV CSV with limited coverage, to test the robustness workflow offline.

    python scripts/make_synthetic_rv.py --out /tmp/rv_synth.csv --start 2000-01-01 --end 2014-12-31 --from 2003-09-01
"""
import argparse

import pandas as pd

from volreg.synthetic import make_synthetic_market

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--start", default="1999-06-01")
ap.add_argument("--end", default="2025-12-31"); ap.add_argument("--from", dest="cov_from", default="2003-09-01")
ap.add_argument("--assets", nargs="+", default=["SPY"]); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
_, _, rv = make_synthetic_market(a.start, a.end, a.assets, seed=a.seed, return_rv=True)
rows = [pd.DataFrame({"date": s.index, "asset": k, "rv": s.values}) for k, s in rv.items()]
df = pd.concat(rows); df = df[df["date"] >= pd.Timestamp(a.cov_from)]
df.to_csv(a.out, index=False); print(f"wrote {len(df)} rows to {a.out}")
