# download_crsp_universe_2025.py -- the year 2025 for the stocks of code/panels/download_crsp_universe.py, for
# tools/r160_a_year_the_model_has_not_seen.py. The file that script read (crsp.dsf) stops on 31 December 2024; the
# returns of 2025 are in CRSP's newer daily file (crsp.dsf_v2), so this pulls 1 October 2024 to 31 December 2025 from
# the newer file for the same permnos and prints how the last quarter of 2024 compares with what is already stored,
# as a check that the two files give the same return. Nothing already stored is changed.
# Output, in data/panels/crsp_universe/ (licensed; not committed):   daily_2025.pkl   permno, date, ret (percent)
# Announcement dates for 2025 come from the existing script, run as
#   python code/panels/download_ibes_dates.py data/panels/crsp_universe/permnos.csv universe_2025 2025-01-01 2025-12-31
# Needs a WRDS login file (~/.pgpass) created by the account holder.   python code/panels/download_crsp_universe_2025.py
import os, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); out = os.path.join(ROOT, "data", "panels", "crsp_universe"); t0 = time.time()
perm = sorted(pd.read_csv(os.path.join(out, "permnos.csv"), usecols=["permno"]).permno.astype(int).unique())
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
q = db.raw_sql("select permno, dlycaldt as date, dlyret as ret from crsp.dsf_v2 where dlycaldt between '2024-10-01' and '2025-12-31' and permno in (%s)" % ",".join(map(str, perm)), date_cols=["date"]); db.close()
q["permno"] = q.permno.astype(int); q["ret"] = q.ret.astype(float) * 100.0; q = q[np.isfinite(q.ret)].sort_values(["permno", "date"]).reset_index(drop=True)
old = pd.read_pickle(os.path.join(out, "daily.pkl")); old = old[old.date >= "2024-10-01"][["permno", "date", "ret"]]; m = old.merge(q, on=["permno", "date"], how="outer", suffixes=("_old", "_new"), indicator=True); m = m[m.date <= "2024-12-31"]
both = m[m._merge == "both"]; dif = (both.ret_old - both.ret_new).abs()
print("last quarter of 2024: %d rows in both files, %d only in the stored file, %d only in the newer file; absolute difference of the return in percent: median %.6f, 99.9th percentile %.6f, rows above 0.001: %d" % (len(both), int((m._merge == "left_only").sum()), int((m._merge == "right_only").sum()), float(dif.median()), float(dif.quantile(0.999)), int((dif > 1e-3).sum())), flush=True)
q.to_pickle(os.path.join(out, "daily_2025.pkl")); y = q[q.date >= "2025-01-01"]
print("%d of %d permnos have a return in 2025, %d rows, %s to %s; wrote data/panels/crsp_universe/daily_2025.pkl; %.0fs" % (y.permno.nunique(), len(perm), len(y), y.date.min().date(), y.date.max().date(), time.time() - t0), flush=True)
