# download_optionm_sp500.py -- daily at-the-money implied volatility of the standardized 10-, 30- and 60-day options for
# the S&P 500 firms with a return on every day from 2005 to 2024 (OptionMetrics via WRDS), for tools/r107.
# The mean of the call and the put of each maturity at each close. Needs data/panels/sp500/daily.pkl
# (code/panels/download_sp500.py) and a WRDS login file (~/.pgpass) created by the account holder. Licensed data: the
# output stays in data/ and is not committed.   python code/panels/download_optionm_sp500.py
import os, sys, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); t0 = time.time(); out = os.path.join(ROOT, "data", "panels", "sp500", "optionm_iv.pkl")
D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D = D[(D.date >= "2005-01-03") & np.isfinite(D.ret)]; nd = D.date.nunique(); full = D.groupby("permco")["date"].nunique(); full = set(full.index[full == nd])
P = D[D.permco.isin(full)].groupby("permno").agg(permco=("permco", "first"), cap=("cap", "mean")).reset_index(); perm = sorted(P.permno.astype(int)); print("%d firms with a return on every day, %d share classes" % (len(full), len(perm)), flush=True)
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
lk = db.raw_sql("select secid, permno, sdate, edate, score from wrdsapps_link_crsp_optionm.opcrsphist where permno in (%s)" % ",".join(map(str, perm)), date_cols=["sdate", "edate"]); lk = lk[lk.score <= 2]; lk["permno"] = lk.permno.astype(int)
print("linked share classes: %d of %d; secids %d" % (lk.permno.nunique(), len(perm), lk.secid.nunique()), flush=True); secs = ",".join(str(int(s)) for s in lk.secid.unique()); parts = []
for yr in range(2004, 2025):
    q = db.raw_sql("select secid, date, days, avg(impl_volatility) as iv from optionm.stdopd%d where secid in (%s) and days in (10, 30, 60) and impl_volatility > 0 group by secid, date, days" % (yr, secs), date_cols=["date"]); parts.append(q); print(yr, len(q), "%.0fs" % (time.time() - t0), flush=True)
db.close(); O = pd.concat(parts); O["iv"] = O["iv"].astype(float); O["days"] = O["days"].astype(int); O = O.pivot_table(index=["secid", "date"], columns="days", values="iv").reset_index(); O.columns = ["secid", "date"] + ["iv%d" % int(c) for c in O.columns[2:]]
O = O.merge(lk[["secid", "permno", "sdate", "edate"]], on="secid"); O = O[(O.date >= O.sdate) & (O.date <= O.edate)].merge(P, on="permno")
O = O.sort_values(["permco", "date", "cap"]).drop_duplicates(["permco", "date"], keep="last")[["permco", "permno", "date"] + [c for c in ("iv10", "iv30", "iv60") if c in O.columns]]   # one share class per firm and day: the larger
O.to_pickle(out); print("%d firm-days, %d firms, %s to %s; share with a 30-day value %.3f; wrote %s" % (len(O), O.permco.nunique(), O.date.min().date(), O.date.max().date(), float(O.iv30.notna().mean()), os.path.relpath(out, ROOT)))
