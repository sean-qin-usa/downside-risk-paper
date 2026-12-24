# download_crsp_leavers.py -- the stocks that the universe rule of download_crsp_universe.py leaves out only because
# they did not live long enough after 2015, for tools/r151. The rule there: ordinary common shares on NYSE, NYSE
# American or NASDAQ on the last trading day of 2015, a closing price of at least 5 dollars that day, at least 1,500
# daily returns from 2005 to 2015 and at least 500 from 2016 to 2024. Here: the same, with fewer than 500 returns
# from 2016 to 2024 (and at least one).
# Output, in data/panels/crsp_universe/ (licensed; not committed):
#   daily_leavers.pkl    permno, date, ret (percent), cap (price times shares, thousands)
#   permnos_leavers.csv  permno, date, ret -- the list that code/panels/download_ibes_dates.py reads
#   leavers_delist.csv   permno, dlstdt, dlstcd, dlret (percent) -- the CRSP delisting record of each
# Needs a WRDS login file (~/.pgpass) created by the account holder.   python code/panels/download_crsp_leavers.py
import os, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); out = os.path.join(ROOT, "data", "panels", "crsp_universe"); os.makedirs(out, exist_ok=True); t0 = time.time()
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
C = db.raw_sql("select permno, sum(case when date < '2016-01-01' then 1 else 0 end) as npre, sum(case when date >= '2016-01-01' then 1 else 0 end) as npost from crsp.dsf where date between '2005-01-01' and '2024-12-31' and ret is not null group by permno")
last = db.raw_sql("select max(date) as d from crsp.dsf where date between '2015-12-01' and '2015-12-31'", date_cols=["d"]).d.iloc[0]
E = db.raw_sql("select a.permno, abs(a.prc) as prc from crsp.dsf a join crsp.dsenames b on a.permno = b.permno and a.date between b.namedt and b.nameendt where a.date = '%s' and b.shrcd in (10, 11) and b.exchcd in (1, 2, 3)" % str(last.date()))
C = C.merge(E, on="permno"); rule = (C.npre >= 1500) & (C.prc >= 5); print("meet the rule but for the returns after 2015: %d; of these with 500 or more: %d" % (int(rule.sum()), int((rule & (C.npost >= 500)).sum())), flush=True)
C = C[rule & (C.npost < 500) & (C.npost >= 1)]; perm = sorted(C.permno.astype(int)); ps = ",".join(map(str, perm)); print("%d stocks with 1 to 499 returns after 2015; %.0fs" % (len(perm), time.time() - t0), flush=True); parts = []
for yr in range(2005, 2025):
    q = db.raw_sql("select permno, date, ret, abs(prc) * shrout as cap from crsp.dsf where date between '%d-01-01' and '%d-12-31' and permno in (%s)" % (yr, yr, ps), date_cols=["date"]); parts.append(q); print(yr, len(q), "%.0fs" % (time.time() - t0), flush=True)
X = db.raw_sql("select permno, dlstdt, dlstcd, dlret from crsp.dsedelist where permno in (%s)" % ps, date_cols=["dlstdt"]); db.close()
D = pd.concat(parts, ignore_index=True); D["permno"] = D.permno.astype(int); D["ret"] = D.ret.astype(float) * 100.0; D["cap"] = D.cap.astype(float); D = D[np.isfinite(D.ret)].sort_values(["permno", "date"]).reset_index(drop=True)
X["permno"] = X.permno.astype(int); X["dlret"] = X.dlret.astype(float) * 100.0; X = X[X.dlstdt >= "2016-01-01"].sort_values(["permno", "dlstdt"]).groupby("permno").head(1)
D.to_pickle(os.path.join(out, "daily_leavers.pkl")); D.groupby("permno").head(1)[["permno", "date", "ret"]].to_csv(os.path.join(out, "permnos_leavers.csv"), index=False); X.to_csv(os.path.join(out, "leavers_delist.csv"), index=False)
print("%d stocks, %d rows, %s to %s; %d with a delisting record after 2015; wrote data/panels/crsp_universe/" % (D.permno.nunique(), len(D), D.date.min().date(), D.date.max().date(), len(X)))
