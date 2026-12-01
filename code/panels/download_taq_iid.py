# download_taq_iid.py -- a daily realized measure for the broad universe of tools/r116, from the WRDS Intraday Indicators
# (TAQ millisecond; taqmsec.wrds_iid_<year>): the intraday variance of trade prices and of quote midpoints (ivol_t,
# ivol_q, per second of the trading session), the session's high, low, open and close. Symbols are matched to CRSP
# permnos through the ticker in force on the day (crsp.dsenames). Needs data/panels/crsp_universe/daily.pkl and a WRDS
# login file (~/.pgpass) created by the account holder. Licensed data: the output stays in data/ and is not committed.
#   python code/panels/download_taq_iid.py
import os, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); out = os.path.join(ROOT, "data", "panels", "crsp_universe", "taq_iid.pkl"); t0 = time.time()
perm = sorted(pd.read_csv(os.path.join(ROOT, "data", "panels", "crsp_universe", "permnos.csv")).permno.astype(int).unique()); user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
N = db.raw_sql("select permno, ticker, namedt, nameendt from crsp.dsenames where permno in (%s) and nameendt >= '2003-01-01' and ticker is not null" % ",".join(map(str, perm)), date_cols=["namedt", "nameendt"]); N["permno"] = N.permno.astype(int); tk = "','".join(sorted(N.ticker.unique())); parts = []
for yr in range(2006, 2025):   # the account's subscription starts in 2006 (2003-2005 are refused)
    q = db.raw_sql("select date, sym_root, sym_suffix, ivol_t, ivol_q, price_high_m, price_low_m, oprc, cprc from taqmsec.wrds_iid_%d where sym_root in ('%s') and sym_suffix is null" % (yr, tk), date_cols=["date"])
    q = q.merge(N, left_on="sym_root", right_on="ticker"); q = q[(q.date >= q.namedt) & (q.date <= q.nameendt)][["permno", "date", "ivol_t", "ivol_q", "price_high_m", "price_low_m", "oprc", "cprc"]].drop_duplicates(["permno", "date"]); parts.append(q); print(yr, len(q), "%.0fs" % (time.time() - t0), flush=True)
db.close(); D = pd.concat(parts, ignore_index=True)
for c in D.columns[2:]: D[c] = D[c].astype(float)
D.to_pickle(out); print("%d stocks, %d rows, %s to %s; share with a trade-price variance %.3f" % (D.permno.nunique(), len(D), D.date.min().date(), D.date.max().date(), float(D.ivol_t.notna().mean())))
