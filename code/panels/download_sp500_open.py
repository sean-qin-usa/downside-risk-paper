# download_sp500_open.py -- opening and closing prices for the S&P 500 firms with a return on every day from 2005 to
# 2024 (CRSP daily file via WRDS), to split each daily return into its overnight and trading-session parts (tools/r115).
# Needs data/panels/sp500/daily.pkl (code/panels/download_sp500.py) and a WRDS login file (~/.pgpass) created by the
# account holder. Licensed data: the output stays in data/ and is not committed.   python code/panels/download_sp500_open.py
import os, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); t0 = time.time(); out = os.path.join(ROOT, "data", "panels", "sp500", "openclose.pkl")
D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D = D[(D.date >= "2005-01-03") & np.isfinite(D.ret)]; nd = D.date.nunique(); full = D.groupby("permco")["date"].nunique(); full = set(full.index[full == nd]); perm = sorted(D[D.permco.isin(full)].permno.astype(int).unique())
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
O = db.raw_sql("select permno, date, openprc, prc from crsp.dsf where date between '2004-01-01' and '2024-12-31' and permno in (%s)" % ",".join(map(str, perm)), date_cols=["date"]); db.close()
O["permno"] = O.permno.astype(int); O["openprc"] = O.openprc.astype(float).abs(); O["prc"] = O.prc.astype(float).abs(); O.to_pickle(out)
print("%d share classes, %d rows, %s to %s; share with an opening price %.4f; %.0fs" % (O.permno.nunique(), len(O), O.date.min().date(), O.date.max().date(), float((O.openprc > 0).mean()), time.time() - t0))
