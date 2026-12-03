# download_optionm_chain_sp500.py -- implied volatility from the option chain itself at the close before each reaction
# day, for the S&P 500 firms of r107 that are among the 1,830 stocks (OptionMetrics via WRDS), for tools/r139.
# The standardized 30- and 60-day volatilities of download_optionm_sp500.py are interpolations between expiries. Here,
# for every reaction day of the model's rows (data/panels/crsp_universe/r116rows.npz) and the close before it, the two
# nearest listed expiries on or after the reaction day; for each expiry the mean implied volatility of the call and
# the put whose delta is nearest 0.5 (among deltas of 0.3 to 0.7), and the calendar days to it. The same rule as
# code/panels/download_optionm_earnings.py, on more firms and from 2005.
# Needs a WRDS login file (~/.pgpass) created by the account holder. Licensed data: the output stays in data/ and is
# not committed.   python code/panels/download_optionm_chain_sp500.py
import os, sys, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); t0 = time.time(); out = os.path.join(ROOT, "data", "panels", "sp500", "optionm_chain.pkl")
Z = np.load(os.path.join(ROOT, "data", "panels", "crsp_universe", "r116rows.npz"), allow_pickle=True); names = Z["names"].astype(np.int64); nid, dd, typ = Z["nid"], Z["d"], Z["typ"]
S = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "optionm_iv.pkl")); perm = sorted(set(S.permno.astype(np.int64)) & set(names)); rr = np.flatnonzero((typ == 0) & np.isin(names[nid], perm)); rr = rr[(rr > 0) & (nid[np.maximum(rr - 1, 0)] == nid[rr])]
day = lambda x: pd.to_datetime(np.asarray(x).astype("int64"), unit="D"); ev = pd.DataFrame({"permno": names[nid[rr]], "rdate": day(dd[rr]), "pdate": day(dd[rr - 1])}); print("%d share classes, %d reaction days" % (len(perm), len(ev)), flush=True)
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
lk = db.raw_sql("select secid, permno, sdate, edate, score from wrdsapps_link_crsp_optionm.opcrsphist where permno in (%s)" % ",".join(map(str, perm)), date_cols=["sdate", "edate"]); lk = lk[lk.score <= 2]; lk["permno"] = lk.permno.astype(np.int64)
ev = ev.merge(lk[["secid", "permno", "sdate", "edate"]], on="permno"); ev = ev[(ev.pdate >= ev.sdate) & (ev.pdate <= ev.edate)]; ch = []
for yr in sorted(ev.pdate.dt.year.unique()):
    e = ev[ev.pdate.dt.year == yr]; vals = ",".join("(%d,'%s'::date)" % (int(s_), str(d_.date())) for s_, d_ in zip(e.secid, e.pdate))
    q = db.raw_sql("select o.secid, o.date as pdate, o.exdate, o.cp_flag, o.delta, o.impl_volatility as iv from optionm.opprcd%d o join (values %s) as e(secid,date) on o.secid=e.secid and o.date=e.date where o.impl_volatility is not null and abs(o.delta) between 0.3 and 0.7 and o.exdate - o.date between 1 and 200" % (yr, vals), date_cols=["pdate", "exdate"])
    q["iv"] = q["iv"].astype(float); q["dist"] = (q["delta"].astype(float).abs() - 0.5).abs(); q = q.sort_values("dist").groupby(["secid", "pdate", "exdate", "cp_flag"], as_index=False).first(); ch.append(q); print(yr, len(e), len(q), "%.0fs" % (time.time() - t0), flush=True)
db.close(); ch = pd.concat(ch).groupby(["secid", "pdate", "exdate"], as_index=False).agg(iv=("iv", "mean"), legs=("iv", "size")); ch = ch.merge(ev[["secid", "pdate", "rdate", "permno"]], on=["secid", "pdate"]); ch = ch[ch.exdate >= ch.rdate].sort_values(["permno", "rdate", "exdate"])
ch["T"] = (ch.exdate - ch.pdate).dt.days; ch["k"] = ch.groupby(["permno", "rdate"]).cumcount(); w1 = ch[ch.k == 0].set_index(["permno", "rdate"]); w2 = ch[ch.k == 1].set_index(["permno", "rdate"]); key = pd.MultiIndex.from_arrays([ev.permno, ev.rdate])
E = ev[["permno", "rdate", "pdate"]].copy(); E["iv1"] = w1.iv.reindex(key).values; E["T1"] = w1["T"].reindex(key).values; E["legs1"] = w1.legs.reindex(key).values; E["iv2"] = w2.iv.reindex(key).values; E["T2"] = w2["T"].reindex(key).values; E = E.drop_duplicates(["permno", "rdate"])
E.to_pickle(out); print("reaction days %d; with the nearest expiry %d (%.3f), with two %d (%.3f); median days to the nearest expiry %.0f; wrote %s" % (len(E), E.iv1.notna().sum(), E.iv1.notna().mean(), E.iv2.notna().sum(), E.iv2.notna().mean(), E.T1.median(), os.path.relpath(out, ROOT)))
