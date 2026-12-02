# download_taq_rv5.py -- five-minute realized variance for the broad universe of tools/r116, computed on the WRDS server
# from the TAQ millisecond trade files (taqmsec.ctm_<yyyymmdd>), one query per trading day.
# Per stock and day, regular trading hours (09:30 to 16:00 Eastern), trades with no correction (tr_corr = '00') and a
# regular sale condition (the field empty, or only the characters @, blank, F, E, I), price above zero: the last trade price in each
# five-minute interval, preceded by the day's first trade price, gives up to 78 log returns. Returned per stock: the
# sum of their squares (rv5), the number of returns (nb), the largest squared return (mx), the sum of products of
# adjacent returns (ac1; rv5 + 2 * ac1 is the first-order noise-corrected estimate), the first and last prices.
# Symbols are matched to CRSP permnos through the ticker in force on the day (crsp.dsenames). One file per day under
# data/panels/crsp_universe/rv5/, newest day first, so the job can be stopped and restarted; days already there are
# skipped. Needs data/panels/crsp_universe/daily.pkl and a WRDS login file (~/.pgpass) created by the account holder.
# Licensed data: the output stays in data/ and is not committed. About one minute of server time per day.
# Correction of 2026-12-02: the first pull required the sale-condition field to match the pattern and so dropped every
# trade in which the field is empty, which is how an ordinary trade is stored: 91% of trades on a day in June 2006 and
# 15% to 21% on days in 2010, 2015 and 2020. It lost more than half of the stocks before February 2007 (Nasdaq-listed
# names) and changed little for liquid stocks afterwards (median ratio of new to old 1.00, correlation of logs 0.97 to
# 1.00 on three test days). All days were pulled again with the condition above; nothing from the first pull is used.
#   python code/panels/download_taq_rv5.py [workers, default 3] [first day yyyymmdd] [last day yyyymmdd]
#   then        python code/panels/download_taq_rv5.py join
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); OD = os.path.join(UD, "rv5"); os.makedirs(OD, exist_ok=True)
Q = """with t as (select sym_root, floor((extract(epoch from time_m) - 34200) / 300)::int as b, time_m, tr_seqnum, price from taqmsec.ctm_%s where sym_root in ('%s') and sym_suffix is null and time_m >= '09:30:00' and time_m < '16:00:00' and tr_corr = '00' and (tr_scond is null or tr_scond ~ '^[@ FEI]*$') and price > 0),
l as (select distinct on (sym_root, b) sym_root, b, price from t order by sym_root, b, time_m desc, tr_seqnum desc),
f as (select distinct on (sym_root) sym_root, -1 as b, price from t order by sym_root, time_m, tr_seqnum),
u as (select * from l union all select * from f),
r as (select sym_root, b, price, ln(price) - lag(ln(price)) over (partition by sym_root order by b) as dr from u),
r2 as (select sym_root, b, price, dr, lag(dr) over (partition by sym_root order by b) as dr1 from r)
select sym_root, sum(dr * dr) as rv5, count(dr) as nb, max(dr * dr) as mx, sum(dr * dr1) as ac1, (array_agg(price order by b))[1] as p_first, (array_agg(price order by b desc))[1] as p_last from r2 group by sym_root"""
def run(days):
    import wrds
    user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; N = pd.read_pickle(os.path.join(OD, "_names.pkl")); db = None; done = 0
    for day in days:
        fn = os.path.join(OD, "%s.pkl" % day)
        if os.path.exists(fn): continue
        ts = pd.Timestamp(day); n = N[(N.namedt <= ts) & (N.nameendt >= ts)]; err = None
        for attempt in range(3):
            try:
                if db is None: db = wrds.Connection(wrds_username=user)
                q = db.raw_sql(Q % (day, "','".join(sorted(n.ticker.unique())))); break
            except Exception as e:
                err = str(e).split("\n")[0][:160]; q = None
                if "does not exist" in err or "permission denied" in err: break
                try: db.close()
                except Exception: pass
                db = None; time.sleep(30)
        if q is None:
            open(os.path.join(OD, "_failed.log"), "a").write("%s %s\n" % (day, err)); continue
        q = q.merge(n[["permno", "ticker"]], left_on="sym_root", right_on="ticker").drop_duplicates("permno"); q["date"] = ts; q[["permno", "date", "rv5", "nb", "mx", "ac1", "p_first", "p_last"]].to_pickle(fn + ".tmp"); os.replace(fn + ".tmp", fn); done += 1
    return done
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "join":
        fs = sorted(f for f in os.listdir(OD) if f[0] != "_" and f.endswith(".pkl")); D = pd.concat([pd.read_pickle(os.path.join(OD, f)) for f in fs], ignore_index=True)
        for c in ("rv5", "mx", "ac1", "p_first", "p_last"): D[c] = D[c].astype(float)
        D.to_pickle(os.path.join(UD, "taq_rv5.pkl")); print("%d days, %d stocks, %d rows, %s to %s" % (len(fs), D.permno.nunique(), len(D), D.date.min().date(), D.date.max().date())); sys.exit()
    import wrds
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 3; perm = sorted(pd.read_csv(os.path.join(UD, "permnos.csv")).permno.astype(int).unique()); user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
    N = db.raw_sql("select permno, ticker, namedt, nameendt from crsp.dsenames where permno in (%s) and nameendt >= '2006-01-01' and ticker is not null" % ",".join(map(str, perm)), date_cols=["namedt", "nameendt"]); N["permno"] = N.permno.astype(int); N.to_pickle(os.path.join(OD, "_names.pkl")); db.close()
    D = pd.read_pickle(os.path.join(UD, "daily.pkl")); days = [d.strftime("%Y%m%d") for d in sorted(D.date[D.date >= "2006-01-03"].unique())][::-1]; del D; days = [d for d in days if (len(sys.argv) < 3 or d >= sys.argv[2]) and (len(sys.argv) < 4 or d <= sys.argv[3])]; todo = [d for d in days if not os.path.exists(os.path.join(OD, "%s.pkl" % d))]; print("%d trading days, %d to do, %d workers" % (len(days), len(todo), W), flush=True)
    with Pool(W) as pool: print("done", sum(pool.map(run, [todo[i::W] for i in range(W)])), flush=True)
