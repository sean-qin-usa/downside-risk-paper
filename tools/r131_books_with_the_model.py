# r131: the books of r106 with the model's announcement variance in place of one fixed ratio per name.
#
# r106 measured what the dates are worth to a book of S&P 500 names: each reporting name's variance was raised by a
# ratio measured before 2016 (the same for every name and every quarter), times the name's 63-day variance. The model
# has since been written and estimated (r122) and given a common level and a scale term (r127), and the books have not
# been given either. Here the books, the draws, the hedge and the scoring are r106's, by its code, and only the
# announcement variance of a name on a scheduled day changes:
#   fixed ratio       r106: (kappa_0 - 1) or (kappa_1 - 1) times the name's 63-day variance (kappas pooled, pre-2016)
#   model of r122     J_t on the reaction day and (kappa_1 - 1) h_t on the day after, from the saved rows of r122
#   model of r127     the same with the announcement variance of r127 (second run, daily clocks re-estimated)
# The books are drawn from the S&P 500 firms of r106 that are also among the 1,830 stocks of r116 (a firm with several
# share classes is matched through any of them), so the first row is r106 on a subset and is a check.
# The model's numbers were estimated on the 1,830 stocks before 2016; nothing is fitted at the book level.
#
# Written on 2026-12-03. Known beforehand: all of r106 (hedged books gain 5.4%, 4.1%, 2.3%, 2.0%, 1.2% and 1.8% at 10,
# 20, 50, 100, 200 and 400 names at 2.5%; long-only nothing from 20 names; on the heaviest 5% of days the plain VaR of
# a hedged book is breached on 6% to 11% of days and the informed one on 2% to 3%), and r127 on single stocks.
# A code test with two draws per size was seen before the predictions were committed (hedged gains at 2.5% of 1.1% to
# 6.3% with the fixed ratio and 2.2% to 5.3% with the model of r127, 12 books a cell, too few to rank the three);
# the predictions below were written before that test and were not changed after it.
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  B1. (check) With the fixed ratio the hedged gains at 2.5% are within 0.5 points of r106's at each of 10, 20, 50 and
#      100 names (the subset of firms differs, so the draws differ).
#  B2. Long-only books of 20 names or more: the gain is between -0.3% and +0.3% for every announcement variance.
#  B3. Hedged books: with the model of r127 the gain at 2.5% is higher than with the fixed ratio at every size from 10
#      to 200 names, by 0.1 to 1.2 points.
#  B4. Hedged books: the model of r127 gains at least as much as the model of r122 at four or more of the sizes 10, 20,
#      50, 100, 200, and the difference is under 0.4 points at each.
#  B5. Hedged books, heaviest 5% of days: with the model of r127 the VaR is breached on 2.0% to 3.6% of them at every
#      size from 10 to 200.
# How to read it. If B3 holds the model's announcement variance is worth more to a book than a fixed ratio, and the
# portfolio table of the paper is restated with it. If it does not, a book averages over firms and seasons and the
# fixed ratio is enough there; the paper then says the model matters for single names and not for books.
# Usage: python tools/r131_books_with_the_model.py    (needs data/panels/sp500/, data/panels/earnings_ibes_sp500/, and
#        r116rows.npz, r122rows.npz, r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r106_sp500_hedged_books as B6
ROOT = B6.ROOT; OUTD = os.environ.get("R131_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r131"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = B6.AL; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
VAR = ("fixed ratio", "model of r122", "model of r127"); EXS = {}
def book(job):
    tag, kind, N, seed = job; B6.G["EX"] = EXS[tag]; r = B6.book((kind, N, seed))
    if r is not None: r["tag"] = tag
    return r
if __name__ == "__main__":
    # ---- the firm-by-day tables, as r106
    D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D["capl"] = D.groupby("permno")["cap"].shift(1); D = D[np.isfinite(D.ret) & np.isfinite(D.capl) & (D.capl > 0)]
    D["rc"] = D.ret * D.capl; Fm = D.groupby(["date", "permco"]).agg(rc=("rc", "sum"), capl=("capl", "sum")).reset_index(); Fm["ret"] = Fm.rc / Fm.capl
    R = Fm.pivot(index="date", columns="permco", values="ret"); dates = R.index; firms = R.columns.values; R = R.values; T, M0 = R.shape
    ED = os.path.join(ROOT, "data", "panels", "earnings_ibes_sp500"); pc = D.groupby("permco")["permno"].unique(); F0 = np.zeros((T, M0)); F1 = np.zeros((T, M0))
    for j, f in enumerate(firms):
        a = sorted(set(s for p in pc[f] if os.path.exists(os.path.join(ED, "%d.csv" % p)) for s in pd.read_csv(os.path.join(ED, "%d.csv" % p))["announcement"].astype(str)))
        if a: F0[:, j], F1[:, j] = B6.cal_flags(pd.Series(a), dates)
    F1 = F1 * (F0 == 0); use = np.asarray(dates >= B6.START); full = np.flatnonzero(np.isfinite(R[use]).all(0)); S2 = np.full((T, len(full)), np.nan)
    for c, j in enumerate(full):
        o = np.flatnonzero(np.isfinite(R[:, j]) & (F0[:, j] == 0) & (F1[:, j] == 0)); S2[:, c] = pd.Series(R[o, j] ** 2, index=o).rolling(63, min_periods=40).mean().reindex(np.arange(T)).ffill().shift(1).values
    okv = np.isfinite(S2[use]).all(0); full = full[okv]; S2 = S2[:, okv]; Rf, F0f, F1f, S2f = R[use][:, full], F0[use][:, full], F1[use][:, full], S2[use]; du = dates[use]; pre = np.asarray(du < B6.TEST0); te = ~pre
    # ---- the model's announcement variance by firm and day, from the saved rows (dates as days since 1970)
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); names = A["names"]; nid, dd, typ = A["nid"], A["d"], A["typ"]; dayno = ((du.values.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64)); dpos = pd.Series(np.arange(len(du)), index=dayno)
    rowsets = {"model of r122": np.load(os.path.join(UD, "r122rows.npz")), "model of r127": np.load(os.path.join(UD, "r127rows_wide.npz"))}; XR = os.environ.get("R131_EXTRA_ROWS")   # r136: R131_EXTRA_ROWS=r134rows.npz adds the model with the day-after share
    if XR: rowsets["model with the day-after share"] = np.load(os.path.join(UD, XR)); VAR = VAR + ("model with the day-after share",)
    EXm = {k: np.zeros(Rf.shape) for k in rowsets}; inm = np.zeros(len(full), bool); k1 = {}
    for k, Wr in rowsets.items():
        v = Wr["v"].astype(float); h = Wr["h"].astype(float); ex = np.where(typ != 2, v - h, 0.0); k1[k] = round(float(np.median((v / h)[typ == 1])), 3)
        for c, j in enumerate(full):
            ii = [int(np.flatnonzero(names == p)[0]) for p in pc[firms[j]] if p in set(names.tolist())]
            if not ii: continue
            m = nid == ii[0]; t_ = dpos.reindex(dd[m]).values; ok = np.isfinite(t_); EXm[k][t_[ok].astype(int), c] = ex[m][ok]; inm[c] = True
    lg("%d S&P 500 firms with a full history, %d of them among the 1,830 stocks" % (len(full), int(inm.sum()))); keep = np.flatnonzero(inm); Rf, F0f, F1f, S2f = Rf[:, keep], F0f[:, keep], F1f[:, keep], S2f[:, keep]; M = len(keep)
    U = Rf ** 2 / S2f; base = float(U[pre][(F0f[pre] == 0) & (F1f[pre] == 0)].mean()); k0 = float(U[pre][F0f[pre] == 1].mean() / base); kk1 = float(U[pre][F1f[pre] == 1].mean() / base); rm = Rf.mean(1)
    EXS["fixed ratio"] = S2f * ((k0 - 1) * F0f + (kk1 - 1) * F1f)
    for k in rowsets: EXS[k] = EXm[k][:, keep]
    B6.G.update(R=Rf, pre=pre, rm=rm, EX=EXS["fixed ratio"]); agree = float(((EXS["model of r127"] > 0) == (EXS["fixed ratio"] > 0)).mean()); K = int(os.environ.get("R131_DRAWS", "40")); SZ = [n for n in (10, 20, 50, 100, 200, 400) if n < M]
    jobs = [(tag, kind, N, s) for tag in VAR for kind in ("long", "hedged", "long-short") for N in SZ for s in range(K)]; lg("kappa %.2f and %.2f on this subset; scheduled days agree with the model's rows on %.4f of firm-days; %d books" % (k0, kk1, agree, len(jobs)))
    with Pool(int(os.environ.get("R131_WORKERS", "10"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": "S&P 500 members with a return on every day 2005-2024 that are among the 1,830 stocks of r116", "predictions_written_before_run": "see the script header (B1-B5)", "firms": M, "test_days": int(te.sum()), "variance_ratio_pre_test_fixed": {"reaction day": round(k0, 2), "day after": round(kk1, 2)}, "share of firm-days on which the two calendars agree": round(agree, 4),
           "mean announcement variance on test reaction days relative to the fixed ratio's": {k: round(float(EXS[k][te][F0f[te] == 1].mean() / EXS["fixed ratio"][te][F0f[te] == 1].mean()), 3) for k in rowsets}, "books": {}}
    for tag in VAR:
        OUT["books"][tag] = {}
        for kind in ("long", "hedged", "long-short"):
            OUT["books"][tag][kind] = {}
            for N in SZ:
                rr = [r for r in res if r["tag"] == tag and r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), "variance_share_test": round(float(np.mean([r["share_test"] for r in rr])), 4)}
                for a in AL:
                    g = np.array([r[str(a)]["gain"] for r in rr]); row[str(a)] = {"gain_pct": round(float(g.mean()), 3), "se_across_books": round(float(g.std() / math.sqrt(len(g))), 3), "share_of_books_with_gain": round(float((g > 0).mean()), 2), **{k_: round(float(np.mean([r[str(a)][k_] for r in rr])), 2) for k_ in ("breach_top5_plain", "breach_top5_informed", "breach_plain", "breach_informed")}}
                OUT["books"][tag][kind][str(N)] = row
            lg("%-14s %-10s gain at 2.5%%: %s | heaviest days informed: %s" % (tag, kind, {N: OUT["books"][tag][kind][str(N)]["0.025"]["gain_pct"] for N in SZ}, {N: OUT["books"][tag][kind][str(N)]["0.025"]["breach_top5_informed"] for N in SZ}))
    # paired differences: the same draws under each announcement variance
    OUT["paired, the model of r127 less the fixed ratio, gain in points"] = {}; OUT["paired, the model of r127 less the model of r122, gain in points"] = {}; PAIRED = [("paired, the model of r127 less the fixed ratio, gain in points", "model of r127", "fixed ratio"), ("paired, the model of r127 less the model of r122, gain in points", "model of r127", "model of r122")]
    if XR: PAIRED += [("paired, the model with the day-after share less the model of r127, gain in points", "model with the day-after share", "model of r127"), ("paired, the model with the day-after share less the fixed ratio, gain in points", "model with the day-after share", "fixed ratio")]; OUT[PAIRED[2][0]] = {}; OUT[PAIRED[3][0]] = {}
    for kind in ("hedged", "long-short"):
        for lab, t1, t2 in PAIRED:
            OUT[lab][kind] = {}
            for N in SZ:
                for a in AL:
                    d1 = {r["N"] * 0 + i: r for i, r in enumerate([r for r in res if r["tag"] == t1 and r["kind"] == kind and r["N"] == N])}; d2 = [r for r in res if r["tag"] == t2 and r["kind"] == kind and r["N"] == N]
                    if len(d1) == len(d2): df = np.array([d1[i][str(a)]["gain"] - d2[i][str(a)]["gain"] for i in range(len(d2))]); OUT[lab][kind]["%d names, %s" % (N, a)] = {"mean": round(float(df.mean()), 3), "t": round(float(df.mean() / (df.std() / math.sqrt(len(df)))), 2)}
    # ---- S. ADDED AFTER THE RESULTS WERE SEEN (B5 failed: with the model of r127 the hedged books' VaR is breached on
    # fewer than 2% of the heaviest days at three sizes). Is the model's single-name VaR too wide for these firms, which
    # are larger than the average of the 1,830? Their own reaction days, 2016 to 2024, from the saved rows; nothing fitted.
    from scipy import stats as _st
    sub = np.zeros(int(nid.max()) + 1, bool); nm = set(names.tolist())
    for j in full[keep]:
        for p_ in pc[firms[j]]:
            if p_ in nm: sub[int(np.flatnonzero(names == p_)[0])] = True; break
    yy = A["y"].astype(float); tem = A["te"]; r0 = typ == 0; OUT["S, single names on their reaction days 2016-2024 (added after the results)"] = {}
    for lab, msk in (("the S&P 500 firms of the books", sub[nid]), ("the other stocks of the 1,830", ~sub[nid])):
        o_ = {"stocks": int(len(np.unique(nid[msk]))), "reaction days": int((msk & tem & r0).sum())}
        for k, Wr in rowsets.items():
            v = Wr["v"].astype(float); mu_ = Wr["mu"].astype(float); nu_ = Wr["nu"].astype(float); z = (yy - mu_) / np.sqrt(v); c_ = msk & tem & r0
            o_[k] = {"breach_pct 2.5%": round(100 * float((z <= _st.t.ppf(0.025, nu_) / np.sqrt(nu_ / (nu_ - 2)))[c_].mean()), 2), "breach_pct 1%": round(100 * float((z <= _st.t.ppf(0.01, nu_) / np.sqrt(nu_ / (nu_ - 2)))[c_].mean()), 2), "upper 2.5%": round(100 * float((z >= -_st.t.ppf(0.025, nu_) / np.sqrt(nu_ / (nu_ - 2)))[c_].mean()), 2), "mean z^2": round(float((z ** 2)[c_].mean()), 3), "mean z^2 before 2016": round(float((z ** 2)[msk & ~tem & r0].mean()), 3)}
        OUT["S, single names on their reaction days 2016-2024 (added after the results)"][lab] = o_
    lg("S: %s" % json.dumps(OUT["S, single names on their reaction days 2016-2024 (added after the results)"]))
    json.dump(OUT, open(os.path.join(OUTD, "universe_day_after.json" if XR else "universe.json"), "w"), indent=1); lg("paired: %s" % json.dumps({k: v for k, v in OUT.items() if k.startswith("paired")})); lg("wrote the result file")
