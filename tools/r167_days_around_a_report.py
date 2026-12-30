# r167_days_around_a_report.py -- THE DAYS AROUND A REPORT: ARE THE DATES RIGHT, AND HOW LONG DOES ANNOUNCEMENT RISK LAST?
#
# Why. Section 84 found the model's 2.5% VaR breached on 3.4% of the days before a reaction day and on 4.2%, 3.1%
# and 2.9% of the second, third and fourth days after it. Two explanations were left open. One is that the dates
# are wrong: every reaction day in this project comes from one record, the I/B/E/S date and time, and a report
# dated a day late for one report in twenty-five would put a reaction day's return on "the day before". The other
# is that the model is wrong: it gives the day after a multiple and every later day none. A split made on
# 30 December, outside the record, pointed at the second (the excess is in every year, in both tails and in the
# centre of the distribution; it is there for reports stamped before the open and after the close alike) but used
# the same I/B/E/S record, so it could not test the first. This run tests the first with three records that do not
# come from I/B/E/S, and then estimates the second.
#
# The three records (code/panels/download_report_times.py; nothing in it is compared):
#   the newswire: Dow Jones news flashes and press releases about the firm's results (RavenPack's Dow Jones edition,
#     relevance 100, earnings and revenue stories other than guidance, opinion, same-store sales, volumes and
#     interest income), to the millisecond. The report's newswire time is the first such story on the day, within
#     three calendar days of the I/B/E/S date, that has the most of them;
#   the filing: the time EDGAR accepted the firm's 8-K with Item 2.02, the nearest within ten days. A filing may
#     follow the release by hours or days, so it bounds the release from above: only a filing BEFORE the I/B/E/S
#     reaction day says anything;
#   Compustat's report date (rdq), a date without a time.
# Each is turned into a reaction day by the rule used for I/B/E/S: the first trading day on which the market can
# respond, the next one if the time is 16:00 or later. The matching rule was settled on reports before 2016 only.
#
# What is done. Rows: r116's, with 2025 appended as r160 did; the paper's model from r157's routine (it must
# reproduce the paper's estimates).
#  PART A, the dates. For 2005-2015, 2016-2024 and 2025: how often each record is found and whether its reaction day
#   is earlier than, the same as or later than I/B/E/S's. A report is CONFIRMED when the newswire gives the same
#   reaction day and no filing was accepted before it. By class of report: GARCH-t's and the model's breach rates
#   on the days around it.
#  PART B, the anatomy, confirmed reports of 2016-2024, days -3 to +6: the model's lower-tail and upper-tail breach
#   rates, the share of returns inside its central 50% band and its mean squared standardized return, each beside
#   the same quantity for other stocks on the same date that are not within ten days before or twenty after a
#   report of their own. The same by third of the absolute standardized reaction-day return and by whether the
#   report came before the open or after the close (reported, no prediction).
#  PART C, a short decay. The model gives the day after the variance kappa_1 h. The extension gives day k after a
#   report (1 + c d^(k-1)) h for k = 1 to 10 and the day before a reaction day (1 + b) h:
#     E1  the decay alone (c, d in place of kappa_1);     E2  the decay and the day before (c, d, b): the main form;
#     E3  five free multiples, for the day before and days 1 to 4 after, as a check that the decay is not a
#         restriction that matters.
#   The day before needs the date two evenings ahead, which the schedule gives. Estimated on rows before 2016 by
#   the paper's alternation: the pooled numbers by likelihood given every stock's daily clock (each clock run
#   again at every trial value); each stock's clock again given them; the five numbers of the announcement
#   variance again; the pooled numbers again. Scored on 2016-2024 and on 2025: breach rates on days -1 to +4, the
#   reaction day, all days; the quantile loss against GARCH-t and against the paper's model.
#  PART D, another calendar. Every report whose newswire reaction day is one or two trading days before I/B/E/S's
#   is moved to it, the model is estimated again from the first pass on that calendar, and scored.
#
# What the code test showed (R167_MAXN=40: the first 40 stocks, the extension estimated on them alone, nothing of
# Part A, B or D computed and no result file written; run after the predictions below were written and before they
# were committed): the routine runs, this script's filter reproduces the routine's variances (99th percentile of
# the relative difference 0.0003), and the pooled likelihood has an interior maximum. For those 40 stocks it
# printed E2's numbers (c 0.65, d 0.56, b 0.26) and E3's (0.60, 0.45, 0.16, 0.10 for days one to four after and
# 0.26 for the day before), which bears on X2 and X0. Nothing in the predictions was changed.
#
# A fault and its repair (30 December, after the predictions below were committed and pushed). The first full run
# estimated the three forms and then stopped in the step that reads the filings: a filter was applied to the file
# before the times were attached to it, so the lengths differed (the line for Compustat's date had the same fault).
# The repair attaches the time first. The newswire is now joined to the reports by day and not every story-day of a
# stock to every report (the same pairs, less memory), and the estimates are written to a checkpoint so that a fault
# in the scoring does not cost the estimation again. The matching step was then run alone on all the data; it
# reproduced the figures for reports before 2016 given below and printed, for the three periods together, that the
# newswire is found for 97.9% of reports, a filing for 95.6% and Compustat's date for 99.0%, which bears on the
# first clauses of T1 and T2. Neither the predictions nor the specification was changed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-30). Known beforehand: the results note to Section 85 (Section 84:
# the model breached on 3.38% of days before, 3.47% of days after, 4.15%, 3.13% and 2.87% of days two to four after,
# in windows with one report; r160: in 2025 the model is breached on 2.51% of reaction days and 3.74% of days
# after and gains 10.17% over GARCH-t); the split named above (by year the rate on day +2 is 2.7% to 5.2% and on
# day -1 2.6% to 4.8%; on day +2 the upper 2.5% tail is breached on 4.3% and the central band holds 43.3%; the mean
# squared standardized return is 1.28, 0.99, 1.23, 1.41, 1.16, 1.11 on days -1 to +4 against 1.08 to 1.14 for other
# stocks on the same dates); and, from reports before 2016 only, that the newswire is found for 97.7% of reports and
# its first story is within six minutes of the I/B/E/S time for 86.7%, earlier for 9.6% and later for 3.7%; that a
# filing is found within ten days for 94.8%, accepted more than six minutes before the I/B/E/S time for 7.3%; and
# that rdq is the I/B/E/S date for 97.5%, the day before for 0.8% and the day after for 0.9%. Not computed in any
# form: the reaction day any record implies, in any period; anything from these records for 2016 to 2025; the
# model's errors around reports before 2016 or in 2025; any form of the extension.
#  T1. 2016-2024: the newswire is found for at least 95% of reports. Where found, its reaction day is I/B/E/S's for
#      at least 93%, earlier for 1.5% to 5% and later for 0.3% to 2.5%.
#  T2. A filing is found for at least 93%; where found it implies an earlier reaction day than I/B/E/S for 1% to 5%
#      and a later one, which says nothing, for 12% to 35%.
#  T3. The dates do not explain the excess. For confirmed reports of 2016-2024 the model's 2.5% VaR is breached on
#      at least 3.1% of days before and at least 3.9% of second days after: confirming the date takes less than 0.3
#      points off either rate.
#  T4. Where the newswire's reaction day is one day before I/B/E/S's, GARCH-t's 2.5% VaR is breached on 8% to 20% of
#      the newswire's days and on 8% to 18% of I/B/E/S's: each record is right for part of them.
#  T5. On the calendar of Part D, GARCH-t's breach rate on reaction days of 2016-2024 is 0.1 to 0.8 points higher
#      than on I/B/E/S's (22.3%); the model's gain over GARCH-t at 2.5% changes by between -0.05 and +0.30 points
#      (8.42% now); its reaction-day rate is 2.3% to 2.9%; its rate on the day before falls by at most 0.3 points.
#  X0. Before 2016 the pattern is there to be estimated: the paper's model's mean squared standardized return on
#      days before and on second days after is at least 8% above its mean on days more than ten after a report.
#  X1. 2025, the paper's model, a year that had no part in any of this: breached on 2.9% to 4.2% of days before, 3.3%
#      to 5.0% of second days after and 2.6% to 3.8% of third days after (2.5% level).
#  X2. E2's estimates: c between 0.6 and 1.2, d between 0.15 and 0.45, b between 0.08 and 0.30.
#  X3. 2016-2024, E2 at 2.5%: breached on 2.5% to 3.1% of days before, 2.9% to 3.7% of second days after, 2.6% to
#      3.2% of third days after and 2.3% to 2.8% of reaction days.
#  X4. E2 is ahead of the paper's model in 2016-2024 by 0.02 to 0.15 points of GARCH-t's loss at 2.5% and by 0.02
#      to 0.20 at 1%, with Diebold-Mariano statistics above 2.
#  X5. 2025: E2's rates on the day before and the second and third days after are each below the paper's model's,
#      and it is ahead in loss by between -0.05 and +0.20 points at 2.5%.
#  X6. E3 is within 0.02 points of E2 in loss in 2016-2024 at 2.5%, and E1 is behind E2 by 0.005 to 0.06.
# How to read it. T3 with T1 decides between the two explanations: if the newswire confirms more than nine dates in
# ten and the excess is as large among the confirmed, the dates are not the cause and the paper says so with these
# numbers. If T3 fails (the excess shrinks by more than 0.3 points), part of Section 84's limit was a dating error
# and Part D's calendar is the better one. X0 is a condition: if the pattern is not in the years before 2016, an
# extension estimated there cannot contain it, and the limit stays a limit. X1 and X5 are the test on a year not
# seen: if X1 fails low, the excess of 2016-2024 was partly chance; if X5 holds, the short decay replaces the
# day-after multiple in the paper's model. X4 says how little the headline moves either way.
#
# Usage: python code/panels/download_report_times.py 2005 2025
#        python tools/r167_days_around_a_report.py      (needs r116rows, r127rows_wide, daily.pkl, daily_2025.pkl and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, pickle, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from scipy.special import gammaln
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import r160_a_year_the_model_has_not_seen as Y
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r167"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); RT = os.path.join(ROOT, "data", "panels", "report_times"); DP = Y.DP; AL = (0.025, 0.01); MAXN = int(os.environ.get("R167_MAXN", "0")); NW = int(os.environ.get("R167_WORKERS", "14")); KD = 10; CK = os.path.join(UD, "r167_checkpoint_%d.pkl")   # the estimates, kept so that a fault in the scoring does not cost the estimation again
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None; tq = Y.tq; pin = Y.pin
CSRC = """void nbone(const double* e2, const signed char* typ, const double* J, const double* mult, int n, double om, double al, double be, double h0, double* h, double* v){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double s = typ[t] == 0 ? 1.0 + J[t] / c : mult[t]; v[t] = s * c; c = om + al * e2[t] / s + be * c; } }
void nball(const double* e2, const signed char* typ, const double* J, const double* mult, const long* cut, int nf, const double* om, const double* al, const double* be, const double* h0, double* h, double* v){ for (int i = 0; i < nf; i++) nbone(e2 + cut[i], typ + cut[i], J + cut[i], mult + cut[i], (int)(cut[i + 1] - cut[i]), om[i], al[i], be[i], h0[i], h + cut[i], v + cut[i]); }
"""
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r167_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so): src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.nbone.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] + [ctypes.c_double] * 4 + [ctypes.c_void_p] * 2; L.nbone.restype = None; L.nball.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_void_p] * 6; L.nball.restype = None; return L
LIB = _lib(); P_ = lambda a: a.ctypes.data
def nbone(e2, typ, J, mult, om, al, be, h0): n = len(e2); h = np.empty(n); v = np.empty(n); LIB.nbone(P_(e2), P_(typ), P_(J), P_(mult), n, om, al, be, h0, P_(h), P_(v)); return h, v
def workx(job):   # one stock's daily clock again, given the announcement variance by row and the multiples by row
    key, y, typ, te, J, mult, xs = job
    try:
        ne = int((~te).sum()); typ = np.ascontiguousarray(typ.astype(np.int8)); v0 = float(np.var(y[:ne][typ[:ne] == 2])); J = np.ascontiguousarray(J.astype(float)); mult = np.ascontiguousarray(mult.astype(float))
        def nll(th):
            if th[1] <= 1e-10 or th[2] < 0 or th[3] < 0 or th[2] + th[3] >= 0.9999 or th[4] <= 2.05 or th[4] > 200: return 1e12
            e = y - th[0]; h, v = nbone(np.ascontiguousarray(e * e), typ, J, mult, th[1], th[2], th[3], v0); return -float(np.sum(M.ldens(e[:ne], v[:ne], th[4])))
        m = float(np.mean(y[:ne])); best = None
        for x0 in ([m, v0 * 0.03, 0.07, 0.90, 6.0], [m, v0 * 0.10, 0.10, 0.80, 5.0], list(xs)):
            r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 6000, "maxfev": 6000, "xatol": 1e-5, "fatol": 1e-7})
            if best is None or r.fun < best.fun: best = r
        return key, dict(x=np.array(best.x), ll=-float(best.fun), v0=v0)
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]
def assemble(pool):   # r116's rows with 2025 appended, as r160
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); names = [int(k) for k in Z["names"]]; nid0 = Z["nid"]; cut0 = np.r_[0, np.flatnonzero(np.diff(nid0)) + 1, len(nid0)]
    if MAXN: names = names[:MAXN]
    Dd = pd.concat([pd.read_pickle(os.path.join(UD, "daily.pkl"))[["permno", "date", "ret"]], pd.read_pickle(os.path.join(UD, "daily_2025.pkl")).query("date >= '2025-01-01'")], ignore_index=True); Dd = Dd[Dd.permno.isin(names) & np.isfinite(Dd.ret)].sort_values(["permno", "date"]); G = {int(k): g for k, g in Dd.groupby("permno")}; del Dd
    Zc = {c: Z[c] for c in ("d", "y", "sig", "typ")}; jobs = [(k, G[k]["ret"].values.astype(float), G[k]["date"].values.astype("datetime64[ns]"), {c: Zc[c][cut0[i]:cut0[i + 1]].copy() for c in Zc}) for i, k in enumerate(names)]; del G, Zc
    res = pool.map(Y.build, jobs, chunksize=4); bad = [(k, r) for k, r in res if not isinstance(r, dict)]; assert not bad, "rows not rebuilt for %d stocks, e.g. %s" % (len(bad), bad[:3]); cat = lambda c: np.concatenate([r[c] for k, r in res])
    o = dict(names=names, dd=cat("d"), typ=np.ascontiguousarray(cat("typ").astype(np.int8)), y=np.ascontiguousarray(cat("y").astype(float)), sig=cat("sig").astype(float), nid=np.concatenate([np.full(len(r["d"]), i, dtype=np.int64) for i, (k, r) in enumerate(res)]), mu=np.concatenate([np.full(len(r["d"]), r["mu"]) for k, r in res]), nu=np.concatenate([np.full(len(r["d"]), r["nu"]) for k, r in res]))
    o["cut"] = np.r_[0, np.flatnonzero(np.diff(o["nid"])) + 1, len(o["nid"])].astype(np.int64); o["te"] = o["dd"] >= int((Y.SPLIT - np.datetime64("1970-01-01")).astype(int)); o["is25"] = o["dd"] >= Y.Y25; return o
def rowof(ds, day, mn):   # the reaction day of a time stamp, as r116: the first trading day on or after it, the next one at 16:00 or later; -1 outside the stock's rows
    pos = np.searchsorted(ds, day); ok = (day >= ds[0]) & (pos < len(ds)); same = np.zeros(len(pos), bool); same[ok] = ds[pos[ok]] == day[ok]; pos = pos + (same & (mn >= 960)); return np.where(ok & (pos < len(ds)), pos, -1)
def records(D):   # one line per I/B/E/S reaction day with the three other records
    names, cut, dd, typ = D["names"], D["cut"], D["dd"], D["typ"]; ix = {p: i for i, p in enumerate(names)}; E = []
    for i, perm in enumerate(names):
        a = []
        for tag in ("earnings_ibes_universe", "earnings_ibes_universe_2025"):
            fn = DP(os.path.join(tag, "%d.csv" % perm))
            if os.path.exists(fn): s = pd.read_csv(fn)["announcement"].astype(str); a += list(s[s.str.len() >= 16])
        t = pd.to_datetime(pd.Series(sorted(set(a)))); day = t.values.astype("datetime64[D]").astype(np.int64); mn = (t.dt.hour * 60 + t.dt.minute).values; ds = dd[cut[i]:cut[i + 1]].astype(np.int64); pos = rowof(ds, day, mn); k = pos >= 0
        E.append(pd.DataFrame({"permno": perm, "i": i, "row": cut[i] + pos[k], "day": day[k], "mn": mn[k]}))
    E = pd.concat(E, ignore_index=True); E = E[typ[E.row.values] == 0].drop_duplicates(["i", "row"]).reset_index(drop=True); E["tm"] = E.day * 1440 + E.mn
    def torow(perm_tm):   # (i, minutes since 1970) -> global row of the reaction day, -1 where there is none
        out = np.full(len(perm_tm), -1, dtype=np.int64); ii = perm_tm["i"].values; tm = perm_tm["tm"].values; ok = np.isfinite(tm)
        for i in np.unique(ii[ok]):
            m = ok & (ii == i); ds = dd[cut[i]:cut[i + 1]].astype(np.int64); p = rowof(ds, (tm[m] // 1440).astype(np.int64), (tm[m] % 1440).astype(np.int64)); out[m] = np.where(p >= 0, cut[i] + p, -1)
        return out
    # the filing
    k8 = pd.read_csv(os.path.join(RT, "sec8k.csv")); k8["permno"] = k8.permno.astype(int); ta = pd.to_datetime(k8.secadate.astype(str) + " " + k8.secatime.astype(str), errors="coerce"); k8 = k8.assign(ta=ta); k8 = k8[k8.ta.notna() & k8.permno.isin(ix)]; k8 = k8.assign(ft=k8.ta.values.astype("datetime64[m]").astype(np.int64)).sort_values("ft")
    m = pd.merge_asof(E.sort_values("tm")[["permno", "i", "row", "tm"]], k8[["permno", "ft"]].assign(ftk=k8.ft), left_on="tm", right_on="ftk", by="permno", direction="nearest", tolerance=14400).set_index(["i", "row"]); E = E.join(m[["ft"]], on=["i", "row"])
    # the newswire
    rp = pd.read_csv(os.path.join(RT, "rp_news.csv"), usecols=["rp_entity_id", "timestamp_utc", "grp", "category", "news_type", "relevance"]); rp = rp[rp.grp.isin(["earnings", "revenues"]) & rp.news_type.isin(["NEWS-FLASH", "HOT-NEWS-FLASH", "PRESS-RELEASE"]) & (rp.relevance >= 100) & ~rp.category.str.contains("guidance|opinion|same-store|volume|interest-income", na=False)]
    rp = rp.merge(pd.read_csv(os.path.join(RT, "rp_map.csv")), on="rp_entity_id"); rp = rp[rp.permno.isin(ix)]; ts = pd.to_datetime(rp.timestamp_utc).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None); rp = rp.assign(wt=ts.values.astype("datetime64[m]").astype(np.int64)); rp["wday"] = rp.wt // 1440
    cnt = rp.groupby(["permno", "wday"]).agg(n=("wt", "size"), wt=("wt", "min")).reset_index(); c = pd.concat([E[["permno", "i", "row", "day"]].assign(wday=E.day + k).merge(cnt, on=["permno", "wday"]) for k in range(-3, 4)], ignore_index=True); c = c.sort_values(["i", "row", "n", "wt"], ascending=[True, True, False, True]).drop_duplicates(["i", "row"]).set_index(["i", "row"]); E = E.join(c[["wt", "n"]], on=["i", "row"])
    # Compustat's date
    rd = pd.read_csv(os.path.join(RT, "rdq.csv")); rd["permno"] = rd.permno.astype(int); rd = rd[rd.permno.isin(ix) & rd.rdq.notna()]; rd = rd.assign(rq=pd.to_datetime(rd.rdq).values.astype("datetime64[D]").astype(np.int64)).sort_values("rq")
    m = pd.merge_asof(E.sort_values("day")[["permno", "i", "row", "day"]], rd[["permno", "rq"]].assign(rqk=rd.rq), left_on="day", right_on="rqk", by="permno", direction="nearest", tolerance=10).set_index(["i", "row"]); E = E.join(m[["rq"]], on=["i", "row"])
    E["wrow"] = torow(E.rename(columns={"tm": "x", "wt": "tm"})[["i", "tm"]]); E["frow"] = torow(E.rename(columns={"tm": "x", "ft": "tm"})[["i", "tm"]]); E["dw"] = np.where(E.wrow >= 0, E.wrow - E.row, np.nan); E["df"] = np.where(E.frow >= 0, E.frow - E.row, np.nan); E["dq"] = E.rq - E.day; E["gap"] = E.wt - E.tm
    E["confirmed"] = (E.dw == 0) & ~(E["df"] < 0); return E
def share(x, cond, base): return R(100 * float(cond[base].mean()), 2) if base.any() else None
if __name__ == "__main__":
    with Pool(NW) as pool:
        D = assemble(pool); y, typ, te, nid, cut, dd, is25 = D["y"], D["typ"], D["te"], D["nid"], D["cut"], D["dd"], D["is25"]; n = len(y); nf = len(cut) - 1; pre = ~te; o9 = te & ~is25; r0 = typ == 0; DD = (y, typ, te, nid, cut); T.NW = NW; dm = T.dmf(dd)
        # ---- positions relative to the stock's reports
        idx = np.arange(n); last = np.full(n, -10 ** 9);
        for i in range(nf):
            s, e = cut[i], cut[i + 1]; last[s:e] = np.maximum.accumulate(np.where(r0[s:e], idx[s:e], -10 ** 9))
        kaf = np.where(last >= 0, idx - last, 10 ** 6); bef = np.zeros(n, bool); bef[:-1] = r0[1:] & (nid[1:] == nid[:-1]) & ~r0[:-1]
        if os.path.exists(CK % 1) and not MAXN: S0, EXT, chk = pickle.load(open(CK % 1, "rb")); lg("the estimates read from the checkpoint: the paper's model %s, kappa_1 %.3f; E2 %s" % ([R(x, 4) for x in S0["p5"]], S0["k5"], [R(x) for x in EXT["E2"]["p3"]]))
        else:
            ALIB = C7._lib(); Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0); S0 = L7.routine(DD, Clock, False, None, pool); lg("the paper's model: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f" % (*S0["p5"], S0["k5"]))
            if not MAXN: assert abs(S0["p5"][0] - 3.10) < 0.03 and abs(S0["p5"][3] - 0.471) < 0.003 and abs(S0["k5"] - 1.80) < 0.01, "the routine does not reproduce the paper's estimates"
            def mult_of(form, p):
                m = np.ones(n)
                if form in ("E1", "E2"): k = (kaf >= 1) & (kaf <= KD); m[k] = 1.0 + p[0] * p[1] ** (kaf[k] - 1.0); b = p[2] if form == "E2" else 0.0
                elif form == "E3":
                    for j in range(4): m[kaf == j + 1] = 1.0 + p[j]
                    b = p[4]
                else: m[kaf == 1] = p[0]; b = 0.0   # the paper's: kappa_1 on the day after
                m[bef] *= 1.0 + b; return m
            XS = np.array(S0["X"]["S"]); J5 = np.ascontiguousarray(np.where(r0, S0["v"] - S0["h"], 0.0)); v0s = np.array([float(np.var(y[cut[i]:cut[i + 1]][pre[cut[i]:cut[i + 1]] & (typ[cut[i]:cut[i + 1]] == 2)])) for i in range(nf)])
            def filt(X, J, mult):   # every stock's clock run forward with its numbers, the announcement variance and the multiples by row
                e = y - X[nid, 0]; e2 = np.ascontiguousarray(e * e); h = np.empty(n); v = np.empty(n); om, al, be = (np.ascontiguousarray(X[:, j]) for j in (1, 2, 3)); mult = np.ascontiguousarray(mult); LIB.nball(P_(e2), P_(typ), P_(J), P_(mult), P_(cut), nf, P_(om), P_(al), P_(be), P_(v0s), P_(h), P_(v)); return e, h, v
            def pooled(form, X, J, x0):   # the pooled numbers by likelihood on rows before 2016, every clock run again at each trial value
                nu = X[nid, 4]; cst = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2)))[pre].sum(); nup = nu[pre]
                def f(p):
                    if form in ("E1", "E2") and (p[0] <= -0.9 or p[0] > 10 or p[1] <= 0.0 or p[1] >= 0.98 or (form == "E2" and not -0.5 < p[2] < 5)): return 1e12
                    if form == "E3" and (min(p) <= -0.9 or max(p) > 10): return 1e12
                    e, h, v = filt(X, J, mult_of(form, p)); return -(cst - 0.5 * np.log(v[pre]).sum() - ((nup + 1) / 2 * np.log1p(e[pre] ** 2 / ((nup - 2) * v[pre]))).sum())
                best = None
                for s0 in x0:
                    r = optimize.minimize(f, s0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 800, "maxfev": 800})
                    if best is None or r.fun < best.fun: best = r
                return [float(v) for v in best.x], -float(best.fun)
            e_, h_, v_ = filt(XS, J5, mult_of("paper", [S0["k5"]])); chk = float(np.quantile(np.abs(v_ / S0["v"] - 1), 0.99)); lg("this script's filter against the routine's stored variances: 99th percentile of the relative difference %.5f" % chk)
            STARTS = {"E1": ([S0["k5"] - 1, 0.3], [S0["k5"] - 1, 0.6]), "E2": ([S0["k5"] - 1, 0.3, 0.1], [S0["k5"] - 1, 0.6, 0.05]), "E3": ([S0["k5"] - 1, 0.2, 0.05, 0.0, 0.1],)}; EXT = {}
            for form in ("E2", "E1", "E3"):
                p1, ll1 = pooled(form, XS, J5, STARTS[form]); m1 = mult_of(form, p1); jobs = [(i, y[s:e], typ[s:e], te[s:e], J5[s:e], m1[s:e], XS[i]) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))]; res = pool.map(workx, jobs, chunksize=4); bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]
                X2 = np.array([r["x"] for k, r in res]); e2_, h2, v2 = filt(X2, J5, m1); mu2 = X2[nid, 0]; nu2 = X2[nid, 4]; Cx = Clock(h2, mu2, nu2); p5x, _ = Cx.fit(True, True, S0["p5"][:3]); Jx = np.ascontiguousarray(Cx.rows(p5x)[0]); p3, ll3 = pooled(form, X2, Jx, (p1,)); e3, h3, v3 = filt(X2, Jx, mult_of(form, p3))
                EXT[form] = dict(p1=p1, p3=p3, p5=p5x, mu=mu2, nu=nu2, h=h3, v=v3, ll=ll3, med={c: R(np.median(X2[:, j])) for j, c in ((2, "alpha"), (3, "beta"), (4, "nu"))}); lg("%s: pooled numbers first %s, last %s; announcement variance %s; clocks %s" % (form, [R(x) for x in p1], [R(x) for x in p3], [R(x, 4) for x in p5x], EXT[form]["med"]))
            if MAXN: lg("test run on %d stocks ends here" % MAXN); sys.exit(0)
            S0 = {k: S0[k] for k in ("p5", "k5", "mu", "v", "nu", "h")}; pickle.dump((S0, EXT, chk), open(CK % 1, "wb"), protocol=4)
        # ---- Part A and B need the records
        E = records(D); E["per"] = np.where(dd[E.row.values] >= Y.Y25, "2025", np.where(te[E.row.values], "2016-2024", "2005-2015")); lg("records matched: %d reaction days" % len(E))
        # ---- Part D: the calendar with reports moved to the newswire's earlier day
        mv = E[(E.dw < 0) & (E.dw >= -2)]; r0d = r0.copy(); r0d[mv.row.values] = False; r0d[mv.wrow.values] = True; r1d = np.zeros(n, bool); r1d[1:] = r0d[:-1] & (nid[1:] == nid[:-1]); r1d &= ~r0d; typd = np.ascontiguousarray(np.where(r0d, 0, np.where(r1d, 1, 2)).astype(np.int8));
        if os.path.exists(CK % 2): SD = pickle.load(open(CK % 2, "rb"))
        else: Dd_ = (y, typd, te, nid, cut); Clockd, _, _ = C7.clock_factory(C7._lib(), y, nid, dd, typd, te, 0.01, 100.0); SD = L7.routine(Dd_, Clockd, False, None, pool); SD = {k: SD[k] for k in ("p5", "k5", "mu", "v", "nu", "h")}; pickle.dump(SD, open(CK % 2, "wb"), protocol=4)
        lg("Part D, %d reports moved: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f" % (len(mv), *SD["p5"], SD["k5"]))
    mu, sig, nu = D["mu"], D["sig"], D["nu"]; G0, MD = "GARCH-t", "the paper's model"; F = {G0: (mu, sig ** 2, nu), MD: (S0["mu"], S0["v"], S0["nu"]), "E1, the decay": (EXT["E1"]["mu"], EXT["E1"]["v"], EXT["E1"]["nu"]), "E2, the decay and the day before": (EXT["E2"]["mu"], EXT["E2"]["v"], EXT["E2"]["nu"]), "E3, five free multiples": (EXT["E3"]["mu"], EXT["E3"]["v"], EXT["E3"]["nu"])}; E2N = "E2, the decay and the day before"
    Zs = {k: (y - c) / np.sqrt(v) for k, (c, v, n_) in F.items()}; POS = {"day before": bef & ~r0, "reaction day": r0, "day after": (kaf == 1) & ~r0, "second day after": (kaf == 2) & ~r0, "third day after": (kaf == 3) & ~r0, "fourth day after": (kaf == 4) & ~r0, "fifth to tenth day after": (kaf >= 5) & (kaf <= 10) & ~r0 & ~bef, "more than ten days after": (kaf > 10) & ~bef & ~r0}; PER = {"2005-2015 (estimation)": pre, "2016-2024": o9, "2025": is25}
    OUT = {"universe": "the 1,830 stocks of r116 with 2025 appended as r160; every number estimated before 2016; the three records of report times from code/panels/download_report_times.py", "predictions_written_before_the_run": "see the script header (T1-T5, X0-X6)", "this script's filter against the routine's stored variances, 99th percentile of the relative difference": R(chk, 5)}
    # ---------------- Part A
    A = {}
    for per in ("2005-2015", "2016-2024", "2025"):
        e = E[E.per == per]; fw = e.wrow >= 0; ff = e.frow >= 0; fq = e.rq.notna(); g = e.gap[fw]
        A[per] = {"reaction days": int(len(e)), "newswire found, pct": R(100 * fw.mean(), 2), "newswire's first story against the I/B/E/S time, pct of found: more than 6 minutes earlier, within 6 minutes, more than 6 minutes later": [R(100 * (g < -6).mean(), 2), R(100 * (g.abs() <= 6).mean(), 2), R(100 * (g > 6).mean(), 2)],
                  "newswire's reaction day against I/B/E/S's, pct of found: two or more days earlier, one day earlier, the same, one day later, two or more later": [R(100 * c_.mean(), 2) for c_ in (e.dw[fw] <= -2, e.dw[fw] == -1, e.dw[fw] == 0, e.dw[fw] == 1, e.dw[fw] >= 2)],
                  "filing found within ten days, pct": R(100 * ff.mean(), 2), "filing's reaction day against I/B/E/S's, pct of found: earlier, the same, later": [R(100 * c_.mean(), 2) for c_ in (e["df"][ff] < 0, e["df"][ff] == 0, e["df"][ff] > 0)],
                  "Compustat's date found within ten days, pct": R(100 * fq.mean(), 2), "Compustat's date against the I/B/E/S date, pct of found: earlier, the same, later": [R(100 * c_.mean(), 2) for c_ in (e.dq[fq] < 0, e.dq[fq] == 0, e.dq[fq] > 0)], "confirmed (newswire the same day, no filing before it), pct of all": R(100 * e.confirmed.mean(), 2),
                  "newswire one day earlier and a filing before I/B/E/S's day as well, pct of the newswire-earlier": R(100 * (e["df"][e.dw == -1] < 0).mean(), 1) if (e.dw == -1).any() else None}
        lg("Part A %s: %s" % (per, json.dumps(A[per])))
    OUT["part A: the three records"] = A
    def around(rows, ks, a=0.025):   # by day relative to the report: GARCH-t's and the model's lower-tail breach rates, the model's mean z^2; rows whose window is in the same stock and period
        o = {}
        for k in ks:
            rr = rows + k; ok = (rr >= 0) & (rr < n); ok[ok] &= nid[rr[ok]] == nid[rows[ok]]; rr = rr[ok]
            o[str(k)] = [R(100 * float((Zs[G0][rr] <= tq(a, nu[rr])).mean()), 2), R(100 * float((Zs[MD][rr] <= tq(a, S0["nu"][rr])).mean()), 2), R(float((Zs[MD][rr] ** 2).mean()), 3), int(len(rr))]
        return o
    e9 = E[E.per == "2016-2024"]; CL = {"all": np.ones(len(e9), bool), "confirmed": e9.confirmed.values, "newswire one day earlier": (e9.dw == -1).values, "newswire two days earlier": (e9.dw == -2).values, "newswire later": (e9.dw > 0).values, "newswire not found": (e9.wrow < 0).values, "newswire the same day but a filing before it": ((e9.dw == 0) & (e9["df"] < 0)).values}
    OUT["part A: by class of report, 2016-2024, by day relative to the I/B/E/S reaction day: GARCH-t breach pct, the model's breach pct, the model's mean squared standardized return, days (2.5% level)"] = {c: {"reports": int(m.sum()), "by day": around(e9.row.values[m], range(-3, 5))} for c, m in CL.items()}
    OUT["part A: the same at the 1% level, all and confirmed"] = {c: around(e9.row.values[CL[c]], range(-3, 5), 0.01) for c in ("all", "confirmed")}; lg("Part A by class: %s" % json.dumps({c: {k: v[:3] for k, v in x["by day"].items()} for c, x in list(OUT.items())[-2][1].items()}))
    # ---------------- Part B: confirmed reports against other stocks on the same date
    zM = Zs[MD]; nuM = S0["nu"]; far = np.ones(n, bool); rr_ = np.flatnonzero(r0)
    for sft in range(-10, 21): p_ = np.clip(rr_ + sft, 0, n - 1); far[p_[nid[p_] == nid[rr_]]] = False
    q25 = tq(0.025, nuM); q75 = -stats.t.ppf(0.25, nuM) / np.sqrt(nuM / (nuM - 2)); ST = {"lower 2.5% breached, pct": 100.0 * (zM <= q25), "upper 2.5% breached, pct": 100.0 * (zM >= -q25), "inside the central 50% band, pct": 100.0 * (np.abs(zM) <= q75), "mean squared standardized return": zM ** 2}
    def partB(rows, per_mask):
        o = {}; fm = far & per_mask; den = np.bincount(dd[fm], minlength=int(dd.max()) + 1).astype(float)
        for nm, val in ST.items():
            num = np.bincount(dd[fm], weights=val[fm], minlength=len(den)); o[nm] = {}
            for k in range(-3, 7):
                rr = rows + k; ok = (rr >= 0) & (rr < n); ok[ok] &= (nid[rr[ok]] == nid[rows[ok]]) & per_mask[rr[ok]]; rr = rr[ok]; pk = den[dd[rr]] > 0; o[nm][str(k)] = [R(float(val[rr].mean()), 3), R(float((num[dd[rr[pk]]] / den[dd[rr[pk]]]).mean()), 3)]
        return o
    c9 = e9[e9.confirmed]; z0 = np.abs(zM[c9.row.values]); t3 = np.quantile(z0, [1 / 3, 2 / 3]); bmo = (c9.mn < 570).values; amc = (c9.mn >= 960).values
    OUT["part B: the model on days -3 to +6, each cell the reporting stocks and other stocks on the same dates"] = {"confirmed reports, 2016-2024": partB(c9.row.values, o9), "all reports, 2016-2024": partB(e9.row.values, o9), "confirmed, before the open": partB(c9.row.values[bmo], o9), "confirmed, at or after 16:00": partB(c9.row.values[amc], o9),
        "confirmed, lowest third of the absolute standardized reaction-day return": partB(c9.row.values[z0 <= t3[0]], o9), "confirmed, middle third": partB(c9.row.values[(z0 > t3[0]) & (z0 <= t3[1])], o9), "confirmed, highest third": partB(c9.row.values[z0 > t3[1]], o9), "confirmed reports, 2025": partB(E[(E.per == "2025") & E.confirmed].row.values, is25), "all reports, 2005-2015": partB(E[E.per == "2005-2015"].row.values, pre)}
    lg("Part B, confirmed 2016-2024: %s" % json.dumps(OUT["part B: the model on days -3 to +6, each cell the reporting stocks and other stocks on the same dates"]["confirmed reports, 2016-2024"]))
    # ---------------- Part C: the extension
    Cc = {"estimates": {f_: {"pooled numbers, first pass": [R(x) for x in EXT[f_]["p1"]], "pooled numbers": [R(x) for x in EXT[f_]["p3"]], "announcement variance (theta, phi, rho, gamma, lambda)": [R(x, 4) for x in EXT[f_]["p5"]], "median clock": EXT[f_]["med"], "log-likelihood before 2016": R(EXT[f_]["ll"], 1)} for f_ in EXT}, "E2's multiples on days 1 to 5 after and on the day before": [R(1 + EXT["E2"]["p3"][0] * EXT["E2"]["p3"][1] ** j) for j in range(5)] + [R(1 + EXT["E2"]["p3"][2])],
          "the paper's kappa_1": R(S0["k5"]), "mean squared standardized return by position and period": {k: {pn: {gn: R(float((Zs[k][pm & gm] ** 2).mean()), 3) for gn, gm in POS.items()} for pn, pm in PER.items()} for k in (MD, E2N)}}
    for a in AL:
        V = {k: c + np.sqrt(v) * tq(a, n_) for k, (c, v, n_) in F.items()}; L = {k: pin(y, q, a) for k, q in V.items()}; o = {}
        for pn, pm in PER.items():
            base = L[G0][pm].sum(); pts = lambda k, ref: [R(100 * float((L[ref] - L[k])[pm].sum() / base)), dm(L[ref] - L[k], pm)]
            o[pn] = {"breach, pct, by position": {k: dict({"all days": R(100 * float((y <= q)[pm].mean()), 3)}, **{gn: R(100 * float((y <= q)[pm & gm].mean()), 2) for gn, gm in POS.items()}) for k, q in V.items()}, "upper tail breached, pct, by position": {k: {gn: R(100 * float((y >= 2 * F[k][0] - V[k])[pm & gm].mean()), 2) for gn, gm in POS.items()} for k in (MD, E2N)},
                     "gain over GARCH-t, pct of its loss (Diebold-Mariano)": {k: pts(k, G0) for k in F if k != G0}, "ahead of the paper's model, points of GARCH-t's loss (Diebold-Mariano)": {k: pts(k, MD) for k in F if k not in (G0, MD)}, "E2 ahead of E1 and of E3, points (Diebold-Mariano)": [pts(E2N, "E1, the decay"), pts(E2N, "E3, five free multiples")], "days by position": {gn: int((pm & gm).sum()) for gn, gm in POS.items()}}
        Cc["level %g%%" % (100 * a)] = o; lg("Part C %g%%: %s" % (100 * a, json.dumps({pn: {"breach": {k: v for k, v in x["breach, pct, by position"].items() if k in (MD, E2N)}, "ahead": x["ahead of the paper's model, points of GARCH-t's loss (Diebold-Mariano)"]} for pn, x in o.items()})))
    OUT["part C: a short decay"] = Cc
    # ---------------- Part D
    zD = (y - SD["mu"]) / np.sqrt(SD["v"]); befd = np.zeros(n, bool); befd[:-1] = r0d[1:] & (nid[1:] == nid[:-1]) & ~r0d[:-1]; Dp = {"reports moved to the newswire's earlier day": int(len(mv)), "of them in 2016-2024": int(o9[mv.row.values].sum()), "the model's estimates on this calendar (theta, phi, rho, gamma, lambda, kappa_1)": [R(x, 4) for x in SD["p5"]] + [R(SD["k5"])]}
    for a in AL:
        qG = mu + sig * tq(a, nu); qM = S0["mu"] + np.sqrt(S0["v"]) * tq(a, S0["nu"]); qD = SD["mu"] + np.sqrt(SD["v"]) * tq(a, SD["nu"]); LG, LM, LD = pin(y, qG, a), pin(y, qM, a), pin(y, qD, a); o = {}
        for pn, pm in (("2016-2024", o9), ("2025", is25)):
            base = LG[pm].sum(); o[pn] = {"GARCH-t breached on reaction days, pct: I/B/E/S's calendar, this calendar": [R(100 * float((y <= qG)[pm & r0].mean()), 2), R(100 * float((y <= qG)[pm & r0d].mean()), 2)], "the model's gain over GARCH-t, pct (Diebold-Mariano): I/B/E/S's calendar, this calendar": [[R(100 * float((LG - LM)[pm].sum() / base)), dm(LG - LM, pm)], [R(100 * float((LG - LD)[pm].sum() / base)), dm(LG - LD, pm)]],
                     "the model breached, pct, on reaction days, days after and days before: I/B/E/S's calendar": [R(100 * float((y <= qM)[pm & g_].mean()), 2) for g_ in (r0, (kaf == 1) & ~r0, bef & ~r0)], "the same on this calendar, with the model estimated on it": [R(100 * float((y <= qD)[pm & g_].mean()), 2) for g_ in (r0d, r1d, befd & ~r0d)], "this calendar's model ahead of the paper's, points of GARCH-t's loss (Diebold-Mariano)": [R(100 * float((LM - LD)[pm].sum() / base)), dm(LM - LD, pm)]}
        Dp["level %g%%" % (100 * a)] = o; lg("Part D %g%%: %s" % (100 * a, json.dumps(o)))
    OUT["part D: the calendar with reports moved to the newswire's earlier day"] = Dp; OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RT, "r167reports.npz"), **{c: E[c].values for c in ("permno", "i", "row", "day", "mn", "wrow", "frow", "dw", "df", "dq", "confirmed")}); np.savez_compressed(os.path.join(UD, "r167rows.npz"), v=EXT["E2"]["v"].astype(np.float32), h=EXT["E2"]["h"].astype(np.float32), mu=EXT["E2"]["mu"].astype(np.float32), nu=EXT["E2"]["nu"].astype(np.float32)); lg("wrote results/paper/diagnostics/r167/universe.json")
