# r142: how much of the model's gain needs the date itself, and how much survives a guess from last year's calendar.
#
# Every result in the paper gives the forecaster the day on which the firm reported and assumes it was known the
# evening before. Firms announce the date of a report weeks ahead, so that is what a desk has, but we have no free
# record of the dates as they were announced, and the paper lists this as a limit. This run bounds it from the
# other side: a forecaster who has no schedule at all and guesses the date from the firm's own calendar a year
# before. Everything else is the model's (r127 rows): the daily clock, the announcement variance, the mean and tail.
# The guess. The predicted day of a firm's n-th report is the day of its report four back plus 364 calendar days
# (the same weekday a year on), moved to the next trading day; if that is not at least 20 calendar days after its
# last report, the last report plus 91 days. Nothing from the report being predicted is used. The offset is the
# number of trading days from the predicted day to the reaction day. Its distribution is taken from reports before
# 2016, pooled over firms, and turned into a hazard: the chance that tomorrow is the reaction day given that the
# firm has not reported yet and tomorrow is o trading days from the predicted day (zero more than 15 days early; a
# constant beyond 30 days late). Once a firm has reported, everyone knows, so the day after is the model's.
# Forecasts for a day on which the firm has not yet reported, with hazard p, ordinary variance h and the announcement
# variance J it would have (the model's J for the coming report, scaled by (h_t / h on the reaction day)^gamma):
#   the model          the date known: h + J on the reaction day, h otherwise
#   point guess        h + J on the predicted day if the firm has not reported by then, h on every other day
#   expected variance  h + p J, Student-t quantile
#   mixture            the quantile of the mixture: Student-t with variance h + J with probability p, h otherwise
#   GARCH-t            no date
#
# Written on 2026-12-23 with every result to r140 known (r141 is running and has not been read). The offsets were not
# computed before these lines were written; I do not know how regular the dates are in this sample. A code test on
# 40 stocks was run before these were committed; what it printed was filtered down to whether the forecasts were
# finite and how many rows the mixture was solved on. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  X1. Of the reaction days of 2016 to 2024, 20% to 35% fall on the predicted day, 50% to 70% within two trading days
#      of it, and under 8% more than 15 trading days from it.
#  X2. The point guess keeps 15% to 35% of the model's gain over GARCH-t at 2.5%, and its VaR is breached on 12% to
#      18% of reaction days.
#  X3. The mixture keeps 35% to 60% of the model's gain at 2.5% (Diebold-Mariano against GARCH-t above 8) and 45% to
#      70% at 1%; it is breached on 6% to 12% of reaction days and on 1.2% to 2.2% of the other days on which the
#      hazard is above 1%.
#  X4. The mixture beats the point guess by at least 1.5 points of GARCH-t's loss at 2.5% (above 6), and the
#      expected-variance form lies between the two.
# How to read it. If X3 holds, the paper says that the regularity of the calendar alone is worth about half of the
# result and the announced date the other half, so a forecaster needs the schedule and not only the season; the
# main tables stand for anyone who has the schedule, which is public. If the mixture keeps more than 80%, the exact
# date hardly matters and the limit can be stated more weakly. If it keeps less than 25%, the paper must say that
# nearly all of the result depends on the announced date and that we have not verified those dates against the
# record of when they were announced.
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-25). The forecasts above take the announcement variance of the coming
# report as the model has it on the reaction day, so the common level in it has been revised by the other firms
# that report between the forecast day and that day, which a forecaster would not yet have seen. The results note
# said so (the forecasts are a little better informed about the level than a real one would be). This addition
# removes that: a second mixture uses the
# common level as it stood on the evening before the forecast day (the model's level after every report dated
# earlier, from the model's recursion run with the estimates of r132 on the saved daily clocks, which must
# reproduce the saved reaction-day variances), and is otherwise the same. No prediction was written for it; the
# expectation, from the level's slow speed, was a change in the second decimal. The numbers of the first run are
# unchanged.
# Usage: python tools/r142_date_not_known.py
#        (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/; R142_MAXN=40 R142_TEST=1 for a code test)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.environ.get("R142_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r142"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); EARLY, LATE = 15, 30; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"].astype(np.int64), Z["typ"], Z["te"]; N = min(int(nid.max()) + 1, int(os.environ.get("R142_MAXN", "100000"))); S = np.searchsorted(nid, np.arange(N + 1)); n_ = S[N]
    nid, dd, typ, te = nid[:n_], dd[:n_], typ[:n_], te[:n_]; y, sig, mu0, nu0 = (Z[k][:n_].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k][:n_].astype(float) for k in ("v", "mu", "nu", "h")); GAM = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]["gamma"]
    r0 = typ == 0; off = np.full(n_, -9999, np.int64)   # for each row on which the firm has not yet made its coming report: trading days from that report's predicted day
    Jt = np.zeros(n_); isp = np.zeros(n_, bool); OFF = []; PRE = []; rep = np.zeros(n_, np.int64)   # rep: the row of the coming report (for the addition of 2026-12-25)
    for i in range(N):
        s, e = S[i], S[i + 1]; d = dd[s:e]; r = np.flatnonzero(r0[s:e])
        for n in range(4, len(r)):
            pday = d[r[n - 4]] + 364
            if pday < d[r[n - 1]] + 20: pday = d[r[n - 1]] + 91
            p = int(np.searchsorted(d, pday)); a, b = r[n - 1] + 1, r[n] + 1; t = np.arange(a, b); off[s + t] = t - p; rep[s + t] = s + r[n]; Jt[s + t] = (v[s + r[n]] - h[s + r[n]]) * (h[s + t] / h[s + r[n]]) ** GAM
            if a <= p < b: isp[s + p] = True
            OFF.append(r[n] - p); PRE.append(not te[s + r[n]])
    OFF = np.array(OFF); PRE = np.array(PRE); op = OFF[PRE]; ot = OFF[~PRE]; grid = np.arange(-EARLY, LATE + 1); cnt = np.array([(op == o).sum() for o in grid]); atrisk = np.array([(op >= o).sum() for o in grid]); haz = cnt / np.maximum(atrisk, 1); tail = (op > LATE).sum() / max(float((op[op > LATE] - LATE).sum()), 1.0)
    lam = np.zeros(n_); w = off > -9999; o_ = off[w]; lam[w] = np.where(o_ < -EARLY, 0.0, np.where(o_ > LATE, tail, haz[np.clip(o_ + EARLY, 0, len(grid) - 1)])); sh = lambda x, f: R(100 * f(x).mean(), 2)
    OUT = {"universe": "the 1,830 stocks of r116 and the model's rows of r127; hazard from reports before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (X1-X4)", "stocks": N, "reports with a predicted day, before 2016 / 2016-2024": [int(PRE.sum()), int((~PRE).sum())],
           "offsets, pct of reports, before 2016 / 2016-2024": {lab: [sh(op, f), sh(ot, f)] for lab, f in (("on the predicted day", lambda x: x == 0), ("within one trading day", lambda x: np.abs(x) <= 1), ("within two", lambda x: np.abs(x) <= 2), ("within five", lambda x: np.abs(x) <= 5), ("more than 15 early or late", lambda x: np.abs(x) > 15), ("more than 15 early (the hazard is zero there)", lambda x: x < -EARLY))},
           "median offset, before 2016 / 2016-2024": [R(np.median(op), 1), R(np.median(ot), 1)], "largest hazard and its offset": [R(haz.max()), int(grid[haz.argmax()])], "hazard beyond 30 days late": R(tail, 4)}; lg(json.dumps(OUT))
    # the addition of 2026-12-25: the common level of the evening before the forecast day in place of the reaction day's
    PM = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; Clock, gd, _ = C7.clock_factory(C7._lib(), y, nid.astype(np.int64), dd, typ, te, 0.01, 100.0); Jm, _, md = Clock(h, mu, nu).rows((PM["theta"], PM["phi"], PM["rho"], PM["gamma"], PM["lambda"]))
    FULL = N == int(Z["nid"].max()) + 1; err = np.abs((h + Jm)[r0] / v[r0] - 1.0); assert not FULL or np.quantile(err, 0.99) < 2e-3, "the recursion does not reproduce the saved reaction-day variances"; lev = lambda d: md[np.searchsorted(gd, d, "left")]; w0 = off > -9999; ratio = np.ones(n_); ratio[w0] = lev(dd[w0]) / lev(dd[rep[w0]]); wl = h + Jt * ratio; LAG = "mixture, common level of the evening before"
    b = np.where(r0, h, v); wv = h + Jt; dm = T.dmf(dd); allm = te.copy(); wait = te & (lam > 0.01) & ~r0; TY = (("all days", te), ("reaction days", te & r0), ("days with a hazard above 1% that are not reaction days", wait), ("every other day", te & ~r0 & ~wait)); cdf = lambda q, var: stats.t.cdf((q - mu) / np.sqrt(var) * np.sqrt(nu / (nu - 2)), nu)
    for a in AL:
        tqm = M.tq(a, nu); Q = {"GARCH-t": mu0 + sig * M.tq(a, nu0), "the model": mu + np.sqrt(v) * tqm, "point guess": mu + np.sqrt(np.where(isp, wv, b)) * tqm, "expected variance": mu + np.sqrt(b + lam * (wv - b)) * tqm}
        def mixq(wv):
            lo = mu + np.sqrt(np.maximum(wv, b)) * tqm; hi = mu + np.sqrt(b) * tqm; m = te & (lam > 1e-5) & (wv > b * 1.0000001); lo_, hi_, l_, w_, b_, mu_, nu_ = lo[m], hi[m], lam[m], wv[m], b[m], mu[m], nu[m]; sc = np.sqrt(nu_ / (nu_ - 2))
            for _ in range(45):
                mid = 0.5 * (lo_ + hi_); Fm = l_ * stats.t.cdf((mid - mu_) / np.sqrt(w_) * sc, nu_) + (1 - l_) * stats.t.cdf((mid - mu_) / np.sqrt(b_) * sc, nu_); up = Fm > a; hi_ = np.where(up, mid, hi_); lo_ = np.where(up, lo_, mid)
            qm = hi.copy(); qm[m] = 0.5 * (lo_ + hi_); return qm, m
        Q["mixture"], m = mixq(wv); Q[LAG], _ = mixq(wl)
        if os.environ.get("R142_TEST"): print("code test: forecasts finite %s; mixture rows %d" % (all(np.isfinite(q[te]).all() for q in Q.values()), int(m.sum()))); continue
        L = {k: M.pin(y, q, a) for k, q in Q.items()}; LG, LM = L["GARCH-t"], L["the model"]; tot = LG[te].sum(); gm = (LG - LM)[te].sum(); K = list(Q)
        row = {"gain over GARCH-t, all days, pct (DM)": {k: [R(100 * (LG - L[k])[te].sum() / tot, 2), dm(LG - L[k], te)] for k in K[1:]}, "share of the model's gain kept, pct": {k: R(100 * (LG - L[k])[te].sum() / gm, 1) for k in K[2:]}, "breach, pct": {k: {lab: R(100 * (y <= Q[k])[m_].mean(), 2) for lab, m_ in TY} for k in K},
               "days in each group": {lab: int(m_.sum()) for lab, m_ in TY}, "pairs, points of GARCH-t's loss (DM); positive: the first has the lower loss": {"%s against %s" % (k1, k2): [R(100 * (L[k2] - L[k1])[te].sum() / tot, 2), dm(L[k2] - L[k1], te)] for k1, k2 in (("mixture", "point guess"), ("mixture", "expected variance"), ("expected variance", "point guess"), ("the model", "mixture"), ("mixture", LAG))},
               "gain over GARCH-t by group, pct": {k: {lab: R(100 * (LG - L[k])[m_].sum() / LG[m_].sum(), 2) for lab, m_ in TY[1:]} for k in K[1:]},
               "mixture: breach on reaction days by offset, pct": {lab: R(100 * (y <= Q["mixture"])[te & r0 & w & f(off)].mean(), 2) for lab, f in (("on the predicted day", lambda x: x == 0), ("one or two days off", lambda x: (np.abs(x) >= 1) & (np.abs(x) <= 2)), ("three to fifteen days off", lambda x: (np.abs(x) >= 3) & (np.abs(x) <= 15)), ("more than fifteen", lambda x: np.abs(x) > 15))}}
        row["the common level of the evening before over the reaction day's: ratio on the days a report is awaited (median, 1st and 99th percentile), and the recursion's largest relative error at the 99th percentile"] = [R(np.median(ratio[w0 & te]), 4), R(np.quantile(ratio[w0 & te], 0.01), 4), R(np.quantile(ratio[w0 & te], 0.99), 4), float("%.2g" % np.quantile(err, 0.99))]
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    if not os.environ.get("R142_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
