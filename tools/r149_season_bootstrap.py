# r149: how sure are the headline numbers, when the unit of sampling is a reporting season and not a day?
#
# Every number of the paper's main table is a pooled figure with, at most, a Diebold-Mariano statistic computed from
# daily cross-sectional means with ten lags. Announcements come in seasons: within a quarter the surprises of
# different firms share a level, and the paper's own model says so. A statistic of 15 from 2,264 dates therefore
# says less than it seems to, and the breach rates, the shortfall ratios and the shares of stocks rejected carry no
# measure of sampling error at all. This script gives each of them one, by resampling the 36 calendar quarters of
# 2016 to 2024. Nothing is estimated again: the forecasts are those of r116, r122 and r127, the two-multiple
# GARCH-t of r130 and the rescaled forecasts of r148 (63 trading days), all fixed before 2016 or built from past
# dates only. A draw therefore answers "what would these fixed forecasts have scored over another nine years made
# of such seasons", and not "what if the parameters had been estimated on other data" (r132 and r147 are about that).
#
# Two schemes, 10,000 draws each:
#   quarters  36 quarters drawn with replacement, each independent of the others;
#   blocks    nine blocks of four consecutive quarters, the first of each drawn at random and the block wrapping
#             round the end of the sample (a circular block bootstrap), which keeps dependence between neighbouring
#             seasons (the ratio of realized to forecast announcement variance by quarter has a first
#             autocorrelation of 0.60).
# For each statistic: the value in the sample, and under each scheme the standard deviation of the draws and their
# 2.5% and 97.5% points. Statistics, at 2.5% and 1%:
#   a. the gain in quantile loss over GARCH-t on all days, for the model, the firm-only case, GARCH-t with two
#      multiples per stock, and the last two rescaled;
#   b. the model's lead over each of those four, in points of GARCH-t's loss;
#   c. the breach rate on reaction days of all six forecasts, and the model's less each rescaled forecast's;
#   d. the shortfall ratio (the mean of r 1{r <= VaR} / (p ES); 1 is calibrated) on reaction days for all six, and
#      for GARCH-t and the model on days after and on ordinary days;
#   e. the share of stocks for which the test of the two date terms rejects at the 5% level, for GARCH-t, the
#      two-multiple GARCH-t and the model. Here the statistic of each stock is compared with the 5% point of a
#      chi-squared with two degrees of freedom (the paper uses simulated critical values per stock, which cannot be
#      redone in every draw), and a bootstrap is not centred where it should be: a stock whose forecast is right has
#      a resampled statistic that is centred on its sample value and not on zero, so resampled shares of rejections
#      sit above the sample share. For e the script therefore also reports a jackknife standard error that leaves
#      out one quarter at a time, and the mean of the draws so that the shift can be seen.
#
# Known when this was written (2026-12-24): all the sample values of a to d (results note, Sections 54 to 65); from
# r144 that the gain is positive in all 36 quarters, from 0.25% to 13.96% at 2.5% with a median of 9.4%, and that a
# t-statistic of the 36 quarterly gains is 16.4 at 2.5% and 17.1 at 1%; by year the model's breach rate on reaction
# days runs from 1.85% to 3.53%. No bootstrap of the test period has been run.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  Z1. The model's gain: with independent quarters the standard deviation of the draws is between 0.35 and 0.90
#      points at 2.5% (sample 8.42) and between 0.6 and 1.4 at 1% (sample 13.36); the 95% interval lies inside 6.8
#      to 10.0 and inside 10.8 to 16.0. With blocks the standard deviations are 0.8 to 1.6 times those.
#  Z2. The model's breach rate on reaction days: standard deviation 0.10 to 0.25 points at 2.5% and 0.05 to 0.15 at
#      1% with independent quarters (a binomial with 57,004 independent days would give 0.066 and 0.042); both
#      intervals contain the nominal level, under both schemes.
#  Z3. The model's lead in loss over each of the four other forecasts is above zero at the 2.5% point of the draws,
#      at both levels, with independent quarters. With blocks the same holds at the 2.5% level; at 1% the lead over
#      the rescaled firm-only case (0.087 points) may not clear zero.
#  Z4. Breach rates on reaction days, the model's less the rescaled two-multiple forecast's (2.54 less 2.66 at
#      2.5%, 1.00 less 1.22 at 1%): the 95% interval contains zero at 2.5% and lies below zero at 1%.
#  Z5. Shortfall ratios on reaction days: the model's intervals contain 1 at both levels (standard deviations 0.05
#      to 0.12 at 97.5% and 0.07 to 0.18 at 99%); the unrescaled two-multiple forecast's lie above 1.5; the rescaled
#      two-multiple forecast's contains 1 at 97.5% and lies above 1 at 99%.
#  Z6. The share of stocks rejected by the test of the date terms: jackknife standard errors between 0.3 and 2.5
#      points for each of the three forecasts; GARCH-t's share less two standard errors is above 80%, and the
#      model's share plus two is below 16%. The mean of the draws is above the sample share for the model by at
#      least 2 points (the shift described above).
# What the outcome will mean. If Z1 and Z2 hold the headline is as sure as it reads, with honest intervals to print
# beside it. If Z3 fails for a lead, the paper must say that the model's lead over that forecast cannot be told
# from zero once seasons are the unit. If Z2 fails (an interval that excludes the nominal level) the claim "right
# on announcement days" must be put with its interval.
# Code test before the run: R149_TEST=1 (60 stocks, 200 draws) checks that a draw with every quarter taken once
# returns the sample value of every statistic, and that the closed form of the date test equals r124's statistic
# on each of the 60 stocks. No number from it is a result. It passed (2026-12-24). Its output for those 60 stocks was
# seen before the full run and after the predictions above were written, which were not changed: for the model's
# gain at 2.5% a standard deviation of 0.86 with independent quarters and 1.28 with blocks.
# Usage: python tools/r149_season_bootstrap.py   (needs r116rows.npz, r122rows.npz and r127rows_wide.npz under
#        data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
import r148_level_against_recalibration as X8
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r149"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); TEST = bool(os.environ.get("R149_TEST")); NB = 200 if TEST else 10000; BL = 4; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
G0, SA, FO, MD = X8.G0, X8.SA, X8.FO, X8.MD; SAR, FOR = "%s, rescaled" % SA, "%s, rescaled" % FO; NM = (G0, SA, FO, MD, SAR, FOR); CRIT = float(stats.chi2.ppf(0.95, 2))
def date_test(n, n0, n1, h, h0, h1):   # the Wald statistic of the two date terms, breach rate free (r111, r124's third statistic), from sums; arrays of any common shape
    no = n - n0 - n1; ok = (n0 > 0) & (n1 > 0) & (no > 0) & (h > 0) & (h < n); d = lambda a, b: a / np.where(b > 0, b, 1.0); po = d(h - h0 - h1, no); b0 = d(h0, n0) - po; b1 = d(h1, n1) - po
    a11 = d(1.0, n0) + d(1.0, no); a22 = d(1.0, n1) + d(1.0, no); a12 = d(1.0, no); det = a11 * a22 - a12 * a12; q = (a22 * b0 * b0 - 2 * a12 * b0 * b1 + a11 * b1 * b1) / np.where(det > 0, det, 1.0); p = d(h, n)
    return np.where(ok, q / np.where(ok, p * (1 - p), 1.0), np.nan)
def weights(G, rng):   # two sets of draws: counts of each of G quarters, independent; and from circular blocks of BL
    w1 = rng.multinomial(G, np.full(G, 1.0 / G), size=NB).astype(float); nb = G // BL; st = rng.integers(0, G, size=(NB, nb)); w2 = np.zeros((NB, G))
    for j in range(BL): np.add.at(w2, (np.repeat(np.arange(NB), nb), ((st + j) % G).ravel()), 1.0)
    return {"quarters": w1, "blocks": w2}
def summ(point, draws): return {"sample": R(point), "sd": R(np.nanstd(draws)), "2.5% and 97.5% points": [R(np.nanpercentile(draws, 2.5)), R(np.nanpercentile(draws, 97.5))]}
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); B = np.load(os.path.join(UD, "r122rows.npz")); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]
    y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v2, mu2, nu2 = (B[k].astype(float) for k in ("v", "mu", "nu")); v7, mu7, nu7 = (W[k].astype(float) for k in ("v", "mu", "nu"))
    if TEST: keep = nid < 60; nid, dd, typ, te, y, sig, mu, nu, v2, mu2, nu2, v7, mu7, nu7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v2, mu2, nu2, v7, mu7, nu7))
    X8.MINN = 5 if TEST else 50; st = T.stage(y, typ, te, nid, None, 1.0); lg("the two-multiple GARCH-t refitted"); r0 = typ == 0; r1 = typ == 1; ro = typ == 2
    F = {G0: (mu, sig ** 2, nu), SA: (st["mu"], st["v"], st["nu"]), FO: (mu2, v2, nu2), MD: (mu7, v7, nu7)}
    for base, name in ((SA, SAR), (FO, FOR)): c, v, n = F[base]; _, c63 = X8.factors((y - c) ** 2 / v, dd, r0); F[name] = (c, np.where(r0, c63 * v, v), n)
    per = pd.to_datetime(dd, unit="D").to_period("Q"); qc = per.year.values * 4 + per.quarter.values - 1; uq = np.unique(qc[te]); G = len(uq); qi = np.searchsorted(uq, qc); N = int(nid.max()) + 1; NS = len(np.unique(nid)); rng = np.random.default_rng(149); WT = weights(G, rng); ONE = np.ones((1, G))
    qs = lambda x, m: np.bincount(qi[te & m], x[te & m], G) if (te & m).any() else np.zeros(G)   # sums by quarter over test rows in a cell
    sq = lambda x, m: np.bincount(nid[te & m] * G + qi[te & m], x[te & m], N * G).reshape(N, G)   # sums by stock and quarter
    OUT = {"universe": "the 1,830 stocks and rows of r116; forecasts fixed before 2016 (rescaled ones built from past dates only); scored 2016-2024", "predictions_written_before_run": "see the script header (Z1-Z6)", "quarters": int(G), "draws per scheme": NB, "block length in quarters": BL, "stocks": NS, "5% point used for the date test (chi-squared, 2)": R(CRIT)}
    ALLD = np.ones(len(y), bool); one = np.ones(len(y)); CHK = []
    for a in AL:
        Q = {k: c + np.sqrt(v) * M.tq(a, n) for k, (c, v, n) in F.items()}; L = {k: (a - (y <= q)) * (y - q) for k, q in Q.items()}; H = {k: (y <= q).astype(float) for k, q in Q.items()}; ES = {k: c + np.sqrt(v) * X8.tes(a, n) for k, (c, v, n) in F.items()}; SH = {k: H[k] * y / ES[k] for k in NM}
        Lq = {k: qs(L[k], ALLD) for k in NM}; n0q = qs(one, r0); Hq = {k: qs(H[k], r0) for k in NM}; Sq = {k: qs(SH[k], r0) for k in NM}; cells = (("day after", r1), ("ordinary days", ro)); Sc = {(k, lab): (qs(SH[k], m), qs(one, m)) for k in (G0, MD) for lab, m in cells}
        nS, n0S, n1S = sq(one, ALLD), sq(one, r0), sq(one, r1); HS = {k: (sq(H[k], ALLD), sq(H[k], r0), sq(H[k], r1)) for k in (G0, SA, MD)}
        def stats_of(w):   # w: draws by quarters; returns a dict of arrays, one value per draw
            o = {}; base = w @ Lq[G0]; n0 = w @ n0q
            for k in NM[1:]: o["a. gain over GARCH-t, pct | %s" % k] = 100 * (1 - (w @ Lq[k]) / base)
            for k in NM[1:]:
                if k != MD: o["b. the model's lead, points of GARCH-t's loss | over %s" % k] = 100 * (w @ Lq[k] - w @ Lq[MD]) / base
            for k in NM: o["c. breach on reaction days, pct | %s" % k] = 100 * (w @ Hq[k]) / n0
            for k in (SAR, FOR): o["c. breach on reaction days, the model's less another's, points | %s" % k] = 100 * (w @ Hq[MD] - w @ Hq[k]) / n0
            for k in NM: o["d. shortfall ratio on reaction days | %s" % k] = (w @ Sq[k]) / (a * n0)
            for k in (SAR, FOR): o["d. shortfall ratio on reaction days, the model's less another's | %s" % k] = (w @ Sq[MD] - w @ Sq[k]) / (a * n0)
            for (k, lab), (s_, n_) in Sc.items(): o["d. shortfall ratio, %s | %s" % (lab, k)] = (w @ s_) / (a * (w @ n_))
            for k, (hS, h0S, h1S) in HS.items():
                sh = np.empty(len(w))
                for i in range(0, len(w), 500): ww = w[i:i + 500].T; dt = date_test(nS @ ww, n0S @ ww, n1S @ ww, hS @ ww, h0S @ ww, h1S @ ww); sh[i:i + 500] = 100 * np.nanmean(np.where(np.isnan(dt), np.nan, dt > CRIT), axis=0)   # a stock with no reaction day or no breach in a draw is left out of that draw's share
                o["e. share of stocks rejected by the date test at 5%%, pct | %s" % k] = sh
            return o
        P = stats_of(ONE); o = {}
        if TEST:   # the closed form of the date test against r124's statistic, stock by stock; and the sample values against direct sums
            for k in (G0, MD):
                mine = date_test(nS.sum(1), n0S.sum(1), n1S.sum(1), HS[k][0].sum(1), HS[k][1].sum(1), HS[k][2].sum(1))
                for i in np.unique(nid): m = te & (nid == i); Xi = np.column_stack([np.ones(m.sum()), r0[m], r1[m]]).astype(float); ref = T.three(H[k][m][None, :], Xi, a)[2][0]; assert (np.isnan(ref) and np.isnan(mine[i])) or abs(ref - mine[i]) < 1e-6 * max(1.0, abs(ref)), (k, i, ref, mine[i])
            assert abs(P["a. gain over GARCH-t, pct | %s" % MD][0] - 100 * (1 - L[MD][te].sum() / L[G0][te].sum())) < 1e-9 and abs(P["c. breach on reaction days, pct | %s" % MD][0] - 100 * H[MD][te & r0].mean()) < 1e-9; lg("code test passed at %g%%: the date test in closed form equals r124's, and a draw of every quarter once returns the sample values" % (100 * a))
        D = {s: stats_of(w) for s, w in WT.items()}
        for key in P:
            o[key] = {"sample": R(P[key][0])}
            for s in WT: d = D[s][key]; o[key][s] = {"sd": R(np.nanstd(d)), "2.5% and 97.5% points": [R(np.nanpercentile(d, 2.5)), R(np.nanpercentile(d, 97.5))]}
            if key.startswith("e."):   # jackknife: leave one quarter out
                jk = stats_of(np.ones((G, G)) - np.eye(G))[key]; o[key]["jackknife standard error, one quarter left out"] = R(np.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2))); o[key]["mean of the draws"] = {s: R(np.nanmean(D[s][key])) for s in WT}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
