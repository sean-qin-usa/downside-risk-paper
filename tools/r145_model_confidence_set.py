# r145: a model confidence set over the designs of the paper's table, with and without the date.
#
# The paper compares the model with other designs pair by pair (Diebold-Mariano statistics against GARCH-t and
# against the model). Pairwise tests do not say which forecasts survive when all are compared at once. This script
# computes the model confidence set of Hansen, Lunde and Nason (2011) at the 90% level over every forecast in the
# paper's table of designs, for the quantile loss at 2.5% and 1%, on daily cross-sectional mean losses, 2016 to 2024.
#
# Candidates on the 1,830 stocks (estimated before 2016; nothing is fitted here except what the earlier scripts fit):
#   without the date   GARCH-t (r116); asymmetric CAViaR and the one-factor score-driven design (r119); GARCH with an
#                      extreme-value tail (r125); gradient-boosted trees on the Beta-t-EGARCH scale (r140)
#   with the date      GARCH-t with two multiples per stock (as r130); the firm-only case (r122); the model (r127);
#                      CAViaR and the score-driven design with the model's announcement variance (as r128); the
#                      model with an extreme-value tail in place of its Student-t quantile (as r125 on r127's rows);
#                      the trees with the date as an input only (reaction day, day after, days since the last
#                      report: r140); the trees with the model's announcement variance in their scale and the same
#                      inputs (r140)
# A second set adds the model with the day-after share (r134), which the paper reports as an extension.
# On the 1,413 stocks with five-minute realized variance: GARCH-t, the model, and Realized GARCH and HAR as published
# and with the model's announcement variance handed over as it is (form A of r135; nothing is estimated for them).
# For each set: all days, and reaction days alone (dates with at least one). The set is computed with the T-max and
# the range statistic, a stationary bootstrap with mean block length 10 and 63 trading days, 5,000 draws, seed 0.
#
# Known when this was written (2026-12-24), all pairwise: against GARCH-t the model gains 8.42% and 13.36%; CAViaR
# with the announcement variance 9.01% and 13.16% (0.65% ahead of the model at 2.5%, statistic 1.96; 0.23% behind at
# 1%); the score-driven design with it 6.39% and 8.35%; the model with an extreme-value tail 8.62% and 13.83% (2.6
# and 3.2 against the model); the trees with the announcement variance and calendar inputs 10.02% and 15.59% (1.75%
# and 2.57% ahead of the model, statistics 6.7 and 7.1; level with it on reaction days, -0.8 and -0.3) and 0.79% and
# 1.03% ahead of the trees with the date as an input only (8.9 and 5.6); the firm-only case 0.17 and 0.21 points of
# GARCH-t's loss behind the model (5.8 and 4.8); the day-after share 0.07 and 0.08 points ahead of it. On the
# intraday panel Realized GARCH with the announcement variance is 0.56% and 0.59% behind the model (-0.7 and -0.5).
# No confidence set has been computed over these candidates.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (p is the confidence-set p-value; a forecast is in the 90% set if p >= 0.10):
#  W1. No forecast without the date is in any set. On the universe GARCH-t, CAViaR, the score-driven design,
#      GARCH-EVT and the trees, and on the intraday panel GARCH-t, Realized GARCH and HAR as published, each have
#      p <= 0.01: all days and reaction days, both levels, both block lengths, both statistics.
#  W2. The date without the model's announcement variance is not enough. Over all days, at both levels, GARCH-t with
#      two multiples per stock (p <= 0.01), the firm-only case (p <= 0.05) and the trees with the date as an input
#      only (p <= 0.05) are out of the set.
#  W3. All days, universe: the trees with the model's announcement variance have the lowest loss and p = 1 at both
#      levels. The model with its Student-t quantile is out at both levels (p < 0.10), and so are the model with an
#      extreme-value tail, CAViaR with the announcement variance (both p < 0.10) and the score-driven design with it
#      (p <= 0.01). The all-days set is one forecast.
#  W4. Reaction days, universe: the model is in the set at both levels, with the model with an extreme-value tail
#      and the trees with the announcement variance; CAViaR with it is in at 2.5%. GARCH-t with two multiples per
#      stock and the trees with the date as an input only are out (p <= 0.01); the firm-only case is out at 2.5%.
#  W5. Intraday panel, all days: the model, Realized GARCH with the announcement variance and HAR with it are all in
#      the set at both levels.
#  W6. With the day-after share among the candidates no other forecast changes sides, and its p-value over all days
#      is at least the model's at both levels.
# What the outcome will mean. If W1 and W2 hold, every forecast that survives carries the model's announcement
# variance, which is the paper's third claim. If W3 holds, the paper has to say in so many words that its own
# Student-t quantile is not the best use of that variance: a flexible quantile on a robust scale with the same
# announcement variance is, by a margin the pairwise table already shows. If the trees with the date as an input
# only are in a set, a flexible model given the calendar does not need the model, and the claim is weaker.
# Code test before the run: R145_TEST=1 computes the sets on 300 dates and 200 draws to check that the code runs;
# its output was not read for results.
# ADDED ON 2026-12-25, BEFORE THE RUN WITH R145_KEPT=1. r154 estimated CAViaR and the score-driven design again
# with the reaction day and the day after kept in their recursions, as the model's own daily clock has them. Kept
# in, CAViaR gains 9.22% and 13.51% over GARCH-t (9.01% and 13.16% before) and is 0.87% ahead of the model at 2.5%
# (statistic 2.74); the score-driven design gains 6.45% and 8.52%; neither changes on reaction days. With
# R145_KEPT=1 the universe's sets are computed again with those two forecasts in place of the earlier two (the
# kept-in forecasts of r154rows.npz; every other candidate, the bootstrap and the seed as before; the intraday
# panel is not run again) and written to universe_kept_in.json. Known: with the days left out CAViaR's p-values
# over all days were 0.000 to 0.018 and the set was the trees alone; on reaction days the set was the model, the
# model with an extreme-value tail, CAViaR and the trees, with the score-driven design out at p-values of 0.05 to
# 0.09 at 2.5%. PREDICTIONS:
#  X1. Over all days the set is still one forecast, the trees with the model's announcement variance, at both
#      levels and in all four variants; CAViaR's largest p-value is below 0.08 and the model's stay below 0.02.
#  X2. On reaction days the set is the same four forecasts at both levels in every variant. The score-driven
#      design stays out at 1% in every variant and at 2.5% in at least three of the four (its p-values there were
#      close to 0.10 and may cross it in one).
# ADDED ON 2026-12-25, BEFORE r157 WAS RUN AND BEFORE THE RUN WITH R145_LEV=1. r157 estimates the model again with
# a leverage term in each stock's daily clock and stores its forecast. With R145_LEV=1 the kept-in sets of the
# run above are computed again with that forecast among the table's candidates (every other candidate, the
# bootstrap and the seed as before; the model with the day-after share is left out), and a second set adds r150's
# GJR-GARCH with a skewed t and the model's multiples, as r157 fits it again; written to universe_leverage.json.
# Known: over all days the set has been the trees with the model's announcement variance alone, with the model's
# p-values at most 0.004 and CAViaR's at most 0.023; r150's forecast gains 9.42% and 14.82% over GARCH-t where the
# trees gain 10.02% and 15.59%, and its lead over the model has statistics of only 2.65 and 2.60, so its loss
# differences are noisy. Nothing of r157 is known but a code test on 40 stocks that scored no forecast.
# PREDICTIONS:
#  Y1. Over all days the model with a leverage term has a p-value above the model's and above CAViaR's in every
#      variant at both levels.
#  Y2. Over all days at 1% it is in the 90% set, with the trees, in at least three of the four variants. At 2.5%
#      its p-value is between 0.02 and 0.30, and we make no call on which side of 0.10 it falls.
#  Y3. On reaction days it is in the set at both levels in every variant, the four earlier members stay in, and
#      the score-driven design stays out at 1%.
#  Y4. Adding r150's forecast moves no other forecast across 0.10 over all days at 1%, and it is itself in the
#      set there in at least three of the four variants.
# What the outcome will mean. If Y2 holds at 1%, a parametric model with the announcement variance and a leverage
# term cannot be told from the best forecast of the table at that level, and the paper's sentence that its own
# quantile is outside the all-days set applies to the symmetric clock and not to the announcement variance. If it
# is out at both levels, the trees' lead is more than the leverage term.
# ADDED AFTER THE RUN WITH R145_LEV=1 WAS SEEN (2026-12-25; no predictions). With the model with a leverage term
# among the candidates the two statistics disagree over all days: the range statistic leaves the trees with the
# announcement variance alone, as before, and the T-max statistic keeps three more forecasts, among them CAViaR
# with the announcement variance and the trees with the date as an input only, which every earlier run had put
# out. The T-max statistic measures each forecast against the average of those still in the set, so one forecast
# whose loss is variable widens every comparison. To show whether that is what happened, the run with R145_LEV=1
# now also reports, for the all-days losses: the pairwise statistic of each forecast against the trees with the
# announcement variance (daily means, Newey-West with ten lags), and each forecast's statistic against the average
# of a set of three (those trees, the trees with the date as an input only, CAViaR with the announcement variance)
# and of the same set with the model with a leverage term added. Nothing else in the run changes (same seed).
# Usage: python tools/r145_model_confidence_set.py
#        (needs r116rows, r119rows, r122rows, r127rows_wide, r134rows, r118rows_rv5 and r140q under
#         data/panels/crsp_universe/; the last is written by R140_SAVE_Q=1 python tools/r140_flexible_models_on_the_universe.py)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from arch.bootstrap import MCS
import r122_model_final_form as M
import r124_three_checks as T
import r125_garch_evt as E5
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r145"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); TEST = bool(os.environ.get("R145_TEST")); REPS = 200 if TEST else int(os.environ.get("R145_REPS", "5000")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
RES = lambda r, f="universe.json": json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", r, f)))
G0, SA, FO, MD, DA = "GARCH-t", "GARCH-t with two multiples per stock", "the firm-only case", "the model", "the model with the day-after share"; WV = " with the model's announcement variance"; EV = "the model with an extreme-value tail"
TB, TC, TJ = "trees on the robust scale", "trees on the robust scale, calendar inputs", "trees on the robust scale with the model's announcement variance, calendar inputs"
def sets(L, dd, cells, extra=None):   # L: name -> loss by row (test rows only); returns the confidence sets by cell, block length and statistic
    out = {}
    for lab, m in cells:
        S = pd.DataFrame({k: v[m] for k, v in L.items()}).groupby(dd[m]).mean()
        if TEST: S = S.iloc[:300]
        base = S[G0].mean(); blk = {"dates": int(len(S)), "loss, percent below GARCH-t's (mean of daily means)": {k: R(100 * (1 - S[k].mean() / base), 2) for k in S.columns}}
        for cols, tag in ((([c for c in S.columns if c != extra]), "the table's forecasts"),) + (((list(S.columns), "with " + extra),) if extra else ()):
            for b in (10, 63):
                for meth in ("max", "R"):
                    mc = MCS(S[cols], size=0.10, reps=REPS, block_size=b, method=meth, bootstrap="stationary", seed=0); mc.compute(); pv = mc.pvalues["Pvalue"]
                    blk["%s; block %d; %s" % (tag, b, {"max": "T-max", "R": "range"}[meth])] = {"in the 90% set": [str(k) for k in mc.included], "p-values": {str(k): R(v) for k, v in pv.items()}}
        out[lab] = blk
    return out
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); B = np.load(os.path.join(UD, "r122rows.npz")); D = np.load(os.path.join(UD, "r119rows.npz")); W = np.load(os.path.join(UD, "r127rows_wide.npz")); X = np.load(os.path.join(UD, "r134rows.npz")); TQ = np.load(os.path.join(UD, "r140q.npz"))
    nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v2, mu2, nu2 = (B[k].astype(float) for k in ("v", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); v4, mu4, nu4 = (X[k].astype(float) for k in ("v", "mu", "nu"))
    N = int(nid.max()) + 1; pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; J7 = np.where(r0, v7 - h7, 0.0); P119 = RES("r119")["parameters_pre_2016"]; m_ = pre & o; ysq = np.bincount(nid[m_], y[m_] ** 2, N) / np.bincount(nid[m_], minlength=N)
    def clock(q, d1, J): k2 = np.bincount(nid[m_], q[m_] ** 2, N) / np.bincount(nid[m_], minlength=N) / ysq; s2 = q ** 2 / k2[nid]; return np.where(r0, np.sqrt(1 + J / s2), np.where(r1, d1, 1.0))   # as r128
    st = T.stage(y, typ, te, nid, None, 1.0); lg("the two-multiple GARCH-t refitted")
    z1 = (y - mu) / sig; z7 = (y - mu7) / np.sqrt(v7); cut = np.flatnonzero(np.diff(nid)) + 1; s_ = np.concatenate([[0], cut]); e_ = np.concatenate([cut, [len(y)]])
    with Pool(8) as pool: res = dict((k, (a_, b_)) for k, a_, b_ in pool.map(E5.work, [(i, z1[s:e][pre[s:e]], z7[s:e][pre[s:e]]) for i, (s, e) in enumerate(zip(s_, e_))], chunksize=16))
    P1 = np.array([res[i][0] for i in range(N)]); P7 = np.array([res[i][1] for i in range(N)]); lg("extreme-value tails fitted; median xi %.3f and %.3f" % (np.median(P1[:, 0]), np.median(P7[:, 0])))
    LEV = bool(os.environ.get("R145_LEV")); KEPT = bool(os.environ.get("R145_KEPT")) or LEV; K4 = np.load(os.path.join(UD, "r154rows.npz")) if KEPT else None; K7 = np.load(os.path.join(UD, "r157rows.npz")) if LEV else None; LV, SK = "the model with a leverage term", "GJR with a skewed t and the model's multiples"
    OUT = {"universe": "the 1,830 stocks and rows of r116; every forecast estimated before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header (W1-W6)" if not KEPT else "see the script header (X1, X2); CAViaR and the score-driven design with the announcement variance are r154's kept-in forecasts", "bootstrap draws": REPS, "level of the set": "90%", "loss": "quantile loss, daily cross-sectional means"}
    yt, ddt = y[te], dd[te]; CELL = (("all days", np.ones(int(te.sum()), bool)), ("reaction days", r0[te])); U = {}
    for li, a in enumerate(AL):
        cav, cavm, gv, gvm = (D["%s_%d" % (k, li)].astype(float) for k in ("cav", "cavm", "gv", "gvm")); c1c, c1g = P119["CAViaR with the date"]["c1"], P119["score-driven with the date"]["c1"]; tq = lambda n: M.tq(a, n)
        V = {G0: mu + sig * tq(nu), "CAViaR": cav, "score-driven": gv, "GARCH-EVT": mu + sig * P1[nid, 4 + 2 * li], SA: st["mu"] + np.sqrt(st["v"]) * tq(st["nu"]), FO: mu2 + np.sqrt(v2) * tq(nu2), MD: mu7 + np.sqrt(v7) * tq(nu7),
             "CAViaR" + WV: cavm * clock(cavm, c1c, J7), "score-driven" + WV: gvm * clock(gvm, c1g, J7), EV: mu7 + np.sqrt(v7) * P7[nid, 4 + 2 * li], DA: mu4 + np.sqrt(v4) * tq(nu4)}
        if KEPT: V["CAViaR" + WV] = K4["cavk_%d" % li].astype(float); V["score-driven" + WV] = K4["gvk_%d" % li].astype(float)
        L = {k: M.pin(y, q, a)[te] for k, q in V.items()}
        for k in (TB, TC, TJ): L[k] = M.pin(yt, TQ["%s|%s" % (k, a)].astype(float), a)
        L = {k: L[k] for k in (G0, "CAViaR", "score-driven", "GARCH-EVT", TB, SA, FO, TC, MD, "CAViaR" + WV, "score-driven" + WV, EV, TJ, DA)}
        if LEV: del L[DA]; L[LV] = M.pin(y, K7["lev_%d" % li].astype(float), a)[te]; L[SK] = M.pin(y, K7["sk_%d" % li].astype(float), a)[te]
        U[str(a)] = sets(L, ddt, CELL, SK if LEV else DA); lg("universe, %s%%: %s" % (100 * a, json.dumps(U[str(a)])))
        if LEV:   # added after the run was seen: why the two statistics disagree
            Sd = pd.DataFrame(L).groupby(ddt).mean(); CW = "CAViaR" + WV
            def tst(x): x = np.asarray(x, float); m_ = x.mean(); x = x - m_; v = np.mean(x * x) + sum(2 * (1 - k / 11) * np.mean(x[k:] * x[:-k]) for k in range(1, 11)); return R(m_ / np.sqrt(max(v / len(x), 1e-18)), 2)
            dev = lambda cols: {c: tst(Sd[c] - Sd[cols].mean(axis=1)) for c in cols}
            U[str(a)]["all days, added after the run"] = {"pairwise statistic against the trees with the model's announcement variance (positive: the trees have the lower loss)": {c: tst(Sd[c] - Sd[TJ]) for c in (TC, CW, MD, EV, LV, SK)}, "standard deviation of the daily difference from those trees, percent of GARCH-t's mean daily loss": {c: R(100 * (Sd[c] - Sd[TJ]).std() / Sd[G0].mean(), 2) for c in (TC, CW, MD, EV, LV, SK)},
                                                     "statistic against the average of the set: three forecasts": dev([TJ, TC, CW]), "statistic against the average of the set: the three and the model with a leverage term": dev([TJ, TC, CW, LV])}; lg("added: %s" % json.dumps(U[str(a)]["all days, added after the run"]))
    OUT["1,830 stocks"] = U
    if LEV:
        OUT["predictions_written_before_run"] = "see the script header (Y1-Y4); CAViaR and the score-driven design with the announcement variance are r154's kept-in forecasts; the model with a leverage term and the GJR forecast are r157's"
        if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe_leverage.json"), "w"), indent=1); lg("wrote the result file (with the leverage term)")
        sys.exit(0)
    if KEPT:
        if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe_kept_in.json"), "w"), indent=1); lg("wrote the result file (kept-in designs)")
        sys.exit(0)
    # the intraday panel, as r135 builds it (form A: the model's announcement variance as it is on the design's own daily clock)
    Zr = np.load(os.path.join(UD, "r118rows_rv5.npz")); P118 = RES("r118", "rv5.json")["parameters_pre_2016"]; u = Zr["use"]; perm, d2, ty2, te2 = Zr["permno"][u], Zr["d"][u], Zr["typ"][u], Zr["te"][u]; y2 = Zr["y"][u].astype(float); col = lambda p_, k: Zr[p_ + k][u].astype(float)
    key = A["names"][nid].astype(np.int64) * 100000 + dd; od = np.argsort(key, kind="stable"); k_ = perm.astype(np.int64) * 100000 + d2; j = od[np.minimum(np.searchsorted(key[od], k_), len(od) - 1)]; assert np.array_equal(key[j], k_) and np.allclose(A["y"][j], y2, atol=1e-3) and np.array_equal(typ[j], ty2)
    q0, q1 = ty2 == 0, ty2 == 1; Jr = np.where(q0, (v7 - h7)[j], 0.0); F = {G0: (mu[j], sig[j] ** 2, nu[j]), MD: (mu7[j], v7[j], nu7[j])}
    for nm in ("Realized GARCH", "HAR"):
        c0, c1 = P118[nm]["multipliers_two_clocks"]; k2 = nm + ", two clocks"; cen, n2 = col("cen__", k2), col("nu__", k2); s = col("sd__", k2); h = np.where(q0, s / c0, np.where(q1, s / c1, s)) ** 2
        F[nm] = (col("cen__", nm), col("sd__", nm) ** 2, col("nu__", nm)); F[nm + WV] = (cen, np.where(q0, h + Jr, np.where(q1, c1 ** 2 * h, h)), n2)
    I = {"stocks": int(len(np.unique(perm)))}
    for a in AL:
        L = {k: M.pin(y2, c + np.sqrt(v) * M.tq(a, n), a)[te2] for k, (c, v, n) in F.items()}; L = {k: L[k] for k in (G0, "Realized GARCH", "HAR", MD, "Realized GARCH" + WV, "HAR" + WV)}
        I[str(a)] = sets(L, d2[te2], (("all days", np.ones(int(te2.sum()), bool)), ("reaction days", q0[te2]))); lg("intraday panel, %s%%: %s" % (100 * a, json.dumps(I[str(a)])))
    OUT["stocks with five-minute realized variance"] = I
    if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
