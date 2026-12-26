# r159: what is the rest of CAViaR's lead over the model in ordinary years?
#
# r157 gave the model a leverage term. Over 2016 to 2024 the model with a leverage term is level with CAViaR given
# the same announcement variance at 2.5% (0.04 points of GARCH-t's loss), but the tie is 2020 against the rest: it
# is 0.32 points ahead in 2020 and 0.27 points behind in the other eight years (Diebold-Mariano -2.82). The
# leverage term accounts for 0.23 of CAViaR's 0.50-point lead over the model outside 2020, and the results note
# says that what the other half is, that run does not say. This script tests two explanations, both taken from
# results already in the note.
#   The tail. CAViaR fits the 2.5% quantile directly; the model takes it from a Student-t fitted by likelihood to
#     the whole distribution. An extreme-value tail fitted to the model's standardized surprises (r125: a
#     generalized Pareto distribution on the largest tenth of each stock's losses before 2016) lowered the
#     symmetric model's loss by 0.2% at 2.5% and 0.5% at 1%, all on ordinary days. Here the same tail is fitted to
#     the surprises of the model with a leverage term.
#   The response to a large shock. CAViaR's recursion is linear in the absolute return and a GARCH's is quadratic,
#     so after a very large return a GARCH raises its variance by far more. The first results of this project
#     (r71 to r76) found that after a large firm-specific shock only about a tenth of the variance GARCH-t adds is
#     there in the returns that follow, while after a market-wide shock the added variance is real. If that is
#     what separates the two recursions, CAViaR's remaining lead should sit on the days after large firm-specific
#     shocks, and the model's lead in 2020 on the days after market-wide ones.
# The model with a leverage term is estimated again with r157's code (its forecasts must reproduce r157's stored
# ones). A shock day for a stock is a day on which its return, standardized by that model, exceeds 3 in absolute
# value; a day is "after a shock" if one of the stock's previous ten trading days was a shock day; a shock day is
# market-wide if on that date at least 10% of the stocks have one, and firm-specific otherwise (a day after both
# kinds counts as after a market-wide shock). All of this uses only data up to the day before the forecast.
# Scored 2016 to 2024 on the 1,830 stocks, in points of GARCH-t's loss over all nine years.
#
# Known when this was written (2026-12-25): the numbers above; by year the model with a leverage term against
# CAViaR is -0.07, -0.08, -0.06, -0.07, +0.32, -0.04, +0.06, +0.02, -0.02 points at 2.5% and -0.09, -0.07, +0.03,
# 0.00, +0.91, +0.04, +0.14, +0.05, 0.00 at 1%; the extreme-value tail on the symmetric model was worth 0.2% and
# 0.5% of its loss (statistics 2.6 and 3.2). CAViaR's median recursion at 2.5% moves the quantile by 0.11 of a
# positive return and 0.22 of a negative one; the median clock with a leverage term puts 0.030 on a squared return
# and a further 0.076 on a negative one. The split by days after a shock has not been looked at for any pair of
# forecasts on these stocks.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2.5% unless a level is named):
#  Q1. The extreme-value tail lowers the loss of the model with a leverage term by 0.08 to 0.30 points at 2.5% and
#      by 0.25 to 0.70 at 1% over the nine years, with Diebold-Mariano statistics above 2, and changes its loss on
#      reaction days by under 0.02 points.
#  Q2. With that tail the gap to CAViaR outside 2020 falls from 0.27 points to between -0.05 and 0.20.
#  Q3. Days after a shock are 8% to 20% of the scored days. Outside 2020 at least half of CAViaR's 0.27-point lead
#      over the model with a leverage term (Student-t) is on them, with a statistic above 2 there, and on the
#      other days CAViaR's lead over the model with a leverage term and the extreme-value tail is under 0.08
#      points.
#  Q4. In 2020 the sign is the other way on those days: the model with a leverage term is ahead of CAViaR on days
#      after a shock, and at least half of its 0.32-point lead in 2020 is there.
#  Q5. The kind of shock decides the sign. Over the nine years CAViaR is ahead on days after a firm-specific shock
#      (statistic above 2) and the model with a leverage term is ahead or level on days after a market-wide one
#      (statistic above -1 for the model).
# What the outcome will mean. If Q2 and Q3 hold, the rest of CAViaR's lead in ordinary years is a quantile that
# is not tied to a Student-t and a recursion that discounts large one-off returns, both on ordinary days and
# neither a matter of the announcement clock, and the paper can say what the model's daily clock lacks in two
# clauses. If Q5 holds as well, the difference is the one this project started from. If the gap outside 2020
# stays above 0.20 points with the tail and is not on days after shocks, it remains unexplained and the paper
# keeps saying so.
# Code test before the run: R159_MAXN=40 (40 stocks) checks that the code runs through; with R159_MAXN set no
# loss is printed. It passed (2026-12-25). Its output was seen after the predictions above were written, which
# were not changed: on those 40 stocks 7.1% of scored days are after a firm-specific shock and 2.7% after a
# market-wide one (6.6% in 2020, 2.2% in other years; with 40 stocks "10% of the stocks" is four), and the median
# tail index is 0.06 on the surprises of the model with a leverage term. No forecast was scored.
# Usage: python tools/r159_rest_of_caviars_lead.py
#        (needs r116rows, r127rows_wide, r154rows and r157rows under data/panels/crsp_universe/, and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
import r125_garch_evt as E5
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r159"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R159_MAXN", "0")); NW = int(os.environ.get("R159_WORKERS", "14")); WIN, ZS, BROAD = 10, 3.0, 0.10; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
def tail(job): key, z = job; return key, E5.gpd(z)
if __name__ == "__main__":
    ALIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K4 = np.load(os.path.join(UD, "r154rows.npz")); K7 = np.load(os.path.join(UD, "r157rows.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7 = (W[k].astype(float) for k in ("v", "mu", "nu"))
    cavk = [K4["cavk_%d" % li].astype(float) for li in (0, 1)]; lev7 = [K7["lev_%d" % li].astype(float) for li in (0, 1)]
    if MAXN: keep = nid < MAXN; nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7)); cavk = [c[keep] for c in cavk]; lev7 = [c[keep] for c in lev7]
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; D = (y, typ, te, nid, cut); N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; dm = T.dmf(dd)
    Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0)
    with Pool(NW) as pool:
        S0 = L7.routine(D, Clock, False, None, pool); S1 = L7.routine(D, Clock, True, S0["X"], pool); zL = (y - S1["mu"]) / np.sqrt(S1["v"]); zM = (y - mu7) / np.sqrt(v7)
        PL = dict(pool.map(tail, [(i, zL[s:e][pre[s:e]]) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))], chunksize=16)); PM = dict(pool.map(tail, [(i, zM[s:e][pre[s:e]]) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))], chunksize=16))
    PL = np.array([PL[i] for i in range(N)]); PM = np.array([PM[i] for i in range(N)]); lg("the model with a leverage term estimated again (gamma %.4f, kappa_1 %.3f); tails fitted, median xi %.3f on its surprises and %.3f on the model's" % (S1["p5"][3], S1["k5"], np.median(PL[:, 0]), np.median(PM[:, 0])))
    if not MAXN:
        for li, a in enumerate(AL): dev = float(np.quantile(np.abs((S1["mu"] + np.sqrt(S1["v"]) * M.tq(a, S1["nu"]))[te] / lev7[li][te] - 1), 0.999)); assert dev < 1e-3, "r157's stored forecast is not reproduced (%.5f)" % dev
        lg("r157's stored forecasts reproduced")
    # days after a shock, from the model with a leverage term: uses returns up to the day before
    shock = np.abs(zL) > ZS; cnt = pd.Series(shock).groupby(dd).mean(); broad_date = cnt[cnt >= BROAD].index.values; sb = shock & np.isin(dd, broad_date); sf = shock & ~sb
    def after(flag):   # one of the stock's previous WIN trading days carries the flag
        c = np.concatenate([[0], np.cumsum(flag.astype(np.int64))]); idx = np.arange(len(flag)); lo = np.maximum(idx - WIN, cut[:-1][nid]); return (c[idx] - c[lo]) > 0
    aB = after(sb); aF = after(sf) & ~aB; aN = ~(aB | aF); yr = dd.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970; y20 = yr == 2020
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (Q1-Q5)", "definitions": {"shock": "absolute standardized return under the model with a leverage term above %g" % ZS, "after a shock": "a shock on one of the stock's previous %d trading days" % WIN, "market-wide shock": "a shock on a date when at least %g%% of the stocks have one" % (100 * BROAD)},
           "share of scored days, pct": {"after a firm-specific shock": R(100 * aF[te].mean(), 2), "after a market-wide shock": R(100 * aB[te].mean(), 2), "after a market-wide shock, 2020": R(100 * aB[te & y20].mean(), 2), "after a market-wide shock, other years": R(100 * aB[te & ~y20].mean(), 2), "after a firm-specific shock, 2020": R(100 * aF[te & y20].mean(), 2), "after a firm-specific shock, other years": R(100 * aF[te & ~y20].mean(), 2)}, "dates with a market-wide shock, 2016-2024": int(len(np.unique(dd[te & sb]))), "of them in 2020": int(len(np.unique(dd[te & sb & y20]))), "median tail index: the model with a leverage term, the model": [R(np.median(PL[:, 0])), R(np.median(PM[:, 0]))]}
    if MAXN: lg("test run on %d stocks ends here: %s" % (MAXN, json.dumps(OUT["share of scored days, pct"]))); sys.exit(0)
    LVN, LEN, CVN, MDN, MEN = "the model with a leverage term", "the model with a leverage term and an extreme-value tail", "CAViaR with the model's announcement variance, scheduled days kept in", "the model", "the model with an extreme-value tail"
    for li, a in enumerate(AL):
        Q = {"GARCH-t": mu + sig * M.tq(a, nu), MDN: mu7 + np.sqrt(v7) * M.tq(a, nu7), MEN: mu7 + np.sqrt(v7) * PM[nid, 4 + 2 * li], LVN: S1["mu"] + np.sqrt(S1["v"]) * M.tq(a, S1["nu"]), LEN: S1["mu"] + np.sqrt(S1["v"]) * PL[nid, 4 + 2 * li], CVN: cavk[li]}; L = {k: M.pin(y, q, a) for k, q in Q.items()}; tot = L["GARCH-t"][te].sum()
        pts = lambda k1, k2, m: [R(100 * (L[k2] - L[k1])[te & m].sum() / tot, 3), dm(L[k2] - L[k1], te & m)]   # k1 ahead of k2 on rows m: points of GARCH-t's loss over all years, Diebold-Mariano on those rows
        ALLD = np.ones(len(y), bool); PER = (("all years", ALLD), ("2020", y20), ("other years", ~y20)); GRP = (("all days", ALLD), ("after a firm-specific shock", aF), ("after a market-wide shock", aB), ("after any shock", aF | aB), ("other days", aN))
        o = {"gain over GARCH-t, pct of its loss": {k: R(100 * (1 - L[k][te].sum() / tot), 2) for k in list(Q)[1:]}, "breach, pct, all days / ordinary days / reaction days": {k: [R(100 * (y <= q)[te & m].mean(), 2) for m in (ALLD, ro, r0)] for k, q in Q.items()}}
        o["the extreme-value tail on the model with a leverage term: points (Diebold-Mariano)"] = {p: pts(LEN, LVN, m) for p, m in PER}; o["the same tail on the model"] = {p: pts(MEN, MDN, m) for p, m in PER}; o["the extreme-value tail on the model with a leverage term, reaction days"] = pts(LEN, LVN, r0)
        for nm, k in (("CAViaR ahead of the model with a leverage term", LVN), ("CAViaR ahead of the model with a leverage term and an extreme-value tail", LEN), ("CAViaR ahead of the model", MDN)): o[nm + ": points (Diebold-Mariano)"] = {p: {g: pts(CVN, k, m & gm) for g, gm in GRP} for p, m in PER}
        o["breach of each forecast by group of days, pct"] = {k: {g: R(100 * (y <= Q[k])[te & gm].mean(), 2) for g, gm in GRP} for k in (LVN, LEN, CVN)}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
