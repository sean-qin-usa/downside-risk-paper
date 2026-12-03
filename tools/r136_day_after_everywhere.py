# r136: the model with the day-after share, in every result that still used kappa_1 h for the day after.
#
# r133 and r134 found that the day after an announcement takes a share of the announcement variance,
#     v_t = kappa' h_t + c J_{t-1}      (kappa' 1.44, c 0.044 in the United States, daily clocks re-estimated),
# and confirmed it with re-estimated clocks and in thirteen other markets. The comparisons with other designs, the
# model's summary statistics, the portfolios, the split dates and the standard errors were all computed with
# kappa_1 h. This script repeats them with the rows r134 saved (r134rows.npz), changing nothing else:
#   summary   tools/r130_model_summary.py with R130_ROWS=r134rows.npz          -> r130/universe_day_after.json
#   designs   tools/r128_designs_with_the_level.py with R128_ROWS=r134rows.npz -> r128/universe_day_after.json
#             (each design keeps its own day-after multiplier, as before, and is also given the model's excess
#              variance on the day after in the way it is given the reaction day's: scale times sqrt(1 + X / s2))
#   evt       tools/r125_garch_evt.py with R125_ROWS=r134rows.npz              -> r125/universe_day_after.json
#   books     tools/r131_books_with_the_model.py with R131_EXTRA_ROWS=r134rows.npz -> r131/universe_day_after.json
#   split     here: the split dates 2012 and 2018 of r127, with the day-after form fitted in each estimation sample
#             and the daily clocks re-estimated with it                         -> r136/universe.json
#   se        here: kappa' and c with a bootstrap over the quarters of the estimation sample (1,000 replications,
#             daily clocks and the reaction day's announcement variance taken as known) -> r136/universe.json
#
# Written on 2026-12-03 with r134 known (United States: the form lowers the loss over all days by 0.068 and 0.083
# points of GARCH-t's loss, the day after is breached on 2.80% and 1.16% in place of 3.46% and 1.53%, the date test
# with simulated critical values rejects for 7.3% and 6.3% of stocks) and every result of r125 to r135 known.
# (After the predictions were written and before the runs, a five-replication test of the code for the standard
# errors was seen; nothing was changed.)
# PREDICTIONS, WRITTEN BEFORE THE RUNS:
#  D1 (summary). The model's probability that GARCH-t's VaR is breached on the day after, which was 3.79% and 1.60%
#      against 4.59% and 1.86% realized, rises to between 4.0% and 4.6% at 2.5% and between 1.65% and 1.95% at 1%. On
#      reaction days it stays between 22.2% and 22.8% at 2.5%, and the rank correlation across stocks stays at or
#      above 0.70 at both levels. The joint-loss Diebold-Mariano statistic against GARCH-t is above 12 at both.
#  D2 (designs, own multiplier on the day after). Nothing but the reaction day's variance changes for a design, and
#      that barely: gains over GARCH-t within 0.05 points of r128's (CAViaR 9.01% and 13.16%, score-driven 6.39% and
#      8.35%) and reaction-day breach rates within 0.1 point (2.98% and 3.08% at 2.5%).
#  D3 (designs, the model's day-after variance). The breach rate on days after at 2.5% falls from 3.44% to between
#      2.6% and 3.1% for CAViaR and from 3.26% to between 2.5% and 3.0% for the score-driven design, and each loss
#      over all days falls by 0.03 to 0.10 points of GARCH-t's loss (Diebold-Mariano above 3).
#  D4 (designs against the model). CAViaR with the model's two variances against the model with the day-after
#      share, over all days: lower loss by 0.3% to 0.9% of the model's at 2.5% with a statistic between 1 and 2.6,
#      and between -0.8% and +0.3% at 1% with a statistic under 2 in absolute value. The score-driven design stays
#      behind by 1.9% to 2.6% and 5.3% to 6.3%.
#  D5 (evt). With the extreme-value tail the model gains 8.6% to 8.8% and 13.8% to 14.0% over GARCH-t; the tail
#      against the Student-t inside the model is worth 0.15% to 0.30% at 2.5% (above 2) and 0.4% to 0.7% at 1% (above
#      2.5).
#  D6 (books). Hedged books at 2.5%: the gain with the day-after share is within 0.15 points of the model's at every
#      size, and the paired difference is between -0.05 and +0.20 points at every size, positive at four or more of
#      the six.
#  D7 (split). In both splits kappa' is between 1.25 and 1.70 and c between 0.02 and 0.07; the breach rate on days
#      after at 2.5% falls from 3.34% to between 2.6% and 3.0% (2012) and from 3.07% to between 2.4% and 2.9% (2018);
#      the loss over all days is lower than with kappa_1 by 0.03 to 0.12 points at 2.5% (Diebold-Mariano above 3);
#      the reaction-day breach rate moves by less than 0.1 point.
#  D8 (se). The bootstrap standard deviation of kappa' is between 0.03 and 0.08 and of c between 0.004 and 0.015; the
#      95% interval of c excludes zero; the two are negatively correlated (below -0.4).
# How to read it. If D2 to D4 and D6 hold, folding the day-after share into the paper's model changes no comparison
# and the paper can state one model throughout. If a comparison changes sign or significance, the paper reports the
# model with kappa_1 and the day-after share as an extension, as now.
# Usage: python tools/r136_day_after_everywhere.py [summary|designs|evt|books|split|se|all]
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
HERE = os.path.dirname(os.path.abspath(__file__)); ROWS = "r134rows.npz"; AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
CMD = {"summary": ("r130_model_summary.py", {"R130_ROWS": ROWS}), "designs": ("r128_designs_with_the_level.py", {"R128_ROWS": ROWS}), "evt": ("r125_garch_evt.py", {"R125_ROWS": ROWS}), "books": ("r131_books_with_the_model.py", {"R131_EXTRA_ROWS": ROWS})}
def out_file():
    import r122_model_final_form as M; d = os.environ.get("R136_OUT") or os.path.join(M.ROOT, "results", "paper", "diagnostics", "r136"); os.makedirs(d, exist_ok=True); return os.path.join(d, "universe.json")
def merge(key, val):
    f = out_file(); O = json.load(open(f)) if os.path.exists(f) else {"universe": "the 1,830 stocks and rows of r116", "predictions_written_before_run": "see the script header (D1-D8)"}; O[key] = val; json.dump(O, open(f, "w"), indent=1)
def split():
    import r122_model_final_form as M, r124_three_checks as T, r127_common_level as C7, r134_day_after_confirmed as D4   # the last installs the daily filter that takes a variance on the day after
    LIB = C7._lib(); nid0, dd0, typ0, te0, y0 = T.load(); OUT = {}
    for yr in (2012, 2018):
        cutd = int((np.datetime64("%d-12-31" % yr) - np.datetime64("1970-01-01")).astype(int)); te_ = dd0 > cutd; g = pd.DataFrame({"n": nid0, "pre": ~te_, "r0pre": (~te_) & (typ0 == 0), "te": te_}).groupby("n").sum(); keep = g.index[(g.pre >= 1000) & (g.r0pre >= 12) & (g.te >= 250)].values
        m = np.isin(nid0, keep); nid = pd.factorize(nid0[m])[0].astype(np.int64); dd, typ, te, y = dd0[m], typ0[m], te_[m], y0[m]; pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; dm = T.dmf(dd); lg("split %d: %d stocks, %d rows, %d scored" % (yr, len(keep), len(y), te.sum()))
        Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); G = T.stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = T.stage(y, typ, te, nid, None, 1.0)
        CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); C = T.stage(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); kD = CC.kappa1()
        p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); S = T.stage(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, _ = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"])); lg("split %d: the model as in r127, kappa_1 %.3f" % (yr, k5))
        i1, i0 = D4.after_rows(nid, typ); _, ka, ca, J0a, _ = D4.fit_after(y, S["mu"], S["h"], S["nu"], J5, typ, pre, i1, i0); S2 = T.stage(y, typ, te, nid, J5 + ca * J0a, ka); C6 = Clock(S2["h"], S2["mu"], S2["nu"]); p6, _ = C6.fit(True, True, p5[:3]); J6, _, _ = C6.rows(p6)
        k1b, kb, cb, J0b, llb = D4.fit_after(y, S2["mu"], S2["h"], S2["nu"], J6, typ, pre, i1, i0); v6 = np.where(r0, S2["h"] + J6, np.where(r1, kb * S2["h"] + cb * J0b, S2["h"])); MO, DA = "the model with kappa_1", "the model with the day-after share"
        F = {"GARCH-t": (G["mu"], np.sqrt(G["v"]), G["nu"]), MO: (S["mu"], np.sqrt(v5), S["nu"]), DA: (S2["mu"], np.sqrt(v6), S2["nu"])}; K = list(F); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
        row = {"stocks": int(len(keep)), "scored_rows": int(te.sum()), "numbers": {"kappa_1": R(k5), "kappa'": R(kb), "c": R(cb, 4), "kappa_1 alone on the re-estimated clocks": R(k1b), "log-likelihood on days after in the estimation sample, over kappa_1": llb, "theta": R(p6[0], 2), "phi": R(p6[1]), "rho": R(p6[2]), "gamma": R(p6[3]), "lambda": R(p6[4], 5)},
               "mean squared standardized surprise on scored days after": {k: R((((y - c) / s) ** 2)[te & r1].mean()) for k, (c, s, v) in list(F.items())[1:]}}
        for a in AL:
            V = {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()}; L = {k: M.pin(y, V[k], a) for k in K}; ref = L[K[0]]; tot = ref[te].sum()
            row[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": R(100 * (ref - L[k])[te].sum() / tot, 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "the day-after share over kappa_1": {"points_of_garch_t_loss": R(100 * (L[MO] - L[DA])[te].sum() / tot, 3), "DM": dm(L[MO] - L[DA], te), "loss on days after, pct lower": R(100 * (L[MO] - L[DA])[te & r1].sum() / L[MO][te & r1].sum(), 2), "DM days after": dm(L[MO] - L[DA], te & r1)},
                           "breach_pct": {k: {lab: R(100 * (y <= V[k])[te & c_].mean(), 2) for lab, c_ in CELL} for k in K}}
        OUT[str(yr)] = row; lg("split %d: %s" % (yr, json.dumps(row))); merge("split dates", OUT)
def se():
    import r122_model_final_form as M, r134_day_after_confirmed as D4
    UD = os.path.join(M.ROOT, "data", "panels", "crsp_universe"); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, ROWS)); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y = Z["y"].astype(float); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    i1, i0 = D4.after_rows(nid, typ); m = ~te[i1]; i1, i0 = i1[m], i0[m]; e, hh, nn, jj = (y - mu)[i1], h[i1], nu[i1], (v - h)[i0]; q = pd.PeriodIndex(pd.to_datetime(dd[i1].astype("int64"), unit="D"), freq="Q").astype(str).values; uq, qi = np.unique(q, return_inverse=True); nq = len(uq)
    def fit(w):
        f = lambda p: -float((w * M.ldens(e, p[0] * hh + p[1] * jj, nn)).sum()); r = min((optimize.minimize(f, x0, method="L-BFGS-B", bounds=[(0.3, 6.0), (0.0, 2.0)]) for x0 in ([1.44, 0.044], [1.8, 0.0])), key=lambda r_: r_.fun); return r.x
    p0 = fit(np.ones(len(e))); lg("%d days after before 2016 in %d quarters; kappa' %.4f, c %.5f" % (len(e), nq, *p0)); NB = int(os.environ.get("R136_BOOT", "1000")); rng = np.random.default_rng(136); BS = np.array([fit(np.bincount(rng.integers(0, nq, nq), minlength=nq)[qi].astype(float)) for _ in range(NB)])
    out = {"days after before 2016": int(len(e)), "quarters": int(nq), "replications": NB, "estimate": {"kappa'": R(p0[0], 4), "c": R(p0[1], 5)}, "bootstrap standard deviation": {"kappa'": R(BS[:, 0].std(), 4), "c": R(BS[:, 1].std(), 5)}, "95% interval": {"kappa'": [R(x) for x in np.quantile(BS[:, 0], [0.025, 0.975])], "c": [R(x, 4) for x in np.quantile(BS[:, 1], [0.025, 0.975])]}, "correlation": R(np.corrcoef(BS.T)[0, 1], 2), "share of replications with c at zero": R((BS[:, 1] < 1e-6).mean(), 4),
           "note": "daily clocks and the reaction day's announcement variance are taken as known; quarters of the day after are resampled with replacement and the two numbers re-estimated by weighted likelihood"}
    lg("se: %s" % json.dumps(out)); merge("standard errors of the day-after numbers", out)
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k in (list(CMD) if what == "all" else [k for k in CMD if k == what]):
        s, env = CMD[k]; lg("running %s with %s" % (s, env)); subprocess.check_call([sys.executable, os.path.join(HERE, s)], env={**os.environ, **env})
    if what in ("split", "all"): split()
    if what in ("se", "all"): se()
