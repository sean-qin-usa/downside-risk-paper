# r147: the model with every parameter estimated again each year.
#
# In the paper every parameter is estimated on data to the end of 2015 and held fixed for nine years. r124 checked
# that freeze for the firm-only case (updated yearly it gains 8.17% and 13.10% over GARCH-t and is breached on 3.63%
# of reaction days, against 8.24%, 13.14% and 3.67% frozen). It has not been checked for the model, whose two new
# terms (the common level and the scale term) were added after r124. This script does it: at the end of each year
# 2015 to 2023 every stock's GARCH-t, its two-multiple GARCH-t, the firm-only case and the model are estimated
# again on all data to that date (expanding window), by the passes of r127's split routine, and the forecasts for
# the following year come from those parameters. The common level keeps running through the scored year, as it
# does in the paper. Same 1,830 stocks and rows.
#
# Known when this was written (2026-12-24): frozen in 2015 the model gains 8.42% and 13.36% over GARCH-t and its VaR
# is breached on 2.54% and 1.00% of reaction days; estimated to 2012 and to 2018 it is breached on 2.4% to 2.6% of
# scored reaction days at 2.5%; r124's yearly numbers for GARCH-t (22.35% and 17.07% of reaction days) and for the
# firm-only case as above; frozen, the model is 0.17 and 0.21 points of GARCH-t's loss ahead of the firm-only case.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  Q1. Updated yearly, the model gains 8.1% to 8.8% over the yearly GARCH-t at 2.5% and 12.9% to 13.9% at 1%.
#  Q2. Its VaR is breached on 2.3% to 2.8% of reaction days at 2.5% and on 0.85% to 1.20% at 1%.
#  Q3. It is ahead of the firm-only case, both updated yearly, by 0.10 to 0.30 points of GARCH-t's loss at 2.5%
#      (Diebold-Mariano statistic above 3), and the firm-only case is breached on 3.3% to 3.9% of reaction days.
#  Q4. Across the nine estimation dates gamma stays between 0.40 and 0.55, lambda between 0.003 and 0.006, and
#      phi + rho between 0.980 and 0.995.
#  Q5. (check, not a prediction) The forecasts for 2016 reproduce those of the paper's model (r127's saved rows):
#      the variance on reaction days differs by less than 1% for 99% of them.
# What the outcome will mean. If Q1 and Q2 hold, the result does not depend on the nine-year freeze, and the common
# level does within the model the tracking that re-estimation would otherwise have to do. If updating every year
# moves the reaction-day breach rate outside 2.3% to 2.8% or the gain by more than half a point, the paper says
# which way and recommends accordingly.
# Code test before the run: R147_MAXN=40 R147_YEARS=2016,2017 (40 stocks, two estimation dates) to check that the
# code runs; no number from it is a result.
# Usage: python tools/r147_model_updated_yearly.py     (needs r116rows.npz and r127rows_wide.npz and gcc; 53 minutes on sixteen cores)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r147"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
MAXN = int(os.environ.get("R147_MAXN", "0")); YEARS = [int(x) for x in os.environ.get("R147_YEARS", "2016,2017,2018,2019,2020,2021,2022,2023,2024").split(",")]
if __name__ == "__main__":
    LIB = C7._lib(); nid, dd, typ, te0, y = T.load(); W = np.load(os.path.join(UD, "r127rows_wide.npz")); v7 = W["v"].astype(float); h7 = W["h"].astype(float)
    if MAXN: m = nid < MAXN; nid, dd, typ, te0, y, v7, h7 = nid[m], dd[m], typ[m], te0[m], y[m], v7[m], h7[m]
    nid = nid.astype(np.int64); yr = pd.to_datetime(dd, unit="D").year.values; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd)
    K = ("GARCH-t", "GARCH-t with two multiples per stock", "the firm-only case", "the model"); CEN = {k: np.full(len(y), np.nan) for k in K}; VAR = {k: np.full(len(y), np.nan) for k in K}; NU = {k: np.full(len(y), np.nan) for k in K}; NUM = {}; x0 = (4.5, 0.13, 0.85)
    for Y in YEARS:
        te = yr >= Y; Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); G = T.stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = T.stage(y, typ, te, nid, None, 1.0)   # the passes of r127's split routine
        CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, x0); JB, _, _ = CA.rows(pB); C = T.stage(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); JD, _, _ = CC.rows(pD); kD = CC.kappa1(); vM = np.where(r0, C["h"] + JD, np.where(r1, kD * C["h"], C["h"]))
        p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); S = T.stage(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, md = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"])); m = yr == Y
        for k, (c, v, n) in zip(K, ((G["mu"], G["v"], G["nu"]), (A["mu"], A["v"], A["nu"]), (C["mu"], vM, C["nu"]), (S["mu"], v5, S["nu"]))): CEN[k][m] = c[m]; VAR[k][m] = v[m]; NU[k][m] = n[m]
        NUM[str(Y)] = {"theta": R(p5[0], 2), "phi": R(p5[1]), "rho": R(p5[2]), "phi + rho": R(p5[1] + p5[2]), "gamma": R(p5[3]), "lambda": R(p5[4], 5), "kappa_1": R(k5, 2), "firm-only: theta, phi, rho, kappa_1": [R(pD[0], 2), R(pD[1]), R(pD[2]), R(kD, 2)], "median daily-clock parameters": S["med"]}
        if Y == 2016: q = np.abs(v5 / v7 - 1.0)[m & r0]; NUM[str(Y)]["check against the paper's model, reaction days of 2016: share within 1%, largest relative difference in variance"] = [R(np.mean(q < 0.01), 4), R(q.max(), 4)]
        lg("forecasts for %d from data to %d: %s" % (Y, Y - 1, json.dumps(NUM[str(Y)]))); x0 = tuple(pD[:3])
    te = np.isfinite(VAR[K[3]]) & te0; CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
    OUT = {"universe": "the 1,830 stocks and rows of r116; every model estimated again at the end of each year 2015-2023 on all data to that date; each year's forecasts from the parameters of the year before", "predictions_written_before_run": "see the script header (Q1-Q5)", "scored_rows": int(te.sum()), "numbers by forecast year": NUM}
    for a in AL:
        V = {k: CEN[k] + np.sqrt(VAR[k]) * M.tq(a, NU[k]) for k in K}; L = {k: M.pin(y, V[k], a) for k in K}; ref = L[K[0]]; tot = ref[te].sum()
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": R(100 * (ref - L[k])[te].sum() / tot, 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "the model over the firm-only case": {"points of GARCH-t's loss": R(100 * (L[K[2]] - L[K[3]])[te].sum() / tot, 3), "DM": dm(L[K[2]] - L[K[3]], te)},
                       "breach_pct": {k: {lab: R(100 * (y <= V[k])[te & c_].mean(), 2) for lab, c_ in CELL} for k in K}, "the model's breach_pct on reaction days by year": {str(Y): R(100 * (y <= V[K[3]])[te & r0 & (yr == Y)].mean(), 2) for Y in YEARS}}
        lg("%s%%: %s" % (100 * a, json.dumps(OUT[str(a)])))
    if not MAXN: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
