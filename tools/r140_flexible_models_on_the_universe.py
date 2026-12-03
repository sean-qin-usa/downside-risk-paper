# r140: the flexible models on the 1,830 stocks, without the date, with it, and on top of the model.
#
# The paper's own implementation of a flexible tail model is pooled gradient-boosted trees for the quantile of the
# standardized residual (code/case_studies/nvda_engine_case.py: five inputs built from past returns, the same tree
# settings throughout), on the scale of GARCH-t or of Beta-t-EGARCH ("the robust scale", the best flexible model of
# r79 and r81). It was run on 186 stocks and on US large caps with the announcement day and the next as the window.
# It has not been run on the universe, on the reaction day, or against the model. Here, per stock, the estimation
# sample is every day before 2016 and the test is 2016 to 2024, as for the model:
#   GARCH-t, the model                               the saved rows of r116 and r127; nothing chosen here
#   trees                                            on GARCH-t's scale, inputs from past returns only
#   trees, calendar inputs                           the same with r0 (reaction day), r1 (the day after) and ds (trading
#                                                    days since the last reaction day, capped at 63), as in r79 and r81
#   trees on the robust scale, without and with      Beta-t-EGARCH fitted per stock before 2016
#   trees on the model's scale, without and with     the standardized surprise of the model in place of GARCH-t's
# One pooled fit per form and level on all stock-days before 2016; VaR = mean + scale x the fitted quantile.
#
# Written on 2026-12-03 with every result to r139 known. From r79 and r81 on the small panels: trees gain 0.9% to
# 2.5% over GARCH-t at 2.5% without the date and are breached on 14% to 15% of days in the two-day window; calendar
# inputs are worth 4% to 6% to each; with the calendar in both, trees on the robust scale are 2.0% and 0.6% ahead of
# a GARCH-t with a constant multiplier. On the universe the model gains 8.42% and 13.36% over GARCH-t and is
# breached on 2.54% of reaction days, 3.46% of days after and 2.54% of ordinary days; an extreme-value tail on the
# model's surprises is worth 0.22% and 0.54%. A code test on 40 stocks was run before these were committed; it
# printed only whether the forecasts were finite, and its results were not looked at. PREDICTIONS, WRITTEN BEFORE
# THE RUN:
#  R1. Without the date the trees gain 0.8% to 2.5% over GARCH-t at 2.5% over all days on both scales, the robust
#      scale the more, and their 2.5% VaR is breached on more than 18% of reaction days.
#  R2. Calendar inputs are worth 4 to 8 points of GARCH-t's loss to the trees on either scale (Diebold-Mariano above
#      8), and bring their breach rate on reaction days to between 2.5% and 6%.
#  R3. On reaction days the model has a lower loss than the trees with calendar inputs on GARCH-t's scale and on the
#      robust scale, by 2% to 10% of its own loss (beyond 2.5): a pooled tree has the date and the level of the
#      stock's volatility, and not the firm's own announcement history or the common level.
#  R4. On ordinary days the trees on the robust scale with calendar inputs are ahead of the model by 0.5% to 2.5%
#      (above 3), and over all days they are within 1.5% of the model either way.
#  R5. The trees on the model's scale with calendar inputs are ahead of the model over all days by 0.5% to 2.5% at
#      2.5% (above 4) and by 0.5% to 3% at 1%; the difference is on ordinary days and the day after, and on reaction
#      days they are within 1% of the model (under 2.5 in absolute value) with a breach rate of 2.2% to 3.2%.
#  R6. On the day after, every form with calendar inputs is breached on less than 3.2% of days (the model: 3.46%).
# How to read it. If R3 and R5 hold, the paper says that the date enters best through the model's announcement
# variance, that a flexible model adds one to two percent on the other days whatever it is built on, and that the
# two are additive: the best forecaster in the paper is then the trees on the model's scale, and the paper says so.
# If the trees with calendar inputs match or beat the model on reaction days (R3 fails on the trees' side), a
# flexible model given the date does not need the model's announcement variance, and the claim that the
# announcement variance is what a forecaster needs from this paper has to be narrowed to forecasters who use a
# parametric model. If the trees on the model's scale add nothing (R5 fails), the remainder that the small panels
# left unexplained on ordinary days does not exist on the universe.
# Usage: python tools/r140_flexible_models_on_the_universe.py
#        (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/; R140_MAXN=40 R140_TEST=1 for a code test)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import r124_three_checks as T
import nvda_engine_case as C
ROOT = M.ROOT; OUTD = os.environ.get("R140_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r140"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NW = int(os.environ.get("R140_WORKERS", "15")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
G = {}; POOLS = {}
def work(i):
    m = slice(G["S"][i], G["S"][i + 1]); y = G["y"][m]; pre = ~G["te"][m]; n = len(y); x = C.fit_bteg(y[pre]); bmu, bom, phi, kap, bnu = C.bteg_unpack(x); bsd = np.exp(C._bteg_filter(y, bmu, bom, phi, kap, bnu)) * math.sqrt(bnu / (bnu - 2))
    r0 = G["typ"][m] == 0; last = np.maximum.accumulate(np.where(r0, np.arange(n), -1)); lastp = np.concatenate([[-1], last[:-1]]); ds = np.minimum(np.where(lastp >= 0, np.arange(n) - lastp, 63), 63); o = {"cal": np.column_stack([r0, G["typ"][m] == 1, ds]).astype(np.float32), "bsd": bsd.astype(np.float32), "bmu": np.full(n, bmu, np.float32)}
    for lab, sc, mu_ in (("g", G["sig"][m], G["mu0"][m]), ("b", bsd, bmu), ("m", np.sqrt(G["v"][m]), G["mu"][m])):
        df = C.feats(y, sc, mu_); o[lab] = np.column_stack([df[C.ZX].values, df["z"].values]).astype(np.float32)
    return o
def fit_job(a):
    key, t = a; X, z, Xte = POOLS[key]
    return key, t, HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **C.HGB).fit(X, z).predict(Xte).astype(np.float32)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; N = int(nid.max()) + 1; S = np.searchsorted(nid, np.arange(N + 1)); MAXN = int(os.environ.get("R140_MAXN", "100000")); N = min(N, MAXN); keep = slice(0, S[N])
    G.update(S=S, y=Z["y"].astype(float), te=te, typ=typ, sig=Z["sig"].astype(float), mu0=Z["mu"].astype(float), v=W["v"].astype(float), mu=W["mu"].astype(float))
    with Pool(NW) as pool: res = pool.map(work, range(N), chunksize=4)
    cat = lambda k: np.concatenate([o[k] for o in res]); CAL = cat("cal"); bsd = cat("bsd").astype(float); bmu = cat("bmu").astype(float); y = G["y"][keep]; te = te[keep]; typ = typ[keep]; dd = dd[keep]; lg("%d stocks, %d stock-days: Beta-t-EGARCH fitted and inputs built" % (N, len(y)))
    sig, mu0, nu0 = G["sig"][keep], G["mu0"][keep], Z["nu"].astype(float)[keep]; v, mu, nu = G["v"][keep], G["mu"][keep], W["nu"].astype(float)[keep]; SC = {"g": (mu0, sig), "b": (bmu, bsd), "m": (mu, np.sqrt(v))}; NM = {"g": "trees", "b": "trees on the robust scale", "m": "trees on the model's scale"}
    for lab in ("g", "b", "m"):
        F = cat(lab); X, z = F[:, :-1], F[:, -1]; ok = np.isfinite(F).all(1) & ~te; POOLS[lab] = (X[ok], z[ok], X[te]); POOLS[lab + "_cal"] = (np.hstack([X, CAL])[ok], z[ok], np.hstack([X, CAL])[te])
    lg("pools: %d rows before 2016, %d in the test" % (len(POOLS["g"][1]), int(te.sum())))
    with Pool(min(NW, 12)) as pool: fitted = pool.map(fit_job, [(k, t) for k in POOLS for t in AL], chunksize=1)
    ZQ = {(k, t): q for k, t, q in fitted}; lg("trees fitted"); yt, typt, ddt = y[te], typ[te], dd[te]; dm = T.dmf(ddt); allm = np.ones(len(yt), bool); TY = (("all days", allm), ("reaction days", typt == 0), ("days after", typt == 1), ("ordinary days", typt == 2))
    OUT = {"universe": "the 1,830 stocks of r116; every form estimated on days before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header (R1-R6)", "stocks": N, "stock-days before 2016 in the pooled fits": int(len(POOLS["g"][1])), "stock-days scored": int(te.sum()), "tree settings": C.HGB, "inputs": C.ZX, "calendar inputs": ["r0", "r1", "ds"]}
    for a in AL:
        Q = {"GARCH-t": (mu0 + sig * M.tq(a, nu0))[te], "the model": (mu + np.sqrt(v) * M.tq(a, nu))[te]}
        for lab in ("g", "b", "m"):
            for key, suf in ((lab, ""), (lab + "_cal", ", calendar inputs")): Q[NM[lab] + suf] = SC[lab][0][te] + SC[lab][1][te] * ZQ[(key, a)]
        if os.environ.get("R140_TEST"): print("code test: forecasts finite %s, negative share %.3f" % (all(np.isfinite(q).all() for q in Q.values()), float(np.mean([np.mean(q < 0) for q in Q.values()])))); continue
        L = {k: M.pin(yt, q, a) for k, q in Q.items()}; LG, LM = L["GARCH-t"], L["the model"]; K = list(Q)
        row = {"gain over GARCH-t, all days, pct (DM)": {k: [R(100 * (LG - L[k]).sum() / LG.sum(), 2), dm(LG - L[k], allm)] for k in K[1:]}, "breach, pct": {k: {lab: R(100 * (yt <= Q[k])[m_].mean(), 2) for lab, m_ in TY} for k in K},
               "against the model, pct of the model's loss (DM); positive: lower loss than the model's": {k: {lab: [R(100 * (LM - L[k])[m_].sum() / LM[m_].sum(), 2), dm(LM - L[k], m_)] for lab, m_ in TY} for k in K[2:]},
               "calendar inputs, points of GARCH-t's loss (DM)": {NM[lab]: [R(100 * (L[NM[lab]] - L[NM[lab] + ", calendar inputs"]).sum() / LG.sum(), 2), dm(L[NM[lab]] - L[NM[lab] + ", calendar inputs"], allm)] for lab in ("g", "b", "m")},
               "gain over GARCH-t by kind of day, pct": {k: {lab: R(100 * (LG - L[k])[m_].sum() / LG[m_].sum(), 2) for lab, m_ in TY[1:]} for k in K[1:]}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    if not os.environ.get("R140_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
