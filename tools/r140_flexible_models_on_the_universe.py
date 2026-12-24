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
#
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-03). The run gave: without the date the trees gain 2.07% (GARCH-t's
# scale) and 2.80% (robust scale) and are breached on 22.7% and 22.8% of reaction days; calendar inputs are worth
# 6.5 points to each and leave them breached on 4.6%; on reaction days the model's loss is 15.7% and 16.0% lower
# than theirs (DM 7.1, 6.9); on ordinary days the robust trees are 1.8% ahead of the model (6.4) and over all days
# 1.0% ahead (3.5); the trees on the model's scale are 1.4% ahead of the model without calendar inputs (6.6) and
# 1.25% with them (3.3), level with it on reaction days. So the model's announcement variance is the better use of
# the date and the robust scale is the better daily scale, and no form in the run has both. One form is added:
# trees on the robust scale with the model's announcement variance, that is on the scale whose square is the
# Beta-t-EGARCH variance plus the model's J on a reaction day and the Beta-t-EGARCH variance times kappa_1 on the day
# after, without and with the calendar inputs. Nothing in it is estimated beyond the pooled trees. The whole run is
# repeated so that the forms above are reproduced, and the added form is written under "added after the results
# were seen". PREDICTIONS FOR THE ADDED FORM, WRITTEN WITH THE RUN ABOVE KNOWN AND BEFORE THE FORM WAS RUN:
#  A1. Without calendar inputs it gains 9.6% to 10.3% over GARCH-t at 2.5% over all days, is ahead of the model by
#      1.2% to 2.2% of the model's loss (Diebold-Mariano above 5), and is ahead of the trees on the model's scale.
#  A2. On reaction days it is within 1.5% of the model either way (under 2.5 in absolute value) and its 2.5% VaR is
#      breached on 2.3% to 3.6% of them.
#  A3. On reaction days its loss is lower than that of the trees on the robust scale with calendar inputs by 10%
#      to 18% (above 5).
# A second addition (2026-12-09), with A1 to A3 graded and no prediction: for the paper's table of designs, what the
# date adds to each tree design in percent of the design's own loss without it, with its Diebold-Mariano statistic
# (key "what the date adds to each tree design"). The Beta-t-EGARCH scale is saved in
# data/panels/crsp_universe/r140rows.npz in single precision; R140_SAVED_SCALE=1 reads it in place of refitting,
# which is quicker and moves the results of the robust-scale forms in the second decimal (statistics by up to
# 0.9), as a first attempt at this addition showed. The committed results are from the full fit.
# A third addition (2026-12-24), which changes no number: with R140_SAVE_Q=1 the test-period quantile forecasts of
# three tree designs (robust scale; robust scale with calendar inputs; robust scale with the model's announcement
# variance and calendar inputs) are saved to data/panels/crsp_universe/r140q.npz for the model confidence set of r145.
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
    m = slice(G["S"][i], G["S"][i + 1]); y = G["y"][m]; pre = ~G["te"][m]; n = len(y); 
    if "bsd" in G: bsd = G["bsd"][m]; bmu = float(G["bmu"][m][0])
    else: x = C.fit_bteg(y[pre]); bmu, bom, phi, kap, bnu = C.bteg_unpack(x); bsd = np.exp(C._bteg_filter(y, bmu, bom, phi, kap, bnu)) * math.sqrt(bnu / (bnu - 2))
    r0 = G["typ"][m] == 0; last = np.maximum.accumulate(np.where(r0, np.arange(n), -1)); lastp = np.concatenate([[-1], last[:-1]]); ds = np.minimum(np.where(lastp >= 0, np.arange(n) - lastp, 63), 63); o = {"cal": np.column_stack([r0, G["typ"][m] == 1, ds]).astype(np.float32), "bsd": bsd.astype(np.float32), "bmu": np.full(n, bmu, np.float32)}
    bj = np.sqrt(np.where(r0, bsd ** 2 + (G["v"][m] - G["h"][m]), bsd ** 2 * G["v"][m] / G["h"][m])); o["bj"] = bj.astype(np.float32)   # added after: the robust scale with the model's announcement variance
    for lab, sc, mu_ in (("g", G["sig"][m], G["mu0"][m]), ("b", bsd, bmu), ("m", np.sqrt(G["v"][m]), G["mu"][m]), ("j", bj, bmu)):
        df = C.feats(y, sc, mu_); o[lab] = np.column_stack([df[C.ZX].values, df["z"].values]).astype(np.float32)
    return o
def fit_job(a):
    key, t = a; X, z, Xte = POOLS[key]
    return key, t, HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **C.HGB).fit(X, z).predict(Xte).astype(np.float32)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; N = int(nid.max()) + 1; S = np.searchsorted(nid, np.arange(N + 1)); MAXN = int(os.environ.get("R140_MAXN", "100000")); N = min(N, MAXN); keep = slice(0, S[N])
    G.update(S=S, y=Z["y"].astype(float), te=te, typ=typ, sig=Z["sig"].astype(float), mu0=Z["mu"].astype(float), v=W["v"].astype(float), mu=W["mu"].astype(float), h=W["h"].astype(float))
    RWS = os.path.join(UD, "r140rows.npz")
    if N == int(nid.max()) + 1 and os.path.exists(RWS) and os.environ.get("R140_SAVED_SCALE"): B_ = np.load(RWS); G.update(bsd=B_["bsd"].astype(float), bmu=B_["bmu"].astype(float)); lg("Beta-t-EGARCH scale read from r140rows.npz")
    with Pool(NW) as pool: res = pool.map(work, range(N), chunksize=4)
    cat = lambda k: np.concatenate([o[k] for o in res]); CAL = cat("cal"); bsd = cat("bsd").astype(float); bmu = cat("bmu").astype(float); y = G["y"][keep]; te = te[keep]; typ = typ[keep]; dd = dd[keep]; lg("%d stocks, %d stock-days: Beta-t-EGARCH fitted and inputs built" % (N, len(y)))
    sig, mu0, nu0 = G["sig"][keep], G["mu0"][keep], Z["nu"].astype(float)[keep]; v, mu, nu = G["v"][keep], G["mu"][keep], W["nu"].astype(float)[keep]; SC = {"g": (mu0, sig), "b": (bmu, bsd), "m": (mu, np.sqrt(v)), "j": (bmu, cat("bj").astype(float))}; NM = {"g": "trees", "b": "trees on the robust scale", "m": "trees on the model's scale", "j": "trees on the robust scale with the model's announcement variance"}
    if N == int(nid.max()) + 1 and "bsd" not in G and not os.path.exists(RWS): np.savez(RWS, bsd=bsd.astype(np.float32), bmu=bmu.astype(np.float32))   # licensed returns behind it: stays in data/
    for lab in ("g", "b", "m", "j"):
        F = cat(lab); X, z = F[:, :-1], F[:, -1]; ok = np.isfinite(F).all(1) & ~te; POOLS[lab] = (X[ok], z[ok], X[te]); POOLS[lab + "_cal"] = (np.hstack([X, CAL])[ok], z[ok], np.hstack([X, CAL])[te])
    lg("pools: %d rows before 2016, %d in the test" % (len(POOLS["g"][1]), int(te.sum())))
    with Pool(min(NW, 12)) as pool: fitted = pool.map(fit_job, [(k, t) for k in POOLS for t in AL], chunksize=1)
    ZQ = {(k, t): q for k, t, q in fitted}; lg("trees fitted"); yt, typt, ddt = y[te], typ[te], dd[te]; dm = T.dmf(ddt); allm = np.ones(len(yt), bool); TY = (("all days", allm), ("reaction days", typt == 0), ("days after", typt == 1), ("ordinary days", typt == 2))
    OUT = {"universe": "the 1,830 stocks of r116; every form estimated on days before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header (R1-R6)", "stocks": N, "stock-days before 2016 in the pooled fits": int(len(POOLS["g"][1])), "stock-days scored": int(te.sum()), "tree settings": C.HGB, "inputs": C.ZX, "calendar inputs": ["r0", "r1", "ds"]}
    SV = {}; ADD = {"predictions": "see the script header (A1-A3, written after the first run was seen and before this form was run)"}; ADD2 = {"note": "second addition, no prediction: percent of the first design's own loss over all days (DM)"}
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
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row))); J_ = NM["j"]; JK = (J_, J_ + ", calendar inputs"); BC = NM["b"] + ", calendar inputs"; MS = NM["m"]
        for key, k in (("j", JK[0]), ("j_cal", JK[1])): Q[k] = SC["j"][0][te] + SC["j"][1][te] * ZQ[(key, a)]; L[k] = M.pin(yt, Q[k], a)
        ADD.setdefault(str(a), {}).update({"gain over GARCH-t, all days, pct (DM)": {k: [R(100 * (LG - L[k]).sum() / LG.sum(), 2), dm(LG - L[k], allm)] for k in JK}, "breach, pct": {k: {lab: R(100 * (yt <= Q[k])[m_].mean(), 2) for lab, m_ in TY} for k in JK},
            "against the model, pct of the model's loss (DM)": {k: {lab: [R(100 * (LM - L[k])[m_].sum() / LM[m_].sum(), 2), dm(LM - L[k], m_)] for lab, m_ in TY} for k in JK},
            "against the trees on the robust scale with calendar inputs, pct of their loss (DM)": {k: {lab: [R(100 * (L[BC] - L[k])[m_].sum() / L[BC][m_].sum(), 2), dm(L[BC] - L[k], m_)] for lab, m_ in TY} for k in JK},
            "against the trees on the model's scale, pct of their loss (DM)": {k: {lab: [R(100 * (L[MS] - L[k])[m_].sum() / L[MS][m_].sum(), 2), dm(L[MS] - L[k], m_)] for lab, m_ in TY} for k in JK},
            "gain over GARCH-t by kind of day, pct": {k: {lab: R(100 * (LG - L[k])[m_].sum() / LG[m_].sum(), 2) for lab, m_ in TY[1:]} for k in JK}}); lg("added after, %s%%: %s" % (100 * a, json.dumps(ADD[str(a)])))
        ADD2.setdefault(str(a), {}).update({"%s -> %s" % (k0, k1): [R(100 * (L[k0] - L[k1]).sum() / L[k0].sum(), 2), dm(L[k0] - L[k1], allm)] for k0, k1 in ((NM["g"], NM["g"] + ", calendar inputs"), (NM["g"], NM["m"]), (NM["b"], BC), (NM["b"], JK[0]), (NM["b"], JK[1]))})
        if os.environ.get("R140_SAVE_Q"): SV.update({"%s|%s" % (k, a): Q[k].astype(np.float32) for k in (NM["b"], BC, JK[1])})
    if SV and N == int(nid.max()) + 1: np.savez(os.path.join(UD, "r140q.npz"), **SV); lg("saved the forecasts of three tree designs for r145")   # licensed returns behind them: stays in data/
    OUT["added after the results were seen"] = ADD; OUT["what the date adds to each tree design"] = ADD2
    if not os.environ.get("R140_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
