# r135: the model with a daily clock built from five-minute prices.
#
# The model's ordinary variance h_t has so far been a GARCH on daily returns. Nothing in the model needs that: the
# announcement clock takes any daily clock. r118 put two published realized-measure models on the universe, Realized
# GARCH (Hansen, Huang and Shek 2012) and HAR (Corsi 2009), each also in a two-clock form in which the reaction day
# and the day after leave the fit and do not drive the recursion. Here that two-clock form, driven by five-minute
# realized variance, is the model's daily clock, and the announcement variance is added to it in four ways:
#   A  the announcement variance of the paper's model taken from its saved rows as it is (v - h on reaction days of
#      r127; nothing is chosen), the day after keeping r118's multiplier. This is what r128 did for the daily designs.
#   B  the model's announcement clock run on the intraday daily clock with the paper's five pooled numbers (theta,
#      phi, rho, gamma, lambda of r127; nothing is chosen but kappa_1, one number by likelihood before 2016).
#   C  the same with the five numbers re-estimated before 2016 on this clock (and kappa_1).
#   D  for a like-for-like comparison, the same re-estimation on the paper's own GARCH daily clocks using only these
#      stocks and rows (the intraday file starts in 2006, so every announcement clock here starts in 2006).
# Beside them: GARCH-t, the paper's model as it is, and r118's forms (as published; two clocks with two multipliers;
# two clocks with the eight-announcement variance). Stocks: those of the 1,830 with the five-minute measure on at
# least 97% of days (r118). Estimated before 2016, scored 2016 to 2024. Every comparison is reported twice: as the
# models are, and with r118's level correction (a variance times the stock's mean squared standardized return over
# its last 250 ordinary days, relative to the same mean before 2016; it uses only the past). In the second pass the
# correction is applied to each daily clock before the announcement clock is run on it, so the announcement variance
# is not rescaled; r118's own forms and GARCH-t are corrected as r118 did, on the whole scale. The first pass is the
# headline; the second separates a drift in the measure's level from what the measure knows.
#
# Written on 2026-12-03 with r118's five-minute run known (1,413 stocks; Realized GARCH as published is breached on
# 21.8% of reaction days at 2.5% and gains 1.3% over GARCH-t; on two clocks with r118's eight-announcement variance it
# is breached on 3.60% and 1.64% of reaction days and is 0.37 points of GARCH-t's loss behind the same form on the
# GARCH clock (DM -0.5) as the models are and 2.77 points ahead (DM 5.0) with the level correction; its mean squared
# standardized return on ordinary days fell from 0.91 before 2016 to 0.84 after). A 40-stock test of this code on
# the session's range was seen before the predictions were written, in a first version that corrected the whole
# variance; the design above was changed after it in one respect (the correction goes on the daily clock), and a
# 12-stock test of the changed code, again on the range, was seen as well. No run on the five-minute rows was seen.
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  N1. The calibration of the announcement day carries to an intraday clock without re-estimation. The Realized GARCH
#      clock with the paper's five numbers (B) is breached on 2.2% to 3.0% of reaction days at 2.5% and 0.8% to 1.3%
#      at 1%, as the models are; A on 2.0% to 3.0% at 2.5%; with the corrected clock B on 2.3% to 3.2% and 0.85% to
#      1.4%.
#  N2. Re-estimating the five numbers on the intraday clock changes little: gamma between 0.30 and 0.60, a half-life
#      of the common level between 60 and 400 announcements, phi + rho at least 0.97, and a loss within 0.05 points
#      of GARCH-t's loss of B's at both levels.
#  N3. On the Realized GARCH clock the model's announcement clock (C) has a lower loss than r118's two multipliers by
#      0.55 to 1.1 points of GARCH-t's loss at 2.5% (Diebold-Mariano above 4) and than r118's eight-announcement
#      variance by 0.15 to 0.6 points (above 2.5).
#  N4. What the measure adds once the model has the date. C against D: as the models are, between -1.0 and +0.3
#      points at 2.5% with a statistic under 2 in absolute value; with the corrected clocks C is ahead by 2.0 to 3.5
#      points at 2.5% (above 4) and by 2.0 to 4.0 at 1% (above 3), and on reaction days the two differ by less than
#      0.15 points of GARCH-t's loss in both passes.
#  N5. The date remains the larger part: with the corrected clocks the gain of D over GARCH-t is 70% to 85% of the
#      gain of C over GARCH-t at 2.5%.
#  N6. HAR behaves the same way: its clock with the paper's five numbers is breached on 2.2% to 3.0% of reaction days
#      at 2.5% as the models are, and with the corrected clocks its re-estimated form is ahead of D by 1.5 to 3.0
#      points at 2.5% (above 3).
# How to read it. If N1 and N3 hold, the announcement clock is a component that sits on any daily clock, and the
# paper's intraday panel should use it in place of the eight-announcement form. If N4 holds in the corrected pass and
# not in the first, the measure knows more about ordinary days than daily returns do but its level must be tracked,
# and the paper says both. If C is breached on more than 3.5% of reaction days, the five numbers are specific to
# the GARCH clock and the claim that they carry over is withdrawn.
# Usage: python tools/r135_model_on_an_intraday_clock.py
#        (needs r116rows.npz, r127rows_wide.npz and r118rows_rv5.npz under data/panels/crsp_universe/, and the result
#         files of r118 (rv5) and r132)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; MEAS = os.environ.get("R135_MEAS", "rv5"); OUTD = os.environ.get("R135_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r135"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Zr = np.load(os.path.join(UD, "r118rows_%s.npz" % MEAS)); A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); P118 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r118", MEAS + ".json")))["parameters_pre_2016"]
    P7 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; p7 = (P7["theta"], P7["phi"], P7["rho"], P7["gamma"], P7["lambda"])
    u = Zr["use"].copy(); u &= np.isin(Zr["permno"], np.unique(Zr["permno"])[:int(os.environ.get("R135_MAXN", "1000000"))]); perm, dd, typ, te = Zr["permno"][u], Zr["d"][u], Zr["typ"][u], Zr["te"][u]; y = Zr["y"][u].astype(float); col = lambda p_, k: Zr[p_ + k][u].astype(float)
    key = A["names"][A["nid"]].astype(np.int64) * 100000 + A["d"]; od = np.argsort(key, kind="stable"); k_ = perm.astype(np.int64) * 100000 + dd; j = od[np.minimum(np.searchsorted(key[od], k_), len(od) - 1)]; assert np.array_equal(key[j], k_) and np.allclose(A["y"][j], y, atol=1e-3) and np.array_equal(A["typ"][j], typ)
    sig, mu0, nu0 = (A[c][j].astype(float) for c in ("sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[c][j].astype(float) for c in ("v", "mu", "nu", "h")); nid = np.unique(perm, return_inverse=True)[1]; N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd)
    lg("%d stocks, %d rows from %s, %d of them in 2016-2024; %d reaction days before 2016 and %d after" % (N, len(y), str(dd.min().astype("datetime64[D]")), te.sum(), (r0 & pre).sum(), (r0 & te).sum()))
    LIB = C7._lib(); Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); J7 = np.where(r0, v7 - h7, 0.0); G0, MD = "GARCH-t", "the model"; RGC, RGB_, GC = "Realized GARCH clock, re-estimated", "Realized GARCH clock, the model's five numbers", "the model's GARCH clock on this sample, re-estimated"
    def corr(cen, v, nu):   # r118's level correction of a daily clock: uses only the past, leaves alone a clock whose level has not moved
        z2 = pd.Series(np.where(o, (y - cen) ** 2 / v, np.nan)); io = np.flatnonzero(o); r = z2.iloc[io].groupby(nid[io]).transform(lambda x: x.shift(1).rolling(250, min_periods=125).mean()); pm = pd.Series(np.where(o & pre, z2.values, np.nan)).groupby(nid).transform("mean").values; f = pd.Series(np.nan, index=np.arange(len(y))); f.iloc[io] = r.values; return (f.groupby(nid).ffill() / pm).fillna(1.0).values
    def build(cor):   # name -> (centre, variance by day, degrees of freedom), and the parameters
        F = {}; PAR = {}; fx = (lambda c, v, n: v * corr(c, v, n)) if cor else (lambda c, v, n: v)
        def put(name, cen, h, nu, J, k1): F[name] = (cen, np.where(r0, h + J, np.where(r1, k1 * h, h)), nu)
        def own(tag, cen, h, nu, x0):   # the announcement clock on one daily clock: the paper's five numbers, then re-estimated
            clk = Clock(h, cen, nu); k1 = clk.kappa1(); Jb, _, _ = clk.rows(p7); put(tag + ", the model's five numbers", cen, h, nu, Jb, k1); llb = float(M.ldens((y - cen)[r0 & pre], (h + Jb)[r0 & pre], nu[r0 & pre]).sum())
            p, ll = clk.fit(True, True, x0); Jc, _, md = clk.rows(p); put(tag + ", re-estimated", cen, h, nu, Jc, k1)
            PAR[tag] = {"kappa_1": R(k1), "re-estimated": {"theta": R(p[0]), "phi": R(p[1]), "rho": R(p[2]), "gamma": R(p[3]), "lambda": R(p[4], 5), "half-life of the level in announcements": R(math.log(0.5) / math.log(1 - p[4]), 0) if 0 < p[4] < 1 else None}, "log-likelihood on reaction days before 2016, re-estimated less the model's five numbers": R(ll - llb, 1), "range of the common level 2016-2024": [R(md[:-1][gd >= 16801].min(), 2), R(md[:-1][gd >= 16801].max(), 2)]}; lg("%s: %s" % (tag, json.dumps(PAR[tag])))
        F[G0] = (mu0, fx(mu0, sig ** 2, nu0), nu0); hm = fx(mu7, h7, nu7); F[MD] = (mu7, np.where(r0, hm + J7, v7 * hm / h7), nu7); own("the model's GARCH clock on this sample", mu7, hm, nu7, p7[:3])
        for nm in ("Realized GARCH", "HAR"):
            c0, c1 = P118[nm]["multipliers_two_clocks"]; k2 = nm + ", two clocks"; cen, nu = col("cen__", k2), col("nu__", k2); s = col("sd__", k2); h = fx(cen, np.where(r0, s / c0, np.where(r1, s / c1, s)) ** 2, nu)
            for k in (nm, k2, k2 + ", announcement variance"): F[{nm: nm + " as published", k2: nm + ", two clocks, two multipliers (r118)", k2 + ", announcement variance": nm + ", two clocks, eight-announcement variance (r118)"}[k]] = (col("cen__", k), fx(col("cen__", k), col("sd__", k) ** 2, col("nu__", k)), col("nu__", k))
            put(nm + " clock, A: the model's announcement variance as it is", cen, h, nu, J7, c1 ** 2); own(nm + " clock", cen, h, nu, p7[:3])
        return F, PAR
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
    OUT = {"universe": "the stocks of the 1,830 with the five-minute measure on at least 97% of days (r118), rows from 2006 after r118's warm-up; estimated before 2016, scored 2016-2024", "realized_measure": MEAS, "predictions_written_before_run": "see the script header (N1-N6)", "names": N, "test_rows": int(te.sum()), "reaction days 2016-2024": int((r0 & te).sum()), "the paper's five numbers (r127, from r132's file)": dict(zip(("theta", "phi", "rho", "gamma", "lambda"), p7))}
    PAIRS = (("the intraday clock in place of the GARCH clock, both re-estimated on this sample", RGC, GC), ("Realized GARCH clock re-estimated against the paper's model", RGC, MD), ("Realized GARCH clock with the model's five numbers against the paper's model", RGB_, MD), ("Realized GARCH clock, A, against the paper's model", "Realized GARCH clock, A: the model's announcement variance as it is", MD), ("Realized GARCH clock: re-estimated against the model's five numbers", RGC, RGB_),
             ("Realized GARCH: the model's announcement clock in place of two multipliers", RGC, "Realized GARCH, two clocks, two multipliers (r118)"), ("Realized GARCH: the model's announcement clock in place of the eight-announcement variance", RGC, "Realized GARCH, two clocks, eight-announcement variance (r118)"), ("Realized GARCH: the date with the model's announcement clock against the published form", RGC, "Realized GARCH as published"),
             ("HAR clock in place of the GARCH clock, both re-estimated on this sample", "HAR clock, re-estimated", GC), ("HAR: the date with the model's announcement clock against the published form", "HAR clock, re-estimated", "HAR as published"), ("the paper's model against its re-estimation on this sample", MD, GC), ("the date in the model on the GARCH clock of this sample, against GARCH-t", GC, G0))
    for tag, cor in (("as the models are", False), ("with the level-corrected daily clock", True)):
        F, PAR = build(cor); K = list(F); blk = {"parameters": PAR, "mean squared standardized return, before 2016 / 2016-2024": {k: {lab: [R(((y - c) ** 2 / v)[pre & m_].mean()), R(((y - c) ** 2 / v)[te & m_].mean())] for lab, m_ in CELL[1:]} for k, (c, v, n) in F.items()}}
        for a in AL:
            V = {k: c + np.sqrt(v) * M.tq(a, n) for k, (c, v, n) in F.items()}; L = {k: M.pin(y, q, a) for k, q in V.items()}; tot = L[G0][te].sum()
            row = {"gain_over_garch_t_pct": {k: {"all days": R(100 * (L[G0] - L[k])[te].sum() / tot, 2), "DM": dm(L[G0] - L[k], te), "ordinary days": R(100 * (L[G0] - L[k])[te & o].sum() / L[G0][te & o].sum(), 2), "DM ordinary": dm(L[G0] - L[k], te & o)} for k in K[1:]}, "breach_pct": {k: {lab: R(100 * (y <= q)[te & m_].mean(), 2) for lab, m_ in CELL} for k, q in V.items()}, "pairs (positive: the first has the lower loss)": {}}
            for lab, k1_, k2_ in PAIRS: row["pairs (positive: the first has the lower loss)"][lab] = {c_: {"points of GARCH-t's loss": R(100 * (L[k2_] - L[k1_])[te & m_].sum() / tot, 3), "percent of the second's loss there": R(100 * (L[k2_] - L[k1_])[te & m_].sum() / L[k2_][te & m_].sum(), 2), "DM": dm(L[k2_] - L[k1_], te & m_)} for c_, m_ in CELL}
            row["lowest_loss_model"] = min(L, key=lambda k: L[k][te].sum()); blk[str(a)] = row; lg("%s, %s%%: gains %s | breach on reaction days %s | pairs %s" % (tag, 100 * a, {k: (v["all days"], v["DM"]) for k, v in row["gain_over_garch_t_pct"].items()}, {k: v["reaction days"] for k, v in row["breach_pct"].items()}, {k: (v["all days"]["points of GARCH-t's loss"], v["all days"]["DM"]) for k, v in row["pairs (positive: the first has the lower loss)"].items()}))
        ld = lambda k: M.ldens(y - F[k][0], F[k][1], F[k][2]); blk["log density per day 2016-2024"] = {k: {"over GARCH-t": R((ld(k) - ld(G0))[te].mean(), 4), "DM": dm(ld(k) - ld(G0), te)} for k in K[1:]}; blk["log density, the intraday clock less the GARCH clock, both re-estimated on this sample"] = {lab: {"per day": R((ld(RGC) - ld(GC))[te & m_].mean(), 4), "DM": dm(ld(RGC) - ld(GC), te & m_)} for lab, m_ in CELL}
        OUT[tag] = blk; lg("%s: log density %s" % (tag, json.dumps(blk["log density, the intraday clock less the GARCH clock, both re-estimated on this sample"])))
    if not os.environ.get("R135_OUT") or os.environ.get("R135_WRITE"): json.dump(OUT, open(os.path.join(OUTD, "universe.json" if MEAS == "rv5" else MEAS + ".json"), "w"), indent=1); lg("wrote the result file")
