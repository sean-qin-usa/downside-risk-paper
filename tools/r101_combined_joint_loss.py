# r101_combined_joint_loss.py -- THE COMBINED CLASSICAL MODEL ON THE JOINT VaR AND EXPECTED SHORTFALL LOSS.
#
# r100 put the calendar, the firm's announcement variance and the six-number rescaling in one GARCH-t (C3) and scored
# it on quantile loss against the flexible models given the calendar. The regulatory pair is VaR and expected
# shortfall, scored jointly by the FZ0 loss (Fissler and Ziegel; Patton, Ziegel and Chen 2019), as in r88. This is
# r100's table on FZ0.
# The models and their ES forecasts:
#   C0 to C3 (r100, built here the same way): the Student-t's own ES, location + scale * ES_t(nu).
#   The four flexible models with calendar inputs (r79, r81) forecast two quantiles and no ES. Each is given the ES
#       its VaR implies under the name's Student-t shape: ES = m + (VaR - m) * ES_t(nu) / VaR_t(nu), m and nu from the
#       masked fit. No test row is used. This makes their FZ0 a statement about their VaR, not about a tail of their own.
#   Four stored models that do have an ES forecast of their own (r88): pooled trees, trees on the robust scale, both
#       with and without the EVT tail, each with the calendar as two multipliers on VaR and ES (r82's pre-test
#       multipliers for GARCH-t, as in r88). These were not retrained with the calendar as an input.
# Scored on the test rows where every model has a forecast: mean FZ0 at 1% and 2.5%, Diebold-Mariano on per-date
# losses with Newey-West (10), the 90% model confidence set (as r100), reaction days and ordinary days separately.
# A second check, since the ES rule above is an assumption: every model's ES is instead m + k (VaR - m), one k per model
# and level chosen by FZ0 on the first half of the test dates, scored on the second half.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-29). Known beforehand: r100 (quantile loss: C3 gains 10.3% and 7.5%
# over GARCH-t at 2.5%, is 0.2% to 0.4% behind the best flexible model with DM -1.2 to -0.3, beats C1 with DM 5.2 to
# 6.2, is ahead on reaction days and 0.6% to 1.0% behind on ordinary days) and r88 (mean FZ0, CRSP 2.5% / 1% and US
# 2.5% / 1%: GARCH-t 1.851 / 2.154 and 1.589 / 1.887; masked calendar GARCH-t 1.718 / 1.940 and 1.488 / 1.733; the
# lowest, stored trees on the robust scale with calendar multipliers, 1.702 / 1.936 and 1.471 / 1.706).
#  Q1. C3 has a lower mean FZ0 than C1 at both levels on both panels, with DM above 3.
#  Q2. Against the best flexible model with calendar inputs C3's DM is above -2 at both levels on both panels, and C3
#      is in the 90% model confidence set in all four cells.
#  Q3. Against the stored trees on the robust scale with calendar multipliers and their own ES, C3 closes at least half
#      of C1's gap in mean FZ0 in every cell and stays behind in at least three of the four, with DM between -3 and +1.
#  Q4. On reaction days C3 has a lower FZ0 than each flexible model with calendar inputs (DM above 2); on ordinary days
#      it is behind the best of them with DM between -4 and -1.
#  Q5. Second half of the test dates, fitted k: k is between 1.2 and 1.6 at 2.5% and between 1.2 and 1.7 at 1% for
#      every model, and C3's DM against the best flexible model is above -2 at both levels on both panels.
# Usage: python tools/r101_combined_joint_loss.py canon <bench_all_bteg_rows.npz> | us_largecap
#        (needs the calendar cache, the r82 and r85 result files, and the stored forecast rows)
import os, sys, json, math, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats, optimize
from arch.bootstrap import MCS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; AL = (0.025, 0.01); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r101"); os.makedirs(OUTD, exist_ok=True)
def fz0(r, v, e, a): v = np.minimum(v, -1e-8); e = np.minimum(e, v); return -(1.0 / (a * e)) * (r <= v) * (v - r) + v / e + np.log(-e) - 1.0
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); tes = lambda a, nu: -stats.t.pdf(stats.t.ppf(a, nu), nu) * (nu + stats.t.ppf(a, nu) ** 2) / ((nu - 1) * a) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); rd = lambda f: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", f, WHAT + ".json")))
A = pd.read_pickle(os.path.join(ROOT, "data", "panels", WHAT + "_calcache.pkl")); A = A[np.isfinite(A.r0) & (A.U | ~A.test)].sort_values(["name", "date"]).reset_index(drop=True); MU = rd("r82")["multipliers_c0_c1"]; c0, c1 = MU["masked calendar GARCH-t"]; P85 = rd("r85")["parameters_pre_test"]; th1 = P85["M1"]["theta"]; th2, w2 = P85["M2"]["theta"], P85["M2"]["w"]
typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values; dates = pd.DatetimeIndex(A.date.values)
# ---- C1 to C3, exactly as r100
sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")
H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2); J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * H, th1 * sb)
O = A[o].copy(); O["z"] = (O.y - O.mmu) / O.msig; O["v"] = O.groupby("name")["z"].transform(lambda s: s.rolling(21, min_periods=8).std().shift(1)); lsbar = O[~O.test].groupby("name")["logsig"].mean(); okx = np.isfinite(O.v) & np.isfinite(O.Dm); Lbar = float(O.logsig[okx & ~O.test].mean())
Dc = np.clip(O.Dm.values, -0.5, 0.98); XO = np.column_stack([np.ones(len(O)), O.logsig.values - Lbar, O["name"].map(lsbar).values - Lbar, np.log(np.maximum(O.v.values, 0.05)), Dc * (1 - O.wm.values), Dc * O.wm.values, O.ds.values / 63.0])
ip = np.where((okx & ~O.test).values)[0]; ip = np.random.default_rng(0).choice(ip, min(len(ip), 400000), replace=False); b25 = tq(0.025, O.mnu.values[ip]); beta = optimize.minimize(lambda b_: float(pin(O.y.values[ip], O.mmu.values[ip] + O.msig.values[ip] * np.exp(XO[ip] @ b_) * b25, 0.025).mean()), np.zeros(7), method="Powell", options={"xtol": 1e-3, "ftol": 1e-7, "maxiter": 40}).x
fx = np.ones(len(A)); fx[O.index.values] = np.where(okx.values, np.exp(XO @ beta), np.nan); B100 = rd("r100")["parameters_pre_test"]["rescaling"]; assert max(abs(float(b) - v) for b, v in zip(beta, B100.values())) < 2e-3, "rescaling differs from r100"
sdv = lambda clock, resc: np.where(typ == 0, np.sqrt(ms ** 2 + J) if clock else c0 * ms, np.where(typ == 1, c1 * ms, ms * (fx if resc else 1.0)))
# ---- stored models with an ES forecast of their own (r88)
if WHAT == "canon":
    Rw = np.load(sys.argv[2]); rname = Rw["permno"].astype(int).astype(str); VE = lambda m, a: (Rw["var__%s__%s" % (m, a)].astype(float), Rw["es__%s__%s" % (m, a)].astype(float))
else:
    Rw = np.load(os.path.join(ROOT, "data", "panels", WHAT + "_rows.npz")); rname = np.array([str(x) for x in Rw["names"]])[Rw["name"]]; TAUS = [round(float(t), 4) for t in Rw["taus"]]; VE = lambda m, a: (Rw["q__" + m].astype(float)[:, TAUS.index(a)], Rw["es__%s__%s" % (m, a)].astype(float))
pos = pd.Series(np.arange(len(rname)), index=pd.MultiIndex.from_arrays([rname, Rw["date"].astype(str)])).reindex(pd.MultiIndex.from_arrays([A["name"].astype(str).values, A.date.dt.strftime("%Y-%m-%d").values])).values; has = np.isfinite(pos); pi = np.where(has, pos, 0).astype(int); assert np.allclose(Rw["y"][pi][has & te], y[has & te], atol=1e-3)
STO = {"stored trees, calendar multipliers": "body", "stored trees on robust scale, calendar multipliers": "body_bteg", "stored trees with EVT tail, calendar multipliers": "engine", "stored trees with EVT tail on robust scale, calendar multipliers": "engine_bteg"}; cm = MU["GARCH-t, calendar multipliers"]; mult = np.where(typ == 0, cm[0], np.where(typ == 1, cm[1], 1.0))
FLEX = ("trees, calendar inputs", "trees on robust scale, calendar inputs", "trees on masked scale, calendar inputs", "neural network, calendar inputs"); CL = ("C0 GARCH-t", "C1 masked calendar GARCH-t", "C2 with the second clock", "C1b with the rescaling", "C3 combined classical"); C3, C1 = CL[4], CL[1]
OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (Q1-Q5)", "ES_of_the_flexible_models_with_calendar_inputs": "m + (VaR - m) * ES_t(nu) / VaR_t(nu), m and nu of the name's masked fit", "stored_models_calendar_multipliers": cm}
def dm(d, m):
    s = pd.Series(d[m], index=dates[m]).groupby(level=0).mean().values; dd = s - s.mean(); v = np.mean(dd * dd)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(dd[k:] * dd[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
for a in AL:
    VaR = {"C0 GARCH-t": A.mu.values + A.sig.values * tq(a, A.nu.values)}; ES = {"C0 GARCH-t": A.mu.values + A.sig.values * tes(a, A.nu.values)}; ratio = tes(a, mn) / tq(a, mn)
    for nm, (ck, rs) in zip(CL[1:], ((0, 0), (1, 0), (0, 1), (1, 1))): VaR[nm] = mm + sdv(ck, rs) * tq(a, mn); ES[nm] = mm + sdv(ck, rs) * tes(a, mn)
    for nm in FLEX: VaR[nm] = A["%s__%s" % (nm, a)].values; ES[nm] = mm + (VaR[nm] - mm) * ratio
    for nm, m_ in STO.items(): v, e = VE(m_, a); VaR[nm] = np.where(has, v[pi], np.nan) * mult; ES[nm] = np.where(has, e[pi], np.nan) * mult
    L = {k: fz0(y, VaR[k], ES[k], a) for k in VaR}; ok = te & np.all([np.isfinite(v) for v in L.values()], axis=0); mean = lambda k, m=ok: float(L[k][m].mean()); vs = lambda k, m=ok: {"mean_fz0_difference": round(mean(k, m) - mean(C3, m), 4), "DM": dm(L[k] - L[C3], m)}   # positive: C3 has the lower loss
    bestf = min(FLEX, key=mean); bests = min(STO, key=mean); R0, OD = ok & (typ == 0), ok & o; bestf_o = min(FLEX, key=lambda k: mean(k, OD))
    Mx = pd.DataFrame({k: pd.Series(v[ok], index=dates[ok]).groupby(level=0).mean() for k, v in L.items()}); mc = MCS(Mx, size=0.10, reps=1000, block_size=10, method="R", bootstrap="stationary", seed=0); mc.compute()
    row = {"rows": int(ok.sum()), "check_C0_against_stored_VaR_max_abs_diff": round(float(np.nanmax(np.abs(VaR["C0 GARCH-t"] - A["GARCH-t__%s" % a].values)[ok])), 6), "mean_fz0": {k: round(mean(k), 4) for k in L}, "reduction_against_garch_t": {k: round(mean("C0 GARCH-t") - mean(k), 4) for k in L if k != "C0 GARCH-t"},
           "breach_pct": {k: round(100 * float((y <= VaR[k])[ok].mean()), 2) for k in L}, "C3_against_C1": vs(C1), "best_flexible_with_calendar_inputs": bestf, "C3_against_flexible": {k: vs(k) for k in FLEX}, "best_stored_with_own_ES": bests, "C3_against_stored": {k: vs(k) for k in STO},
           "share_of_C1_gap_to_stored_trees_on_robust_scale_closed_by_C3": round((mean(C1) - mean(C3)) / (mean(C1) - mean("stored trees on robust scale, calendar multipliers")), 2),
           "reaction_days": {"rows": int(R0.sum()), "C3_against_flexible": {k: vs(k, R0) for k in FLEX}, "C3_against_stored": {k: vs(k, R0) for k in STO}}, "ordinary_days": {"rows": int(OD.sum()), "best_flexible": bestf_o, "C3_against_flexible": {k: vs(k, OD) for k in FLEX}, "C3_against_stored": {k: vs(k, OD) for k in STO}},
           "mcs_90pct": {"included": [str(k) for k in mc.included], "pvalues": {str(k): round(float(v), 3) for k, v in mc.pvalues["Pvalue"].items()}}}
    # the second check: one fitted ES multiple per model, first half of the test dates; scored on the second half
    td = np.sort(dates[ok].unique()); cut = td[len(td) // 2]; h1 = ok & (dates < cut); h2 = ok & (dates >= cut); loc = {k: (A.mu.values if k == "C0 GARCH-t" else mm) for k in CL + FLEX}; K = {}; L2 = {}
    for k in CL + FLEX: K[k] = float(optimize.minimize_scalar(lambda k_: float(fz0(y[h1], VaR[k][h1], loc[k][h1] + k_ * (VaR[k] - loc[k])[h1], a).mean()), bounds=(1.0, 2.5), method="bounded").x); L2[k] = fz0(y, VaR[k], loc[k] + K[k] * (VaR[k] - loc[k]), a)
    b2 = min(FLEX, key=lambda k: float(L2[k][h2].mean()))
    row["second_half_with_fitted_ES_multiple"] = {"from": str(cut)[:10], "rows": int(h2.sum()), "k": {k: round(v, 3) for k, v in K.items()}, "mean_fz0": {k: round(float(v[h2].mean()), 4) for k, v in L2.items()}, "mean_fz0_C3_with_its_own_ES": round(mean(C3, h2), 4), "best_flexible": b2, "C3_against_flexible": {k: {"mean_fz0_difference": round(float((L2[k] - L2[C3])[h2].mean()), 4), "DM": dm(L2[k] - L2[C3], h2)} for k in FLEX}, "C3_against_C1": {"mean_fz0_difference": round(float((L2[C1] - L2[C3])[h2].mean()), 4), "DM": dm(L2[C1] - L2[C3], h2)}}
    # FOLLOW-UP, WRITTEN AFTER SEEING THE RESULTS (2026-11-29; no prediction). On the CRSP panel at 2.5% C3 is further
    # behind the neural network on FZ0 (DM -2.8) than on quantile loss (r100: DM -1.2), although both models' ES here is
    # the same multiple of their VaR. FZ0 does not change when return and forecasts are scaled together, so a calm day
    # counts as much as a volatile one; the quantile-loss sum weights each day by its volatility. Two checks of whether
    # the difference between the two scores is this weighting: the quantile loss divided by GARCH-t's volatility
    # (every day equal), and both losses by tercile of GARCH-t's volatility over the scored rows.
    sg = A.sig.values; Pn = {k: pin(y, VaR[k], a) for k in (C3,) + FLEX}; cutv = np.quantile(sg[ok], [1 / 3, 2 / 3]); ter = np.digitize(sg, cutv); pv = lambda k, m, w: {"edge_pct": round(100 * float(((Pn[k] - Pn[C3]) * w)[m].sum() / (Pn[k] * w)[m].sum()), 2), "DM": dm((Pn[k] - Pn[C3]) * w, m)}
    row["follow_up_weighting"] = {"quantile_loss_C3_against_flexible": {k: pv(k, ok, 1.0) for k in FLEX}, "quantile_loss_divided_by_garch_volatility_C3_against_flexible": {k: pv(k, ok, 1.0 / sg) for k in FLEX},
                                  "by_tercile_of_garch_volatility": {lab: {"rows": int((ok & (ter == j)).sum()), "fz0_C3_against_flexible": {k: vs(k, ok & (ter == j)) for k in FLEX}, "quantile_loss_C3_against_flexible": {k: pv(k, ok & (ter == j), 1.0) for k in FLEX}, "breach_pct": {k: round(100 * float((y <= VaR[k])[ok & (ter == j)].mean()), 2) for k in (C3,) + FLEX}} for j, lab in enumerate(("calm third", "middle third", "volatile third"))}}
    # SECOND FOLLOW-UP, WRITTEN AFTER THE FIRST CAME BACK NEGATIVE (2026-11-29; no prediction). With every day weighted
    # equally the quantile-loss gap to the neural network shrinks (DM -0.6), so the weighting by volatility is not the
    # reason. What the first run does show is a different balance between day types: C3 is ahead on reaction days and
    # behind on ordinary days on both scores. Here the all-days difference against each flexible model is split into
    # what each day type contributes, for both scores (FZ0: in units of mean FZ0 over all scored rows; quantile loss:
    # in percent of the flexible model's total loss). Positive: C3 has the lower loss.
    row["follow_up_by_day_type"] = {k: {"fz0": {lab: round(float((L[k] - L[C3])[ok & (typ == d)].sum() / ok.sum()), 4) for d, lab in enumerate(("reaction day", "day after", "ordinary days"))}, "quantile_loss_pct": {lab: round(100 * float((Pn[k] - Pn[C3])[ok & (typ == d)].sum() / Pn[k][ok].sum()), 2) for d, lab in enumerate(("reaction day", "day after", "ordinary days"))}} for k in FLEX}
    OUT[str(a)] = row; print("== %s  %s%%  rows %d  (C0 check %.6f)" % (WHAT, 100 * a, row["rows"], row["check_C0_against_stored_VaR_max_abs_diff"])); print("  mean FZ0:", row["mean_fz0"]); print("  C3 against C1:", row["C3_against_C1"], "| share of C1's gap to stored trees on robust scale closed:", row["share_of_C1_gap_to_stored_trees_on_robust_scale_closed_by_C3"])
    print("  C3 against flexible (positive = C3 better):", {k[:24]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["C3_against_flexible"].items()}); print("  C3 against stored:", {k[:38]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["C3_against_stored"].items()})
    print("  reaction days:", {k[:24]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["reaction_days"]["C3_against_flexible"].items()}, {k[:38]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["reaction_days"]["C3_against_stored"].items()}); print("  ordinary days:", {k[:24]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["ordinary_days"]["C3_against_flexible"].items()}, {k[:38]: (v["mean_fz0_difference"], v["DM"]) for k, v in row["ordinary_days"]["C3_against_stored"].items()})
    print("  MCS:", row["mcs_90pct"]["included"], row["mcs_90pct"]["pvalues"]); print("  second half:", row["second_half_with_fitted_ES_multiple"]); print("  follow-up:", json.dumps(row["follow_up_weighting"])); print("  by day type:", json.dumps(row["follow_up_by_day_type"]), flush=True)
json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1)
