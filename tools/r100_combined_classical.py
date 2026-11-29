# r100_combined_classical.py -- THE THREE FIXES IN ONE CLASSICAL MODEL, AGAINST THE FLEXIBLE MODELS GIVEN THE SAME CALENDAR.
#
# Each fix to GARCH-t has been tested alone or in pairs (r78-r87): the earnings calendar (the masked filter with its
# two multipliers), the firm's own announcement variance on the reaction day (r85's second clock), and a six-number
# rescaling on ordinary days (r87: narrower after a firm-specific shock, wider after a market-wide one, pulled toward
# the panel's volatility level). They have never been put in one model. This is the paper's central comparison: if
# the three together reach the flexible models, the flexible models' advantage over GARCH-t is one missing input and
# two corrections; if a gap remains, its size is what flexibility is worth.
# Models, every parameter chosen before the test period:
#   C0  GARCH-t
#   C1  masked calendar GARCH-t (r78; multipliers c0, c1 of r82)
#   C2  C1 with the reaction day's volatility sqrt(msig^2 + J_it), J the firm's announcement variance (r85: theta and
#       w of its model M2; the constant theta of its model M1 where a firm has fewer than three earlier announcements)
#   C1b C1 with the six-number rescaling exp(x'beta) on ordinary days (r87's variables; beta refitted here on pre-test
#       ordinary days by 2.5% pinball loss, Powell search from zero, as in r87)
#   C3  both: the combined classical model
#   and the four flexible quantile models with calendar inputs (r79, r81): trees, trees on the robust scale, trees on
#   the masked scale, the neural network.
# Scored on the test rows where every model has a forecast: 1% and 2.5% pinball loss, Diebold-Mariano on per-date
# losses with Newey-West (10), the 90% model confidence set (1000 stationary-bootstrap draws, block 10, seed 0).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-29). Known beforehand: C1 gains 9.2% (CRSP) and 6.5% (US large caps)
# over GARCH-t at 2.5%; the second clock added 0.46% and 0.53% over all days (r85); the rescaling added 0.86% and
# 0.49% on ordinary days and was 0.96% (DM -2.7) and 0.69% (DM -2.4) behind the best flexible model there (r87); the
# flexible models gain 9.3% to 10.7% and 7.0% to 7.7% (r94); the second clock beat every flexible model on reaction
# days by 6% to 11% (r85).
#  P1. C3 gains 10.0% to 10.8% (CRSP) and 7.1% to 7.8% (US) over GARCH-t at 2.5%.
#  P2. Against the best flexible model C3 is within 0.6% of its loss at 2.5% and within 1.2% at 1%, with a
#      Diebold-Mariano statistic above -2 at both levels, on both panels.
#  P3. C3 is in the 90% model confidence set at 2.5% on both panels.
#  P4. The pieces add: the clock is worth 0.3 to 0.7 points and the rescaling 0.3 to 1.0 points, with or without the
#      other, on both panels.
#  P5. On reaction days C3 beats every flexible model; on ordinary days it is 0.5% to 1.1% behind the best of them.
# Usage: python tools/r100_combined_classical.py canon | us_largecap     (needs the calendar cache and the r82, r85 result files)
import os, sys, json, math, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats, optimize
from arch.bootstrap import MCS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; AL = (0.025, 0.01); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r100"); os.makedirs(OUTD, exist_ok=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); rd = lambda f: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", f, WHAT + ".json")))
A = pd.read_pickle(os.path.join(ROOT, "data", "panels", WHAT + "_calcache.pkl")); A = A[np.isfinite(A.r0) & (A.U | ~A.test)].sort_values(["name", "date"]).reset_index(drop=True); c0, c1 = rd("r82")["multipliers_c0_c1"]["masked calendar GARCH-t"]; P85 = rd("r85")["parameters_pre_test"]; th1 = P85["M1"]["theta"]; th2, w2 = P85["M2"]["theta"], P85["M2"]["w"]
typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values; dates = pd.DatetimeIndex(A.date.values)
# the firm's announcement variance (r85)
sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")
H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2); J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * H, th1 * sb)
# the six-number rescaling on ordinary days (r87)
O = A[o].copy(); O["z"] = (O.y - O.mmu) / O.msig; O["v"] = O.groupby("name")["z"].transform(lambda s: s.rolling(21, min_periods=8).std().shift(1)); lsbar = O[~O.test].groupby("name")["logsig"].mean(); okx = np.isfinite(O.v) & np.isfinite(O.Dm); Lbar = float(O.logsig[okx & ~O.test].mean())
Dc = np.clip(O.Dm.values, -0.5, 0.98); XO = np.column_stack([np.ones(len(O)), O.logsig.values - Lbar, O["name"].map(lsbar).values - Lbar, np.log(np.maximum(O.v.values, 0.05)), Dc * (1 - O.wm.values), Dc * O.wm.values, O.ds.values / 63.0]); XN = ["constant", "level today less panel level", "usual level less panel level", "log recent residual scale", "shock share, firm part", "shock share, market part", "days since the last reaction day / 63"]
ip = np.where((okx & ~O.test).values)[0]; ip = np.random.default_rng(0).choice(ip, min(len(ip), 400000), replace=False); b25 = tq(0.025, O.mnu.values[ip]); beta = optimize.minimize(lambda b_: float(pin(O.y.values[ip], O.mmu.values[ip] + O.msig.values[ip] * np.exp(XO[ip] @ b_) * b25, 0.025).mean()), np.zeros(7), method="Powell", options={"xtol": 1e-3, "ftol": 1e-7, "maxiter": 40}).x
fx = np.ones(len(A)); fx[O.index.values] = np.where(okx.values, np.exp(XO @ beta), np.nan)
FLEX = ("trees, calendar inputs", "trees on robust scale, calendar inputs", "trees on masked scale, calendar inputs", "neural network, calendar inputs"); OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (P1-P5)", "parameters_pre_test": {"c0": c0, "c1": c1, "theta_no_history": th1, "theta": th2, "w": w2, "rescaling": {k: round(float(v), 3) for k, v in zip(XN, beta)}, "rescaling_r87": rd("r87")["stand-alone log-linear correction"]["coefficients"]}}
def model(a, clock, resc):
    sd = np.where(typ == 0, np.sqrt(ms ** 2 + J) if clock else c0 * ms, np.where(typ == 1, c1 * ms, ms * (fx if resc else 1.0))); return mm + sd * tq(a, mn)
for a in AL:
    Q = {"C0 GARCH-t": A["GARCH-t__%s" % a].values, "C1 masked calendar GARCH-t": model(a, 0, 0), "C2 with the second clock": model(a, 1, 0), "C1b with the rescaling": model(a, 0, 1), "C3 combined classical": model(a, 1, 1), **{nm: A["%s__%s" % (nm, a)].values for nm in FLEX}}
    ok = te & np.all([np.isfinite(v) for v in Q.values()], axis=0); L = {k: pin(y, v, a) for k, v in Q.items()}; gain = lambda k, m=ok: round(100 * float((L["C0 GARCH-t"] - L[k])[m].sum() / L["C0 GARCH-t"][m].sum()), 2)
    def dm(d, m=ok):
        s = pd.Series(d[m], index=dates[m]).groupby(level=0).mean().values; dd = s - s.mean(); v = np.mean(dd * dd)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(dd[k:] * dd[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    edge = lambda k, ref, m=ok: {"edge_pct": round(100 * float((L[k] - L[ref])[m].sum() / L[k][m].sum()), 2), "DM": dm(L[k] - L[ref], m)}   # positive: ref has the lower loss
    best = min(FLEX, key=lambda k: L[k][ok].sum()); Mx = pd.DataFrame({k: pd.Series(v[ok], index=dates[ok]).groupby(level=0).mean() for k, v in L.items()}); mc = MCS(Mx, size=0.10, reps=1000, block_size=10, method="R", bootstrap="stationary", seed=0); mc.compute()
    row = {"rows": int(ok.sum()), "check_C1_against_stored_forecast_max_abs_diff": round(float(np.nanmax(np.abs(Q["C1 masked calendar GARCH-t"] - A["masked calendar GARCH-t__%s" % a].values)[ok])), 6), "gain_over_garch_t_pct": {k: gain(k) for k in Q if k != "C0 GARCH-t"}, "breach_pct": {k: round(100 * float((y <= v)[ok].mean()), 2) for k, v in Q.items()},
           "pieces_points": {"clock, without the rescaling": round(gain("C2 with the second clock") - gain("C1 masked calendar GARCH-t"), 2), "clock, with the rescaling": round(gain("C3 combined classical") - gain("C1b with the rescaling"), 2), "rescaling, without the clock": round(gain("C1b with the rescaling") - gain("C1 masked calendar GARCH-t"), 2), "rescaling, with the clock": round(gain("C3 combined classical") - gain("C2 with the second clock"), 2)},
           "best_flexible": best, "C3_against_flexible": {nm: edge(nm, "C3 combined classical") for nm in FLEX}, "C3_against_C1": edge("C1 masked calendar GARCH-t", "C3 combined classical"), "C1_against_best_flexible": edge(best, "C1 masked calendar GARCH-t"),
           "C3_against_flexible_on_reaction_days": {nm: edge(nm, "C3 combined classical", ok & (typ == 0)) for nm in FLEX}, "C3_against_flexible_on_ordinary_days": {nm: edge(nm, "C3 combined classical", ok & o) for nm in FLEX}, "share_of_C1_loss_on_reaction_days_pct": round(100 * float(L["C1 masked calendar GARCH-t"][ok & (typ == 0)].sum() / L["C1 masked calendar GARCH-t"][ok].sum()), 1),
           "mcs_90pct": {"included": [str(k) for k in mc.included], "pvalues": {str(k): round(float(v), 3) for k, v in mc.pvalues["Pvalue"].items()}}}
    OUT[str(a)] = row; print("== %s  %s%%  rows %d  (C1 check %.6f)" % (WHAT, 100 * a, row["rows"], row["check_C1_against_stored_forecast_max_abs_diff"])); print("  gain over GARCH-t:", row["gain_over_garch_t_pct"]); print("  pieces:", row["pieces_points"]); print("  C3 against flexible (positive = C3 better):", row["C3_against_flexible"])
    print("  on reaction days:", {k[:22]: (v["edge_pct"], v["DM"]) for k, v in row["C3_against_flexible_on_reaction_days"].items()}); print("  on ordinary days:", {k[:22]: (v["edge_pct"], v["DM"]) for k, v in row["C3_against_flexible_on_ordinary_days"].items()}); print("  MCS:", row["mcs_90pct"]["included"], row["mcs_90pct"]["pvalues"]); print("  breach:", row["breach_pct"], flush=True)
print("rescaling:", OUT["parameters_pre_test"]["rescaling"]); json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1)
