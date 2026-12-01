# r117_model_predictions.py -- A MODEL, AND WHAT IT PREDICTS WITH NOTHING FITTED IN THE TEST PERIOD.
#
# The results of r76 to r116 are measurements. This script states the model behind them and asks whether the model,
# with two numbers measured before 2016, predicts the test-period facts that the paper reports. If it does, the facts
# are implications of a model and not a list.
#
# THE MODEL (two clocks). For stock i on day t,
#     r_t = mu + sqrt(h_t + a_t J) * eps_t,        eps_t i.i.d. Student-t with nu_0 degrees of freedom, unit variance,
# where a_t = 1 on a reaction day (the first day the market can trade on a scheduled earnings announcement), known the
# evening before. The ordinary variance h_t follows a GARCH(1,1) recursion on the calendar clock in which a scheduled
# day's shock does not enter: h_{t+1} = omega + alpha u_t + beta h_t, u_t = (r_t - mu)^2 on an ordinary day and h_t on a
# scheduled day. The announcement variance J moves on the event clock, from one announcement of the firm to the next.
# In its simplest form J = (kappa_0 - 1) h_t: the reaction day's variance is kappa_0 times the ordinary variance, and
# the day after is kappa_1 times (r78). The richer form (r85) lets J be the firm's own, a weighted average of a
# multiple of its usual variance and its last eight announcement excesses.
# The standard model, GARCH(1,1)-t on all days, is this model with the schedule ignored. What follows from ignoring it:
#   (A) On a reaction day the standard VaR at level a, q_a sigma_t, is breached with probability
#           F_{nu_0}( q_a(nu) sigma_t / (sqrt(kappa_0) s_t) ),
#       F the unit-variance Student-t distribution function, sigma_t the standard model's volatility, s_t = sqrt(h_t).
#   (B) In the days after, the reaction day's shock is in the standard recursion and not in h, so sigma_t > s_t and
#       the VaR is breached with probability F_{nu_0}( q_a(nu) sigma_t / s_t ), below a.
#   (C) The standard fit sees a scale mixture: with probability pi_0 a day has variance kappa_0, with pi_1 kappa_1.
#       Its Student-t degrees of freedom converge to the nu that maximises the expected log-likelihood under the
#       mixture, which is below nu_0. So the fitted tail of a stock is fatter than the tail of its innovation.
#   (D) Breaches under the standard model are independent draws with probability p_E on reaction days and p_O on
#       other days, with the average near a. A test of the level has no power beyond the small gap in the average; a
#       test of whether breaches follow breaches has none, since reaction days are a quarter apart; a Wald test of the
#       two date coefficients has non-centrality  b' [p(1-p) (X'X)^-1_slopes]^-1 b,  b = (p_E - p_O, p_1 - p_O).
# Everything on the right is known before the test period: kappa_0 and kappa_1 are the pre-2016 ratios of the squared
# masked-standardized return on the two days to its ordinary level, pooled over the universe; nu_0, s_t and mu are the
# masked fit of each stock; nu and sigma_t are its standard fit; the calendar is public.
#
# Universe and rows: r116's (1,830 US common stocks; estimated to 2015, scored 2016 to 2024).
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand from r116: the realized breach rates (22.3% and
# 17.0% of reaction days at 2.5% and 1%), the medians of the two fits' degrees of freedom (4.32 and 5.64), and the date
# test's rejection share (88%). Not known: kappa_0 and kappa_1 of this universe, any predicted number below, the
# breach rate in the days after, the cross-sections.
#  R1. (A) predicts the reaction-day breach rate to within 3 points at 2.5% and at 1%, over all stocks and in each
#      third of market value.
#  R2. (B) In days 2 to 10 after a reaction day the standard VaR is breached less often than nominal (at most 2.2% at
#      2.5%), and the prediction is within 0.4 points of the realized rate.
#  R3. (C) The predicted degrees of freedom of the standard fit have a median within 0.4 of the fitted median, and the
#      predicted fall (masked less standard) has a median within 0.3 of the realized 0.95.
#  R4. (D) The predicted share of stocks rejected by the date test is within 8 points of the realized share at both
#      levels, and the predicted share for unconditional coverage is within 10 points.
#  R5. Across stocks, the predicted and the realized reaction-day breach rate at 2.5% (firm-level announcement
#      variance, stocks with at least 20 test reaction days) have a rank correlation of at least 0.15.
# How to read it. If R1 to R4 hold, a two-clock model with two pooled numbers accounts for the level of the failure,
# its after-effect, the fitted tail and the outcome of the backtests, and the paper has a model with tested
# implications. Where a prediction fails, the model is wrong in that respect and the paper says how.
# Usage: python tools/r117_model_predictions.py     (needs data/panels/crsp_universe/r116rows.npz: R116_SAVE=1 python tools/r116_broad_universe.py)
import os, sys, json, math, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats, optimize
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r117"); os.makedirs(OUTD, exist_ok=True); AL = (0.025, 0.01)
Z = np.load(os.path.join(ROOT, "data", "panels", "crsp_universe", "r116rows.npz"), allow_pickle=True); nid, d, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, ms, H, mu, nu, mm, mn, sb, cap = (Z[k].astype(float) for k in ("y", "sig", "ms", "H", "mu", "nu", "mm", "mn", "sb", "cap")); N = int(nid.max()) + 1; pre = ~te
CLOCK = os.environ.get("R117_CLOCK", "")   # ADDED AFTER r121 AND r122 WERE SEEN (2026-12-01; no new predictions): R117_CLOCK=r122 repeats every calculation with the daily clock and the announcement variance of the model's final form (tools/r122) in place of r116's
if CLOCK == "r122": Zc = np.load(os.path.join(ROOT, "data", "panels", "crsp_universe", "r122rows.npz")); assert np.array_equal(Zc["nid"], nid) and np.array_equal(Zc["typ"], typ); ms = np.sqrt(Zc["h"].astype(float)); mm = Zc["mu"].astype(float); mn = Zc["nu"].astype(float)
tq = lambda a, v: stats.t.ppf(a, v) / np.sqrt(v / (v - 2)); Fs = lambda x, v: stats.t.cdf(x * np.sqrt(v / (v - 2)), v)   # unit-variance Student-t quantile and distribution function
zm2 = ((y - mm) / ms) ** 2; base = float(zm2[pre & (typ == 2)].mean()); k0 = float(zm2[pre & (typ == 0)].mean() / base); k1 = float(zm2[pre & (typ == 1)].mean() / base); pi0 = float((typ[te] == 0).mean()); pi1 = float((typ[te] == 1).mean())
P116 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r116", "universe.json"))); par = P116["parameters_pre_2016"]; J = np.where(np.isfinite(H), (1 - par["w"]) * par["theta"] * sb + par["w"] * np.nan_to_num(H), par["theta_no_history"] * sb)   # the firm's own announcement variance (r85 form, r116's numbers)
if CLOCK == "r122": J = Zc["J"].astype(float)
since = np.full(len(y), 99, dtype=int)   # trading days since the stock's last reaction day
s_ = pd.Series(np.where(typ == 0, np.arange(len(y)), np.nan)).groupby(nid).ffill().values; since = np.where(np.isfinite(s_), np.arange(len(y)) - np.nan_to_num(s_), 99).astype(int)
capn = pd.Series(cap).groupby(nid).first().values; tern = np.digitize(capn, np.nanquantile(capn, [1 / 3, 2 / 3])); ter = tern[nid]; TER = ("smallest third", "middle third", "largest third")
OUT = {"universe": "r116's 1,830 US common stocks; estimated to 2015, scored 2016-2024", "predictions_written_before_run": "see the script header (R1-R5)", "names": N, "kappa_pre_2016": {"reaction day": round(k0, 2), "day after": round(k1, 2)}, "kappa_test_period": {"reaction day": round(float(zm2[te & (typ == 0)].mean() / zm2[te & (typ == 2)].mean()), 2), "day after": round(float(zm2[te & (typ == 1)].mean() / zm2[te & (typ == 2)].mean()), 2)}, "share_of_test_days": {"reaction day": round(pi0, 4), "day after": round(pi1, 4)}}
# ---- (C) the degrees of freedom a Student-t fit converges to under the scale mixture
zg = np.concatenate([-np.exp(np.linspace(math.log(60.0), math.log(1e-4), 1500)), [0.0], np.exp(np.linspace(math.log(1e-4), math.log(60.0), 1500))]); wg = np.gradient(zg)
def pseudo_nu(v0):
    fs = lambda x, v: stats.t.pdf(x * math.sqrt(v / (v - 2)), v) * math.sqrt(v / (v - 2)); mix = (1 - pi0 - pi1) * fs(zg, v0) + pi0 * fs(zg / math.sqrt(k0), v0) / math.sqrt(k0) + pi1 * fs(zg / math.sqrt(k1), v0) / math.sqrt(k1)
    obj = lambda p: -float(np.sum(wg * mix * (np.log(np.maximum(fs(zg / math.exp(p[1]), 2.05 + math.exp(p[0])), 1e-300)) - p[1])))
    r = optimize.minimize(obj, [math.log(max(v0 - 2.05, 0.5)), 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 400}); return 2.05 + math.exp(r.x[0])
grid = np.concatenate([np.arange(2.6, 8.01, 0.2), np.arange(8.5, 20.01, 0.5), [25, 30, 40, 60, 100, 200]]); pg = np.array([pseudo_nu(v) for v in grid]); nun = pd.Series(nu).groupby(nid).first().values; mnn = pd.Series(mn).groupby(nid).first().values; pred_nu = np.interp(np.clip(mnn, grid[0], grid[-1]), grid, pg)
OUT["C_degrees_of_freedom"] = {"masked fit, median": round(float(np.median(mnn)), 2), "standard fit, median": round(float(np.median(nun)), 2), "predicted for the standard fit, median": round(float(np.median(pred_nu)), 2), "realized fall, median": round(float(np.median(mnn - nun)), 2), "predicted fall, median": round(float(np.median(mnn - pred_nu)), 2),
                               "rank_correlation_of_predicted_and_realized_fall": round(float(stats.spearmanr(mnn - pred_nu, mnn - nun)[0]), 3), "rank_correlation_of_predicted_and_fitted_level": round(float(stats.spearmanr(pred_nu, nun)[0]), 3), "example_pseudo_true": {str(v): round(float(np.interp(v, grid, pg)), 2) for v in (4.0, 5.0, 6.0, 8.0, 12.0)}}
print("kappa", OUT["kappa_pre_2016"], OUT["kappa_test_period"], "| (C)", OUT["C_degrees_of_freedom"], flush=True)
for a in AL:
    q = mu + sig * tq(a, nu); hit = (y <= q).astype(float); x = (q - mm) / ms; pA = Fs(x / math.sqrt(k0), mn); pA1 = Fs(x / math.sqrt(k1), mn); pO = Fs(x, mn); pAf = Fs((q - mm) / np.sqrt(ms ** 2 + J), mn); R0, R1, OD = te & (typ == 0), te & (typ == 1), te & (typ == 2); aft = OD & (since >= 2) & (since <= 10); far = OD & (since > 10)
    row = {"A_reaction_days": {"realized_pct": round(100 * float(hit[R0].mean()), 2), "predicted_pooled_kappa_pct": round(100 * float(pA[R0].mean()), 2), "predicted_firm_level_variance_pct": round(100 * float(pAf[R0].mean()), 2), "day_after_realized_pct": round(100 * float(hit[R1].mean()), 2), "day_after_predicted_pct": round(100 * float(pA1[R1].mean()), 2),
                                   "by_market_value": {TER[g]: {"realized_pct": round(100 * float(hit[R0 & (ter == g)].mean()), 2), "predicted_pct": round(100 * float(pA[R0 & (ter == g)].mean()), 2)} for g in range(3)}},
           "B_after_the_day": {"days_2_to_10_realized_pct": round(100 * float(hit[aft].mean()), 2), "days_2_to_10_predicted_pct": round(100 * float(pO[aft].mean()), 2), "later_ordinary_days_realized_pct": round(100 * float(hit[far].mean()), 2), "later_ordinary_days_predicted_pct": round(100 * float(pO[far].mean()), 2), "variance_ratio_standard_over_masked_days_2_to_10": round(float(np.mean((sig[aft] / ms[aft]) ** 2)), 3)}}
    # (E) the cross-section of reaction-day breach rates, firm-level variance
    df = pd.DataFrame({"n": nid[R0], "h": hit[R0], "p": pAf[R0]}).groupby("n").agg(h=("h", "mean"), p=("p", "mean"), k=("h", "size")); df = df[df.k >= 20]; row["cross_section_of_reaction_day_breach_rates"] = {"names": int(len(df)), "rank_correlation": round(float(stats.spearmanr(df.p, df.h)[0]), 3), "slope_of_realized_on_predicted": round(float(np.polyfit(df.p, df.h, 1)[0]), 2)}
    # (D) the backtests: predicted rejection probabilities per stock, from predicted breach probabilities and the stock's own calendar
    cU = stats.chi2.ppf(0.95, 1); cD = stats.chi2.ppf(0.95, 2); pw_d, pw_u, pe_l, po_l = [], [], [], []
    g = pd.DataFrame({"n": nid[te], "t": typ[te], "p": np.where(typ[te] == 0, pA[te], np.where(typ[te] == 1, pA1[te], pO[te]))});
    for n_, gg in g.groupby("n"):
        nT = len(gg); n0 = int((gg.t == 0).sum()); n1 = int((gg.t == 1).sum())
        if nT < 500 or n0 < 8: continue
        pE = float(gg.p[gg.t == 0].mean()); p1 = float(gg.p[gg.t == 1].mean()) if n1 else float(gg.p[gg.t == 2].mean()); pOo = float(gg.p[gg.t == 2].mean()); pb = float(gg.p.mean()); X = np.column_stack([np.ones(nT), (gg.t.values == 0).astype(float), (gg.t.values == 1).astype(float)]); Ci = np.linalg.inv(X.T @ X); b = np.array([pE - pOo, p1 - pOo])
        lam = float(b @ np.linalg.solve(Ci[1:, 1:], b) / (pb * (1 - pb))); pw_d.append(float(stats.ncx2.sf(cD, 2, max(lam, 1e-9)))); lu = nT * (pb - a) ** 2 / (a * (1 - a)); pw_u.append(float(stats.ncx2.sf(cU, 1, max(lu, 1e-9)))); pe_l.append(pE); po_l.append(pOo)
    real = P116[str(a)]["tests_share_of_names_rejected_at_5pct"]["GARCH-t"]
    row["D_backtests_share_of_names_rejected_at_5pct"] = {"date terms only": {"predicted": round(float(np.mean(pw_d)), 3), "realized": real["date terms only"]}, "unconditional coverage": {"predicted": round(float(np.mean(pw_u)), 3), "realized": real["UC"]}, "names": len(pw_d), "mean_predicted_breach_probability": {"reaction days": round(float(np.mean(pe_l)), 4), "other days": round(float(np.mean(po_l)), 4)}}
    OUT[str(a)] = row; print("%s%%: (A) %s | (B) %s | cross-section %s | (D) %s" % (100 * a, row["A_reaction_days"], row["B_after_the_day"], row["cross_section_of_reaction_day_breach_rates"], row["D_backtests_share_of_names_rejected_at_5pct"]), flush=True)
json.dump(OUT, open(os.path.join(OUTD, "universe%s.json" % ("_%s_clock" % CLOCK if CLOCK else "")), "w"), indent=1)
