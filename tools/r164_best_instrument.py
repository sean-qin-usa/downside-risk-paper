# r164_best_instrument.py -- HOW MUCH OF WHAT A BACKTEST COULD SEE THE TWO DATE TERMS SEE, AND WHY A QUANTILE-FITTED FORECAST PASSES UNCONDITIONAL COVERAGE.
#
# Why. Section 82 showed that the usual backtests have almost no power against a failure that follows the schedule
# and that a test on two date terms has a great deal. It did not say how much power there is to be had. A backtest of
# a VaR at level p asks whether E[(I_t - p) z] = 0 for instruments z known the evening before, I_t the breach. If
# the breach probability given the past is p_t, the statistic with instruments z gains, per day, a noncentrality
#     E[z (p_t - p)]' (p (1 - p) E[z z'])^-1 E[z (p_t - p)]  <=  E[(p_t - p)^2] / (p (1 - p)),
# with equality when p_t - p is a combination of the instruments (Cauchy-Schwarz; the bound is the statistic's
# noncentrality for the instrument z = p_t - p itself). So the share of the attainable power that a set of
# instruments reaches is the uncentred R-squared of p_t - p on them. In the proportional case with the standard
# model's volatility a fixed multiple of the ordinary one, p_t takes three values, one for each kind of day, and the
# constant and the two date terms reach the bound: the date test is then the most powerful test there is. In the
# full model p_t also moves within each kind of day (the announcement variance differs from report to report; the
# after-effect decays), and the share is a number the model can state for each stock: p_t for GARCH-t's VaR is
# Remark 1's F((q_t - mu) / sqrt(v_t)), with every parameter from before 2016.
#
# The second part is the complement of Section 82's Part I. There the tail fitted by likelihood kept the all-day
# breach rate near p, approximately. For a forecast fitted by quantile loss the statement is exact and needs one
# line: if the family of forecasts contains q + c for every q in it and constant c, the first-order condition for c
# of the expected quantile loss is P(r_t <= q_t) = p. (In CAViaR the intercept enters through the recursion, its
# derivative is the positive weight sum of b2^k, and the condition is E[(I_t - p) w_t] = 0 with w_t that weight.)
# Unconditional coverage has then nothing to find in the estimation sample whatever the schedule does.
#
# What is done, on the 1,830 stocks and rows of r116, stored forecasts, nothing estimated.
#  PART A, the model's account (no breach enters). For each stock over 2016 to 2024, u_t = p_t - p for GARCH-t's VaR.
#   The sum of u_t^2 is the stock's bound. Its share reached by: the constant (unconditional coverage); the constant
#   and the two date terms; the constant, four lagged breaches and the VaR (the dynamic quantile test's
#   instruments); the date terms with one more public instrument, the reaction-day flag times the log of GARCH-t's
#   variance over its mean in the stock's estimation sample (the model's gamma below one says the reaction day's
#   multiple is higher when volatility is low); and what is left, split into within reaction days, within days after
#   and within ordinary days.
#  PART B, the breaches. The same instrument sets and the model's own instrument (the constant and p_t - p) in the
#   moment test on GARCH-t's realized breaches, stock by stock: share of stocks rejected at 5%, the mean statistic
#   against the mean the model predicts (the explained sum of u plus the sum over days of the projection's diagonal
#   times p_t (1 - p_t), over p (1 - p): the second term is the degrees of freedom when p_t = p), and the
#   realized share: the sum over stocks of the statistic less its degrees of freedom, over the same for the model's
#   instrument.
#  PART C, CAViaR without the date (r119: asymmetric slope, fitted per stock by quantile loss before 2016) beside
#   GARCH-t: the breach rate over all days and on reaction days in the estimation sample, stock by stock, and after
#   it; unconditional coverage and the date test after it.
#
# What the code test showed (R164_TEST=1; 300 simulated stocks whose breach probability takes three values, one for
# each kind of day; no stored forecast read): the constant and the date terms reach 100.0% of the bound, the lagged
# breaches and the VaR 0.2%; the mean statistic of the date terms is 65.2 against 62.7 predicted at 2.5% and 92.3
# against 88.6 at 1%, of the model's instrument 63.1 against 60.6 and 90.0 against 86.3. A first version of the
# predicted mean used the degrees of freedom where the binomial variance of the breach belongs and was 16% to 22%
# low in this world, where the truth is known; it was corrected before any stored forecast was read.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-30). Known beforehand: the results note to Section 82 (GARCH-t breached
# on 22.3% of reaction days, 4.6% of days after, 2.11% of ordinary days; the model's probability for it near those;
# CAViaR without the date breached on 22.8% of reaction days after 2015; on the earlier CRSP panel the date test
# rejects GARCH-t for 89% of stocks, unconditional coverage for 27% and the dynamic quantile test for 34%). Nothing
# below has been computed in any form; the ranges are from arithmetic on those numbers.
#  A1. The constant alone reaches under 2% of the bound at both levels.
#  A2. The constant and the two date terms reach 65% to 88% of it at 2.5% and 60% to 88% at 1%.
#  A3. The constant, four lagged breaches and the VaR reach under 6%.
#  A4. The reaction-day flag times the volatility state adds 2 to 12 points to A2.
#  A5. Of the part the date terms do not reach, more than half is within reaction days.
#  B1. The test with the model's instrument rejects GARCH-t for at least 93% of stocks at 2.5%; the constant with the
#      two date terms for 85% to 96%; the dynamic quantile set for 20% to 50%; the constant alone for 15% to 35%.
#  B2. The realized share of the date terms (with the constant) is within 12 points of A2's share at both levels.
#  B3. For the date terms the realized mean statistic is within 20% of the mean the model predicts; for the model's
#      instrument within 25%.
#  B4. In the breaches, the coefficient on the reaction-day flag times the volatility state is negative for at
#      least 60% of stocks.
#  C1. In the estimation sample CAViaR's breach rate over all days is within 0.1 point of 2.5% for at least 90% of
#      stocks (within 0.06 of 1%), while its 2.5% VaR is breached on at least 18% of reaction days there. GARCH-t's
#      all-day rate in the estimation sample, pooled, is within 0.15 points of 2.5%, and across stocks its distance
#      from 2.5% is at least three times as wide as CAViaR's (5th to 95th percentile).
#  C2. After 2015, unconditional coverage rejects CAViaR for a share of stocks within 10 points of GARCH-t's, and
#      the date test rejects CAViaR for at least 85%.
# How to read it. A2 is the number the paper lacks: if it is above 60%, the date test reaches most of what any test
# could, and the rest is in which reaction days are worse, which a reader's own model would have to say. If it is
# under 50% the paper must say that the date test leaves half the power unused and name the instrument that reaches
# it. B2 and B3 test the account itself: the shares in Part A come from the model, and they are only worth stating
# if the breaches bear them out. C1 is a check that the one-line statement describes the stored forecasts.
#
# Usage: python tools/r164_best_instrument.py      (needs r116rows.npz, r127rows_wide.npz, r119rows.npz)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
from scipy import stats
from scipy.special import stdtr
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r164"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NW = int(os.environ.get("R164_WORKERS", "14"))
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None
tq = lambda a, nu: stats.t.ppf(a, nu) / math.sqrt(nu / (nu - 2)); SETS = ("constant", "constant and the two date terms", "constant, four lagged breaches and the VaR", "date terms and the reaction-day flag times the volatility state", "the model's instrument")
def proj(X, u):   # the part of u'u that X reaches, and the coefficients
    b = np.linalg.lstsq(X, u, rcond=None)[0]; f = X @ b; return float(f @ f), b
def lever(X):   # the diagonal of the projection on X
    U, sv, _ = np.linalg.svd(X, full_matrices=False); U = U[:, sv > 1e-10 * sv.max()]; return (U * U).sum(1)
def one(job):
    i, y, typ, te, sig, mu0, nu0, v, mu, nu, cav = job; out = {}; d0 = (typ == 0).astype(float); d1 = (typ == 1).astype(float); ls = np.log(sig ** 2); xs = ls - ls[~te].mean() if (~te).any() else ls - ls.mean(); n = int(te.sum())
    for li, a in enumerate(AL):
        qG = mu0 + sig * tq(a, nu0); hit = (y <= qG).astype(float); pM = stdtr(nu, (qG - mu) / np.sqrt(v) * math.sqrt(nu / (nu - 2))); o = {}
        u = (pM - a)[te]; e = (hit - a)[te]; D0, D1, X_ = d0[te], d1[te], xs[te]; L = 4; lag = np.column_stack([np.r_[np.zeros(j), hit[te][:-j]] for j in range(1, L + 1)]); c = np.ones(n)
        XS = [c[:, None], np.column_stack([c, D0, D1]), np.column_stack([c, lag, qG[te]]), np.column_stack([c, D0, D1, D0 * X_]), np.column_stack([c, u])]; tot = float(u @ u); o["bound"] = tot; o["n"] = n
        o["reached"] = [proj(X, u)[0] for X in XS[:4]]; pv = (pM * (1 - pM))[te]; o["expect"] = [(proj(X, u)[0] + float(lever(X) @ pv)) / (a * (1 - a)) for X in XS]; g = np.column_stack([D0, D1, 1 - D0 - D1]); gm = (g * u[:, None]).sum(0) / np.maximum(g.sum(0), 1); res = u - g @ gm; o["within"] = [float((res * res * g[:, k]).sum()) for k in range(3)]
        st = []
        for X in XS:
            ex, b = proj(X, e); st.append(ex / (a * (1 - a)))
        o["stat"] = st; o["df"] = [X.shape[1] for X in XS]; o["bvol"] = float(proj(XS[3], e)[1][3]); o["pm"] = [float(pM[te & (typ == k)].mean()) if (te & (typ == k)).any() else np.nan for k in range(3)]; o["hitk"] = [float(hit[te & (typ == k)].sum()) for k in range(3)]; o["nk"] = [int((te & (typ == k)).sum()) for k in range(3)]
        # Part C: breach rates in the estimation sample and after it, CAViaR without the date and GARCH-t
        qc = cav[li]; okc = np.isfinite(qc); hc = (y <= qc).astype(float); ins = ~te & okc; o["C"] = {}
        for nm, h_, m_in in (("CAViaR", hc, ins), ("GARCH-t", hit, ~te)):
            o["C"][nm] = {"in": [float(h_[m_in].sum()), int(m_in.sum()), float(h_[m_in & (typ == 0)].sum()), int((m_in & (typ == 0)).sum())], "out": [float(h_[te].sum()), n, float(h_[te & (typ == 0)].sum()), int((te & (typ == 0)).sum())]}
            s3 = T.three(h_[te][None, :], np.column_stack([c, D0, D1]), a); o["C"][nm]["tests"] = [float(s3[0][0]), float(s3[2][0])]
        out[a] = o
    return out
if __name__ == "__main__":
    if os.environ.get("R164_TEST"):   # a world in which the breach probability takes three values, one for each kind of day: the date terms must reach all of the bound, and the statistics must have the means the account predicts
        rng = np.random.default_rng(164); jobs = []
        for i in range(300):
            n = 4500; typ = np.full(n, 2, np.int8); r = np.arange(int(rng.integers(0, 63)), n, 63); typ[r] = 0; typ[r[r + 1 < n] + 1] = 1; v = np.where(typ == 0, 9.0, np.where(typ == 1, 1.8, 1.0)); y = np.sqrt(v) * rng.standard_t(5.7, n) * math.sqrt(3.7 / 5.7); te = np.arange(n) >= n // 2
            jobs.append((i, y, typ, te, np.full(n, 1.05), 0.0, 4.7, v, 0.0, 5.7, [np.full(n, -2.0), np.full(n, -2.6)]))
        with Pool(NW) as pool: res = pool.map(one, jobs, chunksize=8)
        for a in AL:
            r_ = [x[a] for x in res]; bound = np.array([x["bound"] for x in r_]); reach = np.array([x["reached"] for x in r_]); st = np.array([x["stat"] for x in r_]); df = np.array(r_[0]["df"]); pred = np.array([x["expect"] for x in r_])
            lg("code test %g%%: share of the bound reached by the four sets %s; mean statistic realized %s, predicted %s" % (100 * a, [R(100 * reach[:, j].sum() / bound.sum(), 1) for j in range(4)], [R(x, 1) for x in st.mean(0)], [R(x, 1) for x in pred.mean(0)]))
        sys.exit(0)
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K9 = np.load(os.path.join(UD, "r119rows.npz")); nid = Z["nid"].astype(np.int64); NF = int(nid.max()) + 1; cut = np.searchsorted(nid, np.arange(NF + 1)); Z = {k: Z[k] for k in ("y", "typ", "te", "sig", "mu", "nu")}; W = {k: W[k] for k in ("v", "mu", "nu")}; K9 = {k: K9[k] for k in ("cav_0", "cav_1")}; f = lambda A_, k, s: A_[k][s].astype(float)
    jobs = [(i, f(Z, "y", s), Z["typ"][s], Z["te"][s], f(Z, "sig", s), float(Z["mu"][s][0]), float(Z["nu"][s][0]), f(W, "v", s), float(W["mu"][s][0]), float(W["nu"][s][0]), [f(K9, "cav_%d" % li, s) for li in range(2)]) for i in range(NF) for s in (slice(cut[i], cut[i + 1]),)]
    with Pool(NW) as pool: res = pool.map(one, jobs, chunksize=8)
    OUT = {"universe": "the 1,830 stocks and rows of r116; stored forecasts; 2016-2024 unless said", "predictions_written_before_the_run": "see the script header (A1-A5, B1-B4, C1-C2)", "stocks": len(res), "instrument sets": list(SETS)}
    for a in AL:
        r_ = [x[a] for x in res]; bound = np.array([x["bound"] for x in r_]); reach = np.array([x["reached"] for x in r_]); within = np.array([x["within"] for x in r_]); st = np.array([x["stat"] for x in r_]); df = np.array(r_[0]["df"]); n = np.array([x["n"] for x in r_]); pa = a * (1 - a); o = {}
        o["A. the bound per day, E[(p_t - p)^2] / (p (1 - p)), pooled"] = float("%.4g" % (bound.sum() / n.sum() / pa)); o["A. share of the bound reached, pct (sums over stocks): the constant; with the two date terms; the constant, four lagged breaches and the VaR; the date terms and the reaction-day flag times the volatility state"] = [R(100 * reach[:, j].sum() / bound.sum(), 2) for j in range(4)]
        o["A. the same, median stock, pct"] = [R(100 * np.median(reach[:, j] / bound), 2) for j in range(4)]; left = bound.sum() - reach[:, 1].sum(); o["A. the part the date terms do not reach, pct of the bound: within reaction days, within days after, within ordinary days"] = [R(100 * within[:, k].sum() / bound.sum(), 2) for k in range(3)]; o["A. share of that part that is within reaction days, pct"] = R(100 * within[:, 0].sum() / left, 1)
        o["A. the model's probability that GARCH-t's VaR is breached, mean over stocks, pct: reaction days, days after, ordinary days; and the realized rates"] = [[R(100 * np.nanmean([x["pm"][k] for x in r_]), 2) for k in range(3)], [R(100 * sum(x["hitk"][k] for x in r_) / sum(x["nk"][k] for x in r_), 2) for k in range(3)]]
        pred = np.array([x["expect"] for x in r_]); crit = stats.chi2.ppf(0.95, df); ok = np.isfinite(st).all(1)
        o["B. by instrument set"] = {SETS[j]: {"degrees of freedom": int(df[j]), "stocks rejected at 5%, pct": R(100 * np.mean(st[ok, j] > crit[j]), 1), "mean statistic": R(st[ok, j].mean(), 2), "mean statistic the model predicts": R(pred[ok, j].mean(), 2), "median statistic and the model's": [R(np.median(st[ok, j]), 2), R(np.median(pred[ok, j]), 2)]} for j in range(5)}
        o["B. realized share of the model's instrument, pct: sum of the statistic less its degrees of freedom over the same for the model's instrument"] = {SETS[j]: R(100 * (st[ok, j] - df[j]).sum() / (st[ok, 4] - df[4]).sum(), 1) for j in range(4)}; bv = np.array([x["bvol"] for x in r_]); o["B. coefficient on the reaction-day flag times the volatility state: share of stocks negative, pct; median"] = [R(100 * np.mean(bv[np.isfinite(bv)] < 0), 1), R(np.nanmedian(bv), 4)]
        C = {}
        for nm in ("CAViaR", "GARCH-t"):
            I = np.array([x["C"][nm]["in"] for x in r_]); Oo = np.array([x["C"][nm]["out"] for x in r_]); tt = np.array([x["C"][nm]["tests"] for x in r_]); g_ = I[:, 1] > 250; dev = 100 * (I[g_, 0] / I[g_, 1] - a)
            C[nm] = {"estimation sample: breached over all days, pooled, pct": R(100 * I[g_, 0].sum() / I[g_, 1].sum(), 3), "estimation sample: breached on reaction days, pooled, pct": R(100 * I[g_, 2].sum() / I[g_, 3].sum(), 2), "estimation sample: the stock's all-day rate less the nominal one, points: 5th, 50th, 95th percentile": [R(np.quantile(dev, q_), 3) for q_ in (0.05, 0.5, 0.95)],
                     "estimation sample: share of stocks within 0.1 point (0.06 at 1%) of the nominal rate, pct": R(100 * np.mean(np.abs(dev) <= (0.1 if a == 0.025 else 0.06)), 1), "2016-2024: breached over all days and on reaction days, pooled, pct": [R(100 * Oo[:, 0].sum() / Oo[:, 1].sum(), 3), R(100 * Oo[:, 2].sum() / Oo[:, 3].sum(), 2)],
                     "2016-2024: stocks rejected at 5% by unconditional coverage and by the date test, pct": [R(100 * np.nanmean(tt[:, 0] > stats.chi2.ppf(0.95, 1)), 1), R(100 * np.nanmean(tt[:, 1] > stats.chi2.ppf(0.95, 2)), 1)], "stocks": int(g_.sum())}
        o["C. forecasts fitted by quantile loss and by likelihood"] = C; OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r164/universe.json")
