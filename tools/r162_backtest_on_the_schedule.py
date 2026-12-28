# r162_backtest_on_the_schedule.py -- WHAT A BACKTEST CAN SEE OF A FAILURE THAT FOLLOWS THE SCHEDULE, AND A POOLED TEST THAT SEES IT.
#
# Why. The paper shows on its own sample that the standard backtests pass a VaR that is breached on one announcement
# day in five (Sections 29 and 55), and that a test on the date rejects it. Three things are missing for that to be
# of use to someone with other data. (1) A reason that does not depend on the sample: how far from the nominal rate
# can the breach rate over all days be when the tail is fitted by likelihood, and how many days does each test need
# to see the failure? (2) A world in which the schedule is the only thing wrong, so that what the standard tests
# reject there is what the schedule shows them and nothing else. (3) A test with power. The per-stock test on the
# date cannot certify a forecast: with the median stock's 36 reaction days it rejects a VaR breached twice too often
# one time in six (Section 71). Pooled over stocks the breach rate on reaction days has 57,004 observations, but
# they are not independent, because announcements come in seasons that share a level. Section 66 gave bootstrap
# intervals by season for six forecasts. What is not known is which standard error is valid on data like these, what
# a pooled test can detect in panels of the size a desk has, and what it says of the published designs.
#
# What is done.
#  PART I, no data. Returns in units of ordinary volatility are a scale mixture: variance multiple kappa_0 on a share
#   pi_0 of days, kappa_1 on a share pi_1, one otherwise, with a Student-t innovation. The Student-t that maximum
#   likelihood converges to is found numerically (the paper's Proposition 2 reports its degrees of freedom, 4.65, for
#   the paper's numbers; the code must return that). From it: the breach probability of its VaR on reaction days and
#   over all days, and the number of days a test needs for 80% power at the 5% level, from the noncentrality each
#   statistic gains per day: for unconditional coverage twice the Kullback-Leibler distance between a Bernoulli at
#   the all-day rate and one at the nominal rate; for the Wald test of the two date terms the variance across the
#   three kinds of day of the breach probability over pbar (1 - pbar).
#  PART II, a simulated world. Stocks follow the model with the paper's median numbers (the world of r161's
#   self-test). A second world is the same with no announcements (kappa_0 = kappa_1 = 1). In each, GARCH-t is fitted
#   to the first half of every stock and its VaR tested on the first n days of the second half, n = 250, 500, 1,000
#   and 2,250: unconditional coverage, conditional coverage, the dynamic quantile test with four lagged breaches and
#   the VaR, and the Wald test of the two date terms, all with asymptotic 5% critical values. The difference between
#   the two worlds is what the schedule adds to each test. The true model's VaR in the first world gives each
#   test's size.
#  PART III, the data (1,830 stocks, 2016 to 2024, stored forecasts; nothing estimated except the first estimation
#   pass, run again as in r160). The pooled statistic is the breach rate on reaction days less the nominal rate, over
#   its standard error, under three assumptions: breaches independent; dependent within a trading date; dependent
#   within a reporting season (calendar quarter, 36 of them, Student-t with 35 degrees of freedom).
#   a. Which assumption is valid. Placebo calendars: every firm's reaction days moved by k trading days, for each k
#      from 11 to 50 and -50 to -11 (80 calendars), kept where the day is an ordinary day of the firm. On the
#      model's breaches the placebo days' rate is compared with the rate on the firm's other ordinary days. Nothing
#      happens on a placebo day, so a valid standard error rejects for 5% of calendars and the statistic has a
#      standard deviation of one across calendars. The placebo days cluster in the calendar as the real ones do; what
#      they cannot have is the common level of announcement surprises, so this is a necessary check and the
#      comparison of the three standard errors on the real reaction days is reported beside it.
#   b. What the pooled test detects: the breach rate on reaction days that it rejects with 80% power, from the season
#      standard error of the model's breaches, for random panels of 25 to 1,830 stocks and for one, three and nine
#      years.
#   c. The pooled test on each stored forecast: GARCH-t, the two multiples per stock, the same rescaled, the
#      firm-only case, the model, the model with a leverage term, CAViaR without the date and CAViaR with the
#      model's announcement variance.
#   d. The same at ten days, on the windows of r161 that hold a reaction day (class A), with seasons by the evening
#      of the forecast.
#
# What the code test showed (R162_TEST=1, no forecast tested): Part I returns 4.654 degrees of freedom for the
# paper's numbers (the paper reports 4.65); on independent breaches at the nominal rate the four tests reject for
# 5.1%, 5.2%, 6.2% and 5.6% of 2,000 series of 2,250 days; on independent breaches the three pooled standard errors
# agree to within 12%.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-26). Known beforehand: the results note to Section 80, in particular
# the season bootstrap of Section 66 (standard deviations of the breach rate on reaction days by season: the model
# 0.108 points at 2.5% and 0.060 at 1%, the rescaled multiples 0.117 and 0.074, the firm-only case 0.214, the two
# multiples 0.325, GARCH-t 0.695) and the power of the per-stock test (Section 71); the self-test of r161, in whose
# simulated world GARCH-t's one-day 2.5% VaR is breached on 25.4% of reaction days, 3.8% of days after and 2.1% of
# ordinary days. r161 itself was running when these lines were written and none of its results had been read.
#  B1. The fitted tail hides the failure. With 5.7 degrees of freedom and kappa_0 = 9.42 the fitted Student-t's 2.5%
#      VaR is breached on 19% to 25% of reaction days and on 2.35% to 2.65% of all days; its 1% VaR on 0.9% to 1.1%
#      of all days. For every row of the table the all-day rate is within 0.3 points of 2.5% and within 0.15 of 1%.
#  B2. Days of data. At those numbers the date test needs under 2.5 years for 80% power at both levels and
#      unconditional coverage over 100 years.
#  B3. A world where the schedule is the only fault, 2,250 days, 2.5% level: the schedule adds (the model's world
#      less the world without announcements) under 5 points to the share of stocks that unconditional coverage
#      rejects and under 5 points to conditional coverage; between -3 and 20 points to the dynamic quantile test.
#      The date test rejects GARCH-t for over 95% of stocks in the model's world and for 3% to 9% in the other. With
#      250 days it rejects for 25% to 65%.
#  B4. Size. In the model's world the true model's VaR is rejected by each of the four tests for 3% to 9% of stocks
#      at 2,250 days and the 2.5% level.
#  B5. Placebo calendars, the model's breaches, 2.5% level. With breaches taken as independent the statistic has a
#      standard deviation above 1.3 across calendars and rejects for over 15% of them; by date 0.85 to 1.25 and 2% to
#      11%; by season 0.8 to 1.25 and 1% to 11%.
#  B6. On the real reaction days the model's standard error by date is 1.05 to 1.5 times the independent one and
#      below the one by season (which Section 66 implies is about 1.6 times).
#  B7. What the pooled test detects at the 2.5% level, 80% power: with 1,830 stocks and nine years a breach rate of
#      2.75% to 3.0% on reaction days; with 100 stocks 3.1% to 3.9%; with 25 stocks 3.7% to 5.2%; with 1,830 stocks
#      and one year 3.0% to 4.5%.
#  B8. By forecast (season statistic, 35 degrees of freedom). Rejected at 2.5%: GARCH-t, the two multiples, the
#      firm-only case, and CAViaR without the date with a statistic above 15. Not rejected at 2.5%: the model, the
#      rescaled multiples, the model with a leverage term. CAViaR with the model's announcement variance has a
#      statistic between -2 and 5. At 1% the rescaled multiples are rejected and the model is not. (For the first
#      six of these Section 66 all but settles the answer; they are listed so that the table is complete.)
#  B9. Ten days, class A windows of r161: G10's statistic against the nominal rate is above 5 at both levels and
#      M10's is between -2.5 and 2.5; the standard error by season is 2.5 to 6 times the independent one, because
#      each reaction day is in ten windows.
# How to read it. B1 to B4 are the general statement: if they hold, a VaR whose tail is fitted by likelihood passes
# unconditional and conditional coverage whatever the size of the announcement effect, for a reason that can be
# computed without data, and the paper can say how many days each test would need. If the schedule adds more than
# 10 points to unconditional or conditional coverage in the simulated world, the standard tests do see part of the
# failure and the paper's statement that they do not must be weakened to what the numbers show. B5 decides which
# standard error the pooled test should use: if the season statistic's standard deviation across placebo calendars
# is above 1.4, no standard error tried here is valid and the pooled test is reported with the bootstrap of Section
# 66 only. B7 is what a reader with a smaller panel needs: the per-stock test needs a breach rate four times the
# nominal one for half power, and the pooled test should need far less.
#
# Usage: python tools/r162_backtest_on_the_schedule.py      (needs the row files of r116, r119, r122, r127, r154, r157, r161)
#        python tools/r162_backtest_on_the_schedule.py years    the addition made after the results: clusters of a year
#        R162_TEST=1 python tools/r162_backtest_on_the_schedule.py    code test: Part I's check and the tests' sizes on independent breaches; no forecast is tested
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize, integrate
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r162"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NW = int(os.environ.get("R162_WORKERS", "14")); TEST = bool(os.environ.get("R162_TEST"))
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k); tq = lambda a, nu: stats.t.ppf(a, nu) / math.sqrt(nu / (nu - 2)); NC1, NC2 = 7.849, 9.635   # noncentrality for 80% power at 5%: chi-squared with one and two degrees of freedom

# ---------- Part I ----------
def ucdf(x, nu): return stats.t.cdf(x * math.sqrt(nu / (nu - 2)), nu)   # unit-variance Student-t
def pseudo_true(nu, comp):   # comp: [(share, variance multiple)]; the unit of scale is the ordinary day's volatility. Returns the scale and degrees of freedom of the Student-t nearest in Kullback-Leibler distance
    def ell(th):
        s, n = math.exp(th[0]), 2.0 + math.exp(th[1]); tot = 0.0
        for w, k in comp:
            f = lambda x: stats.t.pdf(x, nu) * (stats.t.logpdf(x * math.sqrt(k * (nu - 2) / nu) / s * math.sqrt(n / (n - 2)), n) + 0.5 * math.log(n / (n - 2)) - math.log(s)); tot += w * integrate.quad(f, -np.inf, np.inf, limit=200)[0]
        return -tot
    r = optimize.minimize(ell, [0.0, math.log(nu - 2.0)], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 2000}); return math.exp(r.x[0]), 2.0 + math.exp(r.x[1])
P0 = P1 = 0.0156
def p1row(job):
    nu, k0 = job; comp = [(P0, k0), (P1, 1.84), (1 - P0 - P1, 1.0)]; s, n = pseudo_true(nu, comp); row = {"nu": nu, "kappa_0": k0, "fitted scale over ordinary volatility": R(s), "fitted degrees of freedom": R(n, 2)}
    for a in AL:
        q = s * tq(a, n); pj = [ucdf(q / math.sqrt(k), nu) for w, k in comp]; pb = sum(w * p for (w, k), p in zip(comp, pj)); kl = 2 * (pb * math.log(pb / a) + (1 - pb) * math.log((1 - pb) / (1 - a))); dv = sum(w * (p - pb) ** 2 for (w, k), p in zip(comp, pj)) / (pb * (1 - pb))
        row["level %g%%" % (100 * a)] = {"breach probability, pct: reaction days, days after, ordinary days, all days": [R(100 * p, 2) for p in pj] + [R(100 * pb, 3)], "years of daily data for 80% power: unconditional coverage, the date test": [R(NC1 / kl / 252, 0), R(NC2 / dv / 252, 2)]}
    return row
def part1():
    out = {"check: degrees of freedom for nu 5.7, kappa_0 9.42, kappa_1 1.84 (the paper reports 4.65)": R(pseudo_true(5.7, [(P0, 9.42), (P1, 1.84), (1 - P0 - P1, 1.0)])[1], 3), "shares of days: reaction days and days after": P0, "kappa_1": 1.84, "rows": []}
    if TEST: return out
    with Pool(NW) as pool: out["rows"] = pool.map(p1row, [(nu, k0) for nu in (4.5, 5.7, 8.0) for k0 in (2.0, 4.0, 6.0, 9.42, 13.0, 20.0)], chunksize=1)
    return out

# ---------- the tests, for one breach series ----------
def battery(hit, var, d0, d1, a):   # statistics of unconditional coverage, conditional coverage, dynamic quantile (four lags and the VaR), date terms; nan where undefined
    n = len(hit); h = hit.astype(float); X = np.column_stack([np.ones(n), d0, d1]); uc, cc, dt = (float(s[0]) for s in T.three(h[None, :], X, a)); L = 4; Xq = np.column_stack([np.ones(n - L)] + [h[L - j: n - j] for j in range(1, L + 1)] + [var[L:]]); yq = h[L:] - a
    try: b = np.linalg.solve(Xq.T @ Xq, Xq.T @ yq); dq = float(b @ (Xq.T @ Xq) @ b / (a * (1 - a)))
    except np.linalg.LinAlgError: dq = np.nan
    return uc, cc, dq, dt
CRIT = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 6), stats.chi2.ppf(0.95, 2)); NS = (250, 500, 1000, 2250)
def world(job):   # one simulated stock; returns for each level, each forecaster and each n the four rejections
    i, k0m, k1 = job; from arch import arch_model; rng = np.random.default_rng([162, i, int(k0m * 100)]); TT, AL_, BE, NU, GAM, PER = 4600, 0.072, 0.918, 5.7, 0.47, 63; OM = 1.0 - AL_ - BE; sc = math.sqrt((NU - 2) / NU)
    jf = k0m * math.exp(0.5 * rng.standard_normal() - 0.125); ph = int(rng.integers(0, PER)); typ = np.full(TT, 2, np.int8); r = np.arange(ph, TT, PER); typ[r] = 0; typ[r[r + 1 < TT] + 1] = 1; z = rng.standard_t(NU, TT) * sc; h = np.empty(TT); v = np.empty(TT); c = 1.0
    for t in range(TT): h[t] = c; s = (1.0 + jf * c ** (GAM - 1.0)) if typ[t] == 0 else (k1 if typ[t] == 1 else 1.0); v[t] = s * c; c = OM + c * (AL_ * z[t] ** 2 + BE)
    y = np.sqrt(v) * z; ne = TT // 2
    try: pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    out = {}
    for a in AL:
        F = {"GARCH-t": float(pr["mu"]) + sig * tq(a, float(pr["nu"])), "the true model": np.sqrt(v) * tq(a, NU)}; o = {}
        for k, q in F.items():
            hit = (y <= q)[ne:]; o[k] = [[float(s_ > c_) if np.isfinite(s_) else np.nan for s_, c_ in zip(battery(hit[:n], q[ne:][:n], (typ[ne:][:n] == 0).astype(float), (typ[ne:][:n] == 1).astype(float), a), CRIT)] for n in NS] + [[float(hit[typ[ne:] == j].mean()) for j in (0, 1, 2)] + [float(hit.mean())]]
        out[a] = o
    return out
def part2(n_stocks):
    out = {"stocks per world": n_stocks, "sample lengths": list(NS), "tests": ["unconditional coverage", "conditional coverage", "dynamic quantile, four lags and the VaR", "the two date terms"]}
    with Pool(NW) as pool:
        for lab, k0m, k1 in (("the model's world", 9.6, 1.8), ("the same world without announcements", 0.0, 1.0)):
            res = [r_ for r_ in pool.map(world, [(i, k0m, k1) for i in range(n_stocks)], chunksize=4) if r_ is not None]; o = {}
            for a in AL:
                o["level %g%%" % (100 * a)] = {k: {"rejected at 5%, pct, by test, for each sample length": {str(n): [R(100 * np.nanmean([r_[a][k][j][t_] for r_ in res]), 1) for t_ in range(4)] for j, n in enumerate(NS)}, "breached, pct: reaction days, days after, ordinary days, all days": [R(100 * np.mean([r_[a][k][-1][t_] for r_ in res]), 2) for t_ in range(4)]} for k in ("GARCH-t", "the true model")}
            out[lab] = o; lg("%s: %s" % (lab, json.dumps(o["level 2.5%"]["GARCH-t"])))
    return out

# ---------- Part III ----------
def cl_se(u, g, ng):   # standard error of the mean of u with clusters g: sqrt(sum of squared cluster sums) / n
    s = np.bincount(g, weights=u, minlength=ng); return math.sqrt(float((s * s).sum())) / len(u)
def pooled(hit, a, gdate, nd, gseas, nsn):   # the rate, its three standard errors (independent, by date, by season) and the season statistic against the nominal rate
    p = float(hit.mean()); u = hit - p; se = (math.sqrt(p * (1 - p) / len(hit)), cl_se(u, gdate, nd), cl_se(u, gseas, nsn)); return p, se, (p - a) / se[2]
def slope(hit, P, gdate, nd, gseas, nsn):   # rate where P less rate elsewhere, with the three standard errors
    x = P - P.mean(); sxx = float((x * x).sum()); b = float((x * hit).sum()) / sxx; u = x * (hit - hit.mean() - b * x); se = [math.sqrt(float((u * u).sum())) / sxx] + [math.sqrt(float((np.bincount(g, weights=u, minlength=n_) ** 2).sum())) / sxx for g, n_ in ((gdate, nd), (gseas, nsn))]; return b, se

if __name__ == "__main__":
    ADDRUN = len(sys.argv) > 1 and sys.argv[1] == "years"
    OUT = {"predictions_written_before_the_run": "see the script header (B1-B9)"}; OUT["part I: the Student-t that likelihood converges to on a scale mixture"] = {} if ADDRUN else part1(); lg("part I: %s" % json.dumps({k: v for k, v in OUT["part I: the Student-t that likelihood converges to on a scale mixture"].items() if k != "rows"}))
    if TEST:   # the four tests on independent breaches at the nominal rate must reject for about 5%; the pooled routines on independent breaches must give equal standard errors
        rng = np.random.default_rng(1); n = 2250; d0 = np.zeros(n); d0[10::63] = 1; d1 = np.zeros(n); d1[11::63] = 1; rj = np.array([[s_ > c_ for s_, c_ in zip(battery(rng.random(n) < 0.025, rng.standard_normal(n), d0, d1, 0.025), CRIT)] for _ in range(2000)]).mean(0)
        hit = (rng.random(200000) < 0.025).astype(float); gd_ = rng.integers(0, 2000, 200000); gs_ = gd_ // 60; p, se, tt = pooled(hit, 0.025, gd_, 2000, gs_, 34); b, se2 = slope(hit, (rng.random(200000) < 0.05).astype(float), gd_, 2000, gs_, 34); lg("code test: rejections of the four tests on independent breaches %s; pooled standard errors on independent breaches %s, of a slope %s" % ([R(x) for x in rj], [float("%.3g" % x) for x in se], [float("%.3g" % x) for x in se2])); sys.exit(0)
    if not ADDRUN: OUT["part II: simulated worlds"] = part2(int(os.environ.get("R162_WORLD_N", "600")))
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); B = np.load(os.path.join(UD, "r122rows.npz")); K9 = np.load(os.path.join(UD, "r119rows.npz")); K4 = np.load(os.path.join(UD, "r154rows.npz")); K7 = np.load(os.path.join(UD, "r157rows.npz")); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"].astype(np.int64), Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); r0 = typ == 0; r1 = typ == 1; ro = typ == 2
    import r148_level_against_recalibration as R8
    T.NW = NW; A = T.stage(y, typ, te, nid, None, 1.0); z2 = (y - A["mu"]) ** 2 / A["v"]; _, c63 = R8.factors(z2, dd, r0); lg("the first estimation pass run again: %s" % A["med"])
    dts = pd.to_datetime(dd, unit="D"); seas = (dts.year.values - 2016) * 4 + dts.quarter.values - 1; ud, gdate = np.unique(dd, return_inverse=True); nd = len(ud); nsn = 36; NF = int(nid.max()) + 1
    def var_of(name, li, a):
        if name == "GARCH-t": return mu0 + sig * M.tq(a, nu0)
        if name == "GARCH-t with two multiples per stock": return A["mu"] + np.sqrt(A["v"]) * M.tq(a, A["nu"])
        if name == "the same, rescaled over 63 trading days": return A["mu"] + np.sqrt(np.where(r0, c63 * A["v"], A["v"])) * M.tq(a, A["nu"])
        if name == "the firm-only case": return B["mu"].astype(float) + np.sqrt(B["v"].astype(float)) * M.tq(a, B["nu"].astype(float))
        if name == "the model": return W["mu"].astype(float) + np.sqrt(W["v"].astype(float)) * M.tq(a, W["nu"].astype(float))
        if name == "the model with a leverage term": return K7["lev_%d" % li].astype(float)
        if name == "CAViaR without the date": return K9["cav_%d" % li].astype(float)
        if name == "CAViaR with the model's announcement variance": return K4["cavk_%d" % li].astype(float)
    NAMES = ["GARCH-t", "GARCH-t with two multiples per stock", "the same, rescaled over 63 trading days", "the firm-only case", "the model", "the model with a leverage term", "CAViaR without the date", "CAViaR with the model's announcement variance"]
    if len(sys.argv) > 1 and sys.argv[1] == "years":
        # ADDED AFTER THE RESULTS WERE SEEN (2026-12-27); no predictions. On the placebo calendars the season statistic has a
        # standard deviation of 1.33 and 1.38, not one, and Section 66's bootstrap in blocks of four quarters had given a
        # standard deviation 1.26 times that of single quarters: neighbouring seasons are not independent. This block
        # repeats parts a, c and d with the calendar year as the cluster (nine of them, Student-t with 8 degrees of freedom).
        yrc = (dts.year.values - 2016); ny = 9; cv = stats.t.ppf(0.975, ny - 1); ADD = {"note": "added after the results were seen; clusters are calendar years (nine), critical value Student-t with 8 degrees of freedom", "critical value": R(cv)}; rr = np.flatnonzero(r0)
        for li, a in enumerate(AL):
            o = {}; hm = (y <= var_of("the model", li, a)).astype(float); m0 = te & r0; mo = te & ro; zs = []
            for k in list(range(11, 51)) + list(range(-50, -10)):
                j = rr + k; j = j[(j >= 0) & (j < len(y))]; j = j[nid[j] == nid[j - k]]; P = np.zeros(len(y)); P[j] = 1.0; b, se = slope(hm[mo], P[mo], seas[mo], nsn, yrc[mo], ny); zs.append([b / se[1], b / se[2]])
            zs = np.array(zs); o["placebo calendars: standard deviation of the statistic, by season and by year"] = [R(zs[:, 0].std(), 2), R(zs[:, 1].std(), 2)]; o["placebo calendars: rejected at 5%, pct, by season and by year"] = [R(100 * np.mean(np.abs(zs[:, 0]) > stats.t.ppf(0.975, nsn - 1)), 1), R(100 * np.mean(np.abs(zs[:, 1]) > cv), 1)]; tab = {}
            for nm in NAMES:
                q = var_of(nm, li, a); ok = np.isfinite(q); hit = (y <= q).astype(float); m_ = m0 & ok; p, se, tt = pooled(hit[m_], a, seas[m_], nsn, yrc[m_], ny); tab[nm] = {"breached on reaction days, pct": R(100 * p, 3), "standard error by year, points": R(100 * se[2], 3), "statistic": R(tt, 2), "rejected at 5%": bool(abs(tt) > cv), "interval, pct": [R(100 * (p - cv * se[2]), 2), R(100 * (p + cv * se[2]), 2)]}
            o["pooled test by forecast, clusters of a year"] = tab; se_m = tab["the model"]["standard error by year, points"] / 100; o["breach rate on reaction days detected with 80% power, 1,830 stocks and nine years, pct"] = R(100 * (a + (cv + stats.t.ppf(0.8, ny - 1)) * se_m), 2)
            fn = os.path.join(UD, "r161rows.npz"); T10 = np.load(fn); row = T10["row"]; cls = T10["cls"]; Rr = T10["R"].astype(float); sA = cls == 0; t_ = {}
            for k in ("G10", "A10", "M10", "Ms", "Mg"):
                hit = (Rr <= T10[k][:, li].astype(float)).astype(float); p, se, tt = pooled(hit[sA], a, seas[row + 1][sA], nsn, yrc[row + 1][sA], ny); t_[k] = {"class A: breached, pct": R(100 * p, 3), "standard error by year, points": R(100 * se[2], 3), "statistic": R(tt, 2), "rejected at 5%": bool(abs(tt) > cv)}
            o["ten-day windows of class A, clusters of a year"] = t_; ADD["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
        json.dump(ADD, open(os.path.join(OUTD, "clusters_of_a_year.json"), "w"), indent=1); sys.exit(0)
    P3 = {"reaction days, 2016-2024": int((te & r0).sum()), "trading dates": int(len(np.unique(dd[te]))), "seasons": nsn}; rows = np.arange(len(y)); rr = np.flatnonzero(r0); rng = np.random.default_rng(162)
    for li, a in enumerate(AL):
        o = {}; hm = (y <= var_of("the model", li, a)).astype(float); m0 = te & r0
        # c. the pooled test on each forecast
        tab = {}
        for nm in NAMES:
            q = var_of(nm, li, a); ok = np.isfinite(q); hit = (y <= q).astype(float); row = {}
            for lab, m_ in (("reaction days", m0 & ok), ("days after", te & r1 & ok)): p, se, tt = pooled(hit[m_], a, gdate[m_], nd, seas[m_], nsn); row[lab] = {"breached, pct": R(100 * p, 3), "standard error, points: independent, by date, by season": [R(100 * s_, 3) for s_ in se], "statistic against the nominal rate (season, 35 degrees of freedom)": R(tt, 2), "rejected at 5%": bool(abs(tt) > stats.t.ppf(0.975, nsn - 1)), "days": int(m_.sum())}
            tab[nm] = row
        o["c. pooled test by forecast"] = tab
        # a. placebo calendars on the model's breaches
        zs = []; mo = te & ro
        for k in list(range(11, 51)) + list(range(-50, -10)):
            j = rr + k; j = j[(j >= 0) & (j < len(y))]; j = j[nid[j] == nid[j - k]]; P = np.zeros(len(y)); P[j] = 1.0; b, se = slope(hm[mo], P[mo], gdate[mo], nd, seas[mo], nsn); zs.append([b / s_ for s_ in se] + [b, P[mo].sum()])
        zs = np.array(zs); cv = (1.96, 1.96, stats.t.ppf(0.975, nsn - 1))
        o["a. placebo calendars (80), the model's breaches on ordinary days"] = {"rejected at 5%, pct of calendars: independent, by date, by season": [R(100 * np.mean(np.abs(zs[:, j_]) > cv[j_]), 1) for j_ in range(3)], "standard deviation of the statistic across calendars (one if the standard error is right)": [R(zs[:, j_].std(), 2) for j_ in range(3)], "mean of the statistic": [R(zs[:, j_].mean(), 2) for j_ in range(3)],
                                                                                 "placebo days per calendar, median": int(np.median(zs[:, 4])), "difference in breach rate, points: mean and standard deviation across calendars": [R(100 * zs[:, 3].mean(), 3), R(100 * zs[:, 3].std(), 3)]}
        # b. what the pooled test detects, by size of panel and years
        hs = np.zeros((NF, nsn)); ns_ = np.zeros((NF, nsn)); np.add.at(hs, (nid[m0], seas[m0]), hm[m0]); np.add.at(ns_, (nid[m0], seas[m0]), 1.0); det = {}
        def mde(sel, cols):
            hh = hs[np.ix_(sel, cols)].sum(0); nn = ns_[np.ix_(sel, cols)].sum(0); p = hh.sum() / nn.sum(); se = math.sqrt(float(((hh - p * nn) ** 2).sum())) / nn.sum(); G = len(cols); return a + (stats.t.ppf(0.975, G - 1) + stats.t.ppf(0.8, G - 1)) * se, nn.sum()
        for yrs, spans in ((9, [list(range(36))]), (3, [list(range(12 * j, 12 * j + 12)) for j in range(3)]), (1, [list(range(4 * j, 4 * j + 4)) for j in range(9)])):
            for N in (25, 50, 100, 250, 500, 1000, NF):
                v_ = [mde(rng.choice(NF, N, replace=False) if N < NF else np.arange(NF), cols) for cols in spans for _ in range(200 if N < NF else 1)]; det["%d years, %d stocks" % (yrs, N)] = {"breach rate on reaction days detected with 80% power, pct (median over panels)": R(100 * np.median([x[0] for x in v_]), 2), "as a multiple of the nominal rate": R(np.median([x[0] for x in v_]) / a, 2), "reaction days (median)": int(np.median([x[1] for x in v_]))}
        o["b. what the pooled test detects"] = det; P3["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps({k_: o[k_] for k_ in ("c. pooled test by forecast", "a. placebo calendars (80), the model's breaches on ordinary days")})))
    # d. ten days
    fn = os.path.join(UD, "r161rows.npz")
    if os.path.exists(fn):
        T10 = np.load(fn); row = T10["row"]; cls = T10["cls"]; Rr = T10["R"].astype(float); sA = cls == 0; g10 = gdate[row + 1]; s10 = seas[row + 1]; ten = {}
        for li, a in enumerate(AL):
            t_ = {}
            for k in ("G10", "Gs", "A10", "M10", "Ms", "Mg"):
                hit = (Rr <= T10[k][:, li].astype(float)).astype(float); p, se, tt = pooled(hit[sA], a, g10[sA], nd, s10[sA], nsn); pc, sec, ttc = pooled(hit[cls == 2], a, g10[cls == 2], nd, s10[cls == 2], nsn)
                t_[k] = {"class A: breached, pct": R(100 * p, 3), "standard error, points: independent, by date, by season": [R(100 * s_, 3) for s_ in se], "statistic against the nominal rate (season)": R(tt, 2), "class C: breached, pct, season standard error, statistic": [R(100 * pc, 3), R(100 * sec[2], 3), R(ttc, 2)]}
            ten["level %g%%" % (100 * a)] = t_
        P3["d. ten-day windows (r161)"] = ten; lg("ten days: %s" % json.dumps(ten))
    OUT["part III: the pooled test on the data"] = P3; OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r162/universe.json")
