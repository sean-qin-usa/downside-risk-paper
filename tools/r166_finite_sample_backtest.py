# r166_finite_sample_backtest.py -- WHAT THE DATE TEST CAN ESTABLISH IN A SAMPLE OF FINITE LENGTH: A CORRECTION AND THREE STATEMENTS.
#
# Why. Sections 82 and 83 measured a backtest by the noncentrality a day of data adds to its statistic, and from it
# said that the test on the two date terms needs "a year and a half" of daily returns for 80% power against GARCH-t.
# That number rests on a chi-squared approximation in a sample that holds six reports, and the alternative is not a
# local one: the breach probability on a reaction day is 21%, not a little above 2.5%. An enumeration on 30 December,
# outside the record, checked it: with 390 days and six reports the usual cutoff rejects a true null 9.4% of the
# time and a false one 64.6%; held to 5% the same statistic has 54% power. The sentence was wrong and is withdrawn
# here; this run puts exact statements in its place and takes them to the data.
#
# Three statements, none of which needs a large sample.
#  S1 (an exact test). Fix the calendar. If the breach probability is the same on every day, whatever its value, and
#     the breaches are exchangeable, then given the total number of breaches K the counts on reaction days, days
#     after and other days are multivariate hypergeometric. The test that rejects when the tables with a statistic
#     at least as large as the observed one have conditional probability of at most 5% has size at most 5% at every
#     sample length and every breach rate. It is the test of the two date terms with the breach rate left free.
#     With reaction days against all other days and one side it is Fisher's test, whose randomized form is uniformly
#     most powerful among unbiased tests of two binomial rates.
#  S2 (the most any backtest can do, at any length). Let a test of size alpha be any function of the breaches and of
#     variables known the evening before, and let it have power pi against breach probabilities p_t. Then
#         sum over days of E[ kl(p_t, p) ]  >=  pi log(pi / alpha) + (1 - pi) log((1 - pi) / (1 - alpha)),
#     kl(a, b) = a log(a / b) + (1 - a) log((1 - a) / (1 - b)), the expectation under the alternative (the chain
#     rule for relative entropy and the data-processing inequality; with fixed p_t the inequality with the two
#     measures exchanged holds as well). For p_t near p, kl(p_t, p) is (p_t - p)^2 / (2 p (1 - p)): half the
#     noncentrality of Section 83, which is its local form. On a reaction day at 21.4% against 2.5% the
#     noncentrality is 1.47 and twice the relative entropy 0.58: the approximation overstates what a reaction day
#     tells a test by a factor of two and a half.
#  S3 (sufficiency). When p_t takes one value on each kind of day, the three counts are sufficient for the breach
#     sequence, so no test of the sequence does better than the best test of the three counts; that best test, for a
#     stated alternative, is the likelihood-ratio test, and its power is computed below by enumeration.
#
# What is done.
#  PART I, no data. The static mixture of Section 82 (innovation with 5.7 degrees of freedom, the Student-t that
#   likelihood converges to, reaction-day multiple 2, 9.42 or 20, day-after multiple 1.84), a report every 63 days,
#   2 to 48 reports (half a year to twelve). By enumeration of the three counts: size and power of (a) the two date
#   terms with the usual chi-squared cutoff, (b) the same statistic held to 5% by randomizing, (c) the exact
#   conditional test of S1, (d) Fisher's one-sided test on reaction days, (e) the three-instrument quadratic form
#   with the breach rate held at p, which is Section 83's test, and (f) the likelihood-ratio test for the stated
#   alternative, held to 5%; the number of reports at which each first has 80% power; and the least number of
#   reports S2 allows. The stated 1,600 years for unconditional coverage is recomputed.
#  PART II, the 1,830 stocks, stored forecasts, nothing estimated. On the first 1, 2, 3, 5 and 9 years of 2016 to
#   2024: the share of stocks for which each of (a), (c), (d) rejects GARCH-t, the firm-only form and the model.
#   Beside it what the model predicts: 400 breach sequences per stock drawn from the model's own probability that
#   GARCH-t's VaR is breached (Remark 1, parameters from before 2016), and 400 with the nominal probability on
#   every day; the rejection rates of the same tests on both; the power of the test that knows p_t (the likelihood
#   ratio, its cutoff from the 400 null sequences); the power the noncentrality would give; and S2's bound per
#   stock. Last, Section 83's shares with the breach rate left free (the centred share), since the paper's date
#   test leaves it free and Section 83's quadratic form did not.
#
# What the code test showed (R166_TEST=1; no stored forecast read): at 390 days and six reports the enumeration
# gives 9.36% and 64.60% for the usual cutoff, 54.42% held to 5% and 59.40% for the likelihood ratio, the numbers
# of the earlier check; the exact conditional test's size is below 5% at every length tried, as S1 says. The test
# and a timing check were run after the predictions below were written and before they were committed, and printed
# the power of the exact conditional test and of Fisher's test at 2, 5, 6, 9, 14, 20 and 48 reports (at 14: 76.5%
# and 78.0%; at 20: 88.8% and 85.3%), which bears on F1 and F2. Nothing in the predictions was changed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-30). Known beforehand: the results note to Section 85; the
# enumeration named above (multiple 9.42, 2.5%: at 756 days and 12 reports size 7.0%, power 80.4%, held to 5%
# 77.0%, likelihood ratio 81.6%; at 2,250 days 5.8%, 98.9%, 98.8%, 99.3%; at 1% and 1,000 days 9.4%, 88.3%, 83.0%,
# 86.1%); and the exact conditional test on all nine years (GARCH-t rejected for 85.7% of stocks at 2.5% and 81.9%
# at 1%, the firm-only form 11.7% and 9.5%, the model 8.8% and 6.2%; with the usual cutoff 87.6% and 88.0%, 15.9%
# and 17.9%, 11.9% and 13.1%). Not computed in any form: the power of the exact conditional test or of Fisher's in
# the static mixture, S2's bound, anything on a window shorter than nine years, and what the model predicts there.
#  F1. Multiple 9.42. The exact conditional test first has 80% power at 13 to 18 reports at 2.5% (3.25 to 4.5
#      years) and at 15 to 22 at 1%; the likelihood-ratio test at 11 or 12 at 2.5%.
#  F2. Fisher's one-sided test on reaction days gets there with 1 to 4 fewer reports than the two-term exact test,
#      at both levels.
#  F3. S2 allows 80% power at 5% size with no fewer than 6 to 8 reports at 2.5%, and the likelihood-ratio test
#      needs at most twice S2's number.
#  F4. The stocks, GARCH-t, exact conditional test at 2.5%: rejected for 20% to 38% of stocks on the first year,
#      40% to 58% on two, 52% to 70% on three and 68% to 82% on five. At 1% each share is 3 to 12 points lower.
#  F5. The model's draws predict each of F4's eight shares within 8 points.
#  F6. The model itself is rejected by the exact conditional test for 3% to 8% of stocks at each of the four
#      shorter lengths at 2.5% and 2% to 8% at 1%; the usual cutoff rejects it more often at every length, by at
#      least 2 points.
#  F7. With the nominal probability on every day and the stocks' own calendars the usual cutoff rejects 6% to 11%
#      at one to three years at 2.5% and 7% to 14% at 1%; the exact conditional test never more than 5% (S1; a
#      check of the code) and at least 2.5% from three years on at the 2.5% level.
#  F8. The test that knows p_t has 4 to 14 points more power than the exact date test at two years and under 6
#      points more at five (2.5%).
#  F9. The power the noncentrality gives for the two date terms is at least 10 points above the exact conditional
#      test's simulated power at one and at two years, and within 4 points at nine.
# How to read it. F1 gives the number that replaces "a year and a half". If F5 holds, the model's account of
# GARCH-t's breaches predicts what a backtest finds in a short sample as well as in the long one, and the paper can
# state power from the model; if it fails by more than 8 points the power statements are given from the data alone.
# F8 is the finite-sample form of Section 83's 90%: if the gap at five years is above 6 points, the date terms leave
# more on the table than the projection said.
#
# ADDED AFTER THE RUN WAS SEEN (2026-12-30; no predictions). F8 compared the test that knows p_t, whose cutoff is
# simulated and whose size is therefore 5%, with the exact date test, whose size on these calendars is 1.6% to 3.6%.
# Part of the gap F8 found is that difference in size. `python tools/r166_finite_sample_backtest.py held` gives the
# date statistic the same treatment as the oracle (cutoff from the 400 null sequences on the stock's own calendar)
# and writes held_to_size.json: the two tests at one size.
#
# Usage: python tools/r166_finite_sample_backtest.py      (needs r116rows.npz, r122rows.npz, r127rows_wide.npz)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
from scipy import stats
from scipy.special import stdtr, gammaln
import r122_model_final_form as M
import r162_backtest_on_the_schedule as P
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r166"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NW = int(os.environ.get("R166_WORKERS", "14")); B = int(os.environ.get("R166_DRAWS", "400")); NY = (1, 2, 3, 5, 9)
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None
tq = lambda a, nu: stats.t.ppf(a, nu) / math.sqrt(nu / (nu - 2)); C2 = stats.chi2.ppf(0.95, 2); C3 = stats.chi2.ppf(0.95, 3); C1 = stats.chi2.ppf(0.95, 1)
lch = lambda n, x: gammaln(n + 1) - gammaln(x + 1) - gammaln(n - x + 1); kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b)); klb = kl
def cond_pv(a, b, c, K):   # S1: for K breaches in a + b + c days, the conditional p-value of every table (x0, x1); ties exact (integer score)
    x0 = np.arange(min(a, K) + 1, dtype=np.int64)[:, None]; x1 = np.arange(min(b, K) + 1, dtype=np.int64)[None, :]; x2 = K - x0 - x1; ok = (x2 >= 0) & (x2 <= c); z = np.clip(x2, 0, c)
    pr = np.where(ok, np.exp(lch(a, x0) + lch(b, x1) + lch(c, z) - lch(a + b + c, K)), 0.0); sc = np.where(ok, x0 * x0 * (b * c) + x1 * x1 * (a * c) + z * z * (a * b), -1); f = sc.ravel(); o = np.argsort(-f, kind="stable"); fs = f[o]; cs = np.cumsum(pr.ravel()[o])
    pv = np.empty(len(f)); pv[o] = cs[np.searchsorted(-fs, -fs, side="right") - 1]; return pv.reshape(sc.shape)
def held(stat, null, alt, size=0.05):   # reject the largest values of stat, randomizing on the boundary so that the size is exact; returns the power
    s = np.round(stat.ravel(), 9); o = np.argsort(-s, kind="stable"); r = s[o]; nm, am = null.ravel()[o], alt.ravel()[o]; edge = r[min(np.searchsorted(np.cumsum(nm), size), len(r) - 1)]; ab, eq = r > edge, r == edge; fr = (size - nm[ab].sum()) / max(nm[eq].sum(), 1e-300); return float(am[ab].sum() + min(max(fr, 0.0), 1.0) * am[eq].sum())
def enum(days, n, p, alt):   # the three counts by enumeration: n reaction days, n days after, the rest
    ns = (n, n, days - 2 * n); top = int(max(stats.binom.isf(1e-13, ns[2], p), stats.binom.isf(1e-13, ns[2], alt[2]))) + 1; X = np.ogrid[0:n + 1, 0:n + 1, 0:top + 1]; null = alt_ = 1.0; llr = 0.0
    for m, x, q in zip(ns, X, alt): null = null * stats.binom.pmf(x, m, p); alt_ = alt_ * stats.binom.pmf(x, m, q); llr = llr + x * math.log(q / p) + (m - x) * math.log((1 - q) / (1 - p))
    K = X[0] + X[1] + X[2]; ph = K / days; ex = sum(m * (x / m - ph) ** 2 for x, m in zip(X, ns)); w2 = np.divide(ex, ph * (1 - ph), out=np.zeros(ex.shape), where=(ph > 0) & (ph < 1)); w3 = sum(m * (x / m - p) ** 2 for x, m in zip(X, ns)) / (p * (1 - p))
    pv = np.ones(K.shape); x0 = np.arange(n + 1)[:, None]; x1 = np.arange(n + 1)[None, :]
    for k in range(0, 2 * n + top + 1):
        t = cond_pv(n, n, ns[2], k); x2 = k - x0[:t.shape[0]] - x1[:, :t.shape[1]]; ok = (x2 >= 0) & (x2 <= top); i0, i1 = np.nonzero(ok); pv[i0, i1, x2[i0, i1]] = t[i0, i1]
    fi = stats.hypergeom.sf(X[0] - 1, days, K, n); o = {"size and power, pct: the usual cutoff": [null[w2 > C2].sum(), alt_[w2 > C2].sum()], "the same statistic held to 5%: power": held(w2, null, alt_), "the exact conditional test": [null[pv <= 0.05].sum(), alt_[pv <= 0.05].sum()], "Fisher's one-sided test on reaction days": [null[fi <= 0.05].sum(), alt_[fi <= 0.05].sum()],
         "three instruments with the rate held at p, usual cutoff": [null[w3 > C3].sum(), alt_[w3 > C3].sum()], "the same held to 5%: power": held(w3, null, alt_), "the likelihood-ratio test for this alternative, held to 5%: power": held(llr, null, alt_)}
    return {k: ([R(100 * x, 2) for x in v] if isinstance(v, list) else R(100 * v, 2)) for k, v in o.items()}
def mix(k0, a, nu=5.7, k1=1.84, sh=0.0156):   # the static mixture's three breach probabilities for the Student-t that likelihood converges to (Section 82, Part I)
    comp = [(sh, k0), (sh, k1), (1 - 2 * sh, 1.0)]; sc, nuf = P.pseudo_true(nu, comp); q = sc * P.tq(a, nuf); return [float(P.ucdf(q / math.sqrt(k), nu)) for _, k in comp]
def part1(grid):
    out = {}
    for k0 in (9.42, 2.0, 20.0):
        for a in AL:
            alt = mix(k0, a); row = {"breach probability, pct: reaction day, day after, other days": [R(100 * x, 3) for x in alt]}; I1 = kl(np.array(alt), a) @ np.array([1, 1, 61]); I0 = kl(a, np.array(alt)) @ np.array([1, 1, 61]); need = max(klb(0.8, 0.05) / I1, klb(0.05, 0.8) / I0)
            row["S2: relative entropy per report cycle (63 days), alternative against null and null against alternative"] = [R(I1, 4), R(I0, 4)]; row["S2: least reports for 80% power at 5% size"] = R(need, 2); row["twice the relative entropy of a reaction day against its noncentrality"] = [R(2 * float(kl(alt[0], a)), 3), R((alt[0] - a) ** 2 / (a * (1 - a)), 3)]
            pb = sh_all(alt); d = (pb - a) ** 2 / (a * (1 - a)); row["unconditional coverage: all-day breach rate, pct; years for 80% power at 5% by its noncentrality"] = [R(100 * pb, 3), R(stats.ncx2.ppf(0.5, 1, 1) * 0 + nc80(1) / d / 252, 0)]; dd = ((alt[0] - pb) ** 2 + (alt[1] - pb) ** 2 + 61 * (alt[2] - pb) ** 2) / 63 / (pb * (1 - pb)); row["the two date terms: years for 80% power at 5% by their noncentrality (the withdrawn calculation)"] = R(nc80(2) / dd / 252, 2)
            by = {}; first = {}
            for n in grid:
                e = enum(63 * n, n, a, alt); by[str(n)] = e
                for k, v in e.items():
                    pw = v[1] if isinstance(v, list) else v
                    if k not in first and pw >= 80: first[k] = n
            row["by number of reports (63 days each)"] = by; row["reports at which power first reaches 80%"] = {k: first.get(k) for k in e}; out["multiple %g, level %g%%" % (k0, 100 * a)] = row; lg("part I, multiple %g, %g%%: probabilities %s, S2 %s, first at 80%% %s" % (k0, 100 * a, row["breach probability, pct: reaction day, day after, other days"], row["S2: least reports for 80% power at 5% size"], row["reports at which power first reaches 80%"]))
    return out
sh_all = lambda alt, sh=0.0156: sh * alt[0] + sh * alt[1] + (1 - 2 * sh) * alt[2]
def nc80(df):   # the noncentrality at which a chi-squared test at 5% has 80% power
    from scipy.optimize import brentq
    c = stats.chi2.ppf(0.95, df); return brentq(lambda d: stats.ncx2.sf(c, df, d) - 0.8, 0.1, 60)
def tests(X, ns, cache):   # rows of counts on the three kinds of day -> rejections by the usual cutoff, the exact conditional test and Fisher's one-sided test
    a, b, c = ns; T = a + b + c; K = X.sum(1); p = K / T; ex = (X * X / np.maximum(ns, 1)).sum(1) - K * K / T; w = np.divide(ex, p * (1 - p), out=np.zeros(len(K)), where=(p > 0) & (p < 1)); cv = np.zeros(len(K), bool)
    for k in np.unique(K):
        k = int(k)
        if k not in cache: cache[k] = cond_pv(a, b, c, k)
        m = K == k; cv[m] = cache[k][X[m, 0], X[m, 1]] <= 0.05
    return w > C2, cv, stats.hypergeom.sf(X[:, 0] - 1, T, K, a) <= 0.05
def one(job):
    i, y, typ, te, F, seed = job; rng = np.random.default_rng(seed); out = {}; tt = typ[te]; n = len(tt); G = np.column_stack([tt == 0, tt == 1, tt == 2]).astype(np.float32); yy = y[te]
    for a in AL:
        mu0, sig, nu0 = F["GARCH-t"]; qG = mu0 + sig * tq(a, nu0); muM, sM, nuM = F["the model"]; pM = np.clip(stdtr(nuM, (qG - muM) / sM * math.sqrt(nuM / (nuM - 2)))[te], 1e-9, 1 - 1e-9); u = pM - a
        hit = {k: (y <= c + s * tq(a, v))[te] for k, (c, s, v) in F.items()}; HA = (rng.random((B, n)) < pM).astype(np.float32); HN = (rng.random((B, n)) < a).astype(np.float32); l1 = np.log(pM / a); l0 = np.log((1 - pM) / (1 - a)); dl = (l1 - l0).astype(np.float32); o = {}
        for N in NY:
            m = n if N == 9 else min(252 * N, n); ns = G[:m].sum(0).astype(np.int64)
            if ns[0] < 1 or ns[1] < 1 or (N < 9 and m < 252 * N): continue
            cache = {}; w = {"days": int(m), "reports": int(ns[0])}
            for k, h in hit.items(): w[k] = [bool(x[0]) for x in tests((h[:m].astype(np.float32) @ G[:m])[None, :].astype(np.int64), ns, cache)]
            XA = (HA[:, :m] @ G[:m]).astype(np.int64); XN = (HN[:, :m] @ G[:m]).astype(np.int64); w["alt"] = [float(x.mean()) for x in tests(XA, ns, cache)]; w["null"] = [float(x.mean()) for x in tests(XN, ns, cache)]
            SA = HA[:, :m] @ dl[:m]; SN = HN[:, :m] @ dl[:m]; w["oracle"] = float((SA > np.quantile(SN, 0.95)).mean()); gm = (G[:m] * u[:m, None]).sum(0) / ns; ub = float(u[:m].mean()); pb = a + ub; w["nc"] = float((ns * (gm - ub) ** 2).sum() / (pb * (1 - pb))); w["info"] = float(kl(pM[:m], a).sum())
            w["centred"] = [float((ns * (gm - ub) ** 2).sum()), float(((u[:m] - ub) ** 2).sum()), float((ns * gm ** 2).sum()), float((u[:m] ** 2).sum()), float(m * ub * ub)]; o[N] = w
        out[a] = o
    return out
def wstat(X, ns):   # the statistic of the two date terms with the rate left free
    T = ns.sum(); K = X.sum(1); p = K / T; ex = (X * X / np.maximum(ns, 1)).sum(1) - K * K / T; return np.divide(ex, p * (1 - p), out=np.zeros(len(K)), where=(p > 0) & (p < 1))
def one_held(job):   # added after the run: the date statistic and the oracle, both with the cutoff from the null draws
    i, y, typ, te, F, seed = job; rng = np.random.default_rng(seed); out = {}; tt = typ[te]; n = len(tt); G = np.column_stack([tt == 0, tt == 1, tt == 2]).astype(np.float32)
    for a in AL:
        mu0, sig, nu0 = F["GARCH-t"]; qG = mu0 + sig * tq(a, nu0); muM, sM, nuM = F["the model"]; pM = np.clip(stdtr(nuM, (qG - muM) / sM * math.sqrt(nuM / (nuM - 2)))[te], 1e-9, 1 - 1e-9); HA = (rng.random((B, n)) < pM).astype(np.float32); HN = (rng.random((B, n)) < a).astype(np.float32); dl = (np.log(pM / a) - np.log((1 - pM) / (1 - a))).astype(np.float32); o = {}
        for N in NY:
            m = n if N == 9 else min(252 * N, n); ns = G[:m].sum(0).astype(np.int64)
            if ns[0] < 1 or ns[1] < 1 or (N < 9 and m < 252 * N): continue
            WA = wstat((HA[:, :m] @ G[:m]).astype(np.int64), ns); WN = wstat((HN[:, :m] @ G[:m]).astype(np.int64), ns); SA = HA[:, :m] @ dl[:m]; SN = HN[:, :m] @ dl[:m]; o[N] = [float((WA > np.quantile(WN, 0.95)).mean()), float((SA > np.quantile(SN, 0.95)).mean()), float((WN > np.quantile(WN, 0.95)).mean())]
        out[a] = o
    return out
if __name__ == "__main__":
    if os.environ.get("R166_TEST"):
        e = enum(390, 6, 0.025, mix(9.42, 0.025)); lg("code test, 390 days and 6 reports: %s" % json.dumps(e))
        for n in (2, 5, 9, 14): e = enum(63 * n, n, 0.025, mix(9.42, 0.025)); lg("code test, %d reports: exact conditional size and power %s, Fisher %s" % (n, e["the exact conditional test"], e["Fisher's one-sided test on reaction days"]))
        sys.exit(0)
    HELD = len(sys.argv) > 1 and sys.argv[1] == "held"
    OUT = {"universe": "Part I: no data. Part II: the 1,830 stocks and rows of r116; stored forecasts; windows are the first 1, 2, 3, 5 and 9 years of 2016-2024", "predictions_written_before_the_run": "see the script header (F1-F9)", "draws per stock": B}
    if not HELD: OUT["part I: the static mixture, by enumeration"] = part1(list(range(2, 49)))
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); Q = np.load(os.path.join(UD, "r122rows.npz")); nid = Z["nid"].astype(np.int64); NF = int(nid.max()) + 1; cut = np.searchsorted(nid, np.arange(NF + 1)); Z = {k: Z[k] for k in ("y", "typ", "te", "sig", "mu", "nu")}; W = {k: W[k] for k in ("v", "mu", "nu")}; Q = {k: Q[k] for k in ("v", "mu", "nu")}; f = lambda A_, k, s: A_[k][s].astype(float); lg("rows read")
    jobs = [(i, f(Z, "y", s), Z["typ"][s], Z["te"][s], {"GARCH-t": (float(Z["mu"][s][0]), f(Z, "sig", s), float(Z["nu"][s][0])), "the firm-only form": (float(Q["mu"][s][0]), np.sqrt(f(Q, "v", s)), float(Q["nu"][s][0])), "the model": (float(W["mu"][s][0]), np.sqrt(f(W, "v", s)), float(W["nu"][s][0]))}, 166000 + i) for i in range(NF) for s in (slice(cut[i], cut[i + 1]),)]
    if HELD:
        with Pool(NW) as pool: res = pool.map(one_held, jobs, chunksize=8)
        O2 = {"note": "added after the main run was seen; no predictions. For each stock 400 breach sequences from the model's probability that GARCH-t's VaR is breached and 400 with the nominal probability; both tests take their cutoff from the null sequences, so both have size 5% up to the ties of a discrete statistic (third number)"}
        for a in AL: O2["level %g%%" % (100 * a)] = {"first %d year%s" % (N, "" if N == 1 else "s"): dict(zip(("power of the two date terms, pct", "power of the test that knows p_t, pct", "the date terms' rejection rate on the null draws, pct"), [R(100 * np.mean([x[a][N][j] for x in res if N in x[a]]), 2) for j in range(3)])) for N in NY}
        json.dump(O2, open(os.path.join(OUTD, "held_to_size.json"), "w"), indent=1); print(json.dumps(O2, indent=1)); sys.exit(0)
    with Pool(NW) as pool: res = pool.map(one, jobs, chunksize=8)
    TN = ("the usual cutoff", "the exact conditional test", "Fisher's one-sided test on reaction days"); P2 = {}
    for a in AL:
        o = {}
        for N in NY:
            r_ = [x[a][N] for x in res if N in x[a]]; w = {"stocks": len(r_), "median days and reports": [int(np.median([x["days"] for x in r_])), int(np.median([x["reports"] for x in r_]))]}
            for k in ("GARCH-t", "the firm-only form", "the model"): w["stocks rejected at 5%, pct: " + k] = {t: R(100 * np.mean([x[k][j] for x in r_]), 2) for j, t in enumerate(TN)}
            w["what the model predicts for GARCH-t (draws from its own breach probability), pct rejected"] = {t: R(100 * np.mean([x["alt"][j] for x in r_]), 2) for j, t in enumerate(TN)}; w["with the nominal probability on every day, pct rejected"] = {t: R(100 * np.mean([x["null"][j] for x in r_]), 2) for j, t in enumerate(TN)}
            w["power of the test that knows p_t (likelihood ratio, cutoff from the null draws), pct"] = R(100 * np.mean([x["oracle"] for x in r_]), 2); w["power the noncentrality gives the two date terms, mean over stocks, pct"] = R(100 * np.mean(stats.ncx2.sf(C2, 2, np.maximum([x["nc"] for x in r_], 1e-12))), 2)
            info = np.array([x["info"] for x in r_]); days = np.array([x["days"] for x in r_]); w["S2: relative entropy per year, median stock and quartiles"] = [R(q, 3) for q in np.quantile(info / days * 252, (0.5, 0.25, 0.75))]; w["S2: share of stocks for which 80% power at 5% size is ruled out in this window, pct"] = R(100 * np.mean(info < klb(0.8, 0.05)), 2)
            cs = np.array([x["centred"] for x in r_]).sum(0); w["share of the bound the date terms reach, pct: rate left free (centred); rate held at p (Section 83's)"] = [R(100 * cs[0] / cs[1], 2), R(100 * cs[2] / cs[3], 2)]; w["the constant's share with the rate held at p, pct"] = R(100 * cs[4] / cs[3], 2); o["first %d year%s" % (N, "" if N == 1 else "s")] = w
            lg("%g%%, %d years: GARCH-t %s | predicted %s | model %s | null %s | oracle %s | noncentrality %s" % (100 * a, N, list(w["stocks rejected at 5%, pct: GARCH-t"].values()), list(w["what the model predicts for GARCH-t (draws from its own breach probability), pct rejected"].values()), list(w["stocks rejected at 5%, pct: the model"].values()), list(w["with the nominal probability on every day, pct rejected"].values()), w["power of the test that knows p_t (likelihood ratio, cutoff from the null draws), pct"], w["power the noncentrality gives the two date terms, mean over stocks, pct"]))
        P2["level %g%%" % (100 * a)] = o
    OUT["part II: the stocks"] = P2; json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("written")
