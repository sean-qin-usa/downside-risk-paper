# r150: does the failure, and its repair, survive a stronger benchmark than GARCH-t?
#
# The first core finding is stated against a GARCH(1,1) with Student-t innovations: its 2.5% VaR is breached on
# 22.3% of reaction days. That benchmark has no leverage term and a symmetric distribution, and a reader can fairly
# ask whether a standard model with both would fail as badly, and whether the announcement variance still adds to
# it. This script fits, for each of the 1,830 stocks on data before 2016, a GJR-GARCH(1,1) (Glosten, Jagannathan
# and Runkle 1993) with the skewed Student-t of Hansen (1994), seven numbers per stock, and scores it from 2016 to
# 2024 in two forms:
#   B1  as it is used in practice: every day treated alike;
#   B2  with the model's announcement variance: the day's variance is the GJR variance times the multiple that the
#       paper's model gives that day (v / h of r127: one plus the announcement variance over the ordinary variance
#       on a reaction day, kappa_1 = 1.80 on the day after, one otherwise), and the squared return enters the GJR
#       recursion divided by that multiple, as in the model's own daily clock. The seven numbers are estimated
#       again with the multiples in place. The multiples themselves are not estimated again: they are the paper's,
#       built with the GARCH-t clocks. Scheduled days are therefore kept in the recursion at a reduced weight and
#       not left out of it.
# Reported against GARCH-t (r116) and the paper's model (r127): the gain in quantile loss with a Diebold-Mariano
# statistic (per-date means, Newey-West with ten lags), breach rates by type of day, and the model and B2 against
# B1. No Expected Shortfall is computed for the skewed forecasts.
#
# Known when this was written (2026-12-24): GARCH-t is breached on 22.27% and 17.03% of reaction days; the model
# gains 8.42% and 13.36% over it and is breached on 2.54% and 1.00%; five other designs given the announcement
# variance (r128) end at 2.5% to 3.2%. No model with a leverage term or a skewed distribution has been fitted to
# these stocks.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  W1. B1 lowers GARCH-t's loss by between 0.0% and 1.5% at 2.5% and by between -0.3% and 2.0% at 1%: leverage
#      and skewness are weak in single stocks.
#  W2. B1's VaR is breached on 20% to 24% of reaction days at 2.5% and on 15% to 19% at 1%: the failure is not
#      a matter of leverage or skewness.
#  W3. The paper's model, with its symmetric GARCH-t clock, lowers B1's loss by 7.0% to 8.6% at 2.5% and by 11.5%
#      to 13.6% at 1%, Diebold-Mariano statistic above 10 at both.
#  W4. B2 lowers B1's loss by 7.8% to 9.3% at 2.5% and by 12.5% to 14.5% at 1%, and is breached on 2.2% to 3.0% of
#      reaction days at 2.5% and on 0.8% to 1.3% at 1%.
#  W5. B2 is ahead of the paper's model by 0.0 to 1.5 points of GARCH-t's loss at 2.5%: what the stronger daily
#      clock gains on ordinary days carries over.
# What the outcome will mean. If W2 and W3 hold the first finding does not depend on the benchmark being a weak
# one, and the paper can say so with these numbers. If B1 is breached on under 15% of reaction days, or the model's
# gain over it is under 6%, part of what the paper attributes to the announcement date is leverage or skewness and
# the headline must be restated against B1. If W5 holds with a lead above 0.5 points, the paper should say that a
# practitioner does better with a GJR clock under the announcement variance than with ours.
# Code test before the run: R150_TEST=1 (40 stocks) checks the skewed-t (its density integrates to one, has mean
# zero and variance one, and its quantile inverts its distribution function, at three parameter pairs) and that
# with lambda = 0, the leverage term at zero and no multiples the filter and likelihood equal those of r122's
# GARCH-t. No number from it is a result. It passed (2026-12-24). Its output for those 40 stocks was seen before the
# full run and after the predictions above were written, which were not changed: B1 gains 0.6% and 1.1% over GARCH-t
# and is breached on 21.7% and 16.9% of reaction days; B2 is 0.8 and 1.5 points ahead of the model.
# Usage: python tools/r150_stronger_benchmark.py   (needs r116rows.npz and r127rows_wide.npz and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize, integrate
from scipy.special import gammaln
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r150"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); TEST = bool(os.environ.get("R150_TEST")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
CSRC = "void gjrfilt(const double* e, const double* s, int n, double om, double al, double de, double be, double h0, double* h){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double e2 = e[t] * e[t] / s[t]; c = om + (al + (e[t] < 0 ? de : 0.0)) * e2 + be * c; } }\n"
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r150_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so): src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.gjrfilt.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_void_p]; L.gjrfilt.restype = None; return L
LIB = _lib()
def gjr(e, s, om, al, de, be, h0): h = np.empty(len(e)); LIB.gjrfilt(e.ctypes.data, s.ctypes.data, len(e), om, al, de, be, h0, h.ctypes.data); return h
def sk_abc(nu, lam): c = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / np.sqrt(math.pi * (nu - 2)); a = 4 * lam * c * (nu - 2) / (nu - 1); return a, np.sqrt(1 + 3 * lam * lam - a * a), c
def sk_logpdf(z, nu, lam):   # Hansen (1994): mean zero, variance one
    a, b, c = sk_abc(nu, lam); w = (b * z + a) / np.where(z < -a / b, 1 - lam, 1 + lam); return np.log(b * c) - (nu + 1) / 2 * np.log1p(w * w / (nu - 2))
def sk_ppf(p, nu, lam):   # for p below (1 - lam) / 2, which holds for the two tail levels used here whenever |lam| < 0.9
    a, b, c = sk_abc(nu, lam); return ((1 - lam) * np.sqrt((nu - 2) / nu) * stats.t.ppf(p / (1 - lam), nu) - a) / b
def work(job):
    key, y, te, s = job
    try:
        ne = int((~te).sum()); v0 = float(np.var(y[:ne][s[:ne] == 1.0])); s = np.ascontiguousarray(s)
        def run(th): e = np.ascontiguousarray(y - th[0]); return e, gjr(e, s, th[1], th[2], th[3], th[4], v0) * s
        def nll(th):
            if th[1] <= 1e-10 or th[2] < 0 or th[2] + th[3] < 0 or th[4] < 0 or th[2] + 0.5 * th[3] + th[4] >= 0.9999 or th[5] <= 2.05 or th[5] > 200 or abs(th[6]) > 0.9: return 1e12
            e, v = run(th); return -float(np.sum(sk_logpdf(e[:ne] / np.sqrt(v[:ne]), th[5], th[6]) - 0.5 * np.log(v[:ne])))
        m = float(np.mean(y[:ne])); best = None
        for x0 in ([m, v0 * 0.03, 0.04, 0.05, 0.90, 6.0, 0.0], [m, v0 * 0.10, 0.08, 0.04, 0.80, 5.0, -0.02]):
            r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 9000, "maxfev": 9000, "xatol": 1e-5, "fatol": 1e-7})
            if best is None or r.fun < best.fun: best = r
        e, v = run(best.x); return key, dict(v=v.astype(np.float32), mu=float(best.x[0]), alpha=float(best.x[2]), delta=float(best.x[3]), beta=float(best.x[4]), nu=float(best.x[5]), lam=float(best.x[6]), ll=-float(best.fun))
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]
def fit(y, te, nid, s):
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = [(i, y[a:b].copy(), te[a:b].copy(), s[a:b].copy()) for i, (a, b) in enumerate(zip(st, en))]
    with Pool(T.NW) as pool: res = pool.map(work, jobs, chunksize=4)
    bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]; rep = lambda c: np.array([r[c] for k, r in res])[nid]
    return dict(v=np.concatenate([r["v"] for k, r in res]).astype(float), mu=rep("mu"), nu=rep("nu"), lam=rep("lam"), med={c: R(np.median([r[c] for k, r in res])) for c in ("alpha", "delta", "beta", "nu", "lam")}, share_delta_pos=R(100 * np.mean([r["delta"] > 0 for k, r in res]), 1), share_lam_neg=R(100 * np.mean([r["lam"] < 0 for k, r in res]), 1))
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    if TEST:
        keep = nid < 40; nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7))
        for n_, l_ in ((5.0, -0.2), (8.0, 0.15), (3.5, 0.0)):
            f = lambda z: np.exp(sk_logpdf(np.array([z]), n_, l_))[0]; a_, b_, _ = sk_abc(n_, l_); kink = -a_ / b_; I = lambda g: integrate.quad(g, -np.inf, kink, limit=200)[0] + integrate.quad(g, kink, np.inf, limit=200)[0]
            assert abs(I(f) - 1) < 1e-6 and abs(I(lambda z: z * f(z))) < 1e-6 and abs(I(lambda z: z * z * f(z)) - 1) < 1e-4, (n_, l_)
            for p in AL: assert abs(integrate.quad(f, -np.inf, float(sk_ppf(p, n_, l_)), limit=200)[0] - p) < 1e-6, (n_, l_, p)
        m = nid == 0; e = np.ascontiguousarray(y[m] - 0.05); ones = np.ones(m.sum()); hG = gjr(e, ones, 0.1, 0.08, 0.0, 0.9, 2.0); hT, _ = M.tcfilt(np.ascontiguousarray(e * e), np.full(m.sum(), 2, dtype=np.int8), np.zeros(m.sum()), 0.1, 0.08, 0.9, 1.0, 0.0, 2.0)
        assert np.allclose(hG, hT) and np.allclose(sk_logpdf(e / np.sqrt(hG), 6.0, 0.0) - 0.5 * np.log(hG), M.ldens(e, hG, 6.0)) and abs(sk_ppf(0.025, 6.0, 0.0) - M.tq(0.025, 6.0)) < 1e-10; lg("code test passed: the skewed-t and the filter")
    r0 = typ == 0; r1 = typ == 1; ro = typ == 2; s7 = np.where(ro, 1.0, v7 / h7); dm = T.dmf(dd); B1 = fit(y, te, nid, np.ones(len(y))); lg("B1 fitted: %s" % json.dumps(B1["med"])); B2 = fit(y, te, nid, s7); lg("B2 fitted: %s" % json.dumps(B2["med"]))
    G0, N1, N2, MD = "GARCH-t", "B1: GJR-GARCH with a skewed t", "B2: B1 with the model's announcement variance", "the model"; K = (G0, N1, N2, MD); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", ro))
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (W1-W5)", "stock-days scored": int(te.sum()), "median parameters and shares of stocks, pct": {N1: {**B1["med"], "leverage term positive": B1["share_delta_pos"], "skewness parameter negative": B1["share_lam_neg"]}, N2: {**B2["med"], "leverage term positive": B2["share_delta_pos"], "skewness parameter negative": B2["share_lam_neg"]}}, "the model's multiple on reaction days: mean, median": [R(s7[te & r0].mean()), R(np.median(s7[te & r0]))]}
    for a in AL:
        Q = {G0: mu + sig * M.tq(a, nu), N1: B1["mu"] + np.sqrt(B1["v"]) * sk_ppf(a, B1["nu"], B1["lam"]), N2: B2["mu"] + np.sqrt(B2["v"]) * sk_ppf(a, B2["nu"], B2["lam"]), MD: mu7 + np.sqrt(v7) * M.tq(a, nu7)}; L = {k: M.pin(y, q, a) for k, q in Q.items()}; tot = L[G0][te].sum(); o = {}
        o["gain over GARCH-t, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (1 - L[k][te].sum() / tot), 2), dm(L[G0] - L[k], te)] for k in K[1:]}
        o["gain over B1, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (1 - L[k][te].sum() / L[N1][te].sum()), 2), dm(L[N1] - L[k], te)] for k in (N2, MD)}
        o["B2 ahead of the model, points of GARCH-t's loss (Diebold-Mariano)"] = [R(100 * (L[MD][te].sum() - L[N2][te].sum()) / tot, 3), dm(L[MD] - L[N2], te)]
        o["B2 ahead of the model by type of day, points of GARCH-t's loss"] = {lab: R(100 * (L[MD][te & c_].sum() - L[N2][te & c_].sum()) / tot, 3) for lab, c_ in CELL[1:]}
        o["breach, pct"] = {k: {lab: R(100 * (y <= Q[k])[te & c_].mean(), 2) for lab, c_ in CELL} for k in K}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
