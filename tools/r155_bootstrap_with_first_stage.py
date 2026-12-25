# r155: the parameter bootstrap with every stock's daily clock estimated again in each draw.
#
# The intervals of the model's six pooled numbers (r132, and r153 in blocks of four quarters) take the 1,830 daily
# clocks as known: only the weights of the reaction days change from draw to draw. The clocks are themselves
# estimated, five numbers per stock, on the same years, and a draw that leaves out 2008 would have given every stock
# a different clock. This script repeats the whole estimation in each draw. The 42 quarters before 2016 are drawn
# in circular blocks of four (r153's rule and seeds); every row before 2016, ordinary days included, is weighted
# by the number of times its quarter was drawn; and the passes of the paper's routine are run with those weights:
#   A   each stock's GARCH-t with two multiples of its own, by weighted likelihood;
#   B   the firm-only announcement clock on A's daily clocks, and kappa_1;
#   C   each stock's GARCH-t given B's announcement variance and kappa_1;
#   D   the firm-only clock on C's daily clocks, kappa_1, then the model's five numbers on C's daily clocks;
#   S   each stock's GARCH-t given that announcement variance and kappa_1;
#   M   the model's five numbers and kappa_1 on S's daily clocks.
# The recursions run over the actual history in every draw; only the weights change. Each fit in a draw starts
# from the full-sample estimate of the same pass (one Nelder-Mead run, the tolerances of the paper's routine); the
# full-sample estimates themselves are computed here first by the paper's routine (two cold starts per stock) and
# must reproduce the paper's numbers. A stock's mean ordinary variance, which scales the model's scale term, is
# the weighted mean in each draw. A stock whose rows before 2016 have a total weight under 250 in a draw (a short
# history none of whose quarters were drawn often enough) keeps its full-sample clock in that draw; the share of
# stock-draws where that happens is reported.
# For each draw the script also estimates the six numbers with the clocks held at their full-sample values (what
# r153 did), so that the two can be compared draw by draw. Reported for each number: the standard deviation and
# the 2.5% and 97.5% points with the clocks estimated again and with them fixed, the ratio of the two standard
# deviations, and the correlation across draws.
#
# Known when this was written (2026-12-24): estimates theta 3.10, phi 0.113, rho 0.876, gamma 0.471, lambda 0.0042,
# kappa_1 1.80. With clocks fixed and blocks of four quarters (r153, 1,000 draws) the standard deviations are 1.16,
# 0.0206, 0.0246, 0.0457, 0.00137 and 0.0507, and 0.00511 for phi + rho; the 95% intervals are gamma 0.381 to
# 0.556, phi + rho 0.975 to 0.995, lambda 0.00087 to 0.00637, kappa_1 1.705 to 1.902. Estimated again each year
# from 2015 to 2023 (r147) gamma stays between 0.44 and 0.48.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  F1. The first stage is second-order for the pooled numbers. For each of theta, phi, rho, gamma, lambda and
#      phi + rho the standard deviation with the clocks estimated again is between 0.75 and 1.4 times the standard
#      deviation with the clocks fixed, on the same draws. Each clock rests on about 2,600 days, and its error is
#      averaged over 1,830 stocks.
#  F2. For kappa_1 the ratio is between 0.6 and 1.3. kappa_1 is a ratio of the day after's variance to the clock's,
#      and a clock fitted to the same drawn quarters moves with the numerator.
#  F3. With the clocks estimated again the 95% intervals are: gamma inside 0.33 to 0.60 and excluding 0 and 1;
#      phi + rho inside 0.970 to 0.997; lambda with a 2.5% point above 0.0005; kappa_1 inside 1.65 to 1.95.
#  F4. Across draws the estimate with the clocks estimated again and the one with them fixed have a correlation
#      above 0.8 for gamma, lambda and phi + rho: most of the sampling variation comes from the announcement days
#      and not from the clocks.
# What the outcome will mean. If F1 to F3 hold, the intervals printed in the paper stand and the paper can say that
# estimating the first stage again in each draw does not change them materially, with these ratios. If a ratio is
# above 1.4, the paper prints the intervals of this script for that number in place of r153's.
# Code test before the run: R155_MAXN=40 R155_BOOT=3 (40 stocks, three draws) checks that the code runs and that a
# draw with every quarter weighted once returns the full-sample estimate; no number from it is a result (the
# pooled numbers of 40 stocks are not the paper's). It passed (2026-12-24); its output for those 40 stocks and
# three draws was seen after the predictions above were written, and nothing was changed after it but the number
# of draws: a draw takes about twelve minutes on one core, so 160 are run and not 1,000.
# Usage: python tools/r155_bootstrap_with_first_stage.py     (needs r116rows.npz under data/panels/crsp_universe/ and gcc; about two and a half hours on sixteen cores)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r155"); os.makedirs(OUTD, exist_ok=True); BL = 4; NB = int(os.environ.get("R155_BOOT", "160")); MAXN = int(os.environ.get("R155_MAXN", "0")); NW = int(os.environ.get("R155_WORKERS", "15")); WMIN = 250.0
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); G = {}; NMO = {"maxiter": 6000, "maxfev": 6000, "xatol": 1e-5, "fatol": 1e-7}

def fit_stock(i, J, k1, w, x0):   # r122's per-stock fit (M.work) with row weights; J: the stock's rows of the announcement variance, or None (pass A); x0 None: its two cold starts; else one run from x0
    s, e = G["cut"][i], G["cut"][i + 1]; y = G["y"][s:e]; typ = G["typ"][s:e]; ne = int(G["ne"][i]); v0 = float(G["v0"][i]); A = J is None; Jc = G["zero"][:e - s] if A else np.ascontiguousarray(J); ww = None if w is None else w[s:s + ne]
    def run(th): ee = y - th[0]; return (ee,) + (M.tcfilt(np.ascontiguousarray(ee * ee), typ, Jc, th[1], th[2], th[3], 1.0 + th[6], th[5], v0) if A else M.tcfilt(np.ascontiguousarray(ee * ee), typ, Jc, th[1], th[2], th[3], k1, -1.0, v0))
    def nll(th):
        if th[1] <= 1e-10 or th[2] < 0 or th[3] < 0 or th[2] + th[3] >= 0.9999 or th[4] <= 2.05 or th[4] > 200 or (A and (th[5] < 0 or th[6] <= -0.9 or th[5] > 80 or th[6] > 80)): return 1e12
        ee, h, v = run(th); l = M.ldens(ee[:ne], v[:ne], th[4]); return -float(l.sum() if ww is None else ww @ l)
    if x0 is None:
        m = float(np.mean(y[:ne])); best = None
        for st in ([m, v0 * 0.03, 0.07, 0.90, 6.0], [m, v0 * 0.10, 0.10, 0.80, 5.0]):
            r = optimize.minimize(nll, st + ([6.0, 0.8] if A else []), method="Nelder-Mead", options=NMO)
            if best is None or r.fun < best.fun: best = r
        x = best.x
    elif ww is not None and ww.sum() < WMIN: x = x0
    else: x = optimize.minimize(nll, x0, method="Nelder-Mead", options=NMO).x
    ee, h, v = run(x); return x, h
def base_job(a): i, J, k1 = a; return fit_stock(i, J, k1, None, None)
def stage(J, k1, w, X0, pool=None):   # every stock; returns the clock by row (h, centre, degrees of freedom) and the parameters
    N = G["N"]; cut = G["cut"]
    Js = lambda i: None if J is None else J[cut[i]:cut[i + 1]]; res = pool.map(base_job, [(i, Js(i), k1) for i in range(N)], chunksize=4) if pool is not None else [fit_stock(i, Js(i), k1, w, X0[i]) for i in range(N)]
    X = np.array([r[0] for r in res]); h = np.concatenate([r[1] for r in res]); nid = G["nid"]; return h, X[:, 0][nid], X[:, 4][nid], X
def mkclock(h, mu, nu, w):   # the announcement clock on these daily clocks; with weights, the stock's mean ordinary variance is the weighted mean
    clk = G["Clock"](h, mu, nu)
    if w is not None:
        m = G["opre"]; num = np.bincount(G["nid"][m], w[m] * h[m], G["N"]); den = np.bincount(G["nid"][m], w[m], G["N"]); clk.SB = np.ascontiguousarray(np.where(den > 0, num / np.maximum(den, 1e-12), clk.SB)); clk.lr = np.ascontiguousarray(np.log(clk.hh / clk.SB[G["fi"]]))
    return clk
def wfit(clk, wr, k, p0):   # the announcement clock's numbers (k = 3: firm-only; 5: the model) by weighted likelihood from p0
    PRE = G["PRE"]; e = clk.e[PRE]; nn = clk.nn[PRE]; q0 = list(p0[:3]) + ([p0[3], math.log(p0[4])] if k == 5 else [])
    def unp(q): return (q[0], q[1], q[2], q[3], math.exp(q[4])) if k == 5 else (q[0], q[1], q[2], 0.0, 0.0)
    def neg(q):
        p = unp(q)
        if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.9995 or abs(p[3]) > 1.5 or p[4] > 0.2: return 1e12
        J, _ = clk.path(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])); l = M.ldens(e, (clk.hh + J)[PRE], nn); return -float(l.sum() if wr is None else wr @ l)
    r = optimize.minimize(neg, q0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 8000, "maxfev": 8000}); return tuple(float(v) for v in unp(r.x))
def wk1(clk, w):
    m1 = G["m1"]; yy = G["y"][m1] - clk.cen[m1]; hh = clk.h[m1]; nn = clk.nu[m1]; w1 = 1.0 if w is None else w[m1]
    return float(optimize.minimize_scalar(lambda c: -float((w1 * M.ldens(yy, hh * float(c), nn)).sum()), bounds=(0.5, 6.0), method="bounded").x)
def passes(w, B, pool=None):   # the paper's routine; w None and B None: the full-sample estimate by cold starts
    cold = B is None; wr = None if w is None else w[G["rs"]][G["PRE"]]; X0 = (lambda k: None) if cold else (lambda k: B[k])
    hA, muA, nuA, XA = stage(None, 1.0, w, X0("XA"), pool); CA = mkclock(hA, muA, nuA, w)
    if cold: pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85))
    else: pB = wfit(CA, wr, 3, B["pB"])
    JB, _, _ = CA.rows(pB); kB = wk1(CA, w); del CA, hA
    hC, muC, nuC, XC = stage(JB, kB, w, X0("XC"), pool); CC = mkclock(hC, muC, nuC, w)
    if cold: pD, _ = CC.fit(False, False, pB[:3]); p3, _ = CC.fit(True, True, pD[:3])
    else: pD = wfit(CC, wr, 3, B["pD"]); p3 = wfit(CC, wr, 5, B["p3"])
    kD = wk1(CC, w); J3, _, _ = CC.rows(p3); del CC, hC
    hS, muS, nuS, XS = stage(J3, kD, w, X0("XS"), pool); C5 = mkclock(hS, muS, nuS, w)
    if cold: p5, _ = C5.fit(True, True, p3[:3])
    else: p5 = wfit(C5, wr, 5, B["p5"])
    k5 = wk1(C5, w); return dict(XA=XA, XC=XC, XS=XS, pB=tuple(pB), pD=tuple(pD), p3=tuple(p3), p5=tuple(p5), kD=kD, k5=k5, C5=C5)
def draw(seed):
    nq = G["nq"]
    if seed < 0: wq = np.ones(nq)
    else: rng = np.random.default_rng(seed); st = rng.integers(0, nq, -(-nq // BL)); seq = ((st[:, None] + np.arange(BL)[None, :]) % nq).ravel()[:nq]; wq = np.bincount(seq, minlength=nq).astype(float)
    w = wq[G["qrow"]] * G["pre"]; B = G["B"]; t1 = time.time(); R = passes(w, B); wr = w[G["rs"]][G["PRE"]]; pF = wfit(B["C5"], wr, 5, B["p5"]); kF = wk1(B["C5"], w); kept = float(np.mean(np.add.reduceat(w, G["cut"][:-1]) < WMIN))
    return list(R["p5"]) + [R["k5"]] + list(pF) + [kF] + list(R["pD"][:3]) + [R["kD"], kept, time.time() - t1]

if __name__ == "__main__":
    LIB = C7._lib(); nid, dd, typ, te, y = T.load()
    if MAXN: m = nid < MAXN; nid, dd, typ, te, y = nid[m], dd[m], typ[m], te[m], y[m]
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; N = int(nid.max()) + 1; cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]
    Clock, gd, nrs = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); rr = np.flatnonzero(r0); rs = rr[np.argsort(dd[rr], kind="stable")]; PRE = pre[rs]; fi = nid[rs].astype(np.int32)
    q = pd.to_datetime(dd.astype("int64"), unit="D").to_period("Q"); qn = q.year.values * 4 + q.quarter.values - 1; uq = np.unique(qn[pre]); qrow = np.minimum(np.searchsorted(uq, qn), len(uq) - 1); ne = np.array([int(pre[cut[i]:cut[i + 1]].sum()) for i in range(N)])
    v0 = np.array([float(np.var(y[cut[i]:cut[i] + ne[i]][typ[cut[i]:cut[i] + ne[i]] == 2])) for i in range(N)])
    G.update(y=y, typ=typ, nid=nid, cut=cut, ne=ne, v0=v0, zero=np.zeros(int(np.diff(cut).max())), N=N, Clock=Clock, opre=o & pre, fi=fi, rs=rs, PRE=PRE, m1=pre & r1, pre=pre.astype(float), qrow=qrow, nq=len(uq)); lg("%d stocks, %d rows, %d quarters before 2016, %d reaction days in them" % (N, len(y), len(uq), int(PRE.sum())))
    with Pool(NW) as pool: B = passes(None, None, pool)
    full = list(B["p5"]) + [B["k5"]]; lg("full-sample estimate by the paper's routine: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f; firm-only %s, kappa_1 %.3f" % (tuple(full) + ([round(v, 4) for v in B["pD"][:3]], B["kD"])))
    if not MAXN: assert abs(full[0] - 3.10) < 0.03 and abs(full[1] - 0.113) < 0.002 and abs(full[2] - 0.876) < 0.002 and abs(full[3] - 0.471) < 0.003 and abs(full[4] - 0.0042) < 0.0001 and abs(full[5] - 1.80) < 0.01, "the full-sample estimate does not reproduce the paper's"
    G["B"] = B; one = draw(-1); lg("a draw with every quarter once: %s (%.0f s)" % ([float("%.5g" % v) for v in one[:6]], one[-1])); tol = [0.03, 0.002, 0.002, 0.004, 0.0001, 0.01]; assert MAXN or all(abs(a_ - b_) < t_ for a_, b_, t_ in zip(one[:6], full, tol)), "a draw with every quarter once does not return the full-sample estimate"
    with Pool(NW) as pool: BS = np.array(pool.map(draw, range(5000, 5000 + NB), chunksize=1))
    names = ["theta", "phi", "rho", "gamma", "lambda", "kappa_1"]
    def cols(Z): c = {n: Z[:, i] for i, n in enumerate(names)}; c["phi + rho"] = Z[:, 1] + Z[:, 2]; c["half-life of the level in announcements"] = math.log(2) / Z[:, 4]; return c
    CF, CX = cols(BS[:, :6]), cols(BS[:, 6:12]); st = lambda v: {"standard deviation": float("%.3g" % v.std(ddof=1)), "2.5%": float("%.4g" % np.quantile(v, 0.025)), "median": float("%.4g" % np.median(v)), "97.5%": float("%.4g" % np.quantile(v, 0.975))}
    OUT = {"universe": "the 1,830 stocks of r116; every row before 2016 weighted by the number of times its quarter was drawn; the paper's estimation passes repeated in each draw from the full-sample estimates", "predictions_written_before_run": "see the script header (F1-F4)", "replications": NB, "quarters": int(len(uq)), "block length in quarters": BL,
           "full-sample estimate": {n: float("%.5g" % v) for n, v in zip(names, full)}, "a draw with every quarter once": {n: float("%.5g" % v) for n, v in zip(names, one[:6])}, "share of stock-draws that kept the full-sample clock (total weight under 250)": round(float(BS[:, 16].mean()), 4), "mean seconds per draw": round(float(BS[:, 17].mean()), 0),
           "by parameter": {n: {"clocks estimated again": st(CF[n]), "clocks fixed, same draws": st(CX[n]), "ratio of standard deviations": round(float(CF[n].std(ddof=1) / CX[n].std(ddof=1)), 2), "correlation across draws": round(float(np.corrcoef(CF[n], CX[n])[0, 1]), 3)} for n in CF},
           "the firm-only case, clocks estimated again": {n: st(BS[:, 12 + i]) for i, n in enumerate(("theta", "phi", "rho", "kappa_1"))}}
    lg(json.dumps(OUT))
    if not MAXN and NB >= 100: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
