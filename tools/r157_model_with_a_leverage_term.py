# r157: the model with a leverage term in its daily clock.
#
# Two results say that the model's daily clock, a symmetric GARCH-t, is not the best one. A GJR-GARCH with a skewed
# t that is handed the model's variance multiples is ahead of the model by 1.0 and 1.5 points of GARCH-t's loss
# (r150), and the asymmetric CAViaR with the model's announcement variance, the two scheduled days kept in its
# recursion, is ahead of the model by 0.87% of its loss at 2.5% (r154). Neither says what the model itself would be
# with an asymmetric clock: in r150 the multiples were the ones estimated on the symmetric clocks and the
# distribution was changed as well. This script estimates the model again by the paper's own routine with one more
# number per stock, the leverage term of Glosten, Jagannathan and Runkle (1993), in the ordinary variance:
#     h[t+1] = omega + (alpha + delta 1{e[t] < 0}) e[t]^2 / s[t] + beta h[t],
# where s[t] is the day's variance multiple (one on an ordinary day), exactly as in the model's daily clock; the
# innovations stay Student-t, so the VaR and the Expected Shortfall keep their forms. Everything else is the
# paper's routine, pass by pass (r127, r155): each stock's clock with two multiples of its own; the firm-only
# announcement clock on those clocks and kappa_1; the clocks again given that announcement variance; the firm-only
# clock, kappa_1 and the model's five numbers on them; the clocks again; the five numbers and kappa_1 on those.
# Each stock's fit has the paper's two cold starts with the leverage term at 0.05 and 0.04 (r150's values) and a
# third start at the stock's symmetric estimate of the same pass with the leverage term at zero. The routine is
# first run with the leverage term fixed at zero, which must reproduce the paper's estimates and the model's
# forecasts. Estimated before 2016, scored 2016 to 2024, on the 1,830 stocks.
# Compared with: GARCH-t (r116); the model (r127); the GJR-GARCH with a skewed t and the model's multiples (r150,
# fitted again here with r150's code); CAViaR with the model's announcement variance and the scheduled days kept in
# (r154); the trees with the model's announcement variance (r140). The forecasts are stored (r157rows.npz) for a
# further run of the model confidence set (r145), whose predictions are in that script's header.
#
# Known when this was written (2026-12-25): the model gains 8.42% and 13.36% over GARCH-t and is breached on 2.54%
# and 1.00% of reaction days; its numbers are theta 3.10, phi 0.113, rho 0.876, gamma 0.471, lambda 0.0042,
# kappa_1 1.80. r150's GJR with a skewed t and the model's multiples gains 9.42% and 14.82% (1.006 and 1.468
# points ahead of the model, Diebold-Mariano 2.65 and 2.60, all on ordinary days), is breached on 2.66% and 1.08% of
# reaction days, and has a median alpha of 0.030, leverage term 0.075 (positive for 97.9% of stocks) and skewness
# parameter 0.009. CAViaR kept in gains 9.22% and 13.51%, so by arithmetic r150's forecast is 0.20 and 1.31 points
# ahead of it; no test of that difference has been run. The trees with the announcement variance are 1.75% and
# 2.57% of the model's loss ahead of the model (6.7 and 7.1). On two intraday daily clocks the five numbers
# re-estimated changed little (r135).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  H1. Leverage is general: the leverage term is positive for more than 95% of stocks, with a median between 0.05
#      and 0.10, and the median alpha is between 0.02 and 0.045.
#  H2. The announcement clock does not depend on the daily clock under it. Estimated on the clocks with a leverage
#      term: gamma between 0.40 and 0.54, phi + rho between 0.975 and 0.995, lambda between 0.0025 and 0.0065,
#      kappa_1 between 1.72 and 1.88, theta between 2.3 and 4.2.
#  H3. The VaR is breached on 2.3% to 2.9% of reaction days at 2.5% and on 0.85% to 1.2% at 1%.
#  H4. The model with a leverage term is ahead of the model by 0.7 to 1.3 points of GARCH-t's loss at 2.5% and by
#      0.9 to 1.8 at 1%, with Diebold-Mariano statistics above 2 at both; all but 0.05 points of each is on ordinary
#      days. Leverage, and not skewness, is most of what r150's forecast gained: this forecast is within 0.3
#      points of r150's at 2.5% and within 0.6 at 1%.
#  H5. It is not behind CAViaR with the announcement variance at either level (statistic above -1): the difference
#      at 2.5% is between -0.3 and +0.5 points with a statistic under 2 in absolute value, and at 1% it is ahead by
#      0.5 to 1.7 points with a statistic between 1.0 and 3.5. On reaction days the two differ by less than 0.05
#      points at both levels.
#  H6. It is behind the trees with the model's announcement variance by 0.3 to 1.0 points at 2.5% and by 0.2 to
#      1.2 at 1%.
# What the outcome will mean. If H2 and H3 hold, the announcement clock sits on an asymmetric daily clock
# unchanged, and what the leverage term adds (H4) is added on other days than the ones the date repairs. If H5
# holds, CAViaR's lead over the model is the lead of an asymmetric recursion over a symmetric one and not a
# property of modelling the quantile directly, and the paper can say that the model with a leverage term is level
# with the best published design given the date. If this forecast is behind CAViaR with a statistic below -2 at
# 2.5%, that reading is wrong and the paper keeps the sentence that CAViaR is ahead. Whether the paper's model
# should carry the leverage term is not decided by this script: it reports the variant.
# Code test before the run: R157_MAXN=40 (40 stocks) checks that with the leverage term at zero the filter equals
# r122's and that the code runs through; no number from it is a result (pooled numbers of 40 stocks are not the
# paper's), and with R157_MAXN set the comparisons with the stored forecasts are not printed. It passed
# (2026-12-25). Its output was seen after the predictions above were written, which were not changed: on those 40
# stocks the five numbers and kappa_1 are 4.85, 0.127, 0.862, 0.397, 0.0096 and 1.54 with the leverage term and
# 4.83, 0.129, 0.858, 0.387, 0.0093 and 1.52 with it at zero; the median alpha and leverage term are 0.033 and
# 0.074, and the leverage term is positive for all 40. No forecast was scored.
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-25; no predictions). The leverage term's gain over the model had the
# predicted size and Diebold-Mariano statistics of 1.93 and 1.77, below the 2 predicted, which says the daily
# differences are unusually variable. `python tools/r157_model_with_a_leverage_term.py years` reads the stored
# forecasts and reports, by calendar year, the share of three differences in loss over 2016 to 2024: the model
# with a leverage term against the model, CAViaR with the announcement variance (r154) against the model, and the
# model with a leverage term against CAViaR; and the first two again without 2020. Written to by_year.json.
# Usage: python tools/r157_model_with_a_leverage_term.py
#        (needs r116rows, r127rows_wide, r154rows and r140q under data/panels/crsp_universe/, and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r157"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R157_MAXN", "0")); NW = int(os.environ.get("R157_WORKERS", "14")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
NMO = {"maxiter": 9000, "maxfev": 9000, "xatol": 1e-5, "fatol": 1e-7}
CSRC = "void gjfilt(const double* e, const signed char* typ, const double* J, int n, double om, double al, double de, double be, double k1, double d0, double h0, double* h, double* v){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double s = typ[t] == 0 ? (d0 >= 0 ? 1.0 + d0 : 1.0 + J[t] / c) : (typ[t] == 1 ? k1 : 1.0); v[t] = s * c; c = om + (al + (e[t] < 0 ? de : 0.0)) * e[t] * e[t] / s + be * c; } }\n"
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r157_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so): src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.gjfilt.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_double] * 7 + [ctypes.c_void_p] * 2; L.gjfilt.restype = None; return L
LIB = _lib()
def gjfilt(e, typ, J, om, al, de, be, k1, d0, h0): n = len(e); h = np.empty(n); v = np.empty(n); LIB.gjfilt(e.ctypes.data, typ.ctypes.data, J.ctypes.data, n, om, al, de, be, k1, d0, h0, h.ctypes.data, v.ctypes.data); return h, v
tes = lambda a, nu: -(stats.t.pdf(stats.t.ppf(a, nu), nu) / a) * (nu + stats.t.ppf(a, nu) ** 2) / (nu - 1) * np.sqrt((nu - 2) / nu)   # expected shortfall of a Student-t with unit variance
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
def work(job):   # one stock's daily clock. J None: pass A (two multiples of its own); else the announcement variance by row. lev: the leverage term is free. xs: the symmetric estimate of the same pass (a third start), or None
    key, y, typ, te, J, k1, lev, xs = job
    try:
        ne = int((~te).sum()); typ = np.ascontiguousarray(typ.astype(np.int8)); v0 = float(np.var(y[:ne][typ[:ne] == 2])); A = J is None; Jc = np.zeros(len(y)) if A else np.ascontiguousarray(J.astype(float)); nb = 6 if lev else 5
        def full(th): return (th[0], th[1], th[2], th[3], th[4], (th[5] if lev else 0.0)) + ((th[nb], th[nb + 1]) if A else (-1.0, k1 - 1.0))   # mu, omega, alpha, beta, nu, delta, d0, kappa_1 - 1
        def run(th): mu, om, al, be, nu, de, d0, kk = full(th); e = np.ascontiguousarray(y - mu); return (e,) + gjfilt(e, typ, Jc, om, al, de, be, 1.0 + kk, d0, v0)
        def nll(th):
            mu, om, al, be, nu, de, d0, kk = full(th)
            if om <= 1e-10 or al < 0 or al + de < 0 or be < 0 or al + 0.5 * de + be >= 0.9999 or nu <= 2.05 or nu > 200 or (A and (d0 < 0 or kk <= -0.9 or d0 > 80 or kk > 80)): return 1e12
            e, h, v = run(th); return -float(np.sum(M.ldens(e[:ne], v[:ne], nu)))
        m = float(np.mean(y[:ne])); tail = [6.0, 0.8] if A else []; best = None
        starts = [[m, v0 * 0.03, 0.04, 0.90, 6.0, 0.05], [m, v0 * 0.10, 0.08, 0.80, 5.0, 0.04]] if lev else [[m, v0 * 0.03, 0.07, 0.90, 6.0], [m, v0 * 0.10, 0.10, 0.80, 5.0]]; starts = [s + tail for s in starts]
        if lev and xs is not None: starts.append(list(xs[:5]) + [0.0] + list(xs[5:]))
        for x0 in starts:
            r = optimize.minimize(nll, x0, method="Nelder-Mead", options=NMO if lev else {"maxiter": 6000, "maxfev": 6000, "xatol": 1e-5, "fatol": 1e-7})
            if best is None or r.fun < best.fun: best = r
        e, h, v = run(best.x); f = full(best.x); return key, dict(h=h, x=np.array(best.x), mu=f[0], alpha=f[2], beta=f[3], nu=f[4], delta=f[5], ll=-float(best.fun))
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]
def stage(D, J, k1, lev, XS, pool):
    y, typ, te, nid, cut = D; jobs = [(i, y[s:e], typ[s:e], te[s:e], None if J is None else J[s:e], k1, lev, None if XS is None else XS[i]) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))]
    res = pool.map(work, jobs, chunksize=4); bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]; rep = lambda c: np.array([r[c] for k, r in res])[nid]
    return dict(h=np.concatenate([r["h"] for k, r in res]), mu=rep("mu"), nu=rep("nu"), X=[r["x"] for k, r in res], ll=float(sum(r["ll"] for k, r in res)), med={c: R(np.median([r[c] for k, r in res])) for c in ("alpha", "delta", "beta", "nu")}, pos=R(100 * np.mean([r["delta"] > 0 for k, r in res]), 1))
def routine(D, Clock, lev, SYM, pool):   # the paper's passes; SYM: the symmetric run's per-stock estimates by pass, for the third start
    y, typ, te, nid, cut = D; r0 = typ == 0; r1 = typ == 1; xs = (lambda k: SYM[k]) if SYM else (lambda k: None)
    A = stage(D, None, 1.0, lev, xs("A"), pool); CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); kB = CA.kappa1()
    C = stage(D, JB, kB, lev, xs("C"), pool); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); JD, _, _ = CC.rows(pD); kD = CC.kappa1(); vD = np.where(r0, C["h"] + JD, np.where(r1, kD * C["h"], C["h"])); p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3)
    S = stage(D, J3, kD, lev, xs("S"), pool); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, md = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"]))
    return dict(mu=S["mu"], nu=S["nu"], h=S["h"], v=v5, p5=p5, k5=k5, pD=pD, kD=kD, firm=(C["mu"], vD, C["nu"]), med=S["med"], pos=S["pos"], ll_clock=S["ll"], X={"A": A["X"], "C": C["X"], "S": S["X"]})
def years():
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K4 = np.load(os.path.join(UD, "r154rows.npz")); K7 = np.load(os.path.join(UD, "r157rows.npz")); dd, te = Z["d"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7 = (W[k].astype(float) for k in ("v", "mu", "nu")); dm = T.dmf(dd); yr = dd.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    OUT = {"note": "added after the results of the main run were seen; no predictions. Loss differences 2016-2024 by calendar year, from the stored forecasts", "pairs": ["the model with a leverage term ahead of the model", "CAViaR with the model's announcement variance (kept in) ahead of the model", "the model with a leverage term ahead of CAViaR"]}
    for li, a in enumerate(AL):
        L0 = M.pin(y, mu + sig * M.tq(a, nu), a); LM = M.pin(y, mu7 + np.sqrt(v7) * M.tq(a, nu7), a); LL = M.pin(y, K7["lev_%d" % li].astype(float), a); LC = M.pin(y, K4["cavk_%d" % li].astype(float), a); tot = L0[te].sum(); o = {}
        for lab, d in ((OUT["pairs"][0], LM - LL), (OUT["pairs"][1], LM - LC), (OUT["pairs"][2], LC - LL)):
            by = {int(k): R(100 * d[te & (yr == k)].sum() / tot, 3) for k in range(2016, 2025)}; x = te & (yr != 2020)
            o[lab] = {"points of GARCH-t's loss (Diebold-Mariano)": [R(100 * d[te].sum() / tot, 3), dm(d, te)], "by year, points": by, "share of the total in 2020, pct": R(100 * by[2020] / (100 * d[te].sum() / tot), 1), "without 2020: points of GARCH-t's loss over all years (Diebold-Mariano on the other years)": [R(100 * d[x].sum() / tot, 3), dm(d, x)], "without 2020: percent of GARCH-t's loss in those years": R(100 * d[x].sum() / L0[x].sum(), 3)}
        o["share of GARCH-t's loss that falls in 2020, pct"] = R(100 * L0[te & (yr == 2020)].sum() / tot, 1); OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    json.dump(OUT, open(os.path.join(OUTD, "by_year.json"), "w"), indent=1); lg("wrote by_year.json")
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "years": years(); sys.exit(0)
    ALIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); keep = np.ones(len(y), bool)
    if MAXN: keep = nid < MAXN; nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7))
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; D = (y, typ, te, nid, cut); r0 = typ == 0; r1 = typ == 1; ro = typ == 2; dm = T.dmf(dd)
    m = nid == 0; e = np.ascontiguousarray(y[m] - 0.05); Jt = np.where(typ[m] == 0, 3.0, 0.0); hG, vG = gjfilt(e, typ[m], Jt, 0.1, 0.08, 0.0, 0.9, 1.8, -1.0, 2.0); hT, vT = M.tcfilt(np.ascontiguousarray(e * e), typ[m], Jt, 0.1, 0.08, 0.9, 1.8, -1.0, 2.0); assert np.allclose(hG, hT) and np.allclose(vG, vT)
    hG, vG = gjfilt(e, typ[m], Jt, 0.1, 0.08, 0.0, 0.9, 1.8, 5.0, 2.0); hT, vT = M.tcfilt(np.ascontiguousarray(e * e), typ[m], Jt, 0.1, 0.08, 0.9, 1.8, 5.0, 2.0); assert np.allclose(hG, hT) and np.allclose(vG, vT); lg("code test passed: with the leverage term at zero the filter equals r122's (%d stocks, %d rows)" % (int(nid.max()) + 1, len(y)))
    Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0)
    with Pool(NW) as pool:
        S0 = routine(D, Clock, False, None, pool); lg("leverage term fixed at zero: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f; clocks %s" % (*S0["p5"], S0["k5"], S0["med"]))
        if not MAXN:
            assert abs(S0["p5"][0] - 3.10) < 0.03 and abs(S0["p5"][1] - 0.113) < 0.002 and abs(S0["p5"][2] - 0.876) < 0.002 and abs(S0["p5"][3] - 0.471) < 0.003 and abs(S0["p5"][4] - 0.0042) < 0.0001 and abs(S0["k5"] - 1.80) < 0.01, "the routine does not reproduce the paper's estimates"
            dev = float(np.quantile(np.abs(S0["v"][te] / v7[te] - 1), 0.99)); assert dev < 0.01, "the routine does not reproduce the model's forecasts (%.4f)" % dev; lg("the model's stored variances reproduced: 99th percentile of the relative difference %.5f" % dev)
        S1 = routine(D, Clock, True, S0["X"], pool); lg("with the leverage term: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f; clocks %s, leverage term positive for %.1f%% of stocks" % (*S1["p5"], S1["k5"], S1["med"], S1["pos"]))
    num = lambda S: {"theta": R(S["p5"][0]), "phi": R(S["p5"][1], 4), "rho": R(S["p5"][2], 4), "phi + rho": R(S["p5"][1] + S["p5"][2], 4), "gamma": R(S["p5"][3], 4), "lambda": R(S["p5"][4], 5), "half-life of the level in announcements": R(math.log(2) / S["p5"][4], 0), "kappa_1": R(S["k5"]), "firm-only case: theta, phi, rho, kappa_1": [R(S["pD"][0]), R(S["pD"][1], 4), R(S["pD"][2], 4), R(S["kD"])], "median daily clock": S["med"], "log-likelihood of the daily clocks' last pass, all rows before 2016": R(S["ll_clock"], 0)}
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (H1-H6)", "stock-days scored": int(te.sum()), "the routine with the leverage term fixed at zero (must reproduce the paper)": num(S0), "the model with a leverage term": {**num(S1), "leverage term positive, pct of stocks": S1["pos"]}}
    if MAXN: lg("test run on %d stocks ends here: %s" % (MAXN, json.dumps(OUT["the model with a leverage term"]))); sys.exit(0)
    import r150_stronger_benchmark as G5
    T.NW = NW; s7 = np.where(ro, 1.0, v7 / h7); B2 = G5.fit(y, te, nid, s7); lg("r150's GJR with a skewed t and the model's multiples fitted again: %s" % json.dumps(B2["med"])); K4 = np.load(os.path.join(UD, "r154rows.npz")); TQ = np.load(os.path.join(UD, "r140q.npz"))
    G0, MD, LV, FL, SK, CV, TJ = "GARCH-t", "the model", "the model with a leverage term", "the firm-only case with a leverage term", "GJR with a skewed t and the model's multiples (r150)", "CAViaR with the model's announcement variance, scheduled days kept in (r154)", "trees on the robust scale with the model's announcement variance, calendar inputs"
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", ro)); SAVE = {}
    for li, a in enumerate(AL):
        tq = lambda n: M.tq(a, n); fm, fv, fn = S1["firm"]
        Q = {G0: mu + sig * tq(nu), MD: mu7 + np.sqrt(v7) * tq(nu7), LV: S1["mu"] + np.sqrt(S1["v"]) * tq(S1["nu"]), FL: fm + np.sqrt(fv) * tq(fn), SK: B2["mu"] + np.sqrt(B2["v"]) * G5.sk_ppf(a, B2["nu"], B2["lam"]), CV: K4["cavk_%d" % li].astype(float)}
        L = {k: M.pin(y, q, a) for k, q in Q.items()}; tj = np.full(len(y), np.nan); tj[te] = TQ["%s|%s" % (TJ, a)].astype(float); L[TJ] = M.pin(y, tj, a); tot = L[G0][te].sum(); o = {}; SAVE["lev_%d" % li] = Q[LV].astype(np.float32); SAVE["sk_%d" % li] = Q[SK].astype(np.float32)
        o["gain over GARCH-t, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (1 - L[k][te].sum() / tot), 2), dm(L[G0] - L[k], te)] for k in (MD, LV, FL, SK, CV, TJ)}
        def ahead(k):   # the model with a leverage term against forecast k, points of GARCH-t's loss, positive: the model with a leverage term has the lower loss
            return {lab: [R(100 * (L[k][te & c_].sum() - L[LV][te & c_].sum()) / tot, 3), dm(L[k] - L[LV], te & c_)] for lab, c_ in CELL}
        o["the model with a leverage term ahead of, points of GARCH-t's loss (Diebold-Mariano), by type of day"] = {k: ahead(k) for k in (MD, SK, CV, TJ, FL)}
        o["breach, pct"] = {k: {lab: R(100 * (y <= Q[k])[te & c_].mean(), 2) for lab, c_ in CELL} for k in Q}
        ES = {MD: mu7 + np.sqrt(v7) * tes(a, nu7), LV: S1["mu"] + np.sqrt(S1["v"]) * tes(a, S1["nu"])}; ok = te & (ES[MD] < 0) & (ES[LV] < 0); FZ = {k: fz0(y, Q[k], ES[k], a) for k in ES}
        o["joint loss for VaR and ES (FZ0): mean, the model and the model with a leverage term; Diebold-Mariano (positive: the leverage term has the lower loss); rows used"] = [R(FZ[MD][ok].mean(), 4), R(FZ[LV][ok].mean(), 4), dm(FZ[MD] - FZ[LV], ok), int(ok.sum())]
        o["shortfall ratio (mean loss beyond the VaR over the mean forecast shortfall), the model with a leverage term"] = {lab: R(float(y[te & c_ & (y <= Q[LV])].mean() / ES[LV][te & c_ & (y <= Q[LV])].mean())) for lab, c_ in CELL}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); np.savez_compressed(os.path.join(UD, "r157rows.npz"), **SAVE); lg("wrote the result file and the stored forecasts")
