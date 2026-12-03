# r132: standard errors for the pooled parameters of the announcement variance.
#
# The paper reports (theta, phi, rho, gamma, lambda) and kappa_1 without standard errors, because the pooled likelihood
# treats reaction days as independent across firms and reporting seasons cluster them in time. Here: a sandwich
# estimator with the scores summed within clusters, V = H^-1 B H^-1, where H is minus the Hessian of the pooled
# log-likelihood of reaction-day returns before 2016 and B the sum over clusters of the outer product of the cluster's
# score. Two clusterings: the calendar date (about 2,500 dates) and the calendar quarter (44 quarters, which is few,
# and makes the second set of standard errors noisy; a factor G/(G-1) is applied). For comparison the standard errors
# from H alone (independence) are reported.
#   - The model (r127, second run): five parameters on the daily clocks of the last pass (r127rows_wide.npz).
#   - The firm-only case (r122): three parameters on its own daily clocks (r122rows.npz).
#   - kappa_1: the same for the likelihood of the days after, one parameter.
# Scores and the Hessian are numerical (central differences; the announcement recursion has a floor at zero, so the
# likelihood is piecewise smooth, and the calculation is repeated with steps twice as large as a check).
# What these standard errors are not: the daily clocks (five numbers per stock) are taken as known, so the first-step
# estimation error is not in them; and the estimate is polished here from the stored one, so the point estimates can
# differ from r127's in the last digit.
#
# Written on 2026-12-03 with every result to r131 known (theta 3.10, phi 0.113, rho 0.876, gamma 0.471, lambda 0.0042,
# kappa_1 1.80; estimated to 2012 and to 2018 gamma is 0.49 and 0.45, lambda 0.00416 and 0.00386, theta 2.66 and 3.46,
# phi + rho 0.978 and 0.993). PREDICTIONS, WRITTEN BEFORE THE RUN:
#  S1. Clustered by date, the standard errors are: gamma between 0.010 and 0.050; lambda between 0.0004 and 0.0025;
#      phi between 0.004 and 0.020; rho between 0.006 and 0.040; theta between 0.15 and 0.90.
#  S2. Clustered by quarter, the standard errors of theta and lambda are 1.2 to 4 times those clustered by date.
#  S3. With quarter clusters gamma is more than five standard errors from 0 and from 1, and lambda more than 2.5 from 0.
#  S4. With quarter clusters 1 - phi - rho is between 2 and 8 standard errors from 0 in the model.
# How to read it. If S3 fails for gamma the scale term is not pinned down and the paper should say the exponent is
# imprecise; if it fails for lambda the common level's speed is not pinned down (its presence is a separate matter,
# settled out of sample in r127).
# ADDED AFTER THE FIRST RUN (2026-12-03). The check with steps twice as large failed for phi and rho: their sandwich
# standard errors changed by a factor of up to ten (the two estimates have a correlation of -0.98 and the likelihood
# has kinks where a firm's level meets its floor, so the Hessian block is not reliable numerically), while those of
# theta, gamma, lambda and kappa_1 moved by under a quarter. The sandwich numbers for phi, rho and 1 - phi - rho are
# therefore not to be used. Added: a bootstrap over calendar quarters that needs no derivative. In each of 1,000
# replications the 42 quarters are drawn with replacement, each reaction day's log-likelihood is weighted by the
# number of times its quarter was drawn, and the parameters are estimated again from the full-sample estimate
# (kappa_1 likewise on the days after). The recursions run over the actual history in every replication; only the
# weights change. Reported: the standard deviation and the 2.5% and 97.5% points across replications. No prediction
# was written for it; S1 to S4 are graded on the sandwich as written, with the unstable entries marked.
# (A code test with 12 replications was seen before the full bootstrap was run.)
# Usage: python tools/r132_pooled_standard_errors.py  (needs r116rows.npz, r122rows.npz, r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
from multiprocessing import Pool
import r122_model_final_form as M
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.environ.get("R132_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r132"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
def sandwich(ell, p, steps, groups):
    """ell(p) -> log-likelihood by row; returns the estimate's covariance under independence and for each clustering."""
    k = len(p); n = len(ell(p)); S = np.empty((n, k))
    for j in range(k):
        e = np.zeros(k); e[j] = steps[j]; S[:, j] = (ell(p + e) - ell(p - e)) / (2 * steps[j])
    L = lambda q: float(ell(q).sum()); H = np.empty((k, k)); L0 = L(p); hs = [3 * s for s in steps]
    for i in range(k):
        ei = np.zeros(k); ei[i] = hs[i]; H[i, i] = -(L(p + ei) - 2 * L0 + L(p - ei)) / hs[i] ** 2
        for j in range(i):
            ej = np.zeros(k); ej[j] = hs[j]; H[i, j] = H[j, i] = -(L(p + ei + ej) - L(p + ei - ej) - L(p - ei + ej) + L(p - ei - ej)) / (4 * hs[i] * hs[j])
    Hi = np.linalg.inv(H); out = {"independence": Hi, "gradient at the estimate, in standard errors": [round(float(S[:, j].sum() * math.sqrt(Hi[j, j])), 3) for j in range(k)], "Hessian eigenvalues positive": bool(np.all(np.linalg.eigvalsh(H) > 0))}
    for name, g in groups.items():
        G = pd.DataFrame(S).groupby(g).sum().values; ng = len(G); B = G.T @ G * ng / (ng - 1); out[name] = Hi @ B @ Hi; out["clusters, " + name] = int(ng)
    return out
G = {}
def boot_one(seed):
    rng = np.random.default_rng(seed); nq = G["nq"]; wq = np.bincount(rng.integers(0, nq, nq), minlength=nq).astype(float); w = wq[G["qi"]]; w1 = wq[G["qi1"]]; k = G["k"]; ell = G["ell"]
    def neg(q):
        p = np.array(q, float)
        if k == 5: p[4] = math.exp(q[4])
        if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.9995 or (k == 5 and (abs(p[3]) > 1.5 or p[4] > 0.2)): return 1e12
        return -float((w * ell(p)).sum())
    r = optimize.minimize(neg, G["q0"], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 8000, "maxfev": 8000}); p = np.array(r.x, float)
    if k == 5: p[4] = math.exp(r.x[4])
    k1 = float(optimize.minimize_scalar(lambda c: -float((w1 * G["ell1"](np.array([c]))).sum()), bounds=(0.5, 6.0), method="bounded").x)
    return list(p) + [k1, float(r.nit)]
def report(names, p, res, derived=None):
    o = {"estimate": {n: round(float(v), 5) for n, v in zip(names, p)}, "gradient at the estimate, in standard errors": res["gradient at the estimate, in standard errors"], "Hessian eigenvalues positive": res["Hessian eigenvalues positive"]}
    for c in [k_ for k_ in res if isinstance(res[k_], np.ndarray)]:
        V = res[c]; se = np.sqrt(np.diag(V)); o["standard errors, " + c] = {n: float("%.3g" % s) for n, s in zip(names, se)}
        if derived:
            for lab, (grad, val, null) in derived.items(): s_ = math.sqrt(float(grad @ V @ grad)); o.setdefault("derived, " + c, {})[lab] = {"value": round(float(val), 4), "se": float("%.3g" % s_), "t against %s" % null: round(float((val - null) / s_), 2)}
    for c in res:
        if c.startswith("clusters, "): o[c] = res[c]
    return o
if __name__ == "__main__":
    LIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y = Z["y"].astype(float); pre = ~te; r0 = typ == 0; r1 = typ == 1
    Clock, gd, nrs = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); rr = np.flatnonzero(r0); rs = rr[np.argsort(dd[rr], kind="stable")]; PRE = pre[rs]; dr = dd[rs][PRE]; qr = pd.PeriodIndex(pd.to_datetime(dr.astype("int64"), unit="D"), freq="Q").astype(str).values
    OUT = {"universe": "the 1,830 stocks of r116; reaction days and days after before 2016", "predictions_written_before_run": "see the script header (S1-S4)", "reaction days before 2016": int(PRE.sum()), "note": "daily clocks taken as known; numerical scores and Hessian; clusters by calendar date and by calendar quarter"}
    for tag, rows, k in (("the model", "r127rows_wide.npz", 5), ("the firm-only case", "r122rows.npz", 3)):
        W = np.load(os.path.join(UD, rows)); clk = Clock(W["h"].astype(float), W["mu"].astype(float), W["nu"].astype(float))
        def ell(p, clk=clk, k=k):
            th, a, b = p[:3]; gam, lam = (p[3], p[4]) if k == 5 else (0.0, 0.0); J, _ = clk.path(float(th), float(a), float(b), float(gam), float(lam)); return M.ldens(clk.e[PRE], (clk.hh + J)[PRE], clk.nn[PRE])
        p0, ll0 = clk.fit(k == 5, k == 5, (3.10, 0.113, 0.876) if k == 5 else (4.47, 0.131, 0.847)); p0 = np.array(p0[:k], float)
        def neg(q, k=k):   # polish, lambda on the log scale
            p = np.array(q, float)
            if k == 5: p[4] = math.exp(q[4])
            if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.9995 or (k == 5 and (abs(p[3]) > 1.5 or p[4] > 0.2)): return 1e12
            return -float(ell(p).sum())
        q0 = p0.copy()
        if k == 5: q0[4] = math.log(p0[4])
        r = optimize.minimize(neg, q0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-9, "maxiter": 40000, "maxfev": 40000}); p = np.array(r.x, float)
        if k == 5: p[4] = math.exp(r.x[4])
        lg("%s: stored fit %s (log-likelihood %.3f), polished %s (%.3f)" % (tag, [round(float(v), 5) for v in p0], ll0, [round(float(v), 5) for v in p], -r.fun))
        names = ["theta", "phi", "rho", "gamma", "lambda"][:k]; steps = np.array([1e-3 * p[0], 2e-4, 2e-4, 1e-3, 2e-5][:k]); g = {"clustered by date": dr, "clustered by quarter": qr}
        d1 = np.zeros(k); d1[1] = d1[2] = -1.0; derived = {"1 - phi - rho": (d1, 1 - p[1] - p[2], 0.0)}
        if k == 5: dg = np.zeros(k); dg[3] = 1.0; derived["gamma (against 1)"] = (dg, p[3], 1.0)
        res = sandwich(ell, p, steps, g); o = report(names, p, res, derived); res2 = sandwich(ell, p, 2 * steps, g); o["check, steps twice as large: standard errors clustered by quarter"] = {n: float("%.3g" % s) for n, s in zip(names, np.sqrt(np.diag(res2["clustered by quarter"])))}
        V = res["clustered by quarter"]; o["correlation of the estimates, clustered by quarter"] = {"%s, %s" % (names[i], names[j]): round(float(V[i, j] / math.sqrt(V[i, i] * V[j, j])), 2) for i in range(k) for j in range(i)}
        if k == 5:
            for c in ("clustered by date", "clustered by quarter"): s_ = math.sqrt(res[c][4, 4]) / p[4]; o.setdefault("half-life of the level in announcements, 95% interval from log(lambda)", {})[c] = [round(math.log(2) / (p[4] * math.exp(1.96 * s_)), 0), round(math.log(2) / (p[4] * math.exp(-1.96 * s_)), 0)]
        # kappa_1 on the days after
        m1 = pre & r1; k1 = clk.kappa1(); d1r = dd[m1]; q1 = pd.PeriodIndex(pd.to_datetime(d1r.astype("int64"), unit="D"), freq="Q").astype(str).values
        ell1 = lambda q, clk=clk, m1=m1: M.ldens(y[m1] - clk.cen[m1], clk.h[m1] * float(q[0]), clk.nu[m1]); rk = sandwich(ell1, np.array([k1]), np.array([1e-3]), {"clustered by date": d1r, "clustered by quarter": q1}); o["kappa_1"] = report(["kappa_1"], [k1], rk); o["kappa_1"]["days after before 2016"] = int(m1.sum())
        # the bootstrap over quarters (added after the first run, see the header)
        uq, qi = np.unique(qr, return_inverse=True); qi1 = np.searchsorted(uq, q1); ok1 = (qi1 < len(uq)) & (uq[np.minimum(qi1, len(uq) - 1)] == q1); qi1 = np.where(ok1, qi1, 0); ell1b = (lambda q, f=ell1, ok1=ok1: np.where(ok1, f(q), 0.0)); q0b = p.copy()
        if k == 5: q0b[4] = math.log(p[4])
        G.update(nq=len(uq), qi=qi, qi1=qi1, k=k, ell=ell, ell1=ell1b, q0=q0b); NB = int(os.environ.get("R132_BOOT", "1000"))
        with Pool(int(os.environ.get("R132_WORKERS", "12"))) as pool: BS = np.array(pool.map(boot_one, range(1000, 1000 + NB), chunksize=4))
        cols = {n: BS[:, i] for i, n in enumerate(names)}; cols["kappa_1"] = BS[:, k]; cols["1 - phi - rho"] = 1 - BS[:, 1] - BS[:, 2]; cols["phi + rho"] = BS[:, 1] + BS[:, 2]
        if k == 5: cols["half-life of the level in announcements"] = math.log(2) / BS[:, 4]
        o["bootstrap over quarters (added after the first run)"] = {"replications": NB, "quarters": int(len(uq)), "replications that reached the iteration limit": int((BS[:, k + 1] >= 7999).sum()), "share of replications with phi + rho above 0.999": round(float((BS[:, 1] + BS[:, 2] > 0.999).mean()), 3),
            "by parameter": {n: {"standard deviation": float("%.3g" % v.std(ddof=1)), "2.5%": float("%.4g" % np.quantile(v, 0.025)), "median": float("%.4g" % np.median(v)), "97.5%": float("%.4g" % np.quantile(v, 0.975))} for n, v in cols.items()}}
        lg("%s, bootstrap: %s" % (tag, json.dumps(o["bootstrap over quarters (added after the first run)"])))
        OUT[tag] = o; lg("%s: %s" % (tag, json.dumps(o))); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    lg("wrote the result file")
