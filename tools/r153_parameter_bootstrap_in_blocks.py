# r153: the bootstrap intervals of the model's pooled parameters when neighbouring seasons are kept together.
#
# The paper's intervals for (theta, phi, rho, gamma, lambda) and kappa_1 come from r132's bootstrap, which draws the
# 42 calendar quarters of the estimation sample independently. The model itself says seasons are not independent:
# the common level persists, and the ratio of realized to forecast announcement variance by quarter has a first
# autocorrelation of 0.60. Intervals from independent quarters are then too narrow by an unknown amount. This
# script repeats r132's bootstrap for the model with circular blocks of four consecutive quarters (eleven blocks
# drawn, the first 42 quarter-draws kept), 1,000 replications, the same likelihood weights, the same start (the
# polished full-sample estimate) and the same optimizer. As in r132 the recursions run over the actual history in
# every replication and only the weights change, and the daily clocks are taken as known.
#
# Known when this was written (2026-12-24): r132's standard deviations with independent quarters (theta 1.16, phi
# 0.0109, rho 0.0129, gamma 0.0296, lambda 0.00135, kappa_1 0.058, phi + rho 0.0027) and its intervals (gamma 0.41
# to 0.53, lambda 0.0012 to 0.0062, 1 - phi - rho 0.0069 to 0.0175); and from r149 that in the test period blocks
# of four widen the standard deviation of the gain by a half and of the breach rates by a quarter.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  K1. With blocks the standard deviations of theta and of lambda are 1.0 to 1.8 times r132's; those of gamma, of
#      kappa_1 and of phi + rho are 0.9 to 1.6 times r132's.
#  K2. The 95% interval of gamma stays inside 0.35 to 0.60; the 2.5% point of lambda stays above 0.0005; the 2.5%
#      point of 1 - phi - rho stays above 0.004.
# What the outcome will mean. If K1 and K2 hold the paper prints the block intervals beside its estimates and the
# statements it makes about them (an exponent well inside zero and one, a level that is revised, a firm's level
# that is persistent and not integrated) stand. If a ratio is above 1.8 the paper's intervals were too narrow by
# that much and are replaced. If K2 fails for lambda, the speed of the common level is not pinned down by the
# estimation sample and the paper must say that its presence rests on the out-of-sample comparison alone.
# Code test before the run: R153_BOOT=8 (eight replications) to check that the code runs and that a replication
# with every quarter drawn once returns the full-sample estimate; no number from it is a result. It passed
# (2026-12-24); the standard deviations of its eight replications were not read.
# Usage: python tools/r153_parameter_bootstrap_in_blocks.py   (needs r116rows.npz and r127rows_wide.npz and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
from multiprocessing import Pool
import r122_model_final_form as M
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r153"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); BL = 4; NB = int(os.environ.get("R153_BOOT", "1000")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); G = {}
def est(wq):   # the five numbers and kappa_1 with reaction days (and days after) weighted by the count of their quarter
    w = wq[G["qi"]]; w1 = wq[G["qi1"]] * G["ok1"]; ell = G["ell"]
    def neg(q):
        p = np.array(q, float); p[4] = math.exp(q[4])
        if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.9995 or abs(p[3]) > 1.5 or p[4] > 0.2: return 1e12
        return -float((w * ell(p)).sum())
    r = optimize.minimize(neg, G["q0"], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 8000, "maxfev": 8000}); p = np.array(r.x, float); p[4] = math.exp(r.x[4])
    k1 = float(optimize.minimize_scalar(lambda c: -float((w1 * G["ell1"](c)).sum()), bounds=(0.5, 6.0), method="bounded").x); return list(p) + [k1, float(r.nit)]
def boot_one(seed):
    rng = np.random.default_rng(seed); nq = G["nq"]; st = rng.integers(0, nq, -(-nq // BL)); seq = ((st[:, None] + np.arange(BL)[None, :]) % nq).ravel()[:nq]; return est(np.bincount(seq, minlength=nq).astype(float))
if __name__ == "__main__":
    LIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y = Z["y"].astype(float); pre = ~te; r0 = typ == 0; r1 = typ == 1
    Clock, gd, nrs = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); rr = np.flatnonzero(r0); rs = rr[np.argsort(dd[rr], kind="stable")]; PRE = pre[rs]; qof = lambda d: (lambda q: q.year.values * 4 + q.quarter.values - 1)(pd.to_datetime(d.astype("int64"), unit="D").to_period("Q")); qr = qof(dd[rs][PRE])
    W = np.load(os.path.join(UD, "r127rows_wide.npz")); clk = Clock(W["h"].astype(float), W["mu"].astype(float), W["nu"].astype(float)); m1 = pre & r1; q1 = qof(dd[m1]); uq, qi = np.unique(qr, return_inverse=True); qi1 = np.searchsorted(uq, q1); ok1 = (qi1 < len(uq)) & (uq[np.minimum(qi1, len(uq) - 1)] == q1); qi1 = np.where(ok1, qi1, 0)
    def ell(p): J, _ = clk.path(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])); return M.ldens(clk.e[PRE], (clk.hh + J)[PRE], clk.nn[PRE])
    ell1 = lambda c: M.ldens(y[m1] - clk.cen[m1], clk.h[m1] * float(c), clk.nu[m1]); p0, ll0 = clk.fit(True, True, (3.10, 0.113, 0.876)); q0 = np.array(p0, float); q0[4] = math.log(p0[4]); G.update(nq=len(uq), qi=qi, qi1=qi1, ok1=ok1.astype(float), ell=ell, ell1=ell1, q0=q0)
    full = est(np.ones(len(uq))); G["q0"] = np.array(full[:5]); G["q0"][4] = math.log(full[4]); again = est(np.ones(len(uq))); assert np.allclose(full[:6], again[:6], rtol=2e-3), (full, again); lg("full-sample estimate %s; quarters %d; a replication with every quarter once returns it" % ([round(v, 5) for v in full[:6]], len(uq)))
    with Pool(int(os.environ.get("R153_WORKERS", "14"))) as pool: BS = np.array(pool.map(boot_one, range(5000, 5000 + NB), chunksize=4))
    names = ["theta", "phi", "rho", "gamma", "lambda", "kappa_1"]; cols = {n: BS[:, i] for i, n in enumerate(names)}; cols["1 - phi - rho"] = 1 - BS[:, 1] - BS[:, 2]; cols["phi + rho"] = BS[:, 1] + BS[:, 2]; cols["half-life of the level in announcements"] = math.log(2) / BS[:, 4]
    R132 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["bootstrap over quarters (added after the first run)"]["by parameter"]
    OUT = {"universe": "the 1,830 stocks of r116; reaction days and days after before 2016; daily clocks of r127 taken as known", "predictions_written_before_run": "see the script header (K1, K2)", "replications": NB, "quarters": int(len(uq)), "block length in quarters": BL, "full-sample estimate": {n: float("%.5g" % v) for n, v in zip(names, full[:6])}, "replications that reached the iteration limit": int((BS[:, 6] >= 7999).sum()),
           "by parameter": {n: {"standard deviation": float("%.3g" % v.std(ddof=1)), "2.5%": float("%.4g" % np.quantile(v, 0.025)), "median": float("%.4g" % np.median(v)), "97.5%": float("%.4g" % np.quantile(v, 0.975)), "standard deviation with independent quarters (r132)": R132[n]["standard deviation"], "ratio": round(float(v.std(ddof=1) / R132[n]["standard deviation"]), 2)} for n, v in cols.items()}}
    lg(json.dumps(OUT))
    if NB >= 1000: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
