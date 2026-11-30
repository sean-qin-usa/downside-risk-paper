# r110_calibrated_equation.py -- THE EQUATION WITH ITS CALIBRATION SLOPE, TESTED ON THE PANELS IT HAS NOT SEEN.
#
# r109 tested one explanation of why the equation of r83 overstates the calendar's value to a book by a factor of two
# to three (the filter's echo of past scheduled variance) and it failed. Its follow-up found something else on the
# S&P 500 books: the squared standardized return of a hedged book rises with the scheduled share of variance with a
# slope of about 0.75, not 1, before the test period as in it. The equation takes the forecaster's scale to be the
# truth. If the truth is 1 + b x where the forecaster says 1 + x (x the scheduled share of variance less its mean),
# then to second order the forecast as it stands earns (2b - 1) times what the equation says, and the forecast shrunk
# to 1 + b x earns b^2 times it: at b = 0.75 a half and 0.56. A quarter too much scheduled variance is a factor of two
# in the gain, because the equation counts the excess as signal and the loss counts it as error.
# That was read off after the fact on one universe. This is the test on the three panels of r104, where no slope has
# been looked at: the slope b measured on each book's pre-test days only, and the equation evaluated with the truth
# set to 1 + b x (exactly, not to second order):
#     predicted gain of the forecast s = sqrt(1 + x):      1 - sum sigma s* EL(q s / s*) / sum sigma s* EL(q / s*),
#     predicted gain of the shrunk forecast s* = sqrt(1 + b x):   1 - sum sigma s* EL(q) / sum sigma s* EL(q / s*).
# Books of r104 (hedged and long-short, 10, 20, 50 and 100 names, 40 draws, each panel's balanced matrix of names).
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-30). Known beforehand: r104 on these panels (realized gain and V by
# cell; V is 1.3 to 2.5 times the realized gain from 20 names) and r109's slopes on the S&P 500 universe; no slope on
# these panels.
#  C1. The pre-test slope, averaged over books, is between 0.5 and 0.95 for hedged and long-short books of 20 to 100
#      names on each of the three panels.
#  C2. The calibrated prediction is within the larger of 0.4 points and 30% of the realized gain of the forecast as it
#      stands in at least 18 of the 24 cells (three panels, two kinds, four sizes); the equation without the slope in
#      at most 10.
#  C3. The shrunk forecast gains at least as much as the forecast as it stands in at least 16 of the 24 cells, and its
#      predicted gain is within the same tolerance in at least 18.
# How to read it, fixed here. If C2 holds, the equation with a slope measured beforehand prices a known date for a
# book before the test period, and that calibrated form is what the paper may claim. If it fails, the equation is not
# claimed for books in any form.
# Usage: python tools/r110_calibrated_equation.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; A_ = 0.025; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r110"); os.makedirs(OUTD, exist_ok=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def EL(q, tau, nu, a): x = q / tau; return q * (stats.t.cdf(x, nu) - a) + tau * stats.t.pdf(x, nu) * (nu + x * x) / (nu - 1)

G = {}
def book(job):   # the books of r104
    kind, N, seed = job; R, EX, pre, rm = G["R"], G["EX"], G["pre"], G["rm"]; M = R.shape[1]; te = ~pre
    cols = np.random.default_rng(1000 * N + seed).choice(M, N, replace=False); w = np.zeros(M)
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N; w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M
    w = w / float(np.std((R @ w)[pre])); rp = R @ w; e = EX @ (w * w)
    try:
        pr = arch_model(rp[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; x = e / v - e[pre].mean() / v[pre].mean(); z2 = (rp - mu) ** 2 / v - 1.0; b = float(np.polyfit(x[pre], z2[pre], 1)[0]); bt = float(np.polyfit(x[te], z2[te], 1)[0]); k = math.sqrt(nu / (nu - 2)); q = tq(A_, nu)
    s1 = np.sqrt(np.maximum(1 + x, 0.25)); sb = np.sqrt(np.maximum(1 + b * x, 0.25)); L0 = pin(rp, mu + sig * q, A_); g = lambda s: 100 * float((L0 - pin(rp, mu + sig * s * q, A_))[te].sum() / L0[te].sum())
    den = (sig * sb * EL(q / sb, 1 / k, nu, A_))[te].sum(); V = 100 * float(1 - (sig * s1 * EL(q, 1 / k, nu, A_))[te].sum() / (sig * s1 * EL(q / s1, 1 / k, nu, A_))[te].sum())
    return {"kind": kind, "N": N, "slope_pre": b, "slope_test": bt, "gain": g(s1), "gain_shrunk": g(sb), "V": V, "predicted": 100 * float(1 - (sig * sb * EL(q * s1 / sb, 1 / k, nu, A_))[te].sum() / den), "predicted_shrunk": 100 * float(1 - (sig * sb * EL(q, 1 / k, nu, A_))[te].sum() / den)}

if __name__ == "__main__":
    A = pd.read_pickle(os.path.join(ROOT, "data", "panels", WHAT + "_r102rows.pkl")); A = A[np.isfinite(A.r0)]   # the balanced matrix of r104
    first, last = A.groupby("name")["date"].min(), A.groupby("name")["date"].max(); start = first.quantile(0.9); keep = first.index[(first <= start) & (last == last.max())]; B = A[A["name"].isin(keep) & (A.date >= start)]
    R = B.pivot(index="date", columns="name", values="y"); R = R[R.notna().all(1)]; piv = lambda c: B.pivot(index="date", columns="name", values=c).reindex(R.index).values
    t1 = B[B.test].groupby("name")["date"].min().max(); tst = np.asarray(R.index >= t1); prem = ~tst; S2 = piv("msig") ** 2; F0 = (piv("r0") == 1).astype(float); F1 = ((piv("r1") == 1) & (F0 == 0)).astype(float); um = (piv("y") - piv("mmu")) ** 2 / S2
    k0 = float(um[prem][F0[prem] == 1].mean()); k1 = float(um[prem][F1[prem] == 1].mean()); Rv = R.values; G.update(R=Rv, EX=(k0 - 1) * S2 * F0 + (k1 - 1) * S2 * F1, pre=prem, rm=Rv.mean(1))
    jobs = [(kind, N, s) for kind in ("hedged", "long-short") for N in (10, 20, 50, 100) for s in range(40)]
    with Pool(12) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (C1-C3)", "names": int(Rv.shape[1]), "level": A_, "cells": {}}; tol = lambda p, g: abs(p - g) <= max(0.4, 0.3 * abs(g))
    for kind in ("hedged", "long-short"):
        for N in (10, 20, 50, 100):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; m = lambda k_: round(float(np.mean([r[k_] for r in rr])), 2); row = {k_: m(k_) for k_ in ("slope_pre", "slope_test", "gain", "gain_shrunk", "V", "predicted", "predicted_shrunk")}
            row.update(se_gain=round(float(np.std([r["gain"] for r in rr]) / math.sqrt(len(rr))), 2), V_within_tolerance=bool(tol(row["V"], row["gain"])), predicted_within_tolerance=bool(tol(row["predicted"], row["gain"])), shrunk_predicted_within_tolerance=bool(tol(row["predicted_shrunk"], row["gain_shrunk"])), shrunk_at_least_as_good=bool(row["gain_shrunk"] >= row["gain"]))
            OUT["cells"]["%s, %d" % (kind, N)] = row; lg("%-10s N=%-4d slope pre %.2f test %.2f | as it stands: realized %5.2f (se %.2f)  equation %5.2f [%s]  calibrated %5.2f [%s] | shrunk: realized %5.2f  calibrated %5.2f [%s]" % (kind, N, row["slope_pre"], row["slope_test"], row["gain"], row["se_gain"], row["V"], "ok" if row["V_within_tolerance"] else "off", row["predicted"], "ok" if row["predicted_within_tolerance"] else "off", row["gain_shrunk"], row["predicted_shrunk"], "ok" if row["shrunk_predicted_within_tolerance"] else "off"))
    json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1)
