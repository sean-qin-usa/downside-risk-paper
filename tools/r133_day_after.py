# r133: the day after the reaction day. Why the model's VaR is still breached there, and three forms that might fix it.
#
# The model (r127) gives the day after a variance of kappa_1 h_t with one kappa_1 = 1.80 for every firm and date. Its
# 2.5% VaR is breached on 3.46% of days after in 2016 to 2024 (1.53% at 1%); the mean squared standardized surprise
# there is 1.04 before 2016 and 1.23 after. r127 tried multiplying the day after's excess by the common level and that
# over-corrected (2.0%). Nothing else has been tried. Everything here is on the model's saved rows, with the daily
# clocks as they are (not re-estimated), the 1,830 stocks, estimated before 2016 and scored 2016 to 2024.
#
# PART 1, diagnosis, no fitting. For each day after: z1 = its standardized surprise under the model; u0 = the bounded
# score (nu + 1) z0^2 / (nu - 2 + z0^2) of the reaction day before it (mean one, at most nu + 1); J0 / h0 = the
# reaction day's announcement variance relative to its daily clock; m = the common level entering the day.
#   A. mean z1^2 by year, beside the common level at the start of the year;
#   B. mean z1^2 by fifths of u0 (how large the announcement turned out to be);
#   C. mean z1^2 by fifths of J0 / h0 (how large it was expected to be);
#   D. the same by fifths of h / hbar on the day after.
# PART 2, three forms for the day after's variance, each fitted by likelihood on the days after before 2016:
#   K0  kappa_1 h_1                                    (the model; one number)
#   K1  h_1 [1 + (kappa - 1) m^delta]                  (the common level to a power; two numbers)
#   K2  h_1 + c J0                                     (a share of the reaction day's announcement variance; one number)
#   K3  h_1 + J0 (c0 + c1 u0)                          (a share that depends on how large the announcement was; two)
# J0 carries the firm's level, the common level and the scale term, so K2 and K3 inherit all three.
#
# Written on 2026-12-03 with every result to r132 known. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  A2. B: the mean of z1^2 rises with u0; highest fifth less lowest fifth is at least 0.25 before 2016 and after.
#  A3. C: the mean of z1^2 rises with J0 / h0; highest fifth less lowest fifth is at least 0.15 in both periods.
#  F1. K1: delta is between 0.2 and 0.7, and its 2.5% VaR is breached on 2.4% to 3.0% of days after in 2016 to 2024.
#  F2. K3 has the highest likelihood before 2016 of the four and the lowest quantile loss on days after in 2016 to
#      2024 at both levels; against K0 its loss on days after is lower by 1% to 5% (Diebold-Mariano above 3), and its
#      2.5% VaR is breached on 2.3% to 3.1% of them.
#  F3. No form moves the gain over GARCH-t over all days by more than 0.10 points.
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-03): a fifth form that nests K0 and K2,
#   K4  kappa h_1 + c J0                               (a multiple of the daily clock and a share of J0; two numbers)
# K2 did best out of sample of the one-number forms but had a lower likelihood before 2016 than K0, and choosing it on
# the scored period would be choosing on test data. K4 lets the likelihood before 2016 choose between the two. No
# prediction was written for it; its test abroad (r134) has predictions of its own.
# How to read it. If A2 holds and F2 holds, the day after is an echo of the announcement itself and the paper's model
# should say so (a second pass with the daily clocks re-estimated would follow). If only K1 helps, the day after has
# the level's drift and nothing firm-specific. If nothing brings the breach rate under 3%, the day after stays open.
# Usage: python tools/r133_day_after.py   (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.environ.get("R133_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r133"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); pre = ~te; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd)
    P = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; p = (P["theta"], P["phi"], P["rho"], P["gamma"], P["lambda"]); LIB = C7._lib(); Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); clk = Clock(h, mu, nu); Jr, m1, md = clk.rows(p)
    chk = float(np.max(np.abs(Jr[r0] - (v - h)[r0]) / np.maximum((v - h)[r0], 1e-12))); lg("check: largest relative difference of the recomputed announcement variance from the saved rows %.5f" % chk); assert chk < 0.01
    i1 = np.flatnonzero(r1); i0 = i1 - 1; ok = (i0 >= 0) & (nid[np.maximum(i0, 0)] == nid[i1]) & r0[np.maximum(i0, 0)]; lg("%d days after, %d of them directly after a reaction day of the same stock" % (len(i1), ok.sum())); i1, i0 = i1[ok], i0[ok]
    z = (y - mu) / np.sqrt(v); z1 = z[i1]; z0 = z[i0]; u0 = (nu[i0] + 1) * z0 ** 2 / (nu[i0] - 2 + z0 ** 2); J0 = (v - h)[i0]; rJ = J0 / h[i0]; h1 = h[i1]; mm = m1[i1]; T1 = te[i1]; P1 = ~T1; e1 = (y - mu)[i1]; n1 = nu[i1]; d1 = dd[i1]
    hb = pd.Series(np.where(o & pre, h, np.nan)).groupby(nid).mean().values; rh = h1 / hb[nid[i1]]; yr = pd.to_datetime(d1.astype("int64"), unit="D").year.values
    OUT = {"universe": "the 1,830 stocks and rows of r116 and r127; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (A2, A3, F1-F3)", "days after used": int(len(i1)), "of them in 2016-2024": int(T1.sum()), "kappa_1 in the saved rows (median of v / h on days after)": R(np.median((v / h)[i1]), 3)}
    def fifths(x, m):
        q = pd.qcut(pd.Series(x[m]).rank(method="first"), 5, labels=False).values; return [R((z1[m] ** 2)[q == k].mean()) for k in range(5)]
    gy = pd.to_datetime(gd.astype("int64"), unit="D").year.values; lev = {int(a): R(md[:-1][gy == a][0], 2) for a in np.unique(gy)}
    OUT["A, mean z1^2 by year and the common level at the first reaction date of the year"] = {int(a): {"mean z1^2": R((z1[yr == a] ** 2).mean()), "level": lev.get(int(a))} for a in np.unique(yr)}
    ys = sorted(OUT["A, mean z1^2 by year and the common level at the first reaction date of the year"]); OUT["A, correlation across years of mean z1^2 with the level"] = R(np.corrcoef([OUT["A, mean z1^2 by year and the common level at the first reaction date of the year"][a]["mean z1^2"] for a in ys], [OUT["A, mean z1^2 by year and the common level at the first reaction date of the year"][a]["level"] for a in ys])[0, 1], 2)
    for lab, x in (("B, mean z1^2 by fifths of the reaction day's score u0", u0), ("C, mean z1^2 by fifths of J0 / h0", rJ), ("D, mean z1^2 by fifths of h / hbar on the day after", rh)): OUT[lab] = {"before 2016": fifths(x, P1), "2016-2024": fifths(x, T1)}
    OUT["mean z1^2"] = {"before 2016": R((z1[P1] ** 2).mean()), "2016-2024": R((z1[T1] ** 2).mean())}; lg("part 1: %s" % json.dumps({k: OUT[k] for k in OUT if k[:2] in ("A,", "B,", "C,", "D,") or k == "mean z1^2"}))
    # ---- part 2
    FORM = {"K0": (lambda q: h1 * q[0], [1.8], [(1.0, 6.0)]), "K1": (lambda q: h1 * (1.0 + (q[0] - 1.0) * mm ** q[1]), [1.8, 0.3], [(1.0, 6.0), (-1.0, 2.0)]), "K2": (lambda q: h1 + q[0] * J0, [0.1], [(0.0, 2.0)]), "K3": (lambda q: h1 + J0 * (q[0] + q[1] * u0), [0.05, 0.05], [(0.0, 2.0), (0.0, 2.0)]), "K4": (lambda q: h1 * q[0] + q[1] * J0, [1.4, 0.05], [(0.5, 6.0), (0.0, 2.0)])}
    V1 = {}; PAR = {}
    for k, (f, x0, bd) in FORM.items():
        r = optimize.minimize(lambda q: -float(M.ldens(e1[P1], f(q)[P1], n1[P1]).sum()), x0, method="L-BFGS-B", bounds=bd); V1[k] = f(r.x); PAR[k] = {"numbers": [R(c, 4) for c in r.x], "log-likelihood before 2016": R(-r.fun, 1)}
    for k in PAR: PAR[k]["over K0"] = R(PAR[k]["log-likelihood before 2016"] - PAR["K0"]["log-likelihood before 2016"], 1); PAR[k]["mean z1^2 before 2016 / 2016-2024"] = [R((e1 ** 2 / V1[k])[P1].mean()), R((e1 ** 2 / V1[k])[T1].mean())]; PAR[k]["median multiple of h on the day after, before 2016 / 2016-2024"] = [R(np.median((V1[k] / h1)[P1]), 2), R(np.median((V1[k] / h1)[T1]), 2)]
    OUT["forms"] = PAR; lg("forms: %s" % json.dumps(PAR)); mfull = np.zeros(len(y), bool); mfull[i1] = True; YR = pd.to_datetime(dd.astype("int64"), unit="D").year.values
    for a in AL:
        qg = mu0 + sig * M.tq(a, nu0); Lg = M.pin(y, qg, a); tot = Lg[te].sum(); qm = mu + np.sqrt(v) * M.tq(a, nu); Lm = M.pin(y, qm, a); row = {"the model, gain over GARCH-t over all days, pct": R(100 * (Lg - Lm)[te].sum() / tot, 2)}
        for k in FORM:
            vk = v.copy(); vk[i1] = V1[k]; qk = mu + np.sqrt(vk) * M.tq(a, nu); Lk = M.pin(y, qk, a); msk = te & mfull
            row[k] = {"breach on days after, pct": R(100 * (y <= qk)[msk].mean(), 2), "loss on days after against K0, pct (positive: lower)": R(100 * (Lm - Lk)[msk].sum() / Lm[msk].sum(), 2), "DM": dm(Lm - Lk, msk), "points of GARCH-t's loss over all days": R(100 * (Lm - Lk)[te].sum() / tot, 3), "gain over GARCH-t over all days, pct": R(100 * (Lg - Lk)[te].sum() / tot, 2),
                      "breach on days after by year, pct": {int(b): R(100 * (y <= qk)[msk & (YR == b)].mean(), 2) for b in range(2016, 2025)}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
