# r122_model_final_form.py -- THE TWO-CLOCK MODEL IN THE FORM THE LIKELIHOOD ASKED FOR.
#
# r121 tested the restriction that the earlier scripts built in (a scheduled day's return is dropped from the ordinary
# variance recursion) and the data rejected it: the weight on the scheduled day's own squared return, once that
# return is divided by the day's larger variance, has a median of 0.98 over 1,830 stocks; zero is rejected for 45% of
# them and one for 12%. The same run found that the firm's announcement variance is better described by a recursion in
# announcement time (three numbers, persistence 0.978 per announcement) than by the eight-announcement rule. Neither
# finding was combined with the other there. This run writes the model that both point to and estimates it whole:
#     r_t = mu + sqrt(v_t) eps_t,     eps_t Student-t(nu), unit variance,
#     v_t = h_t on an ordinary day,   h_t + J_n on the firm's n-th reaction day,   kappa_1 h_t on the day after,
#     daily clock:         h_{t+1} = omega + alpha h_t eps_t^2 + beta h_t        (the standardized surprise drives it, every day),
#     announcement clock:  J_{n+1} = (1 - a - b) theta hbar + a (e_n^2 - h_n) + b J_n,   floored at zero,   J_1 = theta hbar.
# GARCH(1,1)-t is this model with J = 0 and kappa_1 = 1; the only other difference is that GARCH feeds v_t eps_t^2
# into the recursion, which is the same thing when there is no schedule.
# Estimation, all on rows before 2016: (A) each stock's daily clock with a fixed multiple of its own on the two
# scheduled days (r121's lambda = 1 form); (B) theta, a, b and kappa_1 for the universe by likelihood on reaction days
# and days after, given (A); (C) each stock's daily clock again with the announcement variance of (B) in place of the
# fixed multiple; (D) the four universe numbers again given (C). Scored 2016 to 2024 as r121.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: all of r121 (the lambda = 0 two-clock form with
# the estimated announcement clock gains 8.14% and 13.04% over GARCH-t and has a log predictive density 0.0243 above
# it; the lambda = 1 form with fixed multipliers beats the lambda = 0 form with fixed multipliers by 0.11 and 0.12
# points; theta 4.50, a 0.131, b 0.847 on the lambda = 0 clock).
# (After these predictions were written and before the full run, a 24-stock test of the code was seen; nothing was
# changed in the predictions or the design.)
#  N1. The model gains 8.15% to 8.5% over GARCH-t at 2.5% and 13.0% to 13.6% at 1%, and is ahead of r121's best form
#      by 0.05 to 0.25 points of GARCH-t's loss at 2.5% with a Diebold-Mariano statistic above 2.
#  N2. It has the highest average log predictive density of the forms compared, 0.0243 to 0.0260 above GARCH-t.
#  N3. The estimates settle in one pass: between (B) and (D) theta moves by less than 0.3 and a and b by less than
#      0.02 each; a + b is between 0.96 and 0.99; kappa_1 is between 1.5 and 2.0.
#  N4. Its 2.5% VaR is breached on 3.3% to 4.0% of reaction days and its 1% VaR on 1.4% to 1.9%.
# How to read it. If N1 and N2 hold this is the paper's model and the earlier forms are steps toward it. If it is not
# ahead of r121's best form, the two refinements do not add up and the paper keeps the simpler form and says so.
# Usage: python tools/r122_model_final_form.py     (needs data/panels/crsp_universe/r116rows.npz, results of r116 and r121, and gcc)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from scipy.special import gammaln
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r122"); os.makedirs(OUTD, exist_ok=True); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
ldens = lambda e, v, nu: gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2) * v) - (nu + 1) / 2 * np.log1p(e * e / ((nu - 2) * v))
CSRC = "void tcfilt(const double* e2, const signed char* typ, const double* J, int n, double om, double al, double be, double k1, double d0, double h0, double* h, double* v){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double s = typ[t] == 0 ? (d0 >= 0 ? 1.0 + d0 : 1.0 + J[t] / c) : (typ[t] == 1 ? k1 : 1.0); v[t] = s * c; c = om + al * e2[t] / s + be * c; } }\n"
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r122_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so):
        src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.tcfilt.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_double] * 6 + [ctypes.c_void_p] * 2; L.tcfilt.restype = None; return L
LIB = _lib()
def tcfilt(e2, typ, J, om, al, be, k1, d0, h0):   # d0 >= 0: a fixed multiple 1 + d0 on the reaction day (stage A); d0 < 0: the announcement variance J
    n = len(e2); h = np.empty(n); v = np.empty(n); LIB.tcfilt(e2.ctypes.data, typ.ctypes.data, J.ctypes.data, n, om, al, be, k1, d0, h0, h.ctypes.data, v.ctypes.data); return h, v
def work(job):
    key, y, typ, te, J, k1 = job   # J None: stage A (the stock's own fixed multiples); else stage C
    try:
        ne = int((~te).sum()); typ = np.ascontiguousarray(typ.astype(np.int8)); v0 = float(np.var(y[:ne][typ[:ne] == 2])); A = J is None; Jc = np.zeros(len(y)) if A else np.ascontiguousarray(J.astype(float))
        def run(th): e = y - th[0]; return (e,) + (tcfilt(np.ascontiguousarray(e * e), typ, Jc, th[1], th[2], th[3], 1.0 + th[6], th[5], v0) if A else tcfilt(np.ascontiguousarray(e * e), typ, Jc, th[1], th[2], th[3], k1, -1.0, v0))
        def nll(th):
            if th[1] <= 1e-10 or th[2] < 0 or th[3] < 0 or th[2] + th[3] >= 0.9999 or th[4] <= 2.05 or th[4] > 200 or (A and (th[5] < 0 or th[6] <= -0.9 or th[5] > 80 or th[6] > 80)): return 1e12
            e, h, v = run(th); return -float(np.sum(ldens(e[:ne], v[:ne], th[4])))
        m = float(np.mean(y[:ne])); best = None
        for x0 in ([m, v0 * 0.03, 0.07, 0.90, 6.0], [m, v0 * 0.10, 0.10, 0.80, 5.0]):
            r = optimize.minimize(nll, x0 + ([6.0, 0.8] if A else []), method="Nelder-Mead", options={"maxiter": 6000, "maxfev": 6000, "xatol": 1e-5, "fatol": 1e-7})
            if best is None or r.fun < best.fun: best = r
        e, h, v = run(best.x); return key, dict(h=h.astype(np.float32), v=v.astype(np.float32), mu=float(best.x[0]), alpha=float(best.x[2]), beta=float(best.x[3]), nu=float(best.x[4]), ll=-float(best.fun))
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]

def tests():
    # ADDED AFTER THE RUN WAS SEEN (2026-12-01; no predictions): the three coverage tests of r111 and r116, per stock, on
    # the model's VaR and on GARCH-t's, 2016 to 2024, from the saved rows. python tools/r122_model_final_form.py tests
    xlogy = lambda x, y_: np.where(x > 0, x * np.log(np.maximum(y_, 1e-300)), 0.0)
    def uc(h, a): n, x = len(h), float(h.sum()); p = x / n; return float(-2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p)))
    def ind(h):
        a_, b_ = h[:-1], h[1:]; n00 = float(((a_ == 0) & (b_ == 0)).sum()); n01 = float(((a_ == 0) & (b_ == 1)).sum()); n10 = float(((a_ == 1) & (b_ == 0)).sum()); n11 = float(((a_ == 1) & (b_ == 1)).sum()); p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
        return float(-2 * (xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p) - xlogy(n00, 1 - p01) - xlogy(n01, p01) - xlogy(n10, 1 - p11) - xlogy(n11, p11)))
    def date_only(h, X):
        p = float(h.mean())
        if p <= 0 or p >= 1: return np.nan
        try: Ci = np.linalg.inv(X.T @ X); b = Ci @ (X.T @ h); return float(b[1:] @ np.linalg.solve(Ci[1:, 1:], b[1:]) / (p * (1 - p)))
        except np.linalg.LinAlgError: return np.nan
    UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); R = np.load(os.path.join(UD, "r122rows.npz")); nid, typ, te = Z["nid"], Z["typ"], Z["te"]; y = Z["y"].astype(float); assert np.array_equal(R["nid"], nid)
    F = {"GARCH-t": (Z["mu"].astype(float), Z["sig"].astype(float), Z["nu"].astype(float)), "the model (r122)": (R["mu"].astype(float), np.sqrt(R["v"].astype(float)), R["nu"].astype(float))}; idx = [np.flatnonzero((nid == i) & te) for i in range(int(nid.max()) + 1)]; OUT = {"note": "added after the main run was seen; share of stocks rejected at 5%, 2016-2024"}
    for a in AL:
        OUT[str(a)] = {}
        for k, (c, s, v) in F.items():
            hit = (y <= c + s * tq(a, v)).astype(float); P = {"UC": [], "CC": [], "date terms only": []}
            for ii in idx:
                if len(ii) < 500: continue
                h = hit[ii]; r0 = (typ[ii] == 0).astype(float); r1 = (typ[ii] == 1).astype(float); P["UC"].append(float(stats.chi2.sf(uc(h, a), 1))); P["CC"].append(float(stats.chi2.sf(uc(h, a) + ind(h), 2)))
                if r0.sum() >= 8:
                    st_ = date_only(h, np.column_stack([np.ones(len(h)), r0, r1]))
                    if np.isfinite(st_): P["date terms only"].append(float(stats.chi2.sf(st_, 2)))
            OUT[str(a)][k] = {t_: round(float(np.mean(np.array(p_) < 0.05)), 3) for t_, p_ in P.items()}; OUT[str(a)][k]["names_tested"] = len(P["UC"])
    json.dump(OUT, open(os.path.join(OUTD, "coverage_tests.json"), "w"), indent=1); print(json.dumps(OUT))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tests": tests(); sys.exit()
    Z = np.load(os.path.join(ROOT, "data", "panels", "crsp_universe", "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, ms, H, mu, nu, mm, mn, sb = (Z[k].astype(float) for k in ("y", "sig", "ms", "H", "mu", "nu", "mm", "mn", "sb")); MAXN = int(os.environ.get("R122_MAXN", "1000000"))
    if MAXN < int(nid.max()) + 1: m_ = nid < MAXN; nid, dd, typ, te, y, sig, ms, H, mu, nu, mm, mn, sb = (x[m_] for x in (nid, dd, typ, te, y, sig, ms, H, mu, nu, mm, mn, sb))
    pre = ~te; o = typ == 2; nf = int(nid.max()) + 1; cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); NW = int(os.environ.get("R122_WORKERS", "6"))
    rr = np.flatnonzero(typ == 0); ev = pd.Series(rr).groupby(nid[rr]).cumcount().values; M = int(ev.max()) + 1
    def mat(v, fill=0.0): A = np.full((nf, M), fill); A[nid[rr], ev] = v; return A
    OK = mat(np.ones(len(rr))) > 0; PRE = mat(pre[rr].astype(float)) > 0
    def event_clock(cen, h, dfree, x0s):   # theta, a, b by likelihood on reaction days before 2016, given each stock's daily clock; returns the numbers and J by row
        E2 = mat((y[rr] - cen[rr]) ** 2); S2 = mat(h[rr], 1.0); NU = mat(dfree[rr], 5.0); SB = pd.Series(np.where(o & pre, h, np.nan)).groupby(nid).mean().values
        def jpath(th, a, b):
            Jm = np.empty((nf, M)); j = th * SB
            for n in range(M): Jm[:, n] = j; j = np.where(OK[:, n], np.maximum((1 - a - b) * th * SB + a * (E2[:, n] - S2[:, n]) + b * j, 0.0), j)
            return Jm
        def f(p): return 1e12 if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.999 else -float(ldens(np.sqrt(E2[PRE]), S2[PRE] + jpath(*p)[PRE], NU[PRE]).sum())
        best = None
        for x0 in x0s:
            r = optimize.minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
            if best is None or r.fun < best.fun: best = r
        J = np.zeros(len(y)); J[rr] = jpath(*best.x)[nid[rr], ev]; return [float(v) for v in best.x], J
    def kappa1(cen, h, dfree): m_ = pre & (typ == 1); return float(optimize.minimize_scalar(lambda k: -float(ldens(y[m_] - cen[m_], k * h[m_], dfree[m_]).sum()), bounds=(0.5, 6.0), method="bounded").x)
    def stage(J, k1):
        jobs = [(i, y[s:e].copy(), typ[s:e].copy(), te[s:e].copy(), None if J is None else J[s:e].copy(), k1) for i, (s, e) in enumerate(zip(st, en))]
        with Pool(NW) as pool: res = pool.map(work, jobs, chunksize=4)
        bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]; cat = lambda c: np.concatenate([r[c] for k, r in res]).astype(float); rep = lambda c: np.array([r[c] for k, r in res])[nid]
        return dict(h=cat("h"), v=cat("v"), mu=rep("mu"), nu=rep("nu"), ll=float(sum(r["ll"] for k, r in res)), med={c: round(float(np.median([r[c] for k, r in res])), 3) for c in ("alpha", "beta", "nu")})
    A = stage(None, 1.0); lg("stage A: %s, log-likelihood %.0f" % (A["med"], A["ll"])); pB, JB = event_clock(A["mu"], A["h"], A["nu"], ([4.5, 0.13, 0.85], [7.0, 0.05, 0.90])); kB = kappa1(A["mu"], A["h"], A["nu"]); lg("stage B: theta %.2f, a %.3f, b %.3f, kappa_1 %.2f" % (*pB, kB))
    C = stage(JB, kB); lg("stage C: %s, log-likelihood %.0f" % (C["med"], C["ll"])); pD, JD = event_clock(C["mu"], C["h"], C["nu"], (pB, [7.0, 0.05, 0.90])); kD = kappa1(C["mu"], C["h"], C["nu"]); lg("stage D: theta %.2f, a %.3f, b %.3f, kappa_1 %.2f" % (*pD, kD))
    vF = np.where(typ == 0, C["h"] + JD, np.where(typ == 1, kD * C["h"], C["h"]))   # the model: stage C's daily clock with stage D's numbers
    # ---- the earlier forms on the same rows: C1 and C2 of r116, and r121's best form (the lambda = 0 clock with its estimated announcement clock)
    p116 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r116", "universe.json")))["parameters_pre_2016"]; sd1 = np.where(typ == 0, p116["c0"] * ms, np.where(typ == 1, p116["c1"] * ms, ms)); J8 = np.where(np.isfinite(H), (1 - p116["w"]) * p116["theta"] * sb + p116["w"] * np.nan_to_num(H), p116["theta_no_history"] * sb); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J8), sd1)
    p121, J121 = event_clock(mm, ms ** 2, mn, ([4.5, 0.13, 0.85],)); sdE = np.where(typ == 0, np.sqrt(ms ** 2 + J121), sd1)
    F = {"GARCH-t": (mu, sig, nu), "C1": (mm, sd1, mn), "C2": (mm, sd2, mn), "r121's best form (scheduled days out of the daily clock, estimated announcement clock)": (mm, sdE, mn), "stage A (the stock's own fixed multiples, standardized surprise in the daily clock)": (A["mu"], np.sqrt(A["v"]), A["nu"]), "the model (r122)": (C["mu"], np.sqrt(vF), C["nu"])}; K = list(F)
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    OUT = {"universe": "r116's US common stocks; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (N1-N4)", "names": nf, "test_rows": int(te.sum()), "stage_A_median_parameters": A["med"], "stage_C_median_parameters": C["med"], "log_likelihood_pre_2016": {"stage A": round(A["ll"], 0), "stage C": round(C["ll"], 0)},
           "universe_numbers": {"stage B": {"theta": round(pB[0], 2), "a": round(pB[1], 3), "b": round(pB[2], 3), "kappa_1": round(kB, 2)}, "stage D": {"theta": round(pD[0], 2), "a": round(pD[1], 3), "b": round(pD[2], 3), "kappa_1": round(kD, 2), "persistence_per_announcement": round(pD[1] + pD[2], 3)}, "r121's form, re-estimated here": {"theta": round(p121[0], 2), "a": round(p121[1], 3), "b": round(p121[2], 3)}},
           "announcement_variance_over_ordinary_variance_on_reaction_days": {"median, before 2016": round(float(np.median((JD / C["h"])[pre & (typ == 0)])), 2), "median, 2016-2024": round(float(np.median((JD / C["h"])[te & (typ == 0)])), 2), "quartiles, 2016-2024": [round(float(np.quantile((JD / C["h"])[te & (typ == 0)], q)), 2) for q in (0.25, 0.75)]}}
    LS = {k: ldens(y - c, s ** 2, v) for k, (c, s, v) in F.items()}; OUT["log_predictive_density_2016_2024"] = {k: {"mean": round(float(LS[k][te].mean()), 4), "over_garch_t": round(float((LS[k] - LS[K[0]])[te].mean()), 4), "DM": dm(LS[k] - LS[K[0]], te), "on reaction days": round(float(LS[k][te & (typ == 0)].mean()), 3), "on other days": round(float(LS[k][te & o].mean()), 4)} for k in K}; OUT["log_predictive_density_2016_2024"]["highest"] = max(K, key=lambda k: LS[k][te].mean()); OUT["log_predictive_density_2016_2024"]["the model over r121's best form"] = {"difference": round(float((LS[K[5]] - LS[K[3]])[te].mean()), 4), "DM": dm(LS[K[5]] - LS[K[3]], te)}
    for a in AL:
        V = {k: c + s * tq(a, v) for k, (c, s, v) in F.items()}; L = {k: pin(y, v, a) for k, v in V.items()}; ref = L[K[0]]; pts = lambda k, r_, m=te: {"points_of_garch_t_loss": round(100 * float((L[r_] - L[k])[m].sum() / ref[te].sum()), 2), "DM": dm(L[r_] - L[k], m)}
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": round(100 * float((ref - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "breach_pct": {k: {"all days": round(100 * float((y <= v)[te].mean()), 2), "reaction days": round(100 * float((y <= v)[te & (typ == 0)].mean()), 2), "day after": round(100 * float((y <= v)[te & (typ == 1)].mean()), 2), "other days": round(100 * float((y <= v)[te & o].mean()), 2)} for k, v in V.items()},
                       "pairs": {"the model over r121's best form": pts(K[5], K[3]), "on reaction days": pts(K[5], K[3], te & (typ == 0)), "on other days": pts(K[5], K[3], te & o), "the model over C2": pts(K[5], K[2]), "the model over stage A": pts(K[5], K[4])}}
        lg("%s%%: gains %s | pairs %s | reaction-day breach %s" % (100 * a, {k[:12]: (v["gain"], v["DM"]) for k, v in OUT[str(a)]["gain_over_garch_t_pct"].items()}, OUT[str(a)]["pairs"], {k[:12]: v["reaction days"] for k, v in OUT[str(a)]["breach_pct"].items()}))
    if MAXN >= 1000000:
        json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); np.savez_compressed(os.path.join(ROOT, "data", "panels", "crsp_universe", "r122rows.npz"), nid=nid.astype(np.int32), d=dd, y=y.astype(np.float32), typ=typ, te=te, h=C["h"].astype(np.float32), v=vF.astype(np.float32), J=JD.astype(np.float32), mu=C["mu"].astype(np.float32), nu=C["nu"].astype(np.float32))
    lg("numbers %s | ratio %s | log density %s" % (OUT["universe_numbers"], OUT["announcement_variance_over_ordinary_variance_on_reaction_days"], {k[:12]: v for k, v in OUT["log_predictive_density_2016_2024"].items()}))
