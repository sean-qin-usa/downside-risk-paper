# r127: the announcement clock with a common level and a scale that follows the daily clock.
#
# r126 measured where the model of r122 falls short on reaction days. It is scale, not tail shape or skewness: the
# mean of the squared standardized surprise is 1.27 on test reaction days (1.14 before 2016), and the upper 2.5%
# quantile is breached as often as the lower (3.63% and 3.67%). Two patterns sit under that number, and both are
# already in the estimation sample:
#   (i)  a common level. The ratio of realized to forecast announcement variance, summed over the firms reporting in a
#        calendar quarter, ranges from 0.51 to 2.43 across quarters and has a first autocorrelation of 0.61;
#   (ii) the daily clock. Within a quarter, the fifth of reaction days on which the firm's daily clock h is lowest
#        relative to its own average has a mean squared standardized surprise of 0.88, and the highest fifth 1.26:
#        the announcement variance is larger when the stock is already volatile, and the model anchors it to the
#        firm's average level hbar.
# This script adds one number for each to the announcement clock and estimates them, with the clock's three, by
# likelihood on reaction days before 2016:
#     v_t = h_t + m_t J_n (h_t / hbar)^gamma                                   on the firm's n-th reaction day,
#     firm's clock:   J_{n+1} = max{(1 - a - b) theta hbar + a (e_n^2 - h_n) / (m_t (h_t / hbar)^gamma) + b J_n, 0},
#     common level:   m <- m [1 + w (ubar - 1)],  w = 1 - (1 - lambda)^N,  after each date with N reaction days,
#                     ubar the mean over the N firms of (nu + 1) z^2 / (nu - 2 + z^2), z^2 = e^2 / v,
# with m = 1 at the start. ubar is the score of a Student-t likelihood with respect to a common scale: it has mean one
# when the scale is right and is bounded, so one crash does not move the level. m_t uses reaction days strictly before
# t, so within an earnings season the firms that report late are forecast with what the early ones showed.
# gamma = 0 and lambda = 0 is the model of r122; gamma = 1 with a constant clock is a multiple of the current variance.
# Forms scored (2016 to 2024, parameters from before 2016): the scale term alone, the common level alone, both (first
# on r122's daily clocks, then with every stock's daily clock re-estimated given the new announcement variance and the
# numbers estimated again), both with the level updated by the raw ratio sum(e^2 - h) / sum(J (h / hbar)^gamma) in
# place of the score (declared here as a variant, not the main form), and both with the level also applied to the day
# after, v_t = h_t [1 + m_t (kappa_1 - 1)].
#
# Written on 2026-12-03 with every result to r126 known, including its step F. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  H1. (check) With gamma = 0, lambda = 0 and r122's numbers the code reproduces r122's announcement variance.
#  H2. gamma is between 0.15 and 0.45, alone and with the common level.
#  H3. The common level has a half-life between 200 and 2,000 announcements (lambda between 0.00035 and 0.0035).
#  H4. Calibration. With both, the mean of z^2 on test reaction days falls from 1.27 to between 1.00 and 1.12; the VaR
#      is breached on 2.6% to 3.2% of test reaction days at 2.5% (3.67% now) and on 1.10% to 1.45% at 1% (1.66% now).
#  H5. Loss. With both, the model's quantile loss falls by 0.10 to 0.35 points of GARCH-t's loss at 2.5% and by 0.15 to
#      0.60 at 1%, Diebold-Mariano statistics above 3 (gains over GARCH-t of 8.3% to 8.6% and 13.3% to 13.75%).
#  H6. Out of sample the common level is worth more than the scale term at both levels.
#  H7. The per-stock test on date terms rejects the model with both for 9% to 14% of stocks at 2.5% (15.8% now);
#      unconditional coverage stays within 2 points of 25.1%.
#  H8. Re-estimating the daily clocks changes the gain by less than 0.05 points at both levels and gamma by less than 0.05.
#  H9. (low confidence) The level applied to the day after lowers its breach rate at 2.5% from 3.42% to 2.8% to 3.3%
#      without raising the loss.
# How to read it. If H4 and H5 hold, the shortfall of r124 is explained and removed, and the model has a third
# element: a level of announcement variance common to all firms, learned in real time. If the calibration does not
# improve (breach above 3.3%), the diagnosis of r126 stands but the level cannot be forecast from what is known the
# evening before, and the paper says that.
# ADDED AFTER THE RUN WAS SEEN (2026-12-03). The code kept the common level between 0.2 and 5 as a safeguard that was
# not expected to bind and is not in the description above. It binds: the level is at 5 on more than a quarter of the
# reaction dates of 2016 to 2024. The level has no anchor (theta is estimated with it and fell from 4.47 to 2.36, so
# m = 1 is only its starting value), so a bound at 5 is a bound on how far the announcement variance can rise. A second
# run widens the bounds to 0.01 and 100 and estimates everything again; it also adds the full form of the last variant
# (level on the day after, daily clocks re-estimated), which the first run had only on r122's daily clocks. Its
# results are in universe_wide_bounds.json; universe.json is the run as first designed. Expectations for the second
# run, written before it: W1, the level exceeds 5 during 2016 to 2024; W2, the VaR is breached on 2.5% to 3.0% of
# test reaction days at 2.5%; W3, the fall in loss is at least that of the first run (0.15 and 0.19 points).
#   python tools/r127_common_level.py          the run as first designed
#   python tools/r127_common_level.py split    the form kept, on the split dates 2012 and 2018 (predictions X1-X3 in split())
#   R127_BOUNDS=0.01,100 python tools/r127_common_level.py     the second run
# (needs r116rows.npz and r122rows.npz under data/panels/crsp_universe/, and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats, optimize
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r127"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
CSRC = r"""#include <math.h>
#include <stdlib.h>
void aclock(const int* fi, const double* x, const double* hh, const double* lr, const double* nu, const int* gs, int ng, const double* SB, int nf,
            double th, double a, double b, double gam, double lam, int raw, double mlo, double mhi, double* J, double* mdate){
    double* j = (double*)malloc(nf * sizeof(double)); double m = 1.0; for (int i = 0; i < nf; i++) j[i] = th * SB[i];
    for (int g = 0; g < ng; g++){
        int s = gs[g], e = gs[g + 1], n = e - s; double su = 0.0, sx = 0.0, sb = 0.0; mdate[g] = m;
        for (int k = s; k < e; k++){
            int f = fi[k]; double gg = gam == 0.0 ? 1.0 : exp(gam * lr[k]); double base = j[f] * gg; double Jk = m * base; J[k] = Jk;
            double z2 = (x[k] + hh[k]) / (hh[k] + Jk); su += (nu[k] + 1.0) * z2 / (nu[k] - 2.0 + z2); sx += x[k]; sb += base;
            double jn = (1.0 - a - b) * th * SB[f] + a * x[k] / (m * gg) + b * j[f]; j[f] = jn > 0.0 ? jn : 0.0; }
        if (lam > 0.0){ double w = 1.0 - pow(1.0 - lam, (double)n); if (!raw) m = m * (1.0 + w * (su / n - 1.0)); else if (sb > 0.0) m = (1.0 - w) * m + w * sx / sb; if (m < mlo) m = mlo; if (m > mhi) m = mhi; }
    }
    mdate[ng] = m; free(j);
}
"""
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r127_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so):
        src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src, "-lm"]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.aclock.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]; L.aclock.restype = None; return L
def clock_factory(LIB, y, nid, dd, typ, te, MLO, MHI):   # the class below, for one set of rows and one estimation period (te False)
    pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; nf = int(nid.max()) + 1
    rr = np.flatnonzero(r0); rs = rr[np.argsort(dd[rr], kind="stable")]; gd, gs0 = np.unique(dd[rs], return_index=True); gs = np.ascontiguousarray(np.concatenate([gs0, [len(rs)]]).astype(np.int32)); ng = len(gd); fi = np.ascontiguousarray(nid[rs].astype(np.int32)); PRE = pre[rs]; a1 = np.flatnonzero(r1); gi1 = np.searchsorted(gd, dd[a1], "left")
    class Clock:   # the announcement clock on one set of daily clocks (h, centre, degrees of freedom by row)
        def __init__(s, h, cen, nu):
            s.h, s.cen, s.nu = h, cen, nu; s.SB = np.ascontiguousarray(pd.Series(np.where(o & pre, h, np.nan)).groupby(nid).mean().values); s.e = (y - cen)[rs]; s.hh = np.ascontiguousarray(h[rs]); s.x = np.ascontiguousarray(s.e ** 2 - s.hh); s.lr = np.ascontiguousarray(np.log(s.hh / s.SB[fi])); s.nn = np.ascontiguousarray(nu[rs])
        def path(s, th, a, b, gam, lam, raw=0):
            J = np.empty(len(rs)); md = np.empty(ng + 1); LIB.aclock(fi.ctypes.data, s.x.ctypes.data, s.hh.ctypes.data, s.lr.ctypes.data, s.nn.ctypes.data, gs.ctypes.data, ng, s.SB.ctypes.data, nf, th, a, b, gam, lam, raw, MLO, MHI, J.ctypes.data, md.ctypes.data); return J, md
        def fit(s, free_gam, free_lam, x0, raw=0, fixed=(0.0, 0.0)):   # likelihood on reaction days of the estimation period; fixed: gamma and lambda where they are not free (r129)
            def unpack(p): return p[0], p[1], p[2], (p[3] if free_gam else fixed[0]), (math.exp(p[3 + free_gam]) if free_lam else fixed[1])
            def f(p):
                th, a, b, gam, lam = unpack(p)
                if th <= 0 or a < 0 or b < 0 or a + b >= 0.999 or abs(gam) > 1.5 or lam > 0.2: return 1e12
                J, _ = s.path(th, a, b, gam, lam, raw); return -float(M.ldens(s.e[PRE], (s.hh + J)[PRE], s.nn[PRE]).sum())
            best = None
            for g0 in ((0.3, math.log(0.001)), (0.1, math.log(0.004))):
                p0 = list(x0) + ([g0[0]] if free_gam else []) + ([g0[1]] if free_lam else []); r = optimize.minimize(f, p0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 4000, "maxfev": 4000})
                if best is None or r.fun < best.fun: best = r
                if not (free_gam or free_lam): break
            return unpack(best.x), -float(best.fun)
        def rows(s, p, raw=0):   # announcement variance by row and the common level entering each day-after row
            J, md = s.path(*p, raw); Jr = np.zeros(len(y)); Jr[rs] = J; m1 = np.ones(len(y)); m1[a1] = md[gi1]; return Jr, m1, md
        def kappa1(s, m1=None):
            m_ = pre & r1; w = 1.0 if m1 is None else m1[m_]; return float(optimize.minimize_scalar(lambda k: -float(M.ldens(y[m_] - s.cen[m_], s.h[m_] * (1.0 + w * (k - 1.0)), s.nu[m_]).sum()), bounds=(0.5, 6.0), method="bounded").x)
    return Clock, gd, len(rs)
def split():
    # ADDED AFTER THE TWO RUNS ABOVE WERE SEEN (2026-12-03): the form kept (both terms, bounds that never bind, daily
    # clocks re-estimated) on the two other split dates of r124. Everything is estimated to the end of the year named
    # and scored from the next year to 2024. Known beforehand from r124: the model of r122 is breached on 3.25% of
    # scored reaction days at 2.5% and 1.47% at 1% in the 2012 split, and on 3.58% and 1.56% in the 2018 split.
    # PREDICTIONS, WRITTEN BEFORE THIS RAN:
    #  X1. With both terms the VaR is breached on 2.3% to 2.9% of scored reaction days at 2.5% and on 0.85% to 1.25%
    #      at 1%, in both splits.
    #  X2. The loss falls by 0.08 to 0.30 points of GARCH-t's loss at 2.5% and by 0.10 to 0.40 at 1%, in both, with
    #      Diebold-Mariano statistics above 2.5.
    #  X3. gamma is between 0.35 and 0.60 and the half-life of the level between 80 and 400 announcements, in both.
    LIB = _lib(); nid0, dd0, typ0, te0, y0 = T.load(); OUT = {"note": "the form kept in the second run of r127, estimated to the end of the year named and scored from the next year to 2024; predictions X1-X3 in the script", "bounds on the common level": [0.01, 100.0], "splits": {}}
    for yr in (2012, 2018):
        cutd = int((np.datetime64("%d-12-31" % yr) - np.datetime64("1970-01-01")).astype(int)); te_ = dd0 > cutd; g = pd.DataFrame({"n": nid0, "pre": ~te_, "r0pre": (~te_) & (typ0 == 0), "te": te_}).groupby("n").sum(); keep = g.index[(g.pre >= 1000) & (g.r0pre >= 12) & (g.te >= 250)].values
        m = np.isin(nid0, keep); nid = pd.factorize(nid0[m])[0].astype(np.int64); dd, typ, te, y = dd0[m], typ0[m], te_[m], y0[m]; pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; dm = T.dmf(dd); lg("split %d: %d stocks, %d rows, %d scored" % (yr, len(keep), len(y), te.sum()))
        Clock, gd, _ = clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); G = T.stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = T.stage(y, typ, te, nid, None, 1.0)
        CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); C = T.stage(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, llD = CC.fit(False, False, pB[:3]); JD, _, _ = CC.rows(pD); kD = CC.kappa1(); vM = np.where(r0, C["h"] + JD, np.where(r1, kD * C["h"], C["h"]))
        p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); S = T.stage(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, ll5 = C5.fit(True, True, p3[:3]); J5, _, md = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"]))
        F = {"GARCH-t": (G["mu"], np.sqrt(G["v"]), G["nu"]), "the model of r122": (C["mu"], np.sqrt(vM), C["nu"]), "with the common level and the scale term": (S["mu"], np.sqrt(v5), S["nu"])}; K = list(F); Z2 = {k: ((y - c) / s) ** 2 for k, (c, s, v) in F.items()}
        row = {"stocks": int(len(keep)), "scored_rows": int(te.sum()), "scored_reaction_days": int((te & r0).sum()), "numbers, the model of r122": {"theta": R(pD[0], 2), "a": R(pD[1]), "b": R(pD[2]), "kappa_1": R(kD, 2)}, "numbers, with both terms": {"theta": R(p5[0], 2), "a": R(p5[1]), "b": R(p5[2]), "gamma": R(p5[3]), "lambda": R(p5[4], 5), "half_life_in_announcements": R(math.log(2) / p5[4], 0), "kappa_1": R(k5, 2)},
               "mean squared standardized surprise on scored reaction days": {k: R(Z2[k][te & r0].mean()) for k in K[1:]}, "common level over the scored period: min, quartiles, max over reaction dates": [R(q, 2) for q in np.quantile(md[:-1][gd > cutd], [0, 0.25, 0.5, 0.75, 1])]}
        for a in AL:
            V = {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()}; L = {k: M.pin(y, V[k], a) for k in K}; ref = L[K[0]]; tot = ref[te].sum()
            row[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": R(100 * (ref - L[k])[te].sum() / tot, 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "both terms over the model of r122": {"points_of_garch_t_loss": R(100 * (L[K[1]] - L[K[2]])[te].sum() / tot, 3), "DM": dm(L[K[1]] - L[K[2]], te)},
                           "breach_pct": {k: {lab: R(100 * (y <= V[k])[te & c_].mean(), 2) for lab, c_ in (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))} for k in K}}
        OUT["splits"][str(yr)] = row; lg("split %d: %s" % (yr, json.dumps(row))); json.dump(OUT, open(os.path.join(OUTD, "split_dates.json"), "w"), indent=1)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "split": split(); sys.exit()
    LIB = _lib(); MLO, MHI = (float(x) for x in os.environ.get("R127_BOUNDS", "0.2,5").split(",")); WIDE = (MLO, MHI) != (0.2, 5.0); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); B = np.load(os.path.join(UD, "r122rows.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; assert np.array_equal(B["nid"], nid)
    y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); h2, v2, J2, mu2, nu2 = (B[k].astype(float) for k in ("h", "v", "J", "mu", "nu")); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; nf = int(nid.max()) + 1
    Clock, gd, nrs = clock_factory(LIB, y, nid, dd, typ, te, MLO, MHI)
    P122 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r122", "universe.json")))["universe_numbers"]["stage D"]; lg("%d reaction days on %d dates, %d stocks" % (nrs, len(gd), nf))
    C2 = Clock(h2, mu2, nu2); p0 = (P122["theta"], P122["a"], P122["b"]); pc, ll0 = C2.fit(False, False, p0); Jc, _, _ = C2.rows(pc); k1 = C2.kappa1(); chk = float(np.max(np.abs(Jc[r0] - J2[r0]) / np.maximum(J2[r0], 1e-12))); lg("check: theta %.2f a %.3f b %.3f kappa_1 %.2f, largest relative difference from r122's J %.4f, log-likelihood %.0f" % (*pc[:3], k1, chk, ll0))
    F = {"GARCH-t": (mu0, sig, nu0), "the model (r122)": (mu2, np.sqrt(v2), nu2)}; PAR = {"the model (r122), re-estimated here": {"theta": R(pc[0], 2), "a": R(pc[1]), "b": R(pc[2]), "kappa_1": R(k1, 2), "log_likelihood_reaction_days_pre_2016": R(ll0, 0), "largest relative difference from r122's announcement variance": R(chk, 4)}}; MD = {}
    def add(name, clk, p, ll, raw=0, after=False):
        Jr, m1, md = clk.rows(p, raw); kk = clk.kappa1(m1 if after else None); v = np.where(r0, clk.h + Jr, np.where(r1, clk.h * (1.0 + (m1 if after else 1.0) * (kk - 1.0)), clk.h)); F[name] = (clk.cen, np.sqrt(v), clk.nu); MD[name] = md
        PAR[name] = {"theta": R(p[0], 2), "a": R(p[1]), "b": R(p[2]), "gamma": R(p[3]), "lambda": R(p[4], 5), "half_life_in_announcements": (R(math.log(2) / p[4], 0) if p[4] > 0 else None), "kappa_1": R(kk, 2), "log_likelihood_reaction_days_pre_2016": R(ll, 0), "over the model": R(ll - ll0, 0)}; lg("%s: %s" % (name, PAR[name])); return Jr, kk
    K1, K2, K3, K3R, K4, K5, K6 = "scale term only", "common level only", "both", "both, level updated by the raw ratio", "both, level also on the day after", "both, daily clocks re-estimated", "both, level also on the day after, daily clocks re-estimated"
    p, ll = C2.fit(True, False, pc[:3]); add(K1, C2, p, ll); p, ll = C2.fit(False, True, pc[:3]); add(K2, C2, p, ll); p3, ll3 = C2.fit(True, True, pc[:3]); J3, k3 = add(K3, C2, p3, ll3); p, ll = C2.fit(True, True, pc[:3], raw=1); add(K3R, C2, p, ll, raw=1); J4, k4 = add(K4, C2, p3, ll3, after=True)
    S = T.stage(y, typ, te, nid, J3, k3); lg("daily clocks re-estimated: %s" % S["med"]); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, ll5 = C5.fit(True, True, p3[:3]); add(K5, C5, p5, ll5); PAR[K5]["median daily-clock parameters"] = S["med"]; PAR[K5]["note"] = "its likelihood is on re-estimated daily clocks and is not comparable with the rows above"
    if WIDE:   # the full form of the last variant: the day after enters each stock's daily-clock fit as a scheduled day with variance h [1 + m (kappa_1 - 1)]
        _, m1, _ = C2.rows(p3); S6 = T.stage(y, np.where(r1, 0, typ).astype(typ.dtype), te, nid, np.where(r1, m1 * (k4 - 1.0) * C2.h, J4), k4); lg("daily clocks re-estimated with the level on the day after: %s" % S6["med"]); C6 = Clock(S6["h"], S6["mu"], S6["nu"]); p6, ll6 = C6.fit(True, True, p3[:3]); add(K6, C6, p6, ll6, after=True); PAR[K6]["median daily-clock parameters"] = S6["med"]; PAR[K6]["note"] = PAR[K5]["note"]
    K = list(F); KM = (K2, K3, K5) + ((K6,) if WIDE else ()); HOF = lambda k: C5 if k == K5 else (C6 if k == K6 else C2)
    def dm(d_, m):
        s = pd.Series(d_[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    yr = pd.to_datetime(gd, unit="D").year.values; qk = (pd.to_datetime(dd, unit="D").year * 4 + pd.to_datetime(dd, unit="D").quarter - 1).values
    OUT = {"universe": "the 1,830 stocks and rows of r116 and r122; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (H1-H9)", "names": nf, "test_rows": int(te.sum()), "parameters_pre_2016": PAR,
           "common level at the first reaction date of each year": {k: {str(int(yy)): R(MD[k][np.flatnonzero(yr == yy)[0]], 2) for yy in sorted(set(yr))} for k in KM}, "common level, 2016-2024: min, quartiles, max over reaction dates": {k: [R(q, 2) for q in np.quantile(MD[k][:-1][yr >= 2016], [0, 0.25, 0.5, 0.75, 1])] for k in KM}, "bounds on the common level": [MLO, MHI], "share of reaction dates in 2016-2024 with the level at its upper bound": {k: R(np.mean(MD[k][:-1][yr >= 2016] >= MHI - 1e-9)) for k in KM}}
    Z2 = {k: ((y - c) / s) ** 2 for k, (c, s, v) in F.items()}; LS = {k: M.ldens(y - c, s ** 2, v) for k, (c, s, v) in F.items()}
    OUT["mean squared standardized surprise"] = {k: {"reaction days, before 2016": R(Z2[k][r0 & pre].mean()), "reaction days, 2016-2024": R(Z2[k][r0 & te].mean()), "day after, 2016-2024": R(Z2[k][r1 & te].mean()), "ordinary days, 2016-2024": R(Z2[k][o & te].mean())} for k in K}
    def fifths(k, m):
        c, s, v = F[k]; hb = HOF(k).SB[nid]; hh = HOF(k).h; g = np.full(len(y), -1); g[m] = pd.Series((hh / hb)[m]).groupby(qk[m]).transform(lambda s_: pd.qcut(s_.rank(method="first"), 5, labels=False)).values; return [R(Z2[k][m & (g == j)].mean()) for j in range(5)]
    def quarters(k, m):
        c, s, v = F[k]; hh = HOF(k).h; Q = pd.DataFrame({"q": qk[m], "num": ((y - c) ** 2 - hh)[m], "den": (s ** 2 - hh)[m]}).groupby("q").agg(num=("num", "sum"), den=("den", "sum"), n=("num", "size")); Q = Q[Q.n >= 500]; r = (Q.num / Q.den).values; return {"quarters": int(len(Q)), "min, quartiles, max": [R(q, 2) for q in np.quantile(r, [0, 0.25, 0.5, 0.75, 1])], "standard deviation": R(r.std()), "first autocorrelation": R(np.corrcoef(r[1:], r[:-1])[0, 1], 2)}
    OUT["mean z^2 on test reaction days by fifths of h / hbar within the quarter"] = {k: fifths(k, r0 & te) for k in K[1:]}; OUT["ratio of realized to forecast announcement variance by quarter, 2016-2024"] = {k: quarters(k, r0 & te) for k in K[1:]}; OUT["the same, before 2016"] = {k: quarters(k, r0 & pre) for k in K[1:]}
    OUT["log predictive density, 2016-2024, over the model (r122)"] = {k: {"all days": R((LS[k] - LS[K[1]])[te].mean(), 5), "DM": dm(LS[k] - LS[K[1]], te), "reaction days": R((LS[k] - LS[K[1]])[te & r0].mean(), 4), "DM reaction days": dm(LS[k] - LS[K[1]], te & r0)} for k in K[2:]}
    idx = [ii for ii in (np.flatnonzero((nid == i) & te) for i in range(nf)) if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8]; C95 = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2))
    for a in AL:
        V = {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()}; L = {k: M.pin(y, V[k], a) for k in K}; ref = L[K[0]]; tot = ref[te].sum(); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o)); row = {}
        row["gain_over_garch_t_pct"] = {k: {"gain": R(100 * (ref - L[k])[te].sum() / tot, 2), "DM": dm(ref - L[k], te)} for k in K[1:]}
        row["over the model (r122), points of GARCH-t's loss"] = {k: {"points": R(100 * (L[K[1]] - L[k])[te].sum() / tot, 3), "DM": dm(L[K[1]] - L[k], te), "reaction days, percent of the model's loss there": R(100 * (L[K[1]] - L[k])[te & r0].sum() / L[K[1]][te & r0].sum(), 2), "DM reaction days": dm(L[K[1]] - L[k], te & r0), "day after, percent": R(100 * (L[K[1]] - L[k])[te & r1].sum() / L[K[1]][te & r1].sum(), 2)} for k in K[2:]}
        row["breach_pct, lower tail"] = {k: {lab: R(100 * (y <= V[k])[te & c_].mean(), 2) for lab, c_ in CELL} for k in K}; row["breach_pct, reaction days before 2016"] = {k: R(100 * (y <= V[k])[pre & r0].mean(), 2) for k in K[1:]}
        row["breach_pct on reaction days by year"] = {k: {str(int(yy)): R(100 * (y <= V[k])[r0 & te & (pd.to_datetime(dd, unit="D").year.values == yy)].mean(), 2) for yy in range(2016, 2025)} for k in (K[1],) + KM[1:]}
        rej = {k: [] for k in (K[0], K[1]) + KM[1:]}
        for ii in idx:
            X = np.column_stack([np.ones(len(ii)), (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float)])
            for k in rej: rej[k].append([float(t_[0]) for t_ in T.three((y[ii] <= V[k][ii])[None, :].astype(np.float64), X, a)])
        row["share of stocks rejected at 5% (asymptotic critical values)"] = {k: {n_: R(np.nanmean(np.where(np.isfinite(np.array(rej[k])[:, j]), np.array(rej[k])[:, j] > C95[j], np.nan)), 3) for j, n_ in enumerate(("unconditional coverage", "conditional coverage", "date terms"))} for k in rej}; row["stocks tested"] = len(idx)
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps({k_: row[k_] for k_ in ("gain_over_garch_t_pct", "over the model (r122), points of GARCH-t's loss", "breach_pct, lower tail", "share of stocks rejected at 5% (asymptotic critical values)")})))
    json.dump(OUT, open(os.path.join(OUTD, "universe_wide_bounds.json" if WIDE else "universe.json"), "w"), indent=1); lg("wrote the result file")
    if os.environ.get("R127_SAVE") == "1":   # the rows of the form kept (both terms, daily clocks re-estimated) and, in the second run, of the day-after variant
        sv = {}
        for tag, kk in (("", K5),) + ((("_after", K6),) if WIDE else ()): c, s, v = F[kk]; sv.update({"v" + tag: (s ** 2).astype(np.float32), "mu" + tag: c.astype(np.float32), "nu" + tag: v.astype(np.float32), "h" + tag: HOF(kk).h.astype(np.float32)})
        np.savez(os.path.join(UD, "r127rows_wide.npz" if WIDE else "r127rows.npz"), **sv); lg("saved the rows")
