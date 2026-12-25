# r154: the two published daily designs with the announcement days kept in their recursions.
#
# The third core finding is that the model's announcement variance repairs designs it was not built for. In r119,
# r123 and r128 the asymmetric CAViaR (Engle and Manganelli 2004) and the one-factor score-driven model (Patton,
# Ziegel and Chen 2019) were given the date in one way: the reaction day and the day after were left out of the
# estimation loss and did not drive the recursion (it ran on ordinary days only, and the state was carried across
# the two days). The model's own daily clock does not do that. It keeps the two days in, with the squared return
# divided by the day's variance multiple, and the model's specification test preferred that treatment (it was worth
# 0.11 points of GARCH-t's loss at 2.5%, Diebold-Mariano 3.5, to the model). A reader can fairly say the two designs
# were handicapped against the model. This script gives them the model's treatment:
#   L  left out: r128's forecasts, rebuilt from the stored rows (they must reproduce r128's numbers).
#   K  kept in: the recursion runs on every day. On a scheduled day the forecast is the state times the day's
#      multiplier c_t, and the return that drives the recursion is y_t / c_t. The multipliers are r128's, so that
#      nothing else differs: on a reaction day c_t = sqrt(1 + J_t k2 / q_t^2), where J_t is the announcement
#      variance of the paper's model (v - h of r127's saved rows), q_t the state and k2 the stock's constant from
#      the left-out fit (the ratio of its mean squared forecast to the mean squared return on ordinary days before
#      2016, as in r128); on the day after c_t is the design's multiplier of r119 (1.4 for both). The design's
#      parameters are estimated again per stock and level by its own loss (the quantile loss; the FZ0 loss) on all
#      days before 2016, the two scheduled days included, with r119's starting grid and optimiser. For the
#      score-driven model the forcing variable is unchanged by the deflation (it is a function of y / e).
# Nothing is chosen here. Same 1,830 stocks and rows; estimated before 2016, scored 2016 to 2024.
#
# Known when this was written (2026-12-24): with scheduled days left out and the announcement variance of r127
# (r128) CAViaR gains 9.01% and 13.16% over GARCH-t and is breached on 2.98% and 1.32% of reaction days; the
# score-driven model gains 6.39% and 8.35% and is breached on 3.08% and 1.19%. Against the model CAViaR's loss is
# 0.65% lower at 2.5% (Diebold-Mariano 1.96; ordinary days 0.70%, 2.05) and 0.23% higher at 1% (-0.39); the
# score-driven model is 2.22% and 5.78% behind. The treatment tested here was worth 0.11 points to the model
# (above), and a GJR-GARCH with scheduled days kept in and the model's multiples is 1.0 points ahead of the model
# (r150), all of it on ordinary days.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  V1. Keeping the scheduled days in lowers each design's loss over all days by between -0.05 and +0.25 points of
#      GARCH-t's loss at 2.5% and by between -0.10 and +0.35 at 1%: the same order as the 0.11 points it was worth
#      to the model.
#  V2. With the days kept in, each design is breached on 2.7% to 3.4% of reaction days at 2.5%, and at 1% within
#      0.3 points of its rate with the days left out (1.32% and 1.19%).
#  V3. CAViaR with the days kept in, against the model over all days: its loss is lower by 0.4% to 1.1% of the
#      model's at 2.5%, Diebold-Mariano statistic between 1.3 and 3.3; at 1% the difference is between -0.6% and
#      +0.6% with a statistic below 2 in absolute value. On reaction days at 2.5% the statistic is below 2 in
#      absolute value.
#  V4. The score-driven model with the days kept in stays behind the model by 1.5% to 2.6% at 2.5% and by 5.0% to
#      6.4% at 1%, statistics beyond -2.
# What the outcome will mean. If V1 holds, the comparison of Section 7 did not depend on how the rivals' recursions
# treated the two days, and the paper can say so. If the gain is above 0.25 points for a design, the rivals were
# understated and the paper's table must carry the kept-in forecasts. If CAViaR's lead over the model at 2.5% has
# a statistic above 2.5, the sentence that the two cannot be told apart at that level is wrong and is to be
# replaced by the statement that CAViaR with the date is ahead there.
# Code test before the run: R154_MAXN=30 (30 stocks) checks that with no scheduled days the two routines below
# return the losses and paths of code/paper/tail_recursions.c and that the forecasts are finite; it prints no
# score. The full run stops if the left-out forecasts rebuilt here do not reproduce r128's gains. It passed
# (2026-12-24).
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-25). All four predictions held, and CAViaR's lead over the model at
# 2.5% has a statistic of 2.74, so by the rule above the paper's sentence is replaced. For the paper's table of
# designs the script now also reports what the date adds to each design's own loss without the date (r119's
# forecasts as published), for both treatments, and with R154_SAVE=1 it stores the kept-in forecasts
# (r154rows.npz, not in the repository) for later comparisons. Nothing is fitted differently and the numbers
# above are unchanged.
# Usage: python tools/r154_designs_with_scheduled_days_kept.py
#        (needs r116rows.npz, r119rows.npz and r127rows_wide.npz under data/panels/crsp_universe/, and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, tempfile, hashlib, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import r119_published_designs as P
ROOT = P.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r154"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", "crsp_universe", f); RES = lambda r: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", r, "universe.json")))
AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq, tes, pin, fz0 = P.tq, P.tes, P.pin, P.fz0; MAXN = int(os.environ.get("R154_MAXN", "0")); R = lambda x, k=2: round(float(x), k)
CSRC = r"""
#include <math.h>
static double mult(signed char ty, double J, double k2, double f, double c1) {
    if (ty == 0) { double ff = f * f; if (ff < 1e-12) ff = 1e-12; return sqrt(1.0 + J * k2 / ff); }
    return ty == 1 ? c1 : 1.0;
}
double caviar_k(const double *y, const signed char *typ, const double *J, int n, const double *b, double q0, double alpha, double k2, double c1, int nl, double *q, double *cm) {
    double s = 0.0, f = q0;
    for (int t = 0; t < n; t++) {
        double c = mult(typ[t], J[t], k2, f, c1), yd = y[t] / c;
        if (q) { q[t] = f; cm[t] = c; }
        if (t < nl) { double u = y[t] - f * c; s += u >= 0 ? alpha * u : (alpha - 1.0) * u; }
        double yp = yd > 0 ? yd : 0.0, ym = yd < 0 ? -yd : 0.0;
        f = b[0] + b[1] * f + b[2] * yp + b[3] * ym;
        if (!(f > -1e6 && f < 1e6)) { if (!q) return 1e300; f = f > 0 ? 1e6 : -1e6; }
    }
    return s;
}
double gas_k(const double *y, const signed char *typ, const double *J, int n, double a, double b, double beta, double gamma, double k0, double alpha, double k2, double c1, int nl, double *kap, double *cm) {
    double s = 0.0, k = k0;
    for (int t = 0; t < n; t++) {
        double ek = exp(k), c = mult(typ[t], J[t], k2, a * ek, c1), v = a * ek * c, e = b * ek * c; int hit = y[t] <= v;
        if (kap) { kap[t] = k; cm[t] = c; }
        if (t < nl) s += (hit ? -(v - y[t]) / (alpha * e) : 0.0) + v / e + log(-e) - 1.0;
        k = beta * k + gamma * ((hit ? y[t] / (alpha * e) : 0.0) - 1.0);
        if (!(k == k)) { if (!kap) return 1e300; k = 0.0; }
        if (k > 6.0) k = 6.0;
        if (k < -6.0) k = -6.0;
    }
    return s;
}
"""
LIB = None; DBL = ctypes.POINTER(ctypes.c_double); SCH = ctypes.POINTER(ctypes.c_byte); ptr = lambda x: x.ctypes.data_as(DBL)
def load():
    global LIB
    so = os.path.join(tempfile.gettempdir(), "r154_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so): src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src, "-lm"]); os.replace(so + ".tmp", so)
    LIB = ctypes.CDLL(so); LIB.caviar_k.restype = ctypes.c_double; LIB.caviar_k.argtypes = [DBL, SCH, DBL, ctypes.c_int, DBL] + [ctypes.c_double] * 4 + [ctypes.c_int, DBL, DBL]
    LIB.gas_k.restype = ctypes.c_double; LIB.gas_k.argtypes = [DBL, SCH, DBL, ctypes.c_int] + [ctypes.c_double] * 8 + [ctypes.c_int, DBL, DBL]; P.load()

def fit_caviar_k(y, tp, J, ne, a, k2, c1, yo, neo):   # starting value and starting grid from the ordinary days, as in r119's left-out fit
    n = len(y); q0 = float(np.quantile(yo[:300], a)); qb = float(np.quantile(yo[:neo], a)); mp = float(np.maximum(yo[:neo], 0).mean()); mn = float(np.maximum(-yo[:neo], 0).mean()); buf = np.empty(4); tpp = tp.ctypes.data_as(SCH)
    def f(b):
        if abs(b[1]) >= 0.9999: return 1e300
        buf[:] = b; return LIB.caviar_k(ptr(y), tpp, ptr(J), ne, ptr(buf), q0, a, k2, c1, ne, None, None)
    starts = [np.array([(1 - b2) * qb - b3 * mp - b4 * mn, b2, b3, b4]) for b2 in (0.7, 0.8, 0.9, 0.95, 0.97) for b3 in (0.05, 0.0, -0.1, -0.2) for b4 in (-0.1, -0.2, -0.4, -0.6)]
    b, fun = P.polish(f, starts); q = np.empty(n); cm = np.empty(n); buf[:] = b; LIB.caviar_k(ptr(y), tpp, ptr(J), n, ptr(buf), q0, a, k2, c1, 0, ptr(q), ptr(cm)); return b, q, cm

def fit_gas_k(y, tp, J, ne, a, k2, c1, yo, neo):
    n = len(y); k0 = float(np.log(np.abs(yo[:300]).mean() / np.abs(yo[:neo]).mean())); va = float(np.quantile(yo[:neo], a)); ea = float(yo[:neo][yo[:neo] <= va].mean()); tpp = tp.ctypes.data_as(SCH)
    def f(x):
        if abs(x[2]) >= 0.9999 or abs(x[0]) > 20 or abs(x[1]) > 20: return 1e300
        a_ = -math.exp(x[0]); return LIB.gas_k(ptr(y), tpp, ptr(J), ne, a_, a_ - math.exp(x[1]), x[2], x[3], k0, a, k2, c1, ne, None, None)
    starts = [np.array([math.log(-va * s), math.log((va - ea) * s), be, ga]) for s in (0.8, 1.0, 1.25) for be in (0.9, 0.95, 0.98, 0.99, 0.995) for ga in (0.001, 0.003, 0.006, 0.012, 0.025, 0.05)]
    x, fun = P.polish(f, starts); a_ = -math.exp(x[0]); b_ = a_ - math.exp(x[1]); kap = np.empty(n); cm = np.empty(n); LIB.gas_k(ptr(y), tpp, ptr(J), n, a_, b_, x[2], x[3], k0, a, k2, c1, 0, ptr(kap), ptr(cm)); return np.array([a_, b_, x[2], x[3]]), kap, cm

def work(job):
    key, y, typ, J, ne, k2c, k2g, c1c, c1g = job
    try:
        if LIB is None: load()
        y = np.ascontiguousarray(y, dtype=np.float64); tp = np.ascontiguousarray(typ.astype(np.int8)); J = np.ascontiguousarray(J, dtype=np.float64); o = typ == 2; yo = np.ascontiguousarray(y[o]); neo = int(o[:ne].sum()); f32 = lambda x: np.asarray(x, dtype=np.float32); out = {"par": {}}
        for li, a in enumerate(AL):
            b, q, cm = fit_caviar_k(y, tp, J, ne, a, k2c[li], c1c, yo, neo); out["cavk_%d" % li] = f32(q * cm); out["par"]["cav_%d" % li] = b; out["bad_%d" % li] = float(np.mean(q >= 0))
            g, k, cm = fit_gas_k(y, tp, J, ne, a, k2g[li], c1g, yo, neo); out["gvk_%d" % li] = f32(g[0] * np.exp(k) * cm); out["gek_%d" % li] = f32(g[1] * np.exp(k) * cm); out["par"]["gas_%d" % li] = g; out["gk_%d" % li] = float(np.mean(np.abs(k) >= 5.999))
        return key, out
    except Exception as e:
        return key, "failed: %s" % str(e)[:150]

def code_test(y, typ, ne):   # with no scheduled days the routines equal r119's
    n = len(y); y = np.ascontiguousarray(y, dtype=np.float64); t2 = np.full(n, 2, dtype=np.int8); Z = np.zeros(n); b = np.array([-0.05, 0.9, 0.02, -0.25]); q1 = np.empty(n + 1); q2 = np.empty(n); cm = np.empty(n)
    l1 = P.LIB.caviar_as(ptr(y), n, ptr(b), -2.0, 0.025, ne, ptr(q1)); l2 = LIB.caviar_k(ptr(y), t2.ctypes.data_as(SCH), ptr(Z), n, ptr(b), -2.0, 0.025, 1.3, 1.4, ne, ptr(q2), ptr(cm)); assert abs(l1 - l2) < 1e-9 * abs(l1) and np.allclose(q1[:-1], q2) and np.all(cm == 1.0), "caviar_k differs from caviar_as"
    k1 = np.empty(n + 1); kk = np.empty(n); l1 = P.LIB.gas1f(ptr(y), n, -2.0, -2.8, 0.97, 0.01, 0.1, 0.025, ne, ptr(k1)); l2 = LIB.gas_k(ptr(y), t2.ctypes.data_as(SCH), ptr(Z), n, -2.0, -2.8, 0.97, 0.01, 0.1, 0.025, 1.3, 1.4, ne, ptr(kk), ptr(cm)); assert abs(l1 - l2) < 1e-9 * abs(l1) and np.allclose(k1[:-1], kk), "gas_k differs from gas1f"

if __name__ == "__main__":
    load(); A = np.load(DP("r116rows.npz")); D = np.load(DP("r119rows.npz")); W = np.load(DP("r127rows_wide.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); N = int(nid.max()) + 1
    cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; nn = min(N, MAXN) if MAXN else N; Mr = cut[nn]; pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; J7 = np.where(r0, v7 - h7, 0.0); P119 = RES("r119")["parameters_pre_2016"]; c1c, c1g = P119["CAViaR with the date"]["c1"], P119["score-driven with the date"]["c1"]
    m_ = pre & o; cnt = np.bincount(nid[m_], minlength=N); ysq = np.bincount(nid[m_], y[m_] ** 2, N) / cnt; k2of = lambda q: np.bincount(nid[m_], q[m_] ** 2, N) / cnt / ysq
    LQ = {(d_, li): D["%s_%d" % (k, li)].astype(float) for li in range(2) for d_, k in (("CAViaR", "cavm"), ("score-driven", "gvm"))}; LE = {li: D["gem_%d" % li].astype(float) for li in range(2)}; K2 = {k: k2of(q) for k, q in LQ.items()}
    code_test(y[cut[0]:cut[1]], typ[cut[0]:cut[1]], int(pre[cut[0]:cut[1]].sum())); lg("code test passed: with no scheduled days the routines equal r119's")
    jobs = [(i, y[cut[i]:cut[i + 1]], typ[cut[i]:cut[i + 1]], J7[cut[i]:cut[i + 1]], int(pre[cut[i]:cut[i + 1]].sum()), (K2[("CAViaR", 0)][i], K2[("CAViaR", 1)][i]), (K2[("score-driven", 0)][i], K2[("score-driven", 1)][i]), c1c, c1g) for i in range(nn)]; lg("%d stocks, %d rows" % (nn, Mr))
    with Pool(int(os.environ.get("R154_WORKERS", "14"))) as pool: res = pool.map(work, jobs, chunksize=2)
    bad = [(k, v) for k, v in res if not isinstance(v, dict)]; assert not bad, bad[:3]; res = dict(res); lg("fitted"); cat = lambda c: np.concatenate([res[i][c] for i in range(nn)]).astype(float)
    if Mr < len(y): y, sig, mu, nu, v7, mu7, nu7, h7, J7, nid, dd, typ, te, pre, o, r0, r1 = (x[:Mr] for x in (y, sig, mu, nu, v7, mu7, nu7, h7, J7, nid, dd, typ, te, pre, o, r0, r1)); LQ = {k: q[:Mr] for k, q in LQ.items()}; LE = {k: q[:Mr] for k, q in LE.items()}
    def clockL(q, d1, k2): s2 = q ** 2 / k2[nid]; return np.where(r0, np.sqrt(1 + J7 / s2), np.where(r1, d1, 1.0))
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return R(s.mean() / math.sqrt(max(v / len(s), 1e-18)))
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o)); MOD = "the model"; G0 = "GARCH-t"; LO, KI = ", scheduled days left out (r128)", ", scheduled days kept in"
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (V1-V4)", "names": int(nn), "test_rows": int(te.sum()), "day-after multipliers (r119)": [c1c, c1g],
           "median parameters with scheduled days kept in": {"%s, %s%%" % (d_, 100 * a): [float("%.4g" % v) for v in np.median(np.array([res[i]["par"]["%s_%d" % (k, li)] for i in range(nn)]), axis=0)] for li, a in enumerate(AL) for d_, k in (("CAViaR (b1..b4)", "cav"), ("score-driven (a, b, beta, gamma)", "gas"))},
           "health": {"share of rows with a CAViaR state at or above zero": [R(np.mean([res[i]["bad_%d" % li] for i in range(nn)]), 5) for li in range(2)], "share of rows with the score-driven factor at its guard": [R(np.mean([res[i]["gk_%d" % li] for i in range(nn)]), 5) for li in range(2)]}}
    for li, a in enumerate(AL):
        V = {G0: mu + sig * tq(a, nu), MOD: mu7 + np.sqrt(v7) * tq(a, nu7), "CAViaR" + LO: LQ[("CAViaR", li)] * clockL(LQ[("CAViaR", li)], c1c, K2[("CAViaR", li)]), "CAViaR" + KI: cat("cavk_%d" % li), "score-driven" + LO: LQ[("score-driven", li)] * clockL(LQ[("score-driven", li)], c1g, K2[("score-driven", li)]), "score-driven" + KI: cat("gvk_%d" % li)}
        E = {MOD: mu7 + np.sqrt(v7) * tes(a, nu7), "score-driven" + LO: LE[li] * clockL(LQ[("score-driven", li)], c1g, K2[("score-driven", li)]), "score-driven" + KI: cat("gek_%d" % li)}; assert all(np.all(np.isfinite(v)) for v in V.values()), "a forecast is not finite"
        L = {k: pin(y, v, a) for k, v in V.items()}; Kk = list(V); tot = L[G0][te].sum(); gain = lambda k, ref, m: R(100 * (L[ref] - L[k])[m].sum() / L[ref][m].sum())
        row = {"gain_over_garch_t_pct": {k: {"all days": gain(k, G0, te), "DM": dm(L[G0] - L[k], te)} for k in Kk[1:]}, "breach_pct": {k: {lab: R(100 * (y <= v)[te & c_].mean()) for lab, c_ in CELL} for k, v in V.items()},
               "kept in against left out, points of GARCH-t's loss (positive: kept in has the lower loss)": {d_: {lab: {"points": R(100 * (L[d_ + LO] - L[d_ + KI])[te & c_].sum() / tot, 3), "DM": dm(L[d_ + LO] - L[d_ + KI], te & c_)} for lab, c_ in CELL} for d_ in ("CAViaR", "score-driven")},
               "against the model (positive: the design has the lower loss; percent of the model's loss)": {k: {lab: {"gain_pct": gain(k, MOD, te & c_), "DM": dm(L[MOD] - L[k], te & c_)} for lab, c_ in CELL} for k in Kk[2:]}}
        okz = te & np.all([(V[k] < 0) & (E[k] < 0) for k in E], axis=0); F = {k: fz0(y, np.minimum(V[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in E}
        row["fz0"] = {"mean_loss": {k: R(F[k][okz].mean(), 4) for k in E}, "DM the model against the score-driven design (positive: the model has the lower loss)": {k: dm(F[k] - F[MOD], okz) for k in list(E)[1:]}, "DM kept in against left out (positive: kept in has the lower loss)": dm(F["score-driven" + LO] - F["score-driven" + KI], okz)}
        own = {"CAViaR": pin(y, D["cav_%d" % li].astype(float)[:Mr], a), "score-driven": pin(y, D["gv_%d" % li].astype(float)[:Mr], a)}; row["the date, percent of the design's own loss without the date (added after the results)"] = {d_ + t_: {"gain_pct": R(100 * (own[d_] - L[d_ + t_])[te].sum() / own[d_][te].sum()), "DM": dm(own[d_] - L[d_ + t_], te)} for d_ in own for t_ in (LO, KI)}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row) if not MAXN else "forecasts finite, scores computed (not printed in the code test)"))
        if not MAXN:
            ref = RES("r128")[str(a)]["gain_over_garch_t_pct"]
            for d_ in ("CAViaR", "score-driven"): assert abs(row["gain_over_garch_t_pct"][d_ + LO]["all days"] - ref[d_ + " with the announcement variance of r127"]["all days"]) < 0.011, "the left-out forecast does not reproduce r128"
    if os.environ.get("R154_SAVE") and not MAXN: np.savez(DP("r154rows.npz"), **{k: cat(k).astype(np.float32) for k in ("cavk_0", "cavk_1", "gvk_0", "gvk_1", "gek_0", "gek_1")}); lg("stored the kept-in forecasts")
    if not MAXN: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
