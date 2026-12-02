# r119_published_designs.py -- TWO PUBLISHED TAIL-RISK DESIGNS, WRITTEN FROM THEIR EQUATIONS, WITH AND WITHOUT THE DATE.
#
# The flexible models of this note (trees, a feed-forward network, a GARCH-LSTM hybrid) are our own designs or our
# reading of a published form. A reader can fairly say that a design from the tail-risk literature itself, one that
# models the quantile or the quantile and the shortfall directly and assumes no distribution, might not have the
# failure that GARCH-t has on announcement days, or might gain nothing from the date. Two such designs are
# implemented here from their published equations, on the 1,830 stocks of r116 (the same rows: estimated on rows
# before 2016, scored 2016 to 2024, parameters fixed at the split):
#   (1) the asymmetric-slope CAViaR of Engle and Manganelli (2004, JBES):
#           q_t = b1 + b2 q_{t-1} + b3 max(y_{t-1}, 0) + b4 max(-y_{t-1}, 0),
#       one model per stock and level, by minimising the quantile loss; q_1 is the empirical quantile of the first
#       300 observations, as in their code.
#   (2) the one-factor score-driven model for VaR and ES of Patton, Ziegel and Chen (2019, Journal of Econometrics,
#       "Dynamic semiparametric models for expected shortfall (and Value-at-Risk)"):
#           v_t = a exp(k_t),  e_t = b exp(k_t),  b < a < 0,
#           k_t = beta k_{t-1} + gamma lam_{t-1},  lam_t = (1/alpha) 1{y_t <= v_t} y_t / e_t - 1,
#       one model per stock and level, by minimising the average FZ0 loss
#           L = -(1/(alpha e)) 1{y <= v}(v - y) + v/e + log(-e) - 1.
# Where the equations come from. CAViaR: the asymmetric-slope specification as it is printed in Engle and Manganelli
# (2004). The one-factor model: checked on 2026-12-01 by web search against descriptions of the paper (its arXiv
# version 1707.05108 and papers that use the model). Confirmed there: VaR and ES are both a constant times the
# exponential of one latent factor; the forcing variable is the derivative of the FZ0 loss with respect to the
# factor, in which the VaR part of the score drops out; the Hessian is a constant and is set to one because a free
# coefficient multiplies the forcing variable; the intercept of the recursion is set to zero for identification;
# estimation is by minimising the FZ0 loss. After the run (2026-12-01) the recursion was read against the authors'
# working version of December 2018: their equations (17) and (20) are v_t = a exp(k_t), e_t = b exp(k_t), b < a < 0,
# k_t = omega + beta k_{t-1} + gamma (1/(b exp k_{t-1})) ((1/alpha) 1{Y_{t-1} <= a exp k_{t-1}} Y_{t-1} - b exp k_{t-1}),
# with omega set to zero and the Hessian set to one, which is the recursion below term for term. NOT confirmed against
# the paper: the starting value of the factor (here the log of the ratio of the mean absolute return over
# the first 300 estimation rows to that over all estimation rows); and their optimiser (theirs starts from a
# smoothed objective; here the exact loss, a grid of starting points and repeated Nelder-Mead). The recursions are in
# code/paper/tail_recursions.c, compiled at run time.
#
# The date, given to both designs in the same way, parallel to C1 of r116:
#   "with the date": the reaction day and the day after are left out of the estimation loss and do not drive the
#       recursion (the recursion runs on ordinary days only; the forecast for a left-out day is the state carried to
#       it), and two multipliers for the universe on the forecast (these designs have no location, so the centre is
#       zero), one for each of the two days, are chosen on pre-2016 rows by the 2.5% quantile loss on the grid 1.0
#       to 6.0 and used at both levels, as C1's are.
#   "with the date and the firm's announcement variance", parallel to C2: the design has no variance, so its implied
#       ordinary variance is its squared forecast rescaled per stock to match the stock's mean squared return on
#       ordinary days before 2016; with that variance the rule of r85 is applied unchanged (the mean of the firm's
#       last eight announcement surprises in variance, at least three, shrunk towards a universe multiple of the
#       stock's ordinary variance; two numbers for the universe chosen on pre-2016 rows at 2.5%), and the reaction
#       day's forecast is multiplied by sqrt(1 + J / implied variance). For the score-driven model the ES is
#       multiplied by the same factor as the VaR.
# C0 (GARCH-t), C1 and C2 are rebuilt from the stored rows with the rules of r116 and must reproduce its numbers.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: Sections 21 to 35 of the results note. On this
# universe GARCH-t is breached on 22.3% of reaction days at 2.5% and 17.0% at 1%; C1 gains 7.31% and 12.10% over it,
# C2 8.0% and 12.9%. On the panels three flexible designs and the symmetric CAViaR gained 0.5% to 3% over GARCH-t
# without the date, and the date was most of any model's gain. Neither design below has been run on any data here.
#  Q1. Without the date both designs are breached on reaction days about as often as GARCH-t: 17% to 27% of them at
#      2.5% and 12% to 21% at 1%.
#  Q2. Without the date neither design gains more than 2% over GARCH-t at either level: the gain is between -4% and
#      +2% at 2.5% and between -8% and +1% at 1% (per-stock semiparametric fits are noisy at 1%, and the score-driven
#      factor moves only on a breach).
#  Q3. The date adds to each design, in the design's own loss, 5% to 11% at 2.5% and 8% to 17% at 1%, DM above 8.
#  Q4. With the date each design's 2.5% forecast is breached on 3% to 8% of reaction days.
#  Q5. With the date neither design beats C1 by more than 1% at either level, and C2 has a lower loss than both
#      designs with the date (DM above 2). The firm's announcement variance adds 0.3 to 1.0 points of GARCH-t's loss
#      to each design at 2.5%.
#  Q6. On ordinary days (neither of the two days), with the date, CAViaR is within 2% of C1's loss at 2.5% and the
#      score-driven model is between 5% worse and 1% better.
#  Q7. For each design whose version with the date gains over GARCH-t, the date accounts for at least 80% of that
#      gain.
# (A build test on the first 30 stocks, R119_MAXN=30, was run after these predictions were written and before the
# full run; nothing above was changed after it.)
# How to read it. If Q1 and Q3 hold, the failure on the announcement day and the value of the date are not properties
# of GARCH-t or of our own flexible designs: two designs taken from the tail-risk literature have both. If Q5 and Q6
# hold, once the date is in there is nothing left that the design adds over a GARCH-t that has it. If a design
# without the date is breached on under 10% of reaction days, or gains nothing from the date, the paper's claim is
# about GARCH-type filters only and must say so.
# Usage: python tools/r119_published_designs.py     (needs data/panels/crsp_universe/r116rows.npz, written by
#        R116_SAVE=1 python tools/r116_broad_universe.py, and gcc)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, ctypes, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r119"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f)
AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def tes(a, nu):   # expected shortfall of a Student-t with unit variance, level a
    x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
BUILD = os.environ.get("R119_BUILD") or tempfile.mkdtemp(prefix="r119_"); SO = os.path.join(BUILD, "tail_recursions.so"); LIB = None; DBL = ctypes.POINTER(ctypes.c_double)
def load():
    global LIB
    if not os.path.exists(SO): subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", SO, os.path.join(ROOT, "code", "paper", "tail_recursions.c"), "-lm"])
    LIB = ctypes.CDLL(SO); LIB.caviar_as.restype = ctypes.c_double; LIB.caviar_as.argtypes = [DBL, ctypes.c_int, DBL, ctypes.c_double, ctypes.c_double, ctypes.c_int, DBL]
    LIB.gas1f.restype = ctypes.c_double; LIB.gas1f.argtypes = [DBL, ctypes.c_int] + [ctypes.c_double] * 6 + [ctypes.c_int, DBL]
ptr = lambda x: x.ctypes.data_as(DBL)

def polish(f, starts, k=4):   # the k best starting points, Nelder-Mead from each, then restarts from the best until it stops improving
    v = np.array([f(s) for s in starts]); best = None
    for i in np.argsort(v)[:k]:
        r = optimize.minimize(f, starts[i], method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-9})
        if best is None or r.fun < best.fun: best = r
    for _ in range(4):
        r = optimize.minimize(f, best.x, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-9})
        if r.fun < best.fun - 1e-9 * abs(best.fun): best = r
        else: break
    return best.x, float(best.fun)

def fit_caviar(ys, ne, a):   # ys: the series the recursion runs on; the first ne observations are the estimation sample
    y = np.ascontiguousarray(ys, dtype=np.float64); p = ptr(y); n = len(y); q0 = float(np.quantile(y[:300], a)); qb = float(np.quantile(y[:ne], a)); mp = float(np.maximum(y[:ne], 0).mean()); mn = float(np.maximum(-y[:ne], 0).mean()); buf = np.empty(4)
    def f(b):
        if abs(b[1]) >= 0.9999: return 1e300
        buf[:] = b; return LIB.caviar_as(p, ne, ptr(buf), q0, a, ne, None)
    starts = [np.array([(1 - b2) * qb - b3 * mp - b4 * mn, b2, b3, b4]) for b2 in (0.7, 0.8, 0.9, 0.95, 0.97) for b3 in (0.05, 0.0, -0.1, -0.2) for b4 in (-0.1, -0.2, -0.4, -0.6)]
    b, fun = polish(f, starts); q = np.empty(n + 1); buf[:] = b; LIB.caviar_as(p, n, ptr(buf), q0, a, 0, ptr(q)); return b, q

def fit_gas(ys, ne, a):
    y = np.ascontiguousarray(ys, dtype=np.float64); p = ptr(y); n = len(y); k0 = float(np.log(np.abs(y[:300]).mean() / np.abs(y[:ne]).mean())); va = float(np.quantile(y[:ne], a)); ea = float(y[:ne][y[:ne] <= va].mean())
    def f(x):   # x = (log(-a), log(a - b), beta, gamma)
        if abs(x[2]) >= 0.9999 or abs(x[0]) > 20 or abs(x[1]) > 20: return 1e300
        a_ = -math.exp(x[0]); return LIB.gas1f(p, ne, a_, a_ - math.exp(x[1]), x[2], x[3], k0, a, ne, None)
    starts = [np.array([math.log(-va * s), math.log((va - ea) * s), be, ga]) for s in (0.8, 1.0, 1.25) for be in (0.9, 0.95, 0.98, 0.99, 0.995) for ga in (0.001, 0.003, 0.006, 0.012, 0.025, 0.05)]
    x, fun = polish(f, starts); a_ = -math.exp(x[0]); b_ = a_ - math.exp(x[1]); kap = np.empty(n + 1); LIB.gas1f(p, n, a_, b_, x[2], x[3], k0, a, 0, ptr(kap)); return np.array([a_, b_, x[2], x[3]]), kap

def work(job):
    key, y, typ, ne = job
    try:
        if LIB is None: load()
        o = typ == 2; yo = y[o]; neo = int(o[:ne].sum()); idx = np.cumsum(o) - o; f32 = lambda x: np.asarray(x, dtype=np.float32); out = {"par": {}}   # idx: ordinary days before each row, the place of the carried state
        for li, a in enumerate(AL):
            b, q = fit_caviar(y, ne, a); out["cav_%d" % li] = f32(q[:-1]); out["par"]["cav_%d" % li] = b
            b, q = fit_caviar(yo, neo, a); out["cavm_%d" % li] = f32(q[idx]); out["par"]["cavm_%d" % li] = b
            g, k = fit_gas(y, ne, a); out["gv_%d" % li] = f32(g[0] * np.exp(k[:-1])); out["ge_%d" % li] = f32(g[1] * np.exp(k[:-1])); out["par"]["gas_%d" % li] = g; out["gk_%d" % li] = float(np.mean(np.abs(k) >= 5.999))
            g, k = fit_gas(yo, neo, a); out["gvm_%d" % li] = f32(g[0] * np.exp(k[idx])); out["gem_%d" % li] = f32(g[1] * np.exp(k[idx])); out["par"]["gasm_%d" % li] = g; out["gkm_%d" % li] = float(np.mean(np.abs(k) >= 5.999))
        return key, out
    except Exception as e:
        return key, "failed: %s" % str(e)[:150]

if __name__ == "__main__":
    load(); Z = np.load(DP(os.path.join("crsp_universe", "r116rows.npz"))); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, ms, H, mu, nu, mm, mn, sb = (Z[k].astype(float) for k in ("y", "sig", "ms", "H", "mu", "nu", "mm", "mn", "sb")); N = int(nid.max()) + 1; cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]
    MAXN = int(os.environ.get("R119_MAXN", "1000000")); jobs = [(i, y[cut[i]:cut[i + 1]], typ[cut[i]:cut[i + 1]], int((~te[cut[i]:cut[i + 1]]).sum())) for i in range(min(N, MAXN))]; lg("%d stocks, %d rows" % (len(jobs), cut[len(jobs)]))
    with Pool(min(int(os.environ.get("R119_WORKERS", "5")), 5)) as pool: res = pool.map(work, jobs, chunksize=4)
    bad = [(k, v) for k, v in res if not isinstance(v, dict)]; assert not bad, bad[:3]; res = dict(res); M = cut[len(jobs)]; lg("fitted")
    if M < len(y): y, sig, ms, H, mu, nu, mm, mn, sb, nid, dd, typ, te = (x[:M] for x in (y, sig, ms, H, mu, nu, mm, mn, sb, nid, dd, typ, te))
    cat = lambda c: np.concatenate([res[i][c] for i in range(len(jobs))]).astype(float); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; nn = len(jobs)
    CG = np.round(np.arange(1.0, 6.001, 0.1), 2); TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2); grid = lambda f, G: float(G[int(np.argmin([f(c) for c in G]))])
    # ---- C0, C1, C2 by the rules of r116
    b25 = tq(0.025, mn); c0 = grid(lambda c: pin(y[pre & r0], (mm + c * ms * b25)[pre & r0], 0.025).sum(), CG); c1 = grid(lambda c: pin(y[pre & r1], (mm + c * ms * b25)[pre & r1], 0.025).sum(), CG); fe = pre & r0 & np.isfinite(H); le = lambda sd: pin(y[fe], mm[fe] + sd * b25[fe], 0.025).sum(); s2e, sbe, He = ms[fe] ** 2, sb[fe], H[fe]
    th1 = grid(lambda t_: le(np.sqrt(s2e + t_ * sbe)), TG); bv = (1e30, None)
    for t_ in TG:
        for w_ in WG:
            l_ = le(np.sqrt(s2e + (1 - w_) * t_ * sbe + w_ * He))
            if l_ < bv[0]: bv = (l_, (float(t_), float(w_)))
    th2, w2 = bv[1]; J = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * np.nan_to_num(H), th1 * sb); sd1 = np.where(r0, c0 * ms, np.where(r1, c1 * ms, ms)); sd2 = np.where(r0, np.sqrt(ms ** 2 + J), sd1); lg("C1 and C2: multipliers %.1f, %.1f; announcement variance %.1f, %.1f, %.1f" % (c0, c1, th1, th2, w2))
    if nn == N: ref = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r116", "universe.json")))["parameters_pre_2016"]; assert (c0, c1, th1, th2, w2) == (ref["c0"], ref["c1"], ref["theta_no_history"], ref["theta"], ref["w"]), "C1 and C2 do not reproduce r116"
    # ---- the date for a design: multipliers, and the firm's announcement variance on the design's implied variance
    rows_of = [np.arange(cut[i], cut[i + 1]) for i in range(nn)]
    def with_date(q25, qs):   # q25: the design's masked 2.5% forecast (chooses the numbers); qs: dict of masked forecasts to transform, each with its own implied variance
        d0 = grid(lambda c: pin(y[pre & r0], c * q25[pre & r0], 0.025).sum(), CG); d1 = grid(lambda c: pin(y[pre & r1], c * q25[pre & r1], 0.025).sum(), CG); out = {}; par = None
        for lab, q in qs.items():
            k2 = np.empty(nn); Hd = np.full(len(y), np.nan)
            for i, ii in enumerate(rows_of):
                m_ = pre[ii] & o[ii]; k2[i] = np.mean(q[ii][m_] ** 2) / np.mean(y[ii][m_] ** 2); rr = ii[r0[ii]]
                if len(rr) > 3: e2 = pd.Series(y[rr] ** 2); s2 = pd.Series(q[rr] ** 2 / k2[i]); Hd[rr] = (e2.shift(1).rolling(8, min_periods=3).mean() - s2.shift(1).rolling(8, min_periods=3).mean()).clip(lower=0).values
            s2 = q ** 2 / k2[nid]; sbd = np.array([np.mean(y[ii][pre[ii] & o[ii]] ** 2) for ii in rows_of])[nid]
            if par is None:   # the two numbers of the announcement variance are chosen on the first forecast passed (the 2.5% one) and used for all
                f_ = pre & r0 & np.isfinite(Hd); lq = lambda Jv: pin(y[f_], q[f_] * np.sqrt(1 + Jv / s2[f_]), 0.025).sum(); t1 = grid(lambda t_: lq(t_ * sbd[f_]), TG); bq = (1e30, None)
                for t_ in TG:
                    for w_ in WG:
                        l_ = lq((1 - w_) * t_ * sbd[f_] + w_ * Hd[f_])
                        if l_ < bq[0]: bq = (l_, (float(t_), float(w_)))
                par = (t1, bq[1][0], bq[1][1])
            Jd = np.where(np.isfinite(Hd), (1 - par[2]) * par[1] * sbd + par[2] * np.nan_to_num(Hd), par[0] * sbd); f1 = np.where(r0, d0, np.where(r1, d1, 1.0)); f2 = np.where(r0, np.sqrt(1 + Jd / s2), f1); out[lab] = (f1, f2)
        return out, {"c0": d0, "c1": d1, "theta_no_history": par[0], "theta": par[1], "w": par[2]}
    cav = [cat("cav_%d" % li) for li in range(2)]; cavm = [cat("cavm_%d" % li) for li in range(2)]; gv = [cat("gv_%d" % li) for li in range(2)]; ge = [cat("ge_%d" % li) for li in range(2)]; gvm = [cat("gvm_%d" % li) for li in range(2)]; gem = [cat("gem_%d" % li) for li in range(2)]
    FC, PC = with_date(cavm[0], {0: cavm[0], 1: cavm[1]}); FG, PG = with_date(gvm[0], {0: gvm[0], 1: gvm[1]}); lg("date parameters: CAViaR %s | score-driven %s" % (PC, PG))
    if os.environ.get("R119_SAVE"):   # the per-row forecasts, for comparisons made later (r123); licensed data, kept out of the repository
        sv = {}
        for li in range(2): sv.update({"cav_%d" % li: cav[li], "cavm_%d" % li: cavm[li], "gv_%d" % li: gv[li], "ge_%d" % li: ge[li], "gvm_%d" % li: gvm[li], "gem_%d" % li: gem[li], "fc1_%d" % li: FC[li][0], "fc2_%d" % li: FC[li][1], "fg1_%d" % li: FG[li][0], "fg2_%d" % li: FG[li][1]})
        np.savez(DP(os.path.join("crsp_universe", "r119rows.npz")), **{k: np.asarray(v, dtype=np.float32) for k, v in sv.items()}); lg("saved the per-row forecasts")
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    par = lambda c, j: np.array([res[i]["par"][c][j] for i in range(nn)]); med = lambda c: [round(float(np.median(par(c, j))), 4) for j in range(4)]
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated on rows before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (Q1-Q7)", "names": nn, "test_rows": int(te.sum()), "parameters_pre_2016": {"C1 and C2": {"c0": c0, "c1": c1, "theta_no_history": th1, "theta": th2, "w": w2}, "CAViaR with the date": PC, "score-driven with the date": PG}, "health": {}}
    for li, a in enumerate(AL):
        V = {"GARCH-t": mu + sig * tq(a, nu), "calendar GARCH-t (C1)": mm + sd1 * tq(a, mn), "C1 with the firm's announcement variance (C2)": mm + sd2 * tq(a, mn),
             "CAViaR": cav[li], "CAViaR with the date": cavm[li] * FC[li][0], "CAViaR with the date and the firm's announcement variance": cavm[li] * FC[li][1],
             "score-driven": gv[li], "score-driven with the date": gvm[li] * FG[li][0], "score-driven with the date and the firm's announcement variance": gvm[li] * FG[li][1]}
        E = {"GARCH-t": mu + sig * tes(a, nu), "calendar GARCH-t (C1)": mm + sd1 * tes(a, mn), "C1 with the firm's announcement variance (C2)": mm + sd2 * tes(a, mn), "score-driven": ge[li], "score-driven with the date": gem[li] * FG[li][0], "score-driven with the date and the firm's announcement variance": gem[li] * FG[li][1]}
        L = {k: pin(y, v, a) for k, v in V.items()}; K = list(V); G0 = K[0]; CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("other days", o))
        gain = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[ref][m].sum()), 2); pts = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[G0][m].sum()), 2)
        row = {"breach_pct_test": {k: {lab: round(100 * float((y <= v)[te & m_].mean()), 2) for lab, m_ in CELL} for k, v in V.items()}, "breach_pct_all_days_pre_2016": {k: round(100 * float((y <= v)[pre].mean()), 2) for k, v in V.items()},
               "gain_over_garch_t_pct": {k: {"all days": gain(k, G0, te), "DM": dm(L[G0] - L[k], te), "other days": gain(k, G0, te & o), "DM other days": dm(L[G0] - L[k], te & o)} for k in K[1:]}, "what_the_date_adds": {}, "against_the_calendar_garch": {}}
        for d_ in ("CAViaR", "score-driven"):
            wd, wf = d_ + " with the date", d_ + " with the date and the firm's announcement variance"; g_wd = (L[G0] - L[wd])[te].sum(); g_d = (L[G0] - L[d_])[te].sum()
            row["what_the_date_adds"][d_] = {"gain_in_the_design's_own_loss_pct": gain(wd, d_, te), "DM": dm(L[d_] - L[wd], te), "firm_variance_adds_points_of_garch_t_loss": pts(wf, wd, te), "DM firm variance": dm(L[wd] - L[wf], te), "both_in_the_design's_own_loss_pct": gain(wf, d_, te),
                                           "share_of_the_gain_over_garch_t_that_is_the_date_pct": (round(100 * float((g_wd - g_d) / g_wd), 1) if g_wd > 0 else None)}
            row["against_the_calendar_garch"][d_] = {"with the date, against C1": {lab: {"gain_pct": gain(wd, K[1], te & m_), "DM": dm(L[K[1]] - L[wd], te & m_)} for lab, m_ in CELL}, "with the date and the firm's variance, against C2": {lab: {"gain_pct": gain(wf, K[2], te & m_), "DM": dm(L[K[2]] - L[wf], te & m_)} for lab, m_ in CELL},
                                                   "with the date, against C2": {"gain_pct": gain(wd, K[2], te), "DM": dm(L[K[2]] - L[wd], te)}}
        okz = te & np.all([(V[k] < 0) & (E[k] < 0) for k in E], axis=0); F = {k: fz0(y, np.minimum(V[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in E}
        row["fz0_test"] = {"rows_used_share": round(float(okz.sum() / te.sum()), 5), "mean_loss": {k: round(float(F[k][okz].mean()), 4) for k in E}, "DM_against_garch_t (positive: lower loss than GARCH-t)": {k: dm(F[G0] - F[k], okz) for k in list(E)[1:]},
                           "DM score-driven with the date against C1": dm(F[K[1]] - F["score-driven with the date"], okz), "DM score-driven with the date and the firm's variance against C2": dm(F[K[2]] - F["score-driven with the date and the firm's announcement variance"], okz)}
        OUT[str(a)] = row
        OUT["health"][str(a)] = {"CAViaR median parameters (b1, b2, b3, b4)": med("cav_%d" % li), "CAViaR with the date median parameters": med("cavm_%d" % li), "score-driven median parameters (a, b, beta, gamma)": med("gas_%d" % li), "score-driven with the date median parameters": med("gasm_%d" % li),
                                 "share_of_stocks_CAViaR_b2_above_0.999_or_below_0": [round(float(np.mean((par(c, 1) > 0.999) | (par(c, 1) < 0))), 3) for c in ("cav_%d" % li, "cavm_%d" % li)], "share_of_stocks_score_driven_beta_above_0.999": [round(float(np.mean(par(c, 2) > 0.999)), 3) for c in ("gas_%d" % li, "gasm_%d" % li)],
                                 "share_of_stocks_score_driven_gamma_not_positive": [round(float(np.mean(par(c, 3) <= 0)), 3) for c in ("gas_%d" % li, "gasm_%d" % li)], "share_of_rows_factor_at_the_guard": [round(float(np.mean([res[i][c] for i in range(nn)])), 6) for c in ("gk_%d" % li, "gkm_%d" % li)],
                                 "share_of_test_rows_forecast_not_negative": {k: round(float((V[k][te] >= 0).mean()), 6) for k in K}, "median_over_stocks_of_test_breach_pct_all_days": {k: round(100 * float(pd.Series((y <= V[k])[te]).groupby(nid[te]).mean().median()), 2) for k in K}}
        lg("%s%%: breach %s" % (100 * a, row["breach_pct_test"])); lg("   gain over GARCH-t %s" % row["gain_over_garch_t_pct"]); lg("   date adds %s" % row["what_the_date_adds"]); lg("   against calendar GARCH %s" % row["against_the_calendar_garch"]); lg("   FZ0 %s" % row["fz0_test"]); lg("   health %s" % OUT["health"][str(a)])
    json.dump(OUT, open(os.path.join(OUTD, os.environ.get("R119_TAG", "universe") + ".json"), "w"), indent=1); lg("wrote the result file")
