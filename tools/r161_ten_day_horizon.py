# r161_ten_day_horizon.py -- THE TEN-DAY HORIZON: WHAT THE SCHEDULE DOES TO A TAIL FORECAST OF THE NEXT TEN TRADING DAYS.
#
# Why. Every result in the paper is one day ahead, where a report touches 1.5% of a stock's days. Capital rules and
# most risk limits are set on ten trading days, and a report falls inside about one ten-day window in six. Nothing in
# the results note scores a ten-day forecast. Two of the paper's statements say what should happen there and neither
# has been tested at that horizon: the reaction day's variance is about ten times an ordinary day's (so a window
# that holds a report has about twice the variance of one that does not), and the standard recursion carries the
# report's squared return forward as if it were the start of a volatile period (the after-effect, which decays at
# beta in the recursion and at alpha + beta in that recursion's own forecast of the days ahead).
#
# What is done. On the 1,830 stocks and rows of r116, for every evening s such that days s+1 to s+10 are scored days
# of 2016 to 2024, each forecaster gives the 2.5% and 1% quantiles (and the 2.5% expected shortfall) of the sum of the
# stock's next ten daily returns. Every parameter is the one estimated before 2016 and already stored; nothing is
# estimated here except, by exact least squares on the stored variance paths, the three numbers of each stored
# recursion (they were not saved; the recursion run with them must reproduce the stored path). For the model's daily
# clock the least squares uses the steps that follow ordinary days only and is checked one step at a time on those:
# the stored clock was filtered with the announcement variance of the pass before the last (r127), so its steps
# after scheduled days are not exactly the final model's, which is the form simulated forward. Forecasters:
#   G10   GARCH-t's own ten-day law: 40,000 paths of its recursion from the evening's variance.
#   Gs    GARCH-t's one-day VaR for day s+1 times the square root of ten (the rule of the capital accords).
#   A10   GARCH-t with two multiples per stock (the paper's first estimation pass), simulated with the schedule.
#   M10   the model's own ten-day law with the schedule of the next ten days known: the daily clock is simulated, a
#         reaction day in the window has variance h + J with J = m_s j (h / hbar)^gamma, where m_s is the common level
#         as it stands on the evening of s (it is not revised inside the window) and j the firm's level after its
#         last report; the day after has kappa_1 h.
#   Ms    the model's one-day VaR for day s+1 times the square root of ten.
#   Mg    the model with no schedule: the day of the coming report is drawn, path by path, from the hazard of r142
#         (the firm's report four back plus 364 days; offsets from reports before 2016). A report already made is known.
# Windows are sorted by what the evening knows: A, a reaction day falls in s+1..s+10; B, none does and the firm's
# last reaction day is s-9..s; C, the rest. The model also says, window by window and before any return of the
# window is seen, how often G10's quantile should be breached (the share of the model's paths below it); that
# number is averaged by class and set against what happened.
#
# SELF-TEST (R161_SELFTEST=1), run before the predictions were written and before any stored forecast was scored. A
# world is simulated from the model itself with the paper's median numbers (alpha 0.072, beta 0.918, 5.7 degrees of
# freedom, kappa_1 1.8, gamma 0.47, a report every 63 days, an announcement variance of 9.6 times the average
# ordinary variance on the median firm and lognormal across firms). In that world M10 must be breached at the
# nominal rates in each class of window, which tests the code; GARCH-t is fitted to each simulated stock and its
# ten-day rates there are where the predictions below start from. What the self-test printed is recorded under the
# predictions.
#
# What the self-test printed (120 simulated stocks; results/paper/diagnostics/r161/selftest.json). M10 is breached on
# 2.50%, 2.60% and 2.48% of windows of class A, B and C at 2.5% and on 0.90%, 1.07% and 0.98% at 1%: the code returns
# the nominal rates where it should. In that world GARCH-t's one-day 2.5% VaR is breached on 25.4% of reaction days
# (22.3% in the data), and its own ten-day law on 7.8%, 1.7% and 2.1% of windows of class A, B and C at 2.5% (2.9% of
# all windows) and on 4.1%, 0.6% and 0.8% at 1%; the model's probability for it averages 7.6%, 1.6% and 2.1%. M10's
# ten-day quantile loss is 7.2% and 9.4% below G10's (20% and 25% in class A). The model's one-day VaR times root ten
# is breached on 7.7% of class A windows at 2.5%, about as often as GARCH-t.
#
# PREDICTIONS, WRITTEN BEFORE ANY TEN-DAY FORECAST OF THE DATA WAS SCORED (2026-12-26). Known beforehand: everything in
# the results note (one-day results to Section 80), and the self-test above. The data are less tidy than the simulated
# world in ways that matter at ten days and that I cannot size beforehand: the model is not the truth, GARCH-t's
# parameters are nine years old by the end, and the median stock's ordinary variance fell after 2015. The ranges are
# wide for that reason. A code test on 40 stocks was run before these lines were committed; it prints only whether
# the stored recursions are reproduced and whether a one-day simulation returns the stored one-day VaR.
#  T1. The failure at ten days. G10's 2.5% quantile is breached on 5.5% to 9% of class A windows and its 1% quantile
#      on 2.6% to 5%; over all windows on 2.2% to 3.3% and 0.8% to 1.5%.
#  T2. The after-effect at ten days. In class B G10 is breached on 1.2% to 2.3% of windows at 2.5% and on 0.35% to
#      1.0% at 1%, and at both levels less often than in class C.
#  T3. The model. M10 is breached on 2.0% to 3.4% of class A windows at 2.5% and on 0.7% to 1.6% at 1%, and its rate
#      in class A is within 0.7 points of its rate in class C at 2.5% (G10's two rates differ by more than 3 points).
#  T4. The model as a theory of the standard forecast. The model's probability that G10 is breached, averaged over
#      class A, is within 1.2 points of the realized frequency at 2.5% and within 0.8 at 1%; in class B within 0.5
#      and 0.3.
#  T5. Loss. M10's ten-day quantile loss is 3.5% to 8% below G10's at 2.5% and 4.5% to 11% below at 1%, with
#      Diebold-Mariano statistics above 4; in class A it is 10% to 22% below at 2.5%; the fall is positive in each
#      of the nine years.
#  T6. The root-ten rule discards the schedule. Ms is breached on more than 5% of class A windows at 2.5%, and M10's
#      loss is below Ms's by at least 2.5 points of G10's loss at 2.5% (statistic above 4). Gs is within 1.5 points
#      of G10 at both levels.
#  T7. The plainer form. A10 is breached on 2.6% to 4.6% of class A windows at 2.5%, more often than M10, and M10 is
#      ahead of it in loss by 0.1 to 1.2 points of G10's loss at 2.5%.
#  T8. The date matters less at ten days than at one. Mg keeps 75% to 95% of M10's gain at 2.5% and at 1% (67% and
#      74% at one day, r142), and is breached on 2.6% to 4.6% of class A windows at 2.5%.
#  T9. Expected shortfall. On the joint loss of the 2.5% VaR and expected shortfall (FZ0) M10 is ahead of G10 with a
#      statistic above 4, and on M10's breached windows the mean return is 0.92 to 1.12 times its mean forecast
#      shortfall.
# What the code test showed (40 stocks, nothing scored): the stored recursions are returned by the recovered numbers
# to 1e-7 (the model, one step at a time on ordinary days), 3e-7 (GARCH-t) and 2e-7 (two multiples); a one-day
# simulation differs from the stored one-day VaR by 0.7% at the median and 2.9% at the 99th percentile, which is the
# sampling error of 40,000 paths, with a mean signed difference of 0.0000 on reaction days, 0.0001 on days after
# and -0.0003 on ordinary days. A first version of the check failed and was corrected before anything was scored:
# it ran the model's recursion through scheduled days with the final announcement variance, which the stored clock
# was not filtered with (see above).
# How to read it. T1, T3 and T5 are the result: if they hold, the paper's finding is not a property of the one-day
# horizon, and the ten-day forecast that capital rules use fails in about one window in six for a reason that is known
# in advance. If G10 is breached on under 4% of class A windows at 2.5%, the failure is mostly a one-day matter and
# the paper says so. If T3 fails high (above 3.4%), the model's own ten-day law is not calibrated and the cause must
# be found (the level held fixed over the window, or the clock's persistence) before anything is claimed. T4 is the
# test of the two implications at this horizon. T6 says what a desk that already has a one-day model with the date
# should not do. T8 bears on the paper's main stated limit, that the dates are taken as known: a ten-day forecast
# needs them ten days ahead, so if Mg keeps less than 60% the ten-day result leans on dates we have not verified
# were announced that early, and the paper must say that.
#
# Usage: python tools/r161_ten_day_horizon.py            (needs r116rows.npz, r127rows_wide.npz, results of r132, gcc)
#        R161_SELFTEST=1 python tools/r161_ten_day_horizon.py     the simulated world
#        R161_MAXN=40 R161_TEST=1 python tools/r161_ten_day_horizon.py   code test on 40 stocks: prints only whether the
#        stored recursions are reproduced and whether a one-day simulation returns the stored one-day VaR; scores nothing
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r161"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe")
AL = (0.025, 0.01); H = int(os.environ.get("R161_H", "10")); K = int(os.environ.get("R161_K", "40000")); NW = int(os.environ.get("R161_WORKERS", "14")); MAXN = int(os.environ.get("R161_MAXN", "0")); TEST = bool(os.environ.get("R161_TEST")); EARLY, LATE = 15, 30
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
CSRC = r"""#include <math.h>
#include <stdlib.h>
static void qsel(double* a, int n, int k){   /* after the call a[k] is the k-th smallest (from 0), smaller values to its left */
    int lo = 0, hi = n - 1;
    while (lo < hi){ double p = a[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j){ while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j){ double t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return; }
}
/* For each of no evenings: K paths of H days. z: H*K unit-variance draws (day-major). ty: the known kind of each day of the
   window (0 reaction day, 1 day after, 2 ordinary). jc: J = jc * c^gam on a reaction day with daily-clock variance c.
   pc (may be null): H cumulative probabilities per evening that an unannounced report falls on day 1..k; u: K uniforms.
   kq: nq order statistics (descending); q, es: nq per evening; thr: nthr thresholds per evening, cnt: share of paths at or below. */
void sim(int no, int K, int H, const double* z, const double* u, const double* h1, const signed char* ty, const double* jc, const double* pc,
         double gam, double om, double al, double be, double k1, double mu, const int* kq, int nq, int nthr, const double* thr, double* q, double* es, double* cnt){
    double* c = (double*)malloc(K * sizeof(double)); double* s = (double*)malloc(K * sizeof(double)); int* kr = (int*)malloc(K * sizeof(int));
    for (int o = 0; o < no; o++){
        const signed char* t = ty + (long)o * H; int guess = pc != 0 && pc[(long)o * H + H - 1] > 1e-12;
        for (int i = 0; i < K; i++){ c[i] = h1[o]; s[i] = H * mu; }
        if (guess){ const double* p = pc + (long)o * H; for (int i = 0; i < K; i++){ int r = -9; for (int k = 0; k < H; k++) if (u[i] < p[k]){ r = k; break; } kr[i] = r; } }
        for (int k = 0; k < H; k++){ const double* zz = z + (long)k * K;
            if (guess){ for (int i = 0; i < K; i++){ double sc = t[k] == 1 ? k1 : 1.0; if (kr[i] == k) sc = 1.0 + jc[o] * pow(c[i], gam - 1.0); else if (kr[i] == k - 1) sc = k1;
                            double x = zz[i]; s[i] += sqrt(sc * c[i]) * x; c[i] = om + c[i] * (al * x * x + be); } }
            else if (t[k] == 0){ for (int i = 0; i < K; i++){ double x = zz[i]; s[i] += sqrt(c[i] + jc[o] * pow(c[i], gam)) * x; c[i] = om + c[i] * (al * x * x + be); } }
            else { double sc = t[k] == 1 ? k1 : 1.0; for (int i = 0; i < K; i++){ double x = zz[i]; s[i] += sqrt(sc * c[i]) * x; c[i] = om + c[i] * (al * x * x + be); } }
        }
        for (int j = 0; j < nthr; j++){ double th = thr[(long)o * nthr + j]; int n = 0; for (int i = 0; i < K; i++) n += s[i] <= th; cnt[(long)o * nthr + j] = (double)n / K; }
        int n = K;
        for (int j = 0; j < nq; j++){ int k = kq[j]; qsel(s, n, k); double mx = s[0], sm = 0.0; for (int i = 0; i < k; i++){ sm += s[i]; if (s[i] > mx) mx = s[i]; }
            q[(long)o * nq + j] = 0.5 * (mx + s[k]); es[(long)o * nq + j] = sm / k; n = k; }
    }
    free(c); free(s); free(kr);
}
"""
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r161_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so):
        src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", so + ".tmp", src, "-lm"]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.sim.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6 + [ctypes.c_double] * 6 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4; L.sim.restype = None; return L
LIB = None; KQ = np.ascontiguousarray(np.array([int(round(K * a)) for a in AL], dtype=np.int32))
def sim(rng, nu, h1, ty, jc, pc, gam, om, al, be, k1, mu, thr=None, hz=None):   # one stock, one forecaster: quantiles and shortfalls (evening by level), shares of paths at or below thr
    global LIB
    if LIB is None: LIB = _lib()
    hz = hz or ty.shape[1]; no = len(h1); z = np.ascontiguousarray(rng.standard_t(nu, size=(hz, K)) * math.sqrt((nu - 2.0) / nu)); u = np.ascontiguousarray(rng.random(K)); h1 = np.ascontiguousarray(h1, dtype=float); ty = np.ascontiguousarray(ty, dtype=np.int8); jc = np.ascontiguousarray(jc, dtype=float)
    q = np.empty((no, len(AL))); es = np.empty((no, len(AL))); nthr = 0 if thr is None else thr.shape[1]; thr_ = np.ascontiguousarray(thr, dtype=float) if nthr else np.zeros(1); cnt = np.empty((no, max(nthr, 1))); pc_ = None if pc is None else np.ascontiguousarray(pc, dtype=float)
    LIB.sim(no, K, hz, z.ctypes.data, u.ctypes.data, h1.ctypes.data, ty.ctypes.data, jc.ctypes.data, None if pc_ is None else pc_.ctypes.data, gam, om, al, be, k1, mu, KQ.ctypes.data, len(AL), nthr, thr_.ctypes.data, q.ctypes.data, es.ctypes.data, cnt.ctypes.data); return q, es, cnt
def recover(hv, x, use=None):   # the three numbers of a stored recursion h[t+1] = om + al x[t] + be h[t], and how well the recursion run with them returns the stored path
    A = np.column_stack([np.ones(len(hv) - 1), x[:-1], hv[:-1]]); w = np.ones(len(hv) - 1, bool) if use is None else use[:-1]; om, al, be = np.linalg.lstsq(A[w], hv[1:][w], rcond=None)[0]
    if use is not None: return float(om), float(al), float(be), float(np.max(np.abs((A[w] @ np.array([om, al, be])) / hv[1:][w] - 1.0)))   # one step at a time, on the rows used
    c = hv[0]; err = 0.0
    for t in range(len(hv) - 1): c = om + al * x[t] + be * c; err = max(err, abs(c / hv[t + 1] - 1.0))
    return float(om), float(al), float(be), err
def windows(typ, n):   # for each row o: the rows of the window o+1..o+H that exist, its class, days to the next reaction day, days since the last
    r = np.flatnonzero(typ == 0); idx = np.arange(n); nx = np.searchsorted(r, idx, "right"); nr = np.where(nx < len(r), r[np.minimum(nx, len(r) - 1)], 10 ** 9) if len(r) else np.full(n, 10 ** 9); pv = nx - 1; pr = np.where(pv >= 0, r[np.maximum(pv, 0)], -10 ** 9) if len(r) else np.full(n, -10 ** 9)
    ahead = nr - idx; since = idx - pr; cls = np.where(ahead <= H, 0, np.where(since <= H - 1, 1, 2)); return ahead, since, cls, nr
def hazard(off_pre):   # r142's hazard by offset of the day from the predicted day, from reports before 2016
    grid = np.arange(-EARLY, LATE + 1); cnt = np.array([(off_pre == o).sum() for o in grid]); atrisk = np.array([(off_pre >= o).sum() for o in grid]); haz = cnt / np.maximum(atrisk, 1); tail = (off_pre > LATE).sum() / max(float((off_pre[off_pre > LATE] - LATE).sum()), 1.0)
    return lambda o: np.where(o < -EARLY, 0.0, np.where(o > LATE, tail, haz[np.clip(o + EARLY, 0, len(grid) - 1)]))
def pred_rows(d, r):   # r142's predicted row of each report from the fifth on: (report index n, row p)
    out = []
    for n in range(4, len(r)):
        pday = d[r[n - 4]] + 364
        if pday < d[r[n - 1]] + 20: pday = d[r[n - 1]] + 91
        out.append((n, int(np.searchsorted(d, pday))))
    return out
def stock(job):   # one stock: every forecaster's ten-day quantiles for every scored evening
    i, S, HZ, tailp = job; rng = lambda j: np.random.default_rng([161, i, j]); n = len(S["y"]); typ = S["typ"]; y = S["y"]; hz = lambda o: np.where(o < -EARLY, 0.0, np.where(o > LATE, tailp, HZ[np.clip(o + EARLY, 0, len(HZ) - 1)]))
    ahead, since, cls, nr = windows(typ, n); o = np.flatnonzero((np.arange(n) + H < n) & np.r_[S["te"][1:], False]); no = len(o)
    if no == 0: return i, None
    W = o[:, None] + 1 + np.arange(H)[None, :]; ty = typ[W]; R10 = y[W].sum(1); ok = S["te"][W].all(1); o, W, ty, R10 = o[ok], W[ok], ty[ok], R10[ok]; no = len(o)
    if no == 0: return i, None
    out = {"row": o, "R": R10, "two": (ty == 0).sum(1) >= 2, "cls": cls[o].astype(np.int8), "ahead": np.minimum(ahead[o], 99).astype(np.int16), "since": np.minimum(since[o], 99).astype(np.int16)}; z0 = np.zeros(no); t2 = np.full((no, H), 2, np.int8)
    g = S["G"]; qG, eG, _ = sim(rng(0), g["nu"], S["sig"][o + 1] ** 2, t2, z0, None, 0.0, g["om"], g["al"], g["be"], 1.0, g["mu"]); out["G10"] = qG; out["G10es"] = eG
    out["Gs"] = np.column_stack([math.sqrt(H) * (g["mu"] + S["sig"][o + 1] * M.tq(a, g["nu"])) for a in AL])
    a_ = S["A"]; qA, eA, _ = sim(rng(1), a_["nu"], S["hA"][o + 1], ty, np.full(no, a_["d0"]), None, 1.0, a_["om"], a_["al"], a_["be"], a_["k1"], a_["mu"]); out["A10"] = qA; out["A10es"] = eA
    m = S["Mo"]; first = np.where(ahead[o] <= H, nr[o], 0); jc = np.where(ahead[o] <= H, S["lev"][o] * S["Bq"][first], 0.0); thr = np.column_stack([qG, out["Gs"]])
    qM, eM, cM = sim(rng(2), m["nu"], S["h"][o + 1], ty, jc, None, m["gam"], m["om"], m["al"], m["be"], m["k1"], m["mu"], thr); out["M10"] = qM; out["M10es"] = eM; out["pG"] = cM
    out["Ms"] = np.column_stack([math.sqrt(H) * (m["mu"] + np.sqrt(S["v"][o + 1]) * M.tq(a, m["nu"])) for a in AL])
    tyg = np.full((no, H), 2, np.int8); tyg[:, 0] = np.where(typ[o] == 0, 1, 2); pa = S["pawait"][o]; lam = np.where(pa[:, None] >= 0, hz(W - pa[:, None]), 0.0); surv = np.cumprod(1.0 - lam, axis=1); pc = 1.0 - surv; jg = S["lev"][o] * S["Bq"][np.where(pa >= 0, S["rawait"][o], 0)] * (pa >= 0)
    qg, eg, _ = sim(rng(3), m["nu"], S["h"][o + 1], tyg, jg, pc, m["gam"], m["om"], m["al"], m["be"], m["k1"], m["mu"]); out["Mg"] = qg; out["Mges"] = eg; out["pwin"] = pc[:, -1]
    return i, out
def dmf(dd, lags=20):   # Diebold-Mariano on the daily cross-sectional mean of a loss difference, Bartlett weights (windows overlap by nine days)
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, lags + 1): v += 2 * (1 - k / (lags + 1)) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    return dm
pin = M.pin; fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0

def selftest():   # a world simulated from the model with the paper's median numbers; see the header
    rng = np.random.default_rng(161); NS, TT, AL_, BE, NU, K1, GAM, PER = int(os.environ.get("R161_ST_N", "240")), 4600, 0.072, 0.918, 5.7, 1.8, 0.47, 63; OM = 1.0 - AL_ - BE; from arch import arch_model
    rows = []; sc = math.sqrt((NU - 2) / NU)
    for i in range(NS):
        jf = 9.6 * math.exp(0.5 * rng.standard_normal() - 0.125); ph = int(rng.integers(0, PER)); typ = np.full(TT, 2, np.int8); r = np.arange(ph, TT, PER); typ[r] = 0; typ[r[r + 1 < TT] + 1] = 1; z = rng.standard_t(NU, TT) * sc; h = np.empty(TT); v = np.empty(TT); c = 1.0
        for t in range(TT): h[t] = c; s = (1.0 + jf * c ** (GAM - 1.0)) if typ[t] == 0 else (K1 if typ[t] == 1 else 1.0); v[t] = s * c; c = OM + c * (AL_ * z[t] ** 2 + BE)
        y = np.sqrt(v) * z; ne = TT // 2; pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
        te = np.arange(TT) >= ne; ahead, since, cls, nr = windows(typ, TT); o = np.flatnonzero((np.arange(TT) + H < TT) & np.r_[te[1:], False]); W = o[:, None] + 1 + np.arange(H)[None, :]; ty = typ[W]; no = len(o)
        qG, _, _ = sim(np.random.default_rng([1, i]), float(pr["nu"]), sig[o + 1] ** 2, np.full((no, H), 2, np.int8), np.zeros(no), None, 0.0, float(pr["omega"]), float(pr["alpha[1]"]), float(pr["beta[1]"]), 1.0, float(pr["mu"]))
        qM, _, cM = sim(np.random.default_rng([2, i]), NU, h[o + 1], ty, np.full(no, jf), None, GAM, OM, AL_, BE, K1, 0.0, qG)
        tq = lambda a, nu: stats.t.ppf(a, nu) / math.sqrt(nu / (nu - 2)); Gs = np.column_stack([math.sqrt(H) * (float(pr["mu"]) + sig[o + 1] * tq(a, float(pr["nu"]))) for a in AL]); Ms = np.column_stack([math.sqrt(H) * np.sqrt(v[o + 1]) * tq(a, NU) for a in AL])
        g1 = float(pr["mu"]) + sig * tq(0.025, float(pr["nu"])); rows.append(dict(R=y[W].sum(1), cls=cls[o], since=since[o], qG=qG, qM=qM, pG=cM, Gs=Gs, Ms=Ms, one=np.array([(y <= g1)[te & (typ == k)].mean() for k in (0, 1, 2)]), nuG=float(pr["nu"])))
    cat = lambda k: np.concatenate([r_[k] for r_ in rows]); Rr, cls, since = cat("R"), cat("cls"), cat("since"); OUT = {"world": "%d simulated stocks of %d days from the model with the median numbers; GARCH-t fitted on the first half, scored on the second" % (NS, TT), "share of windows by class A, B, C": [R((cls == k).mean()) for k in range(3)],
           "GARCH-t one-day 2.5% VaR breached on reaction days, days after, ordinary days, pct": [R(100 * np.mean([r_["one"][k] for r_ in rows]), 2) for k in range(3)], "median fitted degrees of freedom": R(np.median([r_["nuG"] for r_ in rows]), 2)}
    for li, a in enumerate(AL):
        o_ = {}
        for nm, key in (("M10", "qM"), ("G10", "qG"), ("Gs", "Gs"), ("Ms", "Ms")): q = cat(key)[:, li]; o_[nm + " breached, pct: all, A, B, C"] = [R(100 * (Rr <= q).mean(), 2)] + [R(100 * (Rr <= q)[cls == k].mean(), 2) for k in range(3)]
        o_["the model's probability that G10 is breached, pct: all, A, B, C"] = [R(100 * cat("pG")[:, li].mean(), 2)] + [R(100 * cat("pG")[:, li][cls == k].mean(), 2) for k in range(3)]; LG = pin(Rr, cat("qG")[:, li], a)
        o_["fall in ten-day quantile loss against G10, pct: M10, Gs, Ms"] = [R(100 * (LG - pin(Rr, cat(k_)[:, li], a)).sum() / LG.sum(), 2) for k_ in ("qM", "Gs", "Ms")]; o_["the same for M10 by class A, B, C"] = [R(100 * (LG - pin(Rr, cat("qM")[:, li], a))[cls == k].sum() / LG[cls == k].sum(), 2) for k in range(3)]
        o_["G10 breached in class B by days since the reaction day 0..9, pct"] = [R(100 * (Rr <= cat("qG")[:, li])[(cls == 1) & (since == k)].mean(), 2) for k in range(H)]; OUT["level %g%%" % (100 * a)] = o_
    print(json.dumps(OUT, indent=1)); json.dump(OUT, open(os.path.join(OUTD, "selftest.json"), "w"), indent=1)

if __name__ == "__main__":
    if os.environ.get("R161_SELFTEST"): selftest(); sys.exit(0)
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); Wd = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"].astype(np.int64), np.ascontiguousarray(Z["typ"].astype(np.int8)), Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (Wd[k].astype(float) for k in ("v", "mu", "nu", "h"))
    NF = int(nid.max()) + 1; N = min(NF, MAXN) if MAXN else NF; cut = np.searchsorted(nid, np.arange(NF + 1)); r0 = typ == 0; r1 = typ == 1; PM = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; GAM = PM["gamma"]
    Clock, gd, _ = C7.clock_factory(C7._lib(), y, nid, dd, typ, te, 0.01, 100.0); Jm, _, md = Clock(h, mu, nu).rows((PM["theta"], PM["phi"], PM["rho"], PM["gamma"], PM["lambda"])); err = np.abs((h + Jm)[r0] / v[r0] - 1.0); assert np.quantile(err, 0.99) < 2e-3, "the announcement clock does not reproduce the stored reaction-day variances"
    Bq = np.zeros(len(y)); Bq[r0] = Jm[r0] / (md[np.searchsorted(gd, dd[r0], "left")] * h[r0] ** GAM); lev = md[np.searchsorted(gd, dd, "right")]; k1 = float(np.median((v / h)[r1 & ~te])); lg("%d stocks, %d rows; announcement clock reproduced (99th percentile of the relative error %.1e); kappa_1 %.3f; common level over 2016-2024: %.2f to %.2f" % (NF, len(y), np.quantile(err, 0.99), k1, lev[te].min(), lev[te].max()))
    n_ = cut[N]; T.NW = NW; A = T.stage(y[:n_], typ[:n_], te[:n_], nid[:n_], None, 1.0); lg("the first estimation pass (two multiples per stock) run again on %d stocks: %s" % (N, A["med"]))
    OFFP = []; pawait = np.full(len(y), -1, np.int64); rawait = np.zeros(len(y), np.int64)   # r142's guess of the day of the coming report
    for i in range(NF):
        s, e = cut[i], cut[i + 1]; r = np.flatnonzero(r0[s:e])
        for n, p in pred_rows(dd[s:e], r):
            pawait[s + r[n - 1]: s + r[n]] = p; rawait[s + r[n - 1]: s + r[n]] = r[n]
            if not te[s + r[n]]: OFFP.append(r[n] - p)
    OFFP = np.array(OFFP); grid = np.arange(-EARLY, LATE + 1); HZ = np.array([(OFFP == o_).sum() for o_ in grid]) / np.maximum(np.array([(OFFP >= o_).sum() for o_ in grid]), 1); tailp = float((OFFP > LATE).sum() / max(float((OFFP[OFFP > LATE] - LATE).sum()), 1.0))
    jobs = []; worst = [0.0, 0.0, 0.0]
    for i in range(N):
        s, e = cut[i], cut[i + 1]; sl = slice(s, e); e2 = (y[sl] - mu[sl]) ** 2; om, al, be, e_m = recover(h[sl], e2, typ[sl] == 2); g2 = sig[sl] ** 2; omg, alg, beg, e_g = recover(g2, (y[sl] - mu0[sl]) ** 2); hA, vA = A["h"][sl], A["v"][sl]; oma, ala, bea, e_a = recover(hA, (y[sl] - A["mu"][sl]) ** 2 / (vA / hA)); worst = [max(worst[0], e_m), max(worst[1], e_g), max(worst[2], e_a)]
        t_ = typ[sl]; d0 = float(np.median((vA / hA)[t_ == 0]) - 1.0) if (t_ == 0).any() else 0.0; k1a = float(np.median((vA / hA)[t_ == 1])) if (t_ == 1).any() else 1.0
        jobs.append((i, dict(y=y[sl], typ=t_, te=te[sl], sig=sig[sl], h=h[sl], v=v[sl], hA=hA, lev=lev[sl], Bq=Bq[sl], pawait=pawait[sl], rawait=rawait[sl], G=dict(om=omg, al=alg, be=beg, mu=float(mu0[s]), nu=float(nu0[s])), A=dict(om=oma, al=ala, be=bea, mu=float(A["mu"][s]), nu=float(A["nu"][s]), d0=d0, k1=k1a), Mo=dict(om=om, al=al, be=be, mu=float(mu[s]), nu=float(nu[s]), gam=GAM, k1=k1)), HZ, tailp))
    lg("the stored recursions run with the recovered numbers return the stored paths: largest relative error, the model %.1e, GARCH-t %.1e, two multiples %.1e" % tuple(worst)); assert max(worst) < 5e-3, "a stored recursion is not reproduced"
    if TEST:   # a one-day simulation must return the stored one-day VaR; nothing is scored
        H1 = []; SG = []
        for i, S, _, _ in jobs[:N]:
            o = np.flatnonzero(np.r_[S["te"][1:], False]); o = np.unique(np.r_[o[::25], o[S["typ"][o + 1] < 2]]); ty = S["typ"][o + 1][:, None]; m = S["Mo"]; ah = np.where(ty[:, 0] == 0, 1, 99); jc = np.where(ty[:, 0] == 0, S["lev"][o] * S["Bq"][o + 1], 0.0); q, _, _ = sim(np.random.default_rng([9, i]), m["nu"], S["h"][o + 1], ty, jc, None, m["gam"], m["om"], m["al"], m["be"], m["k1"], m["mu"], hz=1)
            ana = np.column_stack([m["mu"] + np.sqrt(S["v"][o + 1]) * M.tq(a, m["nu"]) for a in AL]); H1.append(np.abs(q / ana - 1.0)); SG.append(np.column_stack([(q / ana - 1.0).mean(1), ty[:, 0]]))
        H1 = np.concatenate(H1); SG = np.concatenate(SG); lg("code test: signed relative difference, mean over reaction days %.4f (%d), days after %.4f, ordinary days %.4f" % (SG[SG[:, 1] == 0, 0].mean(), int((SG[:, 1] == 0).sum()), SG[SG[:, 1] == 1, 0].mean(), SG[SG[:, 1] == 2, 0].mean())); res = stock(jobs[0]); fin = all(np.isfinite(res[1][k]).all() for k in ("G10", "A10", "M10", "Mg", "Gs", "Ms", "pG")); lg("code test: one-day simulated quantile against the stored one-day VaR, median and 99th percentile of the relative difference %.4f, %.4f; ten-day forecasts of the first stock finite: %s; its windows by class %s" % (np.median(H1), np.quantile(H1, 0.99), fin, np.bincount(res[1]["cls"], minlength=3).tolist())); sys.exit(0)
    with Pool(NW) as pool: res = pool.map(stock, jobs, chunksize=2)
    res = [(i, r_) for i, r_ in res if r_ is not None]; cat = lambda k: np.concatenate([r_[k] for i, r_ in res]); grow = np.concatenate([cut[i] + r_["row"] for i, r_ in res]); Rr, cls, ahead, since = cat("R"), cat("cls"), cat("ahead"), cat("since"); do = dd[grow]; sn = nid[grow]; dm = dmf(do); F = {k: cat(k) for k in ("G10", "Gs", "A10", "M10", "Ms", "Mg")}; E = {k: cat(k + "es") for k in ("G10", "A10", "M10", "Mg")}; pG = cat("pG"); pwin = cat("pwin")
    np.savez(os.path.join(UD, "r161rows.npz"), row=grow, R=Rr.astype(np.float32), cls=cls, ahead=ahead, since=since, pG=pG.astype(np.float32), pwin=pwin.astype(np.float32), **{k: F[k].astype(np.float32) for k in F}, **{k + "es": E[k].astype(np.float32) for k in E}); lg("%d windows from %d stocks simulated and saved" % (len(Rr), len(res)))
    CL = (("all windows", np.ones(len(Rr), bool)), ("A: a reaction day in the window", cls == 0), ("B: the last reaction day at most nine days back", cls == 1), ("C: the rest", cls == 2)); yr = pd.to_datetime(do, unit="D").year.values; ud = np.unique(do); nov = np.isin(do, ud[::H])
    NAME = {"G10": "GARCH-t, its own ten-day law", "Gs": "GARCH-t, one-day VaR times root ten", "A10": "GARCH-t with two multiples per stock, ten-day law with the schedule", "M10": "the model, ten-day law with the schedule", "Ms": "the model, one-day VaR times root ten", "Mg": "the model, ten-day law with the date guessed"}
    OUT = {"universe": "the 1,830 stocks and rows of r116; every parameter estimated before 2016 and stored; ten-day windows whose days are all in 2016-2024", "predictions_written_before_the_run": "see the script header (T1-T9)", "horizon": H, "paths": K, "windows": int(len(Rr)), "stocks": len(res), "windows by class, pct": {lab: R(100 * m_.mean(), 2) for lab, m_ in CL[1:]}, "windows with two reaction days, pct": R(100 * np.mean(cat("two")), 3),
           "recovered recursions, largest relative error (the model, GARCH-t, two multiples)": [float("%.2g" % w_) for w_ in worst], "probability under the guess that the coming report falls in the window: mean in class A, in the other classes": [R(pwin[cls == 0].mean()), R(pwin[cls != 0].mean())], "forecasters": NAME}
    for li, a in enumerate(AL):
        Q = {k: F[k][:, li] for k in F}; L = {k: pin(Rr, Q[k], a) for k in Q}; LG = L["G10"]; tot = LG.sum(); o = {}
        o["breached, pct: all windows, A, B, C"] = {k: [R(100 * (Rr <= Q[k])[m_].mean(), 2) for lab, m_ in CL] for k in Q}; o["breached on every tenth trading date only, pct: all, A, B, C"] = {k: [R(100 * (Rr <= Q[k])[m_ & nov].mean(), 2) for lab, m_ in CL] for k in Q}
        o["the model's probability that the forecast is breached, mean, pct: all, A, B, C"] = {k: [R(100 * pG[:, j * len(AL) + li][m_].mean(), 2) for lab, m_ in CL] for j, k in enumerate(("G10", "Gs"))}
        o["fall in ten-day quantile loss against G10, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (LG - L[k]).sum() / tot, 2), dm(LG - L[k], np.ones(len(Rr), bool))] for k in Q if k != "G10"}; o["the same by class, pct of G10's loss in the class: A, B, C"] = {k: [R(100 * (LG - L[k])[m_].sum() / LG[m_].sum(), 2) for lab, m_ in CL[1:]] for k in Q if k != "G10"}
        o["share of G10's loss by class, pct: A, B, C"] = [R(100 * LG[m_].sum() / tot, 1) for lab, m_ in CL[1:]]; o["M10 ahead of each, points of G10's loss (Diebold-Mariano)"] = {k: [R(100 * (L[k] - L["M10"]).sum() / tot, 2), dm(L[k] - L["M10"], np.ones(len(Rr), bool))] for k in ("A10", "Ms", "Mg", "Gs")}
        o["share of M10's gain kept when the date is guessed, pct"] = R(100 * (LG - L["Mg"]).sum() / (LG - L["M10"]).sum(), 1); o["fall in loss against G10 by year, pct: M10"] = {str(int(yy)): R(100 * (LG - L["M10"])[yr == yy].sum() / LG[yr == yy].sum(), 2) for yy in range(2016, 2025)}
        o["breached by days from the evening to the next reaction day (1..10), pct"] = {k: [R(100 * (Rr <= Q[k])[(cls == 0) & (ahead == j)].mean(), 2) for j in range(1, H + 1)] for k in ("G10", "M10", "Mg")}; o["breached by days since the last reaction day (0..29), no reaction day in the window, pct"] = {k: [R(100 * (Rr <= Q[k])[(cls != 0) & (since == j)].mean(), 2) for j in range(30)] for k in ("G10", "M10")}
        o["the model's probability for G10 by days since the last reaction day (0..29), pct"] = [R(100 * pG[:, li][(cls != 0) & (since == j)].mean(), 2) for j in range(30)]; o["breached by year, pct: class A"] = {k: {str(int(yy)): R(100 * (Rr <= Q[k])[(cls == 0) & (yr == yy)].mean(), 2) for yy in range(2016, 2025)} for k in ("G10", "M10")}
        okz = np.all([(Q[k] < 0) & (E[k][:, li] < 0) for k in E], axis=0); Zl = {k: fz0(Rr, np.minimum(Q[k], -1e-9), np.minimum(E[k][:, li], -1e-9), a) for k in E}
        o["expected shortfall: mean ten-day return on breached windows over the mean forecast shortfall there: all, A, B, C"] = {k: [R(Rr[(Rr <= Q[k]) & m_].mean() / E[k][:, li][(Rr <= Q[k]) & m_].mean(), 3) for lab, m_ in CL] for k in E}; o["joint loss FZ0: mean, and M10 against each (difference in mean, Diebold-Mariano)"] = {k: [R(Zl[k][okz].mean(), 4)] + ([R((Zl[k] - Zl["M10"])[okz].mean(), 4), dm(Zl[k] - Zl["M10"], okz)] if k != "M10" else []) for k in E}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps({k_: o[k_] for k_ in list(o)[:6]})))
    OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r161/universe.json")
