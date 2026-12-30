# r163_horizon_law.py -- THE SCHEDULE AT ANY HORIZON: A FORMULA FOR THE H-DAY VARIANCE, WHAT IT SAYS OF 5 AND 22 DAYS, AND A RULE WITHOUT SIMULATION.
#
# Why. Section 81 scored ten-day forecasts and found three things: GARCH-t's ten-day quantile is breached three times
# too often in the windows that hold a report, a one-day VaR times root ten throws the schedule away, and a guessed
# date keeps 94% to 96% of the gain where it keeps 67% to 74% at one day. Those are facts about one horizon, each
# forecast made from 40,000 simulated paths. Nothing in the paper says why the numbers are what they are, what they
# would be at another horizon, or what a forecaster without a simulator should do. If the model is right all three
# follow from one identity, which is exact under the model and needs no simulation.
#
# THE IDENTITY. The daily clock is h[t+1] = omega + h[t] (alpha e[t]^2 + beta) with e the standardized surprise, on
# every kind of day, so E(h[s+k] | evening s) = m_k with m_1 = h[s+1], m_(k+1) = omega + (alpha + beta) m_k. The
# variance of the sum of the next H returns is therefore
#     V(s, H) = sum over ordinary days of m_k + sum over days after of kappa_1 m_k + sum over reaction days of (m_k + E J_k),
# with E J_k = m_s j E(h^gamma) taken as m_s j m_k^gamma (Jensen's gap is small over a month). For a recursion of the
# standard form the same sum with every day ordinary gives its own H-day variance V_G. Three statements follow.
#  (i) The ratio. In the proportional case with the clock at its mean, a window that holds a report has variance
#      rho(H) = 1 + [(kappa_0 - 1) + (kappa_1 - 1)(1 - 1/H)] / H times a window that does not: 9.42 at one day, 2.82 at
#      five, 1.92 at ten, 1.42 at 22. The share of windows that hold a report is H / 63. A forecast that does not know the schedule is
#      therefore wrong in more windows and by less as H grows, and at a quarter every window holds one report and the
#      schedule says nothing about which.
#  (ii) The rule. A quantile forecast without simulation: H mu + c_p(nu) sqrt(V(s, H)), the one-day Student-t quantile
#      on the right variance ("the variance-sum rule"). The root-H rule is the same with V replaced by H times
#      tomorrow's variance, which is right only when no scheduled day is within H days on either side.
#  (iii) The date. If the date is not known the window's law is a mixture of two: with the probability that the report falls in the
#      window (from the hazard of r142) the variance with a report, otherwise the variance without. Its quantile is
#      the root of one equation. The exact date matters only in windows one of whose ends is near the report, a share
#      that falls as H grows.
#
# What is done.
#  PART I, no returns ("law"). A world of independent days with variance multiples kappa_0 = 9.42 on a reaction day
#   every 63 days, kappa_1 = 1.84 on the day after, Student-t innovations with 5.7 degrees of freedom. The forecaster
#   that does not know the schedule uses the Student-t that likelihood converges to on all days (r162, Part I) and
#   its own H-day law. For H from 1 to 44: rho(H); how often that forecaster's H-day quantile is breached in windows
#   that hold a report, (a) from the formula F(q / sqrt(V)) with the one-day shape and (b) from two million draws of
#   the sum itself, with the multiple fixed and with the multiple lognormal across firms (as in r161's self-test);
#   and the share of the gain that the mixture of (iii) keeps, from the expected quantile loss in closed form, with
#   the report's day drawn from the offsets of reports before 2016 (the only data Part I reads; no return enters).
#  PART I, the simulated world ("world H"): r161's self-test (the model with the paper's median numbers, GARCH-t fitted
#   to each simulated stock) run at H = 5 and H = 22.
#  PART II, the data, no simulation. For H = 2, 3, 5, 10, 15, 22 and 44 and every evening such that the next H days
#   are scored days of 2016 to 2024: Gv, GARCH-t's variance sum with its own one-day quantile; Gs and Ms, the two
#   root-H rules of r161; Av, the two multiples per stock by the variance sum; Mv, the model by the variance-sum
#   rule; Mgv, the same with the date guessed (the mixture). Also the realized sum of squared H-day returns over the
#   sum of each forecast variance, by class of window, and the model's probability, in closed form, that Gv is breached.
#  PART III, the data with simulation, at H = 5 and H = 22 only: r161's forecasters (each one's own law from 40,000
#   paths), so that the formula's forecasts can be set against the simulated ones at horizons not yet scored. At
#   H = 10 the stored forecasts of r161 are used.
#
# WHAT PART I GAVE (results/paper/diagnostics/r163/law.json, world_h5/selftest.json, world_h22/selftest.json), computed
# before the predictions and with no return of the data. The forecaster without the schedule, breached in windows
# that hold a report, at 2.5% (1%):
#     H            1            5            10           22
#     the law      22.7 (16.6)  10.7 (6.6)   7.1 (3.9)    4.6 (2.3)       two million draws of the sum; multiple 9.42
#     the world    25.4         11.7 (7.4)   7.8 (4.1)    4.8 (2.1)       GARCH-t fitted to the simulated model
#     the data     22.3 (17.0)  .            7.62 (4.31)  .               Sections 34 and 81
#   (The world's firms have a mean multiple of 10.6, the law's 9.42, which is why the world is higher at short
#   horizons.) The formula F(q / sqrt(V)) with the one-day shape gives 22.7, 9.8, 6.4 and 4.3 at 2.5%: it is the sum
#   of a large fat-tailed day and H - 1 small ones that it misses, and the draws do not. In the world the model's
#   own H-day law is breached in 2.6%, 2.5% and 2.4% of the windows that hold a report at H = 5, 10 and 22, and its
#   quantile loss is 9.0%, 7.2% and 5.2% below the fitted GARCH-t's at 2.5% (12.8%, 9.4%, 6.1% at 1%); in the windows
#   that hold a report 36%, 20% and 7% below (47%, 25%, 8%). In the data at ten days those figures were 5.6% and
#   7.0%, and 19.7% and 26.5% in the windows that hold a report. The model's one-day VaR times root H keeps 24% of
#   the gain at five days in the world, 9% at ten and none at 22.
#   The date. With the report's day drawn from the offsets of the 67,029 reports before 2016 (standard deviation
#   12.2 trading days, 69% within two days of the guess, 91% within five), the mixture keeps 58.8% of the gain at
#   one day, 81.7% at five, 89.4% at ten and 94.9% at 22 at the 2.5% level (67.1%, 85.7%, 92.3%, 96.9% at 1%). The
#   data gave 67% and 74% at one day (r142) and 93.9% and 96.1% at ten (r161): the law is 4 to 8 points low at both
#   horizons already scored, and the predictions below allow for that.
#
# CODE TEST (R163_TEST=1, 40 stocks, H = 10, no return scored): the closed-form quantiles against the stored simulated
# ones of r161, window by window. Median ratio at 2.5% in windows of class A, B and C: Mv over the stored M10 1.008,
# 1.007, 1.007 (5th to 95th percentile of the ratio 0.99 to 1.03); Gv over G10 1.005 in each; Av over A10 1.005 to
# 1.007; Mgv over Mg 1.005. At 1% every closed form is 3% to 4.5% wider than the simulated quantile, because a
# ten-day sum has a thinner 1% tail than one day and the rule uses the one-day quantile. Gs and Ms reproduce r161's
# to the last digit.
#
# PREDICTIONS, WRITTEN BEFORE ANY FORECAST OF THE DATA AT A HORIZON OTHER THAN TEN DAYS WAS SCORED, AND BEFORE ANY
# CLOSED-FORM FORECAST WAS SCORED AT ANY HORIZON (2026-12-30). Known beforehand: the results note to Section 82, Part
# I above, the code test, and the results of r164 (one-day forecasts only; r165 was running and had not been read).
#  L1. Five days. In the windows that hold a report the simulated GARCH-t law is breached in 9.5% to 12.5% of them
#      at 2.5% and 5.6% to 8.0% at 1%; in the windows just after one (class B) in 1.2% to 2.3% and 0.4% to 1.1%. The
#      simulated model is breached in 2.0% to 3.4% and 0.7% to 1.6% of the windows that hold a report.
#  L2. Twenty-two days. The same four numbers for GARCH-t: 4.0% to 5.8% and 1.8% to 3.0%; 1.3% to 2.5% and 0.45% to
#      1.2%. The simulated model in the windows that hold a report: 2.0% to 3.4% and 0.7% to 1.6%.
#  L3. The model as a theory of the standard forecast. Its probability that the simulated GARCH-t quantile is
#      breached, averaged over the windows that hold a report, is within 1.2 points of the realized rate at 2.5%
#      and 0.8 at 1% at five days, and within 0.8 and 0.5 at 22 days.
#  L4. Loss. The simulated model's quantile loss is 5.5% to 8.5% below the simulated GARCH-t law's at 2.5% and 7.5%
#      to 11.5% at 1% at five days, and 2.5% to 5.0% and 3.0% to 6.0% at 22 days (Diebold-Mariano above 4 at five
#      days and above 3 at 22). In the windows that hold a report: 30% to 40% and 40% to 52% at five days, 5.5% to
#      8.5% and 6.5% to 10% at 22.
#  L5. The date. The simulated model with the date guessed keeps 84% to 93% of the gain at 2.5% and 87% to 95% at
#      1% at five days, and 95% to 99.5% at both levels at 22 days. In the closed-form family (Mgv against Mv, over
#      Gv) the share kept rises with H at every step of 2, 3, 5, 10, 15, 22, 44.
#  L6. The variance. The sum of squared H-day returns over the sum of GARCH-t's H-day variance, in the windows that
#      hold a report, is 2.3 to 3.4 at five days (the formula's rho is 2.82), 1.6 to 2.3 at ten (1.92) and 1.2 to
#      1.75 at 22 (1.42), and falls at every step of the grid; for the model's variance it is 0.85 to 1.3 at each
#      of the three horizons with 2020 left out.
#  L7. The rule without simulation. Mv keeps at least 90% of the simulated model's gain over the simulated GARCH-t
#      law at 2.5% and at least 85% at 1%, at each of 5, 10 and 22 days, and the simulated model is ahead of it by
#      under 0.5 points of that law's loss. In the windows that hold a report Mv is breached in 2.0% to 3.4% of
#      them at 2.5% at each of the three horizons.
#  L8. The root-H rule. Ms keeps under 35% of the simulated model's gain at five days and under 15% at 22, and is
#      breached in more than 8% of the windows that hold a report at five days and more than 4% at 22 (2.5% level).
#  L9. The whole grid, closed forms. Gv's breach rate in the windows that hold a report falls at every step from
#      H = 2 to H = 44 at both levels and is within 1.5 points of the law's (17.2, 14.1, 10.7, 7.1, 5.7, 4.6, 3.3 at
#      2.5%). Mv's gain over Gv in those windows falls at every step, and over all windows it is lower at 44 days
#      than at 22, lower at 22 than at 10, and between 0.5% and 4% at 44.
# How to read it. L1, L2 and L6 are the test of the identity: the numbers were written from a formula and two worlds
# before the horizons were scored. If they hold, the ten-day result of Section 81 is one point on a curve the model
# draws in advance, and the paper can state the curve. L7 decides whether a forecaster needs a simulator: if Mv
# keeps under 80% the rule is reported as an approximation and the simulated law stays the paper's forecast. L5 and
# L9 say how the worth of the exact date and of the schedule itself change with the horizon. If the simulated model
# is breached in more than 3.4% of the windows that hold a report at 22 days, its level over a month is not right
# (the common level held fixed for 22 days, market-wide falls) and the paper says the comparison across windows
# holds and the level does not, as it does at ten days.
#
# Usage: python tools/r163_horizon_law.py law        Part I (needs r116rows.npz for the dates of reports before 2016, and r162 for the fitted Student-t)
#        python tools/r163_horizon_law.py world 5    the simulated world at a horizon
#        R163_TEST=1 R163_MAXN=40 python tools/r163_horizon_law.py     the code test
#        python tools/r163_horizon_law.py            Parts II and III (needs the row files of r116, r127, r161, the results of r132, gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from scipy.special import stdtr
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r161_ten_day_horizon as T10
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r163"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe")
AL = (0.025, 0.01); GRID = (2, 3, 5, 10, 15, 22, 44); SIMH = (5, 22); NW = int(os.environ.get("R163_WORKERS", "14")); MAXN = int(os.environ.get("R163_MAXN", "0")); TEST = bool(os.environ.get("R163_TEST")); EARLY, LATE = T10.EARLY, T10.LATE
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None
tq = lambda a, nu: stats.t.ppf(a, nu) / math.sqrt(nu / (nu - 2)); ucdf = lambda x, nu: stdtr(nu, x * math.sqrt(nu / (nu - 2)))   # unit-variance Student-t: quantile and distribution function
K0, K1L, NU, PER = 9.42, 1.84, 5.7, 63
def rho(H, k0=K0, k1=K1L): return 1.0 + ((k0 - 1.0) + (k1 - 1.0) * (1.0 - 1.0 / H)) / H
def mixq(a, nu, pw, V1, V0):   # the a-quantile of a mixture: with probability pw a unit-variance Student-t scaled to variance V1, otherwise to V0
    c = tq(a, nu); lo = c * np.sqrt(np.maximum(V1, V0)); hi = c * np.sqrt(np.minimum(V1, V0)); s1 = np.sqrt(V1); s0 = np.sqrt(V0)
    for _ in range(46):
        mid = 0.5 * (lo + hi); up = pw * ucdf(mid / s1, nu) + (1.0 - pw) * ucdf(mid / s0, nu) > a; hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    return 0.5 * (lo + hi)
def eloss(q, V, a, nu):   # expected quantile loss of the forecast q when the sum is a unit-variance Student-t scaled to variance V (mean zero), in closed form
    c = math.sqrt((nu - 2.0) / nu); t = q / (np.sqrt(V) * c); return q * (stdtr(nu, t) - a) + np.sqrt(V) * c * stats.t.pdf(t, nu) * (nu + t * t) / (nu - 1.0)

# ---------- Part I ----------
def offsets():   # r142's offsets (the report's row less the predicted row) for reports before 2016, and its hazard
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"].astype(np.int64), Z["typ"], Z["te"]; NF = int(nid.max()) + 1; cut = np.searchsorted(nid, np.arange(NF + 1)); OFFP = []
    for i in range(NF):
        s, e = cut[i], cut[i + 1]; r = np.flatnonzero(typ[s:e] == 0)
        for n, p in T10.pred_rows(dd[s:e], r):
            if not te[s + r[n]]: OFFP.append(r[n] - p)
    OFFP = np.array(OFFP); grid = np.arange(-EARLY, LATE + 1); HZ = np.array([(OFFP == o_).sum() for o_ in grid]) / np.maximum(np.array([(OFFP >= o_).sum() for o_ in grid]), 1); tailp = float((OFFP > LATE).sum() / max(float((OFFP[OFFP > LATE] - LATE).sum()), 1.0)); return OFFP, HZ, tailp
AC, BC = 0.072, 0.918   # the median daily clock
def gafter(d):   # the after-effect (Proposition 2): the standard recursion's variance for tomorrow over the ordinary variance, in expectation, on the evening d days after a reaction day
    d = np.asarray(d, float); return 1.0 + AC * (K0 - 1.0) * BC ** d + np.where(d >= 1, AC * (K1L - 1.0) * BC ** np.maximum(d - 1.0, 0.0), 0.0)
def vblind(d, H, sbar):   # that recursion's own forecast of the variance of the next H days: tomorrow's variance returning to its mean at the rate alpha + beta
    k = np.arange(H)[None, :]; return (sbar + (AC + BC) ** k * (gafter(d)[:, None] - sbar)).sum(1)
def law():
    import r162_backtest_on_the_schedule as B
    s_, n_ = B.pseudo_true(NU, [(B.P0, K0), (B.P1, K1L), (1 - B.P0 - B.P1, 1.0)]); OFFP, HZ, tailp = offsets(); hz = lambda o: np.where(o < -EARLY, 0.0, np.where(o > LATE, tailp, HZ[np.clip(o + EARLY, 0, len(HZ) - 1)]))
    ev, ew = np.unique(np.clip(OFFP, -40, 60), return_counts=True); ew = ew / ew.sum(); rng = np.random.default_rng(163); sc = math.sqrt((NU - 2) / NU); sbar = float(np.mean(gafter(np.arange(PER))))
    OUT = {"world": "independent days in units of the ordinary variance; a reaction day every 63 days with variance multiple %.2f, the day after %.2f, Student-t innovations with %.1f degrees of freedom. The forecaster without the schedule: a recursion of the standard form with the daily clock's alpha %.3f and beta %.3f, whose variance exceeds the ordinary one by the after-effect of Proposition 2 (in expectation), its own forecast of the next H days, and the tail of the Student-t that likelihood converges to on all days" % (K0, K1L, NU, AC, BC),
           "the fitted Student-t: standard deviation over ordinary volatility, degrees of freedom, variance over ordinary variance": [R(s_, 4), R(n_, 3), R(s_ * s_, 4)], "the standard recursion's variance over the ordinary variance: mean over the 63 days, on the evening of a reaction day, 5, 10, 22 and 62 days after": [R(sbar, 4)] + [R(float(gafter(d)), 4) for d in (0, 5, 10, 22, 62)],
           "offsets of reports before 2016 from the guessed day (trading days): number, mean, standard deviation, share within 2, 5, 10 days": [int(len(OFFP)), R(OFFP.mean(), 2), R(OFFP.std(), 2)] + [R(np.mean(np.abs(OFFP) <= k), 3) for k in (2, 5, 10)], "rows": []}
    for H in (1, 2, 3, 5, 10, 15, 22, 44):
        N = 2_000_000 if H <= 22 else 1_000_000; row = {"H": H, "share of windows that hold a report": R(min(H, PER) / PER, 4), "rho(H): variance of a window with a report over one without": R(rho(H), 3)}
        cs = np.quantile((rng.standard_t(n_, size=(N, H)) * math.sqrt((n_ - 2) / n_)).sum(1), AL) / math.sqrt(H)   # the forecaster's H-day quantile over the root of its H-day variance
        eps = rng.standard_t(NU, size=(N, H)) * sc; S0 = eps.sum(1); tau = rng.integers(0, H, N); ar = np.arange(N); e0 = eps[ar, tau]; e1 = np.where(tau + 1 < H, eps[ar, np.minimum(tau + 1, H - 1)], 0.0)
        kf = 1.0 + (K0 - 1.0) * np.exp(0.5 * rng.standard_normal(N) - 0.125); SA = S0 + (math.sqrt(K0) - 1.0) * e0 + (math.sqrt(K1L) - 1.0) * e1; SAl = S0 + (np.sqrt(kf) - 1.0) * e0 + (math.sqrt(K1L) - 1.0) * e1
        VGd = vblind(np.arange(PER), H, sbar); VGA = VGd[PER - 1 - tau]; VA = H + (K0 - 1.0) + (K1L - 1.0) * (tau + 1 < H); dB = np.arange(0, min(H, PER - H)); dC = np.arange(min(H, PER - H), PER - H)   # evenings d days after a reaction day whose window holds no report: just after (B) and the rest (C)
        row["the forecaster's H-day variance over H ordinary variances: mean over evenings whose window holds a report, evenings just after one, the rest"] = [R(float(VGd[PER - np.arange(1, min(H, PER) + 1)].mean() / H), 4), R(float(VGd[dB].mean() / H), 4) if len(dB) else None, R(float(VGd[dC].mean() / H), 4) if len(dC) else None]
        for li, a in enumerate(AL):
            brk = lambda ds: R(100 * float(np.mean([np.mean(S0 + (math.sqrt(K1L) - 1.0) * eps[:, 0] * (d == 0) <= cs[li] * math.sqrt(VGd[d])) for d in ds])), 2) if len(ds) else None
            o = {"the forecaster's H-day quantile over the root of its H-day variance": R(cs[li], 4), "breached in windows that hold a report, pct: the formula F(q / root V) with the one-day shape; draws of the sum; draws with the multiple lognormal across firms": [R(100 * np.mean(ucdf(cs[li] * np.sqrt(VGA / VA), NU)), 2), R(100 * np.mean(SA <= cs[li] * np.sqrt(VGA)), 2), R(100 * np.mean(SAl <= cs[li] * np.sqrt(VGA)), 2)],
                 "breached in windows without a report, pct (draws; the after-effect at its mean): just after one, the rest": [brk(dB), brk(dC[:: max(1, len(dC) // 8)])]}
            # the date: evenings tau = 1..63 days before the report (d = 63 - tau days after the last), the guessed day e days before the report
            TA = np.arange(1, PER + 1)[:, None, None]; EE = ev[None, :, None]; KK = np.arange(1, H + 1)[None, None, :]; lam = hz(EE - TA + KK); pc = 1.0 - np.cumprod(1.0 - lam, axis=2); w = np.diff(np.concatenate([np.zeros(pc.shape[:2] + (1,)), pc], axis=2), axis=2); pw = pc[:, :, -1]; ta = TA[:, :, 0] * np.ones_like(pw, dtype=int)
            base = H + (K1L - 1.0) * (ta == PER); Vk = (K0 - 1.0) + (K1L - 1.0) * (KK < H); V1 = base + np.where(pw > 1e-12, (w * Vk).sum(2) / np.maximum(pw, 1e-12), K0 - 1.0); Vt = base + np.where(ta <= H, (K0 - 1.0) + (K1L - 1.0) * (ta < H), 0.0)
            qo = tq(a, NU) * np.sqrt(Vt); qg = mixq(a, NU, pw, V1, base); qbl = cs[li] * np.sqrt(VGd[PER - ta]); Lb, Lo, Lg = (float((eloss(q_, Vt, a, NU) * ew[None, :]).sum()) for q_ in (qbl, qo, qg)); inA = ta <= H
            o["expected quantile loss in closed form: fall against the forecaster without the schedule, pct, with the date known and with the date guessed"] = [R(100 * (Lb - Lo) / Lb, 2), R(100 * (Lb - Lg) / Lb, 2)]; o["share of the gain kept when the date is guessed, pct"] = R(100 * (Lb - Lg) / (Lb - Lo), 1)
            o["the same fall with the date known, in windows that hold a report, pct of the loss there"] = R(100 * float(((eloss(qbl, Vt, a, NU) - eloss(qo, Vt, a, NU)) * ew[None, :] * inA).sum() / (eloss(qbl, Vt, a, NU) * ew[None, :] * inA).sum()), 2)
            o["mean probability that the report falls in the window under the guess: windows that hold it, windows that do not"] = [R(float((pw * ew[None, :] * inA).sum() / inA[:, 0].sum()), 3), R(float((pw * ew[None, :] * ~inA).sum() / max((~inA)[:, 0].sum(), 1)), 3)]
            row["level %g%%" % (100 * a)] = o
        OUT["rows"].append(row); lg("H %d: %s" % (H, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, "law.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r163/law.json")

# ---------- Parts II and III: one stock ----------
def msum(h1, om, ab, H):   # the expected ordinary variance on each day of the window
    m = np.empty((len(h1), H)); m[:, 0] = h1
    for k in range(1, H): m[:, k] = om + ab * m[:, k - 1]
    return m
def closed(job):   # every closed-form forecast of one stock, for the horizon T10.H; with SIM also r161's simulated forecasts
    i, S, HZ, tailp = job; H = T10.H; n = len(S["y"]); typ = S["typ"]; y = S["y"]; hz = lambda o: np.where(o < -EARLY, 0.0, np.where(o > LATE, tailp, HZ[np.clip(o + EARLY, 0, len(HZ) - 1)]))
    ahead, since, cls, nr = T10.windows(typ, n); o = np.flatnonzero((np.arange(n) + H < n) & np.r_[S["te"][1:], False])
    if len(o) == 0: return i, None
    W = o[:, None] + 1 + np.arange(H)[None, :]; ok = S["te"][W].all(1); o, W = o[ok], W[ok]; no = len(o)
    if no == 0: return i, None
    ty = typ[W]; out = {"row": o, "R": y[W].sum(1), "cls": cls[o].astype(np.int8), "ahead": np.minimum(ahead[o], 99).astype(np.int16), "since": np.minimum(since[o], 99).astype(np.int16)}
    g = S["G"]; VG = msum(S["sig"][o + 1] ** 2, g["om"], g["al"] + g["be"], H).sum(1); a_ = S["A"]; VA = (msum(S["hA"][o + 1], a_["om"], a_["al"] + a_["be"], H) * np.where(ty == 0, 1.0 + a_["d0"], np.where(ty == 1, a_["k1"], 1.0))).sum(1)
    m = S["Mo"]; mM = msum(S["h"][o + 1], m["om"], m["al"] + m["be"], H); first = np.where(ahead[o] <= H, nr[o], 0); jc = np.where(ahead[o] <= H, S["lev"][o] * S["Bq"][first], 0.0); VM = (mM * np.where(ty == 1, m["k1"], 1.0) + np.where(ty == 0, jc[:, None] * mM ** m["gam"], 0.0)).sum(1)
    # the date guessed: with the probability that the awaited report falls in the window, the variance with it; otherwise without
    d1 = typ[o] == 0; V0 = mM.sum(1) + np.where(d1, (m["k1"] - 1.0) * mM[:, 0], 0.0); pa = S["pawait"][o]; lam = np.where(pa[:, None] >= 0, hz(W - pa[:, None]), 0.0); pc = 1.0 - np.cumprod(1.0 - lam, axis=1); w = np.diff(np.concatenate([np.zeros((no, 1)), pc], axis=1), axis=1); pw = pc[:, -1]
    jg = S["lev"][o] * S["Bq"][np.where(pa >= 0, S["rawait"][o], 0)] * (pa >= 0); ext = jg[:, None] * mM ** m["gam"]; ext[:, :-1] += (m["k1"] - 1.0) * mM[:, 1:]; V1 = V0 + np.where(pw > 1e-12, (w * ext).sum(1) / np.maximum(pw, 1e-12), 0.0)
    out["VG"] = VG; out["VM"] = VM; out["pwin"] = pw; out["muG"] = np.full(no, g["mu"]); out["muM"] = np.full(no, m["mu"]); out["nuM"] = np.full(no, m["nu"])
    out["Gv"] = np.column_stack([H * g["mu"] + tq(a, g["nu"]) * np.sqrt(VG) for a in AL]); out["Gs"] = np.column_stack([math.sqrt(H) * (g["mu"] + S["sig"][o + 1] * tq(a, g["nu"])) for a in AL]); out["Av"] = np.column_stack([H * a_["mu"] + tq(a, a_["nu"]) * np.sqrt(VA) for a in AL])
    out["Mv"] = np.column_stack([H * m["mu"] + tq(a, m["nu"]) * np.sqrt(VM) for a in AL]); out["Ms"] = np.column_stack([math.sqrt(H) * (m["mu"] + np.sqrt(S["v"][o + 1]) * tq(a, m["nu"])) for a in AL]); out["Mgv"] = np.column_stack([H * m["mu"] + np.where(pw > 1e-12, mixq(a, m["nu"], pw, V1, V0), tq(a, m["nu"]) * np.sqrt(V0)) for a in AL])
    out["pGv"] = ucdf((out["Gv"] - H * m["mu"]) / np.sqrt(VM)[:, None], m["nu"])   # the model's probability that Gv is breached, in closed form
    if SIM:
        j, s_ = T10.stock(job); assert np.array_equal(s_["row"], o)
        for k in ("G10", "A10", "M10", "Mg", "pG"): out["sim_" + k] = s_[k]
        out["pGsim_cf"] = ucdf((s_["G10"] - H * m["mu"]) / np.sqrt(VM)[:, None], m["nu"])
    return i, out
SIM = False
def dmf(dd, lags):
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, lags + 1): v += 2 * (1 - k / (lags + 1)) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    return dm
pin = M.pin
def prep():   # the stored rows and, by exact least squares, the three numbers of each stored recursion: as in r161
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); Wd = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"].astype(np.int64), np.ascontiguousarray(Z["typ"].astype(np.int8)), Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (Wd[k].astype(float) for k in ("v", "mu", "nu", "h"))
    NF = int(nid.max()) + 1; N = min(NF, MAXN) if MAXN else NF; cut = np.searchsorted(nid, np.arange(NF + 1)); r0 = typ == 0; r1 = typ == 1; PM = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; GAM = PM["gamma"]
    Clock, gd, _ = C7.clock_factory(C7._lib(), y, nid, dd, typ, te, 0.01, 100.0); Jm, _, md = Clock(h, mu, nu).rows((PM["theta"], PM["phi"], PM["rho"], PM["gamma"], PM["lambda"])); err = np.abs((h + Jm)[r0] / v[r0] - 1.0); assert np.quantile(err, 0.99) < 2e-3
    Bq = np.zeros(len(y)); Bq[r0] = Jm[r0] / (md[np.searchsorted(gd, dd[r0], "left")] * h[r0] ** GAM); lev = md[np.searchsorted(gd, dd, "right")]; k1 = float(np.median((v / h)[r1 & ~te])); n_ = cut[N]; T.NW = NW; A = T.stage(y[:n_], typ[:n_], te[:n_], nid[:n_], None, 1.0); lg("%d stocks; the first estimation pass run again: %s" % (N, A["med"]))
    OFFP = []; pawait = np.full(len(y), -1, np.int64); rawait = np.zeros(len(y), np.int64)
    for i in range(NF):
        s, e = cut[i], cut[i + 1]; r = np.flatnonzero(r0[s:e])
        for n, p in T10.pred_rows(dd[s:e], r):
            pawait[s + r[n - 1]: s + r[n]] = p; rawait[s + r[n - 1]: s + r[n]] = r[n]
            if not te[s + r[n]]: OFFP.append(r[n] - p)
    OFFP = np.array(OFFP); grid = np.arange(-EARLY, LATE + 1); HZ = np.array([(OFFP == o_).sum() for o_ in grid]) / np.maximum(np.array([(OFFP >= o_).sum() for o_ in grid]), 1); tailp = float((OFFP > LATE).sum() / max(float((OFFP[OFFP > LATE] - LATE).sum()), 1.0)); jobs = []; worst = [0.0, 0.0, 0.0]
    for i in range(N):
        s, e = cut[i], cut[i + 1]; sl = slice(s, e); e2 = (y[sl] - mu[sl]) ** 2; om, al, be, e_m = T10.recover(h[sl], e2, typ[sl] == 2); g2 = sig[sl] ** 2; omg, alg, beg, e_g = T10.recover(g2, (y[sl] - mu0[sl]) ** 2); hA, vA = A["h"][sl], A["v"][sl]; oma, ala, bea, e_a = T10.recover(hA, (y[sl] - A["mu"][sl]) ** 2 / (vA / hA)); worst = [max(worst[0], e_m), max(worst[1], e_g), max(worst[2], e_a)]
        t_ = typ[sl]; d0 = float(np.median((vA / hA)[t_ == 0]) - 1.0) if (t_ == 0).any() else 0.0; k1a = float(np.median((vA / hA)[t_ == 1])) if (t_ == 1).any() else 1.0
        jobs.append((i, dict(y=y[sl], typ=t_, te=te[sl], sig=sig[sl], h=h[sl], v=v[sl], hA=hA, lev=lev[sl], Bq=Bq[sl], pawait=pawait[sl], rawait=rawait[sl], G=dict(om=omg, al=alg, be=beg, mu=float(mu0[s]), nu=float(nu0[s])), A=dict(om=oma, al=ala, be=bea, mu=float(A["mu"][s]), nu=float(A["nu"][s]), d0=d0, k1=k1a), Mo=dict(om=om, al=al, be=be, mu=float(mu[s]), nu=float(nu[s]), gam=GAM, k1=k1)), HZ, tailp))
    assert max(worst) < 5e-3, "a stored recursion is not reproduced"; lg("the stored recursions are reproduced (largest relative error %.1e)" % max(worst)); return jobs, cut, dd, nid

def score(H, D, do, has_sim):   # every statistic of one horizon
    Rr, cls = D["R"], D["cls"]; CL = (("all", np.ones(len(Rr), bool)), ("A", cls == 0), ("B", cls == 1), ("C", cls == 2)); dm = dmf(do, 2 * H); yr = pd.to_datetime(do, unit="D").year.values; n20 = yr != 2020; one = np.ones(len(Rr), bool)
    mean = lambda x, m_: R(100 * x[m_].mean(), 2) if m_.any() else None; ratio = lambda num, den, m_: R(num[m_].sum() / den[m_].sum(), 3) if m_.any() else None; eG = (Rr - H * D["muG"]) ** 2; eM = (Rr - H * D["muM"]) ** 2
    O = {"horizon": H, "windows": int(len(Rr)), "windows by class A, B, C, pct": [R(100 * m_.mean(), 2) for lab, m_ in CL[1:]], "rho(H) from the formula with kappa_0 9.42 and kappa_1 1.84": R(rho(H), 3),
         "sum of squared H-day returns over the sum of the forecast variance, by class (all, A, B, C)": {"GARCH-t": [ratio(eG, D["VG"], m_) for lab, m_ in CL], "the model": [ratio(eM, D["VM"], m_) for lab, m_ in CL], "GARCH-t, without 2020": [ratio(eG, D["VG"], m_ & n20) for lab, m_ in CL], "the model, without 2020": [ratio(eM, D["VM"], m_ & n20) for lab, m_ in CL]},
         "the model's variance over GARCH-t's, ratio of sums, by class (all, A, B, C)": [ratio(D["VM"], D["VG"], m_) for lab, m_ in CL]}
    names = ["Gv", "Gs", "Av", "Mv", "Ms", "Mgv"] + (["sim_G10", "sim_A10", "sim_M10", "sim_Mg"] if has_sim else [])
    for li, a in enumerate(AL):
        Q = {k: D[k][:, li].astype(float) for k in names}; L = {k: pin(Rr, Q[k], a) for k in Q}; o = {}; LG = L["Gv"]; tot = LG.sum()
        o["breached, pct: all windows, A, B, C"] = {k: [mean((Rr <= Q[k]), m_) for lab, m_ in CL] for k in Q}; o["breached without 2020, pct: all windows, A, B, C"] = {k: [mean((Rr <= Q[k]), m_ & n20) for lab, m_ in CL] for k in ("Gv", "Mv")}
        o["the model's probability in closed form that Gv is breached, mean, pct: all, A, B, C"] = [mean(D["pGv"][:, li], m_) for lab, m_ in CL]
        o["fall in H-day quantile loss against Gv, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (LG - L[k]).sum() / tot, 2), dm(LG - L[k], one)] for k in Q if k != "Gv"}; o["the same by class for Mv, pct of Gv's loss in the class: A, B, C"] = [R(100 * (LG - L["Mv"])[m_].sum() / LG[m_].sum(), 2) if m_.any() else None for lab, m_ in CL[1:]]
        o["Mv ahead of each, points of Gv's loss (Diebold-Mariano)"] = {k: [R(100 * (L[k] - L["Mv"]).sum() / tot, 2), dm(L[k] - L["Mv"], one)] for k in ("Av", "Ms", "Mgv")}; o["share of Mv's gain kept when the date is guessed (Mgv), pct"] = R(100 * (LG - L["Mgv"]).sum() / (LG - L["Mv"]).sum(), 1)
        o["fall in loss of Mv against Gv by year, pct"] = {str(int(yy)): R(100 * (LG - L["Mv"])[yr == yy].sum() / LG[yr == yy].sum(), 2) for yy in range(2016, 2025)}
        if has_sim:
            LS = L["sim_G10"]; ts = LS.sum(); gM = (LS - L["sim_M10"]).sum(); o["the simulated forecasts: fall in loss against the simulated GARCH-t law, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (LS - L[k]).sum() / ts, 2), dm(LS - L[k], one)] for k in Q if k != "sim_G10"}
            o["share of the simulated model's gain over the simulated GARCH-t law kept by: Mv, Ms, sim_Mg, Mgv, pct"] = [R(100 * (LS - L[k]).sum() / gM, 1) for k in ("Mv", "Ms", "sim_Mg", "Mgv")]; o["the simulated model ahead of Mv, points of the simulated GARCH-t law's loss (Diebold-Mariano)"] = [R(100 * (L["Mv"] - L["sim_M10"]).sum() / ts, 2), dm(L["Mv"] - L["sim_M10"], one)]
            o["the simulated model's gain by class, pct of the simulated GARCH-t law's loss in the class: A, B, C"] = [R(100 * (LS - L["sim_M10"])[m_].sum() / LS[m_].sum(), 2) for lab, m_ in CL[1:]]
            o["the model's probability that the simulated GARCH-t quantile is breached, mean, pct (all, A, B, C): from the paths; in closed form"] = [[mean(D["sim_pG"][:, li], m_) for lab, m_ in CL], [mean(D["pGsim_cf"][:, li], m_) for lab, m_ in CL]]
            o["closed form against simulation, median of the ratio of quantiles by class (A, B, C): Mv over the simulated model; Gv over the simulated GARCH-t law; Mgv over the simulated guess"] = [[R(np.median(Q[k1_][m_] / Q[k2_][m_]), 4) for lab, m_ in CL[1:]] for k1_, k2_ in (("Mv", "sim_M10"), ("Gv", "sim_G10"), ("Mgv", "sim_Mg"))]
        O["level %g%%" % (100 * a)] = o
    return O

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "law": law(); sys.exit(0)
    if mode == "world":   # r161's self-test at another horizon
        H = int(sys.argv[2]); T10.H = H; T10.OUTD = os.path.join(OUTD, "world_h%d" % H); os.makedirs(T10.OUTD, exist_ok=True); os.environ.setdefault("R161_ST_N", "120"); T10.selftest(); sys.exit(0)
    jobs, cut, dd, nid = prep(); OUT = {"universe": "the 1,830 stocks and rows of r116; every parameter estimated before 2016 and stored; windows whose days are all in 2016-2024", "predictions_written_before_the_run": "see the script header", "paths in the simulated forecasts": T10.K,
                                        "forecasters": {"Gv": "GARCH-t, its variance sum with its one-day quantile", "Gs": "GARCH-t, one-day VaR times root H", "Av": "GARCH-t with two multiples per stock, variance sum with the schedule", "Mv": "the model, the variance-sum rule with the schedule", "Ms": "the model, one-day VaR times root H", "Mgv": "the model, the variance-sum rule with the date guessed (a mixture of two)", "sim_*": "r161's forecasters, each one's own law from simulated paths"}}
    def run(H, sim):
        global SIM
        T10.H = H; SIM = sim
        with Pool(NW) as pool: res = pool.map(closed, jobs, chunksize=2)
        res = [(i, r_) for i, r_ in res if r_ is not None]; D = {k: np.concatenate([r_[k] for i, r_ in res]) for k in res[0][1]}; D["grow"] = np.concatenate([cut[i] + r_["row"] for i, r_ in res]); return D
    if TEST:   # H = 10: the closed-form quantiles against r161's stored simulated ones; no return is scored
        D = run(10, False); S = np.load(os.path.join(UD, "r161rows.npz")); pos = np.searchsorted(S["row"], D["grow"]); assert np.array_equal(S["row"][pos], D["grow"]); cls = D["cls"]
        for k1_, k2_ in (("Mv", "M10"), ("Gv", "G10"), ("Av", "A10"), ("Mgv", "Mg"), ("Gs", "Gs"), ("Ms", "Ms")):
            r_ = D[k1_] / S[k2_][pos]; lg("code test, H 10, %s over stored %s: median ratio by class A, B, C at 2.5%% %s, at 1%% %s; 5th and 95th percentile at 2.5%% %s" % (k1_, k2_, [R(np.median(r_[cls == c, 0]), 4) for c in range(3)], [R(np.median(r_[cls == c, 1]), 4) for c in range(3)], [R(np.quantile(r_[:, 0], q_), 3) for q_ in (0.05, 0.95)]))
        lg("code test: the model's probability that the stored G10 is breached, closed form against the stored paths, mean by class A, B, C at 2.5%%: %s against %s" % ([R(100 * D["pGv"][cls == c, 0].mean(), 2) for c in range(3)], [R(100 * S["pG"][pos][cls == c, 0].mean(), 2) for c in range(3)])); sys.exit(0)
    S10 = np.load(os.path.join(UD, "r161rows.npz"))
    for sim in (False, True):
        for H in (GRID if not sim else SIMH):
            D = run(H, sim); do = dd[D["grow"]]; has = sim
            if H == 10 and not sim:
                pos = np.searchsorted(S10["row"], D["grow"]); assert np.array_equal(S10["row"][pos], D["grow"]); has = True
                for k in ("G10", "A10", "M10", "Mg"): D["sim_" + k] = S10[k][pos]
                D["sim_pG"] = S10["pG"][pos][:, :2]; D["pGsim_cf"] = ucdf((D["sim_G10"].astype(float) - H * D["muM"][:, None]) / np.sqrt(D["VM"])[:, None], D["nuM"][:, None])
            if sim: np.savez(os.path.join(UD, "r163rows_h%d.npz" % H), **{k: (v_.astype(np.float32) if v_.dtype == np.float64 else v_) for k, v_ in D.items()})
            key = "H %d%s" % (H, ", with the simulated forecasts" if sim else ""); OUT[key] = score(H, D, do, has); lg("%s: %s" % (key, json.dumps(OUT[key]))); OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    lg("wrote results/paper/diagnostics/r163/universe.json")
