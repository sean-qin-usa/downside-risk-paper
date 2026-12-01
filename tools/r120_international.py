# r120_international.py -- THE CORE RESULT AND THE TWO-CLOCK MODEL'S PREDICTIONS OUTSIDE THE UNITED STATES.
#
# Everything from r76 to r119 is US stocks. This is the core of the paper (r116) and the model's predictions (r117) on
# stocks listed outside the US, on a universe chosen by a rule fixed before any return was looked at
# (code/panels/download_intl_universe.py): the primary ordinary share of each company on an exchange of its own
# country, linked to I/B/E/S and checked by SEDOL, at least 12 timed announcement dates before 2016 and 6 after (so
# firms that report twice a year qualify), at least 100 million US dollars of market value at the end of 2015, at
# least 1,500 daily returns in 2005 to 2015 and 500 in 2016 to 2024, at most 15% zero returns, and every country with
# at least 100 such firms. As in r116: everything is estimated on data to the end of 2015 and scored from 2016 to
# 2024; no flexible model is fitted.
#   C0  GARCH(1,1)-t per firm
#   C1  the calendar GARCH-t of r78: the two flagged days out of the likelihood and the recursion; two multipliers
#   C2  C1 with the firm's own announcement variance (r85: the last eight announcements, at least three)
# The multipliers and the announcement-variance numbers are chosen per country on its pre-2016 rows by the rules of
# r82 and r85 (a country is here what the US universe is in r116). Pooled numbers score every country's forecasts
# together, each made with its own country's numbers.
# Two rules for the flagged days, both reported:
#   timed    I/B/E/S stamps are US Eastern time; each is converted to the exchange's local time. The reaction day is
#            the local date if the announcement is before the local close, else the next trading day; the second
#            flagged day is the day after. C2 puts the firm's announcement variance on the reaction day.
#   window   no use of the time of day: the announcement's date as recorded (the next trading day if the market was
#            closed) and the trading day after it. In local time the first reaction falls on one of the two for an
#            announcement at any hour in any time zone. C2 puts a firm-level announcement variance on each of the two
#            days, each from the firm's own history on that day of the window.
# The two-clock model (r117), per country and rule: kappa_0 and kappa_1 are the pre-2016 ratios of the squared
# masked-standardized return on the two flagged days to its ordinary level. From them, with nothing fitted after 2015:
#   (A) the standard VaR's breach probability on each flagged day, F_{nu_0}(q_a(nu) sigma_t / (sqrt(kappa) s_t));
#   (B) its breach probability in days 2 to 10 after, F_{nu_0}(q_a(nu) sigma_t / s_t);
#   (C) the degrees of freedom a Student-t fit converges to under the scale mixture.
# The masked likelihood and recursion are r78's; the recursion is computed here in closed form between flagged days
# (the same numbers to 1e-9, checked at start-up against r78's loop) because there are several thousand firms.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: the US universe (r116, r117: GARCH-t breached on
# 22.3% and 17.0% of reaction days at 2.5% and 1%; C1 gains 7.3% and 12.1%; C2 adds 0.7 points; the degrees of freedom
# rise by 0.95; kappa 9.4 and 1.9). Of this universe: the selection counts, the share of records with a time and the
# distribution of the time of day by country (which showed that the stamps are Eastern time). No return, variance or
# breach rate of any firm in it has been looked at. From the literature: announcement-day volatility is lower outside
# the US and differs by country (DeFond, Hung and Trezevant 2007); in China, Korea and Taiwan much of the news is
# out before the report (preliminary figures, monthly sales) and daily price limits cap the move.
#  I1. Pooled, timed rule: GARCH-t's 2.5% VaR is breached on 8% to 16% of reaction days and its 1% VaR on 5% to 12%.
#      Pooled kappa_0 before 2016 is between 3 and 6.
#  I2. In at least three quarters of the countries the 2.5% breach rate on reaction days is at least 6%, and C1 gains
#      over GARCH-t with a DM statistic above 2. Each of Australia, the United Kingdom and Japan has a higher
#      reaction-day breach rate than each of China, Korea and Taiwan (whichever of the six are in the universe).
#  I3. Pooled, timed rule: C1 gains 1.5% to 4% over GARCH-t at 2.5% and 2.5% to 7% at 1%, DM above 5 at both levels.
#      (Smaller than the US both because the day's variance ratio is smaller and because firms report less often.)
#  I4. The firm's own announcement variance (C2 over C1) adds 0.05 to 0.4 points of GARCH-t's loss at 2.5%, DM above 2.
#  I5. Leaving the two days out raises the fitted degrees of freedom for at least 70% of firms, by a median of 0.3 to
#      0.8, pooled.
#  I6. The two-clock model, timed rule. (A) The predicted reaction-day breach rate at 2.5% is within 3 points of the
#      realized one pooled and within 4 points in at least three quarters of the countries, and across countries the
#      predicted and realized rates have a rank correlation of at least 0.7. (B) Pooled, days 2 to 10 after: the
#      prediction is within 0.4 points of the realized rate. (C) Pooled, the predicted median degrees of freedom of the
#      standard fit are within 0.4 of the fitted median and the predicted fall within 0.3 of the realized fall.
#  I7. The window rule. C1's pooled gain at 2.5% is at least 60% of its gain under the timed rule, and still has a DM
#      above 5. The timed rule's gain is the larger of the two in at least three quarters of the countries, and the
#      timed kappa_0 is above both of the window's kappas in at least three quarters (the time stamps carry
#      information).
#  I8. Backtests, pooled, 2.5%: the test of the date terms rejects GARCH-t for 40% to 70% of firms and unconditional
#      coverage for 15% to 30%; C2 is rejected by the date test for at most 20%.
# How to read it. If I1, I3 and I6 hold, the failure and the model that explains it are not a US fact: the size
# differs by country and the model says by how much from two numbers per country. If the pooled reaction-day breach
# rate is under 5% (twice nominal), the result is a US one and the paper must say so.
# Usage: python tools/r120_international.py     (needs data/panels/intl_universe/ from code/panels/download_intl_universe.py)
#        R120_ONLY=AUS,GBR limits the countries; R120_MAXN=50 the firms per country; R120_WORKERS (default 5).
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, pickle, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from scipy.signal import lfilter
from scipy.special import gammaln
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "tools")); ARGV = sys.argv; sys.argv = [ARGV[0], "universe"]
import r78_calendar_garch as R78   # the loop form of the masked recursion, for the start-up check
sys.argv = ARGV; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r120"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", "intl_universe", f); SPLIT = np.datetime64("2016-01-01"); AL = (0.025, 0.01); RULES = ("timed", "window"); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); Fs = lambda x, v: stats.t.cdf(x * np.sqrt(v / (v - 2)), v); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); xlogy = lambda x, y: np.where(x > 0, x * np.log(np.maximum(y, 1e-300)), 0.0)
CG = np.round(np.arange(1.0, 6.001, 0.1), 2); TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2); MODELS = ("GARCH-t", "calendar GARCH-t (C1)", "with the firm's announcement variance (C2)")
def filt(th, y, m, mi, s20):   # r78's masked recursion: s_{t+1} = om + al u_t + be s_t, u_t = s_t on a flagged day, else the squared shock
    mu, om, al, be = th[0], th[1], th[2], th[3]; n = len(y); x = om + al * np.where(m, 0.0, (y - mu) ** 2); b = np.empty(n); b[0] = s20; b[1:] = lfilter([1.0], [1.0, -be], x, zi=[be * s20])[0][:-1]
    if not len(mi): return b
    bm = b[mi].tolist(); gp = (np.diff(mi) - 1).tolist(); c = 0.0; im = [al * bm[0]]
    for k in range(1, len(bm)): c = (be * c + im[-1]) * be ** gp[k - 1]; im.append(al * (bm[k] + c))   # what the flagged days add: al s_t one day later, decaying at rate be
    imp = np.zeros(n); imp[mi] = im; b[1:] += lfilter([1.0], [1.0, -be], imp)[:-1]; return b
def nll(th, y, m, mi, s20, keep):   # r78's likelihood
    mu, om, al, be, nu = th
    if om <= 1e-10 or al < 0 or be < 0 or al + be >= 0.9999 or nu <= 2.05 or nu > 200: return 1e12
    s2 = filt(th, y, m, mi, s20)[keep]; e = (y - mu)[keep]
    return -float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2) * s2) - (nu + 1) / 2 * np.log1p(e * e / ((nu - 2) * s2))))
def uc(h, a): n, x = len(h), float(h.sum()); p = x / n; return float(-2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p)))
def date_only(h, X):   # Wald test of the two date coefficients, the breach rate free (r111)
    p = float(h.mean())
    if p <= 0 or p >= 1: return np.nan
    try: Ci = np.linalg.inv(X.T @ X); b = Ci @ (X.T @ h); return float(b[1:] @ np.linalg.solve(Ci[1:, 1:], b[1:]) / (p * (1 - p)))
    except np.linalg.LinAlgError: return np.nan

def work(job):
    key, y, dates, dl, late, de = job
    try:
        n = len(y); ne = int((dates < SPLIT).sum())
        if (de < SPLIT).sum() < 12 or (de >= SPLIT).sum() < 6: return key, "fewer than 12 announcements before 2016 or 6 after"
        k0 = int(np.argmax(dates >= min(de.min(), dl.min())))
        if ne - k0 < 750: return key, "fewer than 750 days before 2016 with a calendar"
        pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; mu, nu, al, be = float(pr["mu"]), float(pr["nu"]), float(pr["alpha[1]"]), float(pr["beta[1]"]); sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
        i = np.arange(k0 + 126, n); j = i - k0; te = i >= ne; f32 = lambda x: np.asarray(x, dtype=np.float32); z = (y[i] - mu) / sig[i]; out = dict(d=dates[i].astype("datetime64[D]").astype(np.int32), y=f32(y[i]), sig=f32(sig[i]), te=te, mu=mu, nu=nu); start = None
        ext = {q: (z <= np.quantile(z, q)) | (z >= np.quantile(z, 1 - q)) for q in (0.01, 0.001)}; pe = np.searchsorted(dates, de); pe = pe[(pe >= 2) & (pe + 3 < n) & (pe >= k0 + 126)]
        for rule, d0, lt in (("timed", dl, late), ("window", de, np.zeros(len(de), bool))):
            p = np.searchsorted(dates, d0); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == d0[inr]; p = p + (lt & same); p = p[p < n]
            r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0
            yy = y[k0:]; mk = (r0 | r1)[k0:]; ye, me = yy[:ne - k0], mk[:ne - k0]; keep = ~me; mie = np.flatnonzero(me); v = float(np.var(ye[keep])); best = None   # the masked fit of r78
            for x0 in [[mu, None, al, be, nu], [float(np.mean(ye[keep])), None, 0.08, 0.87, 6.0]] + ([list(start)] if start is not None else []):   # r78's two starts; the second rule also starts from the first rule's fit
                x0 = list(x0); x0[1] = max(v * (1 - x0[2] - x0[3]), v * 0.01) if x0[1] is None else x0[1]; r = optimize.minimize(nll, x0, args=(ye, me, mie, v, keep), method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-6})
                if best is None or r.fun < best.fun: best = r
            th = best.x; start = th; ms = np.sqrt(filt(th, yy, mk, np.flatnonzero(mk), v)); mm, mn = float(th[0]), float(th[4]); typ = np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8); o = dict(typ=typ, ms=f32(ms[j]), mm=mm, mn=mn, sb=float(np.mean(ms[j][(typ == 2) & ~te] ** 2)))
            for k in (0, 1):   # the firm's history on day k of the two: the last eight, at least three (r85)
                e2 = np.where(typ == k, (y[i] - mm) ** 2, np.nan); s2 = np.where(typ == k, ms[j] ** 2, np.nan); rr = np.flatnonzero(typ == k); H = np.full(len(i), np.nan)
                if len(rr) > 3: H[rr] = (pd.Series(e2[rr]).shift(1).rolling(8, min_periods=3).mean() - pd.Series(s2[rr]).shift(1).rolling(8, min_periods=3).mean()).clip(lower=0).values
                o["H%d" % k] = f32(H)
            last = pd.Series(np.where(typ == 0, np.arange(len(i)), np.nan)).ffill().values; o["since"] = np.where(np.isfinite(last), np.arange(len(i)) - np.nan_to_num(last), 99).clip(max=99).astype(np.int8)
            o["tails"] = {q: (int(e.sum()), int((e & (typ == 0)).sum()), int((e & (typ <= 1)).sum())) for q, e in ext.items()}
            if rule == "timed":   # where the reaction lands around the recorded (Eastern) date: squared masked-standardized returns by offset
                zm2 = ((y - mm) ** 2)[k0:] / ms ** 2; o["ev"] = np.array([[float(zm2[pe - k0 + k].sum()) for k in range(-2, 4)], [float(len(pe))] * 6])
            out[rule] = o
        return key, out
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]

# FOLLOW-UPS, WRITTEN AFTER THE RESULTS WERE SEEN (2026-12-01; no predictions). Two things in the first run need a look.
#  (i)  A few firms have daily returns of several hundred or several thousand percent in the file (38 returns beyond
#       +150% or -85%, most after 2018, in firms whose price fell to pennies; the largest is +8,528%). The rule's
#       filter removes only moves reversed the next day. They change no breach rate, but one such return on an
#       ordinary day swamps a country's test-period variance ratio (France's came out at 0.25) and dilutes its gain
#       in percent. R120_VARIANTS=1 rescores everything without the firms that have any daily return beyond 100% in
#       absolute value (results file no_extreme.json); the first run stays the reported one.
#  (ii) The reaction day's variance ratio is far higher in the test period than before 2016 in several countries
#       (Japan 4.5 and 10.1), which is why (A) under-predicts. Either announcements came to matter more, or the
#       recorded dates were worse in the early years. R120_FOLLOWUP=1 computes, from raw returns and with no model, the
#       excess variance around the recorded date by sub-period: over the recorded date and the next trading day, and
#       over the six days from two before to three after. If the dates were merely off by a day or two early on, the
#       wide window's excess is steady while the narrow one's rises; if announcements matter more, both rise.
#  (iii) What (ii) showed: in 2005 to 2010 the recorded dates carry almost no excess variance in Japan and Korea in
#       either window (0.4 and -0.2 of a day's variance, against 3.0 and 0.9 in 2011 to 2015 and 8.0 and 1.3 after),
#       and less than in 2011 to 2015 in every country. 2011 is also the year from which nearly every record has a
#       time. The early dates are not the announcement dates, so every number chosen "before 2016" was chosen on a
#       sample half of which has the wrong days flagged. R120_VARIANTS=1 also rescores with the multipliers, the
#       announcement-variance numbers and the kappas chosen on 2011 to 2015 only (results file from_2011.json; the
#       fits and the firm's own history are unchanged). This is a design chosen after the results were seen.
PER = (("2005-2010", "2005-01-01", "2011-01-01"), ("2011-2015", "2011-01-01", "2016-01-01"), ("2016-2019", "2016-01-01", "2020-01-01"), ("2020-2024", "2020-01-01", "2025-01-01"))
def fwork(job):
    key, y, dates, dl, late, de = job; n = len(y); pe = np.searchsorted(dates, de); pe = pe[(pe >= 2) & (pe + 3 < n)]; near = np.zeros(n, bool); r2 = y * y; out = {}
    for k in range(-2, 4): near[pe + k] = True
    for lab, a, b in PER:
        m = (dates >= np.datetime64(a)) & (dates < np.datetime64(b)); q = pe[m[pe]]
        if len(q) < 4 or (m & ~near).sum() < 250: continue
        o = float(r2[m & ~near].mean())
        if o <= 0: continue
        out[lab] = (float(np.mean(r2[q] + r2[q + 1]) / o - 2), float(np.mean(sum(r2[q + k] for k in range(-2, 4))) / o - 6))
    return key, out, float(np.max(np.abs(y)))

def nw(s):   # Diebold-Mariano statistic of a per-date series, Newey-West with 10 lags
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
ZG = np.concatenate([-np.exp(np.linspace(math.log(60.0), math.log(1e-4), 1500)), [0.0], np.exp(np.linspace(math.log(1e-4), math.log(60.0), 1500))]); WQ = np.gradient(ZG); GRID = np.concatenate([np.arange(2.6, 8.01, 0.2), np.arange(8.5, 20.01, 0.5), [25, 30, 40, 60, 100, 200]])
def pseudo_nu(v0, k0, k1, pi0, pi1):   # (C): the degrees of freedom a Student-t fit converges to under the scale mixture (r117)
    fs = lambda x, v: stats.t.pdf(x * math.sqrt(v / (v - 2)), v) * math.sqrt(v / (v - 2)); mix = (1 - pi0 - pi1) * fs(ZG, v0) + pi0 * fs(ZG / math.sqrt(k0), v0) / math.sqrt(k0) + pi1 * fs(ZG / math.sqrt(k1), v0) / math.sqrt(k1)
    obj = lambda p: -float(np.sum(WQ * mix * (np.log(np.maximum(fs(ZG / math.exp(p[1]), 2.05 + math.exp(p[0])), 1e-300)) - p[1])))
    return 2.05 + math.exp(optimize.minimize(obj, [math.log(max(v0 - 2.05, 0.5)), 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 400}).x[0])

def pieces(Rr, rule, drop=(), pre_from=None):   # one country, one rule: its numbers chosen before 2016, and every sum the report needs (so that countries can be pooled)
    names = [k for k in Rr if k not in drop]; cat = lambda c: np.concatenate([Rr[k][rule][c] if c in Rr[k][rule] else Rr[k][c] for k in names]); rep = lambda c: np.concatenate([np.full(len(Rr[k]["y"]), Rr[k][rule][c] if c in Rr[k][rule] else Rr[k][c]) for k in names])
    y, sig, ms, H0, H1 = (cat(c).astype(float) for c in ("y", "sig", "ms", "H0", "H1")); typ, te, dd, since = cat("typ"), cat("te"), cat("d"), cat("since"); mu, nu, mm, mn, sb = (rep(c) for c in ("mu", "nu", "mm", "mn", "sb")); nid = np.concatenate([np.full(len(Rr[k]["y"]), i_) for i_, k in enumerate(names)]); pre = ~te if pre_from is None else ~te & (dd >= pre_from); b25 = tq(0.025, mn)
    cfit = lambda f: float(CG[int(np.argmin([pin(y[f], mm[f] + c * ms[f] * b25[f], 0.025).sum() for c in CG]))]) if f.sum() else 1.0; c0 = cfit(pre & (typ == 0)); c1 = cfit(pre & (typ == 1))
    def jfit(k, H):   # the firm's announcement variance on day k (r85's rule, as r116)
        fe = pre & (typ == k) & np.isfinite(H); le = lambda sd: pin(y[fe], mm[fe] + sd * b25[fe], 0.025).sum(); s2e, sbe, He = ms[fe] ** 2, sb[fe], H[fe]; th1 = float(TG[int(np.argmin([le(np.sqrt(s2e + t_ * sbe)) for t_ in TG]))]); bestv = (1e30, None)
        for t_ in TG:
            for w_ in WG:
                l_ = le(np.sqrt(s2e + (1 - w_) * t_ * sbe + w_ * He))
                if l_ < bestv[0]: bestv = (l_, (float(t_), float(w_)))
        th2, w2 = bestv[1]; return np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * np.nan_to_num(H), th1 * sb), {"theta_no_history": th1, "theta": th2, "w": w2}
    J0, pj0 = jfit(0, H0); sd1 = np.where(typ == 0, c0 * ms, np.where(typ == 1, c1 * ms, ms)); par = {"c0": c0, "c1": c1, "day 0": pj0}
    if rule == "timed": sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J0), sd1)
    else: J1, pj1 = jfit(1, H1); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J0), np.where(typ == 1, np.sqrt(ms ** 2 + J1), ms)); par["day 1"] = pj1
    zm2 = ((y - mm) / ms) ** 2; ZS = {(lab, k): (float(zm2[m_ & (typ == k)].sum()), int((m_ & (typ == k)).sum())) for lab, m_ in (("pre", pre), ("test", te)) for k in (0, 1, 2)}; base = ZS[("pre", 2)][0] / ZS[("pre", 2)][1]; k0 = ZS[("pre", 0)][0] / max(ZS[("pre", 0)][1], 1) / base; k1 = ZS[("pre", 1)][0] / max(ZS[("pre", 1)][1], 1) / base
    pi0 = float((typ[te] == 0).mean()); pi1 = float((typ[te] == 1).mean()); pg = np.array([pseudo_nu(v, max(k0, 1e-3), max(k1, 1e-3), pi0, pi1) for v in GRID]); first = np.r_[0, np.flatnonzero(np.diff(nid)) + 1]; nun, mnn = nu[first], mn[first]; pred_nu = np.interp(np.clip(mnn, GRID[0], GRID[-1]), GRID, pg)
    P = {"names": len(names), "rows": int(len(y)), "test_rows": int(te.sum()), "par": par, "kappa_pre": (k0, k1), "pi": (pi0, pi1), "ZS": ZS, "nu": nun, "mn": mnn, "pred_nu": pred_nu, "tails": {q: np.sum([Rr[k][rule]["tails"][q] for k in names], axis=0) for q in (0.01, 0.001)}, "all_days": int(len(y)), "flag_days": (int((typ == 0).sum()), int((typ <= 1).sum()))}
    if rule == "timed": P["ev"] = np.sum([Rr[k][rule]["ev"] for k in names], axis=0)
    idx = np.split(np.arange(len(y)), first[1:]); idx = [ii[te[ii]] for ii in idx]; R0, R1, OD = te & (typ == 0), te & (typ == 1), te & (typ == 2); aft = OD & (since >= 2) & (since <= 10); far = OD & (since > 10); cells = (te, R0, R1, OD)
    for a in AL:
        V = {MODELS[0]: mu + sig * tq(a, nu), MODELS[1]: mm + sd1 * tq(a, mn), MODELS[2]: mm + sd2 * tq(a, mn)}; L = {k: pin(y, v, a) for k, v in V.items()}; hit = {k: (y <= v).astype(float) for k, v in V.items()}; q = V[MODELS[0]]; x = (q - mm) / ms; h0 = hit[MODELS[0]]
        pA = Fs(x / math.sqrt(max(k0, 1e-3)), mn); pA1 = Fs(x / math.sqrt(max(k1, 1e-3)), mn); pO = Fs(x, mn); pAf = Fs((q - mm) / np.sqrt(ms ** 2 + J0), mn); sm = lambda p_, m_: (float(p_[m_].sum()), float(h0[m_].sum()), int(m_.sum()))
        bd = pd.DataFrame({"d": dd[te], "d01": (L[MODELS[0]] - L[MODELS[1]])[te], "d12": (L[MODELS[1]] - L[MODELS[2]])[te], "n": 1.0}).groupby("d").sum(); pv = {k: {"UC": [], "date": []} for k in MODELS}
        for k in MODELS:
            for ii in idx:
                if len(ii) < 500: continue
                h = hit[k][ii]; r0_ = (typ[ii] == 0).astype(float); r1_ = (typ[ii] == 1).astype(float); pv[k]["UC"].append(float(stats.chi2.sf(uc(h, a), 1)))
                if r0_.sum() >= 8:
                    st_ = date_only(h, np.column_stack([np.ones(len(h)), r0_, r1_]))
                    if np.isfinite(st_): pv[k]["date"].append(float(stats.chi2.sf(st_, 2)))
        xs = pd.DataFrame({"n": nid[R0], "h": h0[R0], "p": pAf[R0]}).groupby("n").agg(h=("h", "mean"), p=("p", "mean"), k=("h", "size")); xs = xs[xs.k >= 12]
        P[a] = {"hit": {k: [float(hit[k][m_].sum()) for m_ in cells] for k in MODELS}, "n": [int(m_.sum()) for m_ in cells], "loss": {k: float(L[k][te].sum()) for k in MODELS}, "bydate": bd, "tc": {"A": sm(pA, R0), "A1": sm(pA1, R1), "aft": sm(pO, aft), "far": sm(pO, far), "Af": sm(pAf, R0)}, "pv": pv, "xs": xs[["h", "p"]].values}
    return P

def pool(Ps):   # add the countries' sums
    add2 = lambda a_, b_: tuple(x_ + y_ for x_, y_ in zip(a_, b_)); P = {"names": sum(p["names"] for p in Ps), "rows": sum(p["rows"] for p in Ps), "test_rows": sum(p["test_rows"] for p in Ps), "par": None, "pi": None, "nu": np.concatenate([p["nu"] for p in Ps]), "mn": np.concatenate([p["mn"] for p in Ps]), "pred_nu": np.concatenate([p["pred_nu"] for p in Ps]),
         "tails": {q: np.sum([p["tails"][q] for p in Ps], axis=0) for q in (0.01, 0.001)}, "all_days": sum(p["all_days"] for p in Ps), "flag_days": tuple(np.sum([p["flag_days"] for p in Ps], axis=0)), "ZS": {k: tuple(np.sum([p["ZS"][k] for p in Ps], axis=0)) for k in Ps[0]["ZS"]}}
    base = P["ZS"][("pre", 2)][0] / P["ZS"][("pre", 2)][1]; P["kappa_pre"] = tuple(P["ZS"][("pre", k)][0] / max(P["ZS"][("pre", k)][1], 1) / base for k in (0, 1))
    if "ev" in Ps[0]: P["ev"] = np.sum([p["ev"] for p in Ps], axis=0)
    for a in AL:
        bd = Ps[0][a]["bydate"]
        for p in Ps[1:]: bd = bd.add(p[a]["bydate"], fill_value=0.0)
        P[a] = {"hit": {k: list(np.sum([p[a]["hit"][k] for p in Ps], axis=0)) for k in MODELS}, "n": list(np.sum([p[a]["n"] for p in Ps], axis=0)), "loss": {k: sum(p[a]["loss"][k] for p in Ps) for k in MODELS}, "bydate": bd, "tc": {k: tuple(np.sum([p[a]["tc"][k] for p in Ps], axis=0)) for k in Ps[0][a]["tc"]},
                "pv": {k: {t_: sum((p[a]["pv"][k][t_] for p in Ps), []) for t_ in ("UC", "date")} for k in MODELS}, "xs": np.concatenate([p[a]["xs"] for p in Ps])}
    return P

def final(P):   # the numbers of the report from the sums
    r2 = lambda x: round(float(x), 2); ZS = P["ZS"]; kt = [ZS[("test", k)][0] / max(ZS[("test", k)][1], 1) / (ZS[("test", 2)][0] / ZS[("test", 2)][1]) for k in (0, 1)]
    O = {"names": P["names"], "test_rows": P["test_rows"], "share_of_days_flagged_pct": {"day 0": r2(100 * P["flag_days"][0] / P["all_days"]), "both days": r2(100 * P["flag_days"][1] / P["all_days"])}, "parameters_pre_2016": P["par"], "kappa_pre_2016": {"day 0": r2(P["kappa_pre"][0]), "day 1": r2(P["kappa_pre"][1])}, "kappa_test_period": {"day 0": r2(kt[0]), "day 1": r2(kt[1])},
         "degrees_of_freedom": {"all days, median": r2(np.median(P["nu"])), "two days left out, median": r2(np.median(P["mn"])), "median_rise": r2(np.median(P["mn"] - P["nu"])), "share_of_firms_with_a_rise": round(float((P["mn"] > P["nu"]).mean()), 3), "two_clock_predicted_for_the_standard_fit, median": r2(np.median(P["pred_nu"])), "two_clock_predicted_fall, median": r2(np.median(P["mn"] - P["pred_nu"])), "rank_correlation_of_predicted_and_realized_fall": round(float(stats.spearmanr(P["mn"] - P["pred_nu"], P["mn"] - P["nu"])[0]), 3)},
         "share_of_extreme_days_by_standardized_return_that_are_flagged_pct": {str(q): {"day 0": r2(100 * v[1] / max(v[0], 1)), "either day": r2(100 * v[2] / max(v[0], 1))} for q, v in P["tails"].items()}}
    if "ev" in P: O["variance_ratio_by_trading_day_from_the_recorded_date_minus2_to_plus3"] = [r2(v) for v in (P["ev"][0] / np.maximum(P["ev"][1], 1)) / (ZS[("pre", 2)][0] + ZS[("test", 2)][0]) * (ZS[("pre", 2)][1] + ZS[("test", 2)][1])]
    for a in AL:
        p = P[a]; n = p["n"]; L = p["loss"]; bd = p["bydate"]; lab = ("all days", "day 0", "day 1", "other days"); tc = p["tc"]; pc = lambda t_: {"predicted_pct": r2(100 * t_[0] / max(t_[2], 1)), "realized_pct": r2(100 * t_[1] / max(t_[2], 1))}; xs = p["xs"]
        O[str(a)] = {"breach_pct": {k: {lab[i_]: r2(100 * p["hit"][k][i_] / max(n[i_], 1)) for i_ in range(4)} for k in MODELS},
                     "C1_over_garch_t": {"gain_pct": r2(100 * (L[MODELS[0]] - L[MODELS[1]]) / L[MODELS[0]]), "DM": nw((bd.d01 / bd.n).values)}, "C2_over_C1": {"points_of_garch_t_loss": r2(100 * (L[MODELS[1]] - L[MODELS[2]]) / L[MODELS[0]]), "DM": nw((bd.d12 / bd.n).values)}, "C2_over_garch_t_gain_pct": r2(100 * (L[MODELS[0]] - L[MODELS[2]]) / L[MODELS[0]]),
                     "two_clock": {"A day 0": pc(tc["A"]), "A day 0, firm-level variance": pc(tc["Af"]), "A day 1": pc(tc["A1"]), "B days 2 to 10 after": pc(tc["aft"]), "B later ordinary days": pc(tc["far"]), "cross_section_of_day_0_breach_rates": {"firms": int(len(xs)), "rank_correlation": round(float(stats.spearmanr(xs[:, 1], xs[:, 0])[0]), 3) if len(xs) > 10 else None}},
                     "tests_share_of_firms_rejected_at_5pct": {k: {"UC": round(float(np.mean(np.array(p["pv"][k]["UC"]) < 0.05)), 3) if len(p["pv"][k]["UC"]) else None, "date terms only": round(float(np.mean(np.array(p["pv"][k]["date"]) < 0.05)), 3) if len(p["pv"][k]["date"]) else None, "firms_tested": [len(p["pv"][k]["UC"]), len(p["pv"][k]["date"])]} for k in MODELS}}
    return O

if __name__ == "__main__":
    rng = np.random.default_rng(0); yc = rng.standard_t(5, 3000); mc = np.zeros(3000, bool); mc[rng.choice(3000, 90, replace=False)] = True; mc[np.flatnonzero(mc)[:40] + 1] = True; thc = [0.02, 0.05, 0.09, 0.88, 6.0]; assert np.max(np.abs(filt(thc, yc, mc, np.flatnonzero(mc), 1.3) - R78.filt(thc, yc, mc, 1.3))) < 1e-9; assert abs(nll(thc, yc, mc, np.flatnonzero(mc), 1.3, ~mc) - R78.nll(thc, yc, mc, 1.3, ~mc)) < 1e-7   # the closed form is r78's recursion
    F = pd.read_pickle(DP("firms.pkl")); AN = pd.read_pickle(DP("announcements.pkl")); D = pd.read_pickle(DP("daily.pkl")).sort_values(["gvkey", "date"]).reset_index(drop=True); gv = D.gvkey.values; cut = np.r_[0, np.flatnonzero(np.diff(gv)) + 1, len(gv)]; pos = {int(gv[cut[i_]]): (cut[i_], cut[i_ + 1]) for i_ in range(len(cut) - 1)}; yv = D.ret.values.astype(float); dv = D.date.values.astype("datetime64[ns]"); del D
    ag = {int(k): (g_.date_local.values.astype("datetime64[ns]"), (g_.hour_local.values >= g_.close_hour.values), np.sort(g_.date_et.values.astype("datetime64[ns]"))) for k, g_ in AN.groupby("gvkey")}; order = [c for c in F.country.value_counts().index if not os.environ.get("R120_ONLY") or c in os.environ["R120_ONLY"].split(",")]; MAXN = int(os.environ.get("R120_MAXN", "1000000")); TAG = os.environ.get("R120_TAG", "universe"); PP = {}; WHY = {}
    lg("%d firms in %d countries: %s" % (len(F), F.country.nunique(), F.country.value_counts().to_dict()))
    VAR = {TAG: dict(drop=(), pre_from=None)}
    if os.environ.get("R120_VARIANTS"): big = {k for k, (a_, b_) in pos.items() if np.max(np.abs(yv[a_:b_])) > 100.0}; VAR = {"no_extreme": dict(drop=big, pre_from=None), "from_2011": dict(drop=(), pre_from=int(np.datetime64("2011-01-01").astype("datetime64[D]").astype(np.int32)))}; lg("follow-ups (i) and (iii): %d firms with a daily return beyond 100%%" % len(big))
    if os.environ.get("R120_FOLLOWUP"):
        with Pool(int(os.environ.get("R120_WORKERS", "5"))) as pl: res = pl.map(fwork, [(int(k), yv[pos[int(k)][0]:pos[int(k)][1]], dv[pos[int(k)][0]:pos[int(k)][1]]) + ag[int(k)] for k in F.gvkey.values if int(k) in pos and int(k) in ag], chunksize=50)
        cty = dict(zip(F.gvkey.astype(int), F.country)); FO = {"what": "excess variance around the recorded announcement date by sub-period, raw returns, no model: the sum over the window's days of (squared return / the firm's mean squared return on days away from announcements) less the number of days; median over firms, and the mean over firms without a daily return beyond 100%", "written": "after the results were seen"}
        for c in order + ["pooled"]:
            FO[c] = {}
            for lab, _, _ in PER:
                v = np.array([o[lab] for k, o, mx in res if lab in o and (c == "pooled" or cty[k] == c)]); w = np.array([o[lab] for k, o, mx in res if lab in o and mx <= 100.0 and (c == "pooled" or cty[k] == c)])
                if len(v) >= 20: FO[c][lab] = {"firms": int(len(v)), "recorded date and next day, median": round(float(np.median(v[:, 0])), 2), "two days before to three after, median": round(float(np.median(v[:, 1])), 2), "recorded date and next day, mean": round(float(w[:, 0].mean()), 2), "two days before to three after, mean": round(float(w[:, 1].mean()), 2)}
            print(c, {lab: (v_["recorded date and next day, median"], v_["two days before to three after, median"], v_["recorded date and next day, mean"], v_["two days before to three after, mean"]) for lab, v_ in FO[c].items()}, flush=True)
        json.dump(FO, open(os.path.join(OUTD, "followup_by_period.json"), "w"), indent=1); sys.exit(0)
    PV = {t_: {} for t_ in VAR}
    for c in order:
        cache = {t_: DP("r120_%s_%s.pkl" % (t_, c)) for t_ in VAR}   # per-country sums, so that an interrupted run resumes
        if all(os.path.exists(x) for x in cache.values()) and not os.environ.get("R120_REDO"):
            for t_ in VAR: PV[t_][c], WHY[c] = pickle.load(open(cache[t_], "rb"))
            lg("%s: read from the stored sums" % c); continue
        jobs = [(int(k), yv[pos[int(k)][0]:pos[int(k)][1]], dv[pos[int(k)][0]:pos[int(k)][1]]) + ag[int(k)] for k in F.gvkey[F.country == c].values[:MAXN] if int(k) in pos and int(k) in ag]
        with Pool(int(os.environ.get("R120_WORKERS", "5"))) as pl: res = pl.map(work, jobs, chunksize=4)
        Rr = {k: v for k, v in res if isinstance(v, dict)}; WHY[c] = pd.Series([v for k, v in res if not isinstance(v, dict)]).value_counts().to_dict(); del res
        if len(Rr) < 20: lg("%s: %d firms fitted, left out of the report (%s)" % (c, len(Rr), WHY[c])); continue
        for t_, kw in VAR.items():
            PV[t_][c] = {rule: pieces(Rr, rule, **kw) for rule in RULES}; pickle.dump((PV[t_][c], WHY[c]), open(cache[t_], "wb")); f_ = final(PV[t_][c]["timed"]); lg("%s, %s: %d firms (left out: %s); timed: kappa %s, GARCH-t breach %s, C1 %s, C2 over C1 %s" % (c, t_, f_["names"], WHY[c], f_["kappa_pre_2016"], f_["0.025"]["breach_pct"][MODELS[0]], f_["0.025"]["C1_over_garch_t"], f_["0.025"]["C2_over_C1"]))
        del Rr
    for TAG, PP in PV.items():
        OUT = {"universe": "stocks listed outside the US, one rule (see code/panels/download_intl_universe.py); estimated to 2015, scored 2016-2024", "predictions_written_before_run": "see the script header (I1-I8)", "variant": {"universe": "the run the predictions were written for", "no_extreme": "follow-up, written after results were seen: firms with a daily return beyond 100% left out", "from_2011": "follow-up, written after results were seen: multipliers, announcement-variance numbers and kappas chosen on 2011-2015 only"}.get(TAG, TAG), "countries": list(PP), "left_out": WHY}
        for rule in RULES: OUT[rule] = {c: final(PP[c][rule]) for c in PP}; OUT[rule]["pooled"] = final(pool([PP[c][rule] for c in PP]))
        cs = list(PP); A_ = [(OUT["timed"][c]["0.025"]["two_clock"]["A day 0"]["predicted_pct"], OUT["timed"][c]["0.025"]["two_clock"]["A day 0"]["realized_pct"]) for c in cs]; OUT["across_countries_timed_2.5pct"] = {"rank_correlation_of_predicted_and_realized_reaction_day_breach": round(float(stats.spearmanr([a_[0] for a_ in A_], [a_[1] for a_ in A_])[0]), 3) if len(cs) > 2 else None, "countries_within_4_points": int(sum(abs(a_[0] - a_[1]) <= 4 for a_ in A_)), "countries": len(cs)}
        json.dump(OUT, open(os.path.join(OUTD, TAG + ".json"), "w"), indent=1); print("\n%-7s %6s | %-6s | breach d0 2.5%% 1%% | C1 gain (DM) 2.5%%, 1%% | C2-C1 pts (DM) | df rise | kappa | two-clock A pred/real, B pred/real, df pred/fit" % ("", "firms", "rule"))
        for c in cs + ["pooled"]:
            for rule in RULES:
                o = OUT[rule][c]; a, b = o["0.025"], o["0.01"]; print("%-7s %6d | %-6s | %5.1f %5.1f | %5.2f (%5.1f) %5.2f (%5.1f) | %5.2f (%4.1f) | %5.2f | %5.2f %5.2f | %5.1f/%5.1f  %4.2f/%4.2f  %4.2f/%4.2f" % (c, o["names"], rule, a["breach_pct"][MODELS[0]]["day 0"], b["breach_pct"][MODELS[0]]["day 0"], a["C1_over_garch_t"]["gain_pct"], a["C1_over_garch_t"]["DM"], b["C1_over_garch_t"]["gain_pct"], b["C1_over_garch_t"]["DM"], a["C2_over_C1"]["points_of_garch_t_loss"], a["C2_over_C1"]["DM"],
                      o["degrees_of_freedom"]["median_rise"], o["kappa_pre_2016"]["day 0"], o["kappa_pre_2016"]["day 1"], a["two_clock"]["A day 0"]["predicted_pct"], a["two_clock"]["A day 0"]["realized_pct"], a["two_clock"]["B days 2 to 10 after"]["predicted_pct"], a["two_clock"]["B days 2 to 10 after"]["realized_pct"], o["degrees_of_freedom"]["two_clock_predicted_for_the_standard_fit, median"], o["degrees_of_freedom"]["all days, median"]))
        lg("wrote %s" % os.path.join("results", "paper", "diagnostics", "r120", TAG + ".json"))
