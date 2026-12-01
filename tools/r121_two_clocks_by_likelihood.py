# r121_two_clocks_by_likelihood.py -- THE TWO-CLOCK MODEL AS A MODEL: BOTH CLOCKS ESTIMATED BY LIKELIHOOD, AND THE
# RESTRICTION THAT DEFINES IT TESTED AGAINST THE ANNOUNCEMENT FILTER OF THE EARLIER LITERATURE.
#
# r117 states the two-clock model and tests what it implies. Two things in it were still rules and not estimates. The
# ordinary clock drops a scheduled day's return from the variance recursion by construction, and nobody has asked the
# data whether it should. The event clock (the firm's announcement variance) is "the last eight announcements, weighted
# with a multiple of the usual variance", two numbers chosen on a grid by quantile loss. This run estimates both.
# Universe and rows: r116's 1,830 US common stocks; everything estimated on rows before 2016, scored 2016 to 2024.
#
# PART 1. The ordinary clock, nested in an announcement filter. Li and Engle (1998) scale the variance on announcement
# days and let announcement-day news have its own effect on later variance; Deng (2008) puts announcement dummies in a
# GARCH for stocks. Neither paper's exact specification was available when this was written, so this is our form in
# their spirit, per stock, by maximum likelihood with Student-t innovations:
#     r_t = mu + sqrt(s_t h_t) eps_t,   s_t = 1 + d0 [reaction day] + d1 [day after],
#     h_{t+1} = omega + alpha u_t + beta h_t,
#     u_t = e_t^2 / s_t on an ordinary day,   u_t = (1 - lambda) h_t + lambda e_t^2 / s_t on the two scheduled days.
#   lambda = 1 is the announcement filter: the scheduled day's return, once divided by its larger scale, is news like
#   any other. lambda = 0 is the two-clock model: the scheduled day's return says nothing about ordinary variance.
#   Each stock is fitted three times (lambda = 0, lambda = 1, lambda free in [0, 1]).
# PART 2. The event clock as a recursion from one announcement of the firm to the next, with n counting the firm's
# announcements, J the announcement variance, sbar the firm's average ordinary variance before 2016:
#     J_{n+1} = (1 - a - b) theta sbar + a (e_n^2 - h_n) + b J_n,   floored at zero,   J_1 = theta sbar,
#   reaction-day return Student-t with variance h_n + J_n. Three numbers (theta, a, b) for the universe, by maximum
#   likelihood on reaction days before 2016, with each stock's ordinary clock from r116's fit.
# Scored for every form: quantile loss at 2.5% and 1% against GARCH-t (Diebold-Mariano on per-date losses, Newey-West
# 10 lags), breach rates on reaction days, and the average log predictive density in the test period.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: r116 and r117 (C1 gains 7.31% and 12.10%, C2 a
# further 0.69 and 0.80 points; grid-chosen numbers 5.5, 5.0, 0.6; the reaction day's variance was 9.4 times ordinary
# before 2016 and 12.8 times after; the day after 1.86; the standard model's variance is 60% too high in days 2 to 10).
# Not known: any likelihood estimate of lambda, d0, d1, theta, a or b, and any log predictive density.
# (After these predictions were written and before the full run, a 24-stock test of the code was seen; nothing was
# changed in the predictions or the design.)
#  L1. The data do not ask for the scheduled day's return in the ordinary clock. The median lambda over stocks is
#      between 0.1 and 0.6; lambda = 0 is rejected at 5% for at most 30% of stocks (likelihood ratio on pre-2016 rows,
#      boundary critical value 2.71), and for no more stocks than lambda = 1 is.
#  L2. Out of sample the restriction costs nothing: the lambda = 0 form is within 0.15 points of GARCH-t's 2.5% loss
#      of the free-lambda form, and is not behind the lambda = 1 form.
#  L3. A firm's own fixed multiplier, estimated on about forty announcements, does not beat two multipliers for the
#      whole universe: the per-stock lambda = 0 form is within 0.4 points of C1 at 2.5%, either way. Both are behind C2.
#  L4. The event clock is persistent from one announcement to the next: a + b is between 0.85 and 0.99, a between 0.03
#      and 0.20, theta between 5 and 10.
#  L5. The estimated recursion and the eight-announcement rule are the same forecast for practical purposes: within
#      0.15 points of GARCH-t's loss of each other at 2.5% and within 0.3 at 1%.
#  L6. In average log predictive density over 2016 to 2024 the two-clock model with the estimated event clock is the
#      highest of the forms here, above GARCH-t by 0.008 to 0.020 per day with a Diebold-Mariano statistic above 8,
#      and above the lambda = 1 announcement filter.
# How to read it. If L1 and L2 hold, leaving scheduled days out of the ordinary clock is a restriction the data accept
# and not a device. If L4 and L5 hold, the event clock is a recursion with estimated parameters and the earlier rule
# was an approximation to it. If lambda is near one for most stocks, the model is misnamed: there is one clock with a
# seasonal, which is the earlier literature's model, and the paper must say so.
# Usage: python tools/r121_two_clocks_by_likelihood.py     (needs data/panels/crsp_universe/r116rows.npz and gcc; falls back to a slow loop without gcc)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from scipy.special import gammaln
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r121"); os.makedirs(OUTD, exist_ok=True); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
ldens = lambda e, v, nu: gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2) * v) - (nu + 1) / 2 * np.log1p(e * e / ((nu - 2) * v))   # log density of a Student-t with variance v
CSRC = "void lefilt(const double* u, const signed char* sc, int n, double om, double al, double be, double lam, double h0, double* h){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double x = sc[t] ? (1.0 - lam) * c + lam * u[t] : u[t]; c = om + al * x + be * c; } }\n"
def _lib():
    try:
        so = os.path.join(tempfile.gettempdir(), "r121_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
        if not os.path.exists(so):
            src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
        L = ctypes.CDLL(so); L.lefilt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_void_p]; L.lefilt.restype = None; return L
    except Exception: return None
LIB = _lib()
def lefilt(u, sc, om, al, be, lam, h0):
    n = len(u); h = np.empty(n)
    if LIB is not None: LIB.lefilt(u.ctypes.data, sc.ctypes.data, n, om, al, be, lam, h0, h.ctypes.data); return h
    c = h0
    for t in range(n): h[t] = c; x = (1.0 - lam) * c + lam * u[t] if sc[t] else u[t]; c = om + al * x + be * c
    return h
def work(job):
    key, y, typ, te = job
    try:
        ne = int((~te).sum()); a0 = (typ == 0).astype(float); a1 = (typ == 1).astype(float); sc = np.ascontiguousarray((typ != 2).astype(np.int8)); v0 = float(np.var(y[:ne][typ[:ne] == 2])); out = {}; par = {}
        def parts(th, lam):
            mu, om, al, be, nu, d0, d1 = th[:7]; s = 1.0 + d0 * a0 + d1 * a1; e = y - mu; return e, s, lefilt(np.ascontiguousarray(e * e / s), sc, om, al, be, lam, v0)
        def nll(th, lam):
            mu, om, al, be, nu, d0, d1 = th[:7]; lam = th[7] if lam is None else lam
            if om <= 1e-10 or al < 0 or be < 0 or al + be >= 0.9999 or nu <= 2.05 or nu > 200 or d0 <= -0.9 or d1 <= -0.9 or d0 > 80 or d1 > 80 or lam < 0 or lam > 1: return 1e12
            e, s, h = parts(th, lam); return -float(np.sum(ldens(e[:ne], (s * h)[:ne], nu)))
        def fit(lam, starts):
            best = None
            for x0 in starts:
                r = optimize.minimize(nll, x0, args=(lam,), method="Nelder-Mead", options={"maxiter": 6000, "maxfev": 6000, "xatol": 1e-5, "fatol": 1e-7})
                if best is None or r.fun < best.fun: best = r
            return best
        m = float(np.mean(y[:ne])); base = [[m, v0 * 0.03, 0.07, 0.90, 6.0, 6.0, 0.8], [m, v0 * 0.10, 0.10, 0.80, 5.0, 3.0, 0.3]]; f0 = fit(0.0, base); f1 = fit(1.0, base); ff = fit(None, [list(f0.x) + [0.05], list(f1.x) + [0.95], base[0] + [0.5]])
        for lab, f_, lam in (("lam0", f0, 0.0), ("lam1", f1, 1.0), ("free", ff, None)):
            lam_ = float(f_.x[7]) if lam is None else lam; e, s, h = parts(f_.x, lam_); out[lab] = np.sqrt(s * h).astype(np.float32); par[lab] = dict(mu=float(f_.x[0]), alpha=float(f_.x[2]), beta=float(f_.x[3]), nu=float(f_.x[4]), d0=float(f_.x[5]), d1=float(f_.x[6]), lam=lam_, ll=-float(f_.fun))
        return key, out, par
    except Exception as e:
        return key, "failed: %s" % str(e)[:100], None

if __name__ == "__main__":
    Z = np.load(os.path.join(ROOT, "data", "panels", "crsp_universe", "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, ms, H, mu, nu, mm, mn, sb = (Z[k].astype(float) for k in ("y", "sig", "ms", "H", "mu", "nu", "mm", "mn", "sb")); N = int(nid.max()) + 1; pre = ~te; o = typ == 2
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = [(i, y[s:e].copy(), typ[s:e].copy(), te[s:e].copy()) for i, (s, e) in enumerate(zip(st, en))][:int(os.environ.get("R121_MAXN", "1000000"))]; lg("%d stocks; compiled filter: %s" % (len(jobs), LIB is not None))
    with Pool(int(os.environ.get("R121_WORKERS", "6"))) as pool: res = pool.map(work, jobs, chunksize=4)
    bad = [k for k, o_, p_ in res if not isinstance(o_, dict)]; assert not bad or os.environ.get("R121_MAXN"), "failed fits: %s" % bad[:5]; nj = len(jobs); m_all = nid < nj
    if nj < N: nid, dd, typ, te, y, sig, ms, H, mu, nu, mm, mn, sb, pre, o = (x[m_all] for x in (nid, dd, typ, te, y, sig, ms, H, mu, nu, mm, mn, sb, pre, o))
    P = {lab: pd.DataFrame([p_[lab] for k, o_, p_ in res]) for lab in ("lam0", "lam1", "free")}; cat = lambda lab: np.concatenate([o_[lab] for k, o_, p_ in res]).astype(float); rp = lambda lab, c: P[lab][c].values[nid]; lg("part 1 fitted")
    # ---- the forecasts of r116 on the same rows (C1, C2), with r116's numbers
    p116 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r116", "universe.json")))["parameters_pre_2016"]; sd1 = np.where(typ == 0, p116["c0"] * ms, np.where(typ == 1, p116["c1"] * ms, ms)); J8 = np.where(np.isfinite(H), (1 - p116["w"]) * p116["theta"] * sb + p116["w"] * np.nan_to_num(H), p116["theta_no_history"] * sb); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J8), sd1)
    # ---- part 2: the event clock by likelihood (firms by announcements, padded)
    rr = np.flatnonzero(typ == 0); ev = pd.Series(rr).groupby(nid[rr]).cumcount().values; M = int(ev.max()) + 1; nf = len(np.unique(nid)); mat = lambda v, fill=0.0: (lambda A: (A.__setitem__((nid[rr], ev), v), A)[1])(np.full((nf, M), fill)); E2 = mat((y[rr] - mm[rr]) ** 2); S2 = mat(ms[rr] ** 2, 1.0); NU = mat(mn[rr], 5.0); OK = mat(np.ones(len(rr)), 0.0) > 0; PRE = mat(pre[rr].astype(float)) > 0; SB = pd.Series(sb).groupby(nid).first().values
    def jpath(th, a, b):
        Jm = np.empty((nf, M)); j = th * SB
        for n in range(M): Jm[:, n] = j; j = np.where(OK[:, n], np.maximum((1 - a - b) * th * SB + a * (E2[:, n] - S2[:, n]) + b * j, 0.0), j)
        return Jm
    def enll(p):
        th, a, b = p
        if th <= 0 or a < 0 or b < 0 or a + b >= 0.999: return 1e12
        return -float(ldens(np.sqrt(E2[PRE]), S2[PRE] + jpath(th, a, b)[PRE], NU[PRE]).sum())
    eb = None
    for x0 in ([6.0, 0.10, 0.80], [8.0, 0.05, 0.90], [5.0, 0.20, 0.50]):
        r = optimize.minimize(enll, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
        if eb is None or r.fun < eb.fun: eb = r
    th_, a_, b_ = (float(v) for v in eb.x); JE = np.zeros(len(y)); JE[rr] = jpath(th_, a_, b_)[nid[rr], ev]; sdE = np.where(typ == 0, np.sqrt(ms ** 2 + JE), sd1); ll8 = float(ldens(np.sqrt(E2[PRE]), S2[PRE] + mat(J8[rr])[PRE], NU[PRE]).sum()); lg("event clock: theta %.2f, a %.3f, b %.3f; pre-2016 log-likelihood on reaction days %.0f against %.0f for the eight-announcement rule" % (th_, a_, b_, -eb.fun, ll8))
    F = {"GARCH-t": (mu, sig, nu), "announcement filter, lambda = 1 (per stock)": (rp("lam1", "mu"), cat("lam1"), rp("lam1", "nu")), "announcement filter, lambda free (per stock)": (rp("free", "mu"), cat("free"), rp("free", "nu")), "two clocks, lambda = 0, the stock's own fixed multipliers": (rp("lam0", "mu"), cat("lam0"), rp("lam0", "nu")),
         "two clocks, two multipliers for the universe (C1)": (mm, sd1, mn), "two clocks, eight-announcement rule (C2)": (mm, sd2, mn), "two clocks, estimated event clock": (mm, sdE, mn)}; K = list(F)
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    lr0 = 2 * (P["free"].ll - P["lam0"].ll).values; lr1 = 2 * (P["free"].ll - P["lam1"].ll).values; lam = P["free"].lam.values
    OUT = {"universe": "r116's US common stocks; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (L1-L6)", "names": int(nf), "test_rows": int(te.sum()),
           "part_1_lambda": {"median": round(float(np.median(lam)), 3), "quartiles": [round(float(np.quantile(lam, q)), 3) for q in (0.25, 0.75)], "share_below_0.05": round(float((lam < 0.05).mean()), 3), "share_above_0.95": round(float((lam > 0.95).mean()), 3), "share_of_stocks_rejecting_lambda_0_at_5pct": round(float((lr0 > 2.71).mean()), 3), "share_of_stocks_rejecting_lambda_1_at_5pct": round(float((lr1 > 2.71).mean()), 3), "sum_of_log_likelihoods_pre_2016": {lab: round(float(P[lab].ll.sum()), 0) for lab in P},
                             "median_parameters": {lab: {c: round(float(P[lab][c].median()), 3) for c in ("alpha", "beta", "nu", "d0", "d1")} for lab in P}},
           "part_2_event_clock": {"theta": round(th_, 2), "a": round(a_, 3), "b": round(b_, 3), "persistence_per_announcement": round(a_ + b_, 3), "half_life_in_announcements": round(math.log(0.5) / math.log(a_ + b_), 1) if 0 < a_ + b_ < 1 else None, "pre_2016_log_likelihood_reaction_days": {"estimated recursion": round(-float(eb.fun), 0), "eight-announcement rule": round(ll8, 0), "reaction_days": int(PRE.sum())}}}
    LS = {k: ldens(y - c, s ** 2, v) for k, (c, s, v) in F.items()}; OUT["log_predictive_density_2016_2024"] = {k: {"mean": round(float(LS[k][te].mean()), 4), "over_garch_t": round(float((LS[k] - LS[K[0]])[te].mean()), 4), "DM": dm(LS[k] - LS[K[0]], te), "on reaction days": round(float(LS[k][te & (typ == 0)].mean()), 3), "on other days": round(float(LS[k][te & o].mean()), 4)} for k in K}
    OUT["log_predictive_density_2016_2024"]["estimated event clock over lambda = 1 filter"] = {"difference": round(float((LS[K[6]] - LS[K[1]])[te].mean()), 4), "DM": dm(LS[K[6]] - LS[K[1]], te)}; OUT["log_predictive_density_2016_2024"]["highest"] = max(K, key=lambda k: LS[k][te].mean())
    for a in AL:
        V = {k: c + s * tq(a, v) for k, (c, s, v) in F.items()}; L = {k: pin(y, v, a) for k, v in V.items()}; ref = L[K[0]]; pts = lambda k, r_: {"points_of_garch_t_loss": round(100 * float((L[r_] - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(L[r_] - L[k], te)}
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": round(100 * float((ref - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "breach_pct": {k: {"all days": round(100 * float((y <= v)[te].mean()), 2), "reaction days": round(100 * float((y <= v)[te & (typ == 0)].mean()), 2), "day after": round(100 * float((y <= v)[te & (typ == 1)].mean()), 2), "other days": round(100 * float((y <= v)[te & o].mean()), 2)} for k, v in V.items()},
                       "pairs": {"lambda = 0 over lambda free": pts(K[3], K[2]), "lambda = 0 over lambda = 1": pts(K[3], K[1]), "the stock's own fixed multipliers over C1": pts(K[3], K[4]), "C2 over the stock's own fixed multipliers": pts(K[5], K[3]), "estimated event clock over the eight-announcement rule": pts(K[6], K[5]), "estimated event clock over C1": pts(K[6], K[4])}}
        lg("%s%%: gains %s | pairs %s | reaction-day breach %s" % (100 * a, {k: (v["gain"], v["DM"]) for k, v in OUT[str(a)]["gain_over_garch_t_pct"].items()}, OUT[str(a)]["pairs"], {k: v["reaction days"] for k, v in OUT[str(a)]["breach_pct"].items()}))
    if not os.environ.get("R121_MAXN"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    lg("lambda %s | event clock %s | log density %s" % (OUT["part_1_lambda"], OUT["part_2_event_clock"], OUT["log_predictive_density_2016_2024"]))
