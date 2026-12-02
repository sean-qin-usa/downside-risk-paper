# r118_realized_measures.py -- DO MODELS BUILT ON INTRADAY DATA ALREADY CARRY THE DATE?
#
# Every model in this note so far uses daily returns. The standard input of the volatility literature since Andersen
# and Bollerslev (1998) is a realized measure built from intraday prices, and the natural objection to the core result
# is that a model with such a measure sees the announcement in the data and does not need a calendar. This run puts
# two published realized-measure models on the broad universe of r116 (one rule, 2006 to 2024 here because the intraday
# file starts in 2006; estimated to the end of 2015, scored 2016 to 2024), each without and with the date.
#   Realized GARCH (Hansen, Huang and Shek 2012, log-linear form, one lag, Student-t returns), from its equations:
#       r_t = mu + sqrt(h_t) z_t,   log h_t = omega + beta log h_{t-1} + gamma log x_{t-1},
#       log x_t = xi + phi log h_t + tau1 z_t + tau2 (z_t^2 - 1) + u_t,   u_t normal;
#     joint likelihood of returns and measure per stock, the measurement equation concentrated out by least squares.
#   HAR (Corsi 2009) on the log measure (yesterday, the last 5 days, the last 22 days), per stock by least squares;
#     the return is the forecast scale times a Student-t whose scale and degrees of freedom are fitted per stock.
# The realized measure x_t (argument): "range", the Parkinson variance from the high and low trade price of the trading
#   session (WRDS Intraday Indicators); "quote1s", the variance of one-second quote-midpoint returns from the same file
#   (a look at the data before this header was written showed it is several times too large outside the most liquid
#   stocks, which is quote noise; kept as a second measure because the measurement equation allows a biased measure);
#   "rv5", five-minute realized variance from the trade files (code/panels/download_taq_rv5.py), when that pull is done.
# Each model in four forms, the date entering exactly as it does for GARCH-t in r116:
#   as published;  with two multipliers (reaction day, day after; universe-wide, chosen on pre-2016 rows);
#   on two clocks (the two days leave the likelihood and their returns and measures do not drive the recursion: it runs
#   on ordinary days only and the state is carried to the two days) with the two multipliers;
#   on two clocks with the firm's own announcement variance on the reaction day (r85's rule, two numbers, pre-2016).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: r116 (GARCH-t breached on 22.3% and 17.0% of
# reaction days; C1 gains 7.3% and 12.1%); from the data check of the intraday file, the mean squared return is 7.2
# times larger on reaction days than on other days and the trading-session part 4.1 times, the day after 1.6 times;
# coverage of the file (about 1,700 stocks with a measure on at least 97% of days). No model has been fitted to it.
# (After these predictions were written and before the full run, a 40-stock test of the code was seen; nothing was
# changed in the predictions or the design.)
#  M1. A realized measure does not see an announcement that has not happened. Realized GARCH as published is breached
#      on 20% to 27% of reaction days at 2.5% and 15% to 22% at 1%, not more than 2 points below GARCH-t at either.
#  M2. The measure helps on ordinary days: Realized GARCH gains 1.5% to 5% over GARCH-t on days outside the two-day
#      window at 2.5%, Diebold-Mariano above 3, and is ahead at 1% as well.
#  M3. The date adds to Realized GARCH what it adds to GARCH-t: the two-clock form with multipliers gains 5.5% to 9.5%
#      over the published form at 2.5% and 9% to 15% at 1%.
#  M4. Two clocks beat two multipliers for Realized GARCH (DM above 2 at 2.5%): the announcement day's measure, which
#      is several times normal, is carried into the following days by a recursion whose persistence is near one, so the
#      published form is breached on at most 1.9% of days 2 to 10 after a reaction day. (The least certain of these:
#      the measure after an announcement is also real information about the next days.)
#  M5. The two inputs add up. Realized GARCH on two clocks with the firm's announcement variance is the lowest-loss
#      model at both levels, ahead of C2 by 1% to 5% at 2.5% (DM above 3), and its gain over GARCH-t is within 1.5
#      points of the sum of the published form's gain and C2's gain.
#  M6. Of that combined gain, the date alone (C2 over GARCH-t) is at least 60% at 2.5% and at least 70% at 1%.
#  M7. HAR behaves the same way: breached on 20% to 27% of reaction days at 2.5% as published, and its two-clock form
#      with multipliers gains 5.5% to 9.5% over it.
#  M8. The two-clock model of r117 predicts the published forms' failure with one number measured before 2016 (the
#      ratio of reaction-day to ordinary-day variance on the two-clock scale): predicted breach on reaction days within
#      2 points of realized at 2.5% and within 3 points at 1%, for Realized GARCH and for HAR.
# FOR THE FIVE-MINUTE MEASURE (written 2026-12-02, before any model was fitted to it and after the runs on the range
# and on the one-second quote measure were seen: Realized GARCH on the range breached on 20.9% of reaction days, the
# date added 6.9 points to it, it gained 0.6% over GARCH-t as published and 3.7% once every model's level was
# corrected, and with both inputs it was 1.1 points behind C2 uncorrected and 1.9 points ahead corrected). M1 to M8
# stand as written above and are graded again for this measure. What is expected to differ, and what would count
# against the reading of the range run:
#  V1. Realized GARCH on five-minute realized variance, as published, is breached on 19% to 24% of reaction days at
#      2.5% and 14% to 19% at 1%. A rate under 15% at 2.5% would mean a better measure does carry the date.
#  V2. The date adds 6 to 8 points of GARCH-t's loss to it at 2.5% and 10 to 13 at 1%.
#  V3. The five-minute measure is the better measure: as published the model gains 0% to 4% over GARCH-t at 2.5%
#      (above the range's 0.6%), and with the level correction of the follow-up 4% to 8% over the corrected GARCH-t
#      (above the range's 3.7%).
#  V4. With both inputs and the level correction it is ahead of C2 by 2 to 6 points (Diebold-Mariano above 3); without
#      the correction the sign is not predicted.
#  V5. The date is still the larger part: C2's gain over GARCH-t is at least 55% of the gain of Realized GARCH with
#      both inputs at 2.5%, corrected.
# How to read it. If M1 and M3 hold, intraday data do not substitute for the date and the paper's claim covers the
# realized-measure literature as well as daily-return models. If Realized GARCH as published is breached on fewer than
# half as many reaction days as GARCH-t, the claim is confined to daily-return models and the paper must say so.
# Usage: python tools/r118_realized_measures.py range | quote1s | rv5 [follow]     (follow: the level-corrected follow-up on the saved rows; needs data/panels/crsp_universe/r116rows.npz and taq_iid.pkl or taq_rv5.pkl)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize, signal
from scipy.special import gammaln
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); MEAS = sys.argv[1] if len(sys.argv) > 1 else "range"; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r118"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); Fs = lambda x, v: stats.t.cdf(x * np.sqrt(v / (v - 2)), v); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); WARM = 22
def tll(e, lh, nu): return float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2)) - 0.5 * lh - (nu + 1) / 2 * np.log1p(e * e / ((nu - 2) * np.exp(lh)))))
def rg_fit(y, lx, ne):   # Realized GARCH-t on the first ne observations; returns parameters and log h for every observation plus the next one
    ye = y[:ne]; mh = math.log(float(np.var(ye))); mx = float(np.mean(lx[:ne])); lag = np.concatenate([[mx], lx[:-1]]); one = np.ones(ne)
    def path(om, be, ga, m=None): return signal.lfilter([1.0], [1.0, -be], om + ga * (lag if m is None else lag[:m]), zi=[be * mh])[0]
    def meas(mu, lh): z = (ye - mu) / np.exp(lh / 2); X = np.column_stack([one, lh, z, z * z - 1]); c = np.linalg.lstsq(X, lx[:ne], rcond=None)[0]; return c, float(np.mean((lx[:ne] - X @ c) ** 2))
    def nll(th):
        mu, om, be, ga, nu = th
        if be < 0 or be > 0.999 or ga < 0 or ga > 3 or nu <= 2.05 or nu > 200: return 1e12
        lh = path(om, be, ga, ne)
        if not np.all(np.isfinite(lh)) or np.abs(lh).max() > 40: return 1e12
        s2u = meas(mu, lh)[1]
        return -(tll(ye - mu, lh, nu) - 0.5 * ne * (math.log(2 * math.pi * max(s2u, 1e-12)) + 1))
    best = None
    for be, ga in ((0.6, 0.35), (0.8, 0.15), (0.4, 0.5)):
        r = optimize.minimize(nll, [float(np.mean(ye)), (1 - be) * mh - ga * mx, be, ga, 6.0], method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-6})
        if best is None or r.fun < best.fun: best = r
    mu, om, be, ga, nu = best.x; lh = path(om, be, ga); c, s2u = meas(mu, lh[:ne])
    return dict(mu=float(mu), nu=float(nu), beta=float(be), gamma=float(ga), phi=float(c[1]), pers=float(be + c[1] * ga)), np.append(lh, om + be * lh[-1] + ga * lx[-1])
def har_fit(y, lx, ne):   # HAR on the log measure, then a Student-t for the return over the forecast scale
    n = len(lx); cs = np.concatenate([[0.0], np.cumsum(lx)]); t = np.arange(WARM, n + 1); X = np.column_stack([np.ones(len(t)), lx[t - 1], (cs[t] - cs[t - 5]) / 5.0, (cs[t] - cs[t - 22]) / 22.0]); m = t < ne; b = np.linalg.lstsq(X[m], lx[t[m]], rcond=None)[0]; f = np.empty(n + 1); f[WARM:] = X @ b; f[:WARM] = f[WARM]
    mu = float(np.mean(y[:ne])); e = y[WARM:ne] - mu; lf = f[WARM:ne]
    def nll(th): return 1e12 if th[1] <= 2.05 or th[1] > 200 else -tll(e, lf + th[0], th[1])
    r = optimize.minimize(nll, [math.log(float(np.var(e))) - float(np.mean(lf)), 6.0], method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-6})
    return dict(mu=mu, nu=float(r.x[1]), b_day=float(b[1]), b_week=float(b[2]), b_month=float(b[3])), f + r.x[0]
def work(job):
    key, y, lx, typ, te = job
    try:
        n = len(y); ne = int((~te).sum()); o = typ == 2; idx = np.flatnonzero(o); nec = int((o & ~te).sum()); j = np.cumsum(o) - o; out = {}; par = {}
        for lab, fit in (("rg", rg_fit), ("har", har_fit)):
            p, lh = fit(y, lx, ne); pm, lhm = fit(y[idx], lx[idx], nec); out[lab] = np.exp(lh[:n] / 2).astype(np.float32); out[lab + "m"] = np.exp(lhm[j] / 2).astype(np.float32); par[lab] = p; par[lab + "m"] = pm
        return key, out, par
    except Exception as e:
        return key, "failed: %s" % str(e)[:100], None

def follow():
    # FOLLOW-UP, WRITTEN AFTER THE RUN WAS SEEN (2026-12-01; no predictions). With the range as the measure the two
    # realized models are breached on 1.6% of ordinary days in 2016 to 2024 at a nominal 2.5% (GARCH-t: 2.1%): their
    # VaR is too wide, and M2 fails. Parameters are fixed at the end of 2015 for every model, and a realized model has
    # one thing a GARCH has not, a mapping from the measure to the variance of the close-to-close return, which can
    # drift. To separate that drift from what the measure knows, every model here (GARCH-t and the calendar forms
    # included) gets the same correction, which uses only the past: its scale is multiplied by the square root of the
    # stock's mean squared standardized return over its last 250 ordinary days, relative to the same mean over its
    # ordinary days before 2016 (so a model whose level has not moved is left alone). Reported: whether the level
    # moved, and all the comparisons of the main run again. (A first version divided by one and not by the pre-2016
    # mean, which tightens every model fitted on all days by its own 10% and is not neutral; it was replaced.)
    Zr = np.load(os.path.join(UD, "r118rows_%s.npz" % MEAS)); nid, y, typ, te, use, since = Zr["permno"], Zr["y"].astype(float), Zr["typ"], Zr["te"], Zr["use"], Zr["since"]; dd = Zr["d"]; o = typ == 2; tst = te & use; K = [k[5:] for k in Zr.files if k.startswith("cen__")]; F = {}
    for k in K:
        cen, sd, nu = (Zr[p_ + k].astype(float) for p_ in ("cen__", "sd__", "nu__")); z2 = pd.Series(np.where(o & use, ((y - cen) / sd) ** 2, np.nan)); io = np.flatnonzero(o & use); r = z2.iloc[io].groupby(nid[io]).transform(lambda v: v.shift(1).rolling(250, min_periods=125).mean()); pm = pd.Series(np.where(o & use & ~te, z2.values, np.nan)).groupby(nid).transform("mean").values; f = pd.Series(np.nan, index=np.arange(len(y))); f.iloc[io] = r.values; f = (f.groupby(nid).ffill() / pm).fillna(1.0).values; F[k] = (cen, sd, nu, np.sqrt(f))
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    C2N = "with the firm's announcement variance (C2)"; RGB = "Realized GARCH, two clocks, announcement variance"; HB = "HAR, two clocks, announcement variance"
    OUT = {"note": "written after the main run was seen; every model's scale times the root of its trailing 250-ordinary-day mean squared standardized return over its pre-2016 mean", "mean_correction_factor_2016_2024": {k: round(float(F[k][3][tst].mean()), 3) for k in K}, "mean_squared_standardized_return_on_ordinary_days": {k: {"before 2016": round(float((((y - F[k][0]) / F[k][1]) ** 2)[~te & use & o].mean()), 3), "2016-2024": round(float((((y - F[k][0]) / F[k][1]) ** 2)[tst & o].mean()), 3)} for k in ("GARCH-t", "Realized GARCH", "HAR")}}
    for a in AL:
        V = {k: c + s * f * tq(a, nu) for k, (c, s, nu, f) in F.items()}; L = {k: pin(y, v, a) for k, v in V.items()}; ref = L["GARCH-t"]; raw = pin(y, F["GARCH-t"][0] + F["GARCH-t"][1] * tq(a, F["GARCH-t"][2]), a); pr = lambda k, r_, m=tst: {"points_of_garch_t_loss": round(100 * float((L[r_] - L[k])[m].sum() / ref[tst].sum()), 2), "DM": dm(L[r_] - L[k], m)}
        OUT[str(a)] = {"corrected_garch_t_over_uncorrected_pct": round(100 * float((raw - ref)[tst].sum() / raw[tst].sum()), 2), "breach_pct": {k: {"all days": round(100 * float((y <= v)[tst].mean()), 2), "reaction days": round(100 * float((y <= v)[tst & (typ == 0)].mean()), 2), "days outside the two-day window": round(100 * float((y <= v)[tst & o].mean()), 2)} for k, v in V.items()},
                       "gain_over_corrected_garch_t_pct": {k: {"all days": round(100 * float((ref - L[k])[tst].sum() / ref[tst].sum()), 2), "DM": dm(ref - L[k], tst), "days outside the two-day window": round(100 * float((ref - L[k])[tst & o].sum() / ref[tst & o].sum()), 2), "DM outside": dm(ref - L[k], tst & o)} for k in K if k != "GARCH-t"},
                       "pairs": {"Realized GARCH with both over C2": pr(RGB, C2N), "HAR with both over C2": pr(HB, C2N), "the date added to Realized GARCH": pr(RGB, "Realized GARCH"), "the date added to HAR": pr(HB, "HAR"), "the date added to GARCH-t": pr(C2N, "GARCH-t")}, "lowest_loss_model": min(L, key=lambda k: L[k][tst].sum())}
        lg("follow-up %s%%: %s" % (100 * a, OUT[str(a)]))
    json.dump(OUT, open(os.path.join(OUTD, MEAS + "_level_corrected.json"), "w"), indent=1); lg("follow-up: %s | %s" % (OUT["mean_correction_factor_2016_2024"], OUT["mean_squared_standardized_return_on_ordinary_days"]))

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "follow": follow(); sys.exit()
    Z = np.load(os.path.join(UD, "r116rows.npz")); names = Z["names"]; R = pd.DataFrame({"permno": names[Z["nid"]], "date": Z["d"].astype("datetime64[D]").astype("datetime64[ns]"), **{c: Z[c] for c in ("y", "typ", "te", "sig", "mu", "nu", "ms", "mm", "mn")}}); R = R[R.date >= "2006-01-03"]
    if MEAS == "rv5": T = pd.read_pickle(os.path.join(UD, "taq_rv5.pkl")); T["x"] = np.where(T.nb >= 20, 1e4 * T.rv5, np.nan)
    else:
        T = pd.read_pickle(os.path.join(UD, "taq_iid.pkl"))
        if MEAS == "range": hl = T.price_high_m / T.price_low_m; T["x"] = np.where((T.price_low_m > 0) & (hl >= 1) & (hl < 2), 1e4 * np.log(hl) ** 2 / (4 * math.log(2)), np.nan)
        else: T["x"] = 1e4 * 23400 * T.ivol_q
    R = R.merge(T[["permno", "date", "x"]], on=["permno", "date"], how="left").sort_values(["permno", "date"]).reset_index(drop=True); del T; g = R.groupby("permno")["x"]; R.loc[~(R.x > 0), "x"] = np.nan; med = g.transform("median"); R.loc[R.x > 100 * med, "x"] = np.nan   # a measure 100 times the stock's median is a bad print
    R["x"] = np.maximum(R.x, R.groupby("permno")["x"].transform(lambda s: s.quantile(0.01))); cov = R.groupby("permno")["x"].apply(lambda s: s.notna().mean()); nrow = R.groupby("permno")["te"].agg(lambda s: int((~s).sum())); keepn = cov.index[(cov >= 0.97) & (nrow.reindex(cov.index) >= 1000)]
    R = R[R.permno.isin(keepn)].reset_index(drop=True); R["raw_ok"] = R.x.notna(); R["lx"] = np.log(R.x); R["lx"] = R.groupby("permno")["lx"].transform(lambda s: s.ffill().bfill()); lg("measure %s: %d of %d stocks have it on at least 97%% of days and 1,000 days before 2016; %d rows" % (MEAS, len(keepn), len(cov), len(R)))
    jobs = [(int(k), g_["y"].values.astype(float), g_["lx"].values.astype(float), g_["typ"].values, g_["te"].values) for k, g_ in R.groupby("permno")]; jobs = jobs[:int(os.environ.get("R118_MAXN", "1000000"))]
    with Pool(int(os.environ.get("R118_WORKERS", "5"))) as pool: res = pool.map(work, jobs, chunksize=4)
    okk = [k for k, o_, p_ in res if isinstance(o_, dict)]; bad = [o_ for k, o_, p_ in res if not isinstance(o_, dict)]; RES = {k: (o_, p_) for k, o_, p_ in res if isinstance(o_, dict)}; R = R[R.permno.isin(okk)].reset_index(drop=True); lg("%d stocks fitted, %d failed %s" % (len(okk), len(bad), bad[:3]))
    y, typ, te = R.y.values.astype(float), R.typ.values, R.te.values; nid = R.permno.values; dd = R.date.values; pos = R.groupby("permno").cumcount().values; use = pos >= WARM; pre = ~te & use; tst = te & use; rep = lambda f: np.concatenate([np.full(len(RES[k][0]["rg"]), f(RES[k][1])) for k in okk]); cat = lambda c: np.concatenate([RES[k][0][c] for k in okk]).astype(float)
    last = pd.Series(np.where(typ == 0, pos, -1)).groupby(nid).cummax().values; since = np.where(last >= 0, pos - last, 9999)
    # centre, scale and degrees of freedom of each base forecast; "m" marks the two-clock fit
    B = {"GARCH-t": (R.mu.values.astype(float), R.sig.values.astype(float), R.nu.values.astype(float)), "GARCH-t m": (R.mm.values.astype(float), R.ms.values.astype(float), R.mn.values.astype(float))}
    for lab, nm in (("rg", "Realized GARCH"), ("har", "HAR")): B[nm] = (rep(lambda p: p[lab]["mu"]), cat(lab), rep(lambda p: p[lab]["nu"])); B[nm + " m"] = (rep(lambda p: p[lab + "m"]["mu"]), cat(lab + "m"), rep(lambda p: p[lab + "m"]["nu"]))
    CG = np.round(np.arange(1.0, 6.001, 0.1), 2); TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2); PAR = {}
    def mult(cen, s, nu):   # two universe-wide multipliers on pre-2016 rows (r82)
        b = tq(0.025, nu); cf = lambda f: float(CG[int(np.argmin([pin(y[f], cen[f] + c * s[f] * b[f], 0.025).sum() for c in CG]))]); c0 = cf(pre & (typ == 0)); c1 = cf(pre & (typ == 1)); return np.where(typ == 0, c0 * s, np.where(typ == 1, c1 * s, s)), (c0, c1)
    def annvar(cen, s, nu, sd1):   # the firm's announcement variance on the reaction day (r85): last eight, at least three, two numbers pre-2016
        b = tq(0.025, nu); rr = np.flatnonzero((typ == 0) & use); df = pd.DataFrame({"n": nid[rr], "e2": (y[rr] - cen[rr]) ** 2, "s2": s[rr] ** 2}); gg = df.groupby("n"); H = np.full(len(y), np.nan); H[rr] = (gg["e2"].transform(lambda v: v.shift(1).rolling(8, min_periods=3).mean()) - gg["s2"].transform(lambda v: v.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0).values
        sb = pd.Series(np.where((typ == 2) & pre, s ** 2, np.nan)).groupby(nid).transform("mean").values; fe = pre & (typ == 0) & np.isfinite(H); le = lambda sd: pin(y[fe], cen[fe] + sd * b[fe], 0.025).sum(); s2e, sbe, He = s[fe] ** 2, sb[fe], H[fe]; th1 = float(TG[int(np.argmin([le(np.sqrt(s2e + t_ * sbe)) for t_ in TG]))]); bv = (1e30, None)
        for t_ in TG:
            for w_ in WG:
                l_ = le(np.sqrt(s2e + (1 - w_) * t_ * sbe + w_ * He))
                if l_ < bv[0]: bv = (l_, (float(t_), float(w_)))
        th2, w2 = bv[1]; J = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * np.nan_to_num(H), th1 * sb); return np.where(typ == 0, np.sqrt(s ** 2 + J), sd1), (th1, th2, w2)
    F = {}   # name -> (centre, scale by day, degrees of freedom)
    for nm, c1n, c2n in (("GARCH-t", "calendar GARCH-t (C1)", "with the firm's announcement variance (C2)"), ("Realized GARCH", "Realized GARCH, two clocks", "Realized GARCH, two clocks, announcement variance"), ("HAR", "HAR, two clocks", "HAR, two clocks, announcement variance")):
        cen, s, nu = B[nm]; F[nm] = (cen, s, nu); sdm, pm_ = mult(cen, s, nu); F[nm + ", two multipliers"] = (cen, sdm, nu); cen, s, nu = B[nm + " m"]; sd1, p1 = mult(cen, s, nu); F[c1n] = (cen, sd1, nu); sd2, p2 = annvar(cen, s, nu, sd1); F[c2n] = (cen, sd2, nu); PAR[nm] = {"multipliers_published_form": pm_, "multipliers_two_clocks": p1, "announcement_variance_theta0_theta_w": p2}
    lg("parameters chosen before 2016: %s" % PAR)
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    med = lambda lab, c: round(float(np.median([RES[k][1][lab][c] for k in okk])), 3); xr = R.x.values; o = typ == 2; C2N = "with the firm's announcement variance (C2)"; RGB = "Realized GARCH, two clocks, announcement variance"
    OUT = {"universe": "the broad universe of r116 with the realized measure on at least 97% of days, 2006-2024; estimated to 2015, scored 2016-2024", "realized_measure": MEAS, "predictions_written_before_run": "see the script header (M1-M8)", "names": len(okk), "test_rows": int(tst.sum()), "share_of_days_with_a_measure": round(float(R.raw_ok.mean()), 4), "parameters_pre_2016": PAR,
           "median_parameters": {"Realized GARCH": {c: med("rg", c) for c in ("beta", "gamma", "phi", "pers", "nu")}, "Realized GARCH, two clocks": {c: med("rgm", c) for c in ("beta", "gamma", "phi", "pers", "nu")}, "HAR": {c: med("har", c) for c in ("b_day", "b_week", "b_month", "nu")}, "HAR, two clocks": {c: med("harm", c) for c in ("b_day", "b_week", "b_month", "nu")}, "GARCH-t nu": round(float(np.median(R.groupby("permno")["nu"].first())), 3), "GARCH-t two clocks nu": round(float(np.median(R.groupby("permno")["mn"].first())), 3)},
           "share_of_stocks_with_persistence_of_one_or_more": round(float(np.mean([RES[k][1]["rg"]["pers"] >= 1 for k in okk])), 3),
           "mean_of_the_measure_relative_to_ordinary_days": {"reaction day": round(float(np.nanmean(xr[use & (typ == 0)]) / np.nanmean(xr[use & o])), 2), "day after": round(float(np.nanmean(xr[use & (typ == 1)]) / np.nanmean(xr[use & o])), 2), "days 2 to 10 after": round(float(np.nanmean(xr[use & o & (since >= 2) & (since <= 10)]) / np.nanmean(xr[use & o & (since > 10)])), 2)},
           "mean_squared_return_relative_to_ordinary_days": {"reaction day": round(float(np.mean(y[use & (typ == 0)] ** 2) / np.mean(y[use & o] ** 2)), 2), "day after": round(float(np.mean(y[use & (typ == 1)] ** 2) / np.mean(y[use & o] ** 2)), 2), "days 2 to 10 after": round(float(np.mean(y[use & o & (since >= 2) & (since <= 10)] ** 2) / np.mean(y[use & o & (since > 10)] ** 2)), 2)}}
    DAY = (("all days", np.ones(len(y), bool)), ("reaction days", typ == 0), ("day after", typ == 1), ("days 2 to 10 after", o & (since >= 2) & (since <= 10)), ("later ordinary days", o & (since > 10)), ("days outside the two-day window", o))
    for a in AL:
        V = {k: c + s * tq(a, nu) for k, (c, s, nu) in F.items()}; L = {k: pin(y, v, a) for k, v in V.items()}; ref = L["GARCH-t"]; gain = lambda k, r_, m: round(100 * float((L[r_] - L[k])[m].sum() / L[r_][m].sum()), 2); pts = lambda k, r_: round(100 * float((L[r_] - L[k])[tst].sum() / ref[tst].sum()), 2); pair = lambda k, r_, m=tst: {"gain_pct": gain(k, r_, m), "points_of_garch_t_loss": round(100 * float((L[r_] - L[k])[m].sum() / ref[tst].sum()), 2), "DM": dm(L[r_] - L[k], m)}
        row = {"breach_pct": {k: {lab: round(100 * float((y <= v)[tst & m_].mean()), 2) for lab, m_ in DAY} for k, v in V.items()}, "gain_over_garch_t_pct": {k: {"all days": gain(k, "GARCH-t", tst), "DM": dm(ref - L[k], tst), "days outside the two-day window": gain(k, "GARCH-t", tst & o), "DM outside": dm(ref - L[k], tst & o)} for k in V if k != "GARCH-t"},
               "the_date_added_to_each_model": {nm: {"two multipliers": pair(nm + ", two multipliers", nm), "two clocks": pair(c1n, nm), "two clocks, announcement variance": pair(c2n, nm), "two clocks over two multipliers": pair(c1n, nm + ", two multipliers")} for nm, c1n, c2n in (("GARCH-t", "calendar GARCH-t (C1)", C2N), ("Realized GARCH", "Realized GARCH, two clocks", RGB), ("HAR", "HAR, two clocks", "HAR, two clocks, announcement variance"))},
               "the_measure_added_once_the_date_is_in": {"Realized GARCH with both over C2": pair(RGB, C2N), "outside the two-day window": pair(RGB, C2N, tst & o), "HAR with both over C2": pair("HAR, two clocks, announcement variance", C2N)}, "lowest_loss_model": min(L, key=lambda k: L[k][tst].sum())}
        gb, gr, gc = gain(RGB, "GARCH-t", tst), gain("Realized GARCH", "GARCH-t", tst), gain(C2N, "GARCH-t", tst); row["adding_up"] = {"both_pct": gb, "measure_alone_pct": gr, "date_alone_pct": gc, "sum_pct": round(gr + gc, 2), "date_alone_share_of_both_pct": round(100 * gc / gb, 1) if gb > 0 else None}
        row["two_clock_prediction_of_reaction_day_breach_pct"] = {}
        for nm in ("GARCH-t", "Realized GARCH", "HAR"):
            cen, s, nu = B[nm + " m"]; z2 = ((y - cen) / s) ** 2; k0 = float(z2[pre & (typ == 0)].mean() / z2[pre & o].mean()); m_ = tst & (typ == 0); x = (V[nm][m_] - cen[m_]) / s[m_]; row["two_clock_prediction_of_reaction_day_breach_pct"][nm] = {"variance_ratio_pre_2016": round(k0, 2), "predicted": round(100 * float(Fs(x / math.sqrt(k0), nu[m_]).mean()), 2), "realized": row["breach_pct"][nm]["reaction days"]}
        OUT[str(a)] = row; lg("%s%%: breach on reaction days %s | gains %s | adding up %s | two-clock prediction %s" % (100 * a, {k: v["reaction days"] for k, v in row["breach_pct"].items()}, {k: (v["all days"], v["DM"]) for k, v in row["gain_over_garch_t_pct"].items()}, row["adding_up"], row["two_clock_prediction_of_reaction_day_breach_pct"]))
    if not os.environ.get("R118_MAXN"):
        json.dump(OUT, open(os.path.join(OUTD, MEAS + ".json"), "w"), indent=1); np.savez_compressed(os.path.join(UD, "r118rows_%s.npz" % MEAS), permno=nid.astype(np.int32), d=dd.astype("datetime64[D]").astype(np.int32), y=y.astype(np.float32), typ=typ, te=te, use=use, since=np.minimum(since, 9999).astype(np.int16), **{"cen__" + k: v[0].astype(np.float32) for k, v in F.items()}, **{"sd__" + k: v[1].astype(np.float32) for k, v in F.items()}, **{"nu__" + k: v[2].astype(np.float32) for k, v in F.items()})
    lg("median parameters %s; wrote the result file" % OUT["median_parameters"])
