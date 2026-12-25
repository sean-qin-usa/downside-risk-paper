# r158: the two realized-variance designs with the announcement days kept in their recursions.
#
# When the paper gives a rival design the date, the model's own daily clock keeps the reaction day and the day
# after in its recursion, with the return divided by the day's variance multiple. r154 gave the two daily designs
# (CAViaR, the score-driven design) the same treatment; it was worth 0.06 to 0.35 points of GARCH-t's loss to them,
# and one sentence of the paper changed. The two designs driven by five-minute realized variance, Realized GARCH
# (Hansen, Huang and Shek 2012) and HAR (Corsi 2009), are still compared in the form of r118 and r135, in which
# the two scheduled days leave the fit and their returns and measures do not drive the recursion. This script
# estimates both again with the scheduled days kept in.
#   Realized GARCH, per stock, by the joint likelihood of r118 over every day before 2016:
#       log h[t] = omega + beta log h[t-1] + gamma (log x[t-1] - d[t-1]),
#       r[t] = mu + sqrt(v[t]) z[t],   v[t] = h[t] + J[t] on a reaction day, kappa_1 h[t] on the day after, h[t] otherwise,
#       log x[t] - d[t] = xi + phi log h[t] + tau1 z[t] + tau2 (z[t]^2 - 1) + u[t],
#     where d[t] is d0 on a reaction day, d1 on the day after and zero otherwise: the measure of a scheduled day
#     enters the recursion divided by the stock's own multiple for that type of day, two more numbers per stock,
#     estimated with the others. (The measure covers trading hours and the return runs close to close, so the
#     measure's multiple is not the return's, and it is estimated and not taken from the model.)
#   HAR, per stock: the regression of r118 on the adjusted log measure log x - d (yesterday, five days, 22 days),
#     with d0 and d1 the coefficients of two indicators for the type of the day forecast, found by iterating least
#     squares to a fixed point; then the Student-t for the return over the forecast scale, fitted on every day
#     before 2016 with the variance of a scheduled day as above.
# J and kappa_1 are those of the announcement clock estimated on the same design's left-out clock (r135's form C),
# handed over. The announcement clock's five numbers and kappa_1 are then estimated once more on the kept-in clock,
# as the paper's routine does for the model after its last pass of daily clocks; that form is the headline, and
# the form with the handed-over announcement variance is reported beside it.
# Compared with: the same design with the scheduled days left out (form C of r135, which must be reproduced
# here); the model re-estimated on the same stocks and years (r135's GARCH clock on this sample); GARCH-t. Stocks:
# the 1,413 of r118's five-minute run; estimated before 2016, scored 2016 to 2024; the models as they are (r118's
# level correction is not applied). A stock's first 22 rows, which r118 uses to start its recursions and does not
# score, are treated as ordinary days here.
#
# Known when this was written (2026-12-25): with the scheduled days left out and the announcement clock
# re-estimated, Realized GARCH gains 8.98% and 14.49% over GARCH-t and HAR 8.82% and 14.01%; the model on this
# sample gains 9.48% and 14.99%, so the two are 0.50 and 0.50, and 0.65 and 0.98 points behind it (Diebold-Mariano
# -0.67, -0.49, -1.48, -1.79), all of it on ordinary days; both are breached on 2.56% to 2.59% and 1.04% to 1.07%
# of reaction days and on 2.85% and 1.13% to 1.16% of days after. In r118 the scheduled days kept in WITHOUT any
# scaling (the published recursion with two multipliers on the forecast) lost 0.85% to 0.89% to the left-out form
# (statistics 3.0 and 3.9). The mean five-minute measure is several times its ordinary level on a reaction day.
# In the model the day after's surprise does not depend on how large the announcement turned out (r133). For the
# daily designs kept in was worth 0.21 and 0.35 points (CAViaR) and 0.06 and 0.17 (score-driven), and 0.11 to the
# model.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  R1. The measure's own multiple is large and below the return's: the median d0 is between 0.7 and 1.5 (a
#      multiple of 2 to 4.5) for both designs, and the median d1 between 0.2 and 0.7.
#  R2. Keeping the scheduled days in, scaled, does less for a realized design than for a daily one. A recursion
#      on realized variance puts about a third of its weight on yesterday's measure, so two days left out are
#      forgotten within a week, and what the reaction day's measure says beyond its expected level is mostly about
#      the announcement and not about the days after. Kept in against left out (announcement clock re-estimated
#      on each): between -0.25 and +0.25 points of GARCH-t's loss at both levels for both designs.
#  R3. The reaction day is not affected: breach rates on reaction days of 2.3% to 2.9% at 2.5% and 0.85% to 1.25%
#      at 1% for both kept-in designs, and a difference in loss on reaction days of under 0.05 points.
#  R4. Neither kept-in design is ahead of the model re-estimated on this sample: the difference is between -1.3
#      and +0.2 points at both levels, with a Diebold-Mariano statistic below 1.
#  R5. Re-estimating the announcement clock on the kept-in clock changes the loss by under 0.03 points against
#      the handed-over announcement variance, and gamma on the kept-in clocks is between 0.38 and 0.56.
# What the outcome will mean. If R2 and R4 hold, leaving the scheduled days out did not handicap the realized
# designs, the lower panel of the paper's table of designs stands, and the paper says so in a sentence with these
# numbers. If a kept-in design is ahead of its left-out form by more than 0.25 points with a statistic above 2,
# the table's row for it is replaced by the kept-in form, whatever that does to its standing against the model.
# Code test before the run: R158_MAXN=40 (40 stocks) checks that with d0 = d1 = 0 and every day treated as
# ordinary the kept-in recursion and likelihood equal r118's, and that the code runs through; no number from it is
# a result, and with R158_MAXN set no loss or breach rate is printed. It passed (2026-12-25; the two fits agree to
# six decimals, and the test's tolerance, first set at 1e-6, was widened to 1e-4 for floating-point differences in
# the optimizer's path). Its output was seen after the predictions above were written, which were not changed: on
# those 40 stocks the median d0 and d1 are 1.14 and 0.30 for Realized GARCH and 1.15 and 0.32 for HAR, d0 is
# positive for all 40, the announcement clock's gamma is 0.43 and 0.41 on the kept-in clocks (0.43 and 0.41 with
# the days left out), and HAR's fixed point is reached in at most 28 iterations. No forecast was scored.
# Usage: python tools/r158_realized_designs_with_scheduled_days_kept.py
#        (needs r116rows, r127rows_wide, r118rows_rv5 and taq_rv5.pkl under data/panels/crsp_universe/, and the
#         result files of r118 (rv5), r132 and r135)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import optimize, signal
from scipy.special import gammaln
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r158"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R158_MAXN", "0")); NW = int(os.environ.get("R158_WORKERS", "14")); WARM = 22; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
RES = lambda r, f="universe.json": json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", r, f)))
def tll(e, lv, nu): return float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2)) - 0.5 * lv - (nu + 1) / 2 * np.log1p(e * e / ((nu - 2) * np.exp(lv)))))
def rg_kept(y, lx, typ, J, k1, ne, w0=WARM, free=True):   # Realized GARCH-t with the scheduled days kept in; likelihood on rows w0..ne; returns parameters and log h by row
    r0 = typ == 0; r1 = typ == 1; o = typ == 2; mh = math.log(float(np.var(y[:ne]))); mx = float(np.mean(lx[:ne][o[:ne]])) if free else float(np.mean(lx[:ne])); sl = slice(w0, ne); ys = y[sl]; n = ne - w0; one = np.ones(n); Js = J[sl]; r0s = r0[sl]; r1s = r1[sl]
    def adj(d0, d1): return lx - d0 * r0 - d1 * r1
    def path(om, be, ga, la): return signal.lfilter([1.0], [1.0, -be], om + ga * np.concatenate([[mx], la[:-1]]), zi=[be * mh])[0]
    def lv_(lh): h = np.exp(lh); return np.log(np.where(r0s, h + Js, np.where(r1s, k1 * h, h)))
    def meas(mu, lh, la): z = (ys - mu) / np.exp(lv_(lh[sl]) / 2); X = np.column_stack([one, lh[sl], z, z * z - 1]); c = np.linalg.lstsq(X, la[sl], rcond=None)[0]; return c, float(np.mean((la[sl] - X @ c) ** 2))
    def unp(th): return (th[0], th[1], th[2], th[3], th[4]) + ((th[5], th[6]) if free else (0.0, 0.0))
    def nll(th):
        mu, om, be, ga, nu, d0, d1 = unp(th)
        if be < 0 or be > 0.999 or ga < 0 or ga > 3 or nu <= 2.05 or nu > 200 or abs(d0) > 5 or abs(d1) > 5: return 1e12
        la = adj(d0, d1); lh = path(om, be, ga, la)
        if not np.all(np.isfinite(lh)) or np.abs(lh).max() > 40: return 1e12
        s2u = meas(mu, lh, la)[1]; return -(tll(ys - mu, lv_(lh[sl]), nu) - 0.5 * n * (math.log(2 * math.pi * max(s2u, 1e-12)) + 1))
    g0 = (float(np.mean(lx[:ne][r0[:ne]])) - mx if r0[:ne].any() else 1.0, float(np.mean(lx[:ne][r1[:ne]])) - mx if r1[:ne].any() else 0.4); best = None
    for be, ga in ((0.6, 0.35), (0.8, 0.15), (0.4, 0.5)):
        r = optimize.minimize(nll, [float(np.mean(ys)), (1 - be) * mh - ga * mx, be, ga, 6.0] + (list(g0) if free else []), method="Nelder-Mead", options={"maxiter": 4000 if free else 2000, "xatol": 1e-5, "fatol": 1e-6})
        if best is None or r.fun < best.fun: best = r
    mu, om, be, ga, nu, d0, d1 = unp(best.x); la = adj(d0, d1); lh = path(om, be, ga, la); c, s2u = meas(mu, lh, la)
    return dict(mu=float(mu), nu=float(nu), beta=float(be), gamma=float(ga), phi=float(c[1]), d0=float(d0), d1=float(d1), ll=-float(best.fun)), lh
def har_kept(y, lx, typ, J, k1, ne):   # HAR on the adjusted log measure with the scheduled days kept in; returns parameters and the log of the ordinary variance by row
    n = len(lx); r0 = typ == 0; r1 = typ == 1; t = np.arange(WARM, n); m = t < ne; D = np.column_stack([r0[t], r1[t]]).astype(float); d = np.zeros(2); step = float("nan")
    for it in range(60):
        la = lx - d[0] * r0 - d[1] * r1; cs = np.concatenate([[0.0], np.cumsum(la)]); X = np.column_stack([np.ones(len(t)), la[t - 1], (cs[t] - cs[t - 5]) / 5.0, (cs[t] - cs[t - 22]) / 22.0]); b = np.linalg.lstsq(np.column_stack([X[m], D[m]]), lx[t[m]], rcond=None)[0]; dn = b[4:]
        if not np.all(np.isfinite(dn)): break
        step = float(np.max(np.abs(dn - d))); d = 0.5 * d + 0.5 * dn
        if step < 1e-7: break
    la = lx - d[0] * r0 - d[1] * r1; cs = np.concatenate([[0.0], np.cumsum(la)]); X = np.column_stack([np.ones(len(t)), la[t - 1], (cs[t] - cs[t - 5]) / 5.0, (cs[t] - cs[t - 22]) / 22.0]); b = np.linalg.lstsq(np.column_stack([X[m], D[m]]), lx[t[m]], rcond=None)[0]; f = np.empty(n); f[WARM:] = X @ b[:4]; f[:WARM] = f[WARM]
    mu = float(np.mean(y[:ne])); sl = slice(WARM, ne); e = y[sl] - mu; lf = f[sl]; Js = J[sl]; r0s = r0[sl]; r1s = r1[sl]
    def lv_(c): h = np.exp(lf + c); return np.log(np.where(r0s, h + Js, np.where(r1s, k1 * h, h)))
    def nll(th): return 1e12 if th[1] <= 2.05 or th[1] > 200 else -tll(e, lv_(th[0]), th[1])
    o = typ[sl] == 2; r = optimize.minimize(nll, [math.log(float(np.var(e[o]))) - float(np.mean(lf[o])), 6.0], method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-6})
    return dict(mu=mu, nu=float(r.x[1]), b_day=float(b[1]), b_week=float(b[2]), b_month=float(b[3]), d0=float(b[4]), d1=float(b[5]), iterations=it + 1, last_step=step), f + r.x[0]
def work(job):
    key, y, lx, typ, te, JR, kR, JH, kH = job
    try:
        ne = int((~te).sum()); pr, lr = rg_kept(y, lx, typ, JR, kR, ne); ph, lh = har_kept(y, lx, typ, JH, kH, ne); return key, dict(rg=np.exp(lr), har=np.exp(lh)), dict(rg=pr, har=ph)
    except Exception as e:
        return key, "failed: %s" % str(e)[:100], None
if __name__ == "__main__":
    import r118_realized_measures as R8
    Zr = np.load(os.path.join(UD, "r118rows_rv5.npz")); A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); P118 = RES("r118", "rv5.json")["parameters_pre_2016"]; P7 = RES("r132")["the model"]["estimate"]; p7 = (P7["theta"], P7["phi"], P7["rho"], P7["gamma"], P7["lambda"]); P135 = RES("r135")["as the models are"]
    # the log measure, as r118 builds it (rv5), on r118's rows
    Rw = pd.DataFrame({"permno": A["names"][A["nid"]], "date": A["d"].astype("datetime64[D]").astype("datetime64[ns]")}); Rw = Rw[Rw.date >= "2006-01-03"]; Tq = pd.read_pickle(os.path.join(UD, "taq_rv5.pkl")); Tq["x"] = np.where(Tq.nb >= 20, 1e4 * Tq.rv5, np.nan)
    Rw = Rw.merge(Tq[["permno", "date", "x"]], on=["permno", "date"], how="left").sort_values(["permno", "date"]).reset_index(drop=True); del Tq; g = Rw.groupby("permno")["x"]; Rw.loc[~(Rw.x > 0), "x"] = np.nan; med = g.transform("median"); Rw.loc[Rw.x > 100 * med, "x"] = np.nan
    Rw["x"] = np.maximum(Rw.x, Rw.groupby("permno")["x"].transform(lambda s: s.quantile(0.01))); Rw = Rw[Rw.permno.isin(np.unique(Zr["permno"]))].reset_index(drop=True); Rw["lx"] = np.log(Rw.x); Rw["lx"] = Rw.groupby("permno")["lx"].transform(lambda s: s.ffill().bfill())
    assert len(Rw) == len(Zr["permno"]) and np.array_equal(Rw.permno.values, Zr["permno"]) and np.array_equal(Rw.date.values.astype("datetime64[D]").astype(np.int32), Zr["d"]), "the rows do not line up with r118's"; lxa = Rw.lx.values.astype(float); del Rw
    keepn = np.unique(Zr["permno"])[:MAXN] if MAXN else np.unique(Zr["permno"]); a_ = np.isin(Zr["permno"], keepn); permA, ddA, typA, teA, useA = (Zr[k][a_] for k in ("permno", "d", "typ", "te", "use")); yA = Zr["y"][a_].astype(float); lxA = lxa[a_]; colA = lambda p_, k: Zr[p_ + k][a_].astype(float); u = useA
    perm, dd, typ, te, y = permA[u], ddA[u], typA[u], teA[u], yA[u]; key = A["names"][A["nid"]].astype(np.int64) * 100000 + A["d"]; od = np.argsort(key, kind="stable"); k_ = perm.astype(np.int64) * 100000 + dd; j = od[np.minimum(np.searchsorted(key[od], k_), len(od) - 1)]; assert np.array_equal(key[j], k_) and np.allclose(A["y"][j], y, atol=1e-3) and np.array_equal(A["typ"][j], typ)
    sig, mu0, nu0 = (A[c][j].astype(float) for c in ("sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[c][j].astype(float) for c in ("v", "mu", "nu", "h")); nid = np.unique(perm, return_inverse=True)[1]; N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd); lg("%d stocks, %d rows, %d scored" % (N, len(y), te.sum()))
    # code test: with every day ordinary and no adjustment the kept-in fit is r118's
    cutA = np.r_[0, np.flatnonzero(np.diff(permA)) + 1, len(permA)]; s_, e_ = cutA[0], cutA[1]; ne0 = int((~teA[s_:e_]).sum()); p_a, lh_a = R8.rg_fit(yA[s_:e_], lxA[s_:e_], ne0); p_b, lh_b = rg_kept(yA[s_:e_], lxA[s_:e_], np.full(e_ - s_, 2, dtype=np.int8), np.zeros(e_ - s_), 1.0, ne0, w0=0, free=False)
    assert abs(p_a["beta"] - p_b["beta"]) < 1e-4 and abs(p_a["gamma"] - p_b["gamma"]) < 1e-4 and np.allclose(lh_a[:-1], lh_b, atol=1e-4), "the kept-in recursion does not reduce to r118's"; lg("code test passed: with every day ordinary the kept-in Realized GARCH is r118's (parameters and log variances to four decimals)")
    LIB = C7._lib(); Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); F = {}; PAR = {}; G0, GC = "GARCH-t", "the model re-estimated on this sample"
    def put(name, cen, h, nu, J, k1): F[name] = (cen, np.where(r0, h + J, np.where(r1, k1 * h, h)), nu)
    def own(name, cen, h, nu):   # the announcement clock re-estimated on one daily clock (r135's form C)
        clk = Clock(h, cen, nu); k1 = clk.kappa1(); p, ll = clk.fit(True, True, p7[:3]); Jc, _, _ = clk.rows(p); put(name, cen, h, nu, Jc, k1); PAR[name] = {"theta": R(p[0]), "phi": R(p[1]), "rho": R(p[2]), "gamma": R(p[3]), "lambda": R(p[4], 5), "kappa_1": R(k1)}; lg("%s: %s" % (name, json.dumps(PAR[name]))); return Jc, k1
    F[G0] = (mu0, sig ** 2, nu0); own(GC, mu7, h7, nu7); HO = {}
    for nm in ("Realized GARCH", "HAR"):
        c0, c1 = P118[nm]["multipliers_two_clocks"]; k2 = nm + ", two clocks"; cen, nu = colA("cen__", k2)[u], colA("nu__", k2)[u]; s = colA("sd__", k2)[u]; h = np.where(r0, s / c0, np.where(r1, s / c1, s)) ** 2; HO[nm] = own(nm + ", scheduled days left out", cen, h, nu)
    def tofull(v): out = np.zeros(len(u)); out[u] = v; return out
    JRf, JHf = tofull(HO["Realized GARCH"][0]), tofull(HO["HAR"][0]); jobs = [(i, yA[s:e], lxA[s:e], np.where(u[s:e], typA[s:e], 2).astype(np.int8), teA[s:e], JRf[s:e], HO["Realized GARCH"][1], JHf[s:e], HO["HAR"][1]) for i, (s, e) in enumerate(zip(cutA[:-1], cutA[1:]))]
    with Pool(NW) as pool: res = pool.map(work, jobs, chunksize=4)
    bad = [o_ for k, o_, p_ in res if not isinstance(o_, dict)]; assert not bad, "failed fits: %s" % bad[:5]; cat = lambda c: np.concatenate([o_[c] for k, o_, p_ in res])[u]; rep = lambda c, f: np.array([p_[c][f] for k, o_, p_ in res])[nid]; medp = lambda c, f: R(np.median([p_[c][f] for k, o_, p_ in res])); OUTP = {}
    for nm, c in (("Realized GARCH", "rg"), ("HAR", "har")):
        h = cat(c); cen = rep(c, "mu"); nu = rep(c, "nu"); JL, kL = HO[nm]; put(nm + ", scheduled days kept in, announcement variance handed over", cen, h, nu, JL, kL); own(nm + ", scheduled days kept in", cen, h, nu)
        OUTP[nm] = {"median d0, d1": [medp(c, "d0"), medp(c, "d1")], "share of stocks with d0 above zero, pct": R(100 * np.mean([p_[c]["d0"] > 0 for k, o_, p_ in res]), 1), "median daily weights": ({"beta": medp(c, "beta"), "gamma": medp(c, "gamma"), "phi": medp(c, "phi")} if c == "rg" else {"day": medp(c, "b_day"), "week": medp(c, "b_week"), "month": medp(c, "b_month")}), "median nu": medp(c, "nu")}
        if c == "har": OUTP[nm]["fixed point: largest number of iterations, largest last step"] = [int(max(p_[c]["iterations"] for k, o_, p_ in res)), float("%.2g" % max(p_[c]["last_step"] for k, o_, p_ in res))]
        lg("%s kept in: %s" % (nm, json.dumps(OUTP[nm])))
    OUT = {"universe": "the stocks of r118's five-minute run and its rows; estimated before 2016, scored 2016-2024; the models as they are", "predictions_written_before_run": "see the script header (R1-R5)", "names": N, "test_rows": int(te.sum()), "reaction days 2016-2024": int((r0 & te).sum()), "announcement clocks": PAR, "kept-in designs": OUTP}
    if MAXN: lg("test run on %d stocks ends here" % MAXN); sys.exit(0)
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o)); K = list(F)
    for a in AL:
        V = {k: c + np.sqrt(v) * M.tq(a, n) for k, (c, v, n) in F.items()}; L = {k: M.pin(y, q, a) for k, q in V.items()}; tot = L[G0][te].sum(); pair = lambda k1_, k2_: {c_: [R(100 * (L[k2_] - L[k1_])[te & m_].sum() / tot, 3), dm(L[k2_] - L[k1_], te & m_)] for c_, m_ in CELL}
        row = {"gain over GARCH-t, pct of its loss (Diebold-Mariano)": {k: [R(100 * (1 - L[k][te].sum() / tot), 2), dm(L[G0] - L[k], te)] for k in K[1:]}, "breach, pct": {k: {lab: R(100 * (y <= q)[te & m_].mean(), 2) for lab, m_ in CELL} for k, q in V.items()}, "pairs: the first ahead of the second, points of GARCH-t's loss (Diebold-Mariano), by type of day": {}}
        for nm in ("Realized GARCH", "HAR"):
            ki, ko, ka = nm + ", scheduled days kept in", nm + ", scheduled days left out", nm + ", scheduled days kept in, announcement variance handed over"; P = row["pairs: the first ahead of the second, points of GARCH-t's loss (Diebold-Mariano), by type of day"]
            P[nm + ": kept in against left out"] = pair(ki, ko); P[nm + ": kept in against the model re-estimated on this sample"] = pair(ki, GC); P[nm + ": left out against the model re-estimated on this sample"] = pair(ko, GC); P[nm + ": kept in, announcement clock re-estimated against handed over"] = pair(ki, ka)
            ref = P135[str(a)]["gain_over_garch_t_pct"][nm + " clock, re-estimated"]["all days"]; got = row["gain over GARCH-t, pct of its loss (Diebold-Mariano)"][ko][0]; assert abs(ref - got) < 0.03, "the left-out form of r135 is not reproduced: %s against %s" % (got, ref)
        refm = P135[str(a)]["gain_over_garch_t_pct"]["the model's GARCH clock on this sample, re-estimated"]["all days"]; assert abs(refm - row["gain over GARCH-t, pct of its loss (Diebold-Mariano)"][GC][0]) < 0.03, "the model on this sample is not reproduced"
        OUT["level %g%%" % (100 * a)] = row; lg("%g%%: %s" % (100 * a, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
