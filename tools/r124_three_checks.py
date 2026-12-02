# r124: three checks on the two-clock model of r122 that a reader will ask for.
#
#  S. THE SPLIT DATE. Everything so far is estimated to the end of 2015 and scored on 2016 to 2024. Here the same
#     stocks are estimated to the end of 2012 and scored on 2013 to 2024, and estimated to the end of 2018 and scored on
#     2019 to 2024 (2015 is run again as a check). Per split: a GARCH-t per stock; the per-stock GARCH-t with two
#     announcement multiples (r122's stage A); the model (stages B to D of r122). A stock is kept in a split if it has
#     at least 1,000 returns and 12 reaction days before the split date and 250 returns after it. The 1,830 stocks were
#     chosen with a rule dated at the end of 2015, so the 2012 split is not free of hindsight in who is in the sample.
#  T. THE TAIL OF THE ANNOUNCEMENT DAY. The model draws the standardized surprise of every day from one distribution
#     per stock. On the saved rows of r122 that is not so: before 2016 the surprise on reaction days has a mean square of
#     1.14 (ordinary days 1.02), and a Student-t fitted to the pooled reaction-day surprises has 4.0 degrees of freedom
#     (pooled ordinary days 5.2). Extension: on a reaction day the innovation is Student-t with nu_E degrees of freedom,
#     one number for the universe, estimated with (theta, a, b) by likelihood on reaction days before 2016; the same
#     for the day after (nu_1 with kappa_1). The daily clock is r122's and is not re-estimated.
#  Z. THE SIZE OF THE PER-STOCK BACKTESTS. A stock has about 2,260 test days and 36 reaction days, and at the 1% level
#     about 23 expected breaches, so the asymptotic critical values of the three tests of r122 (unconditional coverage,
#     conditional coverage, the two date terms) may be far from their 5%. Under a correctly specified VaR the breach
#     indicators are independent Bernoulli(a) draws whatever the model, so the null distribution of each statistic
#     depends only on the stock's calendar: 400 simulated breach series per stock and level give each test's true
#     size at the asymptotic critical value and a simulated 5% critical value per stock, with which GARCH-t, the
#     per-stock two-multiple GARCH-t, the model and the model of T are tested again.
#
# Written on 2026-12-02 after a critical read-through of the paper's draft raised the three points; the numbers quoted
# under T were computed from the saved rows of r122 before this script was written, and all results of r116 to r123
# were known. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  S1. (check) With the 2015 split the model gains 8.24% and 13.14% over GARCH-t and the two-multiple GARCH-t 7.80% and
#      12.60%, to within 0.15 (the GARCH-t is refitted here by r122's routine and not taken from r116).
#  S2. In the 2012 and the 2018 split GARCH-t's VaR is breached on 19% to 26% of reaction days at 2.5% and on 14% to 20%
#      at 1%.
#  S3. In both the model gains 6.5% to 10% at 2.5% and 10.5% to 15.5% at 1%, Diebold-Mariano above 8.
#  S4. In both the model is ahead of the per-stock two-multiple GARCH-t at both levels, by 0.2 to 0.8 points of
#      GARCH-t's loss, Diebold-Mariano above 3.
#  S5. In both, theta is between 3.5 and 5.5, a between 0.08 and 0.18, a + b between 0.95 and 0.99, kappa_1 between
#      1.5 and 2.1.
#  T1. nu_E is between 3.5 and 4.6 and theta rises to between 4.9 and 5.8; nu_1 is between 4.0 and 5.2.
#  T2. The reaction-day breach rate of 2016 to 2024 falls from 3.67% to between 3.0% and 3.5% at 2.5% and from 1.66% to
#      between 1.1% and 1.5% at 1%.
#  T3. The gain in quantile loss over the model is small: 0.00 to 0.10 points of GARCH-t's loss at 2.5% and 0.02 to
#      0.20 at 1%, with a Diebold-Mariano statistic above 2 at 1%. The log predictive density on reaction days rises.
#  Z1. At the asymptotic 5% critical value the date test rejects a correct VaR for 7% to 15% of stocks at 2.5% and 8% to
#      20% at 1%; unconditional coverage for 4% to 7% at both; conditional coverage for 3% to 9%.
#  Z2. With simulated critical values GARCH-t is still rejected by the date test for at least 80% of stocks at both
#      levels, and the model for 8% to 20%: more than the 5% of a correct model. The model's rejection share under
#      unconditional coverage stays between 18% and 28%.
#  Z3. With simulated critical values the model of T is rejected by the date test for fewer stocks than the model of
#      r122, by 1 to 5 points.
#
#  U. PARAMETERS UPDATED EVERY YEAR (added on 2026-12-02 after S for 2015 and 2012, T and Z were seen, and before it
#     was run). In every result so far the parameters of every model are frozen at the end of 2015 for nine years,
#     while the ratio of reaction-day to ordinary variance rose from 9.4 to 12.9. Here GARCH-t, the per-stock
#     two-multiple GARCH-t and the model are estimated again at the end of each year from 2015 to 2023 on all data to
#     that date, and each year's forecasts come from the parameters of the year before. Z showed that the tests' size
#     is close to nominal, so the rejection shares of the frozen model (24% for unconditional coverage, 14% for the
#     date test with simulated critical values) are misspecification; this asks how much of it is the freeze.
#  U1. Updating does not give GARCH-t the date: breached on 20% to 24% of reaction days at 2.5% and 15% to 19% at 1%.
#  U2. The model's gain over GARCH-t, both updated, is 7.5% to 9.5% at 2.5% and 12% to 15% at 1%, and it is ahead of
#      the updated two-multiple GARCH-t by 0.3 to 0.8 points (Diebold-Mariano above 4).
#  U3. The model's breach rate on reaction days falls from 3.67% to between 2.8% and 3.4% at 2.5% and from 1.66% to
#      between 1.2% and 1.5% at 1%; on the day after from 3.42% to between 2.7% and 3.2% at 2.5%.
#  U4. Share of stocks rejected at 5% (asymptotic critical values): unconditional coverage falls from 22% to between
#      8% and 16% for GARCH-t and from 25% to between 8% and 16% for the model; the date test still rejects GARCH-t
#      for at least 80% and rejects the model for 7% to 13% (16% frozen).
# How to read it. If S3 fails in either split the result depends on the split of 2015 and the paper says so. If T2
# and T3 hold, one more number for the universe repairs most of the model's miscalibration on the day; whether it
# becomes part of the paper's model is for the author. If Z2 holds, the model is rejected more often than a correct
# model would be even after the tests' size is accounted for, and the paper says that too.
# Usage: python tools/r124_three_checks.py [split | tail | size | all | rolling]     (needs r116rows.npz, r122rows.npz and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
import r122_model_final_form as M
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r124"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NW = int(os.environ.get("R124_WORKERS", "6"))
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq, pin, ldens = M.tq, M.pin, M.ldens
def dmf(dd):
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    return dm
def event_clock(y, cen, h, dfree, nid, typ, pre, x0s, free_nu=False):   # r122's announcement clock; free_nu: one degrees-of-freedom number for reaction days, estimated with it
    o = typ == 2; nf = int(nid.max()) + 1; rr = np.flatnonzero(typ == 0); ev = pd.Series(rr).groupby(nid[rr]).cumcount().values; Mx = int(ev.max()) + 1
    def mat(v, fill=0.0): A = np.full((nf, Mx), fill); A[nid[rr], ev] = v; return A
    OK = mat(np.ones(len(rr))) > 0; PRE = mat(pre[rr].astype(float)) > 0; E2 = mat((y[rr] - cen[rr]) ** 2); S2 = mat(h[rr], 1.0); NU = mat(dfree[rr], 5.0); SB = pd.Series(np.where(o & pre, h, np.nan)).groupby(nid).mean().reindex(range(nf)).values
    def jpath(th, a, b):
        Jm = np.empty((nf, Mx)); j = th * SB
        for n in range(Mx): Jm[:, n] = j; j = np.where(OK[:, n], np.maximum((1 - a - b) * th * SB + a * (E2[:, n] - S2[:, n]) + b * j, 0.0), j)
        return Jm
    def f(p):
        if p[0] <= 0 or p[1] < 0 or p[2] < 0 or p[1] + p[2] >= 0.999 or (free_nu and not 2.1 < p[3] < 100): return 1e12
        return -float(ldens(np.sqrt(E2[PRE]), S2[PRE] + jpath(*p[:3])[PRE], p[3] if free_nu else NU[PRE]).sum())
    best = None
    for x0 in x0s:
        r = optimize.minimize(f, list(x0) + ([4.2] if free_nu else []), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 3000})
        if best is None or r.fun < best.fun: best = r
    J = np.zeros(len(y)); J[rr] = jpath(*best.x[:3])[nid[rr], ev]; return [float(v) for v in best.x], J, -float(best.fun)
def stage(y, typ, te, nid, J, k1):
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = [(i, y[s:e].copy(), typ[s:e].copy(), te[s:e].copy(), None if J is None else J[s:e].copy(), k1) for i, (s, e) in enumerate(zip(st, en))]
    with Pool(NW) as pool: res = pool.map(M.work, jobs, chunksize=4)
    bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]; cat = lambda c: np.concatenate([r[c] for k, r in res]).astype(float); rep = lambda c: np.array([r[c] for k, r in res])[nid]
    return dict(h=cat("h"), v=cat("v"), mu=rep("mu"), nu=rep("nu"), med={c: round(float(np.median([r[c] for k, r in res])), 3) for c in ("alpha", "beta", "nu")})
def load():
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); return Z["nid"], Z["d"], Z["typ"], Z["te"], Z["y"].astype(float)

def split():
    nid0, dd0, typ0, te0, y0 = load(); OUT = {"note": "the stocks of r116, estimated to the end of the year named and scored from the next year to 2024; predictions S1-S5 in the script header", "splits": {}}
    for yr in (2015, 2012, 2018):
        cutd = int((np.datetime64("%d-12-31" % yr) - np.datetime64("1970-01-01")).astype(int)); te_ = dd0 > cutd; g = pd.DataFrame({"n": nid0, "pre": ~te_, "r0pre": (~te_) & (typ0 == 0), "te": te_}).groupby("n").sum(); keep = g.index[(g.pre >= 1000) & (g.r0pre >= 12) & (g.te >= 250)].values
        m = np.isin(nid0, keep); nid = pd.factorize(nid0[m])[0].astype(np.int64); dd, typ, te, y = dd0[m], typ0[m], te_[m], y0[m]; pre = ~te; o = typ == 2; dm = dmf(dd); lg("split %d: %d stocks, %d rows, %d scored" % (yr, len(keep), len(y), te.sum()))
        G = stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = stage(y, typ, te, nid, None, 1.0); x0 = ([4.5, 0.13, 0.85], [7.0, 0.05, 0.90]); pB, JB, _ = event_clock(y, A["mu"], A["h"], A["nu"], nid, typ, pre, x0)
        k1f = lambda S: float(optimize.minimize_scalar(lambda k: -float(ldens(y[pre & (typ == 1)] - S["mu"][pre & (typ == 1)], k * S["h"][pre & (typ == 1)], S["nu"][pre & (typ == 1)]).sum()), bounds=(0.5, 6.0), method="bounded").x)
        kB = k1f(A); C = stage(y, typ, te, nid, JB, kB); pD, JD, _ = event_clock(y, C["mu"], C["h"], C["nu"], nid, typ, pre, (pB, [7.0, 0.05, 0.90])); kD = k1f(C); vF = np.where(typ == 0, C["h"] + JD, np.where(typ == 1, kD * C["h"], C["h"]))
        F = {"GARCH-t": (G["mu"], np.sqrt(G["v"]), G["nu"]), "GARCH-t with two multiples per stock": (A["mu"], np.sqrt(A["v"]), A["nu"]), "the model": (C["mu"], np.sqrt(vF), C["nu"])}; K = list(F)
        row = {"stocks": int(len(keep)), "scored_rows": int(te.sum()), "universe_numbers": {"theta": round(pD[0], 2), "a": round(pD[1], 3), "b": round(pD[2], 3), "a_plus_b": round(pD[1] + pD[2], 3), "kappa_1": round(kD, 2)}, "median_parameters": {"GARCH-t": G["med"], "the model": C["med"]},
               "variance_ratio_reaction_days_to_ordinary (squared return over the daily clock's variance)": {p_: round(float((((y - C["mu"]) ** 2 / C["h"])[m_ & (typ == 0)]).mean() / (((y - C["mu"]) ** 2 / C["h"])[m_ & o]).mean()), 2) for p_, m_ in (("estimation period", pre), ("scored period", te))}}
        for a in AL:
            V = {k: c + s * tq(a, v) for k, (c, s, v) in F.items()}; L = {k: pin(y, v, a) for k, v in V.items()}; ref = L[K[0]]
            row[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": round(100 * float((ref - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "the model over the two-multiple GARCH-t": {"points_of_garch_t_loss": round(100 * float((L[K[1]] - L[K[2]])[te].sum() / ref[te].sum()), 2), "DM": dm(L[K[1]] - L[K[2]], te)},
                           "breach_pct": {k: {lab: round(100 * float((y <= v)[te & c_].mean()), 2) for lab, c_ in (("all days", np.ones(len(y), bool)), ("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days", o))} for k, v in V.items()}}
        OUT["splits"][str(yr)] = row; lg("split %d: %s" % (yr, json.dumps(row)[:1500])); json.dump(OUT, open(os.path.join(OUTD, "split_dates.json"), "w"), indent=1)

def tail(save=True):
    nid, dd, typ, te, y = load(); R = np.load(os.path.join(UD, "r122rows.npz")); assert np.array_equal(R["nid"], nid); h, v, J0, mu, nu = (R[k].astype(float) for k in ("h", "v", "J", "mu", "nu")); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; dm = dmf(dd)
    p0, Jc, ll0 = event_clock(y, mu, h, nu, nid, typ, pre, ([4.47, 0.131, 0.847],)); assert np.allclose(Jc, J0, rtol=2e-2, atol=1e-3), "the announcement clock of r122 is not reproduced"
    pT, JT, llT = event_clock(y, mu, h, nu, nid, typ, pre, ([4.47, 0.131, 0.847], [5.5, 0.13, 0.85]), free_nu=True); m1 = pre & r1
    k10 = float(np.median(v[r1] / h[r1])); f1 = lambda p: 1e12 if not (0.5 < p[0] < 6 and 2.1 < p[1] < 100) else -float(ldens(y[m1] - mu[m1], p[0] * h[m1], p[1]).sum()); r_ = optimize.minimize(f1, [k10, 4.5], method="Nelder-Mead"); k1T, nu1 = float(r_.x[0]), float(r_.x[1]); ll1_0 = float(ldens(y[m1] - mu[m1], k10 * h[m1], nu[m1]).sum())
    vT = np.where(r0, h + JT, np.where(r1, k1T * h, h)); nuT = np.where(r0, pT[3], np.where(r1, nu1, nu)); Z = np.load(os.path.join(UD, "r116rows.npz")); F = {"GARCH-t": (Z["mu"].astype(float), Z["sig"].astype(float), Z["nu"].astype(float)), "the model (r122)": (mu, np.sqrt(v), nu), "the model with its own tail on the two scheduled days": (mu, np.sqrt(vT), nuT)}; K = list(F)
    OUT = {"note": "the daily clock of r122; (theta, a, b, nu_E) and (kappa_1, nu_1) by pooled likelihood before 2016; predictions T1-T3 in the script header", "r122": {"theta": round(p0[0], 2), "a": round(p0[1], 3), "b": round(p0[2], 3), "kappa_1": round(k10, 2), "log_likelihood_reaction_days_pre_2016": round(ll0, 0), "log_likelihood_days_after_pre_2016": round(ll1_0, 0)},
           "with its own tail": {"theta": round(pT[0], 2), "a": round(pT[1], 3), "b": round(pT[2], 3), "nu_E": round(pT[3], 2), "kappa_1": round(k1T, 2), "nu_1": round(nu1, 2), "log_likelihood_reaction_days_pre_2016": round(llT, 0), "log_likelihood_days_after_pre_2016": round(-float(r_.fun), 0)},
           "mean_squared_standardized_surprise": {k: {lab: round(float((((y - c) / s) ** 2)[m_].mean()), 3) for lab, m_ in (("reaction days before 2016", pre & r0), ("reaction days 2016-2024", te & r0), ("days after before 2016", pre & r1), ("days after 2016-2024", te & r1))} for k, (c, s, n_) in list(F.items())[1:]}}
    LS = {k: ldens(y - c, s ** 2, n_) for k, (c, s, n_) in F.items()}; OUT["log_predictive_density_2016_2024"] = {k: {"over_garch_t": round(float((LS[k] - LS[K[0]])[te].mean()), 4), "on reaction days": round(float(LS[k][te & r0].mean()), 3), "on days after": round(float(LS[k][te & r1].mean()), 3)} for k in K}; OUT["log_predictive_density_2016_2024"]["DM own tail over the model, reaction days"] = dm(LS[K[2]] - LS[K[1]], te & r0)
    for a in AL:
        V = {k: c + s * tq(a, n_) for k, (c, s, n_) in F.items()}; L = {k: pin(y, q, a) for k, q in V.items()}; ref = L[K[0]]; pts = lambda m_: {"points_of_garch_t_loss": round(100 * float((L[K[1]] - L[K[2]])[m_].sum() / ref[te].sum()), 3), "DM": dm(L[K[1]] - L[K[2]], m_)}
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": round(100 * float((ref - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "own tail over the model": {"all days": pts(te), "reaction days": pts(te & r0), "days after": pts(te & r1)},
                       "breach_pct": {k: {lab: round(100 * float((y <= q)[m_].mean()), 2) for lab, m_ in (("all days", te), ("reaction days", te & r0), ("day after", te & r1), ("ordinary days", te & o), ("reaction days before 2016", pre & r0))} for k, q in V.items()}}
        lg("tail %s%%: %s" % (100 * a, json.dumps(OUT[str(a)])))
    lg("tail: %s | %s | %s" % (OUT["r122"], OUT["with its own tail"], OUT["mean_squared_standardized_surprise"])); json.dump(OUT, open(os.path.join(OUTD, "announcement_day_tail.json"), "w"), indent=1)
    if save: np.savez_compressed(os.path.join(UD, "r124rows.npz"), v=vT.astype(np.float32), nu=nuT.astype(np.float32))
    return F

xlogy = lambda x, y_: np.where(x > 0, x * np.log(np.maximum(y_, 1e-300)), 0.0)
def three(H, X, a):   # the three statistics of r122's tests for each row of H (breach series, 0/1); nan where undefined
    n = H.shape[1]; x = H.sum(1); p = x / n; uc = -2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p)); a_, b_ = H[:, :-1], H[:, 1:]; n11 = (a_ * b_).sum(1); n01 = b_.sum(1) - n11; n10 = a_.sum(1) - n11; n00 = (n - 1) - n01 - n10 - n11
    p01 = n01 / np.maximum(n00 + n01, 1); p11 = n11 / np.maximum(n10 + n11, 1); pp = (n01 + n11) / (n - 1); ind = -2 * (xlogy(n00 + n10, 1 - pp) + xlogy(n01 + n11, pp) - xlogy(n00, 1 - p01) - xlogy(n01, p01) - xlogy(n10, 1 - p11) - xlogy(n11, p11))
    Ci = np.linalg.inv(X.T @ X); B = (H @ X) @ Ci; S = np.linalg.inv(Ci[1:, 1:]); dt = np.einsum("ri,ij,rj->r", B[:, 1:], S, B[:, 1:]) / np.where((p > 0) & (p < 1), p * (1 - p), np.nan); return uc, uc + ind, dt
def sim_one(job):
    key, r0, r1, hits, seed = job; n = len(r0); X = np.column_stack([np.ones(n), r0, r1]); rng = np.random.default_rng(seed); out = {}; C = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2))
    for a in AL:
        H = (rng.random((400, n)) < a).astype(np.float64); sim = three(H, X, a); obs = {k: [float(s[0]) for s in three(h[None, :].astype(np.float64), X, a)] for k, h in hits[a].items()}
        out[a] = {"size": [float(np.nanmean(np.where(np.isfinite(s), s > c, 0.0))) for s, c in zip(sim, C)], "crit": [float(np.nanquantile(s, 0.95)) for s in sim], "obs": obs}
    return key, out
def size():
    nid, dd, typ, te, y = load(); F = tail(save=False); A_ = None
    try:   # the per-stock two-multiple GARCH-t (stage A of r122) is refitted here; a few minutes
        A_ = stage(y, typ, te, nid, None, 1.0); F["GARCH-t with two multiples per stock"] = (A_["mu"], np.sqrt(A_["v"]), A_["nu"])
    except AssertionError as e: lg("stage A not available: %s" % e)
    hit = {a: {k: (y <= c + s * tq(a, n_)) for k, (c, s, n_) in F.items()} for a in AL}; cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = []
    for i, (s, e) in enumerate(zip(st, en)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8: jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), {a: {k: v[ii] for k, v in hit[a].items()} for a in AL}, 1000 + i))
    lg("size: %d stocks, 400 simulated breach series each" % len(jobs))
    with Pool(NW) as pool: res = dict(pool.map(sim_one, jobs, chunksize=8))
    T = ("unconditional coverage", "conditional coverage", "date terms"); C = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2)); OUT = {"note": "per stock, 2016-2024; under a correct VaR the breaches are independent Bernoulli draws at the nominal level; 400 simulated series per stock and level; predictions Z1-Z3 in the script header", "stocks": len(jobs)}
    for a in AL:
        row = {"true_size_at_the_asymptotic_5pct_critical_value": {t_: round(float(np.mean([res[k][a]["size"][j] for k in res])), 3) for j, t_ in enumerate(T)}, "median_simulated_5pct_critical_value": {t_: round(float(np.median([res[k][a]["crit"][j] for k in res])), 2) for j, t_ in enumerate(T)}, "asymptotic_critical_value": {t_: round(float(C[j]), 2) for j, t_ in enumerate(T)}, "share_of_stocks_rejected": {}}
        for m_ in F:
            ob = np.array([res[k][a]["obs"][m_] for k in res]); cr = np.array([res[k][a]["crit"] for k in res]); fin = np.isfinite(ob)
            row["share_of_stocks_rejected"][m_] = {t_: {"asymptotic": round(float(np.mean(np.where(fin[:, j], ob[:, j] > C[j], False))), 3), "simulated critical value": round(float(np.mean(np.where(fin[:, j], ob[:, j] > cr[:, j], False))), 3)} for j, t_ in enumerate(T)}
        OUT[str(a)] = row; lg("size %s%%: %s" % (100 * a, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, "backtest_size.json"), "w"), indent=1)

def rolling():
    nid, dd, typ, te0, y = load(); o = typ == 2; dm = dmf(dd); yr = (dd.astype("int64").astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970); K = ("GARCH-t", "GARCH-t with two multiples per stock", "the model"); CEN = {k: np.full(len(y), np.nan) for k in K}; SD = {k: np.full(len(y), np.nan) for k in K}; NU = {k: np.full(len(y), np.nan) for k in K}; NUM = {}
    k1f = lambda S, pre: float(optimize.minimize_scalar(lambda k: -float(ldens(y[pre & (typ == 1)] - S["mu"][pre & (typ == 1)], k * S["h"][pre & (typ == 1)], S["nu"][pre & (typ == 1)]).sum()), bounds=(0.5, 6.0), method="bounded").x)
    for Y in range(2016, 2025):
        te = yr >= Y; pre = ~te; G = stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = stage(y, typ, te, nid, None, 1.0); pB, JB, _ = event_clock(y, A["mu"], A["h"], A["nu"], nid, typ, pre, ([4.5, 0.13, 0.85], [7.0, 0.05, 0.90])); kB = k1f(A, pre)
        C = stage(y, typ, te, nid, JB, kB); pD, JD, _ = event_clock(y, C["mu"], C["h"], C["nu"], nid, typ, pre, (pB, [7.0, 0.05, 0.90])); kD = k1f(C, pre); vF = np.where(typ == 0, C["h"] + JD, np.where(typ == 1, kD * C["h"], C["h"])); m = yr == Y
        for k, (c, s_, n_) in zip(K, ((G["mu"], np.sqrt(G["v"]), G["nu"]), (A["mu"], np.sqrt(A["v"]), A["nu"]), (C["mu"], np.sqrt(vF), C["nu"]))): CEN[k][m] = c[m]; SD[k][m] = s_[m]; NU[k][m] = n_[m]
        NUM[str(Y)] = {"theta": round(pD[0], 2), "a": round(pD[1], 3), "b": round(pD[2], 3), "kappa_1": round(kD, 2), "median nu, the model": C["med"]["nu"], "median nu, GARCH-t": G["med"]["nu"]}; lg("rolling: forecasts for %d from data to %d: %s" % (Y, Y - 1, NUM[str(Y)]))
    te = te0 & np.isfinite(SD[K[2]]); OUT = {"note": "every model estimated again at the end of each year 2015-2023 on all data to that date (expanding window); each year's forecasts from the parameters of the year before; predictions U1-U4 in the script header", "scored_rows": int(te.sum()), "universe_numbers_by_forecast_year": NUM}
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); C3 = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2)); T = ("unconditional coverage", "conditional coverage", "date terms")
    for a in AL:
        V = {k: CEN[k] + SD[k] * tq(a, NU[k]) for k in K}; L = {k: pin(y, V[k], a) for k in K}; ref = L[K[0]]; rej = {k: [] for k in K}
        for s, e in zip(st, en):
            ii = np.arange(s, e)[te[s:e]]
            if len(ii) < 500 or (typ[ii] == 0).sum() < 8: continue
            X = np.column_stack([np.ones(len(ii)), typ[ii] == 0, typ[ii] == 1]).astype(float)
            for k in K: rej[k].append([float(t_[0]) for t_ in three((y[ii] <= V[k][ii])[None, :].astype(np.float64), X, a)])
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": round(100 * float((ref - L[k])[te].sum() / ref[te].sum()), 2), "DM": dm(ref - L[k], te)} for k in K[1:]}, "the model over the two-multiple GARCH-t": {"points_of_garch_t_loss": round(100 * float((L[K[1]] - L[K[2]])[te].sum() / ref[te].sum()), 2), "DM": dm(L[K[1]] - L[K[2]], te)},
                       "breach_pct": {k: {lab: round(100 * float((y <= V[k])[te & c_].mean()), 2) for lab, c_ in (("all days", np.ones(len(y), bool)), ("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days", o))} for k in K},
                       "share_of_stocks_rejected_at_5pct_asymptotic": {k: {t_: round(float(np.mean(np.where(np.isfinite(np.array(rej[k])[:, j]), np.array(rej[k])[:, j] > C3[j], False))), 3) for j, t_ in enumerate(T)} for k in K}, "stocks_tested": len(rej[K[0]])}
        lg("rolling %s%%: %s" % (100 * a, json.dumps(OUT[str(a)])))
    json.dump(OUT, open(os.path.join(OUTD, "updated_every_year.json"), "w"), indent=1)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("tail", "all"): tail()
    if what in ("size", "all"): size()
    if what in ("split", "all"): split()
    if what == "rolling": rolling()
