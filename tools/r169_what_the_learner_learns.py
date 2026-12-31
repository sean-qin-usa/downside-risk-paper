# r169: what a flexible tail model learns, rung by rung, and how much of its lead a conventional model reproduces
# when it is given the same information.
#
# The question. When a machine-learning model improves a tail-risk forecast, what has it learned, and how much of
# its advantage is left once a conventional model has the same information and its known faults are repaired?
# Earlier runs answered parts of this on the 1,830 stocks: without the date pooled boosted trees gain 2.1% to 2.8%
# over GARCH-t and are breached on 22.7% of reaction days (r140); the date is worth three times that to them; given
# the date and the model's announcement variance the best trees gain 10.02% and 15.59% (2.5%, 1%) against the
# model's 8.42% and 13.36%; a leverage term takes the model to 9.26% and 14.51% (r157) and an extreme-value tail
# to 9.46% and 14.97% (r159). What has not been done on these stocks: (i) the same trees stacked on each
# conventional rung, so that what is left for them to learn is measured rung by rung; (ii) a conventional form
# that uses the trees' own five inputs, so that information is equal and only the functional form differs;
# (iii) the same ladder without the date; (iv) where on the calendar and after which shocks any remainder sits;
# (v) a ceiling on what any model can gain from those inputs (r90, so far on 200 stocks only).
#
# Design. Per stock the estimation sample is every day before 2016 and the test is 2016 to 2024, as everywhere.
# Three scales that carry the date differently:
#   g  GARCH-t (no date)                     m  the model (date, announcement variance, common level)
#   L  the model with a leverage term (r157's routine, estimated again; must reproduce r157's stored forecasts)
# and on each scale six forms of the quantile of the standardized return z:
#   own      the stock's Student-t quantile (the scale's own forecast)
#   EVT      a generalized Pareto tail fitted per stock to the largest tenth of its losses before 2016 (r125)
#   pooled   one number for all stocks: the empirical quantile of z over all stock-days before 2016
#   rule     the scale multiplied by exp(x'b), b from one least-squares regression of log|z| (floored at 0.02) on
#            the trees' own five inputs over all stock-days before 2016 (seven numbers: a constant, the log scale
#            less its pooled mean, the positive and the negative part of yesterday's z capped at 5, the logs of the
#            mean |z| of the last 5 days and of the standard deviation of z over the last 21, and the share of
#            down days in the last 5 less one half); then one pooled quantile of z / exp(x'b) ("rule, pooled") or
#            an extreme-value tail per stock on it ("rule, EVT"). A mean regression; no quantile is fitted.
#   trees    r140's pooled boosted trees for the quantile of z on those five inputs, same settings (they must
#            reproduce r140 on g and m).
# So on a given scale "trees against rule, pooled" holds the information and the pooling of the tail fixed and
# differs only in form (log-linear against trees, and a quantile that may change shape with the inputs).
# Also: GJR-GARCH with a skewed t and no date (r150's B1, fitted again) with the rule on its own five inputs, for
# the ladder without the date; and r140's stored trees on the robust scale (no date; calendar inputs; the model's
# announcement variance and calendar inputs: the best forecast so far).
# Days are grouped as in r159: reaction day; day after; ordinary days with a shock (|z| above 3 under the model
# with a leverage term) on one of the stock's previous ten days, firm-specific or market-wide (a date on which at
# least 10% of stocks have one); other ordinary days. The ceiling of r90: (1/2) kappa(a, nu) Var(E[log s | I]),
# with the variance from the rule and from boosted trees fitted to log|z| by squared loss, out of sample.
#
# Known when this was written (2026-12-31), gains over GARCH-t at 2.5% / 1%: GARCH-EVT 0.23 / 0.33; GJR with a
# skewed t 0.99 / 1.37; trees on GARCH-t's scale 2.07 / 2.44; trees on the robust scale 2.80 / 3.38; the model
# 8.42 / 13.36; the model with a leverage term 9.26 / 14.51, with an extreme-value tail 9.46 / 14.97; trees on the
# model's scale 9.71 / 15.15; the best trees 10.02 / 15.59, ahead of the model with a leverage term by 0.76 and
# 1.07 points (Diebold-Mariano 1.6 and 1.7); three quarters of the leverage term's gain falls in 2020. On the two
# 200-stock panels (r87, r90) a mean regression of log|z| used as a multiplier gained 1.50% and 0.72% where the
# flexible quantile models gained 1.1% to 1.8% and 1.0% to 1.2%, and past returns explained 0.8% and 0.4% of the
# variance of log|z| out of sample. The rule, trees on the scale with a leverage term, and every "pooled" form
# have not been run on these stocks. A code test on 40 stocks (R169_MAXN=40) was run after the predictions below
# were written and before this was committed; it scores nothing, but it prints the rule's coefficients and the
# median tail indices, and those were seen. The predictions were not changed. On those 40 stocks the coefficient
# on the log scale was -0.09 to -0.11 and the negative part of yesterday's z had the larger coefficient on
# GARCH-t's scale and the model's (0.061 and 0.063 against 0.039 and 0.034) and not on the scale with a leverage
# term (0.045 against 0.051), as L2 says; the coefficient on the log of the 21-day standard deviation was
# negative (-0.05 to -0.08) where L2 says positive, so that part of L2 is likely to fail.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2.5% unless a level is named; "points" are points of GARCH-t's loss over
# all scored days; DM is the Diebold-Mariano statistic on daily mean differences):
#  L1. Less is left for the trees on each rung. Trees stacked on the scale gain over the scale's own quantile
#      1.29 points on the model's scale (known) and between 0.65 and 1.15 on the scale with a leverage term (DM
#      above 3), where they gain 9.9% to 10.4% over GARCH-t.
#  L2. The rule has the signs of the earlier findings on all three scales: negative on the log scale (between
#      -0.15 and -0.02), positive on the log of the 21-day standard deviation of z (0.1 to 0.5). On GARCH-t's
#      scale and the model's the coefficient on the negative part of yesterday's z exceeds that on the positive
#      part, and on the scale with a leverage term that difference is less than half as large. Out of sample the
#      rule explains 0.3% to 1.5% of the variance of log|z| on each scale.
#  L3. Most of what the trees add is the rule. With one pooled quantile on both sides the rule gains 0.8 to 1.8
#      points on GARCH-t's scale, 0.5 to 1.3 on the model's and 0.3 to 0.9 on the scale with a leverage term, and
#      on each scale that is at least 55% of what the trees gain over the pooled quantile. On the scale with a
#      leverage term the trees stay ahead of the rule with a pooled quantile by 0.1 to 0.5 points (DM above 2).
#      One pooled quantile in place of the stock's own Student-t moves the loss by less than 0.3 points on the
#      model's scale and on the scale with a leverage term.
#  L4. The top. The model with a leverage term, the rule and a tail (pooled or by stock, the better) gains 9.7%
#      to 10.2% at 2.5% and 15.2% to 15.9% at 1%. Against the best trees so far (10.02%, 15.59%) it is within
#      0.35 points at 2.5% and 0.5 at 1% either way, with DM under 2 in absolute value at both levels, and it
#      reproduces at least 96% of their gain over GARCH-t at both levels.
#  L5. Without the date. The best conventional forecast without the date (GARCH-t or GJR with a skewed t, with the
#      rule) gains 1.7% to 2.7%, is behind the trees on the robust scale (2.80%) by less than 1.0 points, and
#      every forecast without the date is breached on more than 20% of reaction days. The rule alone on GARCH-t's
#      scale (pooled quantile) gains 1.0% to 2.0% over GARCH-t.
#  L6. Where the remainder is. On ordinary days after a firm-specific shock the trees on the scale with a leverage
#      term are ahead of that scale with an extreme-value tail by 0.10 to 0.35 points (DM above 3), and the rule
#      closes at least half of it. On reaction days the two differ by less than 0.03 points. On ordinary days
#      after a market-wide shock the conventional form with the rule is level with or ahead of the trees (DM for
#      the trees below 1).
#  L7. The ceiling. kappa at 2.5% is 2.2 to 2.8. On the scale with a leverage term the ceiling from boosted trees
#      fitted to log|z| is 0.3% to 1.2% of the loss, and the quantile trees' gain over the pooled quantile is
#      between 0.5 and 1.6 times it.
#  L8. What the trees do to the quantile is mostly the rule: over scored ordinary days the log of the trees'
#      standardized quantile and the rule's x'b have a correlation of 0.6 to 0.9 in absolute value on each scale.
# How it will be read. If L3 and L4 hold, the paper's answer is that nothing the learner learned from past returns
# needs a learner: given the date, a leverage term, a free tail and seven regression numbers a conventional model
# reproduces its forecast to within sampling error, and each piece has a name. If the trees stay ahead of the
# best conventional form by more than 0.5 points with DM above 2 (L4 fails on the trees' side), a remainder that
# belongs to the flexible form exists on these inputs; L6 then says where it is and the paper reports its size.
# If the rule reproduces less than half of the trees' gain on a scale (L3 fails), "a linear response to five
# summaries" is the wrong description of what they learn and the paper does not use it.
# Usage: python tools/r169_what_the_learner_learns.py
#        (needs r116rows, r127rows_wide, r140q and r157rows under data/panels/crsp_universe/, and gcc; R169_MAXN=40 for a code test)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import r124_three_checks as T
import r125_garch_evt as E5
import r127_common_level as C7
import r150_stronger_benchmark as G5
import r157_model_with_a_leverage_term as L7
import nvda_engine_case as C
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r169"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R169_MAXN", "0")); NW = int(os.environ.get("R169_WORKERS", "14")); WIN, ZS, BROAD, FLOOR, CAP = 10, 3.0, 0.10, 0.02, 5.0; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
G = {}; POOLS = {}
RULE = ["constant", "log scale less its pooled mean", "positive part of yesterday's z", "negative part of yesterday's z", "log mean |z| of the last 5 days", "log standard deviation of z over the last 21 days", "share of down days in the last 5, less one half"]
def kappa(a, nu): k = np.sqrt(nu / (nu - 2)); x = stats.t.ppf(a, nu); q = x / k; f = k * stats.t.pdf(x, nu); EL = (1 / k) * stats.t.pdf(x, nu) * (nu + x * x) / (nu - 1); return q * q * f / EL
def design(F, lbar):   # F: the trees' five inputs by row (log scale, yesterday's z, mean |z| of 5 days, standard deviation of z over 21, share of down days in 5)
    F = F.astype(float); zl = np.clip(F[:, 1], -CAP, CAP); return np.column_stack([np.ones(len(F)), F[:, 0] - lbar, np.maximum(zl, 0), np.maximum(-zl, 0), np.log(np.maximum(F[:, 2], 0.05)), np.log(np.maximum(F[:, 3], 0.05)), F[:, 4] - 0.5])
def feat(i):
    m = slice(G["S"][i], G["S"][i + 1]); y = G["y"][m]; o = {}
    for lab, (mu_, sc) in G["SC"].items(): df = C.feats(y, sc[m], mu_[m]); o[lab] = np.column_stack([df[C.ZX].values, df["z"].values]).astype(np.float32)
    return o
def tail(job): key, z = job; return key, E5.gpd(z)
def fit_job(a):
    key, t = a; X, z, Xte = POOLS[key]; h = HistGradientBoostingRegressor(random_state=0, **C.HGB) if t is None else HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **C.HGB)
    return key, t, h.fit(X, z).predict(Xte).astype(np.float32)
if __name__ == "__main__":
    ALIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K7 = np.load(os.path.join(UD, "r157rows.npz")); TQ = np.load(os.path.join(UD, "r140q.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7 = (W[k].astype(float) for k in ("v", "mu", "nu")); lev7 = [K7["lev_%d" % li].astype(float) for li in (0, 1)]
    if MAXN: keep = nid < MAXN; nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7)); lev7 = [c[keep] for c in lev7]
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; D = (y, typ, te, nid, cut); N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; dm = T.dmf(dd); nte = int(te.sum()); FULL = not MAXN
    Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0)
    with Pool(NW) as pool: S0 = L7.routine(D, Clock, False, None, pool); S1 = L7.routine(D, Clock, True, S0["X"], pool)
    lg("the model with a leverage term estimated again (gamma %.4f, kappa_1 %.3f)" % (S1["p5"][3], S1["k5"]))
    if FULL:
        for li, a in enumerate(AL): dev = float(np.quantile(np.abs((S1["mu"] + np.sqrt(S1["v"]) * M.tq(a, S1["nu"]))[te] / lev7[li][te] - 1), 0.999)); assert dev < 1e-3, "r157's stored forecast is not reproduced (%.5f)" % dev
        lg("r157's stored forecasts reproduced")
    T.NW = NW; B1 = G5.fit(y, te, nid, np.ones(len(y))); lg("GJR with a skewed t and no date fitted: %s" % json.dumps(B1["med"]))
    SCL = {"g": (mu, sig, nu), "m": (mu7, np.sqrt(v7), nu7), "L": (S1["mu"], np.sqrt(S1["v"]), S1["nu"]), "k": (B1["mu"], np.sqrt(B1["v"]), B1["nu"])}; NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term", "k": "GJR with a skewed t, no date"}; TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": "trees on the scale of the model with a leverage term"}
    G.update(S=cut, y=y, SC={k: (np.broadcast_to(v[0], y.shape), v[1]) for k, v in SCL.items()})
    with Pool(NW) as pool: res = pool.map(feat, range(N), chunksize=4)
    FE = {lab: np.concatenate([o[lab] for o in res]) for lab in SCL}; del res; lg("%d stocks, %d stock-days, %d scored: inputs built on four scales" % (N, len(y), nte))
    # the rule: one least-squares regression of log|z| on the trees' five inputs, per scale, on rows before 2016
    RU = {}; ZS_ = {}; OKP = {}
    for lab in SCL:
        F = FE[lab]; X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar = float(X5[ok, 0].astype(float).mean()); Dm = design(np.where(fin[:, None], X5, 0.0), lbar); lz = np.log(np.maximum(np.abs(z), FLOOR)); b = np.linalg.lstsq(Dm[ok], lz[ok], rcond=None)[0]; f = np.where(fin, Dm @ b, np.nan); c = float(f[ok].mean()); f = np.where(fin, f - c, 0.0)
        tt = te & fin; yt = lz[tt]; mt = f[tt] - f[tt].mean(); cov = float(np.mean(mt * (yt - yt.mean()))); ev = 2 * cov - float(mt.var()); RU[lab] = dict(b=b, f=f, lz=lz, fin=fin, cov=cov, ev=ev, vy=float(yt.var()), miss=int((te & ~fin).sum())); ZS_[lab] = z; OKP[lab] = ok
        POOLS[lab] = (X5[ok], F[ok, 5], X5[te]); POOLS["lz_" + lab] = (X5[ok], lz[ok].astype(np.float32), X5[te])
    lg("the rule fitted on four scales: %s" % json.dumps({NM[l]: [R(x, 4) for x in RU[l]["b"]] for l in SCL}))
    jobs = [((lab, kind, i), (ZS_[lab] / (np.exp(RU[lab]["f"]) if kind else 1.0))[s:e][pre[s:e]]) for lab in SCL for kind in (0, 1) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))]
    with Pool(NW) as pool: TL = dict(pool.map(tail, jobs, chunksize=32))
    PT = {(lab, kind): np.array([TL[(lab, kind, i)] for i in range(N)]) for lab in SCL for kind in (0, 1)}; lg("extreme-value tails fitted: median tail index %s" % json.dumps({NM[l]: [R(np.median(PT[(l, 0)][:, 0])), R(np.median(PT[(l, 1)][:, 0]))] for l in SCL}))
    with Pool(min(NW, 9)) as pool: fitted = pool.map(fit_job, [(k, t) for k in ("g", "m", "L") for t in AL] + [("lz_" + k, None) for k in ("g", "m", "L")], chunksize=1)
    ZQ = {(k, t): q for k, t, q in fitted}; lg("trees fitted")
    # days after a shock, as in r159 (from the model with a leverage term; uses returns up to the day before)
    zL = ZS_["L"]; shock = np.abs(zL) > ZS; cnt = pd.Series(shock).groupby(dd).mean(); sb = shock & np.isin(dd, cnt[cnt >= BROAD].index.values); sf = shock & ~sb
    def after(flag): c = np.concatenate([[0], np.cumsum(flag.astype(np.int64))]); idx = np.arange(len(flag)); lo = np.maximum(idx - WIN, cut[:-1][nid]); return (c[idx] - c[lo]) > 0
    aB = after(sb) & ro; aF = after(sf) & ro & ~aB; aN = ro & ~(aB | aF); yr = dd.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970; y20 = yr == 2020; ALLD = np.ones(len(y), bool)
    GRP = (("all days", ALLD), ("reaction days", r0), ("day after", r1), ("ordinary days", ro), ("ordinary days after a firm-specific shock", aF), ("ordinary days after a market-wide shock", aB), ("other ordinary days", aN)); PER = (("all years", ALLD), ("2020", y20), ("other years", ~y20))
    full = lambda q: (lambda x: (x.__setitem__(te, q), x)[1])(np.full(len(y), np.nan))
    OUT = {"universe": "the 1,830 stocks and rows of r116; every form estimated on days before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header (L1-L8)", "stocks": N, "stock-days before 2016 in the pooled fits": {NM[l]: int(OKP[l].sum()) for l in SCL}, "stock-days scored": nte, "scored rows where an input is missing (the rule is switched off there)": {NM[l]: RU[l]["miss"] for l in SCL}, "tree settings": C.HGB, "inputs": C.ZX, "the rule's terms": RULE,
           "share of scored days, pct": {g: R(100 * m_[te].mean(), 2) for g, m_ in GRP[1:]}, "the rule's coefficients": {NM[l]: {RULE[j]: R(RU[l]["b"][j], 4) for j in range(7)} for l in SCL}}
    if MAXN:
        ok_ = all(np.isfinite(ZQ[k]).all() for k in ZQ) and all(np.isfinite(RU[l]["f"]).all() for l in SCL) and all(np.isfinite(PT[k]).all() for k in PT); lg("code test on %d stocks: every forecast finite %s; nothing is scored" % (MAXN, ok_)); sys.exit(0)
    SAVE = dict(vL=S1["v"].astype(np.float32), muL=S1["mu"].astype(np.float32), nuL=S1["nu"].astype(np.float32), hL=S1["h"].astype(np.float32), clockL=np.array(S1["X"]["S"], float), p5L=np.array(S1["p5"], float), k5L=np.array([S1["k5"]]), aF=aF, aB=aB, **{"rule_" + l: RU[l]["f"].astype(np.float32) for l in SCL}, vK=B1["v"].astype(np.float32), muK=B1["mu"].astype(np.float32), nuK=B1["nu"].astype(np.float32), lamK=B1["lam"].astype(np.float32))
    for li, a in enumerate(AL):
        Q = {}; o = {}
        for lab, (mu_, sc, nu_) in SCL.items():
            n0 = NM[lab]; z = ZS_[lab]; mlt = np.exp(RU[lab]["f"]); okp = OKP[lab]; qP = float(np.quantile(z[okp], a)); qR = float(np.quantile((z / mlt)[okp], a))
            Q[n0] = mu_ + sc * (G5.sk_ppf(a, B1["nu"], B1["lam"]) if lab == "k" else M.tq(a, nu_)); Q[n0 + ", extreme-value tail by stock"] = mu_ + sc * PT[(lab, 0)][nid, 4 + 2 * li]; Q[n0 + ", one pooled quantile"] = mu_ + sc * qP
            Q[n0 + ", the rule and one pooled quantile"] = mu_ + sc * mlt * qR; Q[n0 + ", the rule and an extreme-value tail by stock"] = mu_ + sc * mlt * PT[(lab, 1)][nid, 4 + 2 * li]
            if lab in TN: Q[TN[lab]] = full(mu_[te] + sc[te] * ZQ[(lab, a)]); SAVE["q_%s_%d" % (lab, li)] = Q[TN[lab]][te].astype(np.float32)
            o.setdefault("pooled quantiles of z before 2016: plain, after the rule", {})[n0] = [R(qP, 4), R(qR, 4)]
        TB, TBC, TJ = "trees on the robust scale", "trees on the robust scale, calendar inputs", "trees on the robust scale with the model's announcement variance, calendar inputs"
        for k in (TB, TBC, TJ): Q[k] = full(TQ["%s|%s" % (k, a)].astype(float))
        L = {k: M.pin(y, q, a) for k, q in Q.items()}; tot = L["GARCH-t"][te].sum(); K = list(Q)
        pts = lambda k1, k2, m=ALLD: [R(100 * (L[k2] - L[k1])[te & m].sum() / tot, 3), dm(L[k2] - L[k1], te & m)]   # k1 ahead of k2 on rows m: points of GARCH-t's loss over all scored days, Diebold-Mariano on those rows
        o["gain over GARCH-t, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (1 - L[k][te].sum() / tot), 2), dm(L["GARCH-t"] - L[k], te)] for k in K[1:]}
        o["breach, pct"] = {k: {g: R(100 * (y <= Q[k])[te & m_].mean(), 2) for g, m_ in GRP} for k in K}
        LAD = {}
        for lab in ("g", "m", "L", "k"):
            n0 = NM[lab]; E_, P_, RP, RE = (n0 + s for s in (", extreme-value tail by stock", ", one pooled quantile", ", the rule and one pooled quantile", ", the rule and an extreme-value tail by stock"))
            st = {"an extreme-value tail by stock in place of the scale's own quantile": (E_, n0), "one pooled quantile in place of the scale's own quantile": (P_, n0), "the rule, one pooled quantile on both sides": (RP, P_), "the rule, an extreme-value tail by stock on both sides": (RE, E_)}
            if lab in TN: st.update({"trees ahead of the scale's own quantile": (TN[lab], n0), "trees ahead of one pooled quantile": (TN[lab], P_), "trees ahead of the rule with one pooled quantile": (TN[lab], RP), "trees ahead of the rule with an extreme-value tail by stock": (TN[lab], RE)})
            LAD[n0] = {s: {g: pts(k1, k2, m_) for g, m_ in GRP} for s, (k1, k2) in st.items()}
            if lab in TN: LAD[n0]["share of the trees' gain over one pooled quantile that the rule reproduces, pct"] = R(100 * (L[P_] - L[RP])[te].sum() / (L[P_] - L[TN[lab]])[te].sum(), 1)
        o["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"] = LAD
        ML_ = NM["L"]; CONV = (ML_ + ", extreme-value tail by stock", ML_ + ", the rule and one pooled quantile", ML_ + ", the rule and an extreme-value tail by stock")
        o["the top: a forecast with trees ahead of a conventional one, points (Diebold-Mariano), by period and kind of day"] = {"%s | %s" % (k1, k2): {p: {g: pts(k1, k2, pm & m_) for g, m_ in GRP} for p, pm in PER} for k1 in (TJ, TN["L"]) for k2 in CONV}
        o["the top: the best trees so far ahead of the trees on the scale of the model with a leverage term"] = {p: pts(TJ, TN["L"], pm) for p, pm in PER}
        o["the top: share of the best trees' gain over GARCH-t that each conventional form reproduces, pct"] = {k2: R(100 * (tot - L[k2][te].sum()) / (tot - L[TJ][te].sum()), 1) for k2 in CONV}
        ND = ("GARCH-t, the rule and one pooled quantile", "GARCH-t, the rule and an extreme-value tail by stock", NM["k"], NM["k"] + ", the rule and one pooled quantile", NM["k"] + ", the rule and an extreme-value tail by stock")
        o["without the date: trees ahead of a conventional forecast, points (Diebold-Mariano), by kind of day"] = {"%s | %s" % (k1, k2): {g: pts(k1, k2, m_) for g, m_ in GRP} for k1 in (TN["g"], TB) for k2 in ND}
        CE = {}
        for lab in ("g", "m", "L"):
            n0 = NM[lab]; nu_ = SCL[lab][2]; kp = float(np.mean(kappa(a, nu_[cut[:-1]]))); ru = RU[lab]; tt = te & ru["fin"]; mh = full(ZQ[("lz_" + lab, None)].astype(float)); yt = ru["lz"][tt]; mt = mh[tt] - mh[tt].mean(); covT = float(np.mean(mt * (yt - yt.mean()))); evT = 2 * covT - float(mt.var()); LP = L[n0 + ", one pooled quantile"][te].sum()
            zq = ZQ[(lab, a)].astype(float); om = ro[te] & (zq < 0); cr = float(np.corrcoef(np.log(-zq[om]), ru["f"][te][om])[0, 1])
            CE[n0] = {"kappa, mean over stocks": R(kp), "share of the variance of log|z| explained out of sample, pct: the rule, boosted trees": [R(100 * ru["ev"] / ru["vy"], 3), R(100 * evT / ru["vy"], 3)], "ceiling, pct of the loss with one pooled quantile: from the rule (covariance), from boosted trees (covariance), from boosted trees (explained variance, lower)": [R(50 * kp * ru["cov"], 3), R(50 * kp * covT, 3), R(50 * kp * evT, 3)],
                      "realized, pct of the loss with one pooled quantile: the rule, the quantile trees": [R(100 * (LP - L[n0 + ", the rule and one pooled quantile"][te].sum()) / LP, 3), R(100 * (LP - L[TN[lab]][te].sum()) / LP, 3)], "correlation over scored ordinary days of the log of the trees' standardized quantile with the rule's x'b": R(cr)}
        o["the ceiling and what the trees do"] = CE; OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)[:6000]))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); np.savez_compressed(os.path.join(UD, "r169rows.npz"), **SAVE); lg("wrote the result file and the stored rows")   # licensed returns behind the rows: they stay in data/
