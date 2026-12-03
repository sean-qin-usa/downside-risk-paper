# r130: the remaining statistics of the model with the common level (r127, second run, daily clocks re-estimated),
# for the tables that until now reported the model of r122.
#
# No model is estimated here except the per-stock two-multiple GARCH-t (stage A of r122, as in r124), which is needed
# as a comparison. Everything else is computed from forecasts that already exist: GARCH-t (r116), the model of r122,
# the model of r127. On the 1,830 stocks, 2016 to 2024, parameters from before 2016:
#   A. log predictive density and the joint loss for VaR and ES (FZ0), each model against GARCH-t and r127 against r122;
#   B. the model's conditional probabilities that GARCH-t's VaR is breached, F((q_t - mu) / sqrt(v_t)), averaged over
#      reaction days, days after, days 2 to 10 after and later ordinary days, against what happened; and their rank
#      correlation with realized breach rates across the stocks with at least 20 test reaction days (r117's cell E);
#   C. the three per-stock backtests with critical values simulated for each stock's calendar (r124's routine);
#   D. the announcement variance relative to the daily clock, and the mean squared standardized surprise by kind of day;
#   E. the model of r127 against the per-stock two-multiple GARCH-t.
#
# Written on 2026-12-03 with r127 known (gain 8.42% and 13.36%; breached on 2.54% and 1.00% of reaction days; with
# asymptotic critical values the date test rejects it for 11.9% and 13.1% of stocks and unconditional coverage for
# 25.2% and 26.2%). EXPECTATIONS, WRITTEN BEFORE THE RUN:
#  M1. B: with the level, the model's probabilities for GARCH-t's VaR on reaction days average within 1.0 point of
#      the realized 22.3% at 2.5% and within 1.5 points of the realized 17.0% at 1% (r122's firm-level probabilities
#      and the pooled multiples of r117 were 0.7 and 1.6 points below). The rank correlation across stocks is at
#      least 0.71 at 2.5%, the value for r122.
#  M2. C: with simulated critical values the date test rejects the model of r127 for 8% to 12% of stocks at 2.5% and
#      unconditional coverage for 22% to 26%.
#  M3. A: in the joint loss the model of r127 is ahead of the model of r122 with a Diebold-Mariano statistic above 3
#      at both levels.
# Usage: python tools/r130_model_summary.py   (needs r116rows.npz, r122rows.npz, r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r130"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
Fs = lambda x, nu: stats.t.cdf(x * np.sqrt(nu / (nu - 2)), nu)
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); B = np.load(os.path.join(UD, "r122rows.npz")); RW = os.environ.get("R130_ROWS", "r127rows_wide.npz"); W = np.load(os.path.join(UD, RW));   # R130_ROWS=r134rows.npz: the model with the day-after share (r136); it is then the model labelled "of r127" in the output
    nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; dm = T.dmf(dd)
    G, M2, M7, SA = "GARCH-t", "the model of r122", "the model of r127", "GARCH-t with two multiples per stock"; F = {G: (mu, sig, nu), M2: (B["mu"].astype(float), np.sqrt(B["v"].astype(float)), B["nu"].astype(float)), M7: (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float))}; H = {M2: B["h"].astype(float), M7: W["h"].astype(float)}
    st = T.stage(y, typ, te, nid, None, 1.0); F[SA] = (st["mu"], np.sqrt(st["v"]), st["nu"]); lg("stage A refitted"); K = list(F); OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "expectations_written_before_run": "see the script header (M1-M3)"}
    # A
    LS = {k: M.ldens(y - c, s ** 2, v) for k, (c, s, v) in F.items()}; OUT["A, log predictive density 2016-2024"] = {k: {"over GARCH-t": R((LS[k] - LS[G])[te].mean(), 4), "DM": dm(LS[k] - LS[G], te)} for k in K[1:]}; OUT["A, log predictive density 2016-2024"]["r127 over r122"] = {"difference": R((LS[M7] - LS[M2])[te].mean(), 5), "DM": dm(LS[M7] - LS[M2], te)}
    # D
    OUT["D, announcement variance over the daily clock on reaction days"] = {k: {p_: {"median": R(np.median(((F[k][1] ** 2 - H[k]) / H[k])[m_ & r0]), 2), "quartiles": [R(q, 2) for q in np.quantile(((F[k][1] ** 2 - H[k]) / H[k])[m_ & r0], [0.25, 0.75])], "mean of v / h": R((F[k][1] ** 2 / H[k])[m_ & r0].mean(), 2)} for p_, m_ in (("before 2016", pre), ("2016-2024", te))} for k in (M2, M7)}
    OUT["D, mean squared standardized surprise"] = {k: {p_ + ", " + lab: R((((y - F[k][0]) / F[k][1]) ** 2)[m_ & c_].mean()) for p_, m_ in (("before 2016", pre), ("2016-2024", te)) for lab, c_ in (("reaction days", r0), ("day after", r1), ("ordinary days", o))} for k in (M2, M7, SA)}
    since = np.full(len(y), 10 ** 6); last = -10 ** 9; prev = -1   # trading days since the stock's last reaction day
    idx = np.arange(len(y)); pos0 = np.where(r0, idx, -1); new = np.r_[True, nid[1:] != nid[:-1]]; start = np.maximum.accumulate(np.where(new, idx, 0)); lastr = np.maximum.accumulate(np.where(r0, idx, -1)); since = np.where(lastr >= start, idx - lastr, 10 ** 6)
    for a in AL:
        Q = {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()}; E = {k: c + s * tes(a, v) for k, (c, s, v) in F.items()}; L = {k: M.pin(y, Q[k], a) for k in K}; ref = L[G]; tot = ref[te].sum(); row = {}
        row["gain_over_garch_t_pct"] = {k: {"gain": R(100 * (ref - L[k])[te].sum() / tot, 2), "DM": dm(ref - L[k], te)} for k in K[1:]}; row["E, the model of r127 over the per-stock two-multiple GARCH-t, points of GARCH-t's loss"] = {"points": R(100 * (L[SA] - L[M7])[te].sum() / tot, 2), "DM": dm(L[SA] - L[M7], te)}; row["the model of r122 over the per-stock two-multiple GARCH-t"] = {"points": R(100 * (L[SA] - L[M2])[te].sum() / tot, 2), "DM": dm(L[SA] - L[M2], te)}
        row["breach_pct"] = {k: {lab: R(100 * (y <= Q[k])[te & c_].mean(), 2) for lab, c_ in (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))} for k in K}
        okz = te & np.all([(Q[k] < 0) & (E[k] < 0) for k in K], axis=0); Z = {k: fz0(y, np.minimum(Q[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in K}; row["A, fz0"] = {"rows_used_share": R(okz.sum() / te.sum(), 5), "mean_loss": {k: R(Z[k][okz].mean(), 4) for k in K}, "DM against GARCH-t": {k: dm(Z[G] - Z[k], okz) for k in K[1:]}, "DM r127 against r122": dm(Z[M2] - Z[M7], okz), "DM r127 against the per-stock two-multiple GARCH-t": dm(Z[SA] - Z[M7], okz)}
        hit = (y <= Q[G]).astype(float); aft = te & o & (since >= 2) & (since <= 10); far = te & o & (since > 10); pb = {}
        for k in (M2, M7):
            c, s, v = F[k]; p = Fs((Q[G] - c) / s, v); df = pd.DataFrame({"n": nid[te & r0], "h": hit[te & r0], "p": p[te & r0]}).groupby("n").agg(h=("h", "mean"), p=("p", "mean"), k=("h", "size")); df = df[df.k >= 20]
            pb[k] = {"reaction days": R(100 * p[te & r0].mean(), 2), "day after": R(100 * p[te & r1].mean(), 2), "days 2 to 10 after": R(100 * p[aft].mean(), 2), "later ordinary days": R(100 * p[far].mean(), 2), "rank correlation across stocks": R(stats.spearmanr(df.p, df.h)[0]), "slope of realized on predicted": R(np.polyfit(df.p, df.h, 1)[0], 2), "stocks": int(len(df))}
        row["B, predicted breach rate of GARCH-t's VaR, pct"] = pb; row["B, realized"] = {"reaction days": R(100 * hit[te & r0].mean(), 2), "day after": R(100 * hit[te & r1].mean(), 2), "days 2 to 10 after": R(100 * hit[aft].mean(), 2), "later ordinary days": R(100 * hit[far].mean(), 2)}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    # C
    hitm = {a: {k: (y <= c + s * M.tq(a, v)) for k, (c, s, v) in F.items()} for a in AL}; cut = np.flatnonzero(np.diff(nid)) + 1; s_ = np.concatenate([[0], cut]); e_ = np.concatenate([cut, [len(y)]]); jobs = []
    for i, (s, e) in enumerate(zip(s_, e_)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8: jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), {a: {k: v[ii] for k, v in hitm[a].items()} for a in AL}, 1000 + i))
    with Pool(T.NW) as pool: res = dict(pool.map(T.sim_one, jobs, chunksize=8))
    TN = ("unconditional coverage", "conditional coverage", "date terms"); C95 = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2)); OUT["C, share of stocks rejected at 5%"] = {"stocks": len(jobs)}
    for a in AL:
        OUT["C, share of stocks rejected at 5%"][str(a)] = {}
        for m_ in F:
            ob = np.array([res[k][a]["obs"][m_] for k in res]); cr = np.array([res[k][a]["crit"] for k in res]); fin = np.isfinite(ob); OUT["C, share of stocks rejected at 5%"][str(a)][m_] = {t_: {"asymptotic": R(np.mean(np.where(fin[:, j], ob[:, j] > C95[j], False))), "simulated critical value": R(np.mean(np.where(fin[:, j], ob[:, j] > cr[:, j], False)))} for j, t_ in enumerate(TN)}
    lg("C: %s" % json.dumps(OUT["C, share of stocks rejected at 5%"])); OUT["rows of the model labelled r127"] = RW; json.dump(OUT, open(os.path.join(OUTD, "universe.json" if RW == "r127rows_wide.npz" else "universe_day_after.json"), "w"), indent=1); lg("wrote the result file")
