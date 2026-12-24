# r144: is the headline comparison the property of a few stocks, a few quarters, a lag length or a nominal test level?
#
# The paper's main numbers are pooled: the model lowers GARCH-t's quantile loss by 8.42% at 2.5% and 13.36% at 1% on
# the 1,830 stocks (Diebold-Mariano statistics of 14.9 and 14.8 from daily cross-sectional means with a Newey-West
# variance of 10 lags), and per-stock backtests at the 5% level reject GARCH-t for 87% of stocks on the calendar
# test and the model for 10.5%. Four things about those statements have not been checked, and each is a way the
# finding could be narrower than it reads:
#   A. the sum of losses weights volatile stocks more. Per stock: the model's gain over GARCH-t (1 - its loss / GARCH-t's
#      loss, 2016 to 2024), its distribution across stocks, the share of stocks with a gain, and the gain when every
#      stock's loss is first divided by its own mean GARCH-t loss (each stock weighted equally);
#   B. ten lags are shorter than the quarterly cycle of announcements. The same statistic with 21, 63, 126 and 252
#      lags, and the gain quarter by quarter (36 quarters): share of quarters with a gain, and a t-statistic from the
#      quarterly gains treated as independent;
#   C. where the gain is earned: the share of the all-day gain in quantile loss that comes from reaction days, days
#      after and ordinary days;
#   D. 1,830 tests at the 5% level reject about 90 true models. Per-stock p-values for the three backtests from 4,000
#      simulated breach series on the stock's own calendar (r124's statistics), and the share of stocks rejected when
#      the false discovery rate is held at 5% (Benjamini and Hochberg 1995), for GARCH-t, GARCH-t with two multiples
#      per stock, and the model.
# No model is estimated except the per-stock two-multiple GARCH-t (as in r130). Forecasts are those of r116 and r127.
#
# Known when this was written (2026-12-24): the pooled gains and statistics above; reaction-day gains of 61.5% and
# 73.9% of GARCH-t's loss on those days; with simulated 5% critical values (400 series) the calendar test rejects
# GARCH-t for 87.2% of stocks at 2.5%, the two-multiple GARCH-t for 23.8% and the model for 10.5%, and unconditional
# coverage rejects them for 22.1%, 23.3% and 24.1%. Nothing per stock, per quarter or with other lags has been
# computed for the model of r127.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  V1. A. The model has the lower loss for 88% to 97% of stocks at 2.5% and 85% to 96% at 1%. The median stock's gain
#      is 6% to 9% at 2.5% and 10% to 14% at 1%. With every stock weighted equally the gain is within 1.5 points of
#      the pooled 8.42% and 13.36%.
#  V2. B. The Diebold-Mariano statistic stays above 10 at both levels for every lag length. The model has the lower
#      loss in all 36 quarters at both levels, and the t-statistic from quarterly gains is above 8.
#  V3. C. Reaction days are 72% to 84% of the all-day gain at 2.5% and 75% to 88% at 1%; ordinary days 12% to 25%.
#  V4. D, calendar test at 2.5% with the false discovery rate at 5%: GARCH-t is rejected for 80% to 88% of stocks,
#      the two-multiple GARCH-t for 8% to 16%, the model for 1% to 5%.
#  V5. D, unconditional coverage at 2.5% with the false discovery rate at 5%: the model is rejected for 8% to 16% of
#      stocks and GARCH-t for 6% to 14%; the model is not rejected for fewer stocks than GARCH-t.
# What the outcome will mean: if V1 and V2 hold the headline is a statement about nearly every stock and every
# quarter. If V4 holds, the per-stock evidence against GARCH-t does not depend on the nominal level, and the model's
# remaining calendar rejections are within what chance allows. V5 is the model's known weakness (its level on
# ordinary days): if more than a tenth of stocks are still rejected with the false discovery rate controlled, the
# limit in the paper stands as written.
# NOTE ADDED AFTER THE RESULTS WERE SEEN (2026-12-24). The first pass graded V4 with a flaw in the design that the
# result exposed. With 4,000 simulated series the smallest p-value a stock can have is 1/4001 = 0.00025, and with
# 1,830 tests the Benjamini-Hochberg rule at 5% rejects the k smallest only if the k-th is at most k x 0.0000273.
# A cell with fewer than ten stocks at the floor can therefore show no rejection whatever the data say, and the
# model's calendar test is such a cell (0.0% of stocks at 5%, 0.5% at 10%). Cells with many rejections are not
# affected. The first-pass numbers are kept as they were, and a second pass is added below them: every stock with a
# p-value of 0.001 or less for the model or the two-multiple GARCH-t (any of the three tests, either level) is
# simulated again with 100,000 series (floor 0.00001) and the table recomputed. Expected before the second pass: the
# model's calendar rejections at 5% rise from 0.0% to between 0.2% and 0.8% of stocks, and no other cell moves by
# more than 0.5 points.
# Code test before the run, on synthetic breach series only (no forecast was scored): the p-value routine and the
# date handling; the dates of r116 turned out to be day counts and the quarter is computed accordingly.
# Usage: python tools/r144_headline_robustness.py   (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r144"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NS = int(os.environ.get("R144_SIMS", "4000")); NWK = int(os.environ.get("R144_WORKERS", "12")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
TN = ("unconditional coverage", "conditional coverage", "calendar test")
def nw(s, L):   # mean over its Newey-West standard error with L lags
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * np.mean(x[k:] * x[:-k])
    return float(s.mean() / math.sqrt(max(v / len(s), 1e-18)))
def pv_one(job):   # simulated p-values of the three statistics, per level and model
    key, r0, r1, hits, seed, ns = job; n = len(r0); X = np.column_stack([np.ones(n), r0, r1]); rng = np.random.default_rng(seed); out = {}
    for a in AL:
        sims = [[], [], []]
        for _ in range(ns // 400):
            H = (rng.random((400, n)) < a).astype(np.float64)
            for j, s in enumerate(T.three(H, X, a)): sims[j].append(s)
        sims = [np.concatenate(s) for s in sims]; out[a] = {}
        for k, h in hits[a].items():
            ob = [float(s[0]) for s in T.three(h[None, :].astype(np.float64), X, a)]
            out[a][k] = [float((1 + np.sum(sims[j][np.isfinite(sims[j])] >= ob[j])) / (1 + np.isfinite(sims[j]).sum())) if np.isfinite(ob[j]) else float("nan") for j in range(3)]
    return key, out
def bh(p, q=0.05):   # Benjamini-Hochberg: share of the finite p-values rejected with the false discovery rate at q
    p = np.sort(p[np.isfinite(p)]); m = len(p); ok = np.flatnonzero(p <= q * np.arange(1, m + 1) / m); return (ok[-1] + 1) / m if len(ok) else 0.0
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz"))
    nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); dm = T.dmf(dd)
    G, MD, SA = "GARCH-t", "the model", "GARCH-t with two multiples per stock"; F = {G: (mu, sig, nu), MD: (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float))}
    KD = (("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days", typ == 2)); dts = pd.to_datetime(dd, unit="D"); qtr = dts.year * 4 + dts.quarter - 1   # the dates of r116 are days since 1970-01-01
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (V1-V5)", "simulated breach series per stock and level": NS}
    Q = {a: {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()} for a in AL}
    for a in AL:
        Lg, Lm = M.pin(y, Q[a][G], a), M.pin(y, Q[a][MD], a); d = Lg - Lm; row = {}
        df = pd.DataFrame({"n": nid[te], "g": Lg[te], "m": Lm[te]}).groupby("n").agg(g=("g", "sum"), m=("m", "sum"), k=("g", "size")); df = df[df.k >= 500]; gi = 100 * (1 - df.m / df.g)
        w = np.zeros(int(nid.max()) + 1); w[df.index.values] = 1.0 / (df.g / df.k).values; ww = w[nid]; keep = te & (ww > 0)
        row["A, per stock"] = {"stocks": int(len(df)), "share with a gain, pct": R(100 * (gi > 0).mean(), 1), "gain, pct: 5th, 25th, 50th, 75th, 95th percentile": [R(x, 2) for x in np.percentile(gi, [5, 25, 50, 75, 95])], "mean of the per-stock gains, pct": R(gi.mean(), 2), "pooled gain, pct": R(100 * d[te].sum() / Lg[te].sum(), 2),
                               "gain with each stock's loss divided by its mean GARCH-t loss, pct (DM)": [R(100 * (d * ww)[keep].sum() / (Lg * ww)[keep].sum(), 2), dm(d * ww, keep)]}
        s = pd.Series(d[te]).groupby(dd[te]).mean().values; row["B, Diebold-Mariano statistic by lag length"] = {str(L): R(nw(s, L), 2) for L in (10, 21, 63, 126, 252)}
        dq = pd.DataFrame({"q": np.asarray(qtr)[te], "g": Lg[te], "d": d[te]}).groupby("q").agg(g=("g", "sum"), d=("d", "sum")); gq = 100 * dq.d / dq.g
        row["B, by quarter"] = {"quarters": int(len(gq)), "quarters with a gain": int((gq > 0).sum()), "gain, pct: lowest, median, highest": [R(gq.min(), 2), R(gq.median(), 2), R(gq.max(), 2)], "t-statistic of the mean quarterly gain": R(gq.mean() / (gq.std(ddof=1) / math.sqrt(len(gq))), 2)}
        row["C, share of the all-day gain, pct"] = {lab: R(100 * d[te & m].sum() / d[te].sum(), 1) for lab, m in KD}; row["C, share of GARCH-t's loss, pct"] = {lab: R(100 * Lg[te & m].sum() / Lg[te].sum(), 1) for lab, m in KD}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    st = T.stage(y, typ, te, nid, None, 1.0); F[SA] = (st["mu"], np.sqrt(st["v"]), st["nu"]); lg("the two-multiple GARCH-t refitted")
    hit = {a: {k: (y <= c + s * M.tq(a, v)) for k, (c, s, v) in F.items()} for a in AL}; cut = np.flatnonzero(np.diff(nid)) + 1; s_ = np.concatenate([[0], cut]); e_ = np.concatenate([cut, [len(y)]]); jobs = []
    for i, (s, e) in enumerate(zip(s_, e_)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8: jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), {a: {k: v[ii] for k, v in hit[a].items()} for a in AL}, 5000 + i, NS))
    lg("D: %d stocks, %d simulated series each" % (len(jobs), NS))
    with Pool(NWK) as pool: res = dict(pool.map(pv_one, jobs, chunksize=4))
    D = {"stocks": len(jobs)}
    for a in AL:
        D[str(a)] = {}
        for k in F:
            P = np.array([res[i][a][k] for i in res]); D[str(a)][k] = {t_: {"p below 0.05, pct of stocks": R(100 * np.nanmean(P[:, j] < 0.05), 1), "rejected with the false discovery rate at 5%, pct of stocks": R(100 * bh(P[:, j]), 1), "at 10%": R(100 * bh(P[:, j], 0.10), 1), "stocks with a statistic": int(np.isfinite(P[:, j]).sum())} for j, t_ in enumerate(TN)}
    OUT["D, per-stock backtests"] = D; lg("D: %s" % json.dumps(D))
    # ADDED AFTER THE RESULTS WERE SEEN (see the note in the header): a second pass with a finer p-value for the stocks near the floor
    NR = int(os.environ.get("R144_REFINE", "100000")); jb = {j[0]: j for j in jobs}; small = [i for i in res if any(np.nanmin(res[i][a][k]) <= 0.001 for a in AL for k in (MD, SA))]; lg("second pass: %d stocks, %d simulated series each" % (len(small), NR))
    with Pool(NWK) as pool: ref = dict(pool.map(pv_one, [jb[i][:4] + (9000000 + i, NR) for i in small], chunksize=1))
    res2 = dict(res); res2.update(ref); D2 = {"stocks simulated again": len(small), "simulated series for those stocks": NR}
    for a in AL:
        D2[str(a)] = {}
        for k in F:
            P = np.array([res2[i][a][k] for i in res2]); D2[str(a)][k] = {t_: {"p below 0.05, pct of stocks": R(100 * np.nanmean(P[:, j] < 0.05), 1), "rejected with the false discovery rate at 5%, pct of stocks": R(100 * bh(P[:, j]), 1), "at 10%": R(100 * bh(P[:, j], 0.10), 1), "stocks rejected at 5%": int(round(bh(P[:, j]) * np.isfinite(P[:, j]).sum())), "smallest p-value": R(np.nanmin(P[:, j]), 6)} for j, t_ in enumerate(TN)}
    OUT["D, second pass, added after the results were seen"] = D2; lg("D2: %s" % json.dumps(D2)); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
