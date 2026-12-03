# r137: why does the test of unconditional coverage reject the model for a quarter of stocks?
#
# The model's 2.5% VaR is breached on 2.54% of ordinary days pooled over the 1,830 stocks, which is right. Stock by
# stock the test of unconditional coverage rejects it for 24% of stocks with simulated critical values (r130), and
# GARCH-t for 22%; estimating again every year leaves 22% (r124, firm-only case, asymptotic). The paper lists this as
# a limit without a cause. Two causes are possible and they call for different remedies. Shape: a symmetric
# Student-t does not fit a stock's left tail, the misfit is a property of the stock, and it would show in the
# estimation sample and persist. Drift: the level of a stock's ordinary variance moves after the parameters are
# fixed and a GARCH with a fixed intercept follows it only part of the way. Everything here is on the model's saved
# rows (r127, both terms, daily clocks re-estimated), ordinary days unless stated; nothing is re-estimated.
#
# PART 1, diagnosis, no fitting, per stock on ordinary days:
#   A. the share of stocks for which unconditional coverage is rejected in the estimation sample (asymptotic);
#   B. the rank correlation across stocks of the breach rate before 2016 with the breach rate in 2016 to 2024, and
#      of the breach rate in 2016 to 2019 with that in 2020 to 2024;
#   C. the rank correlation across stocks of the breach rate in 2016 to 2024 with the log ratio of the stock's mean
#      squared ordinary-day surprise in 2016 to 2024 to the same before 2016.
# PART 2, four remedies that use only past data, applied to ordinary days and the day after (the reaction day keeps
# the model's announcement variance and Student-t quantile, so the announcement variance is never rescaled):
#   Q1  the stock's own empirical quantile of standardized ordinary-day surprises before 2016, fixed (filtered
#       historical simulation with the model's variance);
#   Q2  the same quantile over the stock's last 1,000 ordinary days, moving forward through the test period;
#   L250, L750  the daily clock times the stock's mean squared standardized surprise over its last 250 (750)
#       ordinary days, relative to its mean before 2016 (the correction of r118 and r135, on the clock).
# Scored 2016 to 2024: the three per-stock tests with simulated critical values as in r130, pooled breach rates by
# day type, and quantile loss against the model.
#
# Written on 2026-12-03 with every result to r136 known (among them: on the 1,413 stocks of r135 the 250-day
# correction moved the model's pooled ordinary-day breach rate from 2.64% to 2.84%, and applied to GARCH-t it cost
# 2.2% of its loss in r118). After the predictions were written and before the full run, a 25-stock test of the
# code was seen (unconditional coverage rejected for 4 of the 25 in the estimation sample); nothing was changed.
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  H1. A: in the estimation sample unconditional coverage is rejected for 4% to 9% of stocks at 2.5%.
#  H2. It is drift and not shape. B: the rank correlation of the breach rate before 2016 with the rate after is
#      below 0.15 at 2.5%. C: the rank correlation of the rate in 2016 to 2024 with the log change in the stock's
#      ordinary variance is above 0.35.
#  H3. Q1 leaves the share of stocks rejected by unconditional coverage (simulated critical values, 2.5%) within 3
#      points of the model's.
#  H4. Q2 lowers it to between 12% and 19%, L250 to between 8% and 15%, L750 to between 12% and 19%.
#  H5. The remedies cost loss: L250 raises the loss over all days by 1.0 to 2.5 points of GARCH-t's loss at 2.5%
#      and L750 by 0.2 to 1.2; Q2 moves it by less than 0.3 points either way. Pooled over ordinary days the 2.5%
#      VaR is breached on 2.7% to 2.95% with L250 and on 2.45% to 2.65% with Q2.
#  H6. The date test is unaffected: with every remedy it rejects for 8% to 13% of stocks (the model: 10.5%).
# How to read it. If H2 and H4 hold and H3 holds, the rejections are drift in each stock's level, which has nothing
# to do with the calendar and which a model fixed in 2015 cannot follow; the paper says so and reports what tracking
# costs. If Q1 removes them, the cause is the shape of the tail and the paper should use an empirical quantile. If
# no remedy brings the share under 20%, the cause stays unknown and the limit stands as written.
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-03; no predictions). The moving quantile Q2 removed the rejections (3%
# of stocks in place of 24%) at no cost in loss, which H4 had not expected, and the fixed quantile and the level
# corrections did not. Three more columns, to see whether that is robust and what it says about the test:
#   Q2 with windows of 500 and of 2,000 ordinary days;
#   GARCH-t with the same moving quantile (its own standardized residuals over the last 1,000 days, all days, since
#   it has no day types): if it then passes unconditional coverage while its VaR is still breached on a fifth of
#   reaction days, the test is passed or failed for reasons that have nothing to do with the calendar.
# Usage: python tools/r137_coverage_by_stock.py   (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.environ.get("R137_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r137"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; mx = int(os.environ.get("R137_MAXN", "1000000")); keep = nid < mx; nid, dd, typ, te = nid[keep], dd[keep], typ[keep], te[keep]
    y, sig, mu0, nu0 = (Z[k][keep].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k][keep].astype(float) for k in ("v", "mu", "nu", "h")); pre = ~te; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd); N = int(nid.max()) + 1; z = (y - mu) / np.sqrt(v); yr = pd.to_datetime(dd.astype("int64"), unit="D").year.values
    OUT = {"universe": "the 1,830 stocks and rows of r116 and r127; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (H1-H6)", "stocks": N}
    # ---- part 1
    rate = lambda hit, m: np.bincount(nid[m], hit[m].astype(float), N) / np.maximum(np.bincount(nid[m], minlength=N), 1); cnt = lambda m: np.bincount(nid[m], minlength=N); sp = lambda a_, b_, ok: R(stats.spearmanr(a_[ok], b_[ok])[0])
    lv = np.log((np.bincount(nid[o & te], ((y - mu) ** 2)[o & te], N) / np.maximum(cnt(o & te), 1)) / (np.bincount(nid[o & pre], ((y - mu) ** 2)[o & pre], N) / np.maximum(cnt(o & pre), 1))); lz = np.log((np.bincount(nid[o & te], (z ** 2)[o & te], N) / np.maximum(cnt(o & te), 1)) / (np.bincount(nid[o & pre], (z ** 2)[o & pre], N) / np.maximum(cnt(o & pre), 1)))
    ok = (cnt(o & pre) >= 1000) & (cnt(o & te) >= 500); ok2 = ok & (cnt(o & te & (yr <= 2019)) >= 400) & (cnt(o & te & (yr >= 2020)) >= 400); cut = np.flatnonzero(np.diff(nid)) + 1; s_ = np.concatenate([[0], cut]); e_ = np.concatenate([cut, [len(y)]]); D1 = {}
    for a in AL:
        hit = y <= mu + np.sqrt(v) * M.tq(a, nu); bp, bt, b1, b2 = rate(hit, o & pre), rate(hit, o & te), rate(hit, o & te & (yr <= 2019)), rate(hit, o & te & (yr >= 2020)); uc = {"before 2016": [], "2016-2024": []}
        for s, e in zip(s_, e_):
            for lab, m_ in (("before 2016", pre), ("2016-2024", te)):
                ii = np.arange(s, e)[(m_ & o)[s:e]]
                if len(ii) >= 500: uc[lab].append(float(T.three(hit[ii][None, :].astype(np.float64), np.ones((len(ii), 1)), a)[0][0]))
        D1[str(a)] = {"A, share of stocks rejected by unconditional coverage on ordinary days, asymptotic": {k: R(np.mean(np.array(u) > stats.chi2.ppf(0.95, 1))) for k, u in uc.items()}, "pooled breach on ordinary days, pct": {"before 2016": R(100 * hit[o & pre].mean(), 2), "2016-2024": R(100 * hit[o & te].mean(), 2)},
                      "standard deviation across stocks of the breach rate, pct": {"before 2016": R(100 * bp[ok].std(), 3), "2016-2024": R(100 * bt[ok].std(), 3), "2016-2024 if breaches were independent with the nominal rate": R(100 * np.sqrt(a * (1 - a) / cnt(o & te)[ok]).mean(), 3)},
                      "B, rank correlation of breach rates, before 2016 with 2016-2024": sp(bp, bt, ok), "B, rank correlation, 2016-2019 with 2020-2024": sp(b1, b2, ok2), "C, rank correlation of the 2016-2024 breach rate with the log change in ordinary variance": sp(bt, lv, ok), "C, the same with the log change in the mean squared standardized surprise": sp(bt, lz, ok)}
    OUT["part 1"] = D1; OUT["log change in ordinary variance across stocks: quartiles"] = [R(q) for q in np.quantile(lv[ok], [0.25, 0.5, 0.75])]; lg("part 1: %s" % json.dumps(D1))
    # ---- part 2
    io = np.flatnonzero(o); g = pd.Series(z[io]).groupby(nid[io]); z2o = pd.Series(z[io] ** 2).groupby(nid[io]); pm = (np.bincount(nid[o & pre], (z ** 2)[o & pre], N) / np.maximum(cnt(o & pre), 1))[nid]
    def spread(vals):   # a value known on ordinary rows, carried to the scheduled rows that follow
        f = pd.Series(np.nan, index=np.arange(len(y))); f.iloc[io] = vals; return f.groupby(nid).ffill().values
    def level(win): f = spread(z2o.transform(lambda x: x.shift(1).rolling(win, min_periods=win // 2).mean()).values) / pm; return np.where(np.isfinite(f), f, 1.0)
    EX = ("Q2, 500 days (added after)", "Q2, 2,000 days (added after)", "GARCH-t with a moving quantile (added after)"); z0 = (y - mu0) / sig; g0 = pd.Series(z0).groupby(nid)
    F = {"GARCH-t": {}, "the model": {}, "Q1": {}, "Q2": {}, "L250": {}, "L750": {}, **{k: {} for k in EX}}; LV = {250: level(250), 750: level(750)}; nr = ~r0
    for a in AL:
        tqa = M.tq(a, nu); c1 = pd.Series(np.where(o & pre, z, np.nan)).groupby(nid).quantile(a).values[nid]; c2 = spread(g.transform(lambda x: x.shift(1).rolling(1000, min_periods=500).quantile(a)).values); c2 = np.where(np.isfinite(c2), c2, c1)
        F["GARCH-t"][a] = mu0 + sig * M.tq(a, nu0); F["the model"][a] = mu + np.sqrt(v) * tqa; F["Q1"][a] = mu + np.sqrt(v) * np.where(nr, c1, tqa); F["Q2"][a] = mu + np.sqrt(v) * np.where(nr, c2, tqa)
        for w in (250, 750): F["L%d" % w][a] = mu + np.sqrt(np.where(nr, v * LV[w], v)) * tqa
        for k_, w in zip(EX[:2], (500, 2000)): cw = spread(g.transform(lambda x: x.shift(1).rolling(w, min_periods=w // 2).quantile(a)).values); F[k_][a] = mu + np.sqrt(v) * np.where(nr, np.where(np.isfinite(cw), cw, c1), tqa)
        cg = g0.transform(lambda x: x.shift(1).rolling(1000, min_periods=500).quantile(a)).values; cg1 = pd.Series(np.where(pre, z0, np.nan)).groupby(nid).quantile(a).values[nid]; F[EX[2]][a] = mu0 + sig * np.where(np.isfinite(cg), cg, cg1)
    K = list(F); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o)); OUT["mean level factor on the variance, 2016-2024"] = {str(w): R(LV[w][te].mean()) for w in LV}
    for a in AL:
        L = {k: M.pin(y, F[k][a], a) for k in K}; tot = L["GARCH-t"][te].sum(); OUT[str(a)] = {"gain_over_garch_t_pct": {k: R(100 * (L["GARCH-t"] - L[k])[te].sum() / tot, 2) for k in K[1:]}, "breach_pct": {k: {lab: R(100 * (y <= F[k][a])[te & c_].mean(), 2) for lab, c_ in CELL} for k in K},
            "against the model, points of GARCH-t's loss (positive: lower loss than the model)": {k: {"all days": R(100 * (L["the model"] - L[k])[te].sum() / tot, 3), "DM": dm(L["the model"] - L[k], te), "ordinary days": R(100 * (L["the model"] - L[k])[te & o].sum() / tot, 3), "DM ordinary": dm(L["the model"] - L[k], te & o)} for k in K[2:]},
            "standard deviation across stocks of the ordinary-day breach rate 2016-2024, pct": {k: R(100 * rate(y <= F[k][a], o & te)[ok].std(), 3) for k in K}}; lg("%s%%: %s" % (100 * a, json.dumps(OUT[str(a)])))
    jobs = []
    for i, (s, e) in enumerate(zip(s_, e_)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8: jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), {a: {k: (y[ii] <= F[k][a][ii]) for k in K} for a in AL}, 1000 + i))
    with Pool(T.NW) as pool: res = dict(pool.map(T.sim_one, jobs, chunksize=8))
    TN = ("unconditional coverage", "conditional coverage", "date terms"); C95 = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2)); OUT["share of stocks rejected at 5%"] = {"stocks": len(jobs)}
    for a in AL:
        OUT["share of stocks rejected at 5%"][str(a)] = {}
        for k in K:
            ob = np.array([res[j][a]["obs"][k] for j in res]); cr = np.array([res[j][a]["crit"] for j in res]); fin = np.isfinite(ob); OUT["share of stocks rejected at 5%"][str(a)][k] = {t_: {"asymptotic": R(np.mean(np.where(fin[:, j], ob[:, j] > C95[j], False))), "simulated critical value": R(np.mean(np.where(fin[:, j], ob[:, j] > cr[:, j], False)))} for j, t_ in enumerate(TN)}
    lg("tests: %s" % json.dumps(OUT["share of stocks rejected at 5%"]))
    if not os.environ.get("R137_MAXN"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
