# r104_hedged_books.py -- DOES THE EARNINGS CALENDAR DIVERSIFY AWAY? LONG-ONLY, MARKET-HEDGED AND LONG-SHORT BOOKS.
#
# r83 (and r92 on the holdout) found that the calendar's value to a VaR falls with the number of names in an
# equal-weighted portfolio and is gone by ten to twenty. That has been read as "the calendar matters for single names
# and concentrated portfolios only". The expression behind it says something narrower. For N names of equal
# volatility and pairwise correlation rho, with x the extra variance of the day's reporters relative to the ordinary
# variance of an average name, the earnings share of the portfolio's variance is
#     x / (1 + rho (N - 1) + x).
# N enters only through rho. It is the common factor that drowns the announcements, not the number of names: a
# reporter's extra variance is diversified at the rate 1/N, exactly as every name's ordinary idiosyncratic variance
# is, while the common part of the variance is not diversified at all. In a book with the common factor taken out
# (rho near zero) the share is x / (1 + x) at any N. What is left to decide the calendar's value in a large hedged
# book is how unevenly x falls over the year: the reporting season.
# This was never tested: every portfolio in r83, r92 and r93 is long-only.
#
# Books, on each panel's balanced matrix of names (r83, part C), weights fixed in advance:
#   long        equal weights on N names (r83's portfolios; the same draws, as a check)
#   hedged      the same N names less b times the equal-weighted return of the whole panel, b the book's pre-test slope
#   long-short  N/2 names long and N/2 short, equal weights
# For each book: its own GARCH-t fitted on pre-test days, and the informed VaR of r83: the same variance with the
# day's announcement variance added, sum_i w_i^2 (kappa - 1) s2_it over the names reporting (kappa the single-name
# variance ratio of the reaction day and of the day after, pre-test; s2 the name's masked variance), and the average
# share removed so the level is unchanged. Nothing is fitted at the book level. V is the expression of r83.
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-29). Known beforehand: r83 and r92 for long-only books (gain at 2.5%
# over the book's own GARCH-t: CRSP 7.2, 5.0, 3.6, 1.6, 0.8, 0.4 percent at N = 1, 2, 5, 10, 20, 50; US large caps
# 5.3, 4.0, 1.2, 0.4, 0.0, 0.0; holdout 3.1 at 1, 0.3 at 5, 0.0 from 10); variance ratios near 13, 10 and 6.
#  M1. (check) the long-only rows reproduce r83 on the two later panels.
#  M2. The earnings share of variance. Long-only: at N = 50 it is under 15% of its value at N = 1. Hedged and
#      long-short: at N = 50 it is at least 60% of its value at the smallest N.
#  M3. The gain. For hedged and long-short books at N = 50 the calendar is worth 0.3% to 1.5% of loss at 2.5% on the
#      two later panels and 0.1% to 0.8% on the holdout, positive for at least 80% of the draws; at N = 20 and 50 it
#      is at least 0.3 points above the long-only gain at the same N on US large caps and the holdout (on the CRSP
#      panel the long-only gain is itself 0.4 to 0.8 there, so only "above").
#  M4. The floor. For hedged books the gain falls from N = 1 to N = 20 (the count of reporters in a small book is
#      noisy, which adds to what a date tells) and then flattens: the gain at N = 100 is at least two thirds of the
#      gain at N = 20. For long-only books it is under one third.
#  M5. Heavy days. In hedged books of 50 names the plain GARCH-t's 2.5% VaR is breached on at least 4% of the days in
#      the top 5% by earnings share of variance, and the informed VaR on at most 3.5%.
#  M6. V is within 0.5 points or a factor 1.5 of the realized gain for hedged and long-short books at every N.
# How to read it, fixed here. If M3 and M4 hold, "the calendar stops mattering at ten names" is a statement about
# long-only books, and the calendar is a permanent input for any book whose risk is mostly idiosyncratic: hedged
# and long-short equity, pairs, and the specific-risk part of a factor model. If hedged books lose the effect as
# long-only books do, the expression is wrong about why it fades and the single-name reading stands.
# Usage: python tools/r104_hedged_books.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl: tools/r102_frozen_test.py)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; AL = (0.01, 0.025); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r104"); os.makedirs(OUTD, exist_ok=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def EL(q, tau, nu, a): x = q / tau; return q * (stats.t.cdf(x, nu) - a) + tau * stats.t.pdf(x, nu) * (nu + x * x) / (nu - 1)   # r83

G = {}
def book(job):
    kind, N, seed = job; R, EX, pre, rm = G["R"], G["EX"], G["pre"], G["rm"]; M = R.shape[1]
    cols = np.array([seed]) if N == 1 else (np.arange(M) if N == M else np.random.default_rng(1000 * N + seed).choice(M, N, replace=False)); w = np.zeros(M)
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N
    if kind == "hedged": w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M
    if kind != "long": w = w / float(np.std((R @ w)[pre]))   # unit pre-test volatility, for the optimiser; long-only books are left as r83 had them
    rp = R @ w; extra = EX @ (w * w)
    try:
        pr = arch_model(rp[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; vi = np.maximum(v + extra - extra[pre].mean() / v[pre].mean() * v, 0.25 * v); s = np.sqrt(vi / v); te = ~pre
    out = {"kind": kind, "N": N, "share_test": float(extra[te].mean() / np.mean((rp[te] - mu) ** 2)), "share_pre": float(extra[pre].mean() / np.mean((rp[pre] - mu) ** 2)), "sd_of_scale_test": float(np.std(s[te]))}; top = te & (extra / v >= np.quantile((extra / v)[te], 0.95))
    for a in AL:
        q = tq(a, nu); Lu = pin(rp, mu + sig * q, a); Li = pin(rp, mu + sig * s * q, a); k = math.sqrt(nu / (nu - 2)); lu = sig * s * EL(q / s, 1 / k, nu, a); li = sig * s * EL(q, 1 / k, nu, a)
        out[str(a)] = {"gain": 100 * float((Lu - Li)[te].sum() / Lu[te].sum()), "V": 100 * float((lu - li)[te].sum() / lu[te].sum()), "breach_top5_plain": 100 * float((rp <= mu + sig * q)[top].mean()), "breach_top5_informed": 100 * float((rp <= mu + sig * s * q)[top].mean()),
                       "breach_plain": 100 * float((rp <= mu + sig * q)[te].mean()), "breach_informed": 100 * float((rp <= mu + sig * s * q)[te].mean())}
    return out

if __name__ == "__main__":
    A = pd.read_pickle(os.path.join(ROOT, "data", "panels", WHAT + "_r102rows.pkl")); A = A[np.isfinite(A.r0)]
    first, last = A.groupby("name")["date"].min(), A.groupby("name")["date"].max(); start = first.quantile(0.9); keep = first.index[(first <= start) & (last == last.max())]; B = A[A["name"].isin(keep) & (A.date >= start)]
    R = B.pivot(index="date", columns="name", values="y"); R = R[R.notna().all(1)]; piv = lambda c: B.pivot(index="date", columns="name", values=c).reindex(R.index).values
    t1 = B[B.test].groupby("name")["date"].min().max(); tst = np.asarray(R.index >= t1); prem = ~tst   # every kept name's estimation window ends before the common test period
    S2 = piv("msig") ** 2; F0 = (piv("r0") == 1).astype(float); F1 = ((piv("r1") == 1) & (F0 == 0)).astype(float); um = (piv("y") - piv("mmu")) ** 2 / S2; k0 = float(um[prem][F0[prem] == 1].mean()); k1 = float(um[prem][F1[prem] == 1].mean()); M = R.shape[1]; Rv = R.values; rm = Rv.mean(1)
    bi = np.array([np.polyfit(rm[prem], Rv[prem, j], 1)[0] for j in range(M)]); ordn = prem & (F0.sum(1) + F1.sum(1) < 0.02 * M); mc = lambda X: (lambda c: float((c.sum() - M) / (M * (M - 1))))(np.corrcoef(((X - X[prem].mean(0)) / X[prem].std(0))[ordn].T))
    rho, rho_h = mc(Rv), mc(Rv - rm[:, None] * bi[None, :]); x = float(F0[tst].mean() * (k0 - 1) + F1[tst].mean() * (k1 - 1)); rep = F0.sum(1) / M
    G.update(R=Rv, EX=(k0 - 1) * S2 * F0 + (k1 - 1) * S2 * F1, pre=prem, rm=rm); K = int(os.environ.get("R104_DRAWS", "40")); SZ = [n for n in (1, 2, 5, 10, 20, 50, 100) if n < M]
    jobs = [("long", N, s) for N in SZ + [M] for s in (range(M) if N == 1 else ([0] if N == M else range(K)))] + [("hedged", N, s) for N in SZ for s in (range(M) if N == 1 else range(K))] + [("long-short", N, s) for N in SZ if N % 2 == 0 for s in range(K)]
    with Pool(int(os.environ.get("R104_WORKERS", "12"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (M1-M6)", "names": M, "days": int(len(R)), "test_days": int(tst.sum()), "test_from": str(pd.Timestamp(t1).date()), "variance_ratio_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)},
           "mean_pairwise_correlation_pre_test": {"returns": round(rho, 3), "returns_less_beta_times_the_panel_average": round(rho_h, 4)}, "x": round(x, 4),
           "share_of_names_reporting_per_day_test": {"mean": round(float(rep[tst].mean()), 4), "median": round(float(np.median(rep[tst])), 4), "90th_percentile": round(float(np.quantile(rep[tst], 0.9)), 4), "99th_percentile": round(float(np.quantile(rep[tst], 0.99)), 4), "share_of_days_with_none": round(float((rep[tst] == 0).mean()), 3)}, "books": {}}
    for kind in ("long", "hedged", "long-short"):
        OUT["books"][kind] = {}
        for N in sorted({r["N"] for r in res if r["kind"] == kind}):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), "variance_share_test": round(float(np.mean([r["share_test"] for r in rr])), 4), "variance_share_formula": round(x / (1 + (rho if kind == "long" else rho_h) * (N - 1) + x), 4), "sd_of_the_informed_scale_test": round(float(np.mean([r["sd_of_scale_test"] for r in rr])), 4)}
            for a in AL:
                g = np.array([r[str(a)]["gain"] for r in rr]); row[str(a)] = {"gain_pct": round(float(g.mean()), 2), "se_across_books": round(float(g.std() / math.sqrt(len(g))), 2) if len(g) > 1 else None, "share_of_books_with_gain": round(float((g > 0).mean()), 2),
                                                                              **{k_: round(float(np.mean([r[str(a)][k_] for r in rr])), 2) for k_ in ("V", "breach_top5_plain", "breach_top5_informed", "breach_plain", "breach_informed")}}
            OUT["books"][kind][str(N)] = row; lg("%-10s N=%-4d %s" % (kind, N, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1); lg("names %d, kappa %s, rho %s, x %.4f, reporting %s; wrote %s" % (M, OUT["variance_ratio_pre_test"], OUT["mean_pairwise_correlation_pre_test"], x, OUT["share_of_names_reporting_per_day_test"], os.path.join(OUTD, WHAT + ".json")))
