# r112_fund_style_books.py -- BOOKS BUILT THE WAY A FUND BUILDS THEM: A SIGNAL, UNEQUAL WEIGHTS, NEUTRAL TO THE COMMON FACTORS.
#
# r104 to r107 found the calendar's value in equal-weighted books drawn at random; r108 found none in books sorted on a
# characteristic, because those are mostly factor risk, and limited the claim to books that are mostly firm-specific
# risk. A random equal-weighted book is not what anyone runs. The book the claim is about is the one a market-neutral
# fund builds: a signal for every name, neutralised against the characteristics that carry common factors, weights
# proportional to signal over variance, rebalanced on a schedule. Universe of r106 (478 S&P 500 firms, 2005 to 2024,
# test 2016 to 2024). Two signals, both known at the previous close:
#   random            a standard normal draw per firm, redrawn each month (40 seeds): a signal with no relation to
#                     anything, so the book is whatever the construction makes it
#   residual reversal minus the firm's specific return over the last five days (its return less its 252-day beta times
#                     the equal-weighted universe), rebuilt every five trading days: a real statistical-arbitrage
#                     signal, and one that loads on firms that have just moved, reporters among them
# Construction: the signal is regressed across firms on a constant, beta, log market value, momentum (252 days ending
# 21 days earlier), the 21-day return and the log of the 63-day variance, and the residual is kept; the weight is that
# residual over the firm's 63-day variance; the weights are regressed on the same characteristics once more and the
# residual kept, so the book has exactly zero exposure to each of them; gross exposure one. Each book also "as it is",
# without the two regressions. VaR: the book's own GARCH-t (2005 to 2015), and the informed VaR of r106.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-30). Known beforehand: r106 (random equal-weighted long-short books of 100
# to 400 names gain 1.2% to 1.5% at 2.5%; plain VaR breached on 6% to 7% of the heaviest 5% of days, informed on about
# 2%) and r108 (sorted books gain nothing; a quarter of the variance in a factor leaves 0.2% to 0.4%).
#  N1. Neutralised books are mostly firm-specific risk: by r108's measure (sum of squared weight times the firm's own
#      variance over the book's realized variance) at least 100% for the random signal and at least 75% for residual
#      reversal.
#  N2. Random signal, neutralised, 40 seeds: mean gain at 2.5% between 0.8% and 2.0%, positive for at least 75% of the
#      seeds; on the heaviest 5% of days the plain VaR is breached on at least 5% and the informed VaR on at most 3.3%.
#  N3. Residual reversal, neutralised: gain 0.5% to 2.5% at 2.5%, Diebold-Mariano statistic at least 1.5.
#  N4. Effective number of names (one over the sum of squared weights at gross exposure one) between 80 and 250.
# How to read it, fixed here. If N2 and N3 hold, the result for books holds for unequal weights and for a book built
# like a fund's, and the paper may say so. If they fail, it is a property of equal-weighted random books and the
# portfolio half of the paper is one paragraph.
# Usage: python tools/r112_fund_style_books.py        (needs data/panels/sp500/ and data/panels/earnings_ibes_sp500/)
import os, sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); AL = (0.01, 0.025); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r112"); os.makedirs(OUTD, exist_ok=True)
START, TEST0 = pd.Timestamp("2005-01-03"), pd.Timestamp("2016-01-01"); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def nw(d, L=10):   # mean over its Newey-West standard error (r93)
    dd = d - d.mean(); v = np.mean(dd * dd)
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * np.mean(dd[k:] * dd[:-k])
    return float(d.mean() / math.sqrt(max(v / len(d), 1e-18)))
def cal_flags(a, dates):   # r93
    n = len(dates); d0 = pd.DatetimeIndex(a.str[:10]); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
    p = np.searchsorted(dates.values, d0.values); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates.values[p[inr]] == d0.values[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
    r0 = np.zeros(n); r0[p] = 1; r1 = np.zeros(n); r1[p[p + 1 < n] + 1] = 1; return r0, r1
# ---- the firm-by-day tables, as r106
D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D["capl"] = D.groupby("permno")["cap"].shift(1); D = D[np.isfinite(D.ret) & np.isfinite(D.capl) & (D.capl > 0)]
D["rc"] = D.ret * D.capl; Fm = D.groupby(["date", "permco"]).agg(rc=("rc", "sum"), capl=("capl", "sum")).reset_index(); Fm["ret"] = Fm.rc / Fm.capl
R = Fm.pivot(index="date", columns="permco", values="ret"); dates = R.index; firms = R.columns.values; CAPL = Fm.pivot(index="date", columns="permco", values="capl").reindex(index=dates, columns=firms).values; R = R.values; T, M0 = R.shape
ED = os.path.join(ROOT, "data", "panels", "earnings_ibes_sp500"); pc = D.groupby("permco")["permno"].unique(); F0 = np.zeros((T, M0)); F1 = np.zeros((T, M0))
for j, f in enumerate(firms):
    a = sorted(set(s for p in pc[f] if os.path.exists(os.path.join(ED, "%d.csv" % p)) for s in pd.read_csv(os.path.join(ED, "%d.csv" % p))["announcement"].astype(str)))
    if a: F0[:, j], F1[:, j] = cal_flags(pd.Series(a), dates)
F1 = F1 * (F0 == 0); use = np.asarray(dates >= START); full = np.flatnonzero(np.isfinite(R[use]).all(0)); S2 = np.full((T, len(full)), np.nan)
for c, j in enumerate(full):
    o = np.flatnonzero(np.isfinite(R[:, j]) & (F0[:, j] == 0) & (F1[:, j] == 0)); S2[:, c] = pd.Series(R[o, j] ** 2, index=o).rolling(63, min_periods=40).mean().reindex(np.arange(T)).ffill().shift(1).values
okv = np.isfinite(S2[use]).all(0); full = full[okv]; S2 = S2[:, okv]; M = len(full); Ra, F0a, F1a, Ca = R[:, full], F0[:, full], F1[:, full], CAPL[:, full]; pre_a = np.asarray((dates >= START) & (dates < TEST0))
U = Ra ** 2 / S2; base = float(U[pre_a][(F0a[pre_a] == 0) & (F1a[pre_a] == 0)].mean()); k0 = float(U[pre_a][F0a[pre_a] == 1].mean() / base); k1 = float(U[pre_a][F1a[pre_a] == 1].mean() / base); EX = S2 * ((k0 - 1) * F0a + (k1 - 1) * F1a); rm = np.nanmean(Ra, 1)
def core(rp, ex, idio):
    p = pre_a[use]; t = ~p; c0 = float(np.std(rp[p])); rp = rp / c0; ex = ex / c0 ** 2; idio = idio / c0 ** 2   # unit pre-test volatility, for the optimiser
    pr = arch_model(rp[p], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; s = np.sqrt(np.maximum(v + ex - ex[p].mean() / v[p].mean() * v, 0.25 * v) / v); top = t & (ex / v >= np.quantile((ex / v)[t], 0.95))
    out = {"earnings_share_of_variance_test_pct": round(100 * float(ex[t].mean() / np.mean((rp[t] - mu) ** 2)), 1)}
    out["firm_specific_share_of_variance_test_pct"] = round(100 * float((idio + ex)[t].mean() / np.mean((rp[t] - mu) ** 2)), 1); out["earnings_share_of_the_firm_specific_part_pct"] = round(100 * float(ex[t].mean() / (idio + ex)[t].mean()), 1)
    for a in AL:
        q = tq(a, nu); Lu = pin(rp, mu + sig * q, a); Li = pin(rp, mu + sig * s * q, a)
        out[str(a)] = {"gain_pct": round(100 * float((Lu - Li)[t].sum() / Lu[t].sum()), 2), "DM": round(nw((Lu - Li)[t]), 2), "breach_plain_pct": round(100 * float((rp <= mu + sig * q)[t].mean()), 2), "breach_informed_pct": round(100 * float((rp <= mu + sig * s * q)[t].mean()), 2),
                       "breach_top5_plain_pct": round(100 * float((rp <= mu + sig * q)[top].mean()), 2), "breach_top5_informed_pct": round(100 * float((rp <= mu + sig * s * q)[top].mean()), 2)}
    return out

lr = pd.DataFrame(np.log1p(np.nan_to_num(Ra) / 100.0)).where(np.isfinite(Ra)); MOM = lr.rolling(231, min_periods=200).sum().shift(22).values; REV = lr.rolling(21, min_periods=15).sum().shift(1).values; Rz = np.nan_to_num(Ra)
rs = pd.Series(rm); BETA = (pd.DataFrame(Ra).rolling(252, min_periods=126).cov(rs).div(rs.rolling(252, min_periods=126).var(), axis=0)).shift(1).values   # 252-day beta, known the day before
SPEC5 = pd.DataFrame(Ra - np.nan_to_num(BETA) * rm[:, None]).rolling(5, min_periods=3).sum().shift(1).values; ti = np.flatnonzero(use); mon = pd.Series(dates.to_period("M")); first = np.asarray(mon != mon.shift(1)); every5 = np.zeros(T, bool); every5[ti[::5]] = True
def build(signal, when, neutral):   # weights by day: signal, neutralised or not, over variance; gross exposure one
    W = np.zeros((T, M)); w = np.zeros(M)
    for t in range(T):
        if when[t] and use[t]:
            a = signal(t); X = np.column_stack([np.ones(M), BETA[t], np.log(Ca[t]), MOM[t], REV[t], np.log(S2[t])]); ok = np.isfinite(a) & np.isfinite(X).all(1); w = np.zeros(M)
            if ok.sum() > 50:
                Xo = X[ok]; res = lambda v: v - Xo @ np.linalg.lstsq(Xo, v, rcond=None)[0]; x = (res(a[ok]) if neutral else a[ok] - a[ok].mean()) / S2[t, ok]; x = res(x) if neutral else x; w[ok] = x / np.abs(x).sum()
        W[t] = w
    return W
def score(W): return core((W * Rz).sum(1)[use], ((W ** 2) * EX).sum(1)[use], ((W ** 2) * S2).sum(1)[use]), float(np.mean(1.0 / (W[use][~pre_a[use]] ** 2).sum(1)))
OUT = {"universe": "S&P 500 members with a return on every day 2005-2024", "predictions_written_before_run": "see the script header (N1-N4)", "firms": M, "test_days": int((~pre_a[use]).sum()), "variance_ratio_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)}, "books": {}}
for neutral in (True, False):
    lab = "neutralised" if neutral else "as it is"; rr = []; ne = []
    for sd in range(40):
        rng = np.random.default_rng(7000 + sd); draws = {}
        def sig(t, rng=rng, draws=draws): return rng.standard_normal(M)
        r_, n_ = score(build(sig, first, neutral)); rr.append(r_); ne.append(n_)
    g = np.array([r_["0.025"]["gain_pct"] for r_ in rr]); OUT["books"]["random signal, " + lab] = {"seeds": 40, "effective_names": round(float(np.mean(ne)), 0), "gain_2.5pct": round(float(g.mean()), 2), "se_across_seeds": round(float(g.std() / math.sqrt(len(g))), 2), "share_of_seeds_with_gain": round(float((g > 0).mean()), 2), "gain_1pct": round(float(np.mean([r_["0.01"]["gain_pct"] for r_ in rr])), 2),
        **{k_: round(float(np.mean([r_[k_] for r_ in rr])), 1) for k_ in ("earnings_share_of_variance_test_pct", "firm_specific_share_of_variance_test_pct")}, **{k_: round(float(np.mean([r_["0.025"][k_] for r_ in rr])), 2) for k_ in ("breach_plain_pct", "breach_informed_pct", "breach_top5_plain_pct", "breach_top5_informed_pct")}}
    print("random signal, %-12s %s" % (lab, OUT["books"]["random signal, " + lab]), flush=True)
    r_, n_ = score(build(lambda t: -SPEC5[t], every5, neutral)); OUT["books"]["residual reversal, " + lab] = {"effective_names": round(n_, 0), **r_}; print("residual reversal, %-12s effective names %.0f %s" % (lab, n_, r_), flush=True)
json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1)
