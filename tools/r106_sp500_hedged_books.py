# r106_sp500_hedged_books.py -- WHERE DOES THE CALENDAR'S VALUE TO A HEDGED BOOK LEVEL OFF? BOOKS OF UP TO 400 NAMES.
#
# r104 and r105: in hedged and long-short books the calendar does not diversify away, but its value was still falling
# between twenty and a hundred names, and the panels have under two hundred names. Two things are needed: a larger
# universe, and a statement of what the value should converge to.
# The statement. In a hedged equal-weighted book the day's variance is its ordinary level times 1 + (kappa - 1) p_t,
# with p_t the (variance-weighted) share of the book's names that report on day t. What the dates tell a forecaster is
# how p_t moves from day to day. Over random books of N names p_t has mean pi_t, the share of the whole universe that
# reports that day, and sampling variance about pi_t (1 - pi_t) / N. To second order the value of a scale correction
# is proportional to the variance of the log scale, so the value of the calendar to a hedged book of N names is
#     gain(N) = a + b / N:
# a from the reporting season (the variance of pi_t over days), which no number of names removes, and b / N from the
# luck of which names a small book holds. The two points N = 20 and N = 100 of r104 give a = 0.9% (US large caps),
# 1.7% (CRSP) and 1.2% (holdout), and predict the third point, N = 50, to within 0.25 points on all three panels
# (1.73 against 1.82; 2.69 against 2.93; 1.51 against 1.55). That was seen after the fact. Here it is a prediction.
#
# Data: the S&P 500 files of r93 (every member 2004 to 2024, CRSP; I/B/E/S announcement times): the 481 firms with a
# return on every day from 2005 to 2024. A firm's variance is its mean squared return over its last 63 ordinary days
# (r93). kappa: the pre-test ratio of squared return to that variance on reaction days and on the day after, relative
# to ordinary days, pooled over these firms. Pre-test 2005 to 2015, test 2016 to 2024. Books as r104: long-only,
# hedged (less the pre-test beta times the equal-weighted return of the 481), long-short; equal weights; 40 draws per
# size; each book's own GARCH-t, and the informed VaR with the day's announcement variance added and its pre-test
# average share removed. Nothing is fitted at the book level.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-29). Known beforehand: r104 and r105 on three panels of under 200 names;
# r93's long-only books on this universe (gain 5.9% for one firm, 0.3% at ten, nothing from twenty).
#  S1. (check) long-only: under 0.3% from twenty names.
#  S2. Hedged books: the earnings share of variance at 50, 100, 200, 300 and 400 names is within a quarter of its
#      value at ten names.
#  S3. Hedged books: the gain at 2.5% is 0.8% to 2.5% at a hundred names.
#  S4. The form a + b / N. Fitted to the mean gains at N = 20 and N = 100 only, it gives the mean gains at N = 50, 200,
#      300 and 400 to within 0.3 points each, for hedged and for long-short books, with a between 0.5% and 1.5%.
#  S5. So the gain levels off: at 400 names it is at least 60% of the gain at 100, and positive for at least 80% of
#      the draws.
#  S6. Hedged books of 300 names: on the 5% of test days with the largest earnings share the plain GARCH-t's 2.5% VaR
#      is breached on at least 4% of days and the informed VaR on at most 3.3%.
# How to read it, fixed here. If S4 and S5 hold, the calendar's value to a hedged book has a floor set by the reporting
# season and the paper can state its size for a large book. If the gain keeps falling toward zero, the effect in
# r104 and r105 is a small-book effect and the claim is limited to books of about a hundred names or fewer.
# Usage: python tools/r106_sp500_hedged_books.py        (needs data/panels/sp500/ and data/panels/earnings_ibes_sp500/)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); AL = (0.01, 0.025); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r106"); os.makedirs(OUTD, exist_ok=True); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
START, TEST0 = pd.Timestamp("2005-01-03"), pd.Timestamp("2016-01-01"); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def EL(q, tau, nu, a): x = q / tau; return q * (stats.t.cdf(x, nu) - a) + tau * stats.t.pdf(x, nu) * (nu + x * x) / (nu - 1)
def cal_flags(a, dates):   # r93
    n = len(dates); d0 = pd.DatetimeIndex(a.str[:10]); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
    p = np.searchsorted(dates.values, d0.values); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates.values[p[inr]] == d0.values[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
    r0 = np.zeros(n); r0[p] = 1; r1 = np.zeros(n); r1[p[p + 1 < n] + 1] = 1; return r0, r1

G = {}
def book(job):   # as r104
    kind, N, seed = job; R, EX, pre, rm = G["R"], G["EX"], G["pre"], G["rm"]; M = R.shape[1]
    cols = np.array([seed]) if N == 1 else (np.arange(M) if N == M else np.random.default_rng(1000 * N + seed).choice(M, N, replace=False)); w = np.zeros(M)
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N
    if kind == "hedged": w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M
    if kind != "long": w = w / float(np.std((R @ w)[pre]))
    rp = R @ w; extra = EX @ (w * w)
    try:
        pr = arch_model(rp[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; vi = np.maximum(v + extra - extra[pre].mean() / v[pre].mean() * v, 0.25 * v); s = np.sqrt(vi / v); te = ~pre
    out = {"kind": kind, "N": N, "share_test": float(extra[te].mean() / np.mean((rp[te] - mu) ** 2)), "var_log_scale_test": float(np.var(np.log(s[te])))}; top = te & (extra / v >= np.quantile((extra / v)[te], 0.95))
    for a in AL:
        q = tq(a, nu); Lu = pin(rp, mu + sig * q, a); Li = pin(rp, mu + sig * s * q, a); k = math.sqrt(nu / (nu - 2)); lu = sig * s * EL(q / s, 1 / k, nu, a); li = sig * s * EL(q, 1 / k, nu, a)
        out[str(a)] = {"gain": 100 * float((Lu - Li)[te].sum() / Lu[te].sum()), "V": 100 * float((lu - li)[te].sum() / lu[te].sum()), "breach_top5_plain": 100 * float((rp <= mu + sig * q)[top].mean()), "breach_top5_informed": 100 * float((rp <= mu + sig * s * q)[top].mean()),
                       "breach_plain": 100 * float((rp <= mu + sig * q)[te].mean()), "breach_informed": 100 * float((rp <= mu + sig * s * q)[te].mean())}
    return out

if __name__ == "__main__":
    # ---- the firm-by-day tables, as r93
    D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D["capl"] = D.groupby("permno")["cap"].shift(1); D = D[np.isfinite(D.ret) & np.isfinite(D.capl) & (D.capl > 0)]
    D["rc"] = D.ret * D.capl; Fm = D.groupby(["date", "permco"]).agg(rc=("rc", "sum"), capl=("capl", "sum")).reset_index(); Fm["ret"] = Fm.rc / Fm.capl
    R = Fm.pivot(index="date", columns="permco", values="ret"); dates = R.index; firms = R.columns.values; R = R.values; T, M0 = R.shape
    ED = os.path.join(ROOT, "data", "panels", "earnings_ibes_sp500"); pc = D.groupby("permco")["permno"].unique(); F0 = np.zeros((T, M0)); F1 = np.zeros((T, M0)); hascal = np.zeros(M0, bool)
    for j, f in enumerate(firms):
        a = sorted(set(s for p in pc[f] if os.path.exists(os.path.join(ED, "%d.csv" % p)) for s in pd.read_csv(os.path.join(ED, "%d.csv" % p))["announcement"].astype(str)))
        if a: F0[:, j], F1[:, j] = cal_flags(pd.Series(a), dates); hascal[j] = True
    F1 = F1 * (F0 == 0); use = np.asarray(dates >= START); full = np.flatnonzero(np.isfinite(R[use]).all(0)); S2 = np.full((T, len(full)), np.nan)
    for c, j in enumerate(full):   # the firm's variance: mean squared return over its last 63 ordinary days, known the day before
        o = np.flatnonzero(np.isfinite(R[:, j]) & (F0[:, j] == 0) & (F1[:, j] == 0)); S2[:, c] = pd.Series(R[o, j] ** 2, index=o).rolling(63, min_periods=40).mean().reindex(np.arange(T)).ffill().shift(1).values
    okv = np.isfinite(S2[use]).all(0); nfull = len(full); full = full[okv]; S2 = S2[:, okv]   # a firm listed too late in 2004 to have 40 ordinary days before 2005 is left out
    Rf, F0f, F1f, S2f = R[use][:, full], F0[use][:, full], F1[use][:, full], S2[use]; pre = np.asarray(dates[use] < TEST0); te = ~pre; M = len(full)
    U = Rf ** 2 / S2f; base = float(U[pre][(F0f[pre] == 0) & (F1f[pre] == 0)].mean()); k0 = float(U[pre][F0f[pre] == 1].mean() / base); k1 = float(U[pre][F1f[pre] == 1].mean() / base); rm = Rf.mean(1); pi = F0f.mean(1)
    G.update(R=Rf, EX=S2f * ((k0 - 1) * F0f + (k1 - 1) * F1f), pre=pre, rm=rm); K = int(os.environ.get("R106_DRAWS", "40")); SZ = [n for n in (1, 2, 5, 10, 20, 50, 100, 200, 300, 400) if n < M]
    jobs = [("long", N, s) for N in SZ + [M] for s in (range(M) if N == 1 else ([0] if N == M else range(K)))] + [("hedged", N, s) for N in SZ for s in (range(M) if N == 1 else range(K))] + [("long-short", N, s) for N in SZ if N % 2 == 0 for s in range(K)]
    lg("%d firms with a full history (%d without a calendar), %d days, %d test; kappa %.2f and %.2f; %d books" % (M, int((~hascal[full]).sum()), len(Rf), int(te.sum()), k0, k1, len(jobs)))
    with Pool(int(os.environ.get("R106_WORKERS", "15"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": "S&P 500 members with a return on every day 2005-2024", "predictions_written_before_run": "see the script header (S1-S6)", "firms": M, "firms_with_a_full_history_before_the_variance_rule": nfull, "firms_without_a_calendar": int((~hascal[full]).sum()), "days": int(len(Rf)), "test_days": int(te.sum()), "variance_ratio_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)},
           "share_of_firms_reporting_per_day_test": {"mean": round(float(pi[te].mean()), 4), "variance_over_days": float(np.var(pi[te])), "mean_of_pi_times_one_minus_pi": float(np.mean(pi[te] * (1 - pi[te]))), "90th_percentile": round(float(np.quantile(pi[te], 0.9)), 4), "99th_percentile": round(float(np.quantile(pi[te], 0.99)), 4), "share_of_days_with_none": round(float((pi[te] == 0).mean()), 3)}, "books": {}}
    for kind in ("long", "hedged", "long-short"):
        OUT["books"][kind] = {}
        for N in sorted({r["N"] for r in res if r["kind"] == kind}):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), "variance_share_test": round(float(np.mean([r["share_test"] for r in rr])), 4), "variance_of_log_informed_scale_test": float(np.mean([r["var_log_scale_test"] for r in rr]))}
            for a in AL:
                g = np.array([r[str(a)]["gain"] for r in rr]); row[str(a)] = {"gain_pct": round(float(g.mean()), 3), "se_across_books": round(float(g.std() / math.sqrt(len(g))), 3) if len(g) > 1 else None, "share_of_books_with_gain": round(float((g > 0).mean()), 2),
                                                                              **{k_: round(float(np.mean([r[str(a)][k_] for r in rr])), 2) for k_ in ("V", "breach_top5_plain", "breach_top5_informed", "breach_plain", "breach_informed")}}
            OUT["books"][kind][str(N)] = row; lg("%-10s N=%-4d %s" % (kind, N, json.dumps(row)))
    # ---- the form a + b / N, fitted to N = 20 and N = 100 only
    OUT["a_plus_b_over_N"] = {}
    for kind in ("hedged", "long-short"):
        OUT["a_plus_b_over_N"][kind] = {}
        for a_ in AL:
            g = {int(N): v[str(a_)]["gain_pct"] for N, v in OUT["books"][kind].items()}; b_ = (g[20] - g[100]) / (1 / 20 - 1 / 100); a0 = g[100] - b_ / 100
            OUT["a_plus_b_over_N"][kind][str(a_)] = {"a_pct": round(a0, 3), "b": round(b_, 2), "predicted_and_realized": {str(N): [round(a0 + b_ / N, 2), g[N]] for N in sorted(g) if N not in (20, 100) and N >= 10}}
        lg("%s a + b/N: %s" % (kind, json.dumps(OUT["a_plus_b_over_N"][kind])))
    # FOLLOW-UP, WRITTEN AFTER THE RUN WAS SEEN (2026-11-29; no prediction). S5 holds (the gain levels off) and S4 fails:
    # two means with standard errors of 0.2 to 0.4 points cannot fix a line well enough to predict the others to 0.3
    # points. The same form fitted to every size from ten names by weighted least squares (weights from the standard
    # errors across books), for an estimate of the floor a with a standard error, and the fit's chi-square.
    OUT["follow_up_weighted_fit_of_a_plus_b_over_N"] = {}
    for kind in ("hedged", "long-short", "both"):
        for a_ in AL:
            pts = [(int(N), v[str(a_)]["gain_pct"], v[str(a_)]["se_across_books"]) for k_ in (("hedged", "long-short") if kind == "both" else (kind,)) for N, v in OUT["books"][k_].items() if int(N) >= 10]
            X = np.array([[1.0, 1.0 / n] for n, _, _ in pts]); y_ = np.array([g for _, g, _ in pts]); w_ = 1.0 / np.array([e for _, _, e in pts]) ** 2; C = np.linalg.inv(X.T @ (w_[:, None] * X)); cf = C @ (X.T @ (w_ * y_)); chi = float((w_ * (y_ - X @ cf) ** 2).sum())
            OUT["follow_up_weighted_fit_of_a_plus_b_over_N"].setdefault(kind, {})[str(a_)] = {"a_pct": round(float(cf[0]), 2), "se_a": round(float(math.sqrt(C[0, 0])), 2), "b": round(float(cf[1]), 1), "se_b": round(float(math.sqrt(C[1, 1])), 1), "chi_square": round(chi, 1), "degrees_of_freedom": len(pts) - 2}
        lg("weighted fit, %s: %s" % (kind, json.dumps(OUT["follow_up_weighted_fit_of_a_plus_b_over_N"][kind])))
    json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1); lg("wrote %s" % os.path.join(OUTD, "sp500.json"))
