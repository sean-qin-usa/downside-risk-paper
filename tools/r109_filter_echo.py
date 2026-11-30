# r109_filter_echo.py -- WHY THE EQUATION OVERSTATES FOR BOOKS: THE FILTER'S OWN ECHO OF SCHEDULED VARIANCE.
#
# The equation of r83 prices a known date: if the true scale of a day is s times the benchmark's, the benchmark's
# expected quantile loss is sigma * s * EL(q / s) and the informed forecast's is sigma * s * EL(q). It is within about
# half a point for single stocks (r97) and two to three times too high for hedged books of fifty names or more
# (r104, r106), and nobody has said why. A theory that is wrong by a factor of two where it matters is not a theory.
#
# The hypothesis. The informed VaR of r83 to r106 takes the benchmark's GARCH variance v_t, adds the day's scheduled
# variance e_t and removes a constant share of v_t. But v_t is not ignorant of the schedule. A GARCH(1,1) forecast is
#     v_t = omega / (1 - beta) + alpha * sum_{j>=0} beta^j r_{t-1-j}^2,
# and every past day's squared return carried that day's scheduled variance, so v_t already holds its echo
#     A_t = alpha * sum_{j>=0} beta^j e_{t-1-j}                       (in expectation; A_t = beta A_{t-1} + alpha e_{t-1}).
# For one stock the echo is the weeks after a report, when GARCH is too wide. For a book in the reporting season it is
# large and slowly moving: after the first heavy days the book's own filter has raised its variance, and adding the
# full e_t on top counts the season twice. With ebar the mean of e_t, the benchmark's estimate of the ordinary variance
# and the variance that is consistent with the calendar are
#     h_t = v_t - A_t - (1 - alpha - beta) ebar / (1 - beta),        v*_t = h_t + e_t.
# (The constant makes the mean of h_t the mean ordinary variance: the fitted omega was chosen on returns that include
# the announcements.) Nothing is fitted: e_t comes from the weights, the calendar and the pre-test variance ratios,
# alpha and beta are the book's own. Two consequences, both testable on books already scored:
#   (i)  a better VaR: mu + sqrt(v*_t) * q in place of r83's;
#   (ii) the equation with the true scale ratio s*_t = sqrt(v*_t / v_t) should give the realized gain of that VaR, and,
#        with the same truth, the realized gain of r83's VaR, whose scale s_t is wrong by s_t / s*_t:
#            gain(old) = 1 - sum sigma s* EL(q s / s*) / sum sigma s* EL(q / s*).
# Universe and books: r106's (478 S&P 500 firms, 2005 to 2024, test 2016 to 2024; long-only, hedged and long-short
# equal-weighted books, 40 draws per size; a firm's variance is its 63-day ordinary variance; kappa pooled, pre-test).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-30). Known beforehand: r106 (hedged books: realized gain of the old
# informed VaR 4.1%, 2.3%, 2.0%, 1.2%, 1.2%, 1.8% at 20 to 400 names against V of 5.3%, 4.5%, 3.6%, 3.3%, 3.2%, 3.7%).
#  E1. The echo-corrected VaR has the lower loss than the old informed VaR in hedged and long-short books at every
#      size from 20 names, by 0.1 to 1.0 points of the plain model's loss, and in at least 70% of the books at 100
#      names or more.
#  E2. The equation with s* gives the realized gain of the echo-corrected VaR to within the larger of 0.4 points and
#      30%, at every size from 10 names, hedged and long-short.
#  E3. The same truth explains the old shortfall: the predicted gain of the old informed VaR is within the larger of
#      0.4 points and 30% of its realized gain at every size from 10 names.
#  E4. Single names: the echo-corrected VaR gains 0.5 to 2.5 points more than the old one (the weeks after a report),
#      and the equation with s* is within 1.0 point of its realized gain.
#  E5. Long-only books of 50 names or more: both VaRs and both predictions within 0.2 points of zero.
# How to read it, fixed here. If E2 and E3 hold, the overstatement was the echo, the equation prices a known date for
# any book from its weights, the calendar and its own filter's two parameters, and the theory can carry weight in the
# paper. If they fail, the equation is wrong for books for a reason not yet found and stays out of the paper's claims.
# Usage: python tools/r109_filter_echo.py        (needs data/panels/sp500/ and data/panels/earnings_ibes_sp500/)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); AL = (0.01, 0.025); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r109"); os.makedirs(OUTD, exist_ok=True); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
START, TEST0 = pd.Timestamp("2005-01-03"), pd.Timestamp("2016-01-01"); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def EL(q, tau, nu, a): x = q / tau; return q * (stats.t.cdf(x, nu) - a) + tau * stats.t.pdf(x, nu) * (nu + x * x) / (nu - 1)
def cal_flags(a, dates):   # r93
    n = len(dates); d0 = pd.DatetimeIndex(a.str[:10]); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
    p = np.searchsorted(dates.values, d0.values); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates.values[p[inr]] == d0.values[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
    r0 = np.zeros(n); r0[p] = 1; r1 = np.zeros(n); r1[p[p + 1 < n] + 1] = 1; return r0, r1

G = {}
def book(job):   # the books of r106
    kind, N, seed = job; R, EX, pre, rm = G["R"], G["EX"], G["pre"], G["rm"]; M = R.shape[1]; te = ~pre
    cols = np.array([seed]) if N == 1 else np.random.default_rng(1000 * N + seed).choice(M, N, replace=False); w = np.zeros(M)
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N
    if kind == "hedged": w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M
    w = w / float(np.std((R @ w)[pre])); rp = R @ w; e = EX @ (w * w)
    try:
        pr = arch_model(rp[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    mu, nu, al, be = float(pr["mu"]), float(pr["nu"]), float(pr["alpha[1]"]), float(pr["beta[1]"]); v = sig ** 2; eb = float(e[pre].mean())
    s_old = np.sqrt(np.maximum(v + e - eb / v[pre].mean() * v, 0.25 * v) / v)   # r83 to r106
    A = np.empty(len(e)); A[0] = al * eb / (1 - be)
    for t in range(1, len(e)): A[t] = be * A[t - 1] + al * e[t - 1]
    s_new = np.sqrt(np.maximum(v - A - (1 - al - be) * eb / (1 - be) + e, 0.25 * v) / v)   # the echo removed
    out = {"kind": kind, "N": N, "alpha": al, "beta": be, "echo_share_of_variance_test": float(A[te].mean() / v[te].mean()), "scheduled_share_of_variance_test": float(e[te].mean() / v[te].mean())}; k = math.sqrt(nu / (nu - 2))
    for a in AL:
        q = tq(a, nu); L0 = pin(rp, mu + sig * q, a); Lo = pin(rp, mu + sig * s_old * q, a); Ln = pin(rp, mu + sig * s_new * q, a); g = lambda La, Lb: 100 * float((La - Lb)[te].sum() / La[te].sum())
        den = (sig * s_new * EL(q / s_new, 1 / k, nu, a))[te].sum()   # the plain model's expected loss if the truth is s*
        out[str(a)] = {"gain_old": g(L0, Lo), "gain_new": g(L0, Ln), "new_over_old_points": g(L0, Ln) - g(L0, Lo), "V_old_as_r106": 100 * float(((sig * s_old * EL(q / s_old, 1 / k, nu, a))[te].sum() - (sig * s_old * EL(q, 1 / k, nu, a))[te].sum()) / (sig * s_old * EL(q / s_old, 1 / k, nu, a))[te].sum()),
                       "predicted_gain_new": 100 * float(1 - (sig * s_new * EL(q, 1 / k, nu, a))[te].sum() / den), "predicted_gain_old": 100 * float(1 - (sig * s_new * EL(q * s_old / s_new, 1 / k, nu, a))[te].sum() / den),
                       "breach_plain": 100 * float((rp <= mu + sig * q)[te].mean()), "breach_old": 100 * float((rp <= mu + sig * s_old * q)[te].mean()), "breach_new": 100 * float((rp <= mu + sig * s_new * q)[te].mean())}
    # FOLLOW-UP, WRITTEN AFTER THE RUN WAS SEEN (2026-11-30; no prediction). E1 to E4 fail: the echo-corrected VaR is worse
    # than the old one in nearly every cell and the equation with s* overstates more, not less. So the echo is not why
    # the equation is two to three times too high for books. Two readings are left and one regression separates them.
    # If the scheduled variance is right on average, the squared standardized return less one has a slope of one on
    # the scheduled share of variance less its mean, and the shortfall comes from the shape of the day's distribution
    # or from noise in the share. If the slope is well below one, the scheduled variance is itself too large for a book.
    # Also: the gain of the old construction with the scheduled variance multiplied by theta, for theta from 0 to 1.5,
    # to see which theta the test period would have chosen.
    x = e / v - eb / v[pre].mean(); z2 = (rp - mu) ** 2 / v - 1.0; out["slope_of_squared_standardized_return_on_scheduled_share"] = {"test": float(np.polyfit(x[te], z2[te], 1)[0]), "pre_test": float(np.polyfit(x[pre], z2[pre], 1)[0])}
    top = te & (x >= np.quantile(x[te], 0.95)); out["mean_squared_standardized_return_heaviest_5pct_days"] = {"realized": float(((rp - mu) ** 2 / v)[top].mean()), "scheduled": float((1 + x)[top].mean())}
    q25 = tq(0.025, nu); L0 = pin(rp, mu + sig * q25, 0.025); out["gain_by_theta_2.5pct"] = {str(th): 100 * float((L0 - pin(rp, mu + sig * np.sqrt(np.maximum(1 + th * x, 0.25)) * q25, 0.025))[te].sum() / L0[te].sum()) for th in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)}
    return out

if __name__ == "__main__":
    # ---- the firm-by-day tables, as r106
    D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D["capl"] = D.groupby("permno")["cap"].shift(1); D = D[np.isfinite(D.ret) & np.isfinite(D.capl) & (D.capl > 0)]
    D["rc"] = D.ret * D.capl; Fm = D.groupby(["date", "permco"]).agg(rc=("rc", "sum"), capl=("capl", "sum")).reset_index(); Fm["ret"] = Fm.rc / Fm.capl
    R = Fm.pivot(index="date", columns="permco", values="ret"); dates = R.index; firms = R.columns.values; R = R.values; T, M0 = R.shape
    ED = os.path.join(ROOT, "data", "panels", "earnings_ibes_sp500"); pc = D.groupby("permco")["permno"].unique(); F0 = np.zeros((T, M0)); F1 = np.zeros((T, M0))
    for j, f in enumerate(firms):
        a = sorted(set(s for p in pc[f] if os.path.exists(os.path.join(ED, "%d.csv" % p)) for s in pd.read_csv(os.path.join(ED, "%d.csv" % p))["announcement"].astype(str)))
        if a: F0[:, j], F1[:, j] = cal_flags(pd.Series(a), dates)
    F1 = F1 * (F0 == 0); use = np.asarray(dates >= START); full = np.flatnonzero(np.isfinite(R[use]).all(0)); S2 = np.full((T, len(full)), np.nan)
    for c, j in enumerate(full):
        o = np.flatnonzero(np.isfinite(R[:, j]) & (F0[:, j] == 0) & (F1[:, j] == 0)); S2[:, c] = pd.Series(R[o, j] ** 2, index=o).rolling(63, min_periods=40).mean().reindex(np.arange(T)).ffill().shift(1).values
    okv = np.isfinite(S2[use]).all(0); full = full[okv]; S2 = S2[:, okv]; Rf, F0f, F1f, S2f = R[use][:, full], F0[use][:, full], F1[use][:, full], S2[use]; pre = np.asarray(dates[use] < TEST0); M = len(full)
    U = Rf ** 2 / S2f; base = float(U[pre][(F0f[pre] == 0) & (F1f[pre] == 0)].mean()); k0 = float(U[pre][F0f[pre] == 1].mean() / base); k1 = float(U[pre][F1f[pre] == 1].mean() / base)
    G.update(R=Rf, EX=S2f * ((k0 - 1) * F0f + (k1 - 1) * F1f), pre=pre, rm=Rf.mean(1)); K = int(os.environ.get("R109_DRAWS", "40"))
    jobs = [("long", N, s) for N in (1, 10, 50, 200) for s in (range(M) if N == 1 else range(K))] + [("hedged", N, s) for N in (1, 10, 20, 50, 100, 200, 300, 400) for s in (range(M) if N == 1 else range(K))] + [("long-short", N, s) for N in (10, 20, 50, 100, 200, 300, 400) for s in range(K)]
    with Pool(int(os.environ.get("R109_WORKERS", "15"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": "S&P 500 members with a return on every day 2005-2024", "predictions_written_before_run": "see the script header (E1-E5)", "firms": M, "variance_ratio_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)}, "books": {}}
    for kind in ("long", "hedged", "long-short"):
        OUT["books"][kind] = {}
        for N in sorted({r["N"] for r in res if r["kind"] == kind}):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), **{k_: round(float(np.mean([r[k_] for r in rr])), 4) for k_ in ("alpha", "beta", "echo_share_of_variance_test", "scheduled_share_of_variance_test")}}
            for a in AL:
                d = {k_: round(float(np.mean([r[str(a)][k_] for r in rr])), 2) for k_ in ("gain_old", "gain_new", "new_over_old_points", "V_old_as_r106", "predicted_gain_new", "predicted_gain_old", "breach_plain", "breach_old", "breach_new")}
                x = np.array([r[str(a)]["new_over_old_points"] for r in rr]); d["new_over_old_se"] = round(float(x.std() / math.sqrt(len(x))), 2); d["new_over_old_share_of_books"] = round(float((x > 0).mean()), 2); d["gain_new_se"] = round(float(np.std([r[str(a)]["gain_new"] for r in rr]) / math.sqrt(len(rr))), 2); row[str(a)] = d
            row["follow_up"] = {"slope_test": round(float(np.mean([r["slope_of_squared_standardized_return_on_scheduled_share"]["test"] for r in rr])), 2), "slope_test_se": round(float(np.std([r["slope_of_squared_standardized_return_on_scheduled_share"]["test"] for r in rr]) / math.sqrt(len(rr))), 2), "slope_pre_test": round(float(np.mean([r["slope_of_squared_standardized_return_on_scheduled_share"]["pre_test"] for r in rr])), 2),
                                "heaviest_days_mean_squared_standardized_return_realized": round(float(np.mean([r["mean_squared_standardized_return_heaviest_5pct_days"]["realized"] for r in rr])), 2), "heaviest_days_scheduled": round(float(np.mean([r["mean_squared_standardized_return_heaviest_5pct_days"]["scheduled"] for r in rr])), 2),
                                "gain_by_theta_2.5pct": {th: round(float(np.mean([r["gain_by_theta_2.5pct"][th] for r in rr])), 2) for th in rr[0]["gain_by_theta_2.5pct"]}}
            OUT["books"][kind][str(N)] = row; a_ = row["0.025"]
            lg("%-10s N=%-4d alpha %.3f beta %.3f echo %.3f | old: realized %5.2f predicted %5.2f (r106's V %5.2f) | new: realized %5.2f (se %.2f) predicted %5.2f | new - old %5.2f (se %.2f, %.2f of books) | breach %.2f %.2f %.2f | 1%%: old %5.2f/%5.2f new %5.2f/%5.2f" % (kind, N, row["alpha"], row["beta"], row["echo_share_of_variance_test"], a_["gain_old"], a_["predicted_gain_old"], a_["V_old_as_r106"], a_["gain_new"], a_["gain_new_se"], a_["predicted_gain_new"], a_["new_over_old_points"], a_["new_over_old_se"], a_["new_over_old_share_of_books"], a_["breach_plain"], a_["breach_old"], a_["breach_new"], row["0.01"]["gain_old"], row["0.01"]["predicted_gain_old"], row["0.01"]["gain_new"], row["0.01"]["predicted_gain_new"]))
    for kind in OUT["books"]:
        for N, row in OUT["books"][kind].items(): f_ = row["follow_up"]; lg("follow-up %-10s N=%-4s slope test %5.2f (se %.2f) pre-test %5.2f | heaviest days: realized %5.2f scheduled %5.2f | gain by theta %s" % (kind, N, f_["slope_test"], f_["slope_test_se"], f_["slope_pre_test"], f_["heaviest_days_mean_squared_standardized_return_realized"], f_["heaviest_days_scheduled"], f_["gain_by_theta_2.5pct"]))
    json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1); lg("wrote %s" % os.path.join(OUTD, "sp500.json"))
