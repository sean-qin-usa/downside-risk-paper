# r108_signal_books.py -- LONG-SHORT BOOKS CHOSEN BY A SIGNAL: MOMENTUM, REVERSAL, SIZE, LOW VOLATILITY.
#
# r104 to r107 used books drawn at random. A long-short equity book is chosen by a signal, and a signal can load on
# the calendar (a reversal sort is full of firms that have just reported; a volatility sort is not neutral to the
# market). The claim for books has to hold for the portfolios people run. Four textbook sorts on the universe of r106
# (478 S&P 500 firms with a return on every day 2005 to 2024), rebuilt on the first trading day of each month from
# what was known at the previous close, equal weights, long the top fifth (or tenth) and short the bottom fifth:
#   momentum         return over the 252 days ending 21 days earlier
#   reversal         minus the return over the last 21 days
#   size             minus the market value (long small, short large)
#   low volatility   minus the firm's 63-day ordinary variance (long calm, short volatile)
# Each as it is (equal money long and short) and beta-hedged (less its beta on the equal-weighted universe over the
# previous 252 days, known the day before, times that return). For each of the sixteen series: its own GARCH-t fitted
# on 2005 to 2015, and the informed VaR of r106 (the day's announcement variance, sum of squared weight times
# (kappa - 1) times the firm's variance over the names reporting, added and its pre-test average share removed). Test
# 2016 to 2024. One series per book, so each gain has a Diebold-Mariano statistic (Newey-West, 10 lags), not a
# standard error across draws.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-30). Known beforehand: r106 (random long-short and hedged books of 100
# to 400 names: gain 1.2% to 1.8% at 2.5%, earnings share of variance 18% to 20%, plain VaR breached on 6% to 7% of the
# heaviest 5% of days and the informed VaR on about 2%).
#  W1. Beta-hedged quintile books: the gain at 2.5% is between 0.5% and 2.5% for each of the four signals, with a mean
#      of 0.8% to 1.8% and a DM statistic above 1.5 for at least three.
#  W2. Not hedged: momentum, reversal and size gain 0.3% to 2%; low volatility gains under 1% and has less than half
#      the earnings share of variance of its hedged version, because the book is short the market and the market's
#      variance takes its place.
#  W3. The earnings share of variance of the four hedged quintile books is 12% to 25%.
#  W4. Heavy days: over the four hedged quintile books the plain VaR is breached on at least 4.5% of the 5% of days
#      with the largest earnings share on average, and the informed VaR on at most 3.3%.
#  W5. Decile books (48 names a side) gain at least as much as quintile books for at least three of the four signals.
# How to read it, fixed here. If W1 and W4 hold, the result for hedged books is not a property of random books and
# applies to the standard signal-sorted portfolios. If the hedged signal books show no gain, the claim is limited to
# books whose holdings are unrelated to the calendar.
# Usage: python tools/r108_signal_books.py        (needs data/panels/sp500/ and data/panels/earnings_ibes_sp500/)
import os, sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); AL = (0.01, 0.025); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r108"); os.makedirs(OUTD, exist_ok=True)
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
# ---- the signals, known at the previous close
lr = pd.DataFrame(np.log1p(np.nan_to_num(Ra) / 100.0)).where(np.isfinite(Ra)); SIG = {"momentum": (lr.rolling(231, min_periods=200).sum().shift(22)).values, "reversal": -(lr.rolling(21, min_periods=15).sum().shift(1)).values, "size": -Ca, "low volatility": -S2}
mon = pd.Series(dates.to_period("M")); first = np.asarray(mon != mon.shift(1)); ti = np.flatnonzero(use)
def weights(sig, frac):   # equal weights, long the top and short the bottom fraction, gross exposure 1; rebuilt on the first trading day of each month
    W = np.zeros((T, M)); w = np.zeros(M)
    for t in range(T):
        if first[t] and use[t]:
            s = sig[t]; ok = np.flatnonzero(np.isfinite(s)); k = int(round(frac * len(ok))); order = ok[np.argsort(s[ok], kind="stable")]; w = np.zeros(M); w[order[-k:]] = 0.5 / k; w[order[:k]] = -0.5 / k
        W[t] = w
    return W
def core(rp, ex, idio):
    p = pre_a[use]; t = ~p; c0 = float(np.std(rp[p])); rp = rp / c0; ex = ex / c0 ** 2; idio = idio / c0 ** 2   # unit pre-test volatility, for the optimiser
    pr = arch_model(rp[p], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; s = np.sqrt(np.maximum(v + ex - ex[p].mean() / v[p].mean() * v, 0.25 * v) / v); top = t & (ex / v >= np.quantile((ex / v)[t], 0.95))
    out = {"earnings_share_of_variance_test_pct": round(100 * float(ex[t].mean() / np.mean((rp[t] - mu) ** 2)), 1)}
    # FOLLOW-UP, WRITTEN AFTER THE RUN WAS SEEN (2026-11-30; no prediction). W1, W3 and W4 fail: the signal books have an
    # earnings share of variance of 1% to 3%, not 12% to 25%, and no gain. The suspected reason is the law itself: a
    # book sorted on a characteristic holds that characteristic's common factor, a market hedge does not remove it, and
    # that factor's variance drowns the announcements as the market's does in a long-only book. Two numbers to check
    # it: the part of the book's variance that is firm-specific (the sum of squared weight times the firm's own
    # variance, announcements included, over the book's realized variance), and the earnings share of that part, which
    # the law says is the same in every book.
    out["firm_specific_share_of_variance_test_pct"] = round(100 * float((idio + ex)[t].mean() / np.mean((rp[t] - mu) ** 2)), 1); out["earnings_share_of_the_firm_specific_part_pct"] = round(100 * float(ex[t].mean() / (idio + ex)[t].mean()), 1)
    for a in AL:
        q = tq(a, nu); Lu = pin(rp, mu + sig * q, a); Li = pin(rp, mu + sig * s * q, a)
        out[str(a)] = {"gain_pct": round(100 * float((Lu - Li)[t].sum() / Lu[t].sum()), 2), "DM": round(nw((Lu - Li)[t]), 2), "breach_plain_pct": round(100 * float((rp <= mu + sig * q)[t].mean()), 2), "breach_informed_pct": round(100 * float((rp <= mu + sig * s * q)[t].mean()), 2),
                       "breach_top5_plain_pct": round(100 * float((rp <= mu + sig * q)[top].mean()), 2), "breach_top5_informed_pct": round(100 * float((rp <= mu + sig * s * q)[top].mean()), 2)}
    return out
OUT = {"universe": "S&P 500 members with a return on every day 2005-2024", "predictions_written_before_run": "see the script header (W1-W5)", "firms": M, "test_days": int((~pre_a[use]).sum()), "variance_ratio_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)}, "books": {}}
Rz = np.nan_to_num(Ra)
for name, sig in SIG.items():
    for lab, frac in (("quintiles", 0.2), ("deciles", 0.1)):
        W = weights(sig, frac); raw = (W * Rz).sum(1); beta = (pd.Series(raw).rolling(252, min_periods=126).cov(pd.Series(rm)) / pd.Series(rm).rolling(252, min_periods=126).var()).shift(1).fillna(0.0).values
        Wh = W - beta[:, None] / M; hed = raw - beta * rm; row = {"names_a_side": int((W[ti[-1]] > 0).sum()), "mean_beta_test": round(float(beta[use][~pre_a[use]].mean()), 3), "share_of_long_side_reporting_within_21_days_before_the_sort": None,
                                                                 "as it is": core(raw[use], ((W ** 2) * EX).sum(1)[use], ((W ** 2) * S2).sum(1)[use]), "beta-hedged": core(hed[use], ((Wh ** 2) * EX).sum(1)[use], ((Wh ** 2) * S2).sum(1)[use])}
        row.pop("share_of_long_side_reporting_within_21_days_before_the_sort"); OUT["books"]["%s, %s" % (name, lab)] = row
        for k_ in ("as it is", "beta-hedged"): r_ = row[k_]; print("%-28s %-12s share %5.1f%% (firm-specific part %5.1f%%, earnings share of it %5.1f%%) | 2.5%%: gain %5.2f (DM %5.2f) top5 breach %5.2f -> %5.2f, all %4.2f -> %4.2f | 1%%: gain %5.2f (DM %5.2f) | beta %.2f" % ("%s, %s" % (name, lab), k_, r_["earnings_share_of_variance_test_pct"], r_["firm_specific_share_of_variance_test_pct"], r_["earnings_share_of_the_firm_specific_part_pct"], r_["0.025"]["gain_pct"], r_["0.025"]["DM"], r_["0.025"]["breach_top5_plain_pct"], r_["0.025"]["breach_top5_informed_pct"], r_["0.025"]["breach_plain_pct"], r_["0.025"]["breach_informed_pct"], r_["0.01"]["gain_pct"], r_["0.01"]["DM"], row["mean_beta_test"]), flush=True)
hq = [OUT["books"]["%s, quintiles" % n]["beta-hedged"] for n in SIG]; OUT["hedged_quintile_books_mean"] = {"gain_2.5pct": round(float(np.mean([h["0.025"]["gain_pct"] for h in hq])), 2), "gain_1pct": round(float(np.mean([h["0.01"]["gain_pct"] for h in hq])), 2), "earnings_share_pct": round(float(np.mean([h["earnings_share_of_variance_test_pct"] for h in hq])), 1),
                                                                                                             "breach_top5_plain_pct": round(float(np.mean([h["0.025"]["breach_top5_plain_pct"] for h in hq])), 2), "breach_top5_informed_pct": round(float(np.mean([h["0.025"]["breach_top5_informed_pct"] for h in hq])), 2)}
# the same two numbers for random books of r106's kind (40 draws, 96 names a side, equal weights, not hedged), for comparison
rb = []
for sd in range(40):
    cols = np.random.default_rng(1000 * 192 + sd).choice(M, 192, replace=False); w = np.zeros(M); w[cols[:96]] = 0.5 / 96; w[cols[96:]] = -0.5 / 96; rb.append(core((Rz[use] @ w), (EX[use] @ (w * w)), (S2[use] @ (w * w))))
OUT["random_long_short_books_96_a_side_mean"] = {k_: round(float(np.mean([r_[k_] for r_ in rb])), 1) for k_ in ("earnings_share_of_variance_test_pct", "firm_specific_share_of_variance_test_pct", "earnings_share_of_the_firm_specific_part_pct")}; OUT["random_long_short_books_96_a_side_mean"]["gain_2.5pct"] = round(float(np.mean([r_["0.025"]["gain_pct"] for r_ in rb])), 2)
print("random long-short books, 96 a side, mean:", OUT["random_long_short_books_96_a_side_mean"])
# SECOND FOLLOW-UP, WRITTEN AFTER THE FIRST AND BEFORE IT WAS RUN (2026-11-30). The first follow-up: announcements are
# 11.7% to 12.6% of the firm-specific part of the variance in every one of the sixteen signal books and 12.4% in random
# books, and the firm-specific part is 6% to 25% of a signal book's variance. So the calendar's value to a book should
# depend on one number, how much of the book's variance is firm-specific, and real books lie between the two cases.
# Mixtures: a random long-short book (96 a side) and the momentum quintile book, each scaled to unit pre-test
# volatility, with a share q of the mixture's variance from the momentum book, q = 0, 0.25, 0.5, 0.75, 0.9, 1; 40
# random books per q.
#  X1. The gain at 2.5% falls monotonically in q.
#  X2. It falls faster than in proportion (the value of a scale correction goes with the square of its size): at
#      q = 0.5 the gain is 15% to 45% of the gain at q = 0, that is 0.15% to 0.6%.
#  X3. At q = 0.75 the gain is under 0.25%.
mw = weights(SIG["momentum"], 0.2); pm_ = pre_a[use]; sm_ = float(np.std((mw * Rz).sum(1)[use][pm_])); OUT["mixtures_of_a_random_book_and_the_momentum_book"] = {}
for q_ in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
    rr_ = []
    for sd in range(40):
        cols = np.random.default_rng(1000 * 192 + sd).choice(M, 192, replace=False); w = np.zeros(M); w[cols[:96]] = 0.5 / 96; w[cols[96:]] = -0.5 / 96; sr_ = float(np.std((Rz[use] @ w)[pm_])); Wq = math.sqrt(1 - q_) / sr_ * w[None, :] + math.sqrt(q_) / sm_ * mw
        rr_.append(core((Wq * Rz).sum(1)[use], ((Wq ** 2) * EX).sum(1)[use], ((Wq ** 2) * S2).sum(1)[use]))
    g_ = np.array([r_["0.025"]["gain_pct"] for r_ in rr_]); OUT["mixtures_of_a_random_book_and_the_momentum_book"][str(q_)] = {"earnings_share_of_variance_test_pct": round(float(np.mean([r_["earnings_share_of_variance_test_pct"] for r_ in rr_])), 1), "firm_specific_share_of_variance_test_pct": round(float(np.mean([r_["firm_specific_share_of_variance_test_pct"] for r_ in rr_])), 1),
        "gain_2.5pct": round(float(g_.mean()), 2), "se_across_books": round(float(g_.std() / math.sqrt(len(g_))), 2), "share_of_books_with_gain": round(float((g_ > 0).mean()), 2), "gain_1pct": round(float(np.mean([r_["0.01"]["gain_pct"] for r_ in rr_])), 2),
        "breach_top5_plain_pct": round(float(np.mean([r_["0.025"]["breach_top5_plain_pct"] for r_ in rr_])), 2), "breach_top5_informed_pct": round(float(np.mean([r_["0.025"]["breach_top5_informed_pct"] for r_ in rr_])), 2)}
    print("mixture, share of variance from the momentum book %.2f: %s" % (q_, OUT["mixtures_of_a_random_book_and_the_momentum_book"][str(q_)]), flush=True)
# THIRD FOLLOW-UP, WRITTEN AFTER THE SECOND AND BEFORE IT WAS RUN (2026-11-30). The second: the gain is 1.26% with no
# momentum book in the mixture, 0.22% (standard error 0.18) at a quarter of the variance, and nothing from a half; X2
# fails, the fall is much faster than the square of the firm-specific share (which gives 0.7% and 0.3%). Yet the plain
# VaR is still breached on 6.4%, 5.9% and 5.0% of the heaviest days at a quarter, a half and three quarters. The
# top-down correction may be to blame: it adds the announcement variance to the book's GARCH variance and removes an
# average share in proportion to that variance, which is wrong when part of the variance is a factor whose volatility
# moves on its own. A bottom-up model keeps the two apart: the momentum book's GARCH-t variance times its squared
# weight, plus the random book's specific variance (r107's exponentially weighted average of squared specific returns,
# half-life 42 days, plain or with the reaction day and the day after left out and two variance ratios), the VaR by
# the empirical quantile of the mixture's pre-test standardized returns.
#  Y1. Bottom-up, calendar against plain: the gain at 2.5% is 0.35% to 1.0% at a quarter and 0.1% to 0.6% at a half,
#      positive for at least 70% of the books at a quarter.
#  Y2. At q = 0 it is within 0.5 points of the top-down gain (1.26%).
# If Y1 fails low as well, the limit is real: a book with a quarter or more of its variance in a common factor gets
# nothing from the dates in its total VaR, whatever the model.
LAM = 0.5 ** (1 / 42.0)
def ewma(X2, skip=None):   # r107
    out = np.empty(X2.shape); s_ = np.nanmean(X2[:63], 0)
    for t_ in range(X2.shape[0]):
        out[t_] = s_; x_ = X2[t_]; upd = np.isfinite(x_) if skip is None else (np.isfinite(x_) & ~skip[t_]); s_ = np.where(upd, np.where(np.isfinite(s_), LAM * s_ + (1 - LAM) * x_, x_), s_)
    return out
ab = np.array([np.polyfit(rm[pre_a], Ra[pre_a, j], 1) for j in range(M)]); Es = Ra - ab[:, 1][None, :] - rm[:, None] * ab[:, 0][None, :]; E2 = Es ** 2; mk_ = (F0a == 1) | (F1a == 1); SPl = ewma(E2); SMk = ewma(E2, mk_); Ue = E2 / SMk
be_ = float(Ue[pre_a[:, None] & ~mk_ & np.isfinite(Ue)].mean()); k0e = float(Ue[pre_a[:, None] & (F0a == 1) & np.isfinite(Ue)].mean() / be_); k1e = float(Ue[pre_a[:, None] & (F1a == 1) & np.isfinite(Ue)].mean() / be_); SCa = SMk * (1 + (k0e - 1) * F0a + (k1e - 1) * F1a)
rmom = (mw * Rz).sum(1)[use] / sm_; pmo = arch_model(rmom[pm_], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; vmo = np.asarray(arch_model(rmom, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pmo.values).conditional_volatility) ** 2; OUT["mixtures_bottom_up"] = {}; te_ = ~pm_
for q_ in (0.0, 0.25, 0.5, 0.75):
    gg = {0.025: [], 0.01: []}; bt = {"plain": [], "calendar": []}
    for sd in range(40):
        cols = np.random.default_rng(1000 * 192 + sd).choice(M, 192, replace=False); w = np.zeros(M); w[cols[:96]] = 0.5 / 96; w[cols[96:]] = -0.5 / 96; sr_ = float(np.std((Rz[use] @ w)[pm_])); wr = math.sqrt(1 - q_) / sr_ * w; rp = Rz[use] @ wr + math.sqrt(q_) * rmom; mp_ = float(rp[pm_].mean())
        V_ = {"plain": q_ * vmo + SPl[use] @ (wr * wr), "calendar": q_ * vmo + SCa[use] @ (wr * wr)}; exs = ((SCa - SMk)[use] @ (wr * wr)) / V_["plain"]; top_ = te_ & (exs >= np.quantile(exs[te_], 0.95))
        for a_ in AL:
            Lq = {m_: pin(rp, mp_ + np.sqrt(v_) * float(np.quantile(((rp - mp_) / np.sqrt(v_))[pm_], a_)), a_) for m_, v_ in V_.items()}; gg[a_].append(100 * float((Lq["plain"] - Lq["calendar"])[te_].sum() / Lq["plain"][te_].sum()))
        for m_, v_ in V_.items(): bt[m_].append(100 * float((rp <= mp_ + np.sqrt(v_) * float(np.quantile(((rp - mp_) / np.sqrt(v_))[pm_], 0.025)))[top_].mean()))
    g_ = np.array(gg[0.025]); OUT["mixtures_bottom_up"][str(q_)] = {"gain_2.5pct": round(float(g_.mean()), 2), "se_across_books": round(float(g_.std() / math.sqrt(len(g_))), 2), "share_of_books_with_gain": round(float((g_ > 0).mean()), 2), "gain_1pct": round(float(np.mean(gg[0.01])), 2), "breach_top5_plain_pct": round(float(np.mean(bt["plain"])), 2), "breach_top5_calendar_pct": round(float(np.mean(bt["calendar"])), 2)}
    print("bottom-up mixture, share of variance from the momentum book %.2f: %s" % (q_, OUT["mixtures_bottom_up"][str(q_)]), flush=True)
print("hedged quintile books, mean:", OUT["hedged_quintile_books_mean"]); json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1)
