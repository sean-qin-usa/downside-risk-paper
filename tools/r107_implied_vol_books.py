# r107_implied_vol_books.py -- THE CALENDAR AGAINST THE VENDORS' METHOD: SPECIFIC RISK SCALED BY OPTION-IMPLIED VOLATILITY.
#
# r104 to r106: a hedged or long-short book's VaR is breached two to three times too often on heavy reporting days,
# under a top-down or a bottom-up model, and announcement dates repair it. The prior-work check (docs/PRIOR_WORK.md,
# Section 6) found that risk-model vendors already adjust specific risk around events, not with the calendar but by
# scaling a stock's specific-risk forecast by its implied-to-model volatility ratio (MSCI's Barra US trading model,
# 2015; Axioma's US Trading Horizon model, 2022). The comparison a reader from that side will ask for has not been
# run: does the implied-volatility adjustment already do what the dates do?
# There is an arithmetic reason to doubt it. A 30-day implied volatility spreads one announcement's variance over
# about 21 trading days. With a reaction-day variance ratio near 9, the implied variance is up about 40% for the whole
# month before a report, where the day itself needs about 840%. The adjustment can say that a report is coming; it
# cannot say which day.
#
# Universe and books: r106's (the S&P 500 firms with a return on every day 2005 to 2024; hedged and long-short
# equal-weighted books of 1 to 400 names, 40 draws; pre-test 2005 to 2015, test 2016 to 2024).
# Bottom-up model as r105: one factor (the equal-weighted return of the universe, GARCH-t), plus the sum of squared
# weights times each name's specific variance; the VaR is the model's volatility times the empirical quantile of the
# book's pre-test standardized returns. Specific variance of a name, five versions, all known the evening before:
#   P   plain: exponentially weighted mean of squared specific returns, half-life 42 days (the Barra trading model's)
#   I   P times the squared implied-to-model ratio: the 30-day at-the-money implied volatility at the previous close
#       over the model's total volatility, divided by that day's cross-sectional median (the level of the variance
#       premium) and by the firm's own median of the result over its previous 252 days (the firm's usual gap),
#       kept between 0.5 and 3. This is our reading of the published description, not a vendor's code.
#   C   calendar: the same average with the reaction day and the day after left out of it, times the pre-test variance
#       ratio of the specific return on those two days (two numbers for the universe)
#   IC  C times the same squared ratio as I
#   O   as C, but on the reaction day the announcement variance is the option-implied one of Dubinsky, Johannes, Kaeck
#       and Seeger: (IV30^2 - IV60^2) / (1/T30 - 1/T60) at the previous close, times one number b chosen on pre-test
#       reaction days by 2.5% quantile loss; C's ratio where it is missing. It needs the date as C does: it tests where
#       the size of the day's variance should come from, not whether the date is needed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-11-30). Known beforehand: r104 to r106; that the standardized 30- and
# 60-day options gave about half the realized announcement variance on the CRSP panel (r85); nothing of the daily
# implied-volatility file beyond its row count.
#  V1. P fails on heavy days as r105's plain model did: hedged books of 100 names, the 5% of test days with the
#      largest earnings share: its 2.5% VaR is breached on 5% to 9% of days.
#  V2. The implied-volatility adjustment helps on average and does not repair those days. I has the lower loss
#      against P over all days by 0.5% to 4% in hedged books of 100 names or more; on the heavy days it is still
#      breached on at least 4.5% of days at 100 names, and at least two thirds of P's excess over 2.5% remains.
#  V3. C against P: 0.8% to 2.5% lower loss at 100, 200 and 400 names; breached on at most 3.3% of the heavy days.
#  V4. The dates add to the implied-volatility adjustment: IC against I is at least 0.7% lower loss at 100, 200 and
#      400 names, and at least 60% of C's gain over P.
#  V5. I against C over all days at 100 names or more: within 1.5% either way (no call on the sign).
#  V6. Where the size of the day's variance comes from. Single names: O has the lower loss than C on reaction days,
#      by 1% to 6% of the loss on those days. Books of 100 names or more: O and C within 0.3% over all days.
# How to read it, fixed here. If V2 and V4 hold, the implied-volatility adjustment and the calendar are complements
# and the published vendor method does not deliver what the dates deliver in a hedged book. If I repairs the heavy
# days, the claim for books must be restated as "the dates or implied volatility", and what is left to the calendar is
# that it is free and exists for every firm.
# Usage: python tools/r107_implied_vol_books.py   (needs data/panels/sp500/ with optionm_iv.pkl: code/panels/download_optionm_sp500.py)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); AL = (0.01, 0.025); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r107"); os.makedirs(OUTD, exist_ok=True); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
START, TEST0 = pd.Timestamp("2005-01-03"), pd.Timestamp("2016-01-01"); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); LAM = 0.5 ** (1 / 42.0); MODELS = ("P", "I", "C", "IC", "O")
def cal_flags(a, dates):   # r93
    n = len(dates); d0 = pd.DatetimeIndex(a.str[:10]); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
    p = np.searchsorted(dates.values, d0.values); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates.values[p[inr]] == d0.values[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
    r0 = np.zeros(n); r0[p] = 1; r1 = np.zeros(n); r1[p[p + 1 < n] + 1] = 1; return r0, r1
def ewma(X2, skip=None):   # variance for day t from squared values through t-1; a skipped day leaves the average unchanged
    T, M = X2.shape; out = np.empty((T, M)); s = np.nanmean(X2[:63], 0)
    for t in range(T):
        out[t] = s; x = X2[t]; upd = np.isfinite(x) if skip is None else (np.isfinite(x) & ~skip[t]); s = np.where(upd, np.where(np.isfinite(s), LAM * s + (1 - LAM) * x, x), s)   # a firm with no return in the first 63 days starts at its first squared value
    return out

G = {}
def book(job):
    kind, N, seed = job; R, pre, rm = G["R"], G["pre"], G["rm"]; M = R.shape[1]; te = ~pre
    cols = np.array([seed]) if N == 1 else np.random.default_rng(1000 * N + seed).choice(M, N, replace=False); w = np.zeros(M)   # the books of r106
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N
    w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M if kind == "hedged" else w; w = w / float(np.std((R @ w)[pre])); rp = R @ w; w2 = w * w; mp = float(rp[pre].mean())
    vf = float(w @ G["b"]) ** 2 * G["vm"]; V = {m: vf + G["S_" + m] @ w2 for m in MODELS}; ex = G["EXC"] @ w2; sh = ex / V["P"]; top = te & (sh >= np.quantile(sh[te], 0.95)); r0 = te & (G["F0"][:, cols[0]] == 1) if N == 1 else None
    out = {"kind": kind, "N": N, "earnings_share_test": float(ex[te].mean() / np.mean((rp[te] - mp) ** 2))}
    for a in AL:
        VaR = {m: mp + np.sqrt(V[m]) * float(np.quantile(((rp - mp) / np.sqrt(V[m]))[pre], a)) for m in MODELS}; L = {m: pin(rp, VaR[m], a) for m in MODELS}; g = lambda ref, m, msk=te: 100 * float((L[ref] - L[m])[msk].sum() / L[ref][msk].sum())
        out[str(a)] = {"I_over_P": g("P", "I"), "C_over_P": g("P", "C"), "IC_over_P": g("P", "IC"), "IC_over_I": g("I", "IC"), "IC_over_C": g("C", "IC"), "C_over_I": g("I", "C"), "O_over_C": g("C", "O"), "O_over_P": g("P", "O"), "lowest": min(MODELS, key=lambda m: float(L[m][te].sum())),
                       **{"top5_" + k_: g(*k_.split("_over_")[::-1], top) for k_ in ("I_over_P", "C_over_P", "IC_over_I")}, **{"breach_top5_" + m: 100 * float((rp <= VaR[m])[top].mean()) for m in MODELS}, **{"breach_" + m: 100 * float((rp <= VaR[m])[te].mean()) for m in MODELS}}
        if r0 is not None and r0.sum() >= 20: out[str(a)]["reaction_days_O_over_C"] = g("C", "O", r0); out[str(a)]["reaction_days_loss_C"] = float(L["C"][r0].sum()); out[str(a)]["reaction_days_loss_O"] = float(L["O"][r0].sum())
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
    full = full[np.isfinite(S2[use]).all(0)]; M = len(full); Ra, F0a, F1a = R[:, full], F0[:, full], F1[:, full]; pre_a = np.asarray((dates >= START) & (dates < TEST0)); fid = firms[full]   # r106's 478 firms; "a" arrays run over all days from 2004
    # ---- specific returns and the five specific variances (computed over all days, cut to 2005-2024 below)
    rm_a = np.nanmean(Ra, 1); ab = np.array([np.polyfit(rm_a[pre_a], Ra[pre_a, j], 1) for j in range(M)]); b = ab[:, 0]; E = Ra - ab[:, 1][None, :] - rm_a[:, None] * b[None, :]; E2 = E ** 2; msk = (F0a == 1) | (F1a == 1)
    SP = ewma(E2); SM = ewma(E2, msk); U = E2 / SM; ordn = pre_a[:, None] & ~msk & np.isfinite(U); base = float(U[ordn].mean()); k0 = float(U[pre_a[:, None] & (F0a == 1) & np.isfinite(U)].mean() / base); k1 = float(U[pre_a[:, None] & (F1a == 1) & np.isfinite(U)].mean() / base)
    SC = SM * (1 + (k0 - 1) * F0a + (k1 - 1) * F1a); vm_a = pd.Series(rm_a ** 2).ewm(halflife=42, adjust=False).mean().shift(1).bfill().values   # the factor's variance for the ratio only
    O = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "optionm_iv.pkl")); piv = lambda c: O.pivot(index="date", columns="permco", values=c).reindex(index=dates, columns=fid).ffill(limit=5).shift(1).values   # the previous close
    IV30, IV60 = piv("iv30"), piv("iv60"); tot = np.sqrt(252.0 * (b[None, :] ** 2 * vm_a[:, None] + SP)) / 100.0; Q = IV30 / tot; Qn = Q / np.nanmedian(Q, 1, keepdims=True); Qm = pd.DataFrame(Qn).rolling(252, min_periods=126).median().shift(1).values
    adj = np.clip(np.where(np.isfinite(Qn / Qm), Qn / Qm, 1.0), 0.5, 3.0) ** 2; SI = SP * adj; SIC = SC * adj
    J = 1e4 * np.maximum(IV30 ** 2 - IV60 ** 2, 0) / (365 / 30 - 365 / 60); hasJ = np.isfinite(J) & (F0a == 1)   # daily percent squared, total return
    ii, jj = np.where(pre_a[:, None] & hasJ); nq = np.array([np.quantile((E[pre_a, j] / np.sqrt(SM[pre_a, j]))[~msk[pre_a, j]], 0.025) for j in range(M)])   # each firm's pre-test 2.5% quantile of its ordinary standardized specific return
    BG = np.round(np.arange(0.2, 8.001, 0.1), 2); bO = float(BG[int(np.argmin([pin(E[ii, jj], np.sqrt(SM[ii, jj] + bb * J[ii, jj]) * nq[jj], 0.025).sum() for bb in BG]))]); SO = np.where(hasJ, SM + bO * np.nan_to_num(J), SC)
    lg("%d firms; variance ratio of the specific return on the reaction day %.2f, the day after %.2f; implied volatility on %.1f%% of firm-days; b for the option-implied announcement variance %.1f (pre-test reaction days with it: %d); median squared ratio on the reaction day %.2f, in the 21 days before %.2f, other days %.2f" % (
        M, k0, k1, 100 * float(np.isfinite(IV30[use]).mean()), bO, len(ii), float(np.median(adj[use][F0a[use] == 1])), float(np.median(adj[use][(pd.DataFrame(F0a).iloc[::-1].rolling(21, min_periods=1).max().iloc[::-1].shift(-1).values == 1)[use]])), float(np.median(adj[use][~msk[use]]))))
    pre = pre_a[use]; te = ~pre; rm = rm_a[use]; pm = arch_model(rm[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; vm = np.asarray(arch_model(rm, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pm.values).conditional_volatility) ** 2
    G.update(R=Ra[use], pre=pre, rm=rm, b=b, vm=vm, F0=F0a[use], EXC=(SC - SM)[use], S_P=SP[use], S_I=SI[use], S_C=SC[use], S_IC=SIC[use], S_O=SO[use]); K = int(os.environ.get("R107_DRAWS", "40")); SZ = [n for n in (1, 10, 20, 50, 100, 200, 400) if n < M]
    jobs = [("hedged", N, s) for N in SZ for s in (range(M) if N == 1 else range(K))] + [("long-short", N, s) for N in SZ if N % 2 == 0 for s in range(K)]
    with Pool(int(os.environ.get("R107_WORKERS", "15"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": "S&P 500 members with a return on every day 2005-2024", "predictions_written_before_run": "see the script header (V1-V6)", "firms": M, "test_days": int(te.sum()), "variance_ratio_of_the_specific_return_pre_test": {"reaction day": round(k0, 2), "day after": round(k1, 2)}, "b_option_implied_announcement_variance": bO,
           "share_of_firm_days_with_implied_volatility": round(float(np.isfinite(IV30[use]).mean()), 4), "share_of_test_reaction_days_with_option_implied_variance": round(float(hasJ[use][te].sum() / (F0a[use][te] == 1).sum()), 3), "books": {}}
    KEYS = ("I_over_P", "C_over_P", "IC_over_P", "IC_over_I", "IC_over_C", "C_over_I", "O_over_C", "O_over_P", "top5_I_over_P", "top5_C_over_P", "top5_IC_over_I")
    for kind in ("hedged", "long-short"):
        OUT["books"][kind] = {}
        for N in sorted({r["N"] for r in res if r["kind"] == kind}):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), "earnings_share_test": round(float(np.mean([r["earnings_share_test"] for r in rr])), 4)}
            for a in AL:
                d = {}
                for k_ in KEYS: g = np.array([r[str(a)][k_] for r in rr]); d[k_] = {"gain_pct": round(float(g.mean()), 2), "se_across_books": round(float(g.std() / math.sqrt(len(g))), 2), "share_of_books_with_gain": round(float((g > 0).mean()), 2)}
                d["lowest_loss_share_of_books"] = {m: round(float(np.mean([r[str(a)]["lowest"] == m for r in rr])), 2) for m in MODELS}; d["breach_top5"] = {m: round(float(np.mean([r[str(a)]["breach_top5_" + m] for r in rr])), 2) for m in MODELS}; d["breach"] = {m: round(float(np.mean([r[str(a)]["breach_" + m] for r in rr])), 2) for m in MODELS}
                if N == 1: x = [r[str(a)] for r in rr if "reaction_days_loss_C" in r[str(a)]]; d["reaction_days_O_over_C_pooled_pct"] = round(100 * float(1 - sum(v["reaction_days_loss_O"] for v in x) / sum(v["reaction_days_loss_C"] for v in x)), 2); d["reaction_days_O_over_C_share_of_firms_with_gain"] = round(float(np.mean([v["reaction_days_O_over_C"] > 0 for v in x])), 2)
                row[str(a)] = d
            OUT["books"][kind][str(N)] = row; a_ = row["0.025"]; gp = lambda k_: a_[k_]["gain_pct"]
            lg("%-10s N=%-4d I/P %5.2f  C/P %5.2f  IC/P %5.2f  IC/I %5.2f (%s, %.2f)  C/I %5.2f  O/C %5.2f | heavy days: I/P %5.2f C/P %5.2f IC/I %5.2f breach %s | all-day breach %s | lowest %s%s" % (kind, N, gp("I_over_P"), gp("C_over_P"), gp("IC_over_P"), gp("IC_over_I"), a_["IC_over_I"]["se_across_books"], a_["IC_over_I"]["share_of_books_with_gain"], gp("C_over_I"), gp("O_over_C"), gp("top5_I_over_P"), gp("top5_C_over_P"), gp("top5_IC_over_I"), a_["breach_top5"], a_["breach"], a_["lowest_loss_share_of_books"], (" | reaction days O/C %s" % a_.get("reaction_days_O_over_C_pooled_pct")) if N == 1 else ""))
    json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1); lg("wrote %s" % os.path.join(OUTD, "sp500.json"))
