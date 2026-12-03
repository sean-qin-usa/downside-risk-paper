# r138: the announcement variance that options imply, against the model's.
#
# Options price the date. The evening before a report, the term structure of implied volatility says how much
# variance the market expects from the announcement: if a T-day option's implied variance is IV_T^2 = s^2 + A / T,
# two maturities that both span the announcement give A = (IV_1^2 - IV_2^2) / (1 / T_1 - 1 / T_2) (Dubinsky, Johannes,
# Kaeck and Seeger 2019). The paper's comparison of that number with the firm's own history (r85, results note 9.3)
# was on 186 stocks and the eight-announcement form of the announcement variance. Here it is made against the
# paper's model (r127: the firm's level, the common level, the scale term) on the S&P 500 firms of r107 that are
# among the 1,830 stocks, with OptionMetrics standardized at-the-money options of 10, 30 and 60 calendar days at the
# close before each reaction day (data/panels/sp500/optionm_iv.pkl, pulled for r107).
# Forms for the reaction day's variance, the daily clock h and everything else being the model's:
#   the model    h + J                           (J from the saved rows; nothing chosen here)
#   O(a,b)       h + s max(A_ab, 0)              one number s per pair of maturities: 10/30, 30/60, 10/60
#   O+(a,b)      h + b hbar_i + s max(A_ab, 0)   two numbers (an intercept in units of the firm's ordinary variance)
#   both         h + a J + s max(A, 0)           the model's and the options' (the pair with the highest likelihood
#                                                before 2016 among the three), two numbers
# Every number is fitted by likelihood on reaction days before 2016 and scored on reaction days of 2016 to 2024.
#
# Written on 2026-12-03 with every result to r137 known, and from the earlier option runs: on the 186-stock panel
# the option-implied variance was 14% to 15% worse than the eight-announcement form on reaction days, and 4.6%
# better (not significant) for the 74 largest firms; in r107 it was 2.4% worse than a constant ratio for single
# S&P names on the reaction day and about 1% better for books. The implied-volatility file has been used only
# through r107; before these predictions were written its columns, row count and overlap with the 1,830 stocks (425
# share classes) were looked at and no implied volatility was examined. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  O1. At least 400 firms and at least 85% of their reaction days have the three implied volatilities.
#  O2. On reaction days of 2016 to 2024 each one-number option form has a quantile loss at 2.5% between 4% lower and
#      8% higher than the model's; for the best pair the Diebold-Mariano statistic is under 2.5 in absolute value;
#      30/60 is the worst of the three pairs.
#  O3. The best pair's 2.5% VaR is breached on 2.0% to 3.4% of reaction days, and its mean squared standardized
#      surprise there differs by less than 0.12 between the years before 2016 and after: options follow the level
#      of announcement variance without being told.
#  O4. The two carry different information. In "both" each coefficient is positive and a is between 0.3 and 0.8; its
#      loss on reaction days is lower than the model's by 1% to 5% at 2.5% (Diebold-Mariano above 2.5) and lower
#      than the option form's (above 2.5).
#  O5. Over all days of these firms "both" is ahead of the model by 0.05 to 0.35 points of GARCH-t's loss at 2.5%.
# How to read it. If O4 holds, the paper says that for firms with liquid options the option-implied announcement
# variance adds to the model's and neither replaces the other; the date is needed for both, since the formula is
# evaluated the evening before a known reaction day. If an option form alone beats the model with a statistic above
# 2.5, the paper says that where liquid options exist they give the better forecast of the size, and the model is
# what a forecaster has for the other firms and markets. If the model beats every option form (above 2.5), the
# earlier finding for large firms is reversed and the paper says so.
#
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-03). The run above used 31 firms and 24% of the matched firms' reaction
# days, so O1 failed by a wide margin: the file's 10-day column is empty before 2010 and present on under half of
# the days afterwards, while the 30- and 60-day columns are present on 99.1% of reaction days (counted after the
# run; I had looked at the columns' names and not at how full they were). That run is kept as it is
# (universe.json) and graded as it is. On its 31 firms the one-number option forms had 6% to 10% higher loss than
# the model's at 2.5% (Diebold-Mariano -1.2 to -2.1), the 30/60 pair had the highest likelihood before 2016, and
# "both" put 0.86 on the model's J and 0.27 on the options' with a loss 0.8% lower (0.6). The follow-up below is
# the same code with the 30/60 pair alone (R138_PAIR=30/60), so that every matched firm with twelve reaction days
# before 2016 is used; it writes universe_30_60.json. PREDICTIONS FOR THE FOLLOW-UP, WRITTEN WITH THE 31-FIRM RUN
# KNOWN AND BEFORE THE FOLLOW-UP WAS RUN:
#  F1. O(30/60) has a loss on reaction days 3% to 12% higher than the model's at 2.5%, with a Diebold-Mariano
#      statistic beyond -2.5; with the intercept (O+) it is between 4% higher and 1% lower.
#  F2. O(30/60)'s 2.5% VaR is breached on 2.5% to 4.0% of reaction days; its mean squared standardized surprise
#      differs by less than 0.15 between the two periods.
#  F3. In "both" a is between 0.6 and 0.95 and s between 0.1 and 0.5; its loss on reaction days is lower than the
#      model's by 0.2% to 2% at 2.5% with a statistic above 2, and lower than O(30/60)'s by 4% to 12% (above 2.5).
#  F4. Over all days "both" is ahead of the model by 0.01 to 0.08 points of GARCH-t's loss at 2.5%.
# Usage: python tools/r138_options_against_the_model.py
#        R138_PAIR=30/60 python tools/r138_options_against_the_model.py     (the follow-up)
#        (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/ and data/panels/sp500/optionm_iv.pkl)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.environ.get("R138_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r138"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
PAIRS = (("10/30", "iv10", 10, "iv30", 30), ("30/60", "iv30", 30, "iv60", 60), ("10/60", "iv10", 10, "iv60", 60)); ONLY = os.environ.get("R138_PAIR")
if ONLY: PAIRS = tuple(p_ for p_ in PAIRS if p_[0] == ONLY)
CI = sorted({("iv10", "iv30", "iv60").index(c) for p_ in PAIRS for c in (p_[1], p_[3])})
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); names = Z["names"].astype(np.int64); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    O = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "optionm_iv.pkl")); O = O[O.permno.astype(np.int64).isin(names)]; O["k"] = O.permno.astype(np.int64) * 100000 + (O.date.values.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64); O = O.drop_duplicates("k").set_index("k")
    inO = np.isin(names[nid], O.permno.astype(np.int64).unique()); pre = ~te; r0 = typ == 0; o = typ == 2; N = int(nid.max()) + 1; hb = (np.bincount(nid[o & pre], h[o & pre], N) / np.maximum(np.bincount(nid[o & pre], minlength=N), 1))[nid]
    rr = np.flatnonzero(r0 & inO); rr = rr[(rr > 0) & (nid[np.maximum(rr - 1, 0)] == nid[rr])]; kk = names[nid[rr]] * 100000 + dd[rr - 1].astype(np.int64); IV = O.reindex(kk)[["iv10", "iv30", "iv60"]].values.astype(float); ok = np.isfinite(IV[:, CI]).all(1) & (IV[:, CI] > 0).all(1)
    cntp = np.bincount(nid[rr[ok & pre[rr]]], minlength=N); good = ok & (cntp[nid[rr]] >= 12); ri = rr[good]; IVg = dict(zip(("iv10", "iv30", "iv60"), IV[good].T)); P = pre[ri]; Tm = te[ri]; e = (y - mu)[ri]; hh, nn, J, hbr = h[ri], nu[ri], (v - h)[ri], hb[ri]; dm = T.dmf(dd[ri])
    OUT = {"universe": "S&P 500 firms of r107 that are among the 1,830 stocks, reaction days with standardized 10-, 30- and 60-day at-the-money implied volatilities at the previous close; fitted before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (O1-O5)" if not ONLY else "see the script header (F1-F4, written after the 31-firm run was seen and before this one)", "pairs of maturities": [p_[0] for p_ in PAIRS], "firms matched": int(len(np.unique(nid[rr]))), "firms used": int(len(np.unique(nid[ri]))), "share of the matched firms' reaction days with the three implied volatilities" if not ONLY else "share of the matched firms' reaction days with the two implied volatilities": R(ok.mean(), 4), "reaction days used, before 2016 / 2016-2024": [int(P.sum()), int(Tm.sum())]}
    A = {lab: 1e4 * (IVg[c1] ** 2 - IVg[c2] ** 2) / (365.0 / d1 - 365.0 / d2) for lab, c1, d1, c2, d2 in PAIRS}; Ap = {k: np.maximum(a_, 0.0) for k, a_ in A.items()}; ll = lambda vv, m: float(M.ldens(e[m], vv[m], nn[m]).sum())
    OUT["the option-implied announcement variance"] = {k: {"share not positive": R((a_ <= 0).mean(), 4), "median relative to the model's J, before 2016 / 2016-2024": [R(np.median((Ap[k] / J)[P])), R(np.median((Ap[k] / J)[Tm]))], "rank correlation with the model's J, 2016-2024": R(pd.Series(Ap[k][Tm]).corr(pd.Series(J[Tm]), method="spearman")), "rank correlation with the squared surprise, 2016-2024": R(pd.Series(Ap[k][Tm]).corr(pd.Series(e[Tm] ** 2), method="spearman"))} for k, a_ in A.items()}
    OUT["the option-implied announcement variance"]["the model's J: rank correlation with the squared surprise, 2016-2024"] = R(pd.Series(J[Tm]).corr(pd.Series(e[Tm] ** 2), method="spearman")); lg(json.dumps({k: OUT[k] for k in list(OUT)[2:]}))
    V = {"the model": hh + J}; PAR = {}
    for k in Ap:
        r1_ = optimize.minimize_scalar(lambda s: -ll(hh + s * Ap[k], P), bounds=(0.01, 20.0), method="bounded"); V["O(%s)" % k] = hh + r1_.x * Ap[k]; PAR["O(%s)" % k] = {"s": R(r1_.x), "log-likelihood before 2016 less the model's": R(-r1_.fun - ll(V["the model"], P), 1)}
        r2_ = optimize.minimize(lambda q: -ll(hh + q[0] * hbr + q[1] * Ap[k], P), [1.0, float(r1_.x)], method="L-BFGS-B", bounds=[(0.0, 50.0), (0.0, 20.0)]); V["O+(%s)" % k] = hh + r2_.x[0] * hbr + r2_.x[1] * Ap[k]; PAR["O+(%s)" % k] = {"b": R(r2_.x[0]), "s": R(r2_.x[1]), "log-likelihood before 2016 less the model's": R(-r2_.fun - ll(V["the model"], P), 1)}
    best = max(Ap, key=lambda k: PAR["O(%s)" % k]["log-likelihood before 2016 less the model's"]); rb = optimize.minimize(lambda q: -ll(hh + q[0] * J + q[1] * Ap[best], P), [0.5, 0.5 * PAR["O(%s)" % best]["s"]], method="L-BFGS-B", bounds=[(0.0, 5.0), (0.0, 20.0)]); V["both"] = hh + rb.x[0] * J + rb.x[1] * Ap[best]
    PAR["both"] = {"pair": best, "a": R(rb.x[0]), "s": R(rb.x[1]), "log-likelihood before 2016 less the model's": R(-rb.fun - ll(V["the model"], P), 1)}; OUT["numbers fitted before 2016"] = PAR; OUT["pair with the highest likelihood before 2016"] = best; lg("fitted: %s" % json.dumps(PAR)); K = list(V); BO = "O(%s)" % best
    OUT["mean squared standardized surprise on reaction days, before 2016 / 2016-2024"] = {k: [R((e ** 2 / V[k])[P].mean()), R((e ** 2 / V[k])[Tm].mean())] for k in K}; OUT["log density per reaction day 2016-2024, less the model's"] = {k: {"difference": R((M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn))[Tm].mean(), 4), "DM": dm(M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn), Tm)} for k in K[1:]}
    # all days of the firms used, for the size of the difference in the units of the other tables
    fm = np.isin(nid, np.unique(nid[ri])) & te; Lg_all = {a: M.pin(y, mu0 + sig * M.tq(a, nu0), a)[fm].sum() for a in AL}
    for a in AL:
        q = {k: mu[ri] + np.sqrt(V[k]) * M.tq(a, nn) for k in K}; L = {k: M.pin(y[ri], q[k], a) for k in K}; LM = L["the model"]; row = {"breach on reaction days, pct": {k: R(100 * (y[ri] <= q[k])[Tm].mean(), 2) for k in K}, "breach on reaction days, GARCH-t, pct": R(100 * (y[ri] <= mu0[ri] + sig[ri] * M.tq(a, nu0[ri]))[Tm].mean(), 2),
               "loss on reaction days against the model, pct (positive: lower than the model's)": {k: {"pct": R(100 * (LM - L[k])[Tm].sum() / LM[Tm].sum(), 2), "DM": dm(LM - L[k], Tm), "points of GARCH-t's loss over all days of these firms": R(100 * (LM - L[k])[Tm].sum() / Lg_all[a], 3)} for k in K[1:]},
               "both against the best option form, pct of its loss": {"pct": R(100 * (L[BO] - L["both"])[Tm].sum() / L[BO][Tm].sum(), 2), "DM": dm(L[BO] - L["both"], Tm)}, "by period, loss of the best option form against the model, pct": {lab: R(100 * (LM - L[BO])[Tm & m_].sum() / LM[Tm & m_].sum(), 2) for lab, m_ in (("2016-2019", dd[ri] < 18262), ("2020-2024", dd[ri] >= 18262))}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    if not os.environ.get("R138_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json" if not ONLY else "universe_%s.json" % ONLY.replace("/", "_")), "w"), indent=1); lg("wrote the result file")
