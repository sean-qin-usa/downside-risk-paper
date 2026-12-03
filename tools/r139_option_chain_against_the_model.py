# r139: the announcement variance implied by the option chain, against the model's.
#
# r138 put the model against the announcement variance implied by OptionMetrics' standardized options and the model
# won by a wide margin (17.7% lower loss on reaction days at 2.5% against the 30/60-day pair, Diebold-Mariano 5.9, on
# 424 S&P 500 firms). That is not yet a fair comparison. Standardized volatilities are interpolations between listed
# expiries, r85 had already found them too crude on its 186 stocks and had replaced them by two estimates from the
# chain itself, and I did not carry that over when I wrote r138. This run does, on the same firms and reaction days
# as r138's follow-up. At the close before each reaction day (code/panels/download_optionm_chain_sp500.py: the two
# nearest listed expiries on or after the reaction day, the mean implied volatility of the call and the put with
# delta nearest 0.5):
#   one expiry     A1 = IV_1^2 T_1 - n_1 h_t       the implied variance to the nearest expiry less the model's
#                                                  ordinary variance for the n_1 trading days to it (r85's estimate)
#   two expiries   A2 = (IV_1^2 - IV_2^2) / (1 / T_1 - 1 / T_2)     the term-structure formula with actual expiries
# Forms for the reaction day's variance, as in r138, the daily clock h and everything else being the model's:
#   the model   h + J
#   O(k)        h + s max(A_k, 0)                one number
#   O+(k)       h + b hbar_i + s max(A_k, 0)     two numbers
#   both        h + a J + s max(A_k, 0)          for the k with the higher likelihood before 2016, two numbers
# Every number is fitted by likelihood on reaction days before 2016 and scored on reaction days of 2016 to 2024;
# reaction days need both estimates and a firm needs twelve such days before 2016.
#
# Written on 2026-12-03 with r138 and its follow-up known (the 30/60 pair: rank correlation with the squared surprise
# 0.28 against 0.38 for the model's J; "both" puts 0.87 on J and 0.16 on the options and is 0.6% better, DM 1.7), and
# r85 (one expiry 14% to 15% worse than the eight-announcement form on 186 stocks, 4.6% better and not significant
# for the 74 largest). Of the chain file only its coverage has been seen: 98.9% of the 33,100 reaction days have the
# nearest expiry, 97.3% two, and the median nearest expiry is 17 calendar days away. PREDICTIONS, WRITTEN BEFORE THE
# RUN:
#  P1. O(one expiry) has a loss on reaction days at 2.5% between 6% higher and 4% lower than the model's, with a
#      Diebold-Mariano statistic under 2.5 in absolute value. O(two expiries) is 3% to 15% higher than the model's
#      (beyond -2), and one expiry has the higher likelihood before 2016.
#  P2. The one-expiry form's 2.5% VaR is breached on 2.0% to 3.6% of reaction days and its mean squared standardized
#      surprise differs by less than 0.15 between the two periods.
#  P3. The rank correlation of the one-expiry estimate with the squared surprise is 0.33 to 0.42 (the model's J:
#      0.38 on these firms).
#  P4. In "both" a is between 0.3 and 0.8 and s is positive; its loss on reaction days is lower than the model's by 1%
#      to 5% at 2.5% (Diebold-Mariano above 2.5) and lower than the option form's (above 2.5).
#  P5. Over all days of these firms "both" is ahead of the model by 0.04 to 0.25 points of GARCH-t's loss at 2.5%.
# How to read it, the same rule as r138. If P4 holds, the paper says that for firms with liquid options the option-
# implied announcement variance adds to the model's and neither replaces the other. If an option form alone beats the
# model (above 2.5), options are the better source for the size where they are liquid and the model is what a
# forecaster has elsewhere. If the model beats every option form (beyond -2.5), the paper says so and says that the
# earlier finding for large firms does not survive the current model. In every case the option forms use the date.
#
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-03). The run showed the option forms level with the model on quantile
# loss (0.8% and 0.6% higher at 2.5%, DM -0.3 and -0.2), behind it on log density (-2.8) and breached more often
# (3.8% against 2.5%), and "both" ahead of the model by 2.3% (2.8) with 0.60 on J and 0.28 on the options. It also
# showed that the nearest expiry is a median 22 calendar days away before 2016 and 7 days after, and that the
# option form is 4.9% ahead of the model where the expiry is within 7 days and 10.6% behind where it is more than
# 21 days away. One scale fitted before 2016 is therefore fitted mostly on monthly expiries and scored mostly on
# weekly ones, which is not the best the options can do. Two things are added under the key "added after the
# results were seen", with no prediction: Diebold-Mariano statistics for the three groups by days to the nearest
# expiry, and the forms O and "both" with their numbers fitted before 2016 separately in each of the three groups
# (three and six numbers).
# Usage: python tools/r139_option_chain_against_the_model.py
#        (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/ and data/panels/sp500/optionm_chain.pkl)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.environ.get("R139_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r139"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); names = Z["names"].astype(np.int64); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    O = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "optionm_chain.pkl")); O["k"] = O.permno.astype(np.int64) * 100000 + (O.rdate.values.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64); O = O.drop_duplicates("k").set_index("k")
    inO = np.isin(names[nid], O.permno.astype(np.int64).unique()); pre = ~te; r0 = typ == 0; o = typ == 2; N = int(nid.max()) + 1; hb = (np.bincount(nid[o & pre], h[o & pre], N) / np.maximum(np.bincount(nid[o & pre], minlength=N), 1))[nid]
    rr = np.flatnonzero(r0 & inO); C = O.reindex(names[nid[rr]] * 100000 + dd[rr].astype(np.int64))[["iv1", "T1", "iv2", "T2"]].values.astype(float); ok = np.isfinite(C).all(1) & (C > 0).all(1) & (C[:, 3] > C[:, 1])
    cntp = np.bincount(nid[rr[ok & pre[rr]]], minlength=N); good = ok & (cntp[nid[rr]] >= 12); ri = rr[good]; iv1, T1, iv2, T2 = C[good].T; P = pre[ri]; Tm = te[ri]; e = (y - mu)[ri]; hh, nn, J, hbr = h[ri], nu[ri], (v - h)[ri], hb[ri]; dm = T.dmf(dd[ri])
    A = {"one expiry": 1e4 * iv1 ** 2 * T1 / 365.0 - np.maximum(np.round(T1 * 252.0 / 365.0), 1.0) * hh, "two expiries": 1e4 * (iv1 ** 2 - iv2 ** 2) / (365.0 / T1 - 365.0 / T2)}; Ap = {k: np.maximum(a_, 0.0) for k, a_ in A.items()}; ll = lambda vv, m: float(M.ldens(e[m], vv[m], nn[m]).sum()); sp = lambda a_, b_: R(pd.Series(a_).corr(pd.Series(b_), method="spearman"))
    OUT = {"universe": "S&P 500 firms of r107 that are among the 1,830 stocks, reaction days with the two nearest listed expiries at the previous close; fitted before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (P1-P5)", "firms matched": int(len(np.unique(nid[rr]))), "firms used": int(len(np.unique(nid[ri]))), "share of the matched firms' reaction days with two expiries": R(ok.mean(), 4), "reaction days used, before 2016 / 2016-2024": [int(P.sum()), int(Tm.sum())],
           "median calendar days to the nearest expiry, before 2016 / 2016-2024": [R(np.median(T1[P]), 1), R(np.median(T1[Tm]), 1)]}
    OUT["the option-implied announcement variance"] = {k: {"share not positive": R((a_ <= 0).mean(), 4), "median relative to the model's J, before 2016 / 2016-2024": [R(np.median((Ap[k] / J)[P])), R(np.median((Ap[k] / J)[Tm]))], "rank correlation with the model's J, 2016-2024": sp(Ap[k][Tm], J[Tm]), "rank correlation with the squared surprise, 2016-2024": sp(Ap[k][Tm], e[Tm] ** 2)} for k, a_ in A.items()}
    OUT["the option-implied announcement variance"]["the model's J: rank correlation with the squared surprise, 2016-2024"] = sp(J[Tm], e[Tm] ** 2); lg(json.dumps({k: OUT[k] for k in list(OUT)[2:]}))
    V = {"the model": hh + J}; PAR = {}
    for k in Ap:
        r1_ = optimize.minimize_scalar(lambda s: -ll(hh + s * Ap[k], P), bounds=(0.01, 20.0), method="bounded"); V["O(%s)" % k] = hh + r1_.x * Ap[k]; PAR["O(%s)" % k] = {"s": R(r1_.x), "log-likelihood before 2016 less the model's": R(-r1_.fun - ll(V["the model"], P), 1)}
        r2_ = optimize.minimize(lambda q: -ll(hh + q[0] * hbr + q[1] * Ap[k], P), [1.0, float(r1_.x)], method="L-BFGS-B", bounds=[(0.0, 50.0), (0.0, 20.0)]); V["O+(%s)" % k] = hh + r2_.x[0] * hbr + r2_.x[1] * Ap[k]; PAR["O+(%s)" % k] = {"b": R(r2_.x[0]), "s": R(r2_.x[1]), "log-likelihood before 2016 less the model's": R(-r2_.fun - ll(V["the model"], P), 1)}
    best = max(Ap, key=lambda k: PAR["O(%s)" % k]["log-likelihood before 2016 less the model's"]); rb = optimize.minimize(lambda q: -ll(hh + q[0] * J + q[1] * Ap[best], P), [0.5, 0.5 * PAR["O(%s)" % best]["s"]], method="L-BFGS-B", bounds=[(0.0, 5.0), (0.0, 20.0)]); V["both"] = hh + rb.x[0] * J + rb.x[1] * Ap[best]
    PAR["both"] = {"estimate": best, "a": R(rb.x[0]), "s": R(rb.x[1]), "log-likelihood before 2016 less the model's": R(-rb.fun - ll(V["the model"], P), 1)}; OUT["numbers fitted before 2016"] = PAR; OUT["estimate with the higher likelihood before 2016"] = best; lg("fitted: %s" % json.dumps(PAR)); K = list(V); BO = "O(%s)" % best
    OUT["mean squared standardized surprise on reaction days, before 2016 / 2016-2024"] = {k: [R((e ** 2 / V[k])[P].mean()), R((e ** 2 / V[k])[Tm].mean())] for k in K}; OUT["log density per reaction day 2016-2024, less the model's"] = {k: {"difference": R((M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn))[Tm].mean(), 4), "DM": dm(M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn), Tm)} for k in K[1:]}
    fm = np.isin(nid, np.unique(nid[ri])) & te; Lg_all = {a: M.pin(y, mu0 + sig * M.tq(a, nu0), a)[fm].sum() for a in AL}; GR = (("nearest expiry within 7 days", T1 <= 7), ("8 to 21 days", (T1 > 7) & (T1 <= 21)), ("more than 21 days", T1 > 21))
    G3 = np.where(T1 <= 7, 0, np.where(T1 <= 21, 1, 2)); VO = np.empty(len(ri)); VB = np.empty(len(ri)); A1 = Ap["one expiry"]; PG = {}
    for g, (lab, m_) in enumerate(GR):
        mp = P & m_; r1_ = optimize.minimize_scalar(lambda s: -ll(hh + s * A1, mp), bounds=(0.01, 20.0), method="bounded"); rb_ = optimize.minimize(lambda q: -ll(hh + q[0] * J + q[1] * A1, mp), [0.5, 0.3], method="L-BFGS-B", bounds=[(0.0, 5.0), (0.0, 20.0)]); VO[m_] = (hh + r1_.x * A1)[m_]; VB[m_] = (hh + rb_.x[0] * J + rb_.x[1] * A1)[m_]
        PG[lab] = {"reaction days before 2016": int(mp.sum()), "O: s": R(r1_.x), "both: a": R(rb_.x[0]), "both: s": R(rb_.x[1])}
    V["O(one expiry), scale by days to expiry"] = VO; V["both, numbers by days to expiry"] = VB; XK = list(V)[-2:]; ADD = {"numbers fitted before 2016 by days to the nearest expiry": PG, "mean squared standardized surprise on reaction days, before 2016 / 2016-2024": {k: [R((e ** 2 / V[k])[P].mean()), R((e ** 2 / V[k])[Tm].mean())] for k in XK},
           "log density per reaction day 2016-2024, less the model's": {k: {"difference": R((M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn))[Tm].mean(), 4), "DM": dm(M.ldens(e, V[k], nn) - M.ldens(e, V["the model"], nn), Tm)} for k in XK}}
    for a in AL:
        q = {k: mu[ri] + np.sqrt(V[k]) * M.tq(a, nn) for k in XK + ["the model", BO, "both"]}; L = {k: M.pin(y[ri], q[k], a) for k in q}; LM = L["the model"]
        ADD[str(a)] = {"breach on reaction days, pct": {k: R(100 * (y[ri] <= q[k])[Tm].mean(), 2) for k in XK}, "loss on reaction days against the model, pct (positive: lower than the model's)": {k: {"pct": R(100 * (LM - L[k])[Tm].sum() / LM[Tm].sum(), 2), "DM": dm(LM - L[k], Tm), "points of GARCH-t's loss over all days of these firms": R(100 * (LM - L[k])[Tm].sum() / Lg_all[a], 3)} for k in XK},
                       "both by days to expiry against the option form by days to expiry, pct of its loss": {"pct": R(100 * (L[XK[0]] - L[XK[1]])[Tm].sum() / L[XK[0]][Tm].sum(), 2), "DM": dm(L[XK[0]] - L[XK[1]], Tm)},
                       "by days to the nearest expiry, against the model, pct (DM)": {lab: {k: [R(100 * (LM - L[k])[Tm & m_].sum() / LM[Tm & m_].sum(), 2), dm(LM - L[k], Tm & m_)] for k in (BO, "both") + tuple(XK)} for lab, m_ in GR}}
    OUT["added after the results were seen"] = ADD; lg("added after: %s" % json.dumps(ADD)); K = [k for k in K]
    for a in AL:
        q = {k: mu[ri] + np.sqrt(V[k]) * M.tq(a, nn) for k in K}; L = {k: M.pin(y[ri], q[k], a) for k in K}; LM = L["the model"]; row = {"breach on reaction days, pct": {k: R(100 * (y[ri] <= q[k])[Tm].mean(), 2) for k in K}, "breach on reaction days, GARCH-t, pct": R(100 * (y[ri] <= mu0[ri] + sig[ri] * M.tq(a, nu0[ri]))[Tm].mean(), 2),
               "loss on reaction days against the model, pct (positive: lower than the model's)": {k: {"pct": R(100 * (LM - L[k])[Tm].sum() / LM[Tm].sum(), 2), "DM": dm(LM - L[k], Tm), "points of GARCH-t's loss over all days of these firms": R(100 * (LM - L[k])[Tm].sum() / Lg_all[a], 3)} for k in K[1:]},
               "both against the best option form, pct of its loss": {"pct": R(100 * (L[BO] - L["both"])[Tm].sum() / L[BO][Tm].sum(), 2), "DM": dm(L[BO] - L["both"], Tm)}, "by period, loss of the best option form against the model, pct": {lab: R(100 * (LM - L[BO])[Tm & m_].sum() / LM[Tm & m_].sum(), 2) for lab, m_ in (("2016-2019", dd[ri] < 18262), ("2020-2024", dd[ri] >= 18262))},
               "by days to the nearest expiry, loss of the best option form and of both against the model, pct (reaction days)": {lab: {"reaction days": int((Tm & m_).sum()), "option form": R(100 * (LM - L[BO])[Tm & m_].sum() / LM[Tm & m_].sum(), 2), "both": R(100 * (LM - L["both"])[Tm & m_].sum() / LM[Tm & m_].sum(), 2)} for lab, m_ in GR}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    if not os.environ.get("R139_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
