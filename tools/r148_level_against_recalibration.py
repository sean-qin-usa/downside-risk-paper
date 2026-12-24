# r148: is the model's common level more than a recalibration?
#
# The second core finding is that the size of an announcement can be forecast, and that what a pair of indicators
# lacks is a level common to firms that is revised as reports arrive. A plainer forecaster would do something
# cheaper: keep the two indicators, look at how wrong they were on the reaction days of the recent past, and scale.
# If that does as well, the common level of the model is a recalibration under another name. This script runs that
# forecaster on the 1,830 stocks, 2016 to 2024, and compares it with the model. Nothing is estimated in the test
# period: every scale factor on day t uses reaction days before t only.
#
# The recalibrated forecasts. Take a base forecast with variance v on a reaction day, mean mu and degrees of freedom
# nu, and let z^2 = (r - mu)^2 / v be its squared standardized return on a reaction day. On each date t let c_t be
# the mean of z^2 over the reaction days of all stocks in a window that ends before t. The recalibrated forecast has
# variance c_t v on reaction days and is the base forecast on every other day. Two bases and two windows:
#   bases    the GARCH-t with two multiples per stock (as r130), and the firm-only case (r122);
#   windows  the previous calendar quarter, which is fixed while a season runs and so learns nothing within it; and
#            the 63 trading days before t, which includes the firms that have reported so far in the season.
# c_t is the raw mean of z^2, with no bound on a single return, because that is what the plain forecaster would
# compute. (The model's level differs in three ways: it is updated by a bounded score, its speed is estimated, and
# the firm's own level is estimated with it and not before it.)
#
# Known when this was written (2026-12-24): over all days the base forecasts lower GARCH-t's quantile loss by 7.80%
# and 8.24% at 2.5% (12.60% and 13.14% at 1%) and the model by 8.42% (13.36%); on reaction days their 2.5% VaR is
# breached on 4.9%, 3.7% and 2.54% (2.5%, 1.7% and 1.00% at 1%); the mean of z^2 on the reaction days of the test
# period is 1.61, 1.27 and 0.99; by year the breach rate of the firm-only case runs from 2.1% to 5.0% and the
# model's from 1.9% to 3.5%; the ratio of realized to forecast announcement variance by quarter has a first
# autocorrelation of 0.60; a level updated by the raw ratio with an estimated speed (r126) learned too slowly and
# was breached on 3.2%. No recalibrated forecast of the kind above has been computed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  X1. The mean of z^2 on test reaction days is between 0.95 and 1.12 for all four recalibrated forecasts.
#  X2. Breach on reaction days at 2.5%: previous quarter, two multiples 2.9% to 3.6% and firm-only 2.7% to 3.3%;
#      63 days, two multiples 2.7% to 3.3% and firm-only 2.6% to 3.1%. At 1% all four are between 1.05% and 1.7%.
#      The model (2.54% and 1.00%) is below all four at both levels.
#  X3. Over all days each recalibrated forecast has a lower loss than its base (Diebold-Mariano above 3 at both
#      levels). The model is ahead of the recalibrated two multiples by 0.25 to 0.55 points of GARCH-t's loss at
#      2.5% (Diebold-Mariano above 4), and ahead of the recalibrated firm-only case by 0.03 to 0.15 points
#      (Diebold-Mariano above 2 with the previous quarter and between 1 and 5 with 63 days).
#  X4. With either base the 63-day window has a lower loss than the previous quarter (Diebold-Mariano above 2 at
#      2.5%): the reports of the season so far carry information about the ones to come.
#  X5. Across the nine years the range of the reaction-day breach rate at 2.5% is wider for each of the four
#      recalibrated forecasts than for the model.
# What the outcome will mean. If X2 and X3 hold, most of the calibration that the common level buys can be had by a
# trailing recalibration, and the paper must say so and state the remainder as the level's own contribution. If a
# recalibrated firm-only case cannot be told from the model (a loss difference with a Diebold-Mariano statistic
# under 2 at both levels and a breach rate within 0.2 points), the paper must say that what matters is that the
# level is tracked, and that the model's score-driven form is one way of doing it and not a better one. If X4
# fails, the claim that late reporters should be forecast with what the early ones showed has no support from this
# simple scheme.
# A window with fewer than 50 reaction days behind it keeps the last factor (5 in the code test).
# Code test (2026-12-24): R148_TEST=1 runs the first 60 stocks; it checks that every scale factor uses dates before
# its own only (the factor on a date is unchanged when all returns from that date on are replaced by noise). It
# passed. Its output for those 60 stocks was seen before the full run and after the predictions above were written,
# which were not changed: reaction-day breach at 2.5% of 3.3% and 3.4% for the recalibrated two multiples, 2.3% and
# 2.8% for the recalibrated firm-only case and 2.1% for the model, on about 1,800 reaction days.
# ADDED AFTER THE RESULTS WERE SEEN (2026-12-24). The rescaled forecasts are breached on 2.6% to 2.8% of reaction
# days, better than X2 predicted. The paper also says that the model's Expected Shortfall is right on reaction
# days (a shortfall ratio of 1.01 at 97.5% and 0.99 at 99%, where 1 is calibrated) and that two indicators per
# stock leave one that is half of what it should be (2.13 and 2.68). If rescaling repairs the breach rate it may
# repair this as well, so the same statistic is computed for every forecast of this script: the mean over reaction
# days of r 1{r <= VaR} / (p ES), with each forecast's own Student-t ES. Expectation, written before it was
# computed: 1.05 to 1.25 at 97.5% and 1.10 to 1.50 at 99% for the rescaled two multiples; 1.00 to 1.15 and 1.00 to
# 1.25 for the rescaled firm-only case; the model's is the closest to 1 at both levels. Nothing above is changed.
# Usage: python tools/r148_level_against_recalibration.py   (needs r116rows.npz, r122rows.npz and
#        r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r148"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); TEST = bool(os.environ.get("R148_TEST")); MINN = 5 if TEST else 50; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
G0, SA, FO, MD = "GARCH-t", "GARCH-t with two multiples per stock", "the firm-only case", "the model"; WQ, W63 = "previous calendar quarter", "63 trading days"
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)   # ES of a unit-variance Student-t, as r128, r143 and r146
def factors(z2, dd, r0):   # by row: the mean of z^2 over reaction days of all stocks in the previous calendar quarter, and in the 63 trading dates before the row's date
    ud, di = np.unique(dd, return_inverse=True); s = np.bincount(di[r0], z2[r0], len(ud)); n = np.bincount(di[r0], minlength=len(ud)).astype(float); cs = np.concatenate([[0.0], np.cumsum(s)]); cn = np.concatenate([[0.0], np.cumsum(n)])
    lo = np.maximum(np.arange(len(ud)) - 63, 0); hi = np.arange(len(ud)); num = cs[hi] - cs[lo]; den = cn[hi] - cn[lo]; c63 = np.where(den >= MINN, num / np.maximum(den, 1), np.nan)
    q = pd.to_datetime(ud, unit="D").to_period("Q"); qc = q.year.values * 4 + q.quarter.values - 1; uq, qi = np.unique(qc, return_inverse=True); qs = np.bincount(qi, s, len(uq)); qn = np.bincount(qi, n, len(uq)); qm = np.where(qn >= MINN, qs / np.maximum(qn, 1), np.nan)
    prev = np.full(len(uq), np.nan); prev[1:] = np.where(uq[1:] - uq[:-1] == 1, qm[:-1], np.nan); cq = prev[qi]
    fill = lambda c: pd.Series(c).ffill().fillna(1.0).values   # a date with too few reaction days behind it keeps the last factor; before any, one
    return fill(cq)[di], fill(c63)[di]
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); B = np.load(os.path.join(UD, "r122rows.npz")); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]
    y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v2, mu2, nu2 = (B[k].astype(float) for k in ("v", "mu", "nu")); v7, mu7, nu7 = (W[k].astype(float) for k in ("v", "mu", "nu"))
    if TEST: keep = nid < 60; nid, dd, typ, te, y, sig, mu, nu, v2, mu2, nu2, v7, mu7, nu7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v2, mu2, nu2, v7, mu7, nu7))
    st = T.stage(y, typ, te, nid, None, 1.0); lg("the two-multiple GARCH-t refitted"); r0 = typ == 0; yr = pd.to_datetime(dd, unit="D").year.values; dm = T.dmf(dd)
    F = {G0: (mu, sig ** 2, nu), SA: (st["mu"], st["v"], st["nu"]), FO: (mu2, v2, nu2), MD: (mu7, v7, nu7)}; CF = {}
    for base in (SA, FO):
        c, v, n = F[base]; z2 = (y - c) ** 2 / v; cq, c63 = factors(z2, dd, r0); CF[base] = {WQ: cq, W63: c63}
        for w, cc in ((WQ, cq), (W63, c63)): F["%s, recalibrated: %s" % (base, w)] = (c, np.where(r0, cc * v, v), n)
        if TEST:   # the factor on a date must not depend on returns from that date on
            cutd = np.sort(np.unique(dd[te]))[40]; y2 = y.copy(); late = dd >= cutd; y2[late] = c[late] + np.sqrt(v[late]) * np.random.default_rng(0).standard_normal(int(late.sum())) * 5; a_, b_ = factors((y2 - c) ** 2 / v, dd, r0); m_ = dd <= cutd
            assert np.allclose(a_[m_], cq[m_]) and np.allclose(b_[m_], c63[m_]), "a scale factor uses its own date or later"; assert not np.allclose(b_[dd > cutd + 30], c63[dd > cutd + 30]); lg("code test passed for %s: factors use earlier dates only" % base)
    NM = list(F); OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (X1-X5)", "stock-days scored": int(te.sum()), "reaction days scored": int((te & r0).sum())}
    OUT["the scale factors on test dates: mean, lowest, highest"] = {b: {w: [R(c[te & r0].mean()), R(c[te].min()), R(c[te].max())] for w, c in d.items()} for b, d in CF.items()}
    Z = {k: (y - c) ** 2 / v for k, (c, v, n) in F.items()}; OUT["mean of z^2 on test reaction days"] = {k: R(Z[k][te & r0].mean()) for k in NM}
    for a in AL:
        Q = {k: c + np.sqrt(v) * M.tq(a, n) for k, (c, v, n) in F.items()}; L = {k: (a - (y <= q)) * (y - q) for k, q in Q.items()}; H = {k: y <= q for k, q in Q.items()}; base = L[G0][te].sum(); o = {}
        o["gain over GARCH-t, pct of its loss (Diebold-Mariano)"] = {k: [R(100 * (1 - L[k][te].sum() / base), 2), dm(L[G0] - L[k], te)] for k in NM[1:]}
        o["gain on reaction days, pct of GARCH-t's loss there"] = {k: R(100 * (1 - L[k][te & r0].sum() / L[G0][te & r0].sum()), 2) for k in NM[1:]}
        o["breach on reaction days, pct"] = {k: R(100 * H[k][te & r0].mean(), 2) for k in NM}
        o["breach on reaction days by year, pct: lowest, highest, range"] = {k: (lambda b: [R(min(b), 2), R(max(b), 2), R(max(b) - min(b), 2)])([100 * H[k][te & r0 & (yr == Y)].mean() for Y in sorted(set(yr[te]))]) for k in NM}
        pts = lambda k1, k2: [R(100 * (L[k2][te].sum() - L[k1][te].sum()) / base, 3), dm(L[k2] - L[k1], te)]   # k1 ahead of k2 by so many points of GARCH-t's loss
        o["each recalibrated forecast over its base, points (Diebold-Mariano)"] = {k: pts(k, k.split(", recalibrated")[0]) for k in NM if "recalibrated" in k}
        o["the model over each, points (Diebold-Mariano)"] = {k: pts(MD, k) for k in NM[1:] if k != MD}
        o["63 trading days over the previous quarter, points (Diebold-Mariano)"] = {b: pts("%s, recalibrated: %s" % (b, W63), "%s, recalibrated: %s" % (b, WQ)) for b in (SA, FO)}
        es = {k: c + np.sqrt(v) * tes(a, n) for k, (c, v, n) in F.items()}; m_ = te & r0   # added after the results were seen (see the header)
        OUT.setdefault("added after the results were seen: shortfall ratio on reaction days (1 is calibrated)", {})["ES at %g%%" % (100 * (1 - a))] = {k: R(np.mean(np.where(H[k][m_], y[m_] / es[k][m_], 0.0)) / a, 3) for k in NM}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
