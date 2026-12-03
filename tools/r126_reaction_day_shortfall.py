# r126: where the two-clock model's shortfall on reaction days comes from.
#
# The model of r122 is breached on 3.67% of reaction days at a nominal 2.5% and on 1.66% at 1% (2016 to 2024), and on
# 2.83% inside its estimation sample. r124 ruled out three explanations: the shape of the announcement day's tail, the
# size of the per-stock tests, and parameters frozen in 2015. r125 added that an extreme-value tail does not remove it.
# One reason the tail could not be the answer was available beforehand and was missed: the 2.5% quantile of a
# Student-t scaled to unit variance is almost the same number for every nu between 4 and 10 (-1.96 to -2.00), so at
# 2.5% the breach rate of a t forecast is set by the scale and the symmetry of the standardized surprise, not by nu.
# This script measures those directly on the saved rows of r122 (no model is fitted). With z = (r - mu) / sqrt(v):
#   A. the mean of z^2 and the probability integral transform of z in ten bins, estimation sample and test period;
#   B. the lower and upper breach rates and the mean of z^2 by calendar year;
#   C. the same by fifths of the forecast ratio J / h (is the forecast too dispersed across announcements?);
#   D. the same by fifths of h / hbar, the daily clock relative to the firm's estimation-sample level of ordinary
#      days (is the announcement variance anchored to the wrong level when volatility is high?);
#   E. the mean of z (location).
#
# Written on 2026-12-03 with every result to r125 known. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  G1. Scale. The mean of z^2 on reaction days is 1.00 to 1.10 before 2016 and 1.15 to 1.40 in 2016 to 2024: the
#      announcement variance is under-forecast out of sample by a sixth to a third.
#  G2. Both tails. The upper 2.5% quantile is breached on 2.9% to 3.8% of test reaction days, within 0.6 points of the
#      lower (3.67%): the shortfall is mostly scale, not skewness.
#  G3. Not one episode. The lower 2.5% breach rate on reaction days is above 2.5% in at least seven of the nine years.
#  G4. Dispersion. Sorted on J / h, the fifth with the lowest forecast is breached 1.0 to 2.5 points more often than
#      the fifth with the highest (lower tail, 2.5%).
#  G5. Location. The mean of z on test reaction days is between -0.05 and +0.05.
#  G6. Anchor (sign only, low confidence). The fifth with the highest h / hbar is breached more often than the fifth
#      with the lowest.
# How to read it. G1 and G2 together say the fix is a level that follows the data (a recalibration in real time);
# G4 says the firm's clock should be shrunk toward the universe's level; G6 says part of the announcement variance
# should scale with the current daily clock. Whatever holds, a fix is a second step, written after this is seen.
# ADDED AFTER A TO E WERE SEEN (2026-12-03). The mean of z^2 on reaction days differs by year (0.88 in 2010, 1.57 in
# 2008, 1.49 in 2023) and rises across fifths of h / hbar (0.78 to 1.45 before 2016). The two are confounded, because
# a year of high volatility puts every stock in the top fifth. Step F separates them: fifths of h / hbar formed within
# each calendar quarter, and the variance of quarterly means of z^2 with its first autocorrelation. No prediction was
# written for F; it is a description that decides the form of the fix.
# Usage: python tools/r126_reaction_day_shortfall.py     (needs r122rows.npz under data/panels/crsp_universe/)
import os, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r126"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe")
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    B = np.load(os.path.join(UD, "r122rows.npz")); nid, d, typ, te = B["nid"], B["d"], B["typ"], B["te"]; y, h, v, J, mu, nu = (B[k].astype(float) for k in ("y", "h", "v", "J", "mu", "nu")); z = (y - mu) / np.sqrt(v)
    yr = pd.to_datetime(d, unit="D").year.values   # d: days since 1970-01-01
    q25, q10 = tq(0.025, nu), tq(0.01, nu); u = stats.t.cdf(z * np.sqrt(nu / (nu - 2)), nu); o = (typ == 2) & ~te; hb = pd.Series(np.where(o, h, np.nan)).groupby(nid).transform("mean").values; EDGE = np.array([0, 0.01, 0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975, 0.99, 1.0])
    def cell(m):
        zz = z[m]; return {"rows": int(m.sum()), "mean_z2": R(np.mean(zz * zz)), "mean_z2_winsorized_at_25": R(np.mean(np.minimum(zz * zz, 25.0))), "mean_z": R(np.mean(zz)), "lower_2.5": R(100 * np.mean(zz <= q25[m]), 2), "upper_2.5": R(100 * np.mean(zz >= -q25[m]), 2), "lower_1": R(100 * np.mean(zz <= q10[m]), 2), "upper_1": R(100 * np.mean(zz >= -q10[m]), 2)}
    def pit(m): c = np.histogram(u[m], EDGE)[0]; return {"%g-%g%%" % (100 * EDGE[i], 100 * EDGE[i + 1]): {"share_pct": R(100 * c[i] / c.sum(), 2), "nominal_pct": R(100 * (EDGE[i + 1] - EDGE[i]), 2)} for i in range(10)}
    def fifths(x, m):
        g = np.full(len(x), -1); g[m] = pd.qcut(pd.Series(x[m]).rank(method="first"), 5, labels=False).values; return {"fifth %d (median %.3g)" % (k + 1, np.median(x[m & (g == k)])): cell(m & (g == k)) for k in range(5)}
    OUT = {"universe": "the rows of r122: 1,830 stocks, estimated before 2016, scored 2016-2024; no model is fitted here", "predictions_written_before_run": "see the script header (G1-G6)",
           "unit-variance Student-t quantile at 2.5% for nu = 4, 5, 6, 8, 10": [R(tq(0.025, k)) for k in (4, 5, 6, 8, 10)], "the same at 1%": [R(tq(0.01, k)) for k in (4, 5, 6, 8, 10)]}
    for lab, t in (("reaction days", 0), ("day after", 1), ("ordinary days", 2)):
        OUT[lab] = {"before 2016": cell((typ == t) & ~te), "2016-2024": cell((typ == t) & te), "pit before 2016": pit((typ == t) & ~te), "pit 2016-2024": pit((typ == t) & te)}
    r0 = typ == 0; OUT["reaction days by year"] = {str(k): cell(r0 & (yr == k)) for k in sorted(set(yr[r0]))}
    OUT["test reaction days by fifths of J / h"] = fifths(J / h, r0 & te); OUT["test reaction days by fifths of h / hbar"] = fifths(h / hb, r0 & te); OUT["estimation reaction days by fifths of J / h"] = fifths(J / h, r0 & ~te); OUT["estimation reaction days by fifths of h / hbar"] = fifths(h / hb, r0 & ~te)
    # F (added after A to E were seen)
    dt = pd.to_datetime(d, unit="D"); qk = (dt.year * 4 + dt.quarter - 1).values; x = h / hb
    def within(m):
        g = np.full(len(x), -1); g[m] = pd.Series(x[m]).groupby(qk[m]).transform(lambda s_: pd.qcut(s_.rank(method="first"), 5, labels=False)).values; return {"fifth %d within the quarter" % (k + 1): cell(m & (g == k)) for k in range(5)}
    def quarters(m):
        S = pd.DataFrame({"q": qk[m], "num": (z * z * v - h)[m], "den": J[m], "z2": (z * z)[m]}).groupby("q").agg(num=("num", "sum"), den=("den", "sum"), z2=("z2", "mean"), n=("z2", "size")); S = S[S.n >= 500]; r = (S.num / S.den).values; w = S.z2.values
        return {"quarters": int(len(S)), "ratio of realized to forecast announcement variance, by quarter: min, quartiles, max": [R(q_) for q_ in np.quantile(r, [0, 0.25, 0.5, 0.75, 1])], "first autocorrelation of that ratio": R(np.corrcoef(r[1:], r[:-1])[0, 1]), "second": R(np.corrcoef(r[2:], r[:-2])[0, 1]), "fourth": R(np.corrcoef(r[4:], r[:-4])[0, 1]),
                "mean z^2 by quarter: min, quartiles, max": [R(q_) for q_ in np.quantile(w, [0, 0.25, 0.5, 0.75, 1])], "first autocorrelation of quarterly mean z^2": R(np.corrcoef(w[1:], w[:-1])[0, 1])}
    OUT["F, added after A to E were seen"] = {"estimation reaction days, fifths of h / hbar within the calendar quarter": within(r0 & ~te), "test reaction days, fifths of h / hbar within the calendar quarter": within(r0 & te), "quarterly common level, before 2016": quarters(r0 & ~te), "quarterly common level, 2016-2024": quarters(r0 & te), "quarterly common level, all years": quarters(r0)}
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); print(json.dumps(OUT, indent=0))
