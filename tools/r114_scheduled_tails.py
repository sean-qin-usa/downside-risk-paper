# r114_scheduled_tails.py -- HOW MUCH OF THE FAT TAIL OF SINGLE-STOCK RETURNS IS SCHEDULED?
#
# Everything from r76 on has been about a forecast: what a date is worth to a VaR, for a stock, for a book, against a
# vendor's method. Underneath is a question about the returns themselves that has not been asked here. Daily stock
# returns have fat tails, fatter than an index's, and a GARCH with Student-t innovations is the standard way to carry
# them. If a large share of the extreme days fall on a date known in advance, then part of what is modelled as a fat
# tail of the innovation is not a property of the innovation at all: it is a mixture of an ordinary day and an
# announced one. How large is that part?
# Per panel (the per-row tables of r102: all rows, before and in the test period), with z the GARCH-t standardized
# return and a reaction day as in r79 (1.6% of days):
#   (a) the share of each stock's most extreme days that are reaction days, for the worst 5%, 1%, 0.5% and 0.1% of its
#       days by z and by the raw return, losses and gains separately;
#   (b) the Student-t degrees of freedom of each stock's GARCH-t, fitted on all days and fitted with the reaction day
#       and the day after left out of the likelihood and of the recursion (r78);
#   (c) the excess kurtosis of z, per stock and pooled, on all days and on ordinary days;
#   (d) the Hill estimate of the left-tail index of z (largest 5% of losses), on all days and on ordinary days;
#   (e) for comparison, the degrees of freedom of GARCH-t on equity ETFs (r71's panel), which have no earnings date.
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-12-01). Known beforehand: reaction days are 1.6% of days; GARCH-t's VaR is
# breached on 18% to 25% of them at 2.5% and 13% to 19% at 1%; the share of all GARCH-t breaches that fall on reaction
# days was 11.6% at 2.5% and 18.7% at 1% on the holdout (r92); the degrees of freedom of the two fits have not been
# compared in this session and no tail share beyond the 1% level has been computed.
#  F1. The share of a stock's worst days by z that are reaction days rises with how extreme the days are: 8% to 16% of
#      the worst 5%, 15% to 30% of the worst 1%, 35% to 65% of the worst 0.1%, on each panel. (An unscheduled tail
#      would give 1.6% at every depth.)
#  F2. Gains and losses: the share for the best days is within a third of the share for the worst at each depth.
#  F3. Raw returns give at least two thirds of the share that z gives at the 1% and 0.1% depths.
#  F4. Leaving the two days out raises the fitted degrees of freedom: the median over stocks rises by at least 1.0 on
#      the two later panels and at least 0.5 on the holdout, and for at least 80% of stocks.
#  F5. Excess kurtosis of z, median over stocks: at least a third lower on ordinary days than on all days on each
#      panel. Hill tail index: higher (thinner) on ordinary days by at least 0.3.
#  F6. Equity ETFs have a median of at least 1.0 more degrees of freedom than stocks fitted on all days, and the masked
#      fit closes at least half of that difference on the later panels.
#  F7. The share at the 1% depth is at least 1.3 times larger in the two later panels' test periods (2016 on, 2020 on)
#      than in the holdout's (2008 to 2013).
# How to read it. If F1 and F4 hold at the sizes stated, a substantial part of the conditional fat tail of single-stock
# returns is scheduled, and the forecasting results of this note are consequences of a fact about the distribution.
# If the shares are near 1.6% beyond the 1% depth, the calendar is a matter of scale on a few days and says nothing
# about tail shape.
# Usage: python tools/r114_scheduled_tails.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl)
import os, sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r114"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f)
A = pd.read_pickle(DP(WHAT + "_r102rows.pkl")); A = A[np.isfinite(A.r0) & np.isfinite(A.sig)].sort_values(["name", "date"]).reset_index(drop=True); A["z"] = (A.y - A.mu) / A.sig; A["rd"] = (A.r0 == 1); A["ordn"] = (A.r0 != 1) & (A.r1 != 1); DEPTH = (0.05, 0.01, 0.005, 0.001)
def shares(B, col):   # share of each stock's most extreme days (its own quantiles) that are reaction days; pooled over stocks
    out = {"losses": {}, "gains": {}}
    for q in DEPTH:
        lo = B.groupby("name")[col].transform(lambda s: s.quantile(q)); hi = B.groupby("name")[col].transform(lambda s: s.quantile(1 - q)); out["losses"][str(q)] = round(100 * float(B.rd[B[col] <= lo].mean()), 1); out["gains"][str(q)] = round(100 * float(B.rd[B[col] >= hi].mean()), 1)
    return out
def hill(x, frac=0.05):   # tail index of the losses: 1 / mean log excess over the k-th largest loss
    l = np.sort(-x[np.isfinite(x)])[::-1]; k = max(int(frac * len(l)), 10); l = l[:k + 1]; l = l[l > 0]
    return float(1.0 / np.mean(np.log(l[:-1] / l[-1]))) if len(l) > 10 else np.nan
g = A.groupby("name"); nu = g["nu"].first(); mnu = g["mnu"].first(); kur_all = g["z"].apply(lambda s: float(stats.kurtosis(s))); kur_ord = A[A.ordn].groupby("name")["z"].apply(lambda s: float(stats.kurtosis(s))); h_all = g["z"].apply(lambda s: hill(s.values)); h_ord = A[A.ordn].groupby("name")["z"].apply(lambda s: hill(s.values))
OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (F1-F7)", "names": int(A["name"].nunique()), "rows": int(len(A)), "share_of_days_that_are_reaction_days_pct": round(100 * float(A.rd.mean()), 2),
       "share_of_extreme_days_that_are_reaction_days_pct": {"standardized return, all rows": shares(A, "z"), "raw return, all rows": shares(A, "y"), "standardized return, test rows": shares(A[A.test], "z"), "standardized return, pre-test rows": shares(A[~A.test], "z")},
       "degrees_of_freedom": {"all days, median": round(float(nu.median()), 2), "two days left out, median": round(float(mnu.median()), 2), "median_rise": round(float((mnu - nu).median()), 2), "share_of_stocks_with_a_rise": round(float((mnu > nu).mean()), 3), "quartiles_all_days": [round(float(nu.quantile(q)), 2) for q in (0.25, 0.75)], "quartiles_two_days_left_out": [round(float(mnu.quantile(q)), 2) for q in (0.25, 0.75)]},
       "excess_kurtosis_of_z": {"median over stocks, all days": round(float(kur_all.median()), 2), "median over stocks, ordinary days": round(float(kur_ord.median()), 2), "pooled, all days": round(float(stats.kurtosis(A.z)), 2), "pooled, ordinary days": round(float(stats.kurtosis(A.z[A.ordn])), 2), "pooled, reaction days only": round(float(stats.kurtosis(A.z[A.rd])), 2)},
       "hill_left_tail_index_of_z": {"median over stocks, all days": round(float(h_all.median()), 2), "median over stocks, ordinary days": round(float(h_ord.median()), 2)},
       "variance_of_z": {"reaction days": round(float(np.mean(A.z[A.rd] ** 2)), 2), "ordinary days": round(float(np.mean(A.z[A.ordn] ** 2)), 2)}}
try:   # equity ETFs: GARCH-t degrees of freedom by name (r71's stored fits)
    S = np.load(DP("etf_equity_dump.npz"), allow_pickle=True); Rw = np.load(DP("etf_equity_rows.npz"), allow_pickle=True); nm = np.asarray(Rw["name"]); en = pd.Series(S["nu"].astype(float)).groupby(nm[:len(S["nu"])]).first() if len(nm) >= len(S["nu"]) else pd.Series(S["nu"].astype(float))
    OUT["equity_etfs_degrees_of_freedom"] = {"names": int(len(en)), "median": round(float(en.median()), 2), "quartiles": [round(float(en.quantile(q)), 2) for q in (0.25, 0.75)]}
except Exception as e: OUT["equity_etfs_degrees_of_freedom"] = {"error": str(e)[:120]}
# FOLLOW-UPS, WRITTEN AFTER THE RUN WAS SEEN (2026-12-01; no predictions). F1 and F4 hold: a quarter of a stock's
# worst 1% of days and half or more of its worst 0.1% (two later panels) are reaction days, and the fitted degrees
# of freedom rise by 1.0 to 1.3 for 94% of stocks when two days in sixty-three are left out. Two descriptions follow.
#  (i)  By calendar year: the share of extreme days (beyond the stock's own 1% quantile of z in either tail) that are
#       reaction days, to see whether the tail has become more scheduled over time.
#  (ii) What the other extreme days are. For the days beyond the stock's own 0.1% quantile in either tail: reaction
#       day; the day after; a market day (not one of those two, and at least a fifth of the panel's stocks have
#       |z| above 2 that day); and the rest, which is unscheduled and the firm's own.
lo = g["z"].transform(lambda s_: s_.quantile(0.01)); hi = g["z"].transform(lambda s_: s_.quantile(0.99)); ext = (A.z <= lo) | (A.z >= hi); yr = pd.to_datetime(A.date).dt.year
OUT["follow_up_by_year_share_of_days_beyond_the_1pct_quantiles_that_are_reaction_days_pct"] = {str(int(y_)): round(100 * float(A.rd[ext & (yr == y_)].mean()), 1) for y_ in sorted(yr.unique()) if (ext & (yr == y_)).sum() >= 200}
big = (A.z.abs() > 2).groupby(A.date).mean(); mday = A.date.map(big).values >= 0.2; lo1 = g["z"].transform(lambda s_: s_.quantile(0.001)); hi1 = g["z"].transform(lambda s_: s_.quantile(0.999)); e1 = ((A.z <= lo1) | (A.z >= hi1)).values; r1 = (A.r1 == 1).values & ~A.rd.values
kind = np.where(A.rd.values, "reaction day", np.where(r1, "day after", np.where(mday, "market day", "other, the firm's own")))
OUT["follow_up_composition_of_days_beyond_the_0.1pct_quantiles_pct"] = {k: round(100 * float((kind[e1] == k).mean()), 1) for k in ("reaction day", "day after", "market day", "other, the firm's own")}; OUT["follow_up_composition_of_all_days_pct"] = {k: round(100 * float((kind == k).mean()), 1) for k in ("reaction day", "day after", "market day", "other, the firm's own")}
e2 = ext.values; OUT["follow_up_composition_of_days_beyond_the_1pct_quantiles_pct"] = {k: round(100 * float((kind[e2] == k).mean()), 1) for k in ("reaction day", "day after", "market day", "other, the firm's own")}
json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1); print(json.dumps(OUT, indent=0))
