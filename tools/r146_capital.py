# r146: what the date does to capital, in three numbers.
#
# The paper's first sentence is about a desk that must say each evening how much it could lose. The tables say how
# often and how badly a forecast is breached; they do not say what a desk using each forecast would hold, or what
# its supervisor would see. Three things, on the 1,830 stocks in 2016 to 2024, for GARCH-t, GARCH-t with two
# variance multiples per stock, and the model (forecasts of r116, r130's refit and r127; nothing new is estimated):
#   A. the amount held: the mean one-day 97.5% Expected Shortfall of a unit position, in percent of the position, over
#      all days and by kind of day. This is a proxy for market-risk capital, which is set on ES at 97.5%; the rules
#      add horizons, a stressed period and multipliers that scale every forecast alike and are left out;
#   B. what the supervisor sees: the Basel traffic light. For each stock and calendar year with at least 240 scored
#      days, the number of days the 1% VaR is breached; green up to 4, yellow 5 to 9, red 10 or more;
#   C. what is left uncovered: the loss beyond ES, max(ES - return, 0) summed over days (ES and return in percent,
#      ES negative), in total per stock-year and its share by kind of day.
#
# Known when this was written (2026-12-24, from r143 and r144): at 2.5% the median ES is 5.84% of price for GARCH-t
# and 5.26% for the model over all days, 5.84% and 5.19% on ordinary days, 5.54% and 17.36% on reaction days; the
# 1% VaR is breached on 1.047% of all days by GARCH-t and 1.056% by the model, and 25% of GARCH-t's 1% breaches fall
# on reaction days; the shortfall ratio at 97.5% on reaction days is 14.1 for GARCH-t and 1.01 for the model, and
# 1.04 for both over all days. Means of ES, stock-year counts and the loss beyond ES have not been computed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  Z1. A. The model's mean ES over all days is 90% to 96% of GARCH-t's; on ordinary days 86% to 92%; on reaction
#      days 2.6 to 3.4 times. The two-multiple GARCH-t's mean ES over all days is also 90% to 96% of GARCH-t's.
#  Z2. B. The share of stock-years outside the green zone is between 13% and 22% for GARCH-t and for the model, and
#      the two shares differ by less than 2 points.
#  Z3. C. Reaction days are 38% to 60% of GARCH-t's loss beyond ES and 2% to 8% of the model's.
#  Z4. C. The model's total loss beyond ES is 55% to 80% of GARCH-t's.
# What the outcome will mean. If Z1 and Z4 hold, giving a model the date does not cost capital: it holds less on
# average and leaves less loss uncovered, because it moves the amount to the days that need it. If Z2 holds, the
# supervisory count cannot tell the two forecasts apart, which is the paper's statement about backtests in the
# supervisor's own terms. If the model's mean ES is above GARCH-t's, the paper must say that the date costs capital.
# Usage: python tools/r146_capital.py   (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r146"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)   # ES of a unit-variance Student-t, as r128 and r143
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu"))
    G, SA, MD = "GARCH-t", "GARCH-t with two multiples per stock", "the model"; st = T.stage(y, typ, te, nid, None, 1.0); lg("the two-multiple GARCH-t refitted")
    F = {G: (mu, sig, nu), SA: (st["mu"], np.sqrt(st["v"]), st["nu"]), MD: (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float))}
    KD = (("all days", np.ones(len(y), bool)), ("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days", typ == 2)); yr = pd.to_datetime(dd, unit="D").year.values   # the dates of r116 are days since 1970-01-01
    scale = 1.0; assert 0.3 < np.nanmedian(np.abs(y[te])) < 5   # the returns of r116 are in percent
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (Z1-Z4)", "stock-days scored": int(te.sum())}
    ES = {k: (c + s * tes(0.025, n)) * scale for k, (c, s, n) in F.items()}; V1 = {k: c + s * M.tq(0.01, n) for k, (c, s, n) in F.items()}; yp = y * scale
    OUT["A, mean 97.5% ES, percent of the position"] = {k: {lab: R(-ES[k][te & m].mean(), 3) for lab, m in KD} for k in F}
    OUT["A, mean ES relative to GARCH-t's"] = {k: {lab: R(ES[k][te & m].mean() / ES[G][te & m].mean(), 3) for lab, m in KD} for k in (SA, MD)}
    B = {}
    for k in F:
        df = pd.DataFrame({"n": nid[te], "yr": yr[te], "x": (y <= V1[k])[te].astype(int), "r0": ((y <= V1[k]) & (typ == 0))[te].astype(int)}).groupby(["n", "yr"]).agg(x=("x", "sum"), r0=("r0", "sum"), d=("x", "size")); df = df[df.d >= 240]
        B[k] = {"stock-years": int(len(df)), "mean exceptions per stock-year": R(df.x.mean(), 3), "green (0 to 4), pct": R(100 * (df.x <= 4).mean(), 2), "yellow (5 to 9), pct": R(100 * ((df.x >= 5) & (df.x <= 9)).mean(), 2), "red (10 or more), pct": R(100 * (df.x >= 10).mean(), 2),
                "outside green, pct": R(100 * (df.x >= 5).mean(), 2), "exceptions on reaction days, pct of exceptions": R(100 * df.r0.sum() / df.x.sum(), 1), "stock-years with at least one exception on a reaction day, pct": R(100 * (df.r0 >= 1).mean(), 1)}
    OUT["B, traffic light at 1%"] = B; C = {}
    for k in F:
        x = np.maximum(ES[k] - yp, 0.0); tot = x[te].sum(); C[k] = {"total, percent of the position per stock-year": R(tot / (te.sum() / 252.0), 3), "share by kind of day, pct": {lab: R(100 * x[te & m].sum() / tot, 1) for lab, m in KD[1:]}, "days with a loss beyond ES, pct of days": {lab: R(100 * (x[te & m] > 0).mean(), 3) for lab, m in KD}}
    for k in (SA, MD): C[k]["total relative to GARCH-t's"] = R(C[k]["total, percent of the position per stock-year"] / C[G]["total, percent of the position per stock-year"], 3)
    OUT["C, loss beyond the 97.5% ES"] = C; lg(json.dumps(OUT)); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
