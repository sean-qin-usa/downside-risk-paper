# r111_coverage_tests.py -- THE STANDARD BACKTESTS ON SINGLE STOCKS: DO THEY SEE THE CALENDAR FAILURE?
#
# Every comparison so far is by loss (quantile loss, FZ0, Diebold-Mariano, model confidence sets). The literature's
# other standard is the coverage backtest, and the paper needs it. There is also a question of substance. GARCH-t's
# 2.5% VaR is breached on 18% to 25% of reaction days, but reaction days are 1.6% of days and are not adjacent, and the
# model's coverage over all days is close to nominal. A test of unconditional coverage, or of whether breaches
# follow breaches, may not see a failure of that kind at all. If the standard battery passes a model that is breached
# ten times too often on a date known in advance, that is worth a table.
# Per name, on the test rows of r102, at 2.5% and 1%:
#   UC   unconditional coverage (Kupiec 1995), chi-square(1)
#   CC   conditional coverage (Christoffersen 1998): UC plus first-order independence of breaches, chi-square(2)
#   DQ   dynamic quantile test (Engle and Manganelli 2004): breach less its level on a constant, four lagged breaches
#        and the VaR itself, chi-square(6)
#   DQ-date  the same test with the regressors a risk manager has in advance: a constant, the reaction-day flag and the
#        day-after flag, chi-square(3)
# Models: GARCH-t; the calendar GARCH-t (C1); with the firm's announcement variance (C2); the neural network without
# the calendar and with calendar inputs; the trees on the robust scale with calendar inputs. Parameters of C1 and C2
# are r102's (pre-test). Reported: the share of names for which each test rejects at 5% (5% is what a correct model
# gives), and pooled breach rates by type of day.
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-30). Known beforehand: breach rates by type of day (r102: GARCH-t 18% to
# 25% on reaction days at 2.5%; C2 2.9% to 4.3%), and all-day breach rates of 2.5% to 3.0% for every model.
#  T1. The test with the date rejects GARCH-t for at least 60% of names at 2.5% on each panel, and the neural network
#      without the calendar for at least 50%.
#  T2. It rejects C1 and C2 for at most 15% of names on each panel.
#  T3. The standard battery does not see it: for UC and for CC the rejection rate of GARCH-t is within 10 points of
#      C2's on each panel at 2.5%.
#  T4. DQ with lagged breaches and the VaR: no call on the gap; the rejection rate of every model is above 5% and below
#      40% at 2.5%.
#  T5. At 1% the test with the date still rejects GARCH-t for at least 40% of names on each panel.
# How to read it. If T1 to T3 hold, the paper can say that the failure is invisible to unconditional and first-order
# conditional coverage tests and plain to a test that conditions on the date, and should recommend that regressor.
# Usage: python tools/r111_coverage_tests.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl and the r102 result file)
import os, sys, json, math, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; AL = (0.025, 0.01); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r111"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); xlogy = lambda x, y: np.where(x > 0, x * np.log(np.maximum(y, 1e-300)), 0.0)
def uc(h, a): n, x = len(h), float(h.sum()); p = x / n; return float(-2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p)))
def ind(h):
    a_, b_ = h[:-1], h[1:]; n00 = float(((a_ == 0) & (b_ == 0)).sum()); n01 = float(((a_ == 0) & (b_ == 1)).sum()); n10 = float(((a_ == 1) & (b_ == 0)).sum()); n11 = float(((a_ == 1) & (b_ == 1)).sum())
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    return float(-2 * (xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p) - xlogy(n00, 1 - p01) - xlogy(n01, p01) - xlogy(n10, 1 - p11) - xlogy(n11, p11)))
def dq(h, a, X):   # Engle and Manganelli (2004): (h - a)'X (X'X)^-1 X'(h - a) / (a (1 - a))
    y = h - a; XtX = X.T @ X
    try: b = np.linalg.solve(XtX, X.T @ y)
    except np.linalg.LinAlgError: return np.nan
    return float(b @ XtX @ b / (a * (1 - a)))
# FOLLOW-UP, WRITTEN AFTER THE RUN WAS SEEN (2026-11-30). DQ-date has a constant among its regressors, so it also rejects
# a model whose coverage is off on all days, and on US large caps every model's is (3.0% against 2.5%; UC rejects 29%
# to 46% of names). To separate the date from the level: a Wald test of the two date coefficients alone, the breach
# rate free, chi-square(2). Expected: it rejects GARCH-t for at least 60% of names on each panel and C1 and C2 for at
# most 15%.
def date_only(h, X):
    p = float(h.mean())
    if p <= 0 or p >= 1: return np.nan
    try: Ci = np.linalg.inv(X.T @ X); b = Ci @ (X.T @ h); return float(b[1:] @ np.linalg.solve(Ci[1:, 1:], b[1:]) / (p * (1 - p)))
    except np.linalg.LinAlgError: return np.nan
A = pd.read_pickle(DP(WHAT + "_r102rows.pkl"))
if WHAT != "holdout":   # the rows of r100, as in r102
    Cc = pd.read_pickle(DP(WHAT + "_calcache.pkl")); pos = pd.Series(np.arange(len(Cc)), index=pd.MultiIndex.from_arrays([Cc["name"].astype(str).values, pd.to_datetime(Cc.date).dt.strftime("%Y-%m-%d").values])).reindex(pd.MultiIndex.from_arrays([A["name"].astype(str).values, pd.to_datetime(A.date).dt.strftime("%Y-%m-%d").values])).values
    A["U"] = A.U.values & np.isfinite(pos) & Cc.U.values[np.where(np.isfinite(pos), pos, 0).astype(int)]
A = A[np.isfinite(A.r0) & (A.U | ~A.test)].sort_values(["name", "date"]).reset_index(drop=True); PAR = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r102", WHAT + ".json")))["parameters_pre_test"]; c0, c1, th1, th2, w2 = (PAR[k] for k in ("c0", "c1", "theta_no_history", "theta", "w"))
typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values
sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")   # the firm's announcement variance, as r100 and r102
H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2); J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * H, th1 * sb)
sd1 = np.where(typ == 0, c0 * ms, np.where(typ == 1, c1 * ms, ms)); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J), sd1)
MODELS = {"GARCH-t": lambda a: A.mu.values + A.sig.values * tq(a, A.nu.values), "calendar GARCH-t (C1)": lambda a: mm + sd1 * tq(a, mn), "with the firm's announcement variance (C2)": lambda a: mm + sd2 * tq(a, mn),
          "neural network, no calendar": lambda a: A["neural network, retrained__%s" % a].values, "neural network, calendar inputs": lambda a: A["neural network, calendar inputs__%s" % a].values, "trees on robust scale, calendar inputs": lambda a: A["trees on robust scale, calendar inputs__%s" % a].values}
TESTS = (("UC", 1), ("CC", 2), ("DQ", 6), ("DQ-date", 3), ("date terms only", 2)); OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (T1-T5)", "names": int(A["name"].nunique()), "test_rows": int(te.sum())}; idx = {k: np.flatnonzero((A["name"].values == k) & te) for k in pd.unique(A["name"])}
for a in AL:
    row = {}
    for m, f in MODELS.items():
        v = f(a); hit = (y <= v).astype(float); P = {t: [] for t, _ in TESTS}
        for k, ii in idx.items():
            h = hit[ii]; ok = np.isfinite(v[ii])
            if ok.sum() < 500: continue
            h = h[ok]; vv = v[ii][ok]; r0 = (typ[ii][ok] == 0).astype(float); r1 = (typ[ii][ok] == 1).astype(float); n = len(h); L = 4
            Xd = np.column_stack([np.ones(n - L)] + [h[L - j:n - j] - a for j in range(1, L + 1)] + [vv[L:]]); st = {"UC": uc(h, a), "CC": uc(h, a) + ind(h), "DQ": dq(h[L:], a, Xd), "DQ-date": dq(h, a, np.column_stack([np.ones(n), r0, r1])) if r0.sum() >= 8 else np.nan, "date terms only": date_only(h, np.column_stack([np.ones(n), r0, r1])) if r0.sum() >= 8 else np.nan}
            for (t, df) in TESTS:
                if np.isfinite(st[t]): P[t].append(float(stats.chi2.sf(st[t], df)))
        u = te & np.isfinite(v); row[m] = {"names_tested": len(P["UC"]), "rejected_at_5pct_share": {t: round(float(np.mean(np.array(P[t]) < 0.05)), 3) for t, _ in TESTS}, "median_p": {t: round(float(np.median(P[t])), 3) for t, _ in TESTS},
                                           "breach_pct": {"all days": round(100 * float(hit[u].mean()), 2), "reaction days": round(100 * float(hit[u & (typ == 0)].mean()), 2), "day after": round(100 * float(hit[u & (typ == 1)].mean()), 2), "other days": round(100 * float(hit[u & o].mean()), 2)}}
        print("%s %s%%  %-44s rejected: %s | breach %s" % (WHAT, 100 * a, m, row[m]["rejected_at_5pct_share"], row[m]["breach_pct"]), flush=True)
    OUT[str(a)] = row
json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1)
