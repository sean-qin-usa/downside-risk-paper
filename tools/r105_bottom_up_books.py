# r105_bottom_up_books.py -- THE SAME BOOKS UNDER A BOTTOM-UP RISK MODEL: FACTOR VARIANCE PLUS NAME-LEVEL SPECIFIC VARIANCE.
#
# r104 found that in hedged and long-short books the earnings calendar does not diversify away. Its baseline was each
# book's own GARCH-t on the book's return (top-down). A desk does not usually forecast that way. The standard form is
# bottom-up: the book's variance is its factor exposure squared times the factor's variance, plus the sum over names
# of squared weight times the name's specific variance. The first objection to r104 is that a name-level model may
# not have the failure. This script builds the bottom-up model on the books of r104 and gives it the calendar at the
# level where it belongs, the name.
#   One factor, the equal-weighted return of the panel (the hedge of r104): GARCH-t fitted on pre-test days.
#   Specific return of a name: its return less its pre-test alpha and beta times the factor.
#   BU    plain specific variance: GARCH-t on the specific return (the "control" fit of r78, same optimiser as below)
#   BUa   BU with the day's announcement variance added at the book level and the average share removed (as r104)
#   BUm   calendar-aware specific variance: the masked GARCH-t of r78 on the specific return (reaction day and the day
#         after add nothing to the likelihood or to the recursion), times the pre-test variance ratio of the specific
#         return on those two days (two numbers per panel, pooled over names). This is the single-name model C1 of the
#         paper applied to specific returns, then added up.
#   TD, TDi  r104's top-down GARCH-t and its informed version, on the same books (a check and a reference).
# VaR of a bottom-up model: the book's pre-test mean plus the model's volatility times the empirical quantile of the
# book's pre-test standardized returns under that model (filtered historical simulation, one quantile per book,
# model and level; no test row used). Same books, sizes and draws as r104.
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-29). Known beforehand: r104 (top-down: gain 1.3% to 2.2% at a hundred
# names in hedged books, nothing long-only; plain VaR breached on 6.9% to 9.2% of the heaviest 5% of days at fifty
# names) and the single-name results (C1 gains 5% to 9% at 2.5%).
#  B1. The bottom-up model without the calendar has the same failure. Hedged and long-short books of fifty names: on
#      the 5% of test days with the largest earnings share, BU's 2.5% VaR is breached on 4.5% to 9% of days, on each
#      panel.
#  B2. The calendar at the name level repairs it and the repair does not fade as r104's does. For hedged and
#      long-short books BUm has the lower 2.5% loss against BU at every size on every panel; the gain is 1.5% to 5% at
#      fifty names and 1% to 4% at a hundred; and the gain at a hundred names is between 40% and 80% of the gain at
#      twenty. Positive for at least 80% of the draws at fifty names.
#  B3. BUm's 2.5% VaR is breached on at most 3.5% of those heaviest days at fifty names.
#  B4. Long-only books of twenty names or more: BUm gains under 0.5% over BU (the factor variance dominates).
#  B5. BUm has the lowest 2.5% loss of the five models for hedged books in at least seven of the nine cells (three
#      panels; twenty, fifty and a hundred names), and is at least 0.5% better than the top-down informed model at
#      fifty names on each panel.
#  B6. BUa, the announcement variance added without the masked filter, gets between a third and two thirds of BUm's
#      gain at fifty names: the rest is the weeks after a report, when a plain filter's specific variance is too high.
# How to read it, fixed here. If B1 and B2 hold, r104 is not an artefact of forecasting the book top-down: a
# name-level specific-risk model without announcement dates is breached in reporting weeks as the top-down model is,
# and the dates repair it. If BU does not fail on heavy days (B1 fails low), the paper's claim for hedged books
# applies to top-down VaR only.
# Usage: python tools/r105_bottom_up_books.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "tools")); WHAT = sys.argv[1]
import r78_calendar_garch as R78   # fit_one: the masked and the control GARCH-t
AL = (0.01, 0.025); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r105"); os.makedirs(OUTD, exist_ok=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); MODELS = ("TD", "TDi", "BU", "BUa", "BUm")

G = {}
def name_fit(j):   # specific return of name j: plain and masked GARCH-t
    e, ne = G["E"][:, j], G["ne"]
    try:
        pr = arch_model(e[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params
        _, fm = R78.fit_one((j, e, G["F0"][:, j], G["F1"][:, j], ne, [float(pr["mu"]), 0.0, float(pr["alpha[1]"]), float(pr["beta[1]"]), float(pr["nu"])]))
        return j, fm["control"]["s2"], fm["masked"]["s2"], float(fm["masked"]["th"][0])
    except Exception as ex: return j, None, None, str(ex)[:80]

def book(job):
    kind, N, seed = job; R, pre, rm = G["R"], G["pre"], G["rm"]; M = R.shape[1]; te = ~pre
    cols = np.array([seed]) if N == 1 else (np.arange(M) if N == M else np.random.default_rng(1000 * N + seed).choice(M, N, replace=False)); w = np.zeros(M)   # the books of r104
    if kind == "long-short": w[cols[:N // 2]] = 1.0 / N; w[cols[N // 2:]] = -1.0 / N
    else: w[cols] = 1.0 / N
    if kind == "hedged": w = w - float(np.polyfit(rm[pre], (R @ w)[pre], 1)[0]) / M
    if kind != "long": w = w / float(np.std((R @ w)[pre]))
    rp = R @ w; w2 = w * w; VaR = {}
    try:   # top-down, as r104
        pr = arch_model(rp[pre], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(rp, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
    except Exception: return None
    mu, nu = float(pr["mu"]), float(pr["nu"]); v = sig ** 2; ext = G["EXT"] @ w2; s = np.sqrt(np.maximum(v + ext - ext[pre].mean() / v[pre].mean() * v, 0.25 * v) / v)
    for a in AL: VaR[("TD", a)] = mu + sig * tq(a, nu); VaR[("TDi", a)] = mu + sig * s * tq(a, nu)
    vf = float(w @ G["b"]) ** 2 * G["vm"]; vbu = vf + G["S2C"] @ w2; ex = G["EXE"] @ w2; V = {"BU": vbu, "BUa": np.maximum(vbu + ex - ex[pre].mean() / vbu[pre].mean() * vbu, 0.25 * vbu), "BUm": vf + G["S2MK"] @ w2}; mp = float(rp[pre].mean())
    for m, vv in V.items():
        z = (rp - mp) / np.sqrt(vv)
        for a in AL: VaR[(m, a)] = mp + np.sqrt(vv) * float(np.quantile(z[pre], a))
    sh = ex / vbu; top = te & (sh >= np.quantile(sh[te], 0.95)); out = {"kind": kind, "N": N, "specific_share_of_BU_variance_test": float(1 - (vf[te].mean() / vbu[te].mean())), "earnings_share_test": float(ex[te].mean() / np.mean((rp[te] - mp) ** 2))}
    for a in AL:
        L = {m: pin(rp, VaR[(m, a)], a) for m in MODELS}; g = lambda ref, m: 100 * float((L[ref] - L[m])[te].sum() / L[ref][te].sum())
        out[str(a)] = {"BUm_over_BU": g("BU", "BUm"), "BUa_over_BU": g("BU", "BUa"), "TDi_over_TD": g("TD", "TDi"), "BU_over_TD": g("TD", "BU"), "BUm_over_TD": g("TD", "BUm"), "BUm_over_TDi": g("TDi", "BUm"), "lowest": min(MODELS, key=lambda m: float(L[m][te].sum())),
                       **{"breach_top5_" + m: 100 * float((rp <= VaR[(m, a)])[top].mean()) for m in MODELS}, **{"breach_" + m: 100 * float((rp <= VaR[(m, a)])[te].mean()) for m in MODELS}}
    return out

if __name__ == "__main__":
    A = pd.read_pickle(os.path.join(ROOT, "data", "panels", WHAT + "_r102rows.pkl")); A = A[np.isfinite(A.r0)]   # the balanced matrix of r104
    first, last = A.groupby("name")["date"].min(), A.groupby("name")["date"].max(); start = first.quantile(0.9); keep = first.index[(first <= start) & (last == last.max())]; B = A[A["name"].isin(keep) & (A.date >= start)]
    R = B.pivot(index="date", columns="name", values="y"); R = R[R.notna().all(1)]; piv = lambda c: B.pivot(index="date", columns="name", values=c).reindex(R.index).values
    t1 = B[B.test].groupby("name")["date"].min().max(); tst = np.asarray(R.index >= t1); prem = ~tst; ne = int(prem.sum()); assert prem[:ne].all()
    S2 = piv("msig") ** 2; F0 = (piv("r0") == 1).astype(float); F1 = ((piv("r1") == 1) & (F0 == 0)).astype(float); um = (piv("y") - piv("mmu")) ** 2 / S2; k0 = float(um[prem][F0[prem] == 1].mean()); k1 = float(um[prem][F1[prem] == 1].mean()); M = R.shape[1]; Rv = R.values; rm = Rv.mean(1)
    ab = np.array([np.polyfit(rm[prem], Rv[prem, j], 1) for j in range(M)]); b = ab[:, 0]; E = Rv - ab[:, 1][None, :] - rm[:, None] * b[None, :]
    pm = arch_model(rm[prem], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; vm = np.asarray(arch_model(rm, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pm.values).conditional_volatility) ** 2
    G.update(E=E, F0=F0, F1=F1, ne=ne)
    with Pool(int(os.environ.get("R105_WORKERS", "15"))) as pool: fits = pool.map(name_fit, range(M), chunksize=1)
    bad = [j for j, c, m, mu in fits if c is None]; assert not bad, "specific-return fits failed for %s: %s" % (bad, [f[3] for f in fits if f[1] is None][:3])
    S2C = np.column_stack([f[1] for f in fits]); S2M = np.column_stack([f[2] for f in fits]); MUE = np.array([f[3] for f in fits]); ue = (E - MUE[None, :]) ** 2 / S2M; k0e = float(ue[prem][F0[prem] == 1].mean()); k1e = float(ue[prem][F1[prem] == 1].mean()); lg("%s: %d names fitted; variance ratio of the specific return on the reaction day %.2f, the day after %.2f (total return: %.2f, %.2f)" % (WHAT, M, k0e, k1e, k0, k1))
    G.update(R=Rv, pre=prem, rm=rm, b=b, vm=vm, S2C=S2C, S2MK=S2M * (1 + (k0e - 1) * F0 + (k1e - 1) * F1), EXE=(k0e - 1) * S2M * F0 + (k1e - 1) * S2M * F1, EXT=(k0 - 1) * S2 * F0 + (k1 - 1) * S2 * F1); K = int(os.environ.get("R105_DRAWS", "40")); SZ = [n for n in (1, 2, 5, 10, 20, 50, 100) if n < M]
    jobs = [("long", N, s) for N in SZ + [M] for s in (range(M) if N == 1 else ([0] if N == M else range(K)))] + [("hedged", N, s) for N in SZ for s in (range(M) if N == 1 else range(K))] + [("long-short", N, s) for N in SZ if N % 2 == 0 for s in range(K)]
    with Pool(int(os.environ.get("R105_WORKERS", "15"))) as pool: res = [r for r in pool.map(book, jobs, chunksize=4) if r is not None]
    OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (B1-B6)", "names": M, "days": int(len(R)), "test_days": int(tst.sum()), "test_from": str(pd.Timestamp(t1).date()), "variance_ratio_pre_test": {"specific return, reaction day": round(k0e, 2), "specific return, day after": round(k1e, 2), "total return, reaction day": round(k0, 2), "total return, day after": round(k1, 2)},
           "median_specific_garch": {"plain_alpha_beta": None, "note": "see r78 for the estimator"}, "books": {}}
    for kind in ("long", "hedged", "long-short"):
        OUT["books"][kind] = {}
        for N in sorted({r["N"] for r in res if r["kind"] == kind}):
            rr = [r for r in res if r["kind"] == kind and r["N"] == N]; row = {"books": len(rr), "specific_share_of_BU_variance_test": round(float(np.mean([r["specific_share_of_BU_variance_test"] for r in rr])), 3), "earnings_share_test": round(float(np.mean([r["earnings_share_test"] for r in rr])), 4)}
            for a in AL:
                d = {}
                for k_ in ("BUm_over_BU", "BUa_over_BU", "TDi_over_TD", "BU_over_TD", "BUm_over_TD", "BUm_over_TDi"): g = np.array([r[str(a)][k_] for r in rr]); d[k_] = {"gain_pct": round(float(g.mean()), 2), "se_across_books": round(float(g.std() / math.sqrt(len(g))), 2) if len(g) > 1 else None, "share_of_books_with_gain": round(float((g > 0).mean()), 2)}
                d["lowest_loss_share_of_books"] = {m: round(float(np.mean([r[str(a)]["lowest"] == m for r in rr])), 2) for m in MODELS}; d["breach_top5"] = {m: round(float(np.mean([r[str(a)]["breach_top5_" + m] for r in rr])), 2) for m in MODELS}; d["breach"] = {m: round(float(np.mean([r[str(a)]["breach_" + m] for r in rr])), 2) for m in MODELS}; row[str(a)] = d
            OUT["books"][kind][str(N)] = row; a_ = row["0.025"]; lg("%-10s N=%-4d BUm/BU %5.2f (%s, %.2f)  BUa/BU %5.2f  TDi/TD %5.2f  BU/TD %5.2f  BUm/TD %5.2f  BUm/TDi %5.2f | top5 breach %s | lowest %s | spec share %.2f" % (kind, N, a_["BUm_over_BU"]["gain_pct"], a_["BUm_over_BU"]["se_across_books"], a_["BUm_over_BU"]["share_of_books_with_gain"], a_["BUa_over_BU"]["gain_pct"], a_["TDi_over_TD"]["gain_pct"], a_["BU_over_TD"]["gain_pct"], a_["BUm_over_TD"]["gain_pct"], a_["BUm_over_TDi"]["gain_pct"], a_["breach_top5"], a_["lowest_loss_share_of_books"], row["specific_share_of_BU_variance_test"]))
    OUT.pop("median_specific_garch"); json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1); lg("wrote %s" % os.path.join(OUTD, WHAT + ".json"))
