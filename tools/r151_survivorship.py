# r151: does the result depend on the stocks having survived?
#
# The universe rule of r116 asks for at least 500 daily returns from 2016 to 2024 and at least 8 timed announcements
# after 2015. Both look forward: a stock that was acquired or dropped by its exchange in 2016 or 2017 is not among
# the 1,830, and the paper's first two findings (GARCH-t breached on 22.3% of reaction days; the model on 2.54%)
# are stated for firms that lived. Firms on their way out are not like the others: a target's price is pinned by
# the offer once a deal is announced, and a firm in distress moves more. This script puts them back. The stocks
# that meet every part of the rule that could be checked at the end of 2015 (listing, share type, price, 1,500
# returns from 2005 to 2015, 30 timed announcements before 2016 and 750 days with a calendar) are added whatever
# happened to them afterwards:
#   leavers     stocks with fewer than 500 returns after 2015 (code/panels/download_crsp_leavers.py);
#   thin        stocks of the first download with 500 returns after 2015 but fewer than 8 timed announcements.
# Rows are built as in r116. Every model is estimated again on the enlarged set with data to the end of 2015, by
# the passes of r127's split routine (as r147 does for one date), and scored from 2016 to each stock's last day.
# The common level runs over the reaction days of all stocks, old and new. For the leavers CRSP's delisting return,
# where there is one, is appended as one more ordinary day; the main numbers leave that day out (so that a day
# means the same thing as for the 1,830) and a second line of breach rates includes it.
# Reported, at 2.5% and 1%, for the 1,830, for each added group, for the leavers by CRSP delisting code (200s and
# 300s: acquired or exchanged; 400s and 500s: liquidated or dropped) and for all stocks together: the number of
# stocks, stock-days and reaction days scored; breach rates by type of day for GARCH-t, GARCH-t with two multiples
# per stock, the firm-only case and the model; the gain in quantile loss over GARCH-t with a Diebold-Mariano
# statistic; and the pooled parameters next to the paper's.
#
# Known when this was written (2026-12-24): the paper's numbers for the 1,830; that the download has 238 leavers,
# 237 of them with an announcement record (median 70 announcements), and that 107 stocks of the first download were
# left out for too few announcements before or after. No return of a leaver has been looked at.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  S1. Between 180 and 235 leavers enter, with 500 to 1,300 reaction days scored among them.
#  S2. GARCH-t on the leavers: its 2.5% VaR is breached on 12% to 22% of reaction days and its 1% VaR on 8% to 17%;
#      both rates are below those of the 1,830 (22.3% and 17.0%), because a target's price is pinned.
#  S3. The model on the leavers: breached on 1.2% to 4.0% of reaction days at 2.5% and on 0.3% to 2.0% at 1% (with
#      about 900 days a binomial standard error is 0.5 points at 2.5%).
#  S4. The model lowers GARCH-t's loss on the leavers by 3% to 9% at 2.5% and by 5% to 14% at 1%, with a
#      Diebold-Mariano statistic above 2 at both.
#  S5. Among leavers that were acquired or exchanged the model's 2.5% VaR is breached on fewer than 3% of reaction
#      days.
#  S6. All stocks together: the model's gain over GARCH-t is within 0.25 points of 8.42% at 2.5% and within 0.4 of
#      13.36% at 1%; its VaR is breached on 2.4% to 2.7% and on 0.9% to 1.1% of reaction days; GARCH-t's on 21.5%
#      to 22.5% at 2.5%. The pooled parameters stay near the paper's: gamma 0.44 to 0.50, lambda 0.0035 to 0.0050,
#      theta 2.6 to 3.6.
#  S7. (check, not a prediction) For the 1,830 the forecasts from the enlarged estimation are close to the paper's:
#      the model's gain within 0.1 points of 8.42% and its breach rate on reaction days within 0.1 of 2.54%.
# What the outcome will mean. If S3 and S6 hold, the survival requirement did not make the result, and the paper
# can say so with these numbers. If the model is breached on more than 4% of the leavers' reaction days, or loses
# to GARCH-t on them, the paper must say that the model is calibrated for firms that stay listed and not for those
# about to leave.
# Code test before the run: R151_MAXN=60 keeps the first 60 of the 1,830 and the first 40 added stocks to check
# that the code runs; no number from it is a result. It ran (2026-12-24). It printed which added stocks are left out
# (of the 238 leavers, 1 has no announcement record and 14 have fewer than 30 announcements before 2016; of the
# 123 other stocks of the first download, 16 and 79), so the count in S1 was known to be near 223 before the full
# run; S1 was not changed. No breach rate or loss of an added stock was looked at.
# Usage: python code/panels/download_crsp_leavers.py
#        python code/panels/download_ibes_dates.py data/panels/crsp_universe/permnos_leavers.csv universe_leavers 1998-01-01 2024-12-31
#        python tools/r151_survivorship.py     (needs also r116rows.npz, r127rows_wide.npz, daily.pkl and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r151"); os.makedirs(OUTD, exist_ok=True); DP = lambda *f: os.path.join(ROOT, "data", "panels", *f); UD = DP("crsp_universe"); AL = (0.025, 0.01); SPLIT = np.datetime64("2016-01-01"); MAXN = int(os.environ.get("R151_MAXN", "0")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
def rows_of(key, y, dates, folder, dl=None):   # as r116's work, without the eight announcements after 2015; dl: (date, return) of a delisting return to append
    fn = DP(folder, "%d.csv" % key)
    if not os.path.exists(fn): return "no announcement record"
    a = pd.read_csv(fn)["announcement"].astype(str); a = a[a.str.len() >= 16]; d0 = pd.DatetimeIndex(a.str[:10]).values
    if (d0 < SPLIT).sum() < 30: return "fewer than 30 announcements before 2016"
    n = len(y); ne = int((dates < SPLIT).sum()); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0; p = np.searchsorted(dates, d0); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == d0[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
    r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0; k0 = int(np.argmax(dates >= d0.min()))
    if ne - k0 < 750: return "fewer than 750 days before 2016 with a calendar"
    if n - ne < 1: return "no return after 2015"
    i = np.arange(k0 + 126, n); typ = np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8); d = dates[i].astype("datetime64[D]").astype(np.int32); yy = y[i].astype(float); te = i >= ne; flag = np.zeros(len(i), bool)
    if dl is not None and np.isfinite(dl[1]): d = np.append(d, max(int(np.datetime64(dl[0], "D").astype(np.int32)), int(d[-1]) + 1)).astype(np.int32); yy = np.append(yy, dl[1]); typ = np.append(typ, np.int8(2)); te = np.append(te, True); flag = np.append(flag, True)
    return dict(d=d, y=yy, typ=typ, te=te, dl=flag)
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); names0 = [int(x) for x in A["names"]]; nid, dd, typ, te, y = A["nid"].astype(np.int64), A["d"].astype(np.int32), A["typ"], A["te"], A["y"].astype(float); v7 = W["v"].astype(float)
    if MAXN: m = nid < MAXN; nid, dd, typ, te, y, v7 = nid[m], dd[m], typ[m], te[m], y[m], v7[m]; names0 = names0[:MAXN]
    n0 = len(names0); grp = ["the 1,830"] * n0; code = [0] * n0; add = []; why = {}
    X = pd.read_csv(os.path.join(UD, "leavers_delist.csv"), parse_dates=["dlstdt"]).set_index("permno"); DL = pd.read_pickle(os.path.join(UD, "daily_leavers.pkl")); D0 = pd.read_pickle(os.path.join(UD, "daily.pkl")); D0 = D0[~D0.permno.isin(set(int(x) for x in A["names"]))]
    for lab, D, folder in (("leavers", DL, "earnings_ibes_universe_leavers"), ("thin", D0, "earnings_ibes_universe")):
        for k, g in D.groupby("permno"):
            k = int(k); x = X.loc[k] if (lab == "leavers" and k in X.index) else None; r = rows_of(k, g["ret"].values.astype(float), g["date"].values.astype("datetime64[ns]"), folder, None if x is None else (x.dlstdt, float(x.dlret)))
            if isinstance(r, dict): add.append((lab, k, 0 if x is None else int(x.dlstcd), r))
            else: why["%s: %s" % (lab, r)] = why.get("%s: %s" % (lab, r), 0) + 1
    if MAXN: add = add[:40]
    lg("%d of the 1,830, %d stocks added (%d leavers, %d thin); left out: %s" % (n0, len(add), sum(a_[0] == "leavers" for a_ in add), sum(a_[0] == "thin" for a_ in add), why)); dl = np.zeros(len(y), bool)
    for j, (lab, k, c, r) in enumerate(add): nid = np.concatenate([nid, np.full(len(r["y"]), n0 + j, dtype=np.int64)]); dd = np.concatenate([dd, r["d"]]); typ = np.concatenate([typ, r["typ"]]); te = np.concatenate([te, r["te"]]); y = np.concatenate([y, r["y"]]); dl = np.concatenate([dl, r["dl"]]); grp.append(lab); code.append(c)
    v7 = np.concatenate([v7, np.full(len(y) - len(v7), np.nan)]); grp = np.array(grp); code = np.array(code); typ = typ.astype(np.int8); r0 = typ == 0; r1 = typ == 1; o = typ == 2; LIB = C7._lib(); dm = T.dmf(dd)
    # ---- the passes of r127's split routine on the enlarged set, as r147 for one estimation date
    Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); x0 = (4.5, 0.13, 0.85); G = T.stage(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A_ = T.stage(y, typ, te, nid, None, 1.0); lg("GARCH-t and the two-multiple GARCH-t fitted")
    CA = Clock(A_["h"], A_["mu"], A_["nu"]); pB, _ = CA.fit(False, False, x0); JB, _, _ = CA.rows(pB); C = T.stage(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); JD, _, _ = CC.rows(pD); kD = CC.kappa1(); vM = np.where(r0, C["h"] + JD, np.where(r1, kD * C["h"], C["h"])); lg("the firm-only case fitted")
    p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); S = T.stage(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, md = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"])); lg("the model fitted")
    K = ("GARCH-t", "GARCH-t with two multiples per stock", "the firm-only case", "the model"); F = {K[0]: (G["mu"], G["v"], G["nu"]), K[1]: (A_["mu"], A_["v"], A_["nu"]), K[2]: (C["mu"], vM, C["nu"]), K[3]: (S["mu"], v5, S["nu"])}
    gr = grp[nid]; cd = code[nid]; GROUPS = [("the 1,830", gr == "the 1,830"), ("leavers", gr == "leavers"), ("leavers acquired or exchanged (delisting codes 200 to 399)", (gr == "leavers") & (cd >= 200) & (cd < 400)), ("leavers liquidated or dropped (codes 400 to 599)", (gr == "leavers") & (cd >= 400) & (cd < 600)), ("thin", gr == "thin"), ("all stocks", np.ones(len(y), bool))]
    q7 = np.abs(v5 / v7 - 1.0)[te & r0 & np.isfinite(v7)]; CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
    OUT = {"universe": "the 1,830 stocks of r116 and the stocks its rule left out for what happened after 2015; every model estimated again on all of them with data to the end of 2015; scored from 2016", "predictions_written_before_run": "see the script header (S1-S7)", "left out of the added groups": why,
           "pooled parameters (the paper's: theta 3.10, phi 0.113, rho 0.876, gamma 0.471, lambda 0.0042, kappa_1 1.80)": {"theta": R(p5[0], 2), "phi": R(p5[1]), "rho": R(p5[2]), "gamma": R(p5[3]), "lambda": R(p5[4], 5), "kappa_1": R(k5, 2)},
           "the 1,830, reaction days scored: share with a variance within 1% of the paper's model, largest relative difference": [R(np.mean(q7 < 0.01), 4), R(q7.max(), 4)], "delisting returns appended": int(dl.sum()), "delisting codes of the leavers that enter": pd.Series(code[grp == "leavers"] // 100 * 100).value_counts().sort_index().astype(int).to_dict()}
    OUT["delisting codes of the leavers that enter"] = {str(k): int(v) for k, v in OUT["delisting codes of the leavers that enter"].items()}
    for a in AL:
        V = {k: c + np.sqrt(v) * M.tq(a, n) for k, (c, v, n) in F.items()}; L = {k: M.pin(y, V[k], a) for k in K}; o_ = {}
        for lab, g in GROUPS:
            m = te & g & ~dl
            if m.sum() == 0: continue
            tot = L[K[0]][m].sum(); o_[lab] = {"stocks": int(len(np.unique(nid[m]))), "stock-days": int(m.sum()), "reaction days": int((m & r0).sum()), "gain over GARCH-t, pct of its loss (Diebold-Mariano)": {k: [R(100 * (1 - L[k][m].sum() / tot), 2), dm(L[K[0]] - L[k], m)] for k in K[1:]},
                      "breach, pct": {k: {c_: R(100 * (y <= V[k])[m & cm].mean(), 2) for c_, cm in CELL if (m & cm).any()} for k in K}, "breach on all days with the delisting return as one more day, pct": {k: R(100 * (y <= V[k])[te & g].mean(), 2) for k in K}}
        OUT["level %g%%" % (100 * a)] = o_; lg("%g%%: %s" % (100 * a, json.dumps(o_)))
    lg(json.dumps({k: v for k, v in OUT.items() if not k.startswith("level")}))
    if not MAXN: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
