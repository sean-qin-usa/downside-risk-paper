# r160_a_year_the_model_has_not_seen.py -- 2025, WITH THE FORM AND EVERY NUMBER OF THE MODEL AS THEY STAND.
#
# Why. Every parameter of the paper's model is estimated on data to the end of 2015. Its FORM is not: the firm's
# level replaced a pair of multiples, and the common level and the scale term were added, after earlier forms had
# been scored on 2016 to 2024 and found short on reaction days (results note Sections 38, 39, 44, 45). So the breach
# rate of 2.54% on the reaction days of 2016 to 2024 is that of a form chosen with those years in view. The two other
# split dates do not answer this, because their scoring periods share 2019 to 2024. The data this project holds stop
# on 31 December 2024 (code/panels/download_crsp_universe.py reads a file that ends there). CRSP now has 2025. No
# return of 2025 and no announcement date of 2025 has been downloaded, read or scored by this project, and the form
# of the model, its code and its estimates were fixed before this script was written. This script adds 2025 to the
# rows of r116 and scores it.
#
# What is done. For each of the 1,830 stocks the rows of r116 are kept as stored and the trading days of 2025 are
# appended (code/panels/download_crsp_universe_2025.py; announcement dates and times of 2025 from I/B/E/S through
# code/panels/download_ibes_dates.py, tag universe_2025). The reaction day and the day after are timed by r116's
# rule. GARCH-t is r116's fit on the stock's days before 2016, run forward. The model is estimated by the paper's
# passes (the routine of r157 with the leverage term fixed at zero) on the rows before 2016, which are unchanged, so
# the estimates must be the paper's, and its filters are run forward through 2025: the firm's level is revised by
# each report of 2016 to 2025 and the common level by every firm's reports, as the model says, with no number
# estimated again. Scored on the stock-days of 2025:
#   GARCH-t; GARCH-t with two multiples per stock (the first estimation pass); the same rescaled on each reaction day
#   by the mean squared standardized return on the reaction days of the previous 63 trading days (r148's rule and
#   code); the firm-only case; the model; and the model with a leverage term in the daily clock (r157).
#
# PREDICTIONS, WRITTEN BEFORE ANY DATA OF 2025 WERE DOWNLOADED (2026-12-25). Known beforehand: everything in the
# results note for 2016 to 2024; that 1,381 of the 1,830 stocks have a return on the last trading day of 2024; that
# the two WRDS files hold dates to the end of 2025; and, from the news and not from any data, that share prices fell
# sharply across the market in April 2025. By year from 2016 to 2024 the model's 2.5% VaR was breached on 1.85% to
# 3.53% of reaction days and its 1% VaR on 0.46% to 1.39%; GARCH-t's on 16.2% to 26.1% and 11.1% to 20.5%; the two
# multiples per stock on 2.0% to 6.7%; the firm-only case on 2.1% to 5.0%.
#  U1. The failure. GARCH-t's 2.5% VaR is breached on 17% to 27% of the reaction days of 2025 and its 1% VaR on 12%
#      to 21%.
#  U2. Calibration, which is what this run is for. The model's 2.5% VaR is breached on 1.9% to 3.3% of the reaction
#      days of 2025 and its 1% VaR on 0.5% to 1.5%.
#  U3. The model lowers GARCH-t's quantile loss in 2025 by 6% to 11% at 2.5% and by 9.5% to 17% at 1%, with
#      Diebold-Mariano statistics above 4 at both levels.
#  U4. The order of the forms holds: at 2.5% the two multiples per stock are breached on 3.6% to 7.5% of reaction
#      days and the firm-only case on 2.8% to 5.2%, and the model's rate is the lowest of the three.
#  U5. In loss the model is ahead of the two multiples per stock by 0.3 to 1.1 points of GARCH-t's loss at 2.5%
#      (statistic above 2) and of the firm-only case by between -0.05 and 0.45 points.
#  U6. The plainer level. The two multiples per stock rescaled over 63 trading days are breached on 2.2% to 3.6% of
#      reaction days at 2.5%, and the model is ahead of them in loss by 0.05 to 0.8 points (statistic above 1).
#  U7. The leverage term. The model with a leverage term is ahead of the model by 0.0 to 0.8 points at 2.5%, and its
#      breach rate on reaction days is within 0.3 points of the model's.
#  U8. The day after. The model's 2.5% VaR is breached on 2.6% to 4.8% of the days after (3.5% in 2016 to 2024).
# How to read it. U2 is the test. With about 5,500 reaction days the standard error of a breach rate of 2.5% is 0.21
# points if days were independent and about 0.35 to 0.4 with the dependence within seasons that r149 measured, so
# the range of U2 is about two standard errors either side. If the model is breached on more than 3.5% of the
# reaction days of 2025, its calibration in 2016 to 2024 owed something to the form having been chosen on those
# years, and the paper must say so and lead with this number. If U2 holds, a form chosen on 2016 to 2024 is
# calibrated in a year that had no part in choosing it. If U1 or U3 fails low, the failure of the standard model is
# smaller in 2025 than in the nine years before and the paper reports that. One year is four reporting seasons, so
# every statistic here is weaker than its counterpart for 2016 to 2024, and U5 to U7 are about sizes.
#
# CODE TEST. R160_MAXN=40 runs the first 40 stocks and stops before anything of 2025 is scored: it checks only that
# the stored rows are rebuilt exactly, that GARCH-t's stored volatility is reproduced, and that the routine runs.
# What the test showed (after the predictions were committed and the data downloaded): the 182,896 stored rows of the
# 40 stocks rebuilt exactly, GARCH-t's volatility to 7e-6, 29 of the 40 with rows in 2025. The download reported that
# the newer CRSP file agrees with the stored one on the last quarter of 2024 (93,665 rows in both, one differing by
# more than 0.001 percent). The first full run then died without printing anything: the line that hands each stock
# its stored rows read the whole stored file once per stock and ran out of memory. That line now reads the file
# once; nothing else is changed, and no number of 2025 had been computed.
#
# Usage: python code/panels/download_crsp_universe_2025.py
#        python code/panels/download_ibes_dates.py data/panels/crsp_universe/permnos.csv universe_2025 2025-01-01 2025-12-31
#        python tools/r160_a_year_the_model_has_not_seen.py      (needs r116rows and r127rows_wide as well, and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from arch import arch_model
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r148_level_against_recalibration as R8
import r157_model_with_a_leverage_term as L7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r160"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); DP = lambda f: os.path.join(ROOT, "data", "panels", f); AL = (0.025, 0.01); MAXN = int(os.environ.get("R160_MAXN", "0")); NW = int(os.environ.get("R160_WORKERS", "14")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
SPLIT = np.datetime64("2016-01-01"); Y25 = int((np.datetime64("2025-01-01") - np.datetime64("1970-01-01")).astype(int)); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))

def build(job):   # one stock: the rows of r116 rebuilt from the returns and the announcement record with 2025 added
    key, y, dates, old = job
    try:
        a = []
        for tag in ("earnings_ibes_universe", "earnings_ibes_universe_2025"):
            fn = DP(os.path.join(tag, "%d.csv" % key))
            if os.path.exists(fn): s = pd.read_csv(fn)["announcement"].astype(str); a += list(s[s.str.len() >= 16])
        a = pd.Series(sorted(set(a))); d0 = pd.DatetimeIndex(a.str[:10]).values; n = len(y); ne = int((dates < SPLIT).sum()); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
        p = np.searchsorted(dates, d0); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == d0[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
        r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0; k0 = int(np.argmax(dates >= d0.min()))
        pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
        i = np.arange(k0 + 126, n); typ = np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8); d = dates[i].astype("datetime64[D]").astype(np.int32); yy = y[i].astype(np.float32); sg = sig[i].astype(np.float32); no = len(old["d"])
        ok = len(d) >= no and np.array_equal(d[:no], old["d"]) and np.array_equal(typ[:no], old["typ"]) and np.allclose(yy[:no], old["y"], atol=2e-3)
        if not ok: return key, "the stored rows are not rebuilt: %d stored, %d rebuilt, dates equal %s" % (no, len(d), len(d) >= no and np.array_equal(d[:no], old["d"]))
        dev = float(np.max(np.abs(sg[:no] / old["sig"] - 1))) if no else 0.0; new = np.arange(no, len(d)); assert np.all(d[new] >= Y25), "a new row before 2025"
        return key, dict(d=np.concatenate([old["d"], d[new]]), y=np.concatenate([old["y"], yy[new]]), sig=np.concatenate([old["sig"], sg[new]]), typ=np.concatenate([old["typ"], typ[new]]), nnew=len(new), dev=dev, mu=float(pr["mu"]), nu=float(pr["nu"]))
    except Exception as e:
        return key, "failed: %s" % str(e)[:140]

if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); names = [int(k) for k in Z["names"]]; nid0 = Z["nid"]; cut0 = np.r_[0, np.flatnonzero(np.diff(nid0)) + 1, len(nid0)]; v7 = W["v"].astype(float)
    if MAXN: names = names[:MAXN]
    Dd = pd.concat([pd.read_pickle(os.path.join(UD, "daily.pkl"))[["permno", "date", "ret"]], pd.read_pickle(os.path.join(UD, "daily_2025.pkl")).query("date >= '2025-01-01'")], ignore_index=True); Dd = Dd[Dd.permno.isin(names) & np.isfinite(Dd.ret)].sort_values(["permno", "date"]); G = {int(k): g for k, g in Dd.groupby("permno")}; del Dd
    Zc = {c: Z[c] for c in ("d", "y", "sig", "typ")}; jobs = [(k, G[k]["ret"].values.astype(float), G[k]["date"].values.astype("datetime64[ns]"), {c: Zc[c][cut0[i]:cut0[i + 1]].copy() for c in Zc}) for i, k in enumerate(names)]; del G, Zc
    with Pool(NW) as pool: res = pool.map(build, jobs, chunksize=4)
    bad = [(k, r) for k, r in res if not isinstance(r, dict)]; assert not bad, "rows not rebuilt for %d stocks, e.g. %s" % (len(bad), bad[:3]); del jobs
    cat = lambda c: np.concatenate([r[c] for k, r in res]); dd, typ = cat("d"), np.ascontiguousarray(cat("typ").astype(np.int8)); y = np.ascontiguousarray(cat("y").astype(float)); sig = cat("sig").astype(float); nid = np.concatenate([np.full(len(r["d"]), i, dtype=np.int64) for i, (k, r) in enumerate(res)]); te = dd >= int((SPLIT - np.datetime64("1970-01-01")).astype(int)); is25 = dd >= Y25
    mu = np.concatenate([np.full(len(r["d"]), r["mu"]) for k, r in res]); nu = np.concatenate([np.full(len(r["d"]), r["nu"]) for k, r in res]); dev = max(r["dev"] for k, r in res); n25 = int(sum(r["nnew"] > 0 for k, r in res)); old = ~is25
    assert int(old.sum()) == (len(nid0) if not MAXN else int(cut0[MAXN])), "the rows before 2025 are not the stored rows"; assert dev < 2e-3, "GARCH-t's stored volatility is not reproduced (%.5f)" % dev
    assert np.allclose(mu[old], Z["mu"][:int(old.sum())].astype(float), atol=1e-4) and np.allclose(nu[old], Z["nu"][:int(old.sum())].astype(float), rtol=1e-4), "GARCH-t's stored estimates are not reproduced"
    lg("%d stocks; the %d stored rows rebuilt exactly (dates, kind of day, return) and GARCH-t's volatility to %.1e; %d stocks have rows in 2025: %d stock-days, %d reaction days, %d days after" % (len(names), int(old.sum()), dev, n25, int(is25.sum()), int((is25 & (typ == 0)).sum()), int((is25 & (typ == 1)).sum())))
    cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; D = (y, typ, te, nid, cut); r0 = typ == 0; r1 = typ == 1; ro = typ == 2; dm = T.dmf(dd); ALIB = C7._lib(); Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0); T.NW = NW
    with Pool(NW) as pool:
        S0 = L7.routine(D, Clock, False, None, pool); lg("the model, estimated on the rows before 2016: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f; clocks %s" % (*S0["p5"], S0["k5"], S0["med"]))
        if MAXN: lg("test run on %d stocks ends here, before anything of 2025 is scored" % MAXN); sys.exit(0)
        assert abs(S0["p5"][0] - 3.10) < 0.03 and abs(S0["p5"][1] - 0.113) < 0.002 and abs(S0["p5"][2] - 0.876) < 0.002 and abs(S0["p5"][3] - 0.471) < 0.003 and abs(S0["p5"][4] - 0.0042) < 0.0001 and abs(S0["k5"] - 1.80) < 0.01, "the routine does not reproduce the paper's estimates"
        o9 = te & old; d9 = float(np.quantile(np.abs(S0["v"][o9] / v7[Z["te"]] - 1), 0.99)); assert d9 < 0.01, "the model's stored forecasts for 2016 to 2024 are not reproduced (%.4f)" % d9; lg("the model's stored variances for 2016 to 2024 reproduced: 99th percentile of the relative difference %.5f" % d9)
        S1 = L7.routine(D, Clock, True, S0["X"], pool); lg("with a leverage term: theta %.3f, gamma %.4f, lambda %.5f, kappa_1 %.3f" % (S1["p5"][0], S1["p5"][3], S1["p5"][4], S1["k5"]))
    A = T.stage(y, typ, te, nid, None, 1.0); G0, SA, SR, FO, MD, LV = "GARCH-t", "GARCH-t with two multiples per stock", "the same, rescaled over 63 trading days", "the firm-only case", "the model", "the model with a leverage term"
    z2 = (y - A["mu"]) ** 2 / A["v"]; _, c63 = R8.factors(z2, dd, r0); F = {G0: (mu, sig ** 2, nu), SA: (A["mu"], A["v"], A["nu"]), SR: (A["mu"], np.where(r0, c63 * A["v"], A["v"]), A["nu"]), FO: (S0["firm"][0], S0["firm"][1], S0["firm"][2]), MD: (S0["mu"], S0["v"], S0["nu"]), LV: (S1["mu"], S1["v"], S1["nu"])}
    OUT = {"universe": "the 1,830 stocks of r116 with the trading days of 2025 appended; every parameter estimated before 2016; form, code and estimates fixed before any data of 2025 were downloaded", "predictions_written_before_the_data_were_downloaded": "see the script header (U1-U8)",
           "stocks with rows in 2025": n25, "stock-days of 2025": int(is25.sum()), "reaction days of 2025": int((is25 & r0).sum()), "days after, 2025": int((is25 & r1).sum()), "trading dates of 2025": int(len(np.unique(dd[is25]))),
           "the model's estimates in this run (the paper's)": {"theta": R(S0["p5"][0]), "phi": R(S0["p5"][1], 4), "rho": R(S0["p5"][2], 4), "gamma": R(S0["p5"][3], 4), "lambda": R(S0["p5"][4], 5), "kappa_1": R(S0["k5"])},
           "mean squared GARCH-t residual on reaction days: 2016-2024, 2025": [R(np.mean(((y - mu) / sig)[m_] ** 2), 2) for m_ in (o9 & r0, is25 & r0)], "median of the model's announcement variance over its ordinary variance on reaction days: 2016-2024, 2025": [R(np.median((S0["v"] / S0["h"] - 1)[m_]), 2) for m_ in (o9 & r0, is25 & r0)],
           "mean of the model's squared standardized surprise on reaction days: 2016-2024, 2025": [R(np.mean(((y - S0["mu"]) ** 2 / S0["v"])[m_]), 3) for m_ in (o9 & r0, is25 & r0)], "the 63-day scale factor on the reaction days of 2025: mean, lowest, highest": [R(c63[is25 & r0].mean()), R(c63[is25 & r0].min()), R(c63[is25 & r0].max())]}
    qtr = (pd.to_datetime(dd[is25], unit="D").quarter.values); P = {"2016 to 2024 (reproduction)": o9, "2025": is25}
    for a in AL:
        V = {k: c + np.sqrt(v) * tq(a, n_) for k, (c, v, n_) in F.items()}; L = {k: pin(y, q, a) for k, q in V.items()}; o = {}
        for lab, m in P.items():
            base = L[G0][m].sum(); pts = lambda k, ref, mm=None: [R(100 * float((L[ref] - L[k])[m if mm is None else (m & mm)].sum() / base)), dm(L[ref] - L[k], m if mm is None else (m & mm))]
            o[lab] = {"breach, pct: all days / reaction days / days after / ordinary days": {k: [R(100 * float((y <= q)[m & g].mean()), 2) for g in (np.ones(len(y), bool), r0, r1, ro)] for k, q in V.items()},
                      "gain over GARCH-t, pct of its loss (Diebold-Mariano)": {k: pts(k, G0) for k in F if k != G0}, "the model ahead of each, points of GARCH-t's loss (Diebold-Mariano)": {k: pts(MD, k) for k in (SA, SR, FO)},
                      "the model with a leverage term ahead of the model, points (Diebold-Mariano): all days, ordinary days": [pts(LV, MD), pts(LV, MD, ro)], "gain on reaction days, pct of GARCH-t's loss there": {k: R(100 * float((L[G0] - L[k])[m & r0].sum() / L[G0][m & r0].sum()), 1) for k in F if k != G0}}
        o["2025"]["breach on reaction days by quarter of 2025, pct (reaction days)"] = {k: [[R(100 * float((y[is25] <= q[is25])[(qtr == j) & r0[is25]].mean()), 2), int(((qtr == j) & r0[is25]).sum())] for j in (1, 2, 3, 4)] for k, q in V.items()}
        OUT["level %s%%" % (100 * a)] = o
        g9 = o["2016 to 2024 (reproduction)"]; chk = (g9["gain over GARCH-t, pct of its loss (Diebold-Mariano)"][MD][0], g9["breach, pct: all days / reaction days / days after / ordinary days"][MD][1]); want = (8.42, 2.54) if a == 0.025 else (13.36, 1.00); assert abs(chk[0] - want[0]) < 0.06 and abs(chk[1] - want[1]) < 0.03, "2016 to 2024 not reproduced at %s: %s" % (a, chk)
        lg("level %s: 2016-2024 reproduced (%s); 2025: %s" % (a, chk, json.dumps({k: v for k, v in o["2025"].items() if k.startswith("breach, pct") or k.startswith("gain over")})))
    OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r160/universe.json")
