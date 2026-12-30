# r168_horizons_in_plain_terms.py -- WHAT THE HORIZON DOES TO THE ERROR IN A RISK MANAGER'S TERMS, AND WHEN THE DATE HAS TO BE KNOWN.
#
# Why. Section 85 gave the schedule's effect at seven horizons as breach rates and falls in quantile loss. Three
# things about it were left unsaid, and the horizon proposition was stated more broadly than it was proved.
#  (1) What the error is, in the terms of someone who holds capital against an H-day loss: does the schedule ask for
#      more capital or for the same capital at other times; where the standard forecast's breaches are; how large
#      the shortfall is when they come; and when in the quarter they come.
#  (2) What the proposition assumes. The variance identity needs the schedule of the next H days to be known on the
#      evening of the forecast. Firms announce the date of a report some weeks ahead, not a quarter ahead, so at 22
#      and 44 days the "known date" forecast of Section 85 uses a date that is often not yet public. The ratio
#      rho(H) further assumes one report in the window, every position in it equally likely, the clock at its mean
#      and no report in the days just before the window. And a variance does not give a quantile: the rule used the
#      one-day shape, and it is the simulated forecasts of Section 85 that say how good that is.
#  (3) Why a guessed date is worth more as the horizon grows, as a statement and not as a table.
#
# The statement for (3). On evening s let pi be the probability, given what is public, that the awaited report falls
# in the next H days; V1 and V0 the window's variance with and without it; l1(q) and l0(q) the expected quantile loss
# of a forecast q in the two cases, minimised at q1 and q0. A forecaster who knows only pi forecasts the quantile of
# the mixture and has expected loss l(pi) = min over q of [pi l1(q) + (1 - pi) l0(q)]: a minimum of functions linear
# in pi, so concave, equal to the known-date loss at pi = 0 and pi = 1. The cost of not knowing the date,
#     c(pi) = l(pi) - pi l1(q1) - (1 - pi) l0(q0),
# is therefore zero when pi is 0 or 1, positive in between, and (take q = q0, then q = q1)
#     c(pi) <= min{ pi G1, (1 - pi) G0 },   G1 = l1(q0) - l1(q1),   G0 = l0(q1) - l0(q0):
# no more than the probability of the report times the cost of ignoring it, and no more than the probability of no
# report times the cost of allowing for one. The exact date is worth something only on evenings when it is in doubt
# whether the report falls inside the window. At one day that is every evening near the expected date, the
# reaction day's own eve included. At H days it is the evenings on which an edge of the window is near the expected
# date, and on those the two variances differ by a factor rho(H) that falls toward one.
#
# What is done, on r163's closed-form forecasts (its functions, nothing estimated again; the variance-sum rule with
# the schedule, Mv; with the date guessed, Mgv; GARCH-t's own variance sum, Gv), for H = 2, 3, 5, 10, 15, 22 and 44
# and every window of 2016 to 2024, and for one day from the stored rows.
#  A. Capital. The size of the model's VaR over GARCH-t's (ratio of means), over all windows and in windows that
#     hold a report (class A), follow one (B) or neither (C).
#  B. Where the breaches are: the share of GARCH-t's breaches that fall in class A beside class A's share of
#     windows; the same for the model.
#  C. The shortfall: the mean loss beyond the VaR per window as a share of the mean VaR, by class; and given a
#     breach, the mean excess over the VaR.
#  D. The season: breach rates by week of the calendar quarter in which the window starts, and the correlation
#     across evenings between the share of stocks whose window holds a report and the share whose VaR is breached.
#  E. The guess: how the probability pi is distributed, whether it is calibrated (the share of windows that hold a
#     report by band of pi), and what share of the loss a guessed date adds (Mgv less Mv) arises in windows where pi
#     is between 5% and 95%.
#  F. Notice. A forecast that uses the true date from L trading days before the report and the guess before that
#     (L = 5, 10, 15): the share of the known-date gain it keeps at each horizon. And what the newswire record of
#     r167 shows of when dates are announced: for each report the first story that names its date beforehand
#     (RavenPack's scheduled-event field within a day of the report), and how many trading days ahead it came.
#
# The forecast with notice is a lower bound on what notice is worth: when the report is more than L days away it
# uses the guess as it stands, and does not use the fact that no report falls in the next L days.
#
# What the code test showed (R168_TEST=1 with R163_MAXN=40: the first 40 stocks, five days only, the one-day part
# computed and not shown, nothing written; run after the predictions below were written and before they were
# committed). The script runs. For reports before 2016 a story naming the date is found for 24.25%, a median of 10
# trading days ahead (quartiles 6 and 16), which is the exploration's figure in trading days. For the 40 stocks at
# five days it printed every statistic of parts A to F: a VaR ratio of 0.99 over all windows, 1.71 in class A and
# 0.95 in class C; 30% of GARCH-t's breaches in class A against 7.6% of windows; ratios of weeks of 3.2 for GARCH-t
# and 2.9 for the model, which bears on H3 (with forty stocks the weeks are set by a few dates on which many stocks
# fall together, and the second clause of H3 may fail for that reason on all stocks too); the share of windows that
# hold a report within 3 points of the mean pi in each band; 14.7% of windows with pi between 5% and 95%, holding
# 70% of the loss the guess adds; a story naming the date for 40% of class A windows, there by the evening of the
# forecast in 96% of them; and that with five or more days of notice the forecast at five days is the known-date
# forecast by construction, so H7 says something only where the horizon is longer than the notice. Nothing in the
# predictions was changed.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-30). Known beforehand: the results note to Section 85 (class A's share
# of windows 3.1%, 4.6%, 7.7%, 15.5%, 23.2%, 34.1%, 67.7% at the seven horizons; Gv breached in class A on 17.6% to
# 3.1%; the model's fall in loss; Mgv keeps 75.8%, 81.2%, 87.1%, 93.8%, 96.5%, 98.0% and 104.8% of Mv's gain at
# 2.5%; realized over forecast variance by class); and, from reports before 2016 only, that the newswire carries a
# story naming the date beforehand for 24.5% of reports, a median of 14 calendar days ahead (quartiles 8 and 22;
# 30 days or more for one in nine of those found). Not computed in any form: a ratio of VaRs, where the breaches
# fall, a shortfall, anything by week of the quarter, the distribution of pi, a forecast with notice, or the notice
# after 2015.
#  H1. Capital is re-timed, not raised. Over all windows the model's 2.5% VaR is between 0.98 and 1.03 times
#      GARCH-t's at every horizon. In class A it is 2.1 to 2.6 times at two days, 1.30 to 1.45 at ten and 1.12 to
#      1.22 at 22; in class C it is 0.92 to 0.98 at every horizon.
#  H2. Of GARCH-t's breaches at 2.5%, 30% to 42% are in class A at five days, 40% to 55% at ten and 55% to 72% at
#      22. For the model the share is within 4 points of class A's share of windows at each of the three.
#  H3. The season. At ten days GARCH-t's breach rate in the three weeks of the quarter where it is highest is 1.6
#      to 3.0 times its rate in the three where it is lowest; for the model the ratio is under 1.6 and below
#      GARCH-t's.
#  H4. The shortfall. Given a breach of GARCH-t's VaR, the mean excess over the VaR is 1.2 to 1.9 times as large in
#      class A as in class C at ten days and 1.4 to 2.4 times at five. Per window, GARCH-t's mean loss beyond the
#      VaR in class A is at least three times the model's at five days and at least twice at ten.
#  H5. The guess is calibrated: in each band of pi (5% to 25%, 25% to 50%, 50% to 75%, 75% to 95%) the share of
#      windows that hold a report is within 10 points of the mean pi, at 5, 10 and 22 days.
#  H6. Windows with pi between 5% and 95% are 15% to 40% of windows at each of 5, 10 and 22 days, and at least 65% of
#      the loss the guess adds arises in them.
#  H7. With the date known ten trading days ahead and guessed before, the forecast keeps at least 96% of the
#      known-date gain at every horizon; with five days, at least 93%.
#  H8. The newswire, 2016-2024: a story naming the date beforehand is found for 22% to 38% of reports, a median of
#      9 to 11 trading days ahead, and 22 trading days or more ahead for under 15% of those found.
# How to read it. H1 and H2 are the economic content of the horizon result: if they hold, the standard forecast holds
# about the right capital on average and the wrong capital in the windows where the losses come. H7 with H8 answers
# (2): if dates are announced about two weeks ahead and a forecast with that notice keeps nearly all of the gain,
# the proposition's assumption costs nothing in practice, because where the date is not yet public the horizon is
# long enough for a guess; if H7 fails, the gains of Section 85 at 22 and 44 days are those of a date nobody had,
# and the paper must report the forecast with notice in their place. H5 and H6 test the statement for (3).
#
# Usage: python tools/r168_horizons_in_plain_terms.py     (needs what r163 needs, rp_news.csv and rp_map.csv of download_report_times.py, and r167reports.npz)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r163_horizon_law as H3
ROOT = H3.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r168"); os.makedirs(OUTD, exist_ok=True); UD = H3.UD; RT = os.path.join(ROOT, "data", "panels", "report_times"); AL = H3.AL; TEST = bool(os.environ.get("R168_TEST")); GRID = (5,) if TEST else H3.GRID; NW = H3.NW; pin = H3.pin; tq = H3.tq
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None; BANDS = ((0.0, 0.05), (0.05, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.95), (0.95, 1.0001))
def week_of_quarter(days):   # 1 to 14: the week of the calendar quarter in which a date falls
    d = pd.to_datetime(days, unit="D"); q0 = d.to_period("Q").start_time; return ((d - q0).days.values // 7 + 1).astype(int)
def plain(H, Rr, cls, QG, QM, dates, a):   # parts A to D for one horizon and level
    CL = (("all", np.ones(len(Rr), bool)), ("A", cls == 0), ("B", cls == 1), ("C", cls == 2)); bG = Rr <= QG; bM = Rr <= QM; o = {}
    o["A. the model's VaR over GARCH-t's, ratio of means: all windows, A, B, C"] = [R(np.abs(QM[m]).mean() / np.abs(QG[m]).mean(), 3) for _, m in CL]
    o["B. share of windows in class A, pct; share of breaches in class A, pct: GARCH-t, the model"] = [R(100 * CL[1][1].mean(), 2), R(100 * bG[CL[1][1]].sum() / bG.sum(), 2), R(100 * bM[CL[1][1]].sum() / bM.sum(), 2)]; o["B. breached, pct, all windows: GARCH-t, the model"] = [R(100 * bG.mean(), 3), R(100 * bM.mean(), 3)]
    sf = lambda Q, m: float(np.maximum(Q - Rr, 0.0)[m].mean() / np.abs(Q[m]).mean()); ex = lambda Q, b, m: float(((Q - Rr) / np.abs(Q))[m & b].mean()) if (m & b).any() else np.nan
    o["C. mean loss beyond the VaR per window, pct of the mean VaR: GARCH-t (all, A, B, C); the model"] = [[R(100 * sf(QG, m), 3) for _, m in CL], [R(100 * sf(QM, m), 3) for _, m in CL]]; o["C. given a breach, mean excess over the VaR, pct of the VaR: GARCH-t (all, A, B, C); the model"] = [[R(100 * ex(QG, bG, m), 2) for _, m in CL], [R(100 * ex(QM, bM, m), 2) for _, m in CL]]
    wk = week_of_quarter(dates); W = [w for w in range(1, 14)]; rg = np.array([bG[wk == w].mean() for w in W]); rm = np.array([bM[wk == w].mean() for w in W]); sa = np.array([(cls == 0)[wk == w].mean() for w in W]); t3 = lambda r: float(np.sort(r)[-3:].mean() / np.sort(r)[:3].mean())
    o["D. by week of the quarter (1 to 13), pct: windows in class A; GARCH-t breached; the model breached"] = [[R(100 * x, 2) for x in sa], [R(100 * x, 2) for x in rg], [R(100 * x, 2) for x in rm]]; o["D. three highest weeks over three lowest: GARCH-t, the model"] = [R(t3(rg), 2), R(t3(rm), 2)]
    g = pd.DataFrame({"d": dates, "a": (cls == 0).astype(float), "g": bG.astype(float), "m": bM.astype(float)}).groupby("d").mean(); o["D. across evenings, correlation of the share of stocks in class A with the share breached: GARCH-t, the model"] = [R(np.corrcoef(g.a, g.g)[0, 1], 3), R(np.corrcoef(g.a, g.m)[0, 1], 3)]; return o
def notices():   # for each I/B/E/S report of r167's file: the first newswire story that names its date beforehand, as a position in r116's rows
    E = np.load(os.path.join(RT, "r167reports.npz")); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); names = [int(k) for k in Z["names"]]; nid = Z["nid"].astype(np.int64); dd = Z["d"].astype(np.int64); cut = np.searchsorted(nid, np.arange(len(names) + 1)); te = Z["te"]
    e = pd.DataFrame({"permno": E["permno"], "i": E["i"], "day": E["day"], "mn": E["mn"]}); e = e[e.i < len(names)]
    def pos_of(i, day, mn):
        out = np.full(len(i), -1, dtype=np.int64)
        for k in np.unique(i):
            m = i == k; ds = dd[cut[k]:cut[k + 1]]; p = np.searchsorted(ds, day[m]); ok = (day[m] >= ds[0]) & (p < len(ds)); same = np.zeros(len(p), bool); same[ok] = ds[p[ok]] == day[m][ok]; p = p + (same & (mn[m] >= 960)); out[m] = np.where(ok & (p < len(ds)), p, -1)
        return out
    e["pos"] = pos_of(e.i.values, e.day.values.astype(np.int64), e.mn.values.astype(np.int64)); e = e[e.pos >= 0]
    rp = pd.read_csv(os.path.join(RT, "rp_news.csv"), usecols=["rp_entity_id", "timestamp_utc", "relevance", "event_start_date_utc"]); rp = rp[rp.event_start_date_utc.notna()].merge(pd.read_csv(os.path.join(RT, "rp_map.csv")), on="rp_entity_id"); loc = lambda s: pd.to_datetime(s).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    rp["nt"] = loc(rp.timestamp_utc).values.astype("datetime64[m]").astype(np.int64); rp["eday"] = loc(rp.event_start_date_utc).values.astype("datetime64[D]").astype(np.int64); c = rp[["permno", "nt", "eday"]].merge(e, on="permno"); c = c[((c.eday - c.day).abs() <= 1) & (c.nt // 1440 < c.day)].sort_values("nt").drop_duplicates(["i", "pos"])
    c["spos"] = pos_of(c.i.values, (c.nt.values // 1440).astype(np.int64), (c.nt.values % 1440).astype(np.int64)); e = e.merge(c[["i", "pos", "spos"]], on=["i", "pos"], how="left"); e["g"] = cut[e.i.values] + e.pos.values; e["te"] = te[e.g.values]; e["lead"] = np.where(e.spos >= 0, e.pos - e.spos, np.nan); return e, cut
if __name__ == "__main__":
    jobs, cut, dd, nid = H3.prep(); OUT = {"universe": "the 1,830 stocks and rows of r116; r163's closed-form forecasts; windows whose days are all in 2016-2024", "predictions_written_before_the_run": "see the script header (H1-H8)"}
    # ---- one day, from the stored rows
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); Wd = np.load(os.path.join(UD, "r127rows_wide.npz")); te = Z["te"]; y = Z["y"].astype(float)[te]; typ = Z["typ"][te]; d1 = Z["d"].astype(np.int64)[te]; mu0, sig, nu0 = (Z[k].astype(float)[te] for k in ("mu", "sig", "nu")); muM, vM, nuM = (Wd[k].astype(float)[te] for k in ("mu", "v", "nu")); del Z, Wd
    from scipy import stats
    uq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); O1 = {"horizon": 1, "windows": int(len(y))}
    for a in AL: O1["level %g%%" % (100 * a)] = plain(1, y, typ, mu0 + sig * uq(a, nu0), muM + np.sqrt(vM) * uq(a, nuM), d1, a)
    OUT["H 1"] = O1; lg("H 1: %s" % (json.dumps(O1) if not TEST else "computed, not shown in a test")); del y, typ, d1, mu0, sig, nu0, muM, vM, nuM
    E, cut116 = notices(); e9 = E[E.te]; fnd = e9.lead.notna() & (e9.lead >= 1); ld = e9.lead[fnd]
    OUT["F. the newswire, reports of 2016-2024"] = {"reports": int(len(e9)), "with a story that names the date beforehand, pct": R(100 * fnd.mean(), 2), "trading days ahead, of those found: 10th percentile, quartile, median, quartile, 90th": [R(q, 1) for q in np.quantile(ld, (0.1, 0.25, 0.5, 0.75, 0.9))], "of those found, pct with at least 5, 10, 15, 22, 44 trading days": [R(100 * (ld >= k).mean(), 1) for k in (5, 10, 15, 22, 44)]}
    e0 = E[~E.te]; f0 = e0.lead.notna() & (e0.lead >= 1); OUT["F. the newswire, reports before 2016"] = {"reports": int(len(e0)), "with a story that names the date beforehand, pct": R(100 * f0.mean(), 2), "trading days ahead, median and quartiles": [R(q, 1) for q in np.quantile(e0.lead[f0], (0.5, 0.25, 0.75))]}; lg("notice: %s" % json.dumps(OUT["F. the newswire, reports of 2016-2024"] if not TEST else OUT["F. the newswire, reports before 2016"]))
    lead_by_g = pd.Series(e9.lead.values, index=e9.g.values); lead_by_g = lead_by_g[~lead_by_g.index.duplicated()]
    for H in GRID:
        H3.T10.H = H; H3.SIM = False
        with Pool(NW) as pool: res = pool.map(H3.closed, jobs, chunksize=2)
        res = [(i, r_) for i, r_ in res if r_ is not None]; D = {k: np.concatenate([r_[k] for i, r_ in res]) for k in res[0][1]}; grow = np.concatenate([cut[i] + r_["row"] for i, r_ in res]); do = dd[grow]; Rr = D["R"].astype(float); cls = D["cls"]; ahead = D["ahead"].astype(int); pw = D["pwin"].astype(float); O = {"horizon": H, "windows": int(len(Rr))}
        # F, the newswire: of the class A windows whose report has a story, the share in which it had come by the evening of the forecast
        rep = grow + ahead; inA = cls == 0; ldw = lead_by_g.reindex(rep[inA]).values; has = np.isfinite(ldw) & (ldw >= 1); O["F. class A windows whose report's date is named in a story: pct of class A; of those, pct in which the story had come by the evening of the forecast"] = [R(100 * has.mean(), 2), R(100 * (ldw[has] >= ahead[inA][has]).mean(), 2)]
        O["E. windows by band of pi (0-5%, 5-25%, 25-50%, 50-75%, 75-95%, 95-100%): pct of windows; mean pi, pct; pct that hold a report"] = [[R(100 * ((pw >= lo) & (pw < hi)).mean(), 2) for lo, hi in BANDS], [R(100 * pw[(pw >= lo) & (pw < hi)].mean(), 2) if ((pw >= lo) & (pw < hi)).any() else None for lo, hi in BANDS], [R(100 * inA[(pw >= lo) & (pw < hi)].mean(), 2) if ((pw >= lo) & (pw < hi)).any() else None for lo, hi in BANDS]]
        mid = (pw >= 0.05) & (pw < 0.95); O["E. windows with pi between 5% and 95%, pct"] = R(100 * mid.mean(), 2)
        for li, a in enumerate(AL):
            QG, QM, QU = (D[k][:, li].astype(float) for k in ("Gv", "Mv", "Mgv")); o = plain(H, Rr, cls, QG, QM, do, a); LG, LM, LU = pin(Rr, QG, a), pin(Rr, QM, a), pin(Rr, QU, a); gain = (LG - LM).sum(); add = (LU - LM)
            o["E. loss the guess adds (Mgv less Mv), pct of Mv's gain; share of it in windows with pi between 5% and 95%, pct; by band of pi, pct of Mv's gain"] = [R(100 * add.sum() / gain, 2), R(100 * add[mid].sum() / add.sum(), 1) if add.sum() > 0 else None, [R(100 * add[(pw >= lo) & (pw < hi)].sum() / gain, 2) for lo, hi in BANDS]]
            o["F. share of the known-date gain kept, pct: date guessed; known 5, 10, 15 trading days ahead and guessed before"] = [R(100 * (LG - LU).sum() / gain, 2)] + [R(100 * (LG - pin(Rr, np.where((ahead <= L) | (H <= L), QM, QU), a)).sum() / gain, 2) for L in (5, 10, 15)]; O["level %g%%" % (100 * a)] = o
        OUT["H %d" % H] = O; lg("H %d: %s" % (H, json.dumps(O))); OUT["seconds"] = R(time.time() - t0, 0)
        if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    lg("wrote results/paper/diagnostics/r168/universe.json" if not TEST else "test ends; nothing written")
