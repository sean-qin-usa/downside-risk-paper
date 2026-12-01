# r115_overnight_and_jump_definitions.py -- TWO PUBLISHED RESULTS THAT SEEM TO CONTRADICT r114, CHECKED ON OUR DATA.
#
# r114: a quarter of a stock's worst 1% of days and more than half of its worst 0.1% are earnings reaction days. The
# prior-work check (docs/PRIOR_WORK.md, Section 7) turned up two results that read the other way.
#   (1) The high-frequency literature finds that most price jumps in individual stocks come with no news (Bajgrowicz,
#       Scaillet and Treccani 2016; Joulin et al. 2008; Ait-Sahalia, Li and Li 2024 for the trading session). Those
#       studies measure the trading session. Earnings are released before the open or after the close. If that is the
#       whole of the difference, then in our own data the scheduled tail should sit in the overnight return and not in
#       the open-to-close return.
#   (2) Kapadia and Zekhnini (2019) are reported, secondhand, to find that only 13% of daily idiosyncratic jump days
#       are earnings days, with a jump a return beyond three conditional standard deviations. The paper has not been
#       read. Two things could make their number lower than ours without any disagreement: a jump at three standard
#       deviations is shallower than our deep quantiles, and a study that flags the announcement's calendar date
#       misses every announcement made after the close, whose reaction is the next day's return. Both can be computed.
# Universe: the 478 S&P 500 firms of r106 (2005 to 2024, the larger share class of each firm), with opening and
# closing prices from the CRSP daily file (code/panels/download_sp500_open.py). Each daily return is split into the
# overnight part (previous close to open) and the trading-session part (open to close). Each part and the total are
# standardized by the firm's own volatility of that part over its last 63 ordinary days. The reaction day is the
# rule of r79 (the announcement day if before 16:00 Eastern, else the next trading day); the calendar date is the
# day of the announcement whatever its time.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: r114 on three other panels; about half of
# announcements are after the close (48% and 55% on the two panels with timed records).
#  O1. On the reaction day the overnight part carries the announcement: its variance ratio (reaction day against
#      ordinary days) is at least five times the trading-session part's, and it is at least 70% of the reaction day's
#      variance.
#  O2. Extreme overnight returns are mostly scheduled and extreme trading-session returns are mostly not. Reaction days
#      are at least 40% of the days beyond a firm's 1% quantiles of the overnight return and at least 65% beyond its
#      0.1% quantiles; of the trading-session return, at most 12% and at most 25%.
#  O3. Of the days on which the total return is beyond three standard deviations, 15% to 30% are reaction days. With
#      the calendar date in place of the reaction day the share is 45% to 65% of that.
#  O4. The share rises with the threshold: at five standard deviations it is at least 1.8 times the share at three.
# How to read it. If O2 holds, r114 and the high-frequency literature are both right and the paper should say where
# each applies. If O3 holds, a date-only definition and a three-standard-deviation threshold together give an overlap
# near the reported 13%; whether that is what the paper did has to be read in the paper.
# Usage: python tools/r115_overnight_and_jump_definitions.py     (needs data/panels/sp500/ with openclose.pkl, and data/panels/earnings_ibes_sp500/)
import os, sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r115"); os.makedirs(OUTD, exist_ok=True); START = pd.Timestamp("2005-01-03")
D = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "daily.pkl")); D = D[np.isfinite(D.ret)]; U = D[D.date >= START]; nd = U.date.nunique(); full = U.groupby("permco")["date"].nunique(); full = full.index[full == nd]
prim = D[D.permco.isin(full)].groupby(["permco", "permno"])["cap"].mean().reset_index().sort_values("cap").drop_duplicates("permco", keep="last"); O = pd.read_pickle(os.path.join(ROOT, "data", "panels", "sp500", "openclose.pkl"))
X = D[D.permno.isin(prim.permno)][["permno", "permco", "date", "ret"]].merge(O, on=["permno", "date"], how="left"); X["sess"] = np.where((X.openprc > 0) & (X.prc > 0), (X.prc / X.openprc - 1) * 100.0, np.nan); X["night"] = ((1 + X.ret / 100.0) / (1 + X.sess / 100.0) - 1) * 100.0
piv = lambda c: X.pivot(index="date", columns="permco", values=c); R = piv("ret"); dates = R.index; firms = R.columns.values; T, M0 = R.shape; PART = {"total": R.values, "overnight": piv("night").reindex(index=dates, columns=firms).values, "trading session": piv("sess").reindex(index=dates, columns=firms).values}
ED = os.path.join(ROOT, "data", "panels", "earnings_ibes_sp500"); pc = D.groupby("permco")["permno"].unique(); F0 = np.zeros((T, M0), bool); F1 = np.zeros((T, M0), bool); CD = np.zeros((T, M0), bool); late = []
for j, f in enumerate(firms):
    a = sorted(set(s for p in pc[f] if os.path.exists(os.path.join(ED, "%d.csv" % p)) for s in pd.read_csv(os.path.join(ED, "%d.csv" % p))["announcement"].astype(str))); a = pd.Series([s for s in a if len(s) >= 16])
    if not len(a): continue
    d0 = pd.DatetimeIndex(a.str[:10]); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0; p = np.searchsorted(dates.values, d0.values); inr = p < T; same = np.zeros(len(p), bool); same[inr] = dates.values[p[inr]] == d0.values[inr]
    pc_ = p[inr]; CD[pc_, j] = True; pr = p + ((hr >= 16) & same); pr = pr[pr < T]; F0[pr, j] = True; F1[pr[pr + 1 < T] + 1, j] = True; late.append(float(np.mean(hr[inr] >= 16)))   # CD: the calendar date (or the next trading day if the market was closed)
F1 = F1 & ~F0; use = np.asarray(dates >= START); ordn = ~F0 & ~F1
def stdz(V):   # each firm's part over its volatility on the last 63 ordinary days, known the day before
    Z = np.full(V.shape, np.nan)
    for j in range(V.shape[1]):
        o = np.flatnonzero(np.isfinite(V[:, j]) & ordn[:, j])
        if len(o) < 100: continue
        s2 = pd.Series(V[o, j] ** 2, index=o).rolling(63, min_periods=40).mean().reindex(np.arange(V.shape[0])).ffill().shift(1).values; Z[:, j] = V[:, j] / np.sqrt(s2)
    return Z
Zs = {k: stdz(v) for k, v in PART.items()}; keep = np.isfinite(Zs["total"][use]).all(0) & (np.isfinite(Zs["overnight"][use]).mean(0) > 0.99); OUT = {"universe": "S&P 500 members with a return on every day 2005-2024, larger share class", "predictions_written_before_run": "see the script header (O1-O4)", "firms": int(keep.sum()), "share_of_announcements_after_the_close": round(float(np.mean(late)), 3), "share_of_days_that_are_reaction_days_pct": round(100 * float(F0[use][:, keep].mean()), 2)}
f0, cd, od = F0[use][:, keep], CD[use][:, keep], ordn[use][:, keep]; yr = np.repeat(dates[use].year.values[:, None], keep.sum(), 1)
# ---- part 1: where the scheduled tail sits
P1 = {}
for k in PART:
    z = Zs[k][use][:, keep]; v = PART[k][use][:, keep]; ok = np.isfinite(z); row = {"variance_ratio_reaction_day_against_ordinary": round(float(np.nanmean(z[f0 & ok] ** 2) / np.nanmean(z[od & ok] ** 2)), 2), "share_of_extreme_days_that_are_reaction_days_pct": {}}
    for q in (0.01, 0.001):
        lo = np.nanquantile(z, q, axis=0); hi = np.nanquantile(z, 1 - q, axis=0); e = ok & ((z <= lo[None, :]) | (z >= hi[None, :])); row["share_of_extreme_days_that_are_reaction_days_pct"][str(q)] = {"both tails": round(100 * float(f0[e].mean()), 1), "losses": round(100 * float(f0[ok & (z <= lo[None, :])].mean()), 1), "gains": round(100 * float(f0[ok & (z >= hi[None, :])].mean()), 1)}
    P1[k] = row
vn, vs = PART["overnight"][use][:, keep], PART["trading session"][use][:, keep]; okb = np.isfinite(vn) & np.isfinite(vs); P1["overnight_share_of_variance_pct"] = {"reaction days": round(100 * float(np.mean(vn[f0 & okb] ** 2) / (np.mean(vn[f0 & okb] ** 2) + np.mean(vs[f0 & okb] ** 2))), 1), "ordinary days": round(100 * float(np.mean(vn[od & okb] ** 2) / (np.mean(vn[od & okb] ** 2) + np.mean(vs[od & okb] ** 2))), 1)}
OUT["part_1_overnight_and_trading_session"] = P1
# ---- part 2: jump definitions on the total return
z = Zs["total"][use][:, keep]; ok = np.isfinite(z); P2 = {}
for kth in (3, 4, 5, 6):
    j = ok & (np.abs(z) > kth); P2[str(kth)] = {"jump_days_pct_of_all_days": round(100 * float(j.sum() / ok.sum()), 3), "share_on_reaction_days_pct": round(100 * float(f0[j].mean()), 1), "share_on_announcement_calendar_dates_pct": round(100 * float(cd[j].mean()), 1), "share_on_calendar_date_or_the_next_day_pct": round(100 * float((cd | np.vstack([np.zeros((1, cd.shape[1]), bool), cd[:-1]]))[j].mean()), 1),
                                            "share_on_reaction_days_2005_2012_pct": round(100 * float(f0[j & (yr <= 2012)].mean()), 1), "share_on_reaction_days_2013_2024_pct": round(100 * float(f0[j & (yr >= 2013)].mean()), 1)}
OUT["part_2_days_beyond_k_standard_deviations"] = P2; OUT["share_of_days_that_are_announcement_calendar_dates_pct"] = round(100 * float(cd.mean()), 2)
json.dump(OUT, open(os.path.join(OUTD, "sp500.json"), "w"), indent=1); print(json.dumps(OUT, indent=0))
