# download_intl_universe.py -- daily returns and earnings announcement times for a broad universe of stocks listed
# outside the United States (Compustat Global and I/B/E/S international, via WRDS), for tools/r120.
# The rule, fixed before any return was looked at (2026-12-01), parallel to code/panels/download_crsp_universe.py:
#   1. The security is the company's primary issue in Compustat Global (g_company.prirow), an ordinary share
#      (tpci '0'), listed on an exchange in the company's own country (g_security.excntry = g_company.loc), not the US.
#   2. It carries an I/B/E/S ticker in Compustat (g_security.ibtic), and I/B/E/S's own identifier for that ticker
#      agrees with the security's SEDOL (I/B/E/S stores a two-letter country prefix and the first six characters of
#      the SEDOL). Firms where the two disagree are left out.
#   3. Announcements: EPS actuals of any periodicity (quarterly, semi-annual, annual) in ibes.actu_epsint with a time
#      of day, one per announcement date (the earliest time that day). At least 12 announcement dates from 2000 to
#      2015 and at least 6 from 2016 to 2024, so that a firm that reports twice a year can qualify.
#   4. Market value on its last trading day of December 2015 of at least 100 million US dollars (price times shares,
#      converted at that month's last exchange rate in comp.g_exrt_dly).
#   5. At least 1,500 daily returns from 2005 to 2015 and at least 500 from 2016 to 2024. A daily return is the change
#      in the total-return index (prccd / ajexdi * trfd) between two consecutive days with an actual closing price
#      (prcstd 10) in the same currency, no more than 12 calendar days apart. Returns above 100% that are reversed the
#      next day (or reverse the day before), the two compounding to under 20%, are data errors and are removed (Ince
#      and Porter 2006).
#   6. At most 15% of its daily returns from 2005 to 2015 are exactly zero (stale prices).
#   7. A country is kept if at least 100 of its firms meet rules 1 to 6.
# Times. I/B/E/S time stamps are US Eastern time for every country (checked on the time-of-day distribution: UK
# announcements peak at 02:00, which is the 07:00 London regulatory news release; Japanese ones at 01:00 to 03:00,
# which is 15:00 to 17:00 in Tokyo; Australian ones at 16:00 to 19:00 of the day before the local date). Each stamp is
# converted to the exchange's local time; the file keeps the local date and hour and the local closing hour.
# Output, in data/panels/intl_universe/ (licensed; not committed):
#   daily.pkl          gvkey (int), date, ret (percent, local currency)
#   firms.pkl          gvkey, iid, ibtic, country, market value in US dollars at the end of 2015
#   announcements.pkl  gvkey, country, date_local, hour_local, close_hour, date_et, hour_et
# and, committed, the counts at each step: results/paper/diagnostics/r120/universe_selection.json
# Needs a WRDS login file (~/.pgpass) created by the account holder.   python code/panels/download_intl_universe.py
import os, json, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); out = os.path.join(ROOT, "data", "panels", "intl_universe"); os.makedirs(out, exist_ok=True); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r120"); os.makedirs(OUTD, exist_ok=True); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
TZ = {"JPN": ("Asia/Tokyo", 15.0), "GBR": ("Europe/London", 16.5), "CHN": ("Asia/Shanghai", 15.0), "KOR": ("Asia/Seoul", 15.0), "AUS": ("Australia/Sydney", 16.0), "IND": ("Asia/Kolkata", 15.5), "TWN": ("Asia/Taipei", 13.5), "FRA": ("Europe/Paris", 17.5), "DEU": ("Europe/Berlin", 17.5), "MYS": ("Asia/Kuala_Lumpur", 17.0),
      "HKG": ("Asia/Hong_Kong", 16.0), "THA": ("Asia/Bangkok", 16.5), "SGP": ("Asia/Singapore", 17.0), "SWE": ("Europe/Stockholm", 17.5), "ZAF": ("Africa/Johannesburg", 17.0), "ITA": ("Europe/Rome", 17.5), "POL": ("Europe/Warsaw", 17.0), "NOR": ("Europe/Oslo", 16.33), "IDN": ("Asia/Jakarta", 16.0), "GRC": ("Europe/Athens", 17.17),
      "TUR": ("Europe/Istanbul", 18.0), "CHE": ("Europe/Zurich", 17.5), "NLD": ("Europe/Amsterdam", 17.5), "DNK": ("Europe/Copenhagen", 17.0), "ESP": ("Europe/Madrid", 17.5), "BEL": ("Europe/Brussels", 17.5), "FIN": ("Europe/Helsinki", 18.5), "NZL": ("Pacific/Auckland", 16.75), "ISR": ("Asia/Jerusalem", 17.4), "BRA": ("America/Sao_Paulo", 17.0),
      "MEX": ("America/Mexico_City", 15.0), "PHL": ("Asia/Manila", 15.5), "PAK": ("Asia/Karachi", 15.5), "VNM": ("Asia/Ho_Chi_Minh", 15.0), "LKA": ("Asia/Colombo", 14.5), "AUT": ("Europe/Vienna", 17.5), "RUS": ("Europe/Moscow", 18.75), "CHL": ("America/Santiago", 16.0), "PRT": ("Europe/Lisbon", 16.5), "IRL": ("Europe/Dublin", 16.5), "SAU": ("Asia/Riyadh", 15.0)}
CLOSE_CHANGES = {"KOR": [("2016-08-01", 15.5)], "JPN": [("2024-11-05", 15.5)]}   # the regular close by country; the two changes of half an hour that fall in the sample
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user); STEP = {}
inl = lambda xs: "','".join(sorted(set(xs)))
# rules 1 and 2
C = db.raw_sql("select s.gvkey, s.iid, s.ibtic, s.sedol, s.excntry as country from comp.g_security s join comp.g_company c on s.gvkey = c.gvkey and s.iid = c.prirow where s.ibtic is not null and s.tpci = '0' and s.excntry = c.loc and s.excntry <> 'USA'"); STEP["1 primary ordinary share on a home exchange, with an I/B/E/S ticker"] = int(len(C))
I = db.raw_sql("select distinct ticker, cusip from ibes.idsum where usfirm = 0 and cusip is not null"); I["s6"] = I.cusip.str[2:8]; C["s6"] = C.sedol.fillna("").str[:6]; ok = C.merge(I, left_on=["ibtic", "s6"], right_on=["ticker", "s6"])[["gvkey"]].drop_duplicates(); known = C.ibtic.isin(I.ticker)
STEP["2 share of those with an I/B/E/S identifier record whose SEDOL agrees"] = round(float(C.gvkey[known].isin(ok.gvkey).mean()), 4); C = C[C.gvkey.isin(ok.gvkey)].drop_duplicates("ibtic").drop_duplicates("gvkey"); STEP["2 link verified by SEDOL"] = int(len(C)); lg("candidates %s" % STEP)
# rule 3
A = db.raw_sql("select ticker, anndats, min(anntims) as anntims from ibes.actu_epsint where measure = 'EPS' and anndats between '2000-01-01' and '2024-12-31' and anntims <> '00:00:00' group by ticker, anndats", date_cols=["anndats"]); A = A[A.ticker.isin(C.ibtic)]
n = A.groupby("ticker")["anndats"].agg(npre=lambda s: int((s < "2016-01-01").sum()), npost=lambda s: int((s >= "2016-01-01").sum())); keep = n.index[(n.npre >= 12) & (n.npost >= 6)]; C = C[C.ibtic.isin(keep)]; STEP["3 at least 12 timed announcement dates before 2016 and 6 after"] = int(len(C)); lg("after the announcement rule: %d" % len(C))
# rule 4
gl = sorted(C.gvkey.unique()); CH = [gl[i:i + 1500] for i in range(0, len(gl), 1500)]
M = pd.concat([db.raw_sql("select distinct on (gvkey, iid) gvkey, iid, datadate, prccd, cshoc, curcdd from comp.g_secd where datadate between '2015-12-01' and '2015-12-31' and prcstd = 10 and prccd > 0 and cshoc > 0 and gvkey in ('%s') order by gvkey, iid, datadate desc" % inl(c)) for c in CH], ignore_index=True)
X = db.raw_sql("select distinct on (tocurd) tocurd, exratd from comp.g_exrt_dly where datadate between '2015-12-01' and '2015-12-31' and fromcurd = 'GBP' order by tocurd, datadate desc").set_index("tocurd")["exratd"].astype(float)
M = M.merge(C[["gvkey", "iid"]], on=["gvkey", "iid"]); M["cap_usd"] = M.prccd.astype(float) * M.cshoc.astype(float) / M.curcdd.map(X) * float(X["USD"]); C = C.merge(M[["gvkey", "cap_usd"]], on="gvkey"); C = C[C.cap_usd >= 100e6]; STEP["4 market value of at least 100 million US dollars at the end of 2015"] = int(len(C)); lg("after the size rule: %d" % len(C))
# rule 5: the daily file, year by year, primary issues only
gl = sorted(C.gvkey.unique()); CH = [gl[i:i + 1500] for i in range(0, len(gl), 1500)]; parts = []; key = C[["gvkey", "iid"]]
for yr in range(2004, 2025):
    q = pd.concat([db.raw_sql("select gvkey, iid, datadate, prccd, ajexdi, trfd, curcdd from comp.g_secd where datadate between '%d-%s' and '%d-12-31' and prcstd = 10 and prccd > 0 and gvkey in ('%s')" % (yr, "12-01" if yr == 2004 else "01-01", yr, inl(c)), date_cols=["datadate"]) for c in CH], ignore_index=True).merge(key, on=["gvkey", "iid"])
    for c in ("prccd", "ajexdi", "trfd"): q[c] = q[c].astype(float)
    q["gvkey"] = q.gvkey.astype(np.int32); q["curcdd"] = q.curcdd.astype("category"); parts.append(q.drop(columns="iid")); lg("%d: %d rows" % (yr, len(q)))
db.close(); D = pd.concat(parts, ignore_index=True).sort_values(["gvkey", "datadate"]).reset_index(drop=True); del parts; D["curcdd"] = D.curcdd.astype(str); g = D.groupby("gvkey", sort=False); D["trfd"] = g["trfd"].ffill(); D["trfd"] = D.groupby("gvkey", sort=False)["trfd"].bfill().fillna(1.0); D["ajexdi"] = D.ajexdi.where(D.ajexdi > 0).fillna(1.0)
D["ix"] = D.prccd / D.ajexdi * D.trfd; g = D.groupby("gvkey", sort=False); r = D.ix / g["ix"].shift(1) - 1.0; gap = (D.datadate - g["datadate"].shift(1)).dt.days; r[(gap > 12) | (D.curcdd != g["curcdd"].shift(1))] = np.nan; D["r"] = r
g = D.groupby("gvkey", sort=False); rp, rn = g["r"].shift(1), g["r"].shift(-1); bad = ((D.r > 1.0) | (rp > 1.0)) & ((1 + D.r) * (1 + rp) - 1 < 0.2) | ((D.r > 1.0) | (rn > 1.0)) & ((1 + D.r) * (1 + rn) - 1 < 0.2); STEP["returns removed as reversed data errors"] = int(bad.sum()); D.loc[bad, "r"] = np.nan
D = D[np.isfinite(D.r) & (D.datadate >= "2005-01-01")][["gvkey", "datadate", "r"]]; pre = D.datadate < "2016-01-01"; cnt = pd.DataFrame({"npre": pre.groupby(D.gvkey).sum(), "npost": (~pre).groupby(D.gvkey).sum(), "zero": (D.r[pre] == 0).groupby(D.gvkey[pre]).mean()}).reindex(C.gvkey.astype(int).values)
k5 = ((cnt.npre >= 1500) & (cnt.npost >= 500)).values; C5 = C[k5]; STEP["5 at least 1,500 daily returns in 2005-2015 and 500 in 2016-2024"] = int(len(C5)); k6 = (cnt.zero.values <= 0.15); C6 = C[k5 & k6]; STEP["6 at most 15% zero returns before 2016"] = int(len(C6))
by = C6.country.value_counts(); STEP["firms by country after rules 1 to 6"] = {k: int(v) for k, v in by.items()}; kept = [c for c in by.index if by[c] >= 100 and c in TZ]; STEP["countries with 100 firms but no time-zone entry"] = [c for c in by.index if by[c] >= 100 and c not in TZ]; C7 = C6[C6.country.isin(kept)]; STEP["7 firms in countries with at least 100"] = int(len(C7)); STEP["countries kept"] = {c: int(by[c]) for c in kept}; lg("selection %s" % STEP)
C7 = C7.assign(g=C7.gvkey.astype(int)); D = D[D.gvkey.isin(C7.g)]; D = pd.DataFrame({"gvkey": D.gvkey.astype(int).values, "date": D.datadate.values, "ret": (100.0 * D.r).astype(np.float32).values}); D.to_pickle(os.path.join(out, "daily.pkl"))
C7[["g", "iid", "ibtic", "country", "cap_usd"]].rename(columns={"g": "gvkey"}).to_pickle(os.path.join(out, "firms.pkl")); A = A.merge(C7[["ibtic", "g", "country"]], left_on="ticker", right_on="ibtic"); tt = pd.to_datetime(A.anndats.dt.strftime("%Y-%m-%d") + " " + A.anntims.astype(str).str[:8]); rows = []
for c, ix in A.groupby("country").groups.items():
    loc = tt[ix].dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(TZ[c][0]).dt.tz_localize(None); cl = pd.Series(TZ[c][1], index=ix)
    for d_, h_ in CLOSE_CHANGES.get(c, []): cl[loc >= d_] = h_
    rows.append(pd.DataFrame({"gvkey": A.g[ix].values, "country": c, "date_local": loc.dt.normalize().values, "hour_local": (loc.dt.hour + loc.dt.minute / 60.0).values, "close_hour": cl.values, "date_et": A.anndats[ix].values, "hour_et": (tt[ix].dt.hour + tt[ix].dt.minute / 60.0).values}))
AN = pd.concat(rows, ignore_index=True).dropna(subset=["date_local"]).sort_values(["gvkey", "date_local"]).reset_index(drop=True); AN.to_pickle(os.path.join(out, "announcements.pkl"))
STEP["announcements kept"] = int(len(AN)); STEP["share of announcements after the local close, by country"] = {c: round(float((g_.hour_local >= g_.close_hour).mean()), 3) for c, g_ in AN.groupby("country")}; STEP["share of announcements before 09:00 local, by country"] = {c: round(float((g_.hour_local < 9).mean()), 3) for c, g_ in AN.groupby("country")}
STEP["median announcement dates per firm and year, 2016-2024, by country"] = {c: round(float(g_[g_.date_local >= "2016-01-01"].groupby("gvkey").size().median() / 9.0), 2) for c, g_ in AN.groupby("country")}; STEP["daily rows"] = int(len(D)); STEP["rule"] = "see the header of code/panels/download_intl_universe.py"
json.dump(STEP, open(os.path.join(OUTD, "universe_selection.json"), "w"), indent=1); lg("%d firms, %d rows, %s to %s; wrote data/panels/intl_universe/ and the selection counts" % (D.gvkey.nunique(), len(D), D.date.min().date(), D.date.max().date()))
