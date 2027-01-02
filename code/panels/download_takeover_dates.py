# download_takeover_dates.py -- announced takeovers of the stocks of code/panels/download_crsp_universe.py, for
# tools/r180_pending_takeovers.py. From WRDS: the merger tables of SDC Platinum (tr_sdc_ma.wrds_ma_details, one row a
# deal, and tr_sdc_ma.wrds_ma_events, its dated history), CRSP's names (crsp.stocknames) and CRSP's delistings
# (crsp.dsedelist). Both of these end with CRSP's older file on 31 December 2024; for 2025 the names are those of the
# newer file (crsp.stocknames_v2) and the delistings are its mergers (crsp.stkdelists, action MER).
# Kept: deals whose target is one of the permnos and that seek control. That is the forms "Merger", "Acquisition",
#   "Acq. Maj. Int." and "Acq. Rem. Int." with more than 50% of the shares to be owned after the deal; where that share
#   is missing, the first three of these forms, which mean control by their definition. Left out by this are buybacks,
#   purchases of assets, self-tenders by exchange offer and purchases of a part interest. Announced 2004 to 2025.
# Link: the six-digit CUSIP of the target against the historical CUSIP (ncusip) of a CRSP name that was in force on the
#   announcement date. Every share class of the issuer that is among the permnos is linked. A target that SDC files
#   under a code of its own in place of a CUSIP is not found; the coverage printed below shows how many that loses.
# Which deals are public takeover announcements (column "public"; tools/r180 uses these only). The final status of a
#   deal is NOT used, because it is known only afterwards. Left out are: a buyer that is a class of claimants and not an
#   acquirer (creditors, bondholders, shareholders: plans of reorganisation and spin-offs) or the target itself; a
#   record with no buyer ("Seeking Buyer"); and a record whose history on the announcement date itself holds nothing but
#   a rumour or a search for a buyer. Where the history has no entry on that date the record is left out if the table
#   says that it began as a rumour. Column "why" gives the reason.
# Output, in data/panels/crsp_universe/ (licensed; not committed):   takeovers.pkl, one row a deal and permno
# Needs a WRDS login file (~/.pgpass) created by the account holder.   python code/panels/download_takeover_dates.py
# Printed: coverage of the stocks that CRSP delists as merged, counts by year, and a check of the link on returns alone.
import os, sys, time
import numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); out = os.path.join(ROOT, "data", "panels", "crsp_universe"); t0 = time.time()
perm = sorted(pd.read_csv(os.path.join(out, "permnos.csv"), usecols=["permno"]).permno.astype(int).unique()); plist = ",".join(map(str, perm)); scored = set(np.load(os.path.join(out, "r116rows.npz"), allow_pickle=True)["names"].astype(int).tolist())   # the 1,830 stocks that are scored
FORMS = ("Merger", "Acquisition", "Acq. Maj. Int.", "Acq. Rem. Int."); CLAIM = ("creditors", "bondholders", "shareholders", "noteholders", "note holders", "lenders"); NOBUYER = ("seeking buyer", "seeking merger partner", "seeking target")
OPEN = ("disclosed", "launched", "definitive", "agreement", "letter of intent", "grants approval", "approves", "rejects", "completed", "withdrawn", "pending", "option to acquire", "terms")   # words of a history entry that reports more than a rumour
DATES = ["dateann", "dateannorig", "dateeff", "dateuncon", "datewith"]
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]
try: db = wrds.Connection(wrds_username=user)
except Exception as e: sys.exit("the WRDS login failed (%s); nothing was written" % type(e).__name__)
sn = db.raw_sql("select permno, namedt, nameenddt, ncusip from crsp.stocknames where permno in (%s) and ncusip is not null" % plist, date_cols=["namedt", "nameenddt"]); sn["nameenddt"] = sn.nameenddt.clip(upper=pd.Timestamp("2024-12-31"))
n2 = db.raw_sql("select permno, namedt, nameenddt, cusip as ncusip from crsp.stocknames_v2 where permno in (%s) and cusip is not null and nameenddt >= '2025-01-01'" % plist, date_cols=["namedt", "nameenddt"]); n2["namedt"] = n2.namedt.clip(lower=pd.Timestamp("2025-01-01")); sn = pd.concat([sn, n2], ignore_index=True)   # the cusip of the newer file is the historical one
sn["permno"] = sn.permno.astype(int); sn["c6"] = sn.ncusip.str[:6]
dl = db.raw_sql("select permno, dlstdt, dlstcd from crsp.dsedelist where permno in (%s)" % plist, date_cols=["dlstdt"]); dl["permno"] = dl.permno.astype(int); dl["dlstcd"] = dl.dlstcd.astype(int)
g2 = db.raw_sql("select permno, delistingdt as dlstdt from crsp.stkdelists where permno in (%s) and delactiontype = 'MER' and delistingdt between '2025-01-01' and '2025-12-31'" % plist, date_cols=["dlstdt"]); g2["permno"] = g2.permno.astype(int); dl = pd.concat([dl[~dl.permno.isin(set(g2.permno))], g2.assign(dlstcd=200)], ignore_index=True)   # a stock alive at the end of 2024 has code 100 in the older file
d = db.raw_sql("select master_deal_no, %s, form, status, rumor, tender, attitude, psoughtown, pheld, master_cusip, acusip, tmanames, amanames, deal_value from tr_sdc_ma.wrds_ma_details where dateann between '2004-01-01' and '2025-12-31' and form in (%s) and substr(master_cusip, 1, 6) in (%s)" % (", ".join(DATES), ",".join("'%s'" % f for f in FORMS), ",".join("'%s'" % c for c in sorted(sn.c6.unique()))), date_cols=DATES)
d = d.drop_duplicates("master_deal_no"); own = pd.to_numeric(d.psoughtown, errors="coerce").astype(float); d = d[(own > 50) | (own.isna() & d.form.isin(FORMS[:3]))].copy()
ev = db.raw_sql("select master_deal_no, hdate, hevent from tr_sdc_ma.wrds_ma_events where master_deal_no in (%s)" % ",".join("'%s'" % x for x in d.master_deal_no), date_cols=["hdate"]); db.close()
ev = ev.merge(d[["master_deal_no", "dateann"]], on="master_deal_no"); ev = ev[ev.hdate == ev.dateann]; txt = ev.hevent.fillna("").str.lower().groupby(ev.master_deal_no).apply(" | ".join)   # the history entries dated on the announcement date, and no later one
def why(r):
    a = str(r.amanames).strip().lower(); t = txt.get(r.master_deal_no, "").strip(" |")
    if a in NOBUYER: return "no buyer named"
    if a in CLAIM: return "the buyer is a class of claimants"
    if isinstance(r.acusip, str) and r.acusip[:6] == r.master_cusip[:6]: return "the buyer is the target"
    if not t: return "no history entry on the announcement date, and the record began as a rumour" if r.rumor == "Yes" else ""
    for w in ("rumored", "rumor is discontinued"): t = t.replace(w, "#")
    return "" if "#" not in t and "search for" not in t else ("" if any(w in t.replace("search for buyer is disclosed", "").replace("search for buyer disclosed", "") for w in OPEN) else "a rumour or a search for a buyer on the announcement date")
d["why"] = [why(r) for r in d.itertuples()]; d["public"] = d.why == ""
k = d.assign(c6=d.master_cusip.str[:6]).merge(sn[["permno", "namedt", "nameenddt", "c6"]], on="c6"); inforce = (k.namedt <= k.dateann) & (k.dateann <= k.nameenddt); lost = set(k.master_deal_no) - set(k.master_deal_no[inforce]); k = k[inforce].drop_duplicates(["master_deal_no", "permno"]).drop(columns=["namedt", "nameenddt", "c6"]).sort_values(["permno", "dateann", "master_deal_no"]).reset_index(drop=True)
k["public"] = k.public.astype(bool); k.to_pickle(os.path.join(out, "takeovers.pkl")); u = k[k.public]
say = lambda s: print(s, flush=True); cnt = lambda x: ", ".join("%s %d" % (a, b) for a, b in x.items())
say("%d control deals announced 2004 to 2025 with a target CUSIP of one of %d permnos; %d of them have no CRSP name in force on the announcement date and are dropped; %d rows (deal and permno) on %d stocks kept; wrote data/panels/crsp_universe/takeovers.pkl" % (len(d), len(perm), len(lost), len(k), k.permno.nunique()))
say("public takeover announcements: %d rows on %d stocks (%d on %d of the %d scored stocks); left out: %s" % (len(u), u.permno.nunique(), int(u.permno.isin(scored).sum()), u.permno[u.permno.isin(scored)].nunique(), len(scored), cnt(k.why[~k.public].value_counts())))
say("public announcements by year: " + cnt(u.dateann.dt.year.value_counts().sort_index())); say("their final status (not used by any flag): " + cnt(u.status.value_counts())); say("their form: " + cnt(u.form.value_counts()))
bad = u[(u.dateeff < u.dateann) | (u.datewith < u.dateann)]; say("public announcements with a completion or withdrawal dated before the announcement: %d; with neither date: %d; with both: %d" % (len(bad), int((u.dateeff.isna() & u.datewith.isna()).sum()), int((u.dateeff.notna() & u.datewith.notna()).sum())))
for nm, S in (("all permnos", set(perm)), ("the scored stocks", scored)):   # coverage of CRSP's delistings by merger (codes 200 to 299; for 2025 the mergers of the newer file)
    g = dl[dl.dlstcd.between(200, 299) & dl.permno.isin(S)].drop_duplicates("permno"); m = g.merge(u[["permno", "dateann", "dateeff"]], on="permno", how="left"); m = m[m.dateann < m.dlstdt]; near = m[(m.dateeff - m.dlstdt).dt.days.abs() <= 30]; a3 = set(g.permno) - set(m.permno)
    say("coverage, %s: %d delisted by merger (a 200s code, or a merger of 2025); %d have a public announcement before the delisting (%.1f%%), %d one whose completion date is within 30 days of it; of the %d without, %d have a control deal that is not counted as public; without, by delisting year: %s" % (nm, len(g), m.permno.nunique(), 100 * m.permno.nunique() / len(g), near.permno.nunique(), len(a3), k[~k.public].permno[k.permno.isin(a3)].nunique(), cnt(g[g.permno.isin(a3)].dlstdt.dt.year.value_counts().sort_index())))
# the check of the link, on returns alone: where the largest absolute return of the 251 trading days that end on the trading day after the announcement falls
px = pd.concat([pd.read_pickle(os.path.join(out, "daily.pkl"))[["permno", "date", "ret"]], pd.read_pickle(os.path.join(out, "daily_2025.pkl")).query("date >= '2025-01-01'")]); px = px[px.permno.isin(set(u.permno)) & np.isfinite(px.ret.astype(float))].drop_duplicates(["permno", "date"]).sort_values(["permno", "date"]); P = {p: (g.date.values, np.abs(g.ret.values.astype(float))) for p, g in px.groupby("permno")}; hit = {}
for r in u.itertuples():
    if r.permno not in P: continue
    dt, ar = P[r.permno]; i = int(np.searchsorted(dt, np.datetime64(r.dateann), "right"))   # the first trading day after the announcement date
    if i < 250 or i >= len(dt) or (dt[i] - np.datetime64(r.dateann)) / np.timedelta64(1, "D") > 7: continue
    w = ar[i - 250:i + 1]; on = dt[i - 1] == np.datetime64(r.dateann); back = 250 - int(np.argmax(w)); done = pd.notna(r.dateeff) and pd.isna(r.datewith)
    for key in ("all", "completed" if done else "not completed"): hit.setdefault(key, []).append((back <= int(on), back <= 5, w[-1 - int(on):].max() / max(np.median(w), 1e-9)))
for key, v in hit.items(): v = np.array(v, float); say("link check, %s: %d announcements with 250 earlier returns; the largest absolute return falls on the announcement day or the next trading day for %.1f%% (by chance 0.8%%), in the last six days for %.1f%%; the larger of the two days' absolute returns is %.1f times the stock's median absolute return (median over deals)" % (key, len(v), 100 * v[:, 0].mean(), 100 * v[:, 1].mean(), np.median(v[:, 2])))
say("%.0fs" % (time.time() - t0))
