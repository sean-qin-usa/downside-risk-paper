# download_report_times.py -- three records of when a quarterly report came out that do not come from I/B/E/S (WRDS).
#   python code/panels/download_report_times.py <first year> <last year>
# For the permnos of data/panels/crsp_universe/permnos.csv:
#   sec8k.csv     every 8-K with Item 2.02 (Results of Operations and Financial Condition): the date and time EDGAR accepted
#                 it (Eastern). Source wrdssec_all.items8k; firm link CRSP permno -> gvkey (crsp.ccmxpf_lnkhist) ->
#                 CIK (comp.company), and permno -> CUSIP (crsp.stocknames) -> CIK (wrdssec.wciklink_cusip).
#   rp_news.csv   Dow Jones newswire and press-release stories about the firm's earnings or revenue, to the millisecond
#                 (UTC), from RavenPack's Dow Jones edition (rpna.rpa_djpr_equities_<year>); relevance of at least 90;
#                 news flashes and press releases, and any story that names the date of a coming report or call
#                 (event_start_date_utc). Firm link permno -> CUSIP -> rp_entity_id (the CUSIPs and ISINs of ravenpack_common.wrds_rpa_all_mappings and rpa_entity_mappings).
#   rdq.csv       Compustat's report date of quarterly earnings (comp.fundq.rdq), a date without a time.
# Output: data/panels/report_times/. Licensed records; not committed. Nothing is compared here.
import os, sys, time, numpy as np, pandas as pd, wrds
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); OUT = os.path.join(ROOT, "data", "panels", "report_times"); os.makedirs(OUT, exist_ok=True); y0, y1 = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
perm = sorted(set(int(p) for f in ("permnos.csv", "permnos_leavers.csv") if os.path.exists(os.path.join(ROOT, "data", "panels", "crsp_universe", f)) for p in pd.read_csv(os.path.join(ROOT, "data", "panels", "crsp_universe", f)).iloc[:, 0])); pl = ",".join(str(p) for p in perm)
user = [l.strip().split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]; db = wrds.Connection(wrds_username=user)
sn = db.raw_sql("select permno, ncusip, cusip, namedt, nameenddt from crsp.stocknames where permno in (%s)" % pl, date_cols=["namedt", "nameenddt"]); cus = pd.concat([sn[["permno", "ncusip"]].rename(columns={"ncusip": "c8"}), sn[["permno", "cusip"]].rename(columns={"cusip": "c8"})]).dropna().drop_duplicates(); lg("%d permnos, %d CUSIPs" % (len(perm), len(cus)))
# --- Compustat report dates and the CIK
lk = db.raw_sql("select gvkey, lpermno as permno, linkdt, linkenddt from crsp.ccmxpf_lnkhist where lpermno in (%s) and linktype in ('LU','LC') and linkprim in ('P','C')" % pl, date_cols=["linkdt", "linkenddt"]); lk["linkenddt"] = lk.linkenddt.fillna(pd.Timestamp("2100-01-01")); gv = "','".join(sorted(lk.gvkey.unique()))
q = db.raw_sql("select gvkey, datadate, fyearq, fqtr, rdq from comp.fundq where indfmt='INDL' and datafmt='STD' and consol='C' and popsrc='D' and rdq is not null and gvkey in ('%s') and rdq between '%d-01-01' and '%d-12-31'" % (gv, y0, y1), date_cols=["datadate", "rdq"]); q = q.merge(lk, on="gvkey"); q = q[(q.rdq >= q.linkdt) & (q.rdq <= q.linkenddt)][["permno", "datadate", "rdq"]].drop_duplicates().sort_values(["permno", "rdq"]); q.to_csv(os.path.join(OUT, "rdq.csv"), index=False); lg("rdq: %d rows, %d permnos" % (len(q), q.permno.nunique()))
ck1 = db.raw_sql("select gvkey, cik from comp.company where cik is not null and gvkey in ('%s')" % gv).merge(lk[["gvkey", "permno"]].drop_duplicates(), on="gvkey")[["permno", "cik"]]
ck2 = db.raw_sql("select cik, cusip from wrdssec.wciklink_cusip where cusip in ('%s')" % "','".join(sorted(cus.c8.unique()))).rename(columns={"cusip": "c8"}).merge(cus, on="c8")[["permno", "cik"]]
ck = pd.concat([ck1, ck2]); ck["cik"] = ck.cik.astype(str).str.zfill(10); ck = ck.drop_duplicates(); lg("CIK: %d pairs, %d permnos" % (len(ck), ck.permno.nunique()))
# --- 8-K, Item 2.02
k = db.raw_sql("select cik, accession, fdate, secadate, secatime from wrdssec_all.items8k where nitem = '2.02' and cik in ('%s') and fdate between '%d-01-01' and '%d-12-31'" % ("','".join(sorted(ck.cik.unique())), y0, y1)); k["cik"] = k.cik.astype(str).str.zfill(10); k = k.drop_duplicates("accession").merge(ck, on="cik")[["permno", "accession", "fdate", "secadate", "secatime"]].drop_duplicates(["permno", "accession"]).sort_values(["permno", "secadate", "secatime"]); k.to_csv(os.path.join(OUT, "sec8k.csv"), index=False); lg("8-K item 2.02: %d filings, %d permnos" % (len(k), k.permno.nunique()))
# --- RavenPack, Dow Jones edition
m1 = db.raw_sql("select rp_entity_id, cusip, isin from ravenpack_common.wrds_rpa_all_mappings where entity_type = 'COMP' and (cusip is not null or isin like 'US%%')"); m2 = db.raw_sql("select rp_entity_id, data_type, data_value from ravenpack_common.rpa_entity_mappings where entity_type = 'COMP' and data_type in ('CUSIP','ISIN')")
mp = pd.concat([pd.DataFrame({"rp_entity_id": m1.rp_entity_id, "c8": m1.cusip.str[:8]}), pd.DataFrame({"rp_entity_id": m1.rp_entity_id, "c8": m1["isin"].str[2:10]}), pd.DataFrame({"rp_entity_id": m2.rp_entity_id, "c8": np.where(m2.data_type == "ISIN", m2.data_value.str[2:10], m2.data_value.str[:8])})]).dropna().drop_duplicates().merge(cus, on="c8")[["permno", "rp_entity_id"]].drop_duplicates(); mp.to_csv(os.path.join(OUT, "rp_map.csv"), index=False); ids = "','".join(sorted(mp.rp_entity_id.unique())); lg("RavenPack: %d entities, %d permnos" % (mp.rp_entity_id.nunique(), mp.permno.nunique()))
first = True
for yr in range(y0, y1 + 1):
    try:
        x = db.raw_sql("select rp_entity_id, timestamp_utc, \"group\" as grp, category, news_type, relevance, event_similarity_days, reporting_period, event_start_date_utc, rp_source_id from rpna.rpa_djpr_equities_%d where rp_entity_id in ('%s') and relevance >= 90 and ((\"group\" in ('earnings','revenues') and news_type in ('PRESS-RELEASE','NEWS-FLASH','HOT-NEWS-FLASH')) or (event_start_date_utc is not null and \"group\" in ('earnings','revenues','investor-relations')))" % (yr, ids))
    except Exception as e:
        lg("%d: failed, %s" % (yr, str(e)[:120])); continue
    x.to_csv(os.path.join(OUT, "rp_news.csv"), index=False, mode="w" if first else "a", header=first); first = False; lg("%d: %d stories" % (yr, len(x)))
db.close(); lg("done")
