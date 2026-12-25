# r156: what the per-stock calendar test can and cannot detect.
#
# The first core finding is shown stock by stock with a calendar test: a Wald test of the coefficients on the
# reaction-day and day-after indicators in a regression of the breach indicator on a constant and the two. It
# rejects GARCH-t for 88% of the 1,830 stocks and the model for 12% (10.5% with simulated critical values, where
# 5% is expected by chance). The median stock has 36 reaction days in the test period, so a fair question is what
# that test can see: how large a failure on reaction days it detects, and what a rejection share of 10% says
# about the model. r124 simulated the test's size on each stock's own calendar. This script simulates its power
# on the same calendars. For each stock, 400 breach series are drawn with independent breaches whose probability
# is p_o on ordinary days, p_0 on reaction days and p_1 on days after, and the share of series the test rejects
# at the 5% level is recorded, with the asymptotic critical value and with the stock's simulated one (the 95%
# point of the statistic in 400 series drawn at the nominal level on its calendar, as in r124). Alternatives:
#   (a) reaction days at 2, 3, 4 and 6 times the nominal level, the other days at the nominal level;
#   (b) every stock at the pooled realized rates of a forecast, for GARCH-t, the firm-only case and the model
#       (the three rates by type of day in 2016 to 2024, computed here from the stored forecasts). The share
#       this gives is what the test would reject if every stock had the same three breach probabilities; the gap
#       to the share it does reject is variation across stocks and over time that the pooled rates do not show.
#
# Known when this was written (2026-12-25): the test's size at the asymptotic critical value is 6.0% at 2.5% and
# 8.7% at 1% (r124). Realized shares rejected with simulated critical values: GARCH-t 87% and 85%, the firm-only
# case 14% and 13%, the model 10.5% and 9.1%. Pooled breach rates on reaction days: GARCH-t 22.27% and 17.03%, the
# firm-only case 3.67% and 1.66%, the model 2.54% and 1.00%; on days after the model is breached on 3.46% and
# 1.53%. Under the proportional case of the model the predicted share for GARCH-t was 99% against 88% realized.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (shares with simulated critical values unless said otherwise):
#  G1. The test has little power against a moderate failure. With reaction days breached at twice the nominal
#      level it rejects for under 20% of series at 2.5% and under 15% at 1%; at four times, for 35% to 65% at 2.5%
#      and for 20% to 50% at 1%.
#  G2. With every stock at GARCH-t's pooled rates it rejects for 88% to 98% at 2.5% and for 85% to 97% at 1%.
#  G3. With every stock at the model's pooled rates it rejects for 5% to 8% at both levels, below the 10.5% and
#      9.1% it does reject: part of the model's rejections is variation across stocks that the pooled rates hide,
#      and the excess of the day after (3.46%) alone moves the share by under 2 points.
#  G4. With every stock at the firm-only case's pooled rates it rejects for 6% to 11% at 2.5%, below the 14% it
#      does reject.
# What the outcome will mean. If G1 holds, the paper should say that the per-stock test separates GARCH-t from
# the model but cannot certify the model stock by stock, and that the evidence for calibration is the pooled
# breach rate with its season interval (r149), not the 12%. If the test has power above 50% at twice the nominal
# level, the 12% is stronger evidence than the paper claims and it can say so.
# Code test before the run: R156_MAXN=30 (30 stocks) checks that with every probability at the nominal level the
# rejection share at the simulated critical value is near 5%; no number from it is a result. It passed (5.3% and
# 4.9% on 30 stocks, 2026-12-25); it prints nothing else.
# Usage: python tools/r156_calendar_test_power.py     (needs r116rows.npz, r122rows.npz, r127rows_wide.npz)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r156"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); NS = 400; MAXN = int(os.environ.get("R156_MAXN", "0")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); CA = float(stats.chi2.ppf(0.95, 2))
def sim_one(job):
    key, r0, r1, ALT, seed = job; n = len(r0); X = np.column_stack([np.ones(n), r0, r1]); rng = np.random.default_rng(seed); out = {}
    for a in AL:
        dt = T.three((rng.random((NS, n)) < a).astype(np.float64), X, a)[2]; cv = float(np.nanquantile(dt, 0.95)); row = {}
        for lab, (po, p0, p1) in ALT[a].items():
            pv = np.where(r0 > 0, p0, np.where(r1 > 0, p1, po)); d = T.three((rng.random((NS, n)) < pv[None, :]).astype(np.float64), X, a)[2]; fin = np.isfinite(d); row[lab] = (float(np.mean(fin & (d > CA))), float(np.mean(fin & (d > cv))))
        out[a] = row
    return key, out
if __name__ == "__main__":
    nid, dd, typ, te, y = T.load(); A = np.load(os.path.join(UD, "r116rows.npz")); B = np.load(os.path.join(UD, "r122rows.npz")); W = np.load(os.path.join(UD, "r127rows_wide.npz")); r0 = typ == 0; r1 = typ == 1; o = typ == 2
    F = {"GARCH-t": (A["mu"].astype(float), A["sig"].astype(float), A["nu"].astype(float)), "the firm-only case": (B["mu"].astype(float), np.sqrt(B["v"].astype(float)), B["nu"].astype(float)), "the model": (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float))}
    ALT = {}; POOL = {}
    for a in AL:
        alt = {"nominal on every day (size)": (a, a, a)}
        for k in (2, 3, 4, 6): alt["reaction days at %d times the nominal level" % k] = (a, k * a, a)
        for name, (c, s, n_) in F.items():
            h = y <= c + s * M.tq(a, n_); rates = tuple(float(h[te & m].mean()) for m in (o, r0, r1)); alt["every stock at the pooled rates of " + name] = rates; POOL["%s, %s%%" % (name, 100 * a)] = {"ordinary days": round(100 * rates[0], 2), "reaction days": round(100 * rates[1], 2), "day after": round(100 * rates[2], 2)}
        mo, m0, m1 = alt["every stock at the pooled rates of the model"]; alt["the model's pooled rates but the day after at the ordinary-day rate"] = (mo, m0, mo); ALT[a] = alt
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = []
    for i, (s, e) in enumerate(zip(st, en)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8 and (not MAXN or i < MAXN): jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), ALT, 7000 + i))
    lg("%d stocks, %d simulated series each per alternative; pooled rates %s" % (len(jobs), NS, json.dumps(POOL)))
    with Pool(int(os.environ.get("R156_WORKERS", "8"))) as pool: res = dict(pool.map(sim_one, jobs, chunksize=8))
    OUT = {"universe": "the calendars of the 1,830 stocks of r116 in 2016-2024; independent breaches with the stated probabilities by type of day; 400 series per stock and alternative; rejection at the 5% level", "predictions_written_before_run": "see the script header (G1-G4)", "stocks": len(jobs), "pooled realized breach rates used, percent": POOL}
    for a in AL: OUT[str(a)] = {lab: {"probabilities (ordinary, reaction, day after), percent": [round(100 * p, 2) for p in ALT[a][lab]], "share rejected, asymptotic critical value": round(100 * float(np.mean([res[k][a][lab][0] for k in res])), 1), "share rejected, simulated critical value": round(100 * float(np.mean([res[k][a][lab][1] for k in res])), 1)} for lab in ALT[a]}
    if MAXN: lg("code test: share rejected at the simulated critical value with every day at the nominal level: %s" % [OUT[str(a)]["nominal on every day (size)"]["share rejected, simulated critical value"] for a in AL])
    else: lg(json.dumps(OUT)); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
