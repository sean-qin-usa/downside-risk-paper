# r141: the day-after form on the daily clocks built from five-minute prices.
#
# The model's variance on the day after a reaction day is kappa_1 h_t. Sections 51, 52 and 54 of the results note
# found that kappa' h_t + c J_{t-1}, a share of the announcement variance of the day before, is the better form on
# daily data (kappa' 1.44, c 0.044; breach rate on days after 3.46% -> 2.80%), and it stayed an extension. It has
# not been tried where the daily clock is built from intraday prices (r135: the 1,413 stocks with five-minute
# realized variance). There the question is a different one, because a realized measure has seen how large the
# reaction day's move was, and a GARCH clock from which scheduled days are left out has not.
# Three daily clocks, each with the announcement clock re-estimated on it before 2016 as in r135 (forms D and C,
# "as the models are", no level correction): the model's GARCH clock on this sample, the Realized GARCH clock and the
# HAR clock. On each, kappa' and c are fitted by likelihood on the days after before 2016 with the daily clock held
# as it is (the first pass of r134), and the two forms are scored on the days after of 2016 to 2024.
#
# Written on 2026-12-23 with every result to r140 known. Known from r135 on these stocks: kappa_1 is 1.85 on the
# GARCH clock, 1.69 on both intraday clocks; with kappa_1 the 2.5% VaR is breached on 3.45% of days after on the
# GARCH clock and on 2.85% on each intraday clock, and the mean squared standardized surprise on scored days after
# is 1.21, 1.09 and 1.08. No run of this script preceded these lines. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  E1. GARCH clock on this sample: kappa' between 1.30 and 1.55 and c between 0.03 and 0.06; the breach rate on days
#      after falls from 3.45% to between 2.6% and 3.0%; the loss over all days falls by 0.04 to 0.10 points of
#      GARCH-t's loss at 2.5% (Diebold-Mariano above 5).
#  E2. Realized GARCH and HAR clocks: c is positive and smaller, between 0.005 and 0.035, and kappa' is between 1.35
#      and 1.65; the gain in log-likelihood over kappa_1 alone is positive and less than a third of the GARCH clock's;
#      the breach rate on days after falls by less than 0.35 points and stays between 2.5% and 2.9%; the loss over
#      all days falls by 0 to 0.03 points (under 4).
#  E3. With the day-after form on both, the lead of the Realized GARCH clock over the GARCH clock in loss on days
#      after is less than half of what it is with kappa_1 on both.
# How to read it. If E2 and E3 hold, most of the day-after excess under a GARCH clock is what a realized measure
# already carries from the reaction day into the next, the share of J_{t-1} is the daily-data substitute for it,
# and the paper says so in a sentence where it describes the extension. If the form helps the intraday clocks as
# much as the GARCH clock, the excess is not about what the clock has seen and the extension applies to both.
# Usage: python tools/r141_day_after_on_intraday_clocks.py
#        (needs r118rows_rv5.npz, r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r134_day_after_confirmed as D4
ROOT = M.ROOT; OUTD = os.environ.get("R141_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r141"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if __name__ == "__main__":
    Zr = np.load(os.path.join(UD, "r118rows_rv5.npz")); A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); P118 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r118", "rv5.json")))["parameters_pre_2016"]
    P7 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; p7 = (P7["theta"], P7["phi"], P7["rho"], P7["gamma"], P7["lambda"])
    u = Zr["use"].copy(); u &= np.isin(Zr["permno"], np.unique(Zr["permno"])[:int(os.environ.get("R141_MAXN", "1000000"))]); perm, dd, typ, te = Zr["permno"][u], Zr["d"][u], Zr["typ"][u], Zr["te"][u]; y = Zr["y"][u].astype(float); col = lambda p_, k: Zr[p_ + k][u].astype(float)
    key = A["names"][A["nid"]].astype(np.int64) * 100000 + A["d"]; od = np.argsort(key, kind="stable"); k_ = perm.astype(np.int64) * 100000 + dd; j = od[np.minimum(np.searchsorted(key[od], k_), len(od) - 1)]; assert np.array_equal(key[j], k_) and np.allclose(A["y"][j], y, atol=1e-3) and np.array_equal(A["typ"][j], typ)
    sig, mu0, nu0 = (A[c][j].astype(float) for c in ("sig", "mu", "nu")); mu7, nu7, h7 = (W[c][j].astype(float) for c in ("mu", "nu", "h")); nid = np.unique(perm, return_inverse=True)[1]; N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; dm = T.dmf(dd); allm = np.ones(len(y), bool)
    LIB = C7._lib(); Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); i1, i0 = D4.after_rows(nid, typ); lg("%d stocks, %d rows, %d days after before 2016 and %d in 2016-2024" % (N, len(y), (r1 & pre).sum(), (r1 & te).sum()))
    CLK = {"the model's GARCH clock on this sample": (mu7, h7, nu7)}
    for nm in ("Realized GARCH", "HAR"):
        c0, c1 = P118[nm]["multipliers_two_clocks"]; k2 = nm + ", two clocks"; s = col("sd__", k2); CLK[nm + " clock"] = (col("cen__", k2), np.where(r0, s / c0, np.where(r1, s / c1, s)) ** 2, col("nu__", k2))
    OUT = {"universe": "the 1,413 stocks of r135 (five-minute realized variance), estimated before 2016, scored 2016-2024; daily clocks as the models are", "predictions_written_before_run": "see the script header (E1-E3)", "names": N, "days after 2016-2024": int((r1 & te).sum())}; F = {}; PAR = {}
    for tag, (cen, h, nu) in CLK.items():
        clk = Clock(h, cen, nu); k1 = clk.kappa1(); p, _ = clk.fit(True, True, p7[:3]); J, _, _ = clk.rows(p); k1b, ka, ca, J0, ll = D4.fit_after(y, cen, h, nu, J, typ, pre, i1, i0)
        F[tag] = (cen, nu, np.where(r0, h + J, np.where(r1, k1 * h, h)), np.where(r0, h + J, np.where(r1, ka * h + ca * J0, h)))
        PAR[tag] = {"kappa_1": R(k1), "kappa_1 refitted by likelihood on days after": R(k1b), "kappa'": R(ka), "c": R(ca, 4), "log-likelihood on days after before 2016, over kappa_1 alone": ll, "mean squared standardized surprise on days after, before 2016 / 2016-2024": {lab: [R(((y - cen) ** 2 / F[tag][q])[pre & r1].mean()), R(((y - cen) ** 2 / F[tag][q])[te & r1].mean())] for lab, q in (("kappa_1", 2), ("day-after form", 3))}}; lg("%s: %s" % (tag, json.dumps(PAR[tag])))
    OUT["numbers"] = PAR
    for a in AL:
        LG = M.pin(y, mu0 + sig * M.tq(a, nu0), a); tot = LG[te].sum(); row = {}; LL = {}
        for tag, (cen, nu, v1, v2) in F.items():
            q1, q2 = cen + np.sqrt(v1) * M.tq(a, nu), cen + np.sqrt(v2) * M.tq(a, nu); L1, L2 = M.pin(y, q1, a), M.pin(y, q2, a); LL[tag] = (L1, L2)
            row[tag] = {"breach on days after, pct, kappa_1 / day-after form": [R(100 * (y <= q1)[te & r1].mean(), 2), R(100 * (y <= q2)[te & r1].mean(), 2)], "gain over GARCH-t, all days, pct, kappa_1 / day-after form": [R(100 * (LG - L1)[te].sum() / tot, 2), R(100 * (LG - L2)[te].sum() / tot, 2)],
                        "the day-after form against kappa_1": {"points of GARCH-t's loss, all days": R(100 * (L1 - L2)[te].sum() / tot, 3), "DM, all days": dm(L1 - L2, te), "percent of the loss on days after": R(100 * (L1 - L2)[te & r1].sum() / L1[te & r1].sum(), 2), "DM, days after": dm(L1 - L2, te & r1)}}
        g, rg = "the model's GARCH clock on this sample", "Realized GARCH clock"
        row["Realized GARCH clock against the GARCH clock on days after, pct of the GARCH clock's loss there (DM)"] = {lab: [R(100 * (LL[g][q] - LL[rg][q])[te & r1].sum() / LL[g][q][te & r1].sum(), 2), dm(LL[g][q] - LL[rg][q], te & r1)] for lab, q in (("kappa_1 on both", 0), ("day-after form on both", 1))}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    if not os.environ.get("R141_TEST"): json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
