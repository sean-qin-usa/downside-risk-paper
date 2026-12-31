# r169, by year: where the equal nine-year loss of the trees and the rule comes from.
#
# This is description, not a test. It was written after r169's results were seen (2026-12-31) and makes no
# predictions. r169 found that on a given scale the pooled boosted trees and "the rule with one pooled quantile"
# (the same five inputs in a log-linear form) have the same quantile loss over 2016-2024 to within sampling error
# (on the scale with a leverage term the trees are ahead by 0.02 points of GARCH-t's loss at 2.5%, Diebold-Mariano
# 0.1), and that the same difference is -0.35 points in 2020 and +0.37 in the other eight years. The result file
# gives that split for one scale only. Here, from r169's stored rows and nothing estimated again:
#   (a) the like-for-like difference (trees less the rule with one pooled quantile, same scale) year by year on the
#       three scales and at both levels, and with 2020 split into February to April and the rest;
#   (b) the share of the trees' gain over one pooled quantile that the rule reproduces, with and without 2020;
#   (c) how concentrated the difference is: the days on which the trees lose most, the number of days and months
#       on which they are ahead, and the difference with the 1, 3, 5 and 10 worst days for the trees removed;
#   (d) the difference by kind of day outside February to April 2020, with two statistics. r169 prints, beside the
#       points of a kind of day, a Diebold-Mariano statistic on the daily MEAN over the rows of that kind (each day
#       counts once), which is not a test of the points (a sum over rows) and can differ from them in sign. The
#       statistic on daily SUMS over all scored days is the test of the points; both are given.
# Check: the all-years figures must equal r169's result file to the printed digit (asserted).
# Usage: python tools/r169_by_year.py   (needs r116rows, r127rows_wide and r169rows under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r169"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); R = lambda x, k=3: round(float(x), k)
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); S = np.load(os.path.join(UD, "r169rows.npz")); REF = json.load(open(os.path.join(OUTD, "universe.json")))
    nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); pre = ~te; ro = typ == 2; dm = T.dmf(dd)
    SCL = {"g": (mu, sig), "m": (W["mu"].astype(float), np.sqrt(W["v"].astype(float))), "L": (S["muL"].astype(float), np.sqrt(S["vL"].astype(float)))}
    day = dd.astype("datetime64[D]"); yr = day.astype("datetime64[Y]").astype(int) + 1970; mon = day.astype("datetime64[M]"); crash = (day >= np.datetime64("2020-02-01")) & (day <= np.datetime64("2020-04-30")); y20 = yr == 2020
    aF, aB = S["aF"], S["aB"]; aN = ro & ~(aF | aB); days_te = np.unique(dd[te])
    def dms(d, m):   # Diebold-Mariano on daily sums over all scored days (a day with no row in m counts as zero): the test of points summed over rows
        s = pd.Series(np.where(m, d, 0.0)[te]).groupby(dd[te]).sum().reindex(days_te).fillna(0.0).values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    def dms_sub(d, m, keep):   # the same on the scored days in keep only
        ok = te & keep; dsub = np.unique(dd[ok]); s = pd.Series(np.where(m, d, 0.0)[ok]).groupby(dd[ok]).sum().reindex(dsub).fillna(0.0).values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    OUT = {"what this is": "description computed after r169's results were seen; no predictions; nothing estimated again", "difference": "trees on a scale less the rule with one pooled quantile on the same scale, points of GARCH-t's loss over all scored days (positive: the trees have the lower loss); Diebold-Mariano on daily means over the rows of the period"}
    for li, a in enumerate(AL):
        tot = M.pin(y, mu + sig * M.tq(a, nu), a)[te].sum(); o = {}
        for lab, (mu_, sc) in SCL.items():
            f = S["rule_" + lab].astype(float); mlt = np.exp(f); z = (y - mu_) / sc; okp = pre & (f != 0.0) & np.isfinite(z); qP = float(np.quantile(z[okp], a)); qR = float(np.quantile((z / mlt)[okp], a))
            qt = np.full(len(y), np.nan); qt[te] = S["q_%s_%d" % (lab, li)].astype(float)
            LT, LR, LP = M.pin(y, qt, a), M.pin(y, mu_ + sc * mlt * qR, a), M.pin(y, mu_ + sc * qP, a); d = LR - LT; gT = LP - LT; gR = LP - LR
            pts = lambda m: [R(100 * d[te & m].sum() / tot, 3), dm(d, te & m)]; share = lambda m: R(100 * gR[te & m].sum() / gT[te & m].sum(), 1); ALLD = np.ones(len(y), bool)
            ref = REF["level %g%%" % (100 * a)]["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][NM[lab]]
            got = pts(ALLD); want = ref["trees ahead of the rule with one pooled quantile"]["all days"]; assert abs(got[0] - want[0]) <= 0.002 and abs(got[1] - want[1]) <= 0.02, "r169's result file is not reproduced on %s at %g: %s against %s" % (lab, a, got, want)
            assert abs(share(ALLD) - ref["share of the trees' gain over one pooled quantile that the rule reproduces, pct"]) <= 0.2
            e = {"all years": got, "by year": {str(k): pts(yr == k) for k in range(2016, 2025)}, "February to April 2020": pts(crash), "the rest of 2020": pts(y20 & ~crash), "all but 2020": pts(~y20), "all but February to April 2020": pts(~crash)}
            e["years in which the trees are ahead, of 9"] = int(sum(e["by year"][str(k)][0] > 0 for k in range(2016, 2025)))
            e["share of the trees' gain over one pooled quantile that the rule reproduces, pct"] = {"all years": share(ALLD), "2020": share(y20), "all but 2020": share(~y20), "all but February to April 2020": share(~crash), "by year": {str(k): share(yr == k) for k in range(2016, 2025)}}
            e["gain over one pooled quantile, points: the rule, the trees"] = {"2020": [R(100 * gR[te & y20].sum() / tot), R(100 * gT[te & y20].sum() / tot)], "February to April 2020": [R(100 * gR[te & crash].sum() / tot), R(100 * gT[te & crash].sum() / tot)], "all but 2020": [R(100 * gR[te & ~y20].sum() / tot), R(100 * gT[te & ~y20].sum() / tot)]}
            byday = pd.Series(d[te]).groupby(dd[te]).sum() * 100 / tot; bymon = pd.Series(d[te]).groupby(mon[te]).sum(); worst = byday.sort_values().index[:10]
            e["days on which the trees are ahead, of scored days"] = [int((byday > 0).sum()), int(len(byday))]; e["months in which the trees are ahead, of scored months"] = [int((bymon > 0).sum()), int(len(bymon))]
            e["the four days worst for the trees: date, points"] = [[str(np.datetime64(k, "D")), R(byday[k])] for k in worst[:4]]
            e["difference with the n days worst for the trees removed: points, statistic"] = {str(n): pts(~np.isin(dd, worst[:n].values)) for n in (1, 3, 5, 10)}
            e["breach rate, February to April 2020, pct: the trees, the rule with one pooled quantile"] = [R(100 * (y <= qt)[te & crash].mean(), 2), R(100 * (y <= mu_ + sc * mlt * qR)[te & crash].mean(), 2)]
            KD = (("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days after a firm-specific shock", aF), ("ordinary days after a market-wide shock", aB), ("other ordinary days", aN))
            e["by kind of day: points; statistic on daily means of that kind; statistic on daily sums"] = {"all years": {g: pts(m) + [dms(d, m)] for g, m in KD}, "all but February to April 2020": {g: [R(100 * d[te & m & ~crash].sum() / tot, 3), dm(d, te & m & ~crash), dms_sub(d, m, ~crash)] for g, m in KD}}
            o[NM[lab]] = e
        OUT["level %g%%" % (100 * a)] = o
    json.dump(OUT, open(os.path.join(OUTD, "by_year.json"), "w"), indent=1); L = OUT["level 2.5%"][NM["L"]]
    print(json.dumps({k: L[k] for k in ("all years", "by year", "February to April 2020", "the rest of 2020", "all but 2020", "all but February to April 2020")})); print("wrote results/paper/diagnostics/r169/by_year.json")
