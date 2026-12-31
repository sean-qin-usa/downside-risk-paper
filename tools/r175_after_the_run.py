# r175, after the run: four days, the level of the scale, and what the first step of the ladder is made of.
#
# This is description, not a test. It was written after r175's results were seen (2026-12-31) and makes no
# predictions; nothing is estimated again. r175's result file was read against its five predictions, and that
# reading turned up four things the file does not print and that the note has to state with a tracked number:
#   (a) how much of "February to April 2020" is four days. The pair (trees less the rule with one pooled quantile on
#       the same scale) is given for the four days on which the trees lose most, with the share of stocks that
#       breached each forecast on those days, and the nine-year pair, the equal-weight average against the trees and
#       the slope of the loss at w = 1 are given with those four days set to zero. Setting days aside after seeing
#       them is post hoc; it is done to show how much of each nine-year figure is those days, not to remove them.
#   (b) the slope of the loss at w = 1 (weight on the rule lowers the trees' loss when it is positive) split into the
#       four days, the other days of February to April 2020, 11 June 2020 (outside that window and the fifth worst
#       day for the trees on the scale with a leverage term), and all other days.
#   (c) rows by the level of the scale, the one input on which the rows of the crash are extreme and which none of
#       r175's three tables bins by: percentiles of the scale over the estimation rows of all stocks together (the
#       trees' first input is the log of this scale, pooled). The same columns as r175's block C.
#   (d) the first step of the ladder as an amount. The step from GARCH-t's scale to the model's in the trees' lead
#       over the scale's own quantile is given by kind of day (ordinary days, reaction days, the day after), because
#       r175's rule about "the echo" is about ordinary days and the step of the ladder is over all days.
# Check: the nine-year pair must equal r175's result file to the printed digit (asserted).
# Usage: python tools/r175_after_the_run.py   (needs r116rows, r127rows_wide and r169rows under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math
import numpy as np
import r122_model_final_form as M
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r175"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); R = lambda x, k=3: round(float(x), k)
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}
def nw(s):   # statistic of a daily series: mean over its standard error, Bartlett weights on ten lags (r175's routine)
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return s.mean() / math.sqrt(max(v / len(s), 1e-18))
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); S = np.load(os.path.join(UD, "r169rows.npz")); REF = json.load(open(os.path.join(OUTD, "universe.json")))
    dd, typ, te = Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); pre = ~te
    SCL = {"g": (mu, sig, nu), "m": (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float)), "L": (S["muL"].astype(float), np.sqrt(S["vL"].astype(float)), S["nuL"].astype(float))}
    day = dd.astype("datetime64[D]"); yt, typt, dayt = y[te], typ[te], day[te]; days = np.unique(dayt); nd = len(days); dpos = np.searchsorted(days, dayt); cnt = np.bincount(dpos, minlength=nd).astype(float)
    crash = (dayt >= np.datetime64("2020-02-01")) & (dayt <= np.datetime64("2020-04-30")); calm = ~crash; dcrash = (days >= np.datetime64("2020-02-01")) & (days <= np.datetime64("2020-04-30")); j11 = days == np.datetime64("2020-06-11")
    dsum = lambda v, mask=None: np.bincount(dpos, weights=v, minlength=nd) if mask is None else np.bincount(dpos[mask], weights=v[mask], minlength=nd)
    def dm(v, mask=None):   # statistic on daily means over the rows of mask, days with no such row dropped
        if mask is None: return R(nw(dsum(v) / cnt), 2)
        c = np.bincount(dpos[mask], minlength=nd); ok = c > 0; return R(nw(dsum(v, mask)[ok] / c[ok]), 2)
    dms = lambda v, mask=None: R(nw(dsum(v, mask)), 2)   # statistic on daily sums over all scored days: the test of the points
    OUT = {"what this is": "description computed after r175's results were seen; no predictions; nothing estimated again",
           "signs": "A less B, or A ahead of B: the loss of B minus the loss of A, so positive means A has the lower loss. Points are points of GARCH-t's loss over all scored days. Where three numbers are given they are points, the statistic on daily means over the rows of the subset, and the statistic on daily sums over all scored days.",
           "the four days": "chosen on each scale and at each level as the four scored days with the lowest daily sum of the pair; setting them to zero is post hoc"}
    for li, a in enumerate(AL):
        tot = M.pin(y, mu + sig * M.tq(a, nu), a)[te].sum(); o = {}; LEAD = {}
        for lab, (mu_, sc, nu_) in SCL.items():
            f_ = S["rule_" + lab].astype(float); z_ = (y - mu_) / sc; okp = pre & (f_ != 0.0) & np.isfinite(z_); qP = float(np.quantile(z_[okp], a)); qR = float(np.quantile((z_ / np.exp(f_))[okp], a))
            f, mt, st = f_[te], mu_[te], sc[te]; qT = S["q_%s_%d" % (lab, li)].astype(float); QR = mt + st * np.exp(f) * qR; QO = mt + st * M.tq(a, nu_[te])
            pin = lambda q: M.pin(yt, q, a); LT, LR, LO = pin(qT), pin(QR), pin(QO); d = LR - LT; pts = lambda v, mask=None: R(100 * (v.sum() if mask is None else v[mask].sum()) / tot); P3 = lambda v, mask=None: [pts(v, mask), dm(v, mask), dms(v, mask)]
            want = REF["level %g%%" % (100 * a)][NM[lab]]["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"]["all days"]; assert abs(pts(d) - want[0]) <= 0.001 and abs(dms(d) - want[2]) <= 0.01, "r175's result file is not reproduced on %s at %g" % (lab, a)
            # (a) the four days
            byday = dsum(d) * 100 / tot; w4 = np.argsort(byday)[:4]; w4 = w4[np.argsort(days[w4])]; four = np.isin(dpos, w4); rest = ~four; bT, bR = yt <= qT, yt <= QR
            LC = pin(0.5 * qT + 0.5 * QR); s1 = -((yt <= qT) - a) * (QR - qT); s0 = ((yt <= QR) - a) * (qT - QR); ds1 = dsum(s1) * 100 / tot; d4 = np.zeros(nd, bool); d4[w4] = True
            e = {"the four days worst for the trees: date; the pair, points; share of stocks that breached the trees' quantile and the rule's, pct": [[str(days[k]), R(byday[k]), R(100 * bT[dpos == k].mean(), 1), R(100 * bR[dpos == k].mean(), 1)] for k in w4],
                 "the pair on the four days together, and on February to April 2020, points": [R(byday[w4].sum()), pts(d, crash)],
                 "with the four days set to zero: the pair": P3(d, rest), "with the four days set to zero: the equal-weight average ahead of the trees": P3(LT - LC, rest), "with the four days set to zero: the equal-weight average ahead of the rule": P3(LR - LC, rest),
                 "with the four days set to zero: slope of the loss at w = 0, points per unit weight and the statistic on daily sums": [pts(s0, rest), dms(s0, rest)], "with the four days set to zero: slope of the loss at w = 1, the same": [pts(s1, rest), dms(s1, rest)],
                 # (b) the slope at w = 1 by where it lies
                 "slope of the loss at w = 1, points per unit weight: all days; the four days; the other days of February to April 2020; 11 June 2020; all other days": [R(ds1.sum()), R(ds1[d4].sum()), R(ds1[dcrash & ~d4].sum()), R(ds1[j11].sum()), R(ds1[~dcrash & ~d4 & ~j11].sum())],
                 "slope of the loss at w = 1 outside February to April 2020 with 11 June 2020 set to zero, and outside February to June 2020: points per unit weight, statistic on daily sums": [[pts(s1, calm & ~j11[dpos]), dms(s1, calm & ~j11[dpos])], [pts(s1, (dayt < np.datetime64("2020-02-01")) | (dayt > np.datetime64("2020-06-30"))), dms(s1, (dayt < np.datetime64("2020-02-01")) | (dayt > np.datetime64("2020-06-30")))]],
                 "the day of 11 June 2020: the pair, points, and its rank among the days worst for the trees": [R(byday[j11].sum()), int((byday < byday[j11].sum()).sum()) + 1]}
            # (c) rows by the level of the scale (percentiles over the estimation rows of all stocks together)
            zq = (qT - mt) / st; okq = zq < 0; lt = np.where(okq, np.log(np.where(okq, zq / qP, 1.0)), np.nan); lr = f + math.log(qR / qP); th10, th90 = np.quantile(f_[okp], [0.1, 0.9]); mid = okq & (f >= th10) & (f <= th90); sl, ic = np.polyfit(lr[mid], lt[mid], 1); gap = lt - (ic + sl * lr)
            QS = [0.1, 0.5, 0.9, 0.99, 0.999]; NMS = ("below the 10th percentile", "10th to 50th", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th"); bn = np.searchsorted(np.quantile(sc[okp], QS), st); tb = {}
            for b, nm_ in enumerate(NMS):
                mk = bn == b; mc, mq = mk & crash, mk & calm
                tb[nm_] = {"share of scored rows, pct": R(100 * mk.mean(), 2), "share of crash rows, pct": R(100 * mc.sum() / crash.sum(), 2), "mean log multiplier: the trees, the rule": [R(np.nanmean(lt[mk]), 4), R(lr[mk].mean(), 4)], "the trees' mean distance from their own line": R(np.nanmean(gap[mk]), 4),
                           "trees less the rule, points and two statistics: all years": P3(d, mk), "in the crash, points": pts(d, mc), "outside the crash, points and two statistics": P3(d, mq),
                           "breach rate, pct, the trees and the rule: outside the crash; in the crash": [[R(100 * bT[mq].mean(), 2), R(100 * bR[mq].mean(), 2)], [R(100 * bT[mc].mean(), 2), R(100 * bR[mc].mean(), 2)] if mc.any() else None]}
            hi = bn >= 3; e["rows by the level of the scale (percentiles over the estimation rows of all stocks together)"] = tb
            e["rows with a scale above the 90th percentile: share of scored rows, share of crash rows, share of the crash deficit, pct"] = [R(100 * hi.mean(), 1), R(100 * (hi & crash).sum() / crash.sum(), 1), R(100 * d[hi & crash].sum() / d[crash].sum(), 1)]
            LEAD[lab] = {k: 100 * (LO - LT)[mk].sum() / tot for k, mk in (("all days", np.ones(len(yt), bool)), ("ordinary days", typt == 2), ("reaction days", typt == 0), ("the day after", typt == 1))}
            e["the trees' lead over the scale's own quantile by kind of day, points"] = {k: R(v) for k, v in LEAD[lab].items()}; o[NM[lab]] = e
        # (d) the first step of the ladder as an amount
        o["the step from GARCH-t's scale to the model's in the trees' lead over the scale's own quantile, by kind of day, points"] = {k: R(LEAD["g"][k] - LEAD["m"][k]) for k in LEAD["g"]}; OUT["level %g%%" % (100 * a)] = o
    json.dump(OUT, open(os.path.join(OUTD, "after_the_run.json"), "w"), indent=1); L = OUT["level 2.5%"][NM["L"]]
    for k, v in L.items():
        if not isinstance(v, dict): print(k, "|", v)
    for k, v in L["rows by the level of the scale (percentiles over the estimation rows of all stocks together)"].items(): print(k, "|", json.dumps(v))
    for a in ("level 2.5%", "level 1%"): print(a, OUT[a]["the step from GARCH-t's scale to the model's in the trees' lead over the scale's own quantile, by kind of day, points"], {NM[s]: OUT[a][NM[s]]["the trees' lead over the scale's own quantile by kind of day, points"] for s in "gm"})
    print("wrote results/paper/diagnostics/r175/after_the_run.json")
