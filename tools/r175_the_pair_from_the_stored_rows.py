# r175: equal loss is not the same forecast. Does the learner hold anything the rule lacks, and the rule anything
# the learner lacks? Five questions about r169's like-for-like pair, answered from its stored rows with no new fit.
#
# The question. r169 (Section 89 of the results note) found that on a given scale the pooled boosted trees and "the
# rule with one pooled quantile" (the same five inputs in a log-linear form, seven numbers) have the same quantile
# loss over 2016-2024 (on the scale of the model with a leverage term the trees are ahead by 0.02 points of
# GARCH-t's loss at 2.5%, Diebold-Mariano 0.1; behind by 0.13 at 1%), and r169_by_year.py that this is a
# cancellation: the trees are ahead by 0.41 points outside February to April 2020 (statistic 5.7; eight years of
# nine) and behind by 0.39 in those three months, four days of March carrying it. Equal loss with a standard error
# of a quarter of a point does not say whether one forecast contains the other. Five things would:
#   A. Combination. If the rule held everything the trees hold, averaging the two would gain nothing over the
#      rule. The equal-weight average of the two quantiles needs no fitted number. Also the weight that minimises
#      the nine-year loss, its interval from a moving-block bootstrap over days (blocks of 63 trading days, 2,000
#      draws; 252 days as a check), and a weight chosen each year from the scored years before it (2019 on).
#   B. Weighting. The quantile loss is in units of return, so a day on which volatility is four times its usual
#      level counts four times. The same pair on a loss in units of the forecast scale (each row's loss divided
#      by the scale both forecasts stand on), and stock by stock.
#   C. Where the trees stop. Trees are constant beyond their last split; exp(x'b) is not. For each scored row the
#      rule's x'b is placed in the distribution of x'b over the estimation rows (before 2016). If the crash
#      deficit of the trees is a failure to extrapolate, it sits on rows whose x'b is beyond what the estimation
#      years made common, and there the trees' multiplier is below the rule's.
#   D. The echo. Section 89 reads the fall in what the trees add, from 2.2 points on GARCH-t's scale to 1.5 on the
#      model's, as the after-effect of a report in GARCH-t's variance (the reaction-day return enters GARCH-t's
#      recursion and not the model's daily clock). If so the trees' lead over GARCH-t is concentrated in the days
#      after a report, and their lead over the model is not. Lead per row by trading days since the stock's last
#      reaction day.
#   E. Intervals (description, no prediction): moving-block intervals for the pair's difference over all days and
#      outside February to April 2020, and the smallest lead the nine-year comparison would detect with 80% power.
#
# Definitions. Scales g (GARCH-t), m (the model), L (the model with a leverage term), as in r169. T: the trees'
# quantile; R: the scale times exp(x'b) times one pooled quantile; P: the scale times one pooled quantile; own: the
# scale's own Student-t quantile. All from r169's stored rows; R and P are rebuilt from the stored x'b and must
# reproduce r169's result file (asserted). "Points" are points of GARCH-t's loss over all scored days; DM is the
# Diebold-Mariano statistic on daily mean differences (Bartlett, ten lags), r124's routine, which for all scored
# days is also a test of the points. The crash is February to April 2020 (62 trading days).
#
# Known when this was written (2026-12-31): everything in Section 89 and in r169's two result files, including,
# on scale L at 2.5%: the pair by year (0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03, 0.04, 0.05); the crash (-0.39;
# the rule gains 0.40 over P there and the trees 0.01; breach rates 7.69% for the trees and 6.86% for the rule);
# the correlation of the log of the trees' standardised quantile with x'b on ordinary days (0.60); and from a
# recomputation kept outside the repository that the standard deviation of the log ratio of the two quantiles on ordinary days is
# 0.061, and that after a market-wide shock the rule gains 0.13 points over P where the trees lose 0.08. Not
# computed by anyone before this was written: any combination of the two forecasts, any loss in units of scale,
# any count by stock, anything by the size of x'b, anything by days since a report for the trees. A code test
# (R175_MAXN=40) was run before the commit; it prints only whether every number is finite.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (scale L and the 2.5% level unless another is named):
#  R1. The average beats both. The equal-weight average of T and R is ahead of R by 0.10 to 0.30 points over the
#      nine years with DM above 2, and ahead of R in at least eight of the nine years; it is ahead of T by 0.05 to
#      0.30 points over the nine years. Outside the crash it is behind T, by less than 0.15 points. At 1% it is
#      ahead of R by 0.05 to 0.35 points. On scale m it has a lower nine-year loss than both T and R at both
#      levels; on scale g it is ahead of R and within 0.15 points of T either way.
#      (Reason: the quantile loss is convex, so the average is never behind the mean of the two; with a standard
#      deviation of 0.06 in the log ratio of the two quantiles the convexity is worth about 0.15 points.)
#  R2. Neither contains the other. The weight on T that minimises the nine-year loss is between 0.3 and 0.7 at
#      both levels, and at 2.5% its 90% block-bootstrap interval excludes both 0 and 1. A weight chosen each year
#      from the scored years before it (applied to 2019-2024) is within 0.05 points of the equal weight over those
#      six years.
#  R3. The weighting. On the loss in units of scale the trees are ahead of the rule over the nine years at 2.5%,
#      by 0.05% to 0.45% of the rule's loss with DM above 1.5 (the loss in units of return gives 0.02 points and
#      0.1). At 1% the difference in units of scale is between -0.1% and 0.4%. Stock by stock the trees have the
#      lower nine-year loss (in units of return) for 45% to 60% of the 1,830 stocks, and for more than 70% of them
#      outside the crash.
#  R4. Where the trees stop. Of the trees' deficit against the rule in the crash (0.39 points) at least half falls
#      on rows whose x'b is above the 99th percentile of x'b over the estimation rows. Over all scored rows above
#      the 99.9th percentile the mean log multiplier of the trees (the log of their standardised quantile over the
#      pooled quantile) is below the rule's (x'b plus the log of the ratio of the two pooled quantiles) by more
#      than 0.05, and on rows between the 50th and the 90th percentile the two means differ by less than 0.02.
#      On rows below the 90th percentile the trees are ahead of the rule over the nine years (DM above 3); on rows
#      above the 99th percentile the rule is ahead.
#  R5. The echo. On ordinary days, the trees' lead over GARCH-t on its scale, in percent of GARCH-t's loss on the
#      same rows, is 1.5 to 5 times as large on days 2 to 10 after the stock's last reaction day as on days 22 or
#      more after it. The same ratio for the trees on the model's scale against the model is between 0.7 and 2.0,
#      and lower than the ratio on GARCH-t's scale by at least 0.5.
# How it will be read. If R1 and R2 hold, the two forecasts each hold something the other lacks: the paper may not
# say that the rule reproduces the trees, and it reports the average of the two as the best forecast on these
# inputs. If the best weight's interval includes 0 (R2 fails on that side), the trees add nothing to the rule and
# the paper may say so. If R3 holds, the nine-year tie is in part a fact about how the crash is weighted, and both
# weightings are printed. If R4 holds, the crash deficit has a named cause in the trees' form (they do not
# extrapolate) and r172 need not look for one; if it fails, the cause is not known and the paper says that one
# episode stands behind the rule's advantage. If R5 fails on GARCH-t's scale (ratio under 1.5), "the echo of the
# report" is withdrawn as the name of the first step of the ladder.
#
# ADDENDUM, written on 2026-12-31 after the predictions above were committed and pushed and BEFORE any run on the
# stocks (a reading of the code and of the design in between found the points below; no scored number had been
# seen). The predictions R1 to R5 are unchanged and are graded as written. What changes is what else is printed
# and how the results may be read.
#  a. Three statements above are wrong or too strong. Section 89 does not read the first step of the ladder as an
#     echo of the report; that reading is mine and is tested here for the first time. The reaction-day return does
#     enter the model's daily clock, deflated by that day's announcement multiple, where GARCH-t takes it whole.
#     And the average of the two forecasts, if it has the lowest loss, is the lowest of three compared on years
#     already seen, to be confirmed on 2025; it is not "the best forecast on these inputs".
#  b. R1 is partly arithmetic. Row by row the average's lead over R is half the pair's difference plus a term G
#     that is never negative (the convexity of the loss), and its lead over T is G less that half. With the pair
#     known by year and by scale, four clauses of R1 were certain before the run and are left out of any tally:
#     ahead of R on L over the nine years; ahead of R in at least eight years; a lower loss than R on m at both
#     levels; ahead of R on g. Beating both members shows that the two forecasts differ, which was known. It does
#     not show that each holds information the other lacks. That is decided by the slope of the loss of
#     w T + (1 - w) R at each end: at w = 0 the sum of (1{y <= R} - a)(T - R), which is zero in expectation if R is
#     the conditional quantile given both forecasts (R contains T), and at w = 1 the mirror. Both are printed with
#     their statistics on daily sums, for all days, the crash and outside it, and so is G.
#  c. R2 is graded as committed: the grid of 0.1, bounds inclusive, blocks of 63 days. Its interval is a poor
#     test (zero and one are on the boundary; a grid of 0.1 calls any weight under 0.05 zero; the interval mostly
#     reflects how often March 2020 is drawn). Printed beside it: the best weight on a grid of 0.02, within
#     [0, 1] and from -0.5 to 1.5, for all days and outside the crash, with intervals from circular blocks (the
#     committed blocks did not wrap and drew the middle of the sample more often than its ends; circular blocks
#     are used for every interval, and R2's clause is also graded on the committed kind), and the best weight
#     among draws that hold 16 March 2020 not at all, once, and more than once.
#  d. Readings replaced. "The rule contains the trees" is rejected if the slope at w = 0 is negative with a
#     statistic below -2, and "the trees contain the rule" if the slope at w = 1 is positive with a statistic
#     above 2 (all days). The same two slopes outside the crash say whether, in ordinary times, the rule adds
#     anything to the trees. No sentence of the form "adds nothing" is written from an interval that includes an
#     end point; an interval that includes both ends reads "not decided".
#  e. R3. Dividing a row's loss by the scale both forecasts stand on gives the quantile loss of the standardised
#     return, a consistent scoring function, and it is the criterion the trees were fitted to; it reweights
#     stocks as well as days. Both weightings are printed whatever R3 does, with two more: the loss divided by
#     the day's median scale across stocks (reweights days only) and by the scale times exp(x'b) (the criterion
#     the rule's pooled quantile minimises).
#  f. R4 can hold for a reason other than the one it names: rows are binned by the rule's own adjustment, and
#     selecting on it puts any difference between the two forecasts, of either sign, in the extreme bins. Printed
#     to separate the two stories: breach rates of both forecasts by bin, in the crash and outside it; mirror
#     bins at the bottom of x'b; the slope of the trees' log multiplier on the rule's between the 10th and the
#     90th percentile, and the trees' mean distance from that line continued in each bin (flattening shows there
#     and regression to the mean does not); and the same table with rows binned by the trees' own log multiplier
#     and by the size of yesterday's standardised return, which neither forecast owns. The cause is named in the
#     paper only if the trees fall below their own line in the top bins and above it in the bottom ones, and if
#     outside the crash the rule is not behind (in points) on rows above the 99th percentile. Whatever R4 does,
#     one episode stands behind the rule's advantage, and the top hundredth of x'b is 47,000 estimation rows,
#     not "beyond the last split". In R4, "ahead" means points.
#  g. R5 is graded as written, the crash included; if the lead at 22 days or more is not positive the ratio is
#     "not decided". A ratio does not locate the fall. Printed as well: the trees' lead in points by bin over the
#     scale's own quantile and over the pooled quantile, on g, m and L and for g less m; block intervals for each
#     ratio and for the difference of the two leads; the same outside the crash; and the mean squared
#     standardised return by bin (the echo says GARCH-t's scale is too wide after a report). The name is kept
#     only if at least half of the fall from g to m in the trees' lead over the own quantile on ordinary days
#     (in points) falls on days 2 to 21 after a report, which hold about a third of ordinary days.
#  h. Statistics. Beside every figure in points two statistics are printed: on daily means over the rows of the
#     subset (r124's, which r169 printed, and which grades every "DM" in R1 to R5) and on daily sums over all
#     scored days, which is the test of the points. Rows per day fall from 1,829 to 1,403 over the test, so even
#     for all days the two are not identical. The standard error of the pair is computed from daily sums.
#  i. Only scale L at 2.5%, and the clauses that name another scale or level, are graded. Everything else in the
#     result file is description. The crash window is r169_by_year's. "Days since the last reaction day" counts
#     rows; 95 stocks have a gap in their rows somewhere and are not treated differently.
# Usage: python tools/r175_the_pair_from_the_stored_rows.py
#        (needs r116rows, r127rows_wide and r169rows under data/panels/crsp_universe/; R175_MAXN=40 for a code test)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time
import numpy as np, pandas as pd
import r122_model_final_form as M
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r175"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R175_MAXN", "0")); NB = 200 if MAXN else 2000
WG = np.round(np.arange(0, 1.0001, 0.1), 1); WF = np.round(np.arange(-0.5, 1.5001, 0.02), 2); IN01 = (WF >= 0) & (WF <= 1); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}
def nw(s):   # statistic of a daily series: mean over its standard error, Bartlett weights on ten lags (r124's convention)
    if len(s) < 12: return float("nan")
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return s.mean() / math.sqrt(max(v / len(s), 1e-18))
def lrse(s):   # standard error of the SUM of a daily series, same weights
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return math.sqrt(max(v, 0.0) * len(s))
def counts(nd, blk, nb, rng, circular=True):   # block bootstrap over days: nb rows giving how often each day is drawn
    nbk = int(math.ceil(nd / blk)); st = rng.integers(0, nd if circular else nd - blk + 1, size=(nb, nbk)); bi = ((st[:, :, None] + np.arange(blk)[None, None, :]) % nd).reshape(nb, -1)[:, :nd]
    return np.stack([np.bincount(r, minlength=nd) for r in bi]).astype(float)
pct = lambda v, q: R(np.nanquantile(v, q), 3)
def finite(o):
    if isinstance(o, dict): return all(finite(v) for v in o.values())
    if isinstance(o, (list, tuple)): return all(finite(v) for v in o)
    if o is None or isinstance(o, str): return True
    return bool(np.isfinite(o))
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); S = np.load(os.path.join(UD, "r169rows.npz")); REF = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r169", "universe.json")))
    nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); pre = ~te; n = len(y)
    SCL = {"g": (mu, sig, nu), "m": (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float)), "L": (S["muL"].astype(float), np.sqrt(S["vL"].astype(float)), S["nuL"].astype(float))}
    keep = (nid < MAXN) if MAXN else np.ones(n, bool); kt = keep[te]   # the trees' quantiles are stored on scored rows only
    idx = np.arange(n); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; start = cut[:-1][nid]; last = np.maximum.accumulate(np.where(typ == 0, idx, -1)); since = np.where(last >= start, idx - last, -1)   # rows since the stock's last reaction day
    day = dd.astype("datetime64[D]"); crash_ = (day >= np.datetime64("2020-02-01")) & (day <= np.datetime64("2020-04-30")); yr_ = day.astype("datetime64[Y]").astype(int) + 1970
    m = te & keep; yt, ddt, nidt, typt, crash, yr, sincet = y[m], dd[m], nid[m], typ[m], crash_[m], yr_[m], since[m]; ro = typt == 2; days = np.unique(ddt); nd = len(days); dpos = np.searchsorted(days, ddt); calm = ~crash; nrow = len(yt)
    dsum = lambda v, mask=None: np.bincount(dpos, weights=v, minlength=nd) if mask is None else np.bincount(dpos[mask], weights=v[mask], minlength=nd); cnt = np.bincount(dpos, minlength=nd).astype(float)
    def dm(d, mask=None):   # r124's statistic: daily means over the rows of mask, days with no such row dropped
        if mask is None: return R(nw(dsum(d) / cnt), 2)
        c = np.bincount(dpos[mask], minlength=nd); ok = c > 0; return R(nw(dsum(d, mask)[ok] / c[ok]), 2)
    dms = lambda d, mask=None: R(nw(dsum(d, mask)), 2)   # daily sums over all scored days (a day with no row of mask counts as zero): the test of the points
    dcrash = pd.Series(crash).groupby(dpos).first().values; dyr = pd.Series(yr).groupby(dpos).first().values; dcalm = (~dcrash).astype(float); i16 = int(np.searchsorted(days.astype("datetime64[D]"), np.datetime64("2020-03-16")))
    rng = np.random.default_rng(0); CN = {"63": counts(nd, min(63, nd), NB, rng), "252": counts(nd, min(252, nd), NB, rng), "63, blocks that do not wrap (as committed)": counts(nd, min(63, nd), NB, rng, False)}
    OUT = {"universe": "r169's stored rows: 1,830 stocks, scored 2016-2024; nothing estimated again", "predictions_written_before_run": "see the script header (R1-R5) and its addendum", "stock-days scored": int(nrow), "scored days": int(nd),
           "signs": "A less B, or A ahead of B: the loss of B minus the loss of A, so positive means A has the lower loss. Points are points of GARCH-t's loss over all scored days.",
           "statistics": "each figure in points is followed by two statistics: on daily means over the rows of the subset (r124's, the one r169 printed and the one that grades R1-R5), and on daily sums over all scored days (the test of the points)",
           "bootstrap": "blocks of days drawn with wrapping, %d draws, seed 0; block length in days as labelled" % NB}
    for li, a in enumerate(AL):
        tot = M.pin(y, mu + sig * M.tq(a, nu), a)[m].sum(); o = {}; ECHO = {}
        for lab, (mu_, sc, nu_) in SCL.items():
            f_ = S["rule_" + lab].astype(float); z_ = (y - mu_) / sc; okp = pre & (f_ != 0.0) & np.isfinite(z_); qP = float(np.quantile(z_[okp], a)); qR = float(np.quantile((z_ / np.exp(f_))[okp], a))   # pooled over ALL stocks, as in r169, also in the code test
            f = f_[m]; mt, st = mu_[m], sc[m]; qT = S["q_%s_%d" % (lab, li)].astype(float)[kt]; QR = mt + st * np.exp(f) * qR; QP = mt + st * qP; QO = mt + st * M.tq(a, nu_[m])
            pin = lambda q: M.pin(yt, q, a); LT, LR, LP, LO = pin(qT), pin(QR), pin(QP), pin(QO); d = LR - LT
            pts = lambda v, mask=None: R(100 * (v.sum() if mask is None else v[mask].sum()) / tot); P3 = lambda v, mask=None: [pts(v, mask), dm(v, mask), dms(v, mask)]; three = lambda v: {"all days": P3(v), "the crash": P3(v, crash), "outside the crash": P3(v, calm)}
            if not MAXN:
                ref = REF["level %g%%" % (100 * a)]["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][NM[lab]]
                for key, v in (("trees ahead of the rule with one pooled quantile", d), ("trees ahead of the scale's own quantile", LO - LT), ("trees ahead of one pooled quantile", LP - LT)):
                    want = ref[key]["all days"]; assert abs(pts(v) - want[0]) <= 0.002 and abs(dm(v) - want[1]) <= 0.02, "r169's result file is not reproduced: %s on %s at %g" % (key, lab, a)
            e = {"the pair (trees less the rule): points, statistic on daily means, statistic on daily sums": three(d)}
            # A. combination
            LWF = np.array([dsum(pin(w * qT + (1 - w) * QR)) for w in WF]); LW = LWF[np.isin(WF, WG)]; assert LW.shape[0] == len(WG); cur = 100 * (LW[0].sum() - LW.sum(1)) / tot; LC = pin(0.5 * qT + 0.5 * QR); cR, cT = LR - LC, LT - LC; Gc = 0.5 * (LT + LR) - LC
            byy = lambda v: {str(k): pts(v, yr == k) for k in range(2016, 2025)}; nyr = lambda v: int(sum(v[yr == k].sum() > 0 for k in range(2016, 2025)))
            s0 = ((yt <= QR) - a) * (qT - QR); s1 = ((yt <= qT) - a) * (QR - qT)
            A = {"loss of w T + (1 - w) R, points ahead of R, w = 0, 0.1, ..., 1": [R(x) for x in cur], "weight on the trees that minimises the nine-year loss, grid of 0.1 (as committed)": float(WG[int(np.argmin(LW.sum(1)))]),
                 "the same on a grid of 0.02: within [0, 1]; from -0.5 to 1.5; outside the crash within [0, 1]; outside the crash from -0.5 to 1.5": [float(WF[IN01][int(np.argmin(LWF[IN01].sum(1)))]), float(WF[int(np.argmin(LWF.sum(1)))]), float(WF[IN01][int(np.argmin((LWF[IN01] * dcalm).sum(1)))]), float(WF[int(np.argmin((LWF * dcalm).sum(1)))])],
                 "equal weight ahead of R": dict(three(cR), **{"by year, points": byy(cR), "years ahead, of nine": nyr(cR)}), "equal weight ahead of T": dict(three(cT), **{"by year, points": byy(cT), "years ahead, of nine": nyr(cT)}),
                 "G, the convexity term (mean of the two losses less the loss of the average), points": {"all days": pts(Gc), "the crash": pts(Gc, crash), "outside the crash": pts(Gc, calm)},
                 "slope of the loss at w = 0 (adding the trees to the rule), points per unit weight; negative: the trees lower the rule's loss": three(-s0), "slope of the loss at w = 1 (weight on the trees), points per unit weight; positive: the rule lowers the trees' loss": three(-s1)}
            A["slope of the loss at w = 0"] = {k: [R(100 * (s0.sum() if mk is None else s0[mk].sum()) / tot), dms(s0, mk)] for k, mk in (("all days", None), ("the crash", crash), ("outside the crash", calm))}; A["slope of the loss at w = 1"] = {k: [R(-100 * (s1.sum() if mk is None else s1[mk].sum()) / tot), dms(-s1, mk)] for k, mk in (("all days", None), ("the crash", crash), ("outside the crash", calm))}
            del A["slope of the loss at w = 0 (adding the trees to the rule), points per unit weight; negative: the trees lower the rule's loss"], A["slope of the loss at w = 1 (weight on the trees), points per unit weight; positive: the rule lowers the trees' loss"]
            A["slopes, how to read"] = "d/dw of the loss of w T + (1 - w) R, points of GARCH-t's loss per unit weight, with the statistic on daily sums. At w = 0 a negative slope means that weight on the trees lowers the rule's loss (the rule does not contain the trees). At w = 1 a positive slope means that weight on the rule lowers the trees' loss (the trees do not contain the rule)."
            BW = {}
            for bl, C in CN.items():
                tw = LW @ C.T; wb = WG[np.argmin(tw, axis=0)]; tf = LWF @ C.T; wf = WF[IN01][np.argmin(tf[IN01], axis=0)]; wu = WF[np.argmin(tf, axis=0)]; tc = (LWF * dcalm) @ C.T; wfc = WF[IN01][np.argmin(tc[IN01], axis=0)]; wuc = WF[np.argmin(tc, axis=0)]; n16 = C[:, i16] if i16 < nd else np.zeros(len(C))
                dd_ = dsum(d) * 100 / tot; db = dd_ @ C.T; dc = (dd_ * dcalm) @ C.T
                BW[bl] = {"grid of 0.1: 5th and 95th percentile of the best weight; share of draws at 0, at 1, pct": [[pct(wb, 0.05), pct(wb, 0.95)], [R(100 * (wb == 0).mean(), 1), R(100 * (wb == 1).mean(), 1)]], "grid of 0.02 within [0, 1]: the same": [[pct(wf, 0.05), pct(wf, 0.95)], [R(100 * (wf == 0).mean(), 1), R(100 * (wf == 1).mean(), 1)]],
                          "grid of 0.02 from -0.5 to 1.5: 5th, 50th, 95th percentile": [pct(wu, 0.05), pct(wu, 0.5), pct(wu, 0.95)], "outside the crash, within [0, 1]: 5th, 95th; share at 1, pct": [pct(wfc, 0.05), pct(wfc, 0.95), R(100 * (wfc == 1).mean(), 1)], "outside the crash, from -0.5 to 1.5: 5th, 50th, 95th": [pct(wuc, 0.05), pct(wuc, 0.5), pct(wuc, 0.95)],
                          "draws that hold 16 March 2020 not at all, once, more than once: share of draws, pct, and median best weight within [0, 1]": [[R(100 * mk.mean(), 1), (pct(wf[mk], 0.5) if mk.any() else None)] for mk in (n16 == 0, n16 == 1, n16 > 1)],
                          "E. the pair, points, 5th and 95th percentile: all days, outside the crash": [[pct(db, 0.05), pct(db, 0.95)], [pct(dc, 0.05), pct(dc, 0.95)]]}
            A["bootstrap, by block length in days"] = BW; gy = []; ew = []; wy = []
            for k in range(2019, 2025):
                tr = dyr < k; ap = dyr == k; w_ = int(np.argmin(LW[:, tr].sum(1))); wy.append(float(WG[w_])); gy.append(LW[w_, ap].sum()); ew.append(dsum(LC)[ap].sum())
            A["weight chosen each year from the scored years before it, 2019-2024: the six weights; points ahead of the equal weight over those years"] = [wy, R(100 * (sum(ew) - sum(gy)) / tot)]
            se = lrse(dsum(d) * 100 / tot); sec = lrse(dsum(d, calm) * 100 / tot); A["E. standard error of the pair from daily sums, points, and the lead detected with 80% power at the 5% level (2.8 standard errors): all days; outside the crash"] = [[R(se), R(2.8 * se)], [R(sec), R(2.8 * sec)]]
            LCP = pin(0.5 * qT + 0.5 * QP); A["a partner with no information: the equal-weight average of the trees and the pooled quantile, ahead of the trees"] = three(LT - LCP); A["slope at w = 1 towards the pooled quantile (positive: the pooled quantile lowers the trees' loss)"] = [R(-100 * (((yt <= qT) - a) * (QP - qT)).sum() / tot), dms(-((yt <= qT) - a) * (QP - qT))]
            for c in (0.5, 0.75):
                qRc = float(np.quantile((z_ / np.exp(c * f_))[okp], a)); LRc = pin(mt + st * np.exp(c * f) * qRc); A["the rule with x'b multiplied by %g: ahead of R; the trees ahead of it" % c] = [three(LR - LRc), three(LRc - LT)]
            e["A. combination"] = A
            # B. weighting
            dmed = pd.Series(st).groupby(dpos).median().values[dpos]; byst = pd.DataFrame({"n": nidt, "T": LT, "R": LR, "Tc": np.where(calm, LT, 0.0), "Rc": np.where(calm, LR, 0.0)}).groupby("n").sum()
            wt = lambda w_: {"all days": [R(100 * (d / w_).sum() / (LR / w_).sum()), dm(d / w_), dms(d / w_)], "the crash": [R(100 * (d / w_)[crash].sum() / (LR / w_).sum()), dm(d / w_, crash), dms(d / w_, crash)], "outside the crash": [R(100 * (d / w_)[calm].sum() / (LR / w_).sum()), dm(d / w_, calm), dms(d / w_, calm)]}
            e["B. weighting: trees less the rule in pct of the rule's NINE-YEAR loss in the same units, statistic on daily means, statistic on daily sums"] = {"units of return (the paper's loss)": wt(np.ones(nrow)), "units of scale (each row's loss over the scale both stand on)": wt(st), "each row's loss over the day's median scale across stocks (reweights days only)": wt(dmed), "each row's loss over the scale times exp(x'b) (the criterion of the rule's pooled quantile)": wt(st * np.exp(f)),
                 "stocks for which the trees have the lower nine-year loss in units of return, pct: all days, outside the crash": [R(100 * (byst["T"] < byst["R"]).mean(), 1), R(100 * (byst["Tc"] < byst["Rc"]).mean(), 1)], "median over stocks of the rule's loss over the trees', less one, pct (positive: the trees lower): all days, outside the crash": [R(100 * (byst["R"] / byst["T"] - 1).median()), R(100 * (byst["Rc"] / byst["Tc"] - 1).median())], "stocks": int(len(byst))}
            # C. where the trees stop
            zq = (qT - mt) / st; okq = zq < 0; lt = np.where(okq, np.log(np.where(okq, zq / qP, 1.0)), np.nan); lr = f + math.log(qR / qP); fp = f_[okp]; th10, th90 = np.quantile(fp, [0.1, 0.9]); mid = okq & (f >= th10) & (f <= th90); sl, ic = np.polyfit(lr[mid], lt[mid], 1); gap = lt - (ic + sl * lr)
            bT, bR = (yt <= qT), (yt <= QR)
            def table(var, edges, names, ok=None):
                bn = np.searchsorted(edges, var); ok = np.isfinite(var) if ok is None else ok; o_ = {}
                for b, nm_ in enumerate(names):
                    mk = (bn == b) & ok
                    if not mk.any(): o_[nm_] = None; continue
                    mc, mq = mk & crash, mk & calm
                    o_[nm_] = {"share of scored rows, pct": R(100 * mk.mean(), 2), "share of crash rows, pct": R(100 * mc.sum() / max(crash.sum(), 1), 2), "mean log multiplier: the trees, the rule": [R(np.nanmean(lt[mk]), 4), R(lr[mk].mean(), 4)], "the trees' mean distance from their own line continued": R(np.nanmean(gap[mk]), 4),
                               "trees less the rule, points and two statistics: all years": P3(d, mk), "in the crash, points": pts(d, mc), "outside the crash, points and two statistics": P3(d, mq), "breach rate, pct, the trees and the rule: outside the crash; in the crash": [[R(100 * bT[mq].mean(), 2), R(100 * bR[mq].mean(), 2)] if mq.any() else None, [R(100 * bT[mc].mean(), 2), R(100 * bR[mc].mean(), 2)] if mc.any() else None]}
                return o_, bn
            QS = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]; NMS = ("below the 0.1st percentile", "0.1st to 1st", "1st to 10th", "10th to 50th", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th")
            Cb, bn = table(f, np.quantile(fp, QS), NMS); hi = bn >= 6; lo = bn <= 4; top = bn == 7; mid59 = bn == 4
            C_ = {"rows by the place of x'b in its distribution over the estimation rows": Cb, "slope of the trees' log multiplier on the rule's between the 10th and 90th percentile of x'b (their own line)": R(sl, 3),
                  "R4: share of the crash deficit on rows above the 99th percentile, pct": R(100 * d[hi & crash].sum() / d[crash].sum(), 1), "R4: above the 99.9th percentile, mean log multiplier of the trees less the rule's": R(np.nanmean(lt[top]) - lr[top].mean(), 4) if top.any() else None, "R4: 50th to 90th, the same": R(np.nanmean(lt[mid59]) - lr[mid59].mean(), 4),
                  "R4: below the 90th percentile, trees less the rule, points and two statistics": P3(d, lo), "R4: above the 99th percentile, trees less the rule, points and two statistics: all years; outside the crash": [P3(d, hi), P3(d, hi & calm)], "rows where the trees' quantile is not below the mean (left out of the log multipliers)": int((~okq).sum())}
            zl = np.r_[np.nan, z_[:-1]]; zl[cut[:-1]] = np.nan; az = np.abs(zl); C_["rows by the size of yesterday's standardised return on this scale (percentiles over the estimation rows)"] = table(az[m], np.quantile(az[pre & np.isfinite(az)], QS[3:]), ("below the 50th percentile", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th"))[0]
            C_["rows by the trees' own log multiplier (percentiles over the scored rows, the only rows on which it is stored)"] = table(lt, np.nanquantile(lt, QS), NMS, okq)[0]; e["C. where the trees stop"] = C_
            # D. the echo
            z2 = ((yt - mt) / st) ** 2; BINS = (("days 2 to 5 after the last reaction day", (sincet >= 2) & (sincet <= 5)), ("days 6 to 10", (sincet >= 6) & (sincet <= 10)), ("days 11 to 21", (sincet >= 11) & (sincet <= 21)), ("days 22 or more", sincet >= 22), ("days 2 to 10", (sincet >= 2) & (sincet <= 10)), ("days 2 to 21", (sincet >= 2) & (sincet <= 21)))
            De = {}
            for tag, base in (("all years", ro), ("outside the crash", ro & calm)):
                lead = lambda mk: 100 * (LO - LT)[mk & base].sum() / LO[mk & base].sum(); Dt = {k: {"share of scored rows, pct": R(100 * (mk & base).mean(), 2), "trees' lead over the scale's own quantile: pct of its loss on those rows; points": [R(lead(mk)), pts(LO - LT, mk & base)], "trees' lead over the pooled quantile, points": pts(LP - LT, mk & base), "the rule's lead over the own quantile, pct of its loss on those rows": R(100 * (LO - LR)[mk & base].sum() / LO[mk & base].sum()), "breach rate of the scale's own quantile, pct": R(100 * (yt <= QO)[mk & base].mean(), 2), "mean squared standardised return": R(z2[mk & base].mean(), 3)} for k, mk in BINS}
                l210, l22 = lead(BINS[4][1]), lead(BINS[3][1]); Dt["ratio of the trees' lead in pct of the scale's own loss, days 2 to 10 over days 22 or more"] = R(l210 / l22, 2) if l22 > 0 else None; Dt["difference of the two leads, pct of own loss"] = R(l210 - l22)
                An, Ad, Bn, Bd = dsum(LO - LT, BINS[4][1] & base), dsum(LO, BINS[4][1] & base), dsum(LO - LT, BINS[3][1] & base), dsum(LO, BINS[3][1] & base); C = CN["63"]; a1 = 100 * (An @ C.T) / (Ad @ C.T); b1 = 100 * (Bn @ C.T) / (Bd @ C.T); rt = np.where(b1 > 0, a1 / np.where(b1 > 0, b1, 1.0), np.nan)
                Dt["block bootstrap (63 days): ratio, 5th and 95th percentile; share of draws in which the lead at 22 days or more is not positive, pct; difference of the leads, 5th and 95th"] = [[pct(rt, 0.05), pct(rt, 0.95)], R(100 * (b1 <= 0).mean(), 1), [pct(a1 - b1, 0.05), pct(a1 - b1, 0.95)]]
                De[tag] = Dt; ECHO[(lab, tag)] = (rt, a1 - b1, {k: (LO - LT)[mk & base].sum() for k, mk in BINS}, (LO - LT)[base].sum())
            e["D. the echo (ordinary days by rows since the stock's last reaction day)"] = De; o[NM[lab]] = e
        gm = {}
        for tag in ("all years", "outside the crash"):
            (rg, dg, bg, tg_), (rm, dm_, bm, tm_) = ECHO[("g", tag)], ECHO[("m", tag)]; fall = 100 * (tg_ - tm_) / tot
            gm[tag] = {"fall from g to m in the trees' lead over the own quantile on ordinary days, points": R(fall), "of which on days 2 to 21 after a report, points and pct of the fall": [R(100 * (bg["days 2 to 21"] - bm["days 2 to 21"]) / tot), R(100 * (bg["days 2 to 21"] - bm["days 2 to 21"]) / (tg_ - tm_), 1)], "by bin, points": {k: R(100 * (bg[k] - bm[k]) / tot) for k in bg},
                       "ratio on g less ratio on m, block bootstrap 5th and 95th percentile": [pct(rg - rm, 0.05), pct(rg - rm, 0.95)], "difference of leads on g less on m, 5th and 95th": [pct(dg - dm_, 0.05), pct(dg - dm_, 0.95)]}
        o["D. the echo, GARCH-t's scale less the model's"] = gm; OUT["level %g%%" % (100 * a)] = o
    fin = finite(OUT)
    if MAXN: lg("code test on %d stocks: every number in the result finite %s; nothing is printed or written" % (MAXN, fin)); sys.exit(0)
    os.makedirs(OUTD, exist_ok=True); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r175/universe.json (every number finite: %s)" % fin)
