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
# Usage: python tools/r175_the_pair_from_the_stored_rows.py
#        (needs r116rows, r127rows_wide and r169rows under data/panels/crsp_universe/; R175_MAXN=40 for a code test)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time
import numpy as np, pandas as pd
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r175"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R175_MAXN", "0")); NB = 200 if MAXN else 2000
WG = np.round(np.arange(0, 1.0001, 0.1), 1); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}
def nw(s):   # statistic of a daily series: mean over its standard error, Bartlett weights on ten lags (r124's convention)
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return s.mean() / math.sqrt(max(v / len(s), 1e-18))
def blocks(nd, blk, nb, rng):   # moving-block bootstrap: nb rows of nd day positions
    nbk = int(math.ceil(nd / blk)); st = rng.integers(0, nd - blk + 1, size=(nb, nbk)); return (st[:, :, None] + np.arange(blk)[None, None, :]).reshape(nb, -1)[:, :nd]
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); S = np.load(os.path.join(UD, "r169rows.npz")); REF = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r169", "universe.json")))
    nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); pre = ~te; n = len(y)
    SCL = {"g": (mu, sig, nu), "m": (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float)), "L": (S["muL"].astype(float), np.sqrt(S["vL"].astype(float)), S["nuL"].astype(float))}
    keep = (nid < MAXN) if MAXN else np.ones(n, bool); kt = keep[te]   # the trees' quantiles are stored on scored rows only
    # days since the stock's last reaction day (rows are consecutive trading days within a stock)
    idx = np.arange(n); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; start = cut[:-1][nid]; last = np.maximum.accumulate(np.where(typ == 0, idx, -1)); since = np.where(last >= start, idx - last, -1)
    day = dd.astype("datetime64[D]"); crash_ = (day >= np.datetime64("2020-02-01")) & (day <= np.datetime64("2020-04-30")); yr_ = day.astype("datetime64[Y]").astype(int) + 1970
    m = te & keep; yt, ddt, nidt, typt, crash, yr, sincet = y[m], dd[m], nid[m], typ[m], crash_[m], yr_[m], since[m]; ro = typt == 2; days = np.unique(ddt); nd = len(days); dpos = np.searchsorted(days, ddt); calm = ~crash
    dsum = lambda v: np.bincount(dpos, weights=v, minlength=nd); cnt = np.bincount(dpos, minlength=nd).astype(float)
    def dm(d, mask=None):   # statistic on daily means over the rows of mask (r124's convention)
        if mask is None: return R(nw(dsum(d) / cnt), 2)
        c = np.bincount(dpos[mask], minlength=nd); ok = c > 0; return R(nw(np.bincount(dpos[mask], weights=d[mask], minlength=nd)[ok] / c[ok]), 2)
    dcrash = np.array([crash[dpos == i][0] for i in range(nd)]) if MAXN else pd.Series(crash).groupby(dpos).first().values; dyr = pd.Series(yr).groupby(dpos).first().values
    OUT = {"universe": "r169's stored rows: 1,830 stocks, scored 2016-2024; nothing estimated again", "predictions_written_before_run": "see the script header (R1-R5)", "stock-days scored": int(m.sum()), "scored days": int(nd), "bootstrap": "moving blocks of 63 trading days (252 as a check), %d draws, seed 0" % NB}
    fin = True
    for li, a in enumerate(AL):
        tot = M.pin(y, mu + sig * M.tq(a, nu), a)[m].sum(); o = {}
        for lab, (mu_, sc, nu_) in SCL.items():
            f_ = S["rule_" + lab].astype(float); z = (y - mu_) / sc; okp = pre & (f_ != 0.0) & np.isfinite(z); qP = float(np.quantile(z[okp], a)); qR = float(np.quantile((z / np.exp(f_))[okp], a))   # pooled over ALL stocks, as in r169, also in the code test
            f = f_[m]; mt, st = mu_[m], sc[m]; qT = S["q_%s_%d" % (lab, li)].astype(float)[kt]; QR = mt + st * np.exp(f) * qR; QP = mt + st * qP; QO = mt + st * M.tq(a, nu_[m])
            pin = lambda q: M.pin(yt, q, a); LT, LR, LP, LO = pin(qT), pin(QR), pin(QP), pin(QO); d = LR - LT; pts = lambda v, mask=None: R(100 * (v.sum() if mask is None else v[mask].sum()) / tot)
            if not MAXN:
                want = REF["level %g%%" % (100 * a)]["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][NM[lab]]["trees ahead of the rule with one pooled quantile"]["all days"]; assert abs(pts(d) - want[0]) <= 0.002 and abs(dm(d) - want[1]) <= 0.02, "r169's result file is not reproduced on %s at %g" % (lab, a)
            e = {"the pair (trees less the rule), points and statistic: all days, the crash, outside it": [[pts(d), dm(d)], [pts(d, crash), dm(d, crash)], [pts(d, calm), dm(d, calm)]]}
            # A. combination
            LW = np.array([dsum(pin(w * qT + (1 - w) * QR)) for w in WG]); cur = 100 * (LW[0][None, :] - LW).sum(1) / tot; LC = pin(0.5 * qT + 0.5 * QR); iw = int(np.argmin(LW.sum(1)))
            byy = lambda v: {str(k): pts(v, yr == k) for k in range(2016, 2025)}; cR, cT = LR - LC, LT - LC
            A = {"loss of w T + (1 - w) R, points ahead of R, w = 0, 0.1, ..., 1": [R(x) for x in cur], "weight on the trees that minimises the nine-year loss": float(WG[iw]),
                 "equal weight ahead of R: points, statistic; by year; years ahead of nine; the crash; outside it": [[pts(cR), dm(cR)], byy(cR), int(sum(v > 0 for v in byy(cR).values())), [pts(cR, crash), dm(cR, crash)], [pts(cR, calm), dm(cR, calm)]],
                 "equal weight ahead of T: points, statistic; by year; years ahead of nine; the crash; outside it": [[pts(cT), dm(cT)], byy(cT), int(sum(v > 0 for v in byy(cT).values())), [pts(cT, crash), dm(cT, crash)], [pts(cT, calm), dm(cT, calm)]]}
            rng = np.random.default_rng(0); BW = {}
            for blk in (63, 252):
                bi = blocks(nd, min(blk, nd), NB, rng); wb = WG[np.argmin(LW[:, bi].sum(2), axis=0)]; BW[str(blk)] = {"5th and 95th percentile of the best weight": [R(np.quantile(wb, 0.05), 2), R(np.quantile(wb, 0.95), 2)], "share of draws with best weight 0, 1, pct": [R(100 * (wb == 0).mean(), 1), R(100 * (wb == 1).mean(), 1)]}
                dd_ = dsum(d); db = dd_[bi].sum(1) * 100 / tot; dc = np.where(dcrash, 0.0, dd_)[bi].sum(1) * 100 / tot; BW[str(blk)]["E. the pair, 5th and 95th percentile of the bootstrap: all days, outside the crash"] = [[R(np.quantile(db, 0.05)), R(np.quantile(db, 0.95))], [R(np.quantile(dc, 0.05)), R(np.quantile(dc, 0.95))]]
            A["bootstrap, by block length in days"] = BW
            gy = []; ew = []
            for k in range(2019, 2025):
                tr = dyr < k; ap = dyr == k; w_ = int(np.argmin(LW[:, tr].sum(1))); gy.append(LW[w_, ap].sum()); ew.append(dsum(LC)[ap].sum())
            A["weight chosen each year from the scored years before it, 2019-2024: points ahead of the equal weight"] = R(100 * (sum(ew) - sum(gy)) / tot)
            se = abs(pts(d) / dm(d)) if dm(d) != 0 else float("nan"); A["E. standard error of the nine-year pair, points, and the lead detected with 80% power at the 5% level (2.8 standard errors)"] = [R(se), R(2.8 * se)]
            e["A. combination"] = A
            # B. weighting
            ds = d / st; sr = LR / st; byst = pd.DataFrame({"n": nidt, "T": LT, "R": LR, "Tc": np.where(calm, LT, 0.0), "Rc": np.where(calm, LR, 0.0)}).groupby("n").sum()
            e["B. weighting"] = {"loss in units of scale, trees ahead of the rule, pct of the rule's loss and statistic: all days, the crash, outside it": [[R(100 * ds.sum() / sr.sum()), dm(ds)], [R(100 * ds[crash].sum() / sr.sum()), dm(ds, crash)], [R(100 * ds[calm].sum() / sr.sum()), dm(ds, calm)]],
                                 "stocks for which the trees have the lower nine-year loss, pct: all days, outside the crash": [R(100 * (byst["T"] < byst["R"]).mean(), 1), R(100 * (byst["Tc"] < byst["Rc"]).mean(), 1)], "median over stocks of the trees' loss over the rule's, less one, pct: all days, outside the crash": [R(100 * (byst["T"] / byst["R"] - 1).median()), R(100 * (byst["Tc"] / byst["Rc"] - 1).median())], "stocks": int(len(byst))}
            # C. where the trees stop
            fp = f_[okp]; th = np.quantile(fp, [0.5, 0.9, 0.99, 0.999]); bn = np.searchsorted(th, f); lab_b = ("below the 50th percentile", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th"); zq = (qT - mt) / st; okq = zq < 0; lt = np.where(okq, np.log(np.where(okq, zq / qP, 1.0)), np.nan); lr = f + math.log(qR / qP)
            Cb = {lab_b[b]: {"share of scored rows, pct": R(100 * (bn == b).mean(), 2), "share of crash rows, pct": R(100 * (bn == b)[crash].mean(), 2), "mean log multiplier: the trees, the rule": [R(np.nanmean(lt[bn == b]), 4), R(lr[bn == b].mean(), 4)], "trees less the rule, points and statistic: all years": [pts(d, bn == b), dm(d, bn == b)], "in the crash, points": pts(d, (bn == b) & crash), "outside the crash, points": pts(d, (bn == b) & calm)} for b in range(5)}
            hi = bn >= 3; lo = bn <= 1; Cb["above the 99th percentile: trees less the rule, points and statistic; share of the crash deficit on those rows, pct"] = [[pts(d, hi), dm(d, hi)], R(100 * d[hi & crash].sum() / d[crash].sum(), 1)]; Cb["below the 90th percentile: trees less the rule, points and statistic"] = [pts(d, lo), dm(d, lo)]; Cb["rows where the trees' quantile is not below the mean (left out of the mean log multiplier)"] = int((~okq).sum())
            e["C. where the trees stop (rows by the place of x'b in its distribution before 2016)"] = Cb
            # D. the echo
            if lab in ("g", "m", "L"):
                BINS = (("days 2 to 5 after the last reaction day", (sincet >= 2) & (sincet <= 5)), ("days 6 to 10", (sincet >= 6) & (sincet <= 10)), ("days 11 to 21", (sincet >= 11) & (sincet <= 21)), ("days 22 or more", sincet >= 22), ("days 2 to 10", (sincet >= 2) & (sincet <= 10)))
                lead = lambda mk: 100 * (LO - LT)[mk & ro].sum() / LO[mk & ro].sum(); De = {k: {"share of scored rows, pct": R(100 * (mk & ro).mean(), 2), "trees' lead over the scale's own quantile, pct of its loss on those rows": R(lead(mk)), "the rule's lead, the same": R(100 * (LO - LR)[mk & ro].sum() / LO[mk & ro].sum()), "breach rate of the scale's own quantile, pct": R(100 * (yt <= QO)[mk & ro].mean(), 2)} for k, mk in BINS}
                De["ratio of the trees' lead per row, days 2 to 10 over days 22 or more"] = R(lead(BINS[4][1]) / lead(BINS[3][1]), 2); e["D. the echo (ordinary days by trading days since the stock's last reaction day)"] = De
            fin = fin and bool(np.isfinite(LW).all() and np.isfinite(d).all() and np.isfinite(cur).all()); o[NM[lab]] = e
        OUT["level %g%%" % (100 * a)] = o
    if MAXN: lg("code test on %d stocks: every number finite %s; nothing is printed or written" % (MAXN, fin)); sys.exit(0)
    os.makedirs(OUTD, exist_ok=True); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r175/universe.json")
    for lv in ("level 2.5%", "level 1%"): lg("%s, scale L: %s" % (lv, json.dumps(OUT[lv][NM["L"]])[:5000]))
