# r180: pending takeovers. What part of the lead of the trees, and of the kinked rule, over the rule in ordinary
# times sits on stock-days on which a takeover of the stock has been announced and is pending, and what is left of
# the trees' lead when both sides are told that a deal is pending.
#
# The question. The trees narrow the quantile most on rows with a high scale, a very high 21-day standard deviation
# of the standardised return z, a low five-day mean of |z|, a few days after a shock to the one stock (block G of
# r172, Section 94 of the results note), and the kinked rule narrows there as far as they do. That is what a stock
# looks like after a takeover of it has been announced: one large return, and then a price held near the offer
# while the scale is still inflated. A pending takeover is public and dated. If the lead sits there, what the
# flexible form learned from past returns is the trace of an event that a conventional form can be told.
#
# Design.
# The deals. data/panels/crsp_universe/takeovers.pkl, written by code/panels/download_takeover_dates.py: deals of
# SDC Platinum that seek control of one of the stocks, announced 2004 to 2025, linked by the historical CUSIP in
# force on the announcement date. Only its rows marked public are used: a named buyer, and something more than a
# rumour in the history on the announcement date. Neither that mark nor anything here reads the final status.
# The flag. Announcement dates have no time of day, so the first session that could react is the announcement date
# or the next trading day of the stock. Those one or two rows have a cell of their own, "announcement days". A row
# is "pending" from the trading day after them until the completion or the withdrawal of the deal or the last
# trading day of the stock. A completion or a withdrawal ends the flag on the first row dated after it, so that
# the flag of a row uses only what was dated before that row. No deal is flagged for more than 500 trading days
# after its announcement. This holds for every deal and not only for those never resolved, because on day 501
# nobody knows whether a deal will be resolved; the result file counts the deals that it cuts. Where a second bid
# is announced while a first is pending the row stays pending, so that the announcement of the day does not enter.
# Everything else is "all other rows". A deal that the table misses stays there as well: of the scored stocks that
# CRSP delists by merger up to 2025, 93% have a linked public announcement.
# Cells: pending, announcement days, all other rows; they divide the scored rows, and beside them all rows.
#
# Block A, no fits. The stored forecasts of r172 (r172rows_0.npz and r172rows_1.npz) on r172's rows, 2016 to 2024,
# and for 2025 the trees of r171 and the forms of r179 (r171rows.npz, r179rows.npz). Scale L (the model with a
# leverage term) is read; g (GARCH-t) and m (the model) are description. Forecasts: the trees (T), the rule with one
# pooled quantile (R), the kinked rule by least squares (K1) and fitted by the quantile loss (KQ). Pairs: T ahead
# of R, K1 ahead of R, T ahead of K1, KQ ahead of R, T ahead of KQ. Also the share of rows pending, by year;
# breach rates; mean log multipliers (the log of a forecast's standardised quantile over the plain pooled
# quantile; rows on which the trees' quantile is not below the mean are left out); and, of the rows in r172's
# three lowest bins by the trees' own log multiplier (the lowest 0.1%, 0.1% to 1%, 1% to 10%), the share pending.
# Block B, both sides told, scale L, estimated on the stock-days before 2016 on which every input is present, on
# r171's stored rows (the scale in double precision), and applied unchanged to 2016-2024 and to 2025:
#   the told rule         r169's regression of log|z| on its seven terms with two more, the pending flag and its
#                         product with the log scale less its mean; then one pooled quantile of z over the
#                         exponential of the fit on the pending rows and one on all others;
#   the told kinked rule  the same two terms added to the splines of r172's kinked rule, the knots unchanged, and the
#                         same two pooled quantiles;
#   the told trees        r169's function, its settings and its seed, with the flag as a sixth input.
# The rule, the kinked rule and the trees without the flag are fitted beside them by the same functions on the same
# rows, so that a told form and its untold form differ in the flag alone. Pairs: told trees ahead of the told rule;
# told trees ahead of the told kinked rule; each told form ahead of its untold form; and the untold pairs. Slopes of
# the combined loss w (told trees) + (1 - w) (told rule) at w = 0 and at w = 1, r175's definition.
# One limit belongs to the design. Every stock of r116 is listed until December 2017 at least, so that no stock
# acquired before then is among them. The pending rows before 2016 therefore come from deals that failed or that
# left the stock listed: of the 134 public deals announced before 2016, 108 were withdrawn, 25 were completed with
# the stock still listed and one has no recorded end. They give 12,176 pending rows on 107 stocks, 0.26% of the
# stock-days before 2016. What the forms are told about a pending deal is learned from those, and on scored rows
# most deals are completed.
#
# Units. Positive means that the first-named forecast has the lower loss. A cell holds [points; statistic on daily
# means over the rows of the cell; statistic on daily sums over all scored days of the sample, a day with no row of
# the cell counting as zero], as in r172. Points are points of GARCH-t's loss over all scored days of the sample, so
# that the three cells add up to all rows. Periods: all days, the crash (February to April 2020), all other days,
# and by year; 2025 has one. Samples: 2016-2024 on all stocks, on the stocks with rows in 2025 and on those without,
# each in points of its own loss; and 2025. Statistics are null on fewer than thirty days or without a positive
# variance estimate; every null is counted when it is made. Ratios are computed from unrounded sums.
#
# Order of work and checks. (1) The flags are made, and an experiment on the deal table: cut at a date, with every
# deal announced on or after it removed and every completion or withdrawal dated on or after it blanked, the table
# must give the same pending flag on every row up to and including that date, at five dates. (2) Block B is
# estimated; on a full run the rule and the kinked rule must be those r171 and r179 stored (1e-9). (3) An experiment
# on 40 stocks: the estimation is run again with every return from 2016 on changed, with every return from July 2025
# on changed, with the deal table cut at 2016, and with every return before 2016 changed. In the first three every
# estimated number, every pending flag before 2016 and every standardised quantile on a row before the change or
# first in it must be bit for bit the same (the third is compared on estimates only); in the fourth the estimates
# must move. The scales are r171's stored ones and are not built again there; r171's own experiment covers them. (4)
# The cells, the forecasts of block B and the estimates are stored in data/panels/crsp_universe/r180rows.npz before
# any loss is computed, read back, and every table is made from the stored rows. (5) The result file is written. (6)
# Then the assertions: the untold pairs on all rows must be r172's (points within 0.0011, statistics within 0.011,
# on three scales; r172 stored its forecasts in single precision), the trees' bins must be r172's, the figures of
# 2025 must be r179's within the same, the sample of stocks with rows in 2025 must be r179's on L (points within
# 0.0021 and statistics within 0.021, and for KQ 0.0051 and 0.21, because r179 scored its own fits on the scale in
# double precision), and the untold pairs of block B must be r172's within 0.0011 and 0.011. The last statement
# walks the whole result and asserts that every number is finite.
#
# Known when this was written (2027-01-01). The part that is fact; what else was known is the author's to add.
# From Sections 89, 90, 92 and 93: the rule does not contain the trees (slope of the loss at the rule's end,
# statistic -2.3 over the nine years on L at 2.5%, -14.8 outside the crash); the crash deficit of the trees is four
# days of March 2020 and no cause of it is named; equal loss is not containment; the difference between the trees
# and the rule cannot yet be assigned to form or to target.
# r172's result file, 2016-2024, all 1,830 stocks, L, points with the statistic on daily sums, in the order all
# days, the crash, all other days. At 2.5%: T ahead of R 0.023 (0.07), -0.388 (-1.17), 0.411 (5.68); K1 ahead of R
# 0.036 (0.13), -0.327 (-1.17), 0.363 (9.35); T ahead of K1 -0.013 (-0.13), -0.061 (-0.88), 0.048 (0.66); KQ ahead of
# R 0.143 (0.55), -0.275 (-1.09), 0.418 (7.03); T ahead of KQ -0.120 (-1.23), -0.113 (-1.25), -0.006 (-0.18). Mean log
# multiplier in the lowest bin (0.1%), the next (0.1% to 1%) and the third (1% to 10%) by the trees' own: the trees
# -0.88, -0.40, -0.11; the rule -0.25, -0.14, -0.07; the kinked rule -0.82, -0.42, -0.14.
# r179's result file (results/paper/diagnostics/r179/universe.json), 2016-2024 on the 1,382 stocks with rows in 2025,
# L, 2.5%, outside the crash: K1 leads R by 0.217 points (statistic 5.82) against 0.363 on all 1,830, and T leads K1
# by 0.184 (2.49) against 0.048. T leads R by 0.401 (5.77) against 0.411. So the stocks that have left the universe
# by 2025 carry much of the kinked rule's lead over the rule, while the trees' lead over the rule is nearly the same
# without them. Of the 448 stocks that left, CRSP delists 370 by merger.
# From the download, on returns and dates only and on no loss: the largest absolute return of the 251 trading days
# that end on the trading day after the announcement falls on the announcement day or the next for 47.5% of the 722
# announcements with enough earlier returns (0.8% by chance).
# The code test (R180_MAXN=40) prints counts, times and whether each check holds. Its rows and its result go to a
# temporary folder that is removed. No loss, pair, breach rate or multiplier by pending status had been computed on
# any stock outside such a test, and none was printed or looked at, when this was written.
# Also known when the predictions were written: the whole result files of r172, r177 and r179, and, from r179's stored
# rows, that on the 448 stocks without rows in 2025 the kinked rule leads the rule outside the regime by about 1.1% of
# GARCH-t's loss and leads the trees by about 0.5%. The question of this script was asked because of that split, so the
# split itself is no evidence for the answer. I had seen no figure by pending status, and not the share of scored rows
# that are pending.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN.
# Scale L, 2.5%, 2016-2024 on all stocks, outside the crash, in points with the statistic on daily sums, unless said.
#  W1  (K1) Between 1.0% and 3.0% of the scored rows are pending.
#  W2  (K4) Pending rows are between 20% and 75% of the trees' lowest bin (0.1%), between 10% and 45% of the next (0.1%
#      to 1%) and between 2% and 12% of the third (1% to 10%).
#  W3  (K2) The kinked rule ahead of the rule on pending rows: between 0.05 and 0.25, with a statistic above 3; on all
#      other rows it keeps between 0.12 and 0.30. So between a fifth and two thirds of its 0.363 sits on pending rows.
#  W4  (K2) The trees ahead of the rule on pending rows: between 0.03 and 0.18, with a statistic above 3; on all other
#      rows between 0.22 and 0.38, with a statistic above 4. So most of the trees' lead is not pending takeovers.
#  W5  (K2) The trees are behind the kinked rule on pending rows (between -0.15 and 0.00) and ahead of it on all other
#      rows (between 0.05 and 0.22).
#  W6  (K2) On the stocks with rows in 2025 the kinked rule's lead on all other rows is within 0.08 of the same figure on
#      the stocks without rows in 2025: what separated the two kinds of stock is mostly the deals. I hold this at evens.
#  W7  (K2) In the crash the cell of pending rows carries less than 0.05 points in size of any pair: the deficits of the
#      crash are not takeovers.
#  W8  (K3) GARCH-t is breached at 2.5% on fewer than 1.2% of pending rows, and the rule, the kinked rule and the trees
#      each on fewer than 2.5%. The mean log multiplier on pending rows is lower for the trees and for the kinked rule
#      than for the rule.
#  W9  (K5) Told against untold. The told rule is ahead of the rule on pending rows, between 0.02 and 0.25; the told trees
#      are ahead of the trees on pending rows, between -0.02 and 0.12. The gain of the rule is the larger of the two.
#  W10 (K5) The told trees ahead of the told rule, all rows: between 0.22 and 0.40, with a statistic above 4. Telling both
#      sides takes away between 0.02 and 0.18 of the 0.411.
#  W11 (K6) The slope at the told rule's end stays negative with a statistic below -5: told of the deals, the rule still
#      does not hold what the trees hold.
#  W12 (2025) The share of pending rows is between 1% and 4%, and the kinked rule's lead on pending rows is positive.
#  Not predicted: the scales g and m, the 1% level, the announcement days, and the told numbers themselves.
#
# Thresholds, fixed before the run.
# The statistic is the one on daily sums; every comparison is made on the figures as printed.
#  D1  "Takeovers are a part of the lead" of a form over the rule: its lead on pending rows outside the crash has a statistic
#      of 2 or more and is a tenth or more of its lead on all rows. "Most of the lead": half or more, with the same.
#  D2  "The lead is not only takeovers": its lead on all other rows outside the crash is 0.10 points or more with a
#      statistic of 2 or more.
#  D3  "Being told matters": the told trees' lead over the told rule outside the crash is smaller than the untold pair's
#      by 0.05 points or more. The difference has no statistic of its own in the file, and none is claimed for it.
#
# How it will be read.
# Scale L at 2.5% on 2016-2024, all stocks, outside the crash, is read; everything else is description. Each of D1 to D3 is
# answered by its definition and by nothing else.
# If D1 holds for the trees, the paper may say that one thing the trees learned from past returns alone is the trace of a
# public event, the announced takeover, with its size; and if D2 holds as well, that this is not the whole of it. If D1
# fails for the trees, the guess of Section 97 is reported as wrong for them, whatever it is for the kinked rule. If D3
# holds, part of what flexibility brought was information that a conventional form can be given; if it fails, either the
# trees' lead is elsewhere or the 134 deals before 2016, nearly all of which failed, teach the told forms the wrong thing,
# and this run cannot say which.
# A lead on pending rows is not shown to be caused by the deal: the flag marks a state in which one large return has been
# followed by a pinned price, and a form without the flag sees the same returns. The split of the stocks by whether they
# have rows in 2025 uses what was known only afterwards and is description.
#
# Quantities to predict, with their keys in results/paper/diagnostics/r180/universe.json. <lev> is "level 2.5%" or
# "level 1%"; the samples are "2016-2024, all stocks", "2016-2024, the stocks with rows in 2025", "2016-2024, the
# stocks without rows in 2025" and "2025"; the cells "pending", "announcement days", "all other rows", "all rows"; the
# periods "all days", "the crash", "all other days", "by year".
#   K1  the share of scored rows pending: "scored rows by cell" / sample / cell / period / "pct of rows".
#   K2  the leads by cell: <lev> / "A. the stored forecasts by cell" / "the model with a leverage term" / sample /
#       "pairs" / "the trees ahead of the rule" (or "the kinked rule ahead of the rule", "the trees ahead of the
#       kinked rule", "the kinked rule fitted by the quantile loss ahead of the rule", "the trees ahead of the kinked
#       rule fitted by the quantile loss") / cell / period.
#   K3  breach rates and mean log multipliers by cell: the same place / "breach, pct" or "mean log multiplier" /
#       forecast / cell / period.
#   K4  who is in the trees' lowest bins: the same scale / "the trees' lowest bins" / sample ("2016-2024, all stocks" or
#       "2025") / bin / "pending, pct of the bin's rows".
#   K5  the told pairs: <lev> / "B. both sides told" / sample / "pairs" / "the told trees ahead of the told rule" (or
#       "the told trees ahead of the told kinked rule", "the told rule ahead of the rule", "the told kinked rule ahead
#       of the kinked rule", "the told trees ahead of the trees") / cell / period.
#   K6  the slopes: the same place / "slopes of the combined loss, the told trees first and the told rule second" /
#       "at w = 0 (the second forecast's end)" or "at w = 1 (the first forecast's end)" / cell / period.
#   K7  the told numbers: "estimated before 2016" / "pending rows before 2016 in the fits" and "the told rule" (the
#       coefficient on the flag and on its product with the log scale, and the two pooled quantiles).
#
# Code test: R180_MAXN=40 R180_WORKERS=2 keeps 40 stocks, half of them the first with a pending row before 2016, so
# that the told forms can be estimated. Comparisons with the result files of 1,830 stocks are then made and not
# enforced. R180_MAXN below 0 or above 300 is refused, and a full run is refused while a placeholder is left.
# Usage: python tools/r180_pending_takeovers.py
#        (needs takeovers.pkl, r116rows, r127rows_wide, r169rows, r171rows, r172rows_0, r172rows_1 and r179rows under
#        data/panels/crsp_universe/, the result files of r172 and r179, and gcc. R180_WORKERS sets the worker
#        processes, default 2. python -O is refused, because the checks are assertions.)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, tempfile, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M                                  # pin and tq
import r169_what_the_learner_learns as W9                          # feat, design, fit_job (the trees: settings and seed), FLOOR, RULE
import r171_learners_in_2025_and_on_expected_shortfall as Y1       # walk
import r172_the_rule_and_the_trees_like_for_like as K2             # rule, kinked, trans, basis, nw, dump and its names
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXTEST, NEXP, CAPD = 300, 40, 500; MARK = "PLACEHOLDER FOR THE " + "AUTHOR"
_m = os.environ.get("R180_MAXN", "0").strip(); MAXN = int(_m) if _m.isdigit() else -1; NW = int(os.environ.get("R180_WORKERS", "2")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
NM = {"L": "the model with a leverage term", "g": "GARCH-t", "m": "the model"}; TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": "trees on the scale of the model with a leverage term"}
SH = {"G": "GARCH-t", "S": "the scale's own Student-t", "P": "one pooled quantile", "R": "the rule", "K1": "the kinked rule", "KQ": "the kinked rule fitted by the quantile loss", "T": "the trees", "R+": "the told rule", "K1+": "the told kinked rule", "T+": "the told trees"}
PA = (("T", "R"), ("K1", "R"), ("T", "K1"), ("KQ", "R"), ("T", "KQ")); PB = (("T+", "R+"), ("T+", "K1+"), ("R+", "R"), ("K1+", "K1"), ("T+", "T"), ("T", "R"), ("T", "K1"), ("K1", "R")); pname = lambda a, b: "%s ahead of %s" % (SH[a], SH[b])
CELLS = (("all rows", (0, 1, 2)), ("pending", (0,)), ("announcement days", (1,)), ("all other rows", (2,))); PENDING, ANN, OTHER = 0, 1, 2
P24, P24S, P24N, P25 = "2016-2024, all stocks", "2016-2024, the stocks with rows in 2025", "2016-2024, the stocks without rows in 2025", "2025"; P3 = ("all days", "the crash", "all other days")
KA, KB, KP, KBR, KLM, KSL, KBIN = "A. the stored forecasts by cell", "B. both sides told", "pairs", "breach, pct", "mean log multiplier", "slopes of the combined loss, the told trees first and the told rule second", "the trees' lowest bins"
BYROW = ("rule_f", "k1_f", "told_rule_f", "told_k1_f", "t_z_", "told_t_z_", "fin"); NUL = {"a cell with no row": 0, "a statistic on fewer than thirty days or without a positive variance estimate": 0}
def null(j): NUL[list(NUL)[j]] += 1; return None   # every null of the result is made here
def marks():   # header lines that still hold the words which mark what the author has to write
    with open(os.path.abspath(__file__)) as fh: return [i + 1 for i, l in enumerate(fh) if l.startswith("#") and MARK in l]
def same(a, b): a, b = np.asarray(a), np.asarray(b); return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()   # bit for bit
def changed(y, rows): x = y.copy(); x[rows] = 0.01 - 2.5 * x[rows][::-1]; return x   # r179's: 0.01 less 2.5 times the returns of the same rows in reverse order
def deals(names):   # the public deals of the stocks of this run: stock number, announcement and end (the first of completion and withdrawal; a far date if neither) in days since 1970. The status is not read
    t = pd.read_pickle(os.path.join(UD, "takeovers.pkl")); t = t[t.public]; pos = {int(p): i for i, p in enumerate(names)}; t = t[t.permno.isin(pos)]; iso = lambda s: s.values.astype("datetime64[D]").astype("int64")
    end = t[["dateeff", "datewith"]].min(axis=1); return np.column_stack([t.permno.map(pos).values.astype(np.int64), iso(t.dateann), np.where(end.isna(), FAR, iso(end.fillna(pd.Timestamp("1970-01-01"))))])
FAR = 10 ** 6
def flags(dl, dd, cut, days):   # the cell of every row. dl: rows of deals(); dd: date by row; cut: where each stock's rows start; days: the trading days of the universe
    pend = np.zeros(len(dd), bool); ann = np.zeros(len(dd), bool); capped = 0
    for i, A, E in dl:
        s, e = int(cut[i]), int(cut[i + 1]); d = dd[s:e]; k = int(np.searchsorted(d, A, "right")); j = k   # k: the stock's first row dated after the announcement
        if k > 0 and d[k - 1] == A: ann[s + k - 1] = True
        if k < len(d) and (k > 0 or d[0] - A <= 10): ann[s + k] = True; j = k + 1   # a stock whose rows begin long after the announcement has no announcement day here
        pc = int(np.searchsorted(days, A, "right")) - 1 + CAPD; last = days[pc] if pc < len(days) else FAR; stop = int(np.searchsorted(d, min(E, last), "right")); capped += int(E > last and len(d) > 0 and d[-1] > last)
        if stop > j: pend[s + j:s + stop] = True
    return np.where(pend, PENDING, np.where(ann, ANN, OTHER)).astype(np.int8), capped
def cutdeals(dl, D): x = dl[dl[:, 1] < D].copy(); x[x[:, 2] >= D, 2] = FAR; return x   # what the table held before day D
def pick(n, cut, mark):   # n stocks: half of them the first with a marked row, the others the first of the rest
    has = np.add.reduceat(mark.astype(np.int64), cut[:-1]) > 0; a = np.flatnonzero(has)[:n // 2]; return np.sort(np.r_[a, np.setdiff1d(np.arange(len(has)), a)[:n - len(a)]])
def told(make, X5, z, ok, fin, te, pend, direct):   # least squares of the floored log|z| on a form's columns with the flag and its product with the log scale less its mean, then a pooled quantile on the pending rows and one on the others
    io, lz = np.flatnonzero(ok), np.log(np.maximum(np.abs(z), W9.FLOOR)); CH = K2.CHUNK; G = 0.0; g = 0.0
    def cols(i): B, u = make(X5[i]); p = pend[i].astype(float); return np.column_stack([B, p, p * u])
    for s in range(0, len(io), CH): i = io[s:s + CH]; B = cols(i); G = G + B.T @ B; g = g + B.T @ lz[i]
    sc = np.sqrt(np.diag(G) / len(io)); assert (sc > 0).all(), "a column of a told form is zero on the estimation rows"; b = np.linalg.lstsq(G / np.outer(sc, sc) / len(io), g / sc / len(io), rcond=1e-12)[0] / sc
    on = lambda ix: np.concatenate([cols(ix[s:s + CH]) @ b for s in range(0, len(ix), CH)]); fo = on(io); c = float(fo.mean()); it = np.flatnonzero(te & fin); f = np.zeros(len(z)); f[it] = on(it) - c; zs = z[io] / np.exp(fo - c); p = pend[io]
    dev = float(np.abs(cols(io) @ np.linalg.lstsq(cols(io), lz[io], rcond=None)[0] - fo).max()) if direct else None   # code test: the same fit on the whole design
    return dict(b=b, c=np.array([c]), f=f[te], q=np.array([[np.quantile(zs[p], a), np.quantile(zs[~p], a)] for a in AL]), mse=float(np.mean((lz[io] - fo) ** 2)), dev=dev)
def estimate(y, te, cut, mu, sc, pend, nwk, direct=False):   # everything block B estimates, from rows before 2016 on which every input is present; exponents and standardised quantiles on the scored rows
    pre = ~te; W9.G.update(S=cut, y=y, SC={"L": (mu, sc)})
    with Pool(nwk) as pool: F = np.concatenate([o["L"] for o in pool.map(W9.feat, range(len(cut) - 1), chunksize=4)])
    for k_ in ("S", "y", "SC"): W9.G.pop(k_, None)
    X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar, ru = K2.rule(X5, z, fin, ok, te, (W9.FLOOR,)); r_ = ru[W9.FLOOR]; k_ = K2.kinked(X5, z, fin, ok, te, lbar, False); KT = k_["KT"]; npend = int((ok & pend).sum())
    assert npend >= 200, "fewer than 200 pending rows before 2016"
    def mr(X): D = W9.design(X, lbar); return D, D[:, 1]
    def mk(X): U = K2.trans(X, lbar); return K2.basis(U, KT, None), U[:, 0]
    tr, tk = (told(m_, X5, z, ok, fin, te, pend, direct) for m_ in (mr, mk)); assert tr["mse"] <= r_["mse"] + 1e-10 and tk["mse"] <= k_["mse"] + 1e-10, "on the estimation rows a told form fits worse than its untold form"
    qa = lambda q: np.array([q[a] for a in AL]); E = dict(rows=np.array([int(ok.sum()), npend]), lbar=np.array([lbar]), fin=fin[te], q_plain=np.array([np.quantile(z[ok], a) for a in AL]), rule_b=r_["b"], rule_f=r_["ft"], rule_q=qa(r_["q"]), k1_b=k_["b"], k1_f=k_["ft"], k1_q=qa(k_["q"]), knots=np.array([x for kt in KT for x in kt]), nknots=np.array([len(kt) for kt in KT]), mse=np.array([r_["mse"], tr["mse"], k_["mse"], tk["mse"]]))
    for nm, t_ in (("told_rule", tr), ("told_k1", tk)): E.update({nm + "_b": t_["b"], nm + "_c": t_["c"], nm + "_f": t_["f"], nm + "_q": t_["q"]})
    X6 = np.column_stack([X5, pend.astype(np.float32)]); W9.POOLS.clear(); W9.POOLS["t"] = (X5[ok], F[ok, 5], X5[te]); W9.POOLS["told_t"] = (X6[ok], F[ok, 5], X6[te]); del X6
    with Pool(min(nwk, 4)) as pool: fits = pool.map(W9.fit_job, [(k, a) for k in ("told_t", "t") for a in AL], chunksize=1)
    W9.POOLS.clear(); E.update({"%s_z_%d" % (k, AL.index(a)): q for k, a, q in fits}); return E, (tr["dev"], tk["dev"])
class Sample:   # scored rows of one sample, with daily sums by cell; figures, statistics and nulls as in r172
    def __init__(self, name, rows, d, cell, full): self.name, self.rows = name, rows; dr = d if rows is None else d[rows]; days = np.unique(d); self.nd = len(days); dy = days.astype("datetime64[D]"); self.g = np.searchsorted(days, dr) * 3 + (cell if rows is None else cell[rows]).astype(np.int64); self.C = np.bincount(self.g, minlength=3 * self.nd).reshape(self.nd, 3).astype(float); cr = (dy >= K2.CR0) & (dy <= K2.CR1); yr = dy.astype("datetime64[Y]").astype(int) + 1970; self.P = [("all days", None)] + ([("the crash", cr), ("all other days", ~cr)] if full else []); self.Y = [(str(j), yr == j) for j in sorted(set(yr.tolist()))] if full else []; self.tot = None; self.gap = 0.0
    def daily(self, v): return np.bincount(self.g, weights=np.asarray(v if self.rows is None else v[self.rows], float), minlength=3 * self.nd).reshape(self.nd, 3)
    def each(self, f):   # f(column set, days) for every cell and period
        return {cn: {**{p: f(list(cs), dk) for p, dk in self.P}, **({"by year": {j: f(list(cs), dk) for j, dk in self.Y}} if self.Y else {})} for cn, cs in CELLS}
    def pair(self, v):
        D = self.daily(v); self.gap = max(self.gap, abs(D.sum() - sum(D[:, j].sum() for j in range(3))) / self.tot)
        def fig(cs, dk):
            s, c = D[:, cs].sum(1), self.C[:, cs].sum(1)
            if dk is not None: s, c = np.where(dk, s, 0.0), np.where(dk, c, 0.0)
            if not c.any(): return null(0)
            on = c > 0; st = [K2.nw(s[on] / c[on]), K2.nw(s)]; return [R(100 * s.sum() / self.tot)] + [null(1) if x is None else x for x in st]
        return self.each(fig)
    def mean(self, v, w=None, scale=1.0, k=2):   # scale times the sum of v over the sum of w (rows, if none), by cell and period
        D = self.daily(v); W = self.C if w is None else self.daily(w); cutd = lambda X, cs, dk: float((X[:, cs] if dk is None else X[dk][:, cs]).sum()); return self.each(lambda cs, dk: null(0) if cutd(W, cs, dk) == 0 else R(scale * cutd(D, cs, dk) / cutd(W, cs, dk), k))
    def share(self, X): return self.each(lambda cs, dk: (lambda Z: null(0) if Z.sum() == 0 else R(100 * Z[:, cs].sum() / Z.sum(), 3))(X if dk is None else X[dk]))
class Check:   # largest differences from another result file
    def __init__(self, tp, ts): self.t = dict(points=tp, statistics=ts, others=0.011); self.d = dict(points=0.0, statistics=0.0, others=0.0); self.n = self.one = 0
    def num(self, k, x, w):
        if x is None and w is None: return
        if x is None or w is None: self.one += 1; return
        self.n += 1; self.d[k] = max(self.d[k], abs(float(x) - float(w)))
    def fig(self, x, w): [self.num(k, u, v) for k, u, v in zip(("points", "statistics", "statistics"), x or [None] * 3, w or [None] * 3)]
    def all(self, x, w):   # a cell by period and by year
        for p in P3: self.fig(x.get(p), w.get(p)) if p in w else None
        for j, v in w.get("by year", {}).items(): self.fig(x["by year"][j], v)
    def ok(self): return self.n > 0 and self.one == 0 and all(self.d[k] <= self.t[k] for k in self.d)
    def report(self): return {"numbers compared": self.n, "largest absolute differences": {k: R(v, 5) for k, v in self.d.items()}, "tolerances": self.t, "null on one side only": self.one, "within the tolerances": self.ok()}
if __name__ == "__main__":
    if not __debug__: sys.exit("r180 stops: the checks of this script are assertions, and python -O switches them off. Nothing was computed.")
    if not 0 <= MAXN <= MAXTEST: sys.exit("r180 stops: R180_MAXN=%s. A code test takes 1 to %d stocks (R180_MAXN=40 R180_WORKERS=2); a full run is started with R180_MAXN unset. Nothing was computed." % (os.environ.get("R180_MAXN"), MAXTEST))
    FULL = not MAXN; PL = marks()
    if FULL and PL: sys.exit("r180 stops: the header of this script still holds %d lines marked '%s' (lines %s). The author completes them and commits them before a full run; R180_MAXN=40 R180_WORKERS=2 runs the code test. Nothing was computed." % (len(PL), MARK, ", ".join(map(str, PL))))
    FJ2, FJ9 = (os.path.join(DIAG, k, "universe.json") for k in ("r172", "r179")); need = [os.path.join(UD, k) for k in ("takeovers.pkl", "r116rows.npz", "r127rows_wide.npz", "r169rows.npz", "r171rows.npz", "r172rows_0.npz", "r172rows_1.npz", "r179rows.npz")] + [FJ2, FJ9]; miss = [os.path.relpath(f, ROOT) for f in need if not os.path.exists(f)]
    if miss: sys.exit("r180 stops: missing %s. Nothing was computed." % ", ".join(miss))
    J2, J9 = json.load(open(FJ2)), json.load(open(FJ9)); Z6, K = np.load(need[1], allow_pickle=True), np.load(need[4]); names = Z6["names"].astype(int); nid, dd, te, is25 = K["nid"].astype(np.int64), K["d"].astype(np.int64), K["te"], K["is25"]; cutall = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)].astype(np.int64); assert len(cutall) - 1 == len(names) == int(nid[-1]) + 1
    assert np.array_equal(nid[~is25], Z6["nid"]) and np.array_equal(dd[~is25], Z6["d"]) and np.array_equal(te[~is25], Z6["te"]) and te[is25].all(), "r171's rows without 2025 are not r116's rows"
    # 1. The flags, on every stock, and the experiment on the deal table
    DL = deals(names); days = np.unique(dd); cell, ncap = flags(DL, dd, cutall, days); day = lambda s: int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int)); CUTS = {}
    for s_ in ("2012-06-29", "2016-01-04", "2018-06-29", "2020-03-16", "2025-01-02"):
        D = day(s_); c2, _ = flags(cutdeals(DL, D), dd, cutall, days); up = dd <= D; CUTS[s_] = [int(up.sum()), bool(np.array_equal((cell == PENDING)[up], (c2 == PENDING)[up])), bool(not np.array_equal((cell == PENDING)[~up], (c2 == PENDING)[~up]))]
    assert all(a and b for _, a, b in CUTS.values()), "a pending flag uses something dated on or after its own day, or the cut does nothing: %s" % CUTS
    lg("%d public deals on %d stocks; flags made on %d stock-days; %d deals cut at %d trading days; with the deal table cut at each of %d dates every pending flag up to that date is unchanged and later ones change: True" % (len(DL), len(np.unique(DL[:, 0])), len(dd), ncap, CAPD, len(CUTS)))
    SEL = pick(MAXN, cutall, (cell == PENDING) & ~te) if MAXN else np.arange(len(names)); inn = np.zeros(len(names), bool); inn[SEL] = True; kp = inn[nid]; kt = kp[te]; k6 = kp[~is25]; k4 = k6[te[~is25]]; take = lambda k: K[k][kp]
    DL = DL[inn[DL[:, 0]]]; DL[:, 0] = np.searchsorted(SEL, DL[:, 0]); nid, dd, te, is25, cell = np.searchsorted(SEL, nid[kp]), dd[kp], te[kp], is25[kp], cell[kp]; N = len(SEL); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)].astype(np.int64); D16 = day("2016-01-01"); assert (dd[te] >= D16).all() and (dd[~te] < D16).all() and (dd[is25] >= day("2025-01-01")).all() and (dd[~is25] < day("2025-01-01")).all()
    y, muL, sL = take("y"), take("muL"), np.sqrt(take("vL")); pend = cell == PENDING; lg("%d stocks, %d stock-days, %d before 2016, %d in 2016-2024, %d in 2025; pending rows before 2016: %d" % (N, len(y), int((~te).sum()), int((te & ~is25).sum()), int(is25.sum()), int((pend & ~te).sum())))
    # 2. Block B is estimated
    E, dev = estimate(y, te, cut, muL, sL, pend, NW, direct=bool(MAXN)); Z9 = np.load(need[7]); TREES = [float(np.abs(E["t_z_%d" % li] - K["zq_%d" % li][kp][te]).max()) for li in (0, 1)]
    if FULL: df = max(float(np.abs(E["rule_f"] - take("rule")[te]).max()), float(np.abs(E["k1_f"] - Z9["k1_f_L"]).max()), float(np.abs(E["k1_q"] - Z9["k1_q_L"]).max()), float(np.abs(E["rule_q"] - Z9["rule_q_L"]).max())); assert df < 1e-9, "the rule and the kinked rule are not the stored ones (%.1e)" % df; lg("r171's stored rule and r179's stored kinked rule found again (largest difference %.1e); the trees fitted again differ from r171's stored trees by at most %.1e" % (df, max(TREES)))
    else: lg("block B estimated on %d stock-days, %d of them pending; the told forms by normal equations agree with least squares on the whole design to 1e-6: %s" % (E["rows"][0], E["rows"][1], max(dev) < 1e-6)); assert max(dev) < 1e-6
    # 3. The experiment on the returns and on the deal table, on 40 stocks
    s4 = pick(min(NEXP, N), cut, pend & ~te); m4 = np.isin(nid, s4); y4, te4, mu4, sL4, p4, d4 = y[m4], te[m4], muL[m4], sL[m4], pend[m4], dd[m4]; n4 = np.searchsorted(s4, nid[m4]); c4 = np.r_[0, np.flatnonzero(np.diff(n4)) + 1, len(n4)].astype(np.int64); base = E if N == len(s4) else estimate(y4, te4, c4, mu4, sL4, p4, NW)[0]
    EST = [k for k in base if not k.startswith(BYROW)]; ROWK = [k for k in base if k.startswith(BYROW)]; dl4 = DL[np.isin(DL[:, 0], s4)].copy(); dl4[:, 0] = np.searchsorted(s4, dl4[:, 0]); p16 = flags(cutdeals(dl4, D16), d4, c4, days)[0] == PENDING; DJ = day("2025-07-01"); EXP = {"stocks": len(s4), "arrays of estimates": len(EST), "arrays by scored row": len(ROWK)}
    for tag, yy, pp, ch in (("every return from 2016 on changed", changed(y4, te4), p4, te4), ("every return from July 2025 on changed", changed(y4, d4 >= DJ), p4, d4 >= DJ), ("the deal table cut at 2016", y4, p16, None), ("every return before 2016 changed", changed(y4, ~te4), p4, ~te4)):
        Ea = estimate(yy, te4, c4, mu4, sL4, pp, NW)[0]; eq = [same(base[k], Ea[k]) for k in EST]
        if tag.startswith("every return before"): mv = [k for k in EST if k not in ("rows", "lbar", "nknots")]; good = all(not same(base[k], Ea[k]) for k in mv); EXP[tag] = {"arrays that must move": len(mv), "all moved": bool(good)}
        elif ch is None: good = all(eq) and same(p16[~te4], p4[~te4]); EXP[tag] = {"estimates bit for bit the same": int(sum(eq)), "pending flags before 2016 the same": bool(good)}
        else: rs = (~ch | (ch & ~np.r_[False, ch[:-1] & (n4[1:] == n4[:-1])]))[te4]; er = [same(base[k][rs], Ea[k][rs]) for k in ROWK]; good = all(eq) and all(er) and bool(ch.any()); EXP[tag] = {"stock-days changed": int(ch.sum()), "estimates bit for bit the same": int(sum(eq)), "arrays by scored row the same before the change and on each stock's first row in it": int(sum(er))}
        assert good, "the experiment failed (%s): %s. Nothing was stored or scored." % (tag, json.dumps(EXP))
    del Ea, base; lg("the experiment on %d stocks passed: %s" % (len(s4), json.dumps(EXP)))
    # 4. Stored before anything is scored, and read back
    TMP = None if FULL else tempfile.TemporaryDirectory(prefix="r180_test_"); ROWF = os.path.join(UD if FULL else TMP.name, "r180rows.npz"); np.savez_compressed(ROWF, d=dd[te], nid=nid[te], is25=is25[te], cell=cell[te], levels=np.array(AL), experiment=np.array(json.dumps([EXP, CUTS])), **E); npre = [int((pend & ~te).sum()), int(len(np.unique(nid[pend & ~te]))), int(((DL[:, 1] < D16)).sum())]; del E
    B = (lambda Zs: {k: Zs[k] for k in Zs.files})(np.load(ROWF)); d, cl, s25 = B["d"], B["cell"], B["is25"]; assert np.array_equal(d, dd[te]) and np.array_equal(cl, cell[te]); lg("cells, forecasts and estimates on %d scored rows stored in %s before scoring and read back" % (len(d), "data/panels/crsp_universe/r180rows.npz" if FULL else "a temporary folder"))
    # 5. The samples. i24, i25: the scored rows of each period
    i24, i25 = np.flatnonzero(~s25), np.flatnonzero(s25); n24 = B["nid"][i24]; has = np.zeros(N, bool); has[B["nid"][i25]] = True; S24 = [Sample(P24, None, d[i24], cl[i24], True), Sample(P24S, np.flatnonzero(has[n24]), d[i24], cl[i24], True), Sample(P24N, np.flatnonzero(~has[n24]), d[i24], cl[i24], True)]; S25 = [Sample(P25, None, d[i25], cl[i25], False)]
    ysc = y[te]; mt, st = muL[te], sL[te]; y6 = Z6["y"][k6].astype(float)[te[~is25]]; assert np.abs(y6 - ysc[i24]).max() < 1e-5; fl = lambda f, k: np.load(need[f])[k][k6].astype(float)[te[~is25]]; MU24 = {"g": Z6["mu"][k6].astype(float)[te[~is25]], "m": fl(2, "mu"), "L": fl(3, "muL")}
    first = cut[:-1]; nuG = take("nuG")[first]; muG, sG = take("muG")[te][i25], take("sigG")[te][i25]; nu25 = {"g": nuG, "m": take("nuM")[first], "L": take("nuL")[first]}; SC25 = {"g": (muG, sG), "m": (take("muM")[te][i25], np.sqrt(take("vM"))[te][i25]), "L": (mt[i25], st[i25])}; n25 = B["nid"][i25]; Z9r = lambda k: Z9[k][kt][i25]
    OUT = {"universe": "the 1,830 stocks of r116; scored 2016-2024 and 2025; every form estimated on stock-days before 2016", "predictions_written_before_run": "see the script header", "signs": "A ahead of B: the loss of B less the loss of A; positive means that A has the lower loss", "a cell holds": "[points of GARCH-t's loss over all scored days of the sample; statistic on daily means over the rows of the cell; statistic on daily sums over all scored days of the sample]; a slope is per unit of weight",
           "the crash": "February to April 2020", "stocks": N, "stocks with rows in 2025": int(has.sum()), "the flag": {"public deals": len(DL), "stocks with one": int(len(np.unique(DL[:, 0]))), "announced by year": {str(a): int(b) for a, b in zip(*np.unique(DL[:, 1].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970, return_counts=True))}, "deals cut at %d trading days (all 1,830 stocks)" % CAPD: ncap, "the deal table cut at a date: rows up to it, every pending flag on them unchanged, later flags changed": CUTS}, "the experiment: no return of the scored period and no later deal date enters an estimate": EXP}
    OUT["scored rows by cell"] = {S.name: {cn: {p: ({"rows": None, "pct of rows": x} if p != "by year" else x) for p, x in v.items()} for cn, v in S.share(S.C).items()} for S in S24 + S25}
    for S in S24 + S25:
        for cn, cs in CELLS:
            for p, dk in S.P: OUT["scored rows by cell"][S.name][cn][p]["rows"] = int(S.C[:, list(cs)].sum() if dk is None else S.C[dk][:, list(cs)].sum())
    co = lambda b, nm: {n_: R(x, 5) for n_, x in zip(nm, b)}; kn = np.split(B["knots"], np.cumsum(B["nknots"])[:-1]); KN = ["constant"] + [x for j in range(5) for x in [K2.KIN5[j]] + ["%s, beyond %.4f" % (K2.KIN5[j], k) for k in kn[j]]]; PT = ["pending", "pending times the log scale less its mean"]; qs = lambda q: {"level %g%%" % (100 * a): {"pending rows": R(q[li, 0], 4), "all others": R(q[li, 1], 4)} for li, a in enumerate(AL)}
    OUT["estimated before 2016"] = {"stock-days in the fits": int(B["rows"][0]), "pending rows before 2016 in the fits": int(B["rows"][1]), "pending rows before 2016, stocks that have one, public deals announced before 2016": npre, "plain pooled quantile at 2.5% and 1%": [R(x, 4) for x in B["q_plain"]], "the rule": co(B["rule_b"], W9.RULE), "the rule's pooled quantile at 2.5% and 1%": [R(x, 4) for x in B["rule_q"]], "the told rule": {"numbers": co(B["told_rule_b"], W9.RULE + PT), "pooled quantiles": qs(B["told_rule_q"])},
                                    "the told kinked rule": {"numbers": co(B["told_k1_b"], KN + PT), "pooled quantiles": qs(B["told_k1_q"])}, "mean squared error of log|z|: the rule, told; the kinked rule, told": [R(x, 7) for x in B["mse"]], "the trees fitted again against r171's stored trees, largest difference at 2.5% and 1%": [R(x, 7) for x in TREES]}
    C72 = {l: Check(0.0011, 0.011) for l in NM}; C79 = {l: Check(0.0011, 0.011) for l in NM}; C7S, C7Q, CB = Check(0.0021, 0.021), Check(0.0051, 0.21), Check(0.0011, 0.011); FIN = []; J9N = {"T": "the trees", "R": "the rule with one pooled quantile", "K1": "the kinked rule", "KQ": "the kinked rule fitted by the quantile loss"}
    for li, a in enumerate(AL):
        lev = "level %g%%" % (100 * a); W = np.load(need[5 + li], allow_pickle=True); wn = {str(k): "q%03d" % i for i, k in enumerate(W["names"])}; get = lambda k: W[wn[k]][k4].astype(float); QG24 = get("GARCH-t"); QG25 = muG + sG * M.tq(a, nuG)[n25]; LG = {P24: M.pin(y6, QG24, a), P25: M.pin(ysc[i25], QG25, a)}; o = {KA: {}, KB: {}}
        for S in S24 + S25: S.tot = float(S.daily(LG[P25 if S.name == P25 else P24]).sum())
        o["GARCH-t's loss by cell, pct of the sample's loss in the period"] = {S.name: S.share(S.daily(LG[P25 if S.name == P25 else P24])) for S in S24 + S25}; o["GARCH-t's loss of the sample, pct of that of all stocks, 2016-2024"] = {S.name: R(100 * S.tot / S24[0].tot, 2) for S in S24[1:]}
        def tables(S, ys, Q, L, LM, okq, pairs): e = {KP: {pname(k1, k2): S.pair(L[k2] - L[k1]) for k1, k2 in pairs}, KBR: {SH[k]: S.mean(ys <= q, None, 100, 2) for k, q in Q.items()}, KLM: {SH[k]: S.mean(v, okq.astype(float), 1.0, 4) for k, v in LM.items()}}; return e
        for l, n0 in NM.items():   # block A
            w = {"P": n0 + K2.PQ, "R": n0 + K2.rn("", K2.FLOORS[0]), "K1": n0 + K2.KN1, "KQ": n0 + K2.KQ1, "T": TN[l]}; Q1 = {"G": QG24, **({} if l == "g" else {"S": get(n0)}), **{k: get(v) for k, v in w.items()}}
            m5, s5 = SC25[l]; qP = float(Z9["q_plain_" + l][li]); f5 = Z9r("fin_" + l); zt = (K["zq_%d" % li][kp][te] if l == "L" else K["zq_%s_%d" % (l, li)][kt])[i25].astype(float); zs = {"P": np.full(len(i25), qP), "R": np.exp(Z9r("rule_f_" + l)) * Z9["rule_q_" + l][li], "K1": np.exp(Z9r("k1_f_" + l)) * Z9["k1_q_" + l][li], "KQ": np.where(f5, Z9r("kq1_z_%s_%d" % (l, li)).astype(float), qP), "T": zt}
            Q2 = {"G": QG25, **({} if l == "g" else {"S": m5 + s5 * M.tq(a, nu25[l])[n25]}), **{k: m5 + s5 * z for k, z in zs.items()}}; e = {}; bins = {}; edges = None
            for SS, ys, Q, mu_ in ((S24, y6, Q1, MU24[l]), (S25, ysc[i25], Q2, m5)):
                L = {k: M.pin(ys, q, a) for k, q in Q.items()}; okq = Q["T"] < mu_; LM = {k: np.where(okq, np.log(np.where(okq, (Q[k] - mu_) / (Q["P"] - mu_), 1.0)), 0.0) for k in ("T", "R", "K1", "KQ")}; FIN += [bool(np.isfinite(v).all()) for v in list(Q.values()) + list(LM.values())]
                for S in SS: e[S.name] = tables(S, ys, Q, L, LM, okq, PA)
                S = SS[0]; lt = LM["T"]; edges = np.quantile(lt[okq], K2.QS8) if edges is None else edges; bn = np.where(okq, np.searchsorted(edges, lt), 99); c_ = cl[i24 if SS is S24 else i25]; bins[S.name] = {}
                for j in range(3):   # r172's three lowest bins; 2025 on the edges of 2016-2024
                    mk = bn == j; n_ = int(mk.sum()); bins[S.name][K2.BIN8[j]] = {"rows": n_, "pct of scored rows": R(100 * n_ / len(mk), 2), **{"%s, pct of the bin's rows" % cn: (R(100 * (c_[mk] == cs[0]).mean(), 2) if n_ else null(0)) for cn, cs in CELLS[1:]}, "the bin's share of all pending rows, pct": (R(100 * (mk & (c_ == PENDING)).sum() / (c_ == PENDING).sum(), 2) if (c_ == PENDING).any() else null(0)), "mean log multiplier": {SH[k]: (R(LM[k][mk].mean(), 4) if n_ else null(0)) for k in LM}}
            e[KBIN] = dict(bins, edges=[R(x, 4) for x in edges[:3]]); o[KA][n0] = e; H = J2[lev]["H. a conventional form with kinks"][n0]; x = e[P24][KP]; C = C72[l]
            C.all(x[pname("T", "R")]["all rows"], J2[lev]["A. like for like on r169's inputs"][n0][K2.PAIR])
            for k, hk in (("K1", "the kinked rule"), ("KQ", K2.KQ1[2:])): C.all(x[pname(k, "R")]["all rows"], H[hk]["ahead of the rule with one pooled quantile"]); C.all(x[pname("T", k)]["all rows"], H[hk]["trees ahead of it"])
            for k, v in w.items(): C.num("others", e[P24][KBR][SH[k]]["all rows"]["all days"], J2[lev]["breach, pct"][v]["all days"])
            for b_, t2 in list(H["rows by the trees' own log multiplier (percentiles over the scored rows)"].items())[:3]: C.num("others", bins[P24][b_]["pct of scored rows"], t2["share of scored rows, pct"]); [C.num("others", bins[P24][b_]["mean log multiplier"][SH[k]], t2["mean log multiplier"][SH[k]]) for k in ("T", "R", "K1")]
            for k1, k2 in PA:
                t9 = J9[lev][n0]["pairs: the first-named forecast ahead of the second"]["%s ahead of %s" % (J9N[k1], J9N[k2])]["all rows"]; C79[l].fig(e[P25][KP][pname(k1, k2)]["all rows"]["all days"], t9["2025"]["all days"][:3])
                if l == "L": (C7Q if "KQ" in (k1, k2) else C7S).all(e[P24S][KP][pname(k1, k2)]["all rows"], {p: ({j: (x_ and x_[:3]) for j, x_ in v.items()} if p == "by year" else v[:3]) for p, v in t9[P24S].items()})
            del Q1, Q2, L, LM
        g_ = np.where(cl == PENDING, 0, 1); zb = {"P": np.full(len(d), B["q_plain"][li]), "R": np.exp(B["rule_f"]) * B["rule_q"][li], "K1": np.exp(B["k1_f"]) * B["k1_q"][li], "T": B["t_z_%d" % li].astype(float), "R+": np.exp(B["told_rule_f"]) * B["told_rule_q"][li][g_], "K1+": np.exp(B["told_k1_f"]) * B["told_k1_q"][li][g_], "T+": B["told_t_z_%d" % li].astype(float)}   # block B
        for SS, ix in ((S24, i24), (S25, i25)):
            ys = ysc[ix]; Q = {k: mt[ix] + st[ix] * z[ix] for k, z in zb.items()}; L = {k: M.pin(ys, q, a) for k, q in Q.items()}; okq = (zb["T"][ix] < 0) & (zb["T+"][ix] < 0); LM = {k: np.where(okq, np.log(np.where(okq, zb[k][ix] / zb["P"][ix], 1.0)), 0.0) for k in zb if k != "P"}; FIN += [bool(np.isfinite(v).all()) for v in list(Q.values()) + list(LM.values())]; dq = Q["T+"] - Q["R+"]
            for S in SS: o[KB][S.name] = dict(tables(S, ys, Q, L, LM, okq, PB), **{KSL: {K2.S0K: S.pair(((ys <= Q["R+"]) - a) * dq), K2.S1K: S.pair(((ys <= Q["T+"]) - a) * dq), "how to read": "d/dw of the loss of w (the told trees) + (1 - w) (the told rule). At w = 0 a negative slope means that weight on the told trees lowers the told rule's loss; at w = 1 a positive slope means that weight on the told rule lowers the told trees' loss."}})
            del Q, L, LM
        x = o[KB][P24][KP]; HL = J2[lev]["H. a conventional form with kinks"][NM["L"]]["the kinked rule"]; CB.all(x[pname("T", "R")]["all rows"], J2[lev]["A. like for like on r169's inputs"][NM["L"]][K2.PAIR]); CB.all(x[pname("K1", "R")]["all rows"], HL["ahead of the rule with one pooled quantile"]); CB.all(x[pname("T", "K1")]["all rows"], HL["trees ahead of it"]); OUT[lev] = o; lg("%s: every table of both blocks made from the stored rows" % lev)
    # 6. The checks, recorded; the result file; then the assertions
    CK = {**{"r172, block A, on " + NM[l]: C72[l] for l in NM}, **{"r179, 2025, on " + NM[l]: C79[l] for l in NM}, "r179, the stocks with rows in 2025, least squares and trees": C7S, "the same, the form fitted by the quantile loss": C7Q, "r172, the untold pairs of block B": CB}; gap = max(S.gap for S in S24 + S25)
    OUT["checks"] = {"against earlier result files (%s)" % ("asserted" if FULL else "not enforced on a subset of stocks"): {k: c.report() for k, c in CK.items()}, "the three cells add up to all rows, largest gap as a share of the loss": gap}; OUT["null cells, by reason"] = dict(NUL); OUT["every forecast is finite"] = all(FIN); OUT["seconds"] = R(time.time() - t0, 0)
    RESF = os.path.join(DIAG, "r180", "universe.json") if FULL else os.path.join(TMP.name, "universe.json"); os.makedirs(os.path.dirname(RESF), exist_ok=True); K2.dump(OUT, RESF)
    with open(RESF) as fh: nnum, bad, nul = Y1.walk(json.load(fh))
    fail = (["not finite: %s" % bad[:20]] if bad else []) + ([] if len(nul) == sum(NUL.values()) else ["%d nulls in the file, %d recorded" % (len(nul), sum(NUL.values()))]) + ([] if all(FIN) else ["a forecast is not finite"]) + ([] if gap < 1e-9 else ["the cells do not add up"])
    if FULL: lg("wrote results/paper/diagnostics/r180/universe.json (%d numbers, %d nulls); checks: %s" % (nnum, len(nul), json.dumps({k: [c.n, c.ok()] for k, c in CK.items()}))); fail += ["earlier figures are not found again (%s): %s" % (k, json.dumps(c.report())) for k, c in CK.items() if not c.ok()]
    else: lg("code test on %d stocks: %d numbers in the result, every one finite %s, %d nulls, every one recorded %s; %d figures laid beside earlier files (not enforced); rows and result removed; no loss, pair, breach rate or multiplier is printed" % (N, nnum, not bad, len(nul), len(nul) == sum(NUL.values()), sum(c.n for c in CK.values()))); TMP.cleanup()
    assert not fail, "; ".join(fail) + " (the stored rows and the result file were written)"   # every number of the result is finite, its nulls are the recorded ones, and on a full run the earlier figures are found again
