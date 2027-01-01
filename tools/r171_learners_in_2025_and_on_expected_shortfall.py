# r171: the pair of r169, boosted trees against a seven-number rule on the same inputs, in a year neither has seen,
# and the same comparison on expected shortfall.
#
# The question. r169 (Section 89 of the results note) puts pooled boosted trees and five conventional forms on one
# scale and scores their 2.5% and 1% VaR by quantile loss on 2016 to 2024; the trees and two of the five forms (the
# two with "the rule") use the same five inputs, the other three use none. Its like-for-like pair is the trees
# against "the rule with one pooled quantile". What is known of that pair (Section 89, r169_by_year.py, r175): over
# the nine years the two have the same loss on every scale, to within sampling error; that is a sum of two pieces
# of opposite sign, the trees ahead outside February to April 2020 and behind in those three months, where four
# days of March carry the deficit; equal loss is not containment, and the rule does not contain the trees (at 2.5%
# on the scale with a leverage term); the equal-weight average of the two has the lowest loss of the three on
# years already seen. Two things are open:
#   (A) A further year. Every number in every forecast here is estimated before 2016, but the pair was found, split
#       and read on 2016 to 2024. 2025 took no part in any of that. The scales were scored there before this script
#       was written (r160), so the level of a forecast in 2025, its gain over GARCH-t, is a number already seen plus
#       an increment and is not a test. What 2025 had no part in is the difference between two forms on one scale.
#   (B) The measure. Quantile loss scores the VaR. The regulatory pair is the VaR and the expected shortfall (ES),
#       scored jointly by the FZ0 loss of Fissler and Ziegel. A conventional form has an ES by its own formula. A
#       quantile learner has none: it must be given one, and then the question is whether an ES it learns itself
#       is worth anything beyond its VaR.
#
# Design.
# Rows. r116's with the trading days of 2025 appended, rebuilt by r167's assemble (r160's code; the stored rows
# must be reproduced exactly). Every row is kept and scored, as in r160, r167, r169 and r175, also where a stock's
# rows have a hole. A hole is a pair of consecutive rows of one stock more than three trading days apart, counted
# on the dates on which any stock has a row; across a hole the filters and the five inputs run as if the two days
# were adjacent. From the dates alone (no forecast): 28 holes in 26 stocks before 2016, 11 in 11 stocks in 2016 to
# 2024 and two in 2025 (one stock's stored rows end on 2023-02-15 and it has 17 rows from 2025-12-08, 705 trading
# days later; another has rows on 2025-05-15 and 2025-07-08 and none between, 35 trading days apart). The scored
# stock-days within 21 rows after a hole (21 is the longest window of the inputs) are 231 of 3,701,370 in 2016-2024
# and 38 of 337,902 in 2025. The run asserts these counts, writes them to the result file, and gives the pair on
# those rows on their own, so that a reader can take them out. No row is left out and no switch changes the
# sample.
# Scales. g: GARCH-t (r116's, rebuilt through 2025 by r160's code). m: the model, and L: the model with a leverage
# term, both by r157's routine on these rows: estimated on the rows before 2016, which are unchanged, so the
# paper's estimates must come out again, and the filters run forward through 2025 with no number estimated again.
# (r169 took m from r127's stored rows; here it is estimated again, because 2025 needs it, and the difference this
# makes to the pair of 2016-2024 on m is written to the result file.) Everything below is likewise fixed on the
# rows before 2016 and applied unchanged to 2016-2024 and to 2025.
# On the scale L, six forecasts of the VaR and eight pairs of a VaR and an ES (z is the return less the mean, over
# the scale; the names are r169's, so that the result files can be laid side by side):
#   the model with a leverage term       the stock's Student-t quantile and Student-t ES (the scale's own forecast)
#   ..., extreme-value tail by stock     a generalised Pareto tail fitted to the largest tenth of the stock's losses
#                                        before 2016 (r125): its quantile and its ES
#   ..., one pooled quantile             one number for all stocks, the empirical quantile of z over the stock-days
#                                        before 2016 on which every input is present (as r169; 99.7% of the
#                                        stock-days before 2016 in the 40-stock test), and for the ES the mean of z
#                                        at or below it
#   ..., the rule and one pooled         the scale times exp(x'b), b from one least-squares regression of log|z| on
#        quantile                        the trees' five inputs (seven numbers; r169's rule, its code for the terms),
#                                        then the pooled quantile of z / exp(x'b) and the pooled mean below it
#   ..., the rule and an extreme-value   the same multiplier with a generalised Pareto tail per stock on z / exp(x'b)
#        tail by stock
#   trees on the scale of the model      r140's pooled boosted trees for the quantile of z on the five inputs, same
#        with a leverage term            settings. One VaR, and three ES for it:
#     (a) from a second set of trees: a boosted-tree regression (squared loss, same settings, same five inputs) of z
#         fitted only on the stock-days before 2016 on which z is at or below the quantile the first trees fitted for
#         that day, so that it estimates the mean of z beyond the trees' own VaR given the inputs;
#     (b) from five quantiles below the level: the mean of five more sets of quantile trees at the levels
#         a (j - 0.5) / 5, j = 1..5 (0.25% to 2.25% for the 2.5% VaR, 0.1% to 0.9% for the 1% VaR), a Riemann sum for
#         the ES. Five levels understate a fat tail by construction: for a Student-t with 4 to 5 degrees of freedom
#         and unit variance the mean of the five quantiles is 96% to 97% of the ES (twenty levels: 99%), so a
#         shortfall ratio of 1.03 to 1.04 for (b) is what exact quantiles would give;
#     (c) from one pooled ratio: the trees' quantile times one number, the mean of z over the mean of the trees'
#         quantile on the trees' own tail days before 2016 (the days of (a)). Nothing is learned for it beyond that
#         number; it is there to separate what the trees' VaR does to the joint loss from what an ES of their own
#         adds. Its shortfall ratio on the standardised scale is one in the estimation sample by construction. (The
#         ratio from raw z, the pooled mean of z at or below its pooled quantile over that quantile, is too large
#         for the trees' own tail and is written to the result file beside the one used.)
#     In (a) and (b) the standardised ES is capped at the standardised VaR, so that the ES is never above the VaR;
#     the share of days on which the cap binds is reported. (c) has the same cap, which binds only on a day on
#     which the trees' standardised quantile is not negative.
# GARCH-t and the model (no leverage term), each with its Student-t ES, are the references.
# The trees use scikit-learn's default early stopping, which holds out a random tenth of their training rows (all
# of them before 2016); the second set of trees does too when it has more than 10,000 tail days. The rule uses
# every row. The two sides of the pair are also fitted by different criteria: the trees by the quantile loss at the
# scored level, the rule by least squares on log|z| with one pooled quantile after it. So the pair holds the
# inputs, the scale and the pooling fixed, and differs in flexibility and in fitting criterion together; a lead of
# either side can come from either. That is r169's pair and is not repaired here.
# The rule's fit, its centring and the pooled quantiles follow r169 line for line; r169 computes them inside its
# main block, so those lines are repeated here and not imported. Its design(), feat(), tail() and fit_job() are
# imported and used as they are.
#
# The pair on each scale. On g, m and L alike: T, the trees' quantile on that scale; R, the scale times exp(x'b)
# times one pooled quantile; P, the scale times one pooled quantile; and the scale's own Student-t quantile. The
# pair is T against R. For it, on each scale and at each level:
#   (1) the pair itself, with the ladder of r169 around it (T and R each against P, T against the scale's own
#       quantile, the share of T's gain over P that R reproduces);
#   (2) the pair by regime. A market-wide shock is defined as in r169: a date on which at least 10% of the stocks
#       with a row have a standardised return beyond 3 in absolute value under the model with a leverage term. It
#       is found from the returns and that model's scale; neither the trees nor the rule enters it. The scored
#       stock-days are divided into three cells. "The regime": the ordinary days (neither a reaction day nor the
#       day after one) that fall within the ten trading days after such a date. This is a property of the date,
#       holds for every stock and is known before the day. The market-wide shock dates themselves: the rows of
#       such a date that are not in the first cell. They are the days of the largest moves, and the label is known
#       only after the day, so this cell is description. "Outside the regime": every other stock-day, which
#       includes the reaction days and the days after one that fall within the ten days. r169's own cell is
#       narrower than the first (ordinary days on which the stock itself had such a return on a market-wide date
#       among its previous ten rows); it and r169's four other kinds of day are given as well, and on the universe
#       the flags must reproduce r169's stored ones. The dates of market-wide shocks are listed with the share of
#       stocks beyond 3, for 2016-2024 and for 2025. The dates are found from all stocks with a row, also when the
#       pair is scored on a subset of stocks;
#   (3) combination, as r175 defines it: the equal-weight average of T and R against R and against T; G, the mean
#       of the two losses less the loss of the average, which is never negative; the slope of the loss of
#       w T + (1 - w) R at w = 0, the sum of (1{y <= R} - a)(T - R), negative if weight on the trees lowers the
#       rule's loss, and at w = 1, the sum of (1{y <= T} - a)(T - R), positive if weight on the rule lowers the
#       trees' loss; the weight with the lowest loss on a grid of 0.02, within [0, 1] and from -0.5 to 1.5, and the
#       loss at w = 0, 0.1, ..., 1. The equal-weight average needs no fitted number. A best weight is fitted on the
#       period it is reported for and is description;
#   (4) the pair on the loss in units of scale, as r175: each row's loss divided by the scale both forecasts stand
#       on, in percent of the rule's loss in the same units over all scored days of the sample;
#   (5) the pair by the trees' own log multiplier, the log of the trees' standardised quantile over the pooled
#       quantile (rows on which the trees' quantile is not below the mean are left out and counted): the lowest 1%
#       of rows, 1% to 10%, 10% to 50%, 50% to 90% and the highest 10%, with the breach rates of T and of R and the
#       mean log multiplier of each in every bin. The four edges are percentiles over the scored rows of 2016-2024
#       on all stocks and are used unchanged for 2025. They group rows after the fact and enter no forecast.
#
# Samples and conventions. Every quantity is given for three samples side by side: 2016-2024 on all stocks (the
# published numbers, reproduced); 2016-2024 on the stocks with rows in 2025 (1,382 of the 1,830; the others left
# the sample before 2025, so a difference between 2025 and the nine years on all stocks would mix time with
# composition); and 2025. In every table that compares two forecasts positive means that the first-named has the
# lower loss. "Points" are points of GARCH-t's loss over all scored days of the sample. Every figure in points is
# followed by two statistics, on daily means over the rows of the subset (r124's routine, the one r169 printed) and
# on daily sums over all scored days of the sample (a day with no row of the subset counts as zero: the test of
# the points; dms in r169_by_year.py), and by the same figure in percent of GARCH-t's loss on the days of the cell
# (all rows of the sample on those days), which for a whole sample is the unit in which a single year and nine
# years can be compared. For a subset of rows (a kind of day, a cell of the regime, a bin, the rows after a hole)
# that fourth figure is not a rate, because the subset's share of the rows differs between the periods. A cell
# for a subset therefore has a fifth element, the figure in percent of GARCH-t's loss on the subset's own rows on
# the days of the cell, and that is the unit in which a subset of 2025 is set against the same subset of
# 2016-2024.
# For the two samples of 2016-2024 each comparison is given for all days, for the crash (February to April 2020,
# 62 trading days, r169_by_year's window), for all other days and by calendar year; 2025 is one year and has one
# cell. A statistic needs at least twelve days and a positive estimate of the long-run variance, and is null
# otherwise: with ten lags and few days the estimate can be zero or negative, and r124's routine then puts a floor
# under it and returns a number of no meaning (in the 40-stock test four statistics of 15,500, all in cells of one
# kind of day within the crash or within one year; they are null here). Where the estimate is positive and close
# to zero the statistic is large and unstable, so a statistic of a cell with few days is to be read with care. A
# cell with no row is null. Ratios and shares are computed from unrounded sums; a share is unstable where its
# denominator is near zero.
# On the scale L the earlier tables are kept under the same conventions: the gain in quantile loss over GARCH-t;
# the trees against each conventional form by kind of day; breach rates; the mean FZ0 on the days where every
# forecast's ES is negative (the loss is defined only there; the count is reported), the trees with each ES against
# the scale's own Student-t forecast, the rule with a tail by stock and the rule with a pooled tail, and (a) and
# (b) against (c) on the trees' one VaR; and for each forecast the shortfall ratio, the mean return on its breach
# days over its mean ES on those days (one if the ES is right on average, above one if losses beyond the VaR are
# larger than forecast). Beside the scored samples the breach rate and the shortfall ratio of every forecast are
# given for the days before 2016, the estimation sample.
#
# Checks in the full run. Before any tree is fitted: the stored rows and GARCH-t's stored estimates are rebuilt;
# the counts of holes are those above; the paper's estimates and the model's stored variances for 2016-2024 are
# reproduced as in r160; r157's stored forecast of the model with a leverage term is reproduced as in r169; the
# model's gain over GARCH-t in 2016-2024 is 8.42% and 13.36% to within 0.06 and that of the model with a leverage
# term 9.26% and 14.51% to within 0.02; the mean FZ0 of the two (r157's definitions and rows, 3,701,370 days) is
# 1.7380 and 1.7294 at 2.5% and 1.9844 and 1.9737 at 1% to within 0.001, and the shortfall ratio of the model with
# a leverage term 1.006 and 1.023 over all days, 0.976 and 0.978 on reaction days, 1.004 and 0.992 on the day
# after and 1.008 and 1.026 on ordinary days to within 0.002 (the numbers are written in the code and compared
# with r157's result file). 2025 is tied to r160's result file, read when the run starts: 1,382 stocks, 337,902
# stock-days, 5,217 reaction days, 5,216 days after and 250 dates; the gain over GARCH-t of the model and of the
# model with a leverage term in 2025 (10.169% and 10.926% at 2.5%, 15.382% and 16.420% at 1%) to within 0.005 and
# its statistic to within 0.02; and the breach rates of GARCH-t, the model and the model with a leverage term on
# all days, reaction days, days after and ordinary days (r160 prints two decimals) to within 0.006. The same for
# r160's reproduction of 2016-2024. Every row is kept, as in r160, so these should hold to rounding; GARCH-t's
# breach rates of 2025 are the one check there is on its volatility of 2025, the denominator of every number of
# 2025. After the inputs are built and before any tree: the rule's exponent on g and on L equals r169's stored one
# to within 0.001 on every stored row, and r169's two stored flags for days after a shock are reproduced on all
# but at most 0.05% of the stored rows. After the trees the rows, the returns and every forecast are written to
# data/panels/crsp_universe/r171rows.npz before anything of the trees, the rule or a tail is scored, and every
# table is computed from that file as it is read back. (The numbers of the two models that are compared with r157
# and r160 above are computed before, so that a run which does not reproduce them stops before the trees are
# fitted; they are published numbers.) Then: the VaR, ES, joint loss and shortfall ratio that are scored from the
# stored rows equal the anchored ones; the pair block on L uses the arrays of the tables on L; the numbers of the
# reading rule are those of the cells; and the pair of 2016-2024 on all stocks equals r169's result file, on L to
# within 0.002 points and 0.02 in the statistic and on g to within 0.02 and 0.15. The result file is written
# before that last comparison is asserted and says, by level and scale, whether it held; the last statement of
# the run reads the result file back, walks it and fails if a number is not finite or the comparison did not
# hold. (On the rows before 2025 the returns and both models are r169's to the last digit: in the 40-stock test
# the variances, the rule on L and the flags came out identical on r169's path and on this one. On g GARCH-t's mean
# is estimated again where r169 read the stored one, a difference in the eighth digit of the inputs, which can move
# a split of the trees; hence the wider tolerance there.) Every published number of the pair that this run
# computes again (r169's ladder and kinds of day, r169_by_year's split and years, r175's combination, slopes,
# weights and units of scale) is written to the result file beside this run's, with the largest difference by
# scale. On a subset of stocks none of these can be reproduced: the code test makes every comparison, prints
# r157's and asserts nothing.
#
# Known when this was written (2026-12-31).
# r160, 2025: the model gains 10.17% and 15.38% over GARCH-t (2.5%, 1%) and is breached on 2.51% and 1.11% of
# reaction days, 3.74% of days after; the model with a leverage term gains 10.93% and 16.42%, breached on 2.65% and
# 1.11% of reaction days; GARCH-t on 24.9% and 19.5%. r157: the mean FZ0 of the model and of the model with a
# leverage term is 1.7380 and 1.7294 at 2.5% (Diebold-Mariano 1.84) and 1.9844 and 1.9737 at 1% (1.58); the
# shortfall ratio of the model with a leverage term is 1.006 and 1.023. r125: inside the model an extreme-value
# tail and the Student-t are level in FZ0. On the 200-stock panels (results note, Sections 19 to 21) an ES of
# their own moved the trees' FZ0 by about 0.005 at most either way.
# r169 (Section 89; its two result files were read in full), 2016-2024, 1,830 stocks, 2.5% (1%). Gain over GARCH-t
# on L: the scale's own quantile 9.26 (14.51), an extreme-value tail by stock 9.46 (14.97), one pooled quantile
# 9.16 (14.80), the rule and one pooled quantile 10.05 (15.85), the rule and a tail by stock 10.16 (15.81), the
# trees 10.08 (15.71). The pair, trees less the rule with one pooled quantile, in points: 0.39 (0.14) on g, 0.20
# (0.01) on m, 0.02 (-0.13) on L, statistics between -0.2 and 1.1; in the crash -0.42 (-0.66), -0.30 (-0.41) and
# -0.39 (-0.53); on all other days 0.81 (0.79), 0.51 (0.42) and 0.41 (0.40), statistics 11.7 (11.7), 7.8 (6.4) and
# 5.7 (5.3). By year on L at 2.5%, in points of the nine-year loss: 0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03,
# 0.04, 0.05 (at 1%: 0.03, 0.05, 0.04, 0.02, -0.49, 0.09, 0.04, 0.04, 0.05), and likewise for the other scales;
# every single year of the pair was therefore known when the threshold of the reading rule was written, in points
# of the nine-year loss and on all 1,830 stocks. Not known: the same years in percent of each year's own loss, and
# anything on the 1,382 stocks. Outside the crash on L at 2.5% the lead is 0.17 points on ordinary days after a
# stock's own shock and 0.23 on other ordinary days, and nothing on reaction days, the day after or after
# market-wide shocks; over all years it is -0.21 on r169's ordinary days after a market-wide shock. In the crash
# the trees are breached on 7.69% of days and the rule on 6.86%. On reaction days the scale's own quantile is
# breached on 2.57% (1.02%), the rule on 3.21% (1.42%), the trees on 3.36% (1.47%).
# r175 (its result file was read in full), same rows, L. The equal-weight average is ahead of the rule by 0.17
# points at 2.5% (statistics 1.2) and 0.11 at 1%, and ahead of the trees by 0.15 (0.7) and 0.24; it has the lowest
# nine-year loss of the three, and outside the crash it is behind the trees by 0.09 (-2.1). The weight on the trees
# with the lowest loss on a grid of 0.02 is 0.56 (0.46), and 0.92 (0.88) outside the crash. The slope at w = 0 is
# -0.60 points per unit weight (statistic -2.3) at 2.5% and -0.49 (-1.4) at 1%; outside the crash -0.83 (-14.8).
# The slope at w = 1 is 0.72 (1.55) and 0.93 (1.47); outside the crash 0.13 (1.27). On the loss in units of scale the
# trees are ahead by 0.07% of the rule's loss at 2.5% (statistics 0.5 and 0.4) and behind by 0.02% at 1%; outside
# the crash ahead by 0.29% (4.6). By the trees' own log multiplier at 2.5% (r175's bins, on the scored rows): the
# lowest tenth of the rows holds 0.27 of the 0.41 points by which the trees lead outside the crash and 0.20 of the
# 0.39 by which they trail in it, and the lower half holds 0.35 of each; in the lowest hundredth outside the crash
# the trees are breached on 2.0% to 2.5% of days and the rule on 0.3% to 0.9%. The crash deficit of the trees is
# four days: of the -0.39 points of February to April 2020 on L at 2.5%, -0.38 fall on 9, 12, 16 and 18 March
# (Section 90). The rows above the 99th percentile of x'b hold 2.6% of it (2.7% at 1%), so the reading that the
# trees lose there because they do not extrapolate was withdrawn, and no cause of the crash deficit is named.
# Equal loss over the nine years is not containment (the slope at the rule's end, above), and the difference
# between the trees and the rule cannot yet be assigned to form or to target, since the two are fitted by
# different criteria.
# Computed in 2025 for the trees, the rule or a pooled or extreme-value tail, and what of it was seen. Such
# forecasts exist only from code tests of this script on the first 40 stocks (29 of them have rows in 2025) and
# from one check on the first 300 (240). From a run of the first draft's scoring code on the 40 stocks, outside the
# repository, the following were read and nothing else: in the estimation sample (2.5%, 1%) the shortfall ratio,
# 0.998 and 0.999 for (a), 1.018 and 1.019 for (b), 0.989 and 0.985 for an earlier form of (c), 0.967 and 0.980 for
# the scale's Student-t, 0.994 and 1.010 with the extreme-value tail, 1.00 to 1.01 for the three other conventional
# forms, and the Student-t's breach rate, 2.29% and 0.84%; the mean ratio of the standardised ES to the
# standardised VaR on scored days, 1.33 and 1.31 for (a), 1.29 and 1.26 for (b), 1.36 and 1.31 for the Student-t;
# and the breach rates of each VaR in the two scored periods on those stocks: in 2016-2024 (77,636 days) the
# Student-t on L 2.26% and 0.95%, the four other conventional forms 2.39% to 2.48% and 1.08% to 1.12%, the trees
# 2.47% and 1.16%; in 2025 (7,250 days on 29 stocks) 2.58% and 1.05%, 2.66% to 2.79% and 1.26% to 1.32%, 2.81%
# and 1.35%. No loss, gain, FZ0 or statistic of the trees, the rule or a tail, in either period, has been read from
# any run of this script, and no ES of the trees has been scored on these stocks in a run that was read.
# Scores of the two models on subsets that the tests displayed (their values on the universe are published): on the
# 40 stocks, 2016-2024, the mean FZ0 of the model and of the model with a leverage term is 1.7332 and 1.7254 at
# 2.5% and 2.0077 and 1.9951 at 1%, and the shortfall ratio of the model with a leverage term is 1.028 and 1.070
# over all days, 0.927 and 1.017 on reaction days, 1.066 and 0.975 on the day after and 1.033 and 1.076 on ordinary
# days (the code test prints these); on the 300 stocks the mean FZ0 is 1.6234 and 1.6168 at 2.5% and 1.8707 and
# 1.8621 at 1%, and that shortfall ratio is 1.024 and 1.035 over all days and 0.959 and 0.944 on reaction days.
# The function that computes r157's anchors was run on the stored rows of the universe with nothing estimated and
# no tree fitted: it gave 1.7380 and 1.7294, 1.9844 and 1.9737 on 3,701,370 days and each shortfall ratio within
# 0.0005 of r157's.
# The code test (R171_MAXN=40: the first 40 stocks). It builds every forecast and every number of the result, walks
# the result and reports how many numbers it holds, whether each is finite and which cells are null; it prints no
# score of the trees, the rule or a tail. Of 2025 it prints the row counts, the counts of holes and two shares over
# scored days that pool 2025 with 2016-2024 (the cap of an ES, and every ES negative). It writes the stored rows and
# the result to a temporary folder, reads both back, computes the tables from the rows as read back, and removes the
# folder; it writes nothing else. It prints: row counts; the holes; the two models' estimates; the comparison with
# r157's anchors (the six scores above); the rule's coefficients on the three scales, the median tail indices, the
# days behind the second set of trees and the pooled ratio of (c) with its shortfall ratio in the estimation sample
# (all from the rows before 2016); the share of scored days on which the cap of an ES binds and on which every ES is
# negative. This version was tested on 2026-12-31 and on 2027-01-01, before any prediction was written. The 182,896
# stored rows of the 40 stocks were rebuilt exactly and 7,250 stock-days of 2025 added for 29 of them (108 reaction
# days); there is one hole, in 2016-2024, with 21 scored stock-days after it; the estimates are those of r157's test
# (gamma 0.387 and kappa_1 1.52, with a leverage term 0.397 and 1.54); the rule's coefficients on L are those of
# r169's test (-0.089 on the log scale, 0.051 and 0.045 on the positive and the negative part of yesterday's z, -0.050
# on the log of the 21-day standard deviation), and on g and m the log scale has -0.107 and -0.094; the median tail
# index is 0.057, and 0.052 after the rule; the second set of trees had 2,615 and 1,060 days; the ratio of (c) is
# 1.311 and 1.275 (from raw z: 1.327 and 1.294) and its shortfall ratio in the estimation sample 1.000 and 1.000 on
# the standardised scale and 1.001 and 1.000 in returns; the cap binds on 0.05% of scored days at 2.5% and 0.41% at 1%
# for (a), 0.00% and 0.01% for (b); every ES is negative on every scored day. The result held 38,480 numbers, all
# finite, and 414 null cells: 132 in the table of the rows after a hole; 126 statistics on daily means in the cell of
# the market-wide shock dates themselves (fewer than twelve such dates in the crash, in 2025 and in each single year);
# 100 statistics of GARCH-t's own quantile against itself on g; 24 shortfall ratios on reaction days within the crash
# (no breach day there); 12 statistics on fewer than twelve days in the lowest bin of (5); 4 statistics without a
# positive variance estimate; and the 16 thresholds, outcomes and flags of the reading rule and of the reading of (B),
# which are empty. Two things about the scored periods on these stocks were seen beside the row counts. The list of
# null cells shows that each of the three cells of the regime has rows in 2025, in the crash and in every single year,
# and that none of those periods has twelve market-wide shock dates. And a listing of the names in the result, made
# without its numbers, showed the lengths of the two lists of market-wide shock dates that the 40 stocks give by
# themselves: 32 dates in 2016-2024 and 6 in 2025 (the dates and the shares were not read; on the universe the dates
# are found from all its stocks and will differ).
# Silent checks were run on the 40 stocks from outside the repository; each printed only how many numbers agreed and
# the largest difference. On the version before this one: every number it shared with the scoring of the first draft
# (1,284) was the same; every number of the pair on the three scales (18,118) was computed again with other code (the
# inputs by plain loops, the rule by normal equations, the trees on g and m fitted again, sums by pandas, r124's
# routine for the statistic) and agreed but one: the share of the trees' gain over one pooled quantile that the rule
# reproduces, on m at 1% in 2025, moved by 7.7 points when the trees moved in the seventh digit, which says that on
# these 29 stocks that gain of the trees is next to zero; with the script's own trees the number agreed. And the
# tables on L at 1% (7,359 numbers) agreed. On this version: every number it shares with that version (34,669, and 280
# null cells) is the same, and it is the same whether the tables are computed from the arrays in memory or from the
# stored rows as read back (38,850 numbers and 414 null cells). Every number added since (the fifth element of each
# cell for a subset of rows, the pair, the breach rates and the shares in the three cells of the regime, and the
# three comparisons of the reading rule with their standard errors, single years and spread) was computed again with
# code that shares nothing with this script (the rule by normal equations, the regime and the kinds of day by loops
# over rows, sums by pandas, its own long-run variance) and agrees to rounding: 14,885 numbers were compared, the
# other elements of those cells among them, and none differs. In two more runs every return from
# 2016 and from July 2025 on was changed after the rows were assembled: each of 12 sets of estimates (the two
# models' parameters, the rule's coefficients and the pooled quantiles on each scale, the pooled means, the tails by
# stock, the ratio of (c)) was identical to the last digit, and so was each of 44 arrays of forecasts, inputs and
# labels (the rule's exponent and the five inputs on each scale, eighteen sets of trees, the flags for days after a
# shock, for the regime and for the rows after a hole, the list of market-wide dates, the two models' means and
# variances) on every day before the change and on each stock's first day in it. Two things are known only after the
# day and were compared before the change only: the day's own standardised return, and whether the day is a
# market-wide shock date. GARCH-t's own volatility is not rebuilt in such a run; it is r160's code, and an earlier run
# of the same kind that changed the returns of July 2025 on as the downloaded file was read left it unchanged as well.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2027-01-01). Scale with a leverage term unless another is named; x is in
# percent of GARCH-t's loss on the rows compared.
#  Thresholds.  T at 2.5% = 0.30 and T at 1% = 0.40, in percent of GARCH-t's loss on the rows compared; S = 2.
#      Reason for T: from published numbers one year's x has a standard error near 0.2 to 0.25 at 2.5% and somewhat more
#      at 1%, so with no change x(2025) lies within 0.30 of the reference about eight times in ten.
#  Q1  The market-wide shock dates of 2025 number between 3 and 8, and at least 3 of them are in April.
#  Q2  Comparison (ii), outside the regime, 2.5%: x(reference) is between 0.35 and 0.60; x(2025) is between 0.15 and
#      0.65, positive, with a statistic on daily sums between 1 and 4.5; the two are within T. At 1% x(2025) is positive
#      and within T of its reference. Reason: outside market-wide episodes the trees have led the rule in eight years of
#      nine by about the same amount, and nothing in the pair was fitted after 2015.
#  Q3  Comparison (i), all days, 2.5%: x(2025) is between -0.25 and +0.35 with a statistic on daily sums below 2 in
#      size, and within T of x(reference), which is itself between -0.10 and +0.15. Reason: 2025 holds a market-wide
#      episode in April, on whose days I expect the trees to trail as in March 2020, but with scales far lower before
#      it, so that the deficit is a fraction of 2020's and the year as a whole is near a tie, as the nine years are.
#  Q4  The regime in 2025: on the market-wide shock dates themselves the trees are behind the rule (the fifth
#      element of the cell is negative), and the two cells of the regime together are negative in points.
#  Q5  Composition: on the 1,382 stocks the pair over 2016-2024 is within 0.10 points of the universe's 0.02, and
#      outside the crash it is between 0.33 and 0.52 points (universe: 0.41).
#  Q6  Combination in 2025: the equal-weight average has the lowest loss of the three over all days; the slope at
#      the rule's end is negative with a statistic on daily sums at or below -1, and the slope at the trees' end is
#      positive.
#  Q7  Where the trees narrow most, in 2025: on the lowest 1% of rows by the trees' own log multiplier the trees are
#      ahead of the rule (fifth element positive), the trees are breached on 1.5% to 3.5% of those days and the rule on
#      fewer than 1.5%.
#  Q8  (B), 2016-2024, all stocks. At 2.5% the statistic on daily sums of (a) against (c) is below 2 in size: an ES
#      of the trees' own adds nothing measurable to one pooled ratio. At 1% (a) is behind (c) in sign, because the
#      second set of trees is fitted on a hundredth of the rows. The shortfall ratio of (c) is between 0.97 and 1.07 at
#      both levels. (a) against the rule with one pooled quantile and the pooled mean below it has a statistic below 2
#      in size over the nine years, as the VaR pair has.
#  Not predicted: the pair on the other two scales in 2025, the loss in units of scale, the gains over GARCH-t in
#  2025 (each contains a number already seen), and the sign of (a) less (c) in 2025.
#
# How it will be read. One pair and one year, and no more is claimed than those can show. The pair is the trees
# against the rule with one pooled quantile on the scale L; the other two scales are printed beside it and decide
# nothing. One year is four reporting seasons and 338 thousand stock-days against 3.7 million; it cannot say why a
# difference is there (flexibility and fitting criterion differ together, see above), and it cannot separate a
# change in the pair from sampling error or from an unusual year. So each outcome below says what is seen and
# names no cause.
# Let x be the trees' lead over the rule in quantile loss on a set of rows, in percent of GARCH-t's loss on the
# same rows. x(2025) is new. It is set against x(reference), the same number for 2016-2024 on the 1,382 stocks
# with rows in 2025, in three comparisons:
#   (i)   all days of 2025 against all days of 2016-2024;
#   (ii)  the stock-days outside the regime in 2025 against the stock-days outside the regime in 2016-2024, where
#         "outside the regime" is the third cell of (2) above: neither an ordinary day within ten trading days
#         after a market-wide shock date nor a row of such a date itself;
#   (iii) all days of 2025 against 2016-2024 outside February to April 2020.
# (i) and (ii) are like for like: the rows of both periods are chosen in the same way. In (i) a single year is set
# against a nine-year figure that is the sum of two pieces of opposite sign (0.41 and -0.39 points on the 1,830
# stocks), and each period holds whatever market-wide days it held. (ii) takes those days out of both periods by
# one definition, into which neither forecast of the pair enters; the definition was fixed with the results of
# 2016-2024 by kind of day known (the trees trail there after market-wide shocks), and the label of a shock date
# is known only after the day. (iii) is not like for like and decides nothing: its reference leaves out the three
# months that were worst for the trees, chosen after the results of 2016-2024 were seen, while 2025 leaves out
# nothing, so that a year with a market-wide episode of its own falls below that reference with the same lead on
# its other days. It is kept as description and is labelled so in the result file.
# Each comparison is printed with the standard error of x(2025), of x(reference) and of their difference, from
# daily sums (ten lags, the base taken as fixed; the two periods do not overlap, so the variances add); with the
# statistic of x(2025) on daily sums; and with the nine single years of 2016-2024 on the same rows, each in
# percent of GARCH-t's loss on the year's own rows, each year's distance from x(reference), and the root mean
# square and the largest of those nine distances, which say how far one year's figure has lain from the
# nine-year figure. These are scores on the 1,382 stocks: none was known when T and S were written, and none is
# a threshold. Every comparison with T or with S is made on unrounded numbers.
# T and S are used in (ii) first and in (i) second. At 2.5% and at 1%, each level read on its own with its own
# T, in each of the two comparisons:
#   if x(2025) is within T of x(reference): on those rows the trees' lead over the rule in 2025 was within T of
#       their lead in 2016-2024, and the paper reports the two numbers with the standard error of the difference;
#   if x(2025) is below x(reference) by more than T: on those rows the trees' lead over the rule was smaller in
#       2025 than in 2016-2024 by more than T, or was a deficit, and the paper reports the two numbers, the
#       standard error of the difference and the pair in the three cells of the regime in both periods;
#   if x(2025) is above x(reference) by more than T: on those rows the trees' lead was larger in 2025 than in
#       2016-2024 by more than T, and the paper reports the two numbers with the standard error of the difference.
# (ii) is read first, because its rows are of one kind in both periods; (i) is read second and says what the
# whole year gave. If the two read differently the paper reports both and says so; x over all days is made of
# the three cells of the regime, which are printed for both periods, and nothing more is read into the
# difference. In every case x(2025) is given with its statistic on daily sums, and if that is below S in absolute
# value the paper says that 2025 on its own does not tell the two forecasts apart on those rows. If the two
# levels read differently the paper says so and draws nothing from 2025 about the pair in general. Two readings
# of r175 are checked in the same way and decide nothing by themselves: whether the equal-weight average again
# has the lowest loss of the three in 2025, and the sign and statistic of the two end slopes there. Everything
# else scored in 2025 is description: a gain over GARCH-t there contains a number already seen, the breach rates
# of 2025 were seen on 29 stocks, and no other pair was named.
# (B) is read on 2016-2024, all stocks, in mean FZ0, at each level on its own; the statistic is the one on daily
# sums, unrounded. The control is (a) against (c), two ES on the trees' one VaR.
#   If (a) is ahead of (c) with a statistic of S or more: the ratio of the ES to the VaR varies with the inputs in
#       a way the second set of trees finds. The paper reports that, and not that a flexible form is needed for it:
#       no conventional form with a ratio that depends on the inputs is in the comparison (the rule's ES is a
#       constant multiple of its VaR, as (c) is).
#   If (a) is behind (c) with a statistic of -S or less: the ES the trees learn is worse than one pooled number.
#   Otherwise: an ES of the trees' own adds nothing measurable to one pooled ratio, and what the joint loss says
#       of the pair is what the trees' VaR does to it.
# (a) against the rule with one pooled quantile and the pooled mean below it is reported beside this in each of
# the three cases and is description: it mixes the VaR with the ES. The same difference, (a) less (c), is reported
# for 2025 with its sign and both statistics; if its sign there is the opposite the paper says that the finding of
# 2016-2024 was not seen again, and nothing is concluded from 2025 alone. If the two levels differ, each is
# reported at its level and no sentence is written about the trees' ES in general. (b) understates the ES by
# construction and is not part of the reading; the other pairs and the split by kind of day are description.
# Usage: python tools/r171_learners_in_2025_and_on_expected_shortfall.py
#        (needs r116rows, r127rows_wide, r157rows and r169rows, daily.pkl and daily_2025.pkl under
#         data/panels/crsp_universe/, the announcement files of r160, the result files of r157, r160 and r169, and
#         gcc. It writes data/panels/crsp_universe/r171rows.npz before scoring and
#         results/paper/diagnostics/r171/universe.json at the end. R171_MAXN=40 is the code test, on 1 to 300
#         stocks; a larger number is refused, and so is python -O. R171_WORKERS sets the pool size.)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, tempfile, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
import r125_garch_evt as E5
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import r167_days_around_a_report as A7
import r169_what_the_learner_learns as W9
import nvda_engine_case as C
# The thresholds of the reading rule and the switch that says the predictions are in the header. The author fills these in before the full run; the full run is refused until then
T_PAIR = {0.025: 0.30, 0.01: 0.40}   # T at 2.5% and at 1%, in percent of GARCH-t's loss on the rows compared
S_STAT = 2.0                         # S, the size of a statistic on daily sums that counts as decided
PREDICTIONS_WRITTEN = True           # True once the PREDICTIONS block of the header holds the predictions
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(DIAG, "r171"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R171_MAXN", "0")); NW = int(os.environ.get("R171_WORKERS", "14")); NSUB = 5; GAP = 3; HROWS = 21; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
SUB = lambda a: tuple(a * (j - 0.5) / NSUB for j in range(1, NSUB + 1))   # the levels below a whose quantiles are averaged for ES (b)
CRASH = (np.datetime64("2020-02-01"), np.datetime64("2020-04-30")); WF = np.round(np.arange(-0.5, 1.5001, 0.02), 2); IN01 = (WF >= 0) & (WF <= 1); WGI = np.flatnonzero(np.isin(WF, np.round(np.arange(0, 1.0001, 0.1), 1))); W0 = int(np.flatnonzero(WF == 0)[0]); assert len(WGI) == 11   # the crash of r169_by_year; the grid of weights of r175
BINQ = (0.01, 0.1, 0.5, 0.9); BINN = ("lowest 1%", "1% to 10%", "10% to 50%", "50% to 90%", "highest 10%")
G0, MD, LV = "GARCH-t", "the model", "the model with a leverage term"; SCN = {"g": G0, "m": MD, "L": LV}; TR = "trees on the scale of the model with a leverage term"
LE, LP, RP, RE = (LV + s for s in (", extreme-value tail by stock", ", one pooled quantile", ", the rule and one pooled quantile", ", the rule and an extreme-value tail by stock"))
TA, TB, TC = (TR + s for s in (", ES from a second set of trees", ", ES from five quantiles below the level", ", ES from one pooled ratio"))
assert tuple(E5.AL) == AL; IV, IE = (lambda li: 4 + 2 * li), (lambda li: 5 + 2 * li)   # where r125's gpd() puts the standardised VaR and ES of level li
DAYS = ("all days", "reaction days", "day after", "ordinary days"); P9, P9S, P25 = "2016-2024, all stocks", "2016-2024, the stocks with rows in 2025", "2025"
# r157's stored numbers for 2016-2024 on the 1,830 stocks: the mean FZ0 of the model and of the model with a leverage term on the rows it used, the shortfall ratio of the model with a leverage term by kind of day, the two gains over GARCH-t; and how near this run must come to them
KNOWN7 = {0.025: dict(fz=(1.7380, 1.7294), rows=3701370, ratio=dict(zip(DAYS, (1.006, 0.976, 1.004, 1.008))), gain=(8.42, 9.26)), 0.01: dict(fz=(1.9844, 1.9737), rows=3701370, ratio=dict(zip(DAYS, (1.023, 0.978, 0.992, 1.026))), gain=(13.36, 14.51))}; TOLZ, TOLR, TOLG = 0.001, 0.002, (0.06, 0.02)
TOL0 = (0.005, 0.02, 0.006)   # r160's result file: how near this run must come to a gain (pct), to its statistic and to a breach rate (pct, printed to two decimals)
KNOWN0 = {"stocks with rows in 2025": 1382, "stock-days of 2025": 337902, "reaction days of 2025": 5217, "days after, 2025": 5216, "trading dates of 2025": 250}; P0 = ("2016 to 2024 (reproduction)", "2025")   # r160's counts, compared with its result file, and its names for the two periods
HOLES = {"holes: before 2016, 2016-2024, 2025": [28, 11, 2], "scored stock-days within %d rows after a hole: 2016-2024, 2025" % HROWS: [231, 38]}   # from the dates alone, on the universe
TOL9 = {"L": (0.002, 0.02), "g": (0.02, 0.15)}; TOLF, TOLS = 1e-3, 5e-4   # r169: how near the pair of 2016-2024 on L and on g must come to its result file (points, statistic); the rule's exponent to its stored rows; the share of stored rows on which a flag for days after a shock may differ
K1, K2, K3, K4, K5 = "(1) the pair: the trees ahead of the rule with one pooled quantile", "(2) the pair by regime", "(3) combination, as r175", "(4) the pair on the loss in units of scale: pct of the rule's loss in those units over all scored days of the sample", "(5) the pair by the trees' own log multiplier"
KLAD, KKIND, KW = "the ladder of r169", "the pair by r169's kinds of day", "weight on the trees with the lowest loss, grid of 0.02, and the loss along the grid"
KR2, KR1, KR3 = "(ii) days outside the market-wide regime: 2025 against 2016-2024 (read first)", "(i) all days: 2025 against 2016-2024 (read second)", "(iii) all days of 2025 against 2016-2024 outside February to April 2020 (description: the excluded months were chosen after the results of 2016-2024 were seen)"
KX, KXT, KXR, KXY = "x(2025): the pair in 2025 on these days, pct of GARCH-t's loss on the same rows", "statistic of x(2025) on daily sums", "x(reference): the pair in 2016-2024 on these days, pct of GARCH-t's loss on the same rows", "single years of 2016-2024 on these days, pct of GARCH-t's loss on the year's own rows"
KREP = "r169's pair of 2016-2024 on all stocks is reproduced within the tolerances, by level and scale (the result file is written before this is asserted)"
def unwritten():   # what the author has still to write before a full run: empty thresholds, the switch, the marker in the header
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0; miss = ["T at %g%% is not a positive number" % (100 * a) for a in AL if not num(T_PAIR[a])] + ([] if num(S_STAT) else ["S is not a positive number"]) + ([] if PREDICTIONS_WRITTEN is True else ["PREDICTIONS_WRITTEN is not True"])
    with open(os.path.abspath(__file__), encoding="utf-8") as fh: miss += ["the header still holds the marker of the unwritten PREDICTIONS block"] if any(l.startswith("#") and ("[" + "PLACE" + "HOLDER") in l for l in fh) else []
    return miss
def stored7():   # the numbers above against r157's result file, which is the reference: True if they are the same, None if the file is not there
    F7 = os.path.join(DIAG, "r157", "universe.json"); same = True
    if not os.path.exists(F7): return None
    J = json.load(open(F7))
    for a in AL: o = J["level %g%%" % (100 * a)]; fz = next(v for k, v in o.items() if k.startswith("joint loss")); sr = next(v for k, v in o.items() if k.startswith("shortfall ratio")); gn = o["gain over GARCH-t, pct of its loss (Diebold-Mariano)"]; K = KNOWN7[a]; same = same and (fz[0], fz[1]) == K["fz"] and fz[3] == K["rows"] and sr == K["ratio"] and (gn[MD][0], gn[LV][0]) == K["gain"]
    return same
def stored0():   # r160's published numbers, read from its result file: the counts of 2025 and, by level and period, the breach rates of GARCH-t and the two models by kind of day and the two gains over GARCH-t with their statistics; None if the file is not there
    F0 = os.path.join(DIAG, "r160", "universe.json")
    if not os.path.exists(F0): return None
    J = json.load(open(F0)); K = {"counts": {k: J[k] for k in KNOWN0}}
    for a in AL: o = J["level %s%%" % (100 * a)]; K[a] = {p: dict(breach={k: o[p]["breach, pct: all days / reaction days / days after / ordinary days"][k] for k in (G0, MD, LV)}, gain={k: o[p]["gain over GARCH-t, pct of its loss (Diebold-Mariano)"][k] for k in (MD, LV)}) for p in P0}   # r160 names its levels "level 2.5%" and "level 1.0%"
    return K
def holes(dd, nid, cut):   # holes in a stock's rows: for each row, whether it is more than GAP trading days after the stock's previous row (counted on the dates on which any stock has a row), the trading days from the stock's previous row, and whether the row is that first row or one of the HROWS - 1 after it
    cal = np.unique(dd); pos = np.searchsorted(cal, dd); same = np.r_[False, nid[1:] == nid[:-1]]; g = np.where(same, pos - np.r_[0, pos[:-1]], 1); hole = same & (g > GAP); idx = np.arange(len(dd)); c = np.r_[0, np.cumsum(hole)]; return hole, g, (c[idx + 1] - c[np.maximum(idx - (HROWS - 1), cut[:-1][nid])]) > 0
def anchor(y, qm, em, ql, el, rows, cells, a):   # r157's numbers by r157's definitions: the mean FZ0 of the model (qm, em) and of the model with a leverage term (ql, el) on the rows where both ES are negative, the number of those rows, and the shortfall ratio of the model with a leverage term by kind of day
    ok = rows & (em < 0) & (el < 0); bz = rows & (y <= ql); return dict(fz=(float(L7.fz0(y[ok], qm[ok], em[ok], a).mean()), float(L7.fz0(y[ok], ql[ok], el[ok], a).mean())), rows=int(ok.sum()), ratio={g: float(y[bz & m].mean() / el[bz & m].mean()) for g, m in cells})
def off(A, K):   # how far one set of anchors is from another: the larger difference of the two mean losses, the largest of the shortfall ratios
    return max(abs(A["fz"][0] - K["fz"][0]), abs(A["fz"][1] - K["fz"][1])), max(abs(A["ratio"][g] - K["ratio"][g]) for g in K["ratio"])
def anchor0(y, Q, rows, cells, a, dm):   # r160's numbers by r160's definitions for the forecasts in Q: breach rates by kind of day, pct, and for all but GARCH-t the gain over it, pct of its loss, with r124's statistic
    L = {k: M.pin(y, q, a) for k, q in Q.items()}; base = L[G0][rows].sum(); return dict(breach={k: [100 * float((y <= q)[rows & m].mean()) for g, m in cells] for k, q in Q.items()}, gain={k: [100 * float((L[G0] - L[k])[rows].sum() / base), dm(L[G0] - L[k], rows)] for k in Q if k != G0})
def off0(A, K):   # how far this run is from r160's file: the largest difference of a gain, of its statistic and of a breach rate
    return max(abs(A["gain"][k][0] - K["gain"][k][0]) for k in K["gain"]), max(abs(A["gain"][k][1] - K["gain"][k][1]) for k in K["gain"]), max(abs(x - w) for k in K["breach"] for x, w in zip(A["breach"][k], K["breach"][k]))
def lrv(s):   # the long-run variance of a daily series: Bartlett weights on ten lags, each lag's products averaged over the terms there are (r124's routine, as r175 writes it)
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return v
def nw(s):   # statistic of a daily series, unrounded: its mean over its standard error. None on fewer than twelve days and where the estimate of the long-run variance is not positive (r124's routine returns the mean over a floor there)
    v = lrv(s) if len(s) >= 12 else 0.0; return s.mean() / math.sqrt(max(v / len(s), 1e-18)) if v > 0 else None
def sesum(s):   # standard error of the sum of a daily series, from the same variance; None under the same two conditions
    v = lrv(s) if len(s) >= 12 else 0.0; return math.sqrt(v * len(s)) if v > 0 else None
stat = lambda s: (lambda t: None if t is None else R(t, 2))(nw(s))   # the statistic as it is written to the result file
RN = lambda x, k=3: None if x is None else R(x, k)
# what the reading rule reads off, each comparison with a threshold made on unrounded numbers; None while a threshold is empty or a number is missing
def outcome_pair(dx, T_):   # dx: x(2025) less x(reference)
    return None if T_ is None or dx is None else ("x(2025) is within T of x(reference)" if abs(dx) <= T_ else "x(2025) is below x(reference) by more than T" if dx < 0 else "x(2025) is above x(reference) by more than T")
def apart(t, S_):   # t: a statistic on daily sums
    return None if S_ is None or t is None else bool(abs(t) >= S_)
def outcome_es(t, S_):   # t: the statistic on daily sums of (a) ahead of (c)
    return None if S_ is None or t is None else ("(a) is ahead of (c) with a statistic of S or more" if t >= S_ else "(a) is behind (c) with a statistic of -S or less" if t <= -S_ else "an ES of the trees' own adds nothing measurable to one pooled ratio")
def same_sign(u, w):   # whether two unrounded sums have the same sign; None if either is missing
    return None if u is None or w is None else bool(np.sign(u) == np.sign(w))
def walk(o, path=""):   # every leaf of the result: how many numbers, the paths of numbers that are not finite, the paths of null leaves
    if isinstance(o, dict): rs = [walk(v, path + " / " + str(k)[:60]) for k, v in o.items()]
    elif isinstance(o, (list, tuple)): rs = [walk(v, path + "[%d]" % i) for i, v in enumerate(o)]
    elif o is None: return 0, [], [path]
    elif isinstance(o, (str, bool)): return 0, [], []
    else: return (1, [], []) if np.isfinite(o) else (1, [path], [])
    return sum(r[0] for r in rs), [p for r in rs for p in r[1]], [p for r in rs for p in r[2]]
def differ(pub, own):   # the largest difference between a published list of numbers and this run's, None where either is missing
    return None if pub is None or own is None or any(x is None for x in list(pub) + list(own)) else max(abs(float(p) - float(q)) for p, q in zip(pub, own))
if __name__ == "__main__":
    if not __debug__: sys.exit("refused: the checks of this script are assertions, and python -O switches them off")
    if MAXN < 0 or MAXN > 300: sys.exit("refused: R171_MAXN is the number of stocks of a code test, 1 to 300 (it was %d); without it the script is the full run" % MAXN)
    A7.MAXN = MAXN; FULL = not MAXN; miss = unwritten()   # r167's assemble reads its own module's stock limit
    if FULL and miss: sys.exit("the full run is refused until the author has written the predictions and the thresholds of the reading rule: " + "; ".join(miss))
    s7 = stored7(); assert s7 is not False, "the anchors written in this script are not the numbers in r157's result file"; K0 = stored0(); F9 = os.path.join(DIAG, "r169", "universe.json"); assert not FULL or (s7 and K0 is not None and os.path.exists(F9)), "the result files of r157, r160 and r169 are needed for the full run"; assert K0 is None or K0["counts"] == KNOWN0, "r160's counts for 2025 written in this script are not the numbers in its result file"
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); S9 = np.load(os.path.join(UD, "r169rows.npz")) if os.path.exists(os.path.join(UD, "r169rows.npz")) else None; assert not FULL or S9 is not None, "r169's stored rows are needed for the full run"; Y25 = A7.Y.Y25
    with Pool(NW) as pool:
        D = A7.assemble(pool); y, typ, te, nid, dd, is25, mu, sig, nu = (D[k] for k in ("y", "typ", "te", "nid", "dd", "is25", "mu", "sig", "nu")); N = int(nid.max()) + 1; del D
        cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)].astype(np.int64); n = len(y); assert N == len(cut) - 1; pre = ~te; old = ~is25; o9 = te & old; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; first = cut[:-1]; dm = T.dmf(dd); nold = int(old.sum()); has25 = np.zeros(N, bool); has25[np.unique(nid[is25])] = True; n25 = int(has25.sum())
        # the rows before 2025 must be the stored rows, in the stored order: the stored forecasts of r127 and r157 and the stored rows of r169 are compared row by row
        assert nold == (len(Z["nid"]) if FULL else int(np.searchsorted(Z["nid"], MAXN))), "the rows before 2025 are not the stored rows"; assert np.array_equal(dd[old], Z["d"][:nold]) and np.array_equal(typ[old], Z["typ"][:nold].astype(np.int8)) and np.array_equal(nid[old], Z["nid"][:nold].astype(np.int64)) and np.allclose(y[old], Z["y"][:nold].astype(float), atol=2e-3) and np.array_equal(te[old], Z["te"][:nold]), "the rows before 2025 are not the stored rows in the stored order"
        assert np.allclose(mu[old], Z["mu"][:nold].astype(float), atol=1e-4) and np.allclose(nu[old], Z["nu"][:nold].astype(float), rtol=1e-4) and np.allclose(sig[old], Z["sig"][:nold].astype(float), rtol=1e-6), "GARCH-t's stored estimates are not reproduced"; assert not (pre & is25).any() and np.all(np.diff(dd)[np.diff(nid) == 0] > 0), "rows out of order"
        # holes in the stocks' rows: counted and reported; every row is kept and scored, as in r160, r167, r169 and r175
        hole, hg, hol = holes(dd, nid, cut); HP = (("before 2016", pre), ("2016-2024", o9), ("2025", is25)); HO = {"what a hole is": "consecutive rows of one stock more than %d trading days apart, counted on the dates on which any stock has a row" % GAP, "what is done": "every row is kept and scored, as in r160, r167, r169 and r175; the pair is also given on the scored stock-days within %d rows after a hole" % HROWS, "holes: before 2016, 2016-2024, 2025": [int((hole & m).sum()) for _, m in HP], "stocks with a hole: before 2016, 2016-2024, 2025": [int(len(np.unique(nid[hole & m]))) for _, m in HP], "longest hole, trading days: before 2016, 2016-2024, 2025": [int(hg[hole & m].max()) if (hole & m).any() else 0 for _, m in HP],
                                                                                                                       "scored stock-days within %d rows after a hole: 2016-2024, 2025" % HROWS: [int((hol & o9).sum()), int((hol & is25).sum())], "places in r116's order of the stocks with a hole in 2025": np.unique(nid[hole & is25]).tolist()}
        assert not FULL or all(HO[k] == v for k, v in HOLES.items()), "the holes in the stocks' rows are not those found from the dates alone: %s" % json.dumps(HO)
        lg("%d stocks, %d stock-days: the %d stored rows rebuilt exactly; %d before 2016, %d in 2016-2024, %d in 2025 (%d stocks, %d reaction days, %d days after, %d dates)" % (N, n, nold, int(pre.sum()), int(o9.sum()), int(is25.sum()), n25, int((is25 & r0).sum()), int((is25 & r1).sum()), int(len(np.unique(dd[is25]))))); lg("holes in a stock's rows (consecutive rows more than %d trading days apart), every row kept: %s" % (GAP, json.dumps({k: v for k, v in HO.items() if k[:4] != "what"})))
        C25 = dict(zip(KNOWN0, (n25, int(is25.sum()), int((is25 & r0).sum()), int((is25 & r1).sum()), int(len(np.unique(dd[is25])))))); assert not FULL or C25 == KNOWN0, "the rows of 2025 are not r160's: %s" % json.dumps(C25)
        DD = (y, typ, te, nid, cut); ALIB = C7._lib(); Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0)
        S0 = L7.routine(DD, Clock, False, None, pool); lg("the model, estimated on the rows before 2016: theta %.3f, phi %.4f, rho %.4f, gamma %.4f, lambda %.5f, kappa_1 %.3f" % (*S0["p5"], S0["k5"]))
        if FULL:
            assert abs(S0["p5"][0] - 3.10) < 0.03 and abs(S0["p5"][1] - 0.113) < 0.002 and abs(S0["p5"][2] - 0.876) < 0.002 and abs(S0["p5"][3] - 0.471) < 0.003 and abs(S0["p5"][4] - 0.0042) < 0.0001 and abs(S0["k5"] - 1.80) < 0.01, "the routine does not reproduce the paper's estimates"
            d9 = float(np.quantile(np.abs(S0["v"][o9] / np.load(os.path.join(UD, "r127rows_wide.npz"))["v"].astype(float)[Z["te"]] - 1), 0.99)); assert d9 < 0.01, "the model's stored forecasts for 2016 to 2024 are not reproduced (%.4f)" % d9; lg("the model's stored variances for 2016 to 2024 reproduced: 99th percentile of the relative difference %.5f" % d9)
        S1 = L7.routine(DD, Clock, True, S0["X"], pool); lg("with a leverage term: theta %.3f, gamma %.4f, lambda %.5f, kappa_1 %.3f" % (S1["p5"][0], S1["p5"][3], S1["p5"][4], S1["k5"]))
    muL, sL, nuL = S1["mu"], np.sqrt(S1["v"]), S1["nu"]; muM, sM, nuM = S0["mu"], np.sqrt(S0["v"]), S0["nu"]; per = lambda f, a, nu_: f(a, nu_[first])[nid]   # a Student-t number by stock, laid out by row
    ALLD = np.ones(n, bool); GRP = tuple(zip(DAYS, (ALLD, r0, r1, ro))); PER = (("2016-2024", o9), ("2025", is25)); TEST = {}; SC = {"g": (mu, sig, nu), "m": (muM, sM, nuM), "L": (muL, sL, nuL)}
    OUT = {"universe": "the 1,830 stocks of r116 with the trading days of 2025 appended as in r160, every row kept; every form estimated on days before 2016 and applied unchanged to 2016-2024 and to 2025", "predictions_written_before_run": "see the script header", "how it is read": "see the script header: one pair (the trees against the rule with one pooled quantile, both on the scale of the model with a leverage term), one year, and thresholds written before the run",
           "samples": "%s; %s (the stocks of the first that are still there in 2025); %s" % (P9, P9S, P25), "signs": "A ahead of B: the loss of B less the loss of A, so positive means that A, the first-named, has the lower loss",
           "how a cell is laid out": "a figure in points: [points of GARCH-t's loss over all scored days of the sample; statistic on daily means over the rows of the subset (r124's); statistic on daily sums over all scored days of the sample, a day with no row of the subset counting as zero; the figure in percent of GARCH-t's loss over all rows of the sample on the days of the cell]. A cell for a subset of rows (a kind of day, a cell of the regime, a bin, the rows after a hole) has a fifth element: the figure in percent of GARCH-t's loss on the subset's own rows on the days of the cell, the unit in which a subset of one period can be set against the same subset of another. In units of scale the first and the fourth are percent of the rule's loss in those units. A difference in mean FZ0: [the difference, the two statistics]. A statistic is null on fewer than twelve days and where the estimate of the long-run variance (ten lags) is not positive, and a cell with no row is null. In a cell with few days that estimate can be close to zero, and the statistic is then very large and means little. The crash is February to April 2020.",
           "stocks": N, "stocks with rows in 2025": n25, "holes in the stocks' rows": HO, "stock-days scored: %s; %s; %s" % (P9, P9S, P25): [int(o9.sum()), int((o9 & has25[nid]).sum()), int(is25.sum())], "reaction days: 2016-2024, 2025": [int((o9 & r0).sum()), int((is25 & r0).sum())], "tree settings": C.HGB, "inputs": C.ZX, "the rule's terms": W9.RULE, "levels below the VaR level averaged for the trees' ES from five quantiles": {"%g%%" % (100 * a): [R(100 * t, 4) for t in SUB(a)] for a in AL}}
    if FULL:
        K7 = np.load(os.path.join(UD, "r157rows.npz")); d7 = [float(np.quantile(np.abs((muL + sL * per(M.tq, a, nuL))[o9] / K7["lev_%d" % li].astype(float)[Z["te"]] - 1), 0.999)) for li, a in enumerate(AL)]; assert max(d7) < 1e-3, "r157's stored forecast is not reproduced (%.5f, %.5f)" % tuple(d7); OUT["r157's stored forecast of the model with a leverage term against this run's, 2016-2024: 99.9th percentile of the relative difference, by level"] = [R(x, 6) for x in d7]; lg("r157's stored forecasts reproduced: 99.9th percentile of the relative difference %.6f, %.6f" % tuple(d7))
    # the anchors, before any tree is fitted. r157's joint loss and shortfall ratio by its own definitions and the two gains in quantile loss, 2016-2024; r160's gains and breach rates, 2016-2024 and 2025. Asserted on the universe; on a subset they cannot hold: r157's comparison is printed, and of r160's nothing of this run is printed
    ANC = {}; AK = "anchors: r157's numbers for 2016-2024 and this run's (mean FZ0 of the model and of the model with a leverage term on the days where both ES are negative; those days; the shortfall ratio of the model with a leverage term by kind of day; the two gains over GARCH-t, pct)"; AK0 = "anchors: r160's numbers and this run's, by period (breach rates, pct, on all days, reaction days, days after and ordinary days; gain over GARCH-t, pct of its loss, and its statistic)"; OUT[AK] = {}; OUT[AK0] = {"counts of 2025, r160": KNOWN0, "counts of 2025, this run": C25}
    for a in AL:
        K = KNOWN7[a]; qg, qm, em, ql, el = mu + sig * per(M.tq, a, nu), muM + sM * per(M.tq, a, nuM), muM + sM * per(L7.tes, a, nuM), muL + sL * per(M.tq, a, nuL), muL + sL * per(L7.tes, a, nuL); A = anchor(y, qm, em, ql, el, o9, GRP, a); ANC[a] = A; dz, dr = off(A, K); b0 = M.pin(y[o9], qg[o9], a).sum(); gn = [100 * (1 - M.pin(y[o9], q[o9], a).sum() / b0) for q in (qm, ql)]
        msg = "%g%%: mean FZ0 of the model and of the model with a leverage term %.4f, %.4f (r157: %.4f, %.4f) on %d days (r157: %d); shortfall ratio of the model with a leverage term %s (r157: %s)" % (100 * a, *A["fz"], *K["fz"], A["rows"], K["rows"], json.dumps({g: R(v) for g, v in A["ratio"].items()}), json.dumps(K["ratio"])); bad = "r157's anchors are not reproduced, " + msg + "; gains over GARCH-t %.3f, %.3f (known: %.2f, %.2f)" % (*gn, *K["gain"])
        OUT[AK]["level %g%%" % (100 * a)] = {"r157": K, "this run": {"fz": [R(x, 4) for x in A["fz"]], "rows": A["rows"], "ratio": {g: R(v) for g, v in A["ratio"].items()}, "gain": [R(x, 3) for x in gn]}}
        if FULL: assert abs(gn[0] - K["gain"][0]) < TOLG[0] and abs(gn[1] - K["gain"][1]) < TOLG[1] and A["rows"] == K["rows"] and dz < TOLZ and dr < TOLR, bad
        lg(("r157's anchors reproduced, " if FULL else "code test on %d stocks, where r157's numbers cannot be reproduced and nothing is asserted, " % MAXN) + msg)
        A0 = {p: anchor0(y, {G0: qg, MD: qm, LV: ql}, m, GRP, a, dm) for p, m in zip(P0, (o9, is25))}; OUT[AK0]["level %g%%" % (100 * a)] = {p: {"r160": None if K0 is None else K0[a][p], "this run": {"breach": {k: [R(x, 2) for x in v] for k, v in A0[p]["breach"].items()}, "gain": {k: [R(v[0], 3), v[1]] for k, v in A0[p]["gain"].items()}}, "largest difference: gain, its statistic, a breach rate": None if K0 is None else [R(x, 4) for x in off0(A0[p], K0[a][p])]} for p in P0}; del qg, qm, em, ql, el
        if FULL:
            for p in P0: f0 = off0(A0[p], K0[a][p]); assert f0[0] < TOL0[0] and f0[1] < TOL0[1] and f0[2] < TOL0[2], "r160's numbers for %s at %g%% are not reproduced: %s" % (p, 100 * a, json.dumps(OUT[AK0]["level %g%%" % (100 * a)][p]))
            lg("r160's gains and breach rates reproduced at %g%%, 2016-2024 and 2025: %s" % (100 * a, json.dumps({p: OUT[AK0]["level %g%%" % (100 * a)][p]["largest difference: gain, its statistic, a breach rate"] for p in P0})))
    if MAXN: lg("code test on %d stocks: r160's numbers cannot be reproduced on a subset; this run's gains and breach rates of 2025 are computed, compared and not printed" % MAXN)
    # the trees' five inputs on the three scales, through 2025 (r169's feat reads its own module's globals, which the workers inherit)
    W9.G.update(S=cut, y=y, SC={k: (v[0], v[1]) for k, v in SC.items()})
    with Pool(NW) as pool: res = pool.map(W9.feat, range(N), chunksize=4)
    FE = {lab: np.concatenate([o[lab] for o in res]) for lab in SC}; del res; RU = {}; OUT.update({"stock-days before 2016 in the pooled fits": {}, "scored rows where an input is missing (the rule is switched off there): 2016-2024, 2025": {}, "the rule's coefficients": {}}); CK9 = {}
    # the rule on each scale, as r169: one least-squares regression of log|z| on the five inputs over the rows before 2016 on which every input is present, centred there
    for lab in SC:
        F = FE[lab]; X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); okp = fin & pre
        lbar = float(X5[okp, 0].astype(float).mean()); Dm = W9.design(np.where(fin[:, None], X5, 0.0), lbar); lz = np.log(np.maximum(np.abs(z), W9.FLOOR)); b = np.linalg.lstsq(Dm[okp], lz[okp], rcond=None)[0]; f = np.where(fin, Dm @ b, np.nan); f = np.where(fin, f - float(f[okp].mean()), 0.0); del Dm, lz
        RU[lab] = dict(b=b, f=f, fin=fin, okp=okp, z=z); W9.POOLS[lab] = (X5[okp], F[okp, 5], X5 if lab == "L" else X5[te])   # on L the trees are predicted on every row (the rows before 2016 are needed to choose the days of ES (a) and for the ratio of ES (c)); on g and m on the scored rows
        OUT["stock-days before 2016 in the pooled fits"][SCN[lab]] = int(okp.sum()); OUT["scored rows where an input is missing (the rule is switched off there): 2016-2024, 2025"][SCN[lab]] = [int((o9 & ~fin).sum()), int((is25 & ~fin).sum())]; OUT["the rule's coefficients"][SCN[lab]] = {W9.RULE[j]: R(b[j], 4) for j in range(7)}
        if S9 is not None: CK9["the rule's exponent, largest difference from r169's stored rows, " + SCN[lab]] = float(np.abs(f[old] - S9["rule_" + lab][:nold].astype(float)).max())
    lg("inputs built on three scales and the rule fitted on the stock-days before 2016 with every input (%s): %s" % (json.dumps(OUT["stock-days before 2016 in the pooled fits"]), json.dumps({SCN[l]: [R(x, 4) for x in RU[l]["b"]] for l in SC})))
    FL = FE["L"]; X5, z, f, fin, okp = FL[:, :5], RU["L"]["z"], RU["L"]["f"], RU["L"]["fin"], RU["L"]["okp"]; mlt = np.exp(f); zr = z / mlt; b = RU["L"]["b"]
    # days after a shock, as r169 (its lines; from the model with a leverage term; a day's label uses returns up to the day before), and the regime of this script: ordinary days within WIN trading days after a market-wide shock date
    WIN, ZS, BROAD = W9.WIN, W9.ZS, W9.BROAD; shock = np.abs(z) > ZS; shr = pd.Series(shock).groupby(dd).mean(); cal = shr.index.values; bdate = shr.values >= BROAD; assert np.array_equal(cal, np.unique(dd)); sb = shock & np.isin(dd, cal[bdate]); sf = shock & ~sb
    def after(flag): c = np.concatenate([[0], np.cumsum(flag.astype(np.int64))]); idx = np.arange(len(flag)); lo = np.maximum(idx - WIN, cut[:-1][nid]); return (c[idx] - c[lo]) > 0
    aB = after(sb) & ro; aF = after(sf) & ro & ~aB; aN = ro & ~(aB | aF); cb = np.r_[0, np.cumsum(bdate)]; pc = np.searchsorted(cal, dd); mB = ((cb[pc] - cb[np.maximum(pc - WIN, 0)]) > 0) & ro; onB = bdate[pc]   # mB: a market-wide shock on one of the WIN dates before the row's date, whatever the stock did (known before the day); onB: the row's own date is a market-wide shock date (known only after it)
    SHK = lambda m: [[str(np.datetime64(int(k), "D")), R(100 * v, 1)] for k, v in zip(cal[bdate & m], shr.values[bdate & m])]; OUT["market-wide shocks"] = {"definition": "a date on which at least %g%% of the stocks with a row have a standardised return beyond %g in absolute value under the model with a leverage term (r169's); found from all stocks of the run" % (100 * BROAD, ZS), "dates and share of stocks beyond %g, pct: 2016-2024" % ZS: SHK((cal >= int(dd[te].min())) & (cal < Y25)), "dates and share of stocks beyond %g, pct: 2025" % ZS: SHK(cal >= Y25),
                                                                                                                                                                                                                                            "share of scored stock-days that are ordinary days within %d trading days after such a date, pct: 2016-2024, 2025" % WIN: [R(100 * mB[m].mean(), 2) for m in (o9, is25)], "share of scored stock-days on such a date itself, pct: 2016-2024, 2025": [R(100 * onB[m].mean(), 2) for m in (o9, is25)], "share that are r169's ordinary days after a market-wide shock (the stock itself beyond %g on such a date among its previous %d rows), pct: 2016-2024, 2025" % (ZS, WIN): [R(100 * aB[m].mean(), 2) for m in (o9, is25)]}
    if S9 is not None: CK9["rows before 2025 on which a flag for days after a shock differs from r169's stored one: firm-specific, market-wide"] = [int((aF[old] != S9["aF"][:nold]).sum()), int((aB[old] != S9["aB"][:nold]).sum())]
    if FULL:
        ke = "the rule's exponent, largest difference from r169's stored rows, "; kf = "rows before 2025 on which a flag for days after a shock differs from r169's stored one: firm-specific, market-wide"; assert max(CK9[ke + G0], CK9[ke + LV]) < TOLF and max(CK9[kf]) <= TOLS * nold, "r169's stored rows are not reproduced: %s" % json.dumps(CK9); lg("r169's stored rule and flags reproduced: %s" % json.dumps(CK9))
    # a generalised Pareto tail per stock on z and on z over the rule's multiplier, scale L, rows before 2016
    with Pool(NW) as pool: TL = dict(pool.map(W9.tail, [((kind, i), (zr if kind else z)[s:e][pre[s:e]]) for kind in (0, 1) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))], chunksize=32))
    PT = {kind: np.array([TL[(kind, i)] for i in range(N)]) for kind in (0, 1)}; del TL; OUT["median tail index by stock: on z, on z over the rule's multiplier"] = [R(np.median(PT[0][:, 0])), R(np.median(PT[1][:, 0]))]; lg("extreme-value tails fitted: median tail index %s" % json.dumps(OUT["median tail index by stock: on z, on z over the rule's multiplier"]))
    # the trees, fitted on the rows before 2016: on L the quantile at each level and at the five levels below it, on g and m the quantile at each level
    jobs = [("L", t) for a in AL for t in (a,) + SUB(a)] + [(k, a) for k in ("g", "m") for a in AL]
    with Pool(min(NW, len(jobs))) as pool: ZQ = {(k, t): q for k, t, q in pool.map(W9.fit_job, jobs, chunksize=1)}
    lg("quantile trees fitted: %d fits" % len(jobs)); NA = []; BEL = []; CT = []
    for li, a in enumerate(AL):   # the trees' own tail days before 2016: z at or below the quantile the trees fitted for the day. The second set of trees is fitted on them, and the one ratio of ES (c) is the mean of z over the mean of that quantile on them
        below = okp & (FL[:, 5] <= ZQ[("L", a)]); W9.POOLS["es_%d" % li] = (X5[below], FL[below, 5], X5); NA.append(int(below.sum())); BEL.append(below); CT.append(float(z[below].mean() / ZQ[("L", a)][below].astype(float).mean()))
    with Pool(min(NW, len(AL))) as pool: ZQ.update({(k, t): q for k, t, q in pool.map(W9.fit_job, [("es_%d" % li, None) for li in range(len(AL))], chunksize=1)})
    W9.POOLS.clear(); OUT["stock-days before 2016 at or below the trees' fitted quantile, on which the second set of trees is fitted, by level"] = NA; lg("the second set of trees fitted on %s stock-days; the pooled ratio of ES (c) is %s" % (NA, [R(c, 4) for c in CT]))
    # what is pooled, every number from the rows before 2016 on which every input is present: on each scale and at each level the quantile of z and of z over the rule's multiplier; on L the mean of z at or below each of the two (the pooled ES); and the shortfall ratio of ES (c) on the trees' own tail days on the standardised scale, which the code test prints
    PQ = {lab: np.array([[np.quantile(RU[lab]["z"][RU[lab]["okp"]], a), np.quantile((RU[lab]["z"] / np.exp(RU[lab]["f"]))[RU[lab]["okp"]], a)] for a in AL]) for lab in SC}; PE = np.array([[z[okp][z[okp] <= PQ["L"][li, 0]].mean(), zr[okp][zr[okp] <= PQ["L"][li, 1]].mean()] for li in range(len(AL))])
    CSR = [float(z[BEL[li]].mean() / np.minimum(ZQ[("L", a)].astype(float) * CT[li], ZQ[("L", a)].astype(float))[BEL[li]].mean()) for li, a in enumerate(AL)]
    # the stored rows: the rows, the returns and every forecast, written before anything of the trees, the rule or a tail is scored. Every table below is computed from this file as it is read back. What is scored is stored in the precision in which it was computed (the trees' numbers in single precision, as r169's fit_job returns them, everything else in double), so that what is read back is what was fitted
    SAVE = dict(d=dd, nid=nid, typ=typ, te=te, is25=is25, y=y, muG=mu, sigG=sig, nuG=nu, muM=muM, vM=S0["v"], nuM=nuM, muL=muL, vL=S1["v"], nuL=nuL, hL=S1["h"].astype(np.float32), rule=f, rule_g=RU["g"]["f"], rule_m=RU["m"]["f"], rule_b=np.array(b, float), every_input_before_2016=okp, pooled_quantiles=PQ["L"], pooled_quantiles_g=PQ["g"], pooled_quantiles_m=PQ["m"], pooled_means_below=PE,
                tail=PT[0], tail_rule=PT[1], ratio_c=np.array(CT, float), aF=aF, aB=aB, after_market_wide_date=mB, on_market_wide_date=onB, after_hole=hol, levels=np.array(AL))
    for li, a in enumerate(AL): SAVE.update({"zq_%d" % li: ZQ[("L", a)], "es_trees_%d" % li: ZQ[("es_%d" % li, None)], "zq_g_%d" % li: ZQ[("g", a)], "zq_m_%d" % li: ZQ[("m", a)], **{"zq_%d_below_%d" % (li, j): ZQ[("L", t)] for j, t in enumerate(SUB(a))}})   # zq_*_below_*: the five sets of quantile trees whose mean is ES (b)
    TMP = None if FULL else tempfile.TemporaryDirectory(prefix="r171_test_"); ROWF = os.path.join(UD if FULL else TMP.name, "r171rows.npz"); np.savez_compressed(ROWF, **SAVE); lg("the stored rows written before scoring (%d arrays, %s)" % (len(SAVE), "data/panels/crsp_universe/r171rows.npz" if FULL else "a temporary folder"))   # licensed returns are in the file and behind the rows: it stays in data/. A code test writes to a temporary folder only
    # nothing computed above is kept for the tables: the arrays are dropped and read back from the file
    for k_ in ("S", "y", "SC"): W9.G.pop(k_, None)
    del SAVE, DD, Clock, gd, nrs, FE, FL, X5, z, zr, mlt, f, fin, okp, RU, ZQ, PT, CT, BEL, PQ, PE, S0, S1, y, typ, te, nid, dd, is25, mu, sig, nu, muM, sM, nuM, muL, sL, nuL, aF, aB, aN, mB, onB, hol, hole, hg, pre, old, o9, r0, r1, ro, has25, first, cut, ALLD, GRP, PER, SC, b
    K = (lambda Zs: {k: Zs[k] for k in Zs.files})(np.load(ROWF)); y, typ, te, nid, dd, is25, mu, sig, nu, muM, nuM, muL, nuL, f, okp, aF, aB, mB, onB, hol = (K[k] for k in ("y", "typ", "te", "nid", "d", "is25", "muG", "sigG", "nuG", "muM", "nuM", "muL", "nuL", "rule", "every_input_before_2016", "aF", "aB", "after_market_wide_date", "on_market_wide_date", "after_hole"))
    sM, sL, mlt = np.sqrt(K["vM"]), np.sqrt(K["vL"]), np.exp(f); RF = {"g": K["rule_g"], "m": K["rule_m"], "L": f}; PQ = {"g": K["pooled_quantiles_g"], "m": K["pooled_quantiles_m"], "L": K["pooled_quantiles"]}; PE = K["pooled_means_below"]; PT = {0: K["tail"], 1: K["tail_rule"]}; CT = [float(c) for c in K["ratio_c"]]; assert tuple(K["levels"]) == AL
    ZQ = {}
    for li, a in enumerate(AL): ZQ.update({("L", a): K["zq_%d" % li], ("es_%d" % li, None): K["es_trees_%d" % li], ("g", a): K["zq_g_%d" % li], ("m", a): K["zq_m_%d" % li], **{("L", t): K["zq_%d_below_%d" % (li, j)] for j, t in enumerate(SUB(a))}})
    assert len(y) == n; cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n].astype(np.int64); first = cut[:-1]; assert N == len(cut) - 1; pre = ~te; old = ~is25; o9 = te & old; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; aN = ro & ~(aB | aF); has25 = np.zeros(N, bool); has25[np.unique(nid[is25])] = True
    ALLD = np.ones(n, bool); GRP = tuple(zip(DAYS, (ALLD, r0, r1, ro))); PER = (("2016-2024", o9), ("2025", is25)); SC = {"g": (mu, sig, nu), "m": (muM, sM, nuM), "L": (muL, sL, nuL)}; OUT["the stored rows"] = "data/panels/crsp_universe/r171rows.npz: the rows, the returns and every forecast, written before anything of the trees, the rule or a tail was scored; every table in this file is computed from the stored rows as read back (%d arrays)" % len(K)
    # the scored rows, 2016-2024 and 2025, and the sums by day from which every cell is made
    ix = np.flatnonzero(te); ns = len(ix); ys = y[ix]; s25 = is25[ix]; days = np.unique(dd[ix]); nd = len(days); dpos = np.searchsorted(days, dd[ix]); dday = days.astype("datetime64[D]"); dyr = dday.astype("datetime64[Y]").astype(int) + 1970; d25 = days >= Y25; dcr = (dday >= CRASH[0]) & (dday <= CRASH[1]); in25 = has25[nid[ix]]; grp = dpos * 2 + in25; ONE = np.ones(ns); assert in25[s25].all() and np.array_equal(d25[dpos], s25)
    dsum = lambda v, m=None: (np.bincount(grp, weights=v, minlength=2 * nd) if m is None else np.bincount(grp[m], weights=v[m], minlength=2 * nd)).reshape(nd, 2)   # sums by day, apart for the stocks without and with rows in 2025
    CALL = dsum(ONE); dcnt = lambda m=None: CALL if m is None else np.bincount(grp[m], minlength=2 * nd).reshape(nd, 2).astype(float); ser = lambda S2, col: S2.sum(-1) if col is None else S2[..., col]; SAMP = ((P9, ~d25, None), (P9S, ~d25, 1), (P25, d25, 1)); YRS = range(2016, 2025)
    splits = lambda name, per_: (("all days", per_),) if name == P25 else (("all days", per_), ("the crash", per_ & dcr), ("all other days", per_ & ~dcr))
    def cells(v, m=None, den=None, k=3, own=None):   # a row quantity v summed over the rows of m, for each sample and each cell; den: sums by day of the quantity whose total is the base (GARCH-t's loss for points), or None for a mean over rows; own: the same quantity by row, from which a cell for a subset m takes the base of its fifth element. The layout is in the result file under "how a cell is laid out"
        S2, C2 = dsum(v, m), dcnt(m); O2 = None if own is None or m is None else dsum(own, m); o = {}
        for name, per_, col in SAMP:
            S, Cn = ser(S2, col), ser(C2, col); B = None if den is None else ser(den, col); Bo = None if O2 is None else ser(O2, col)
            def one(D):
                kk = D & (Cn > 0)
                if not kk.any(): return None
                t = S[D].sum(); r = [R(t / Cn[D].sum(), k) if B is None else R(100 * t / B[per_].sum(), k), stat(S[kk] / Cn[kk]), stat(np.where(D, S, 0.0)[per_])]; r = r if B is None else r + [R(100 * t / B[D].sum(), k)]; return r if Bo is None else r + [R(100 * t / Bo[D].sum(), k)]
            e = {g: one(D) for g, D in splits(name, per_)}
            if name != P25: e["by year"] = {str(j): one(per_ & (dyr == j)) for j in YRS}
            o[name] = e
        return o
    def quot(num, den, m=None, scale=1.0, k=3):   # scale times the sum of num over the sum of den on the rows of m, for each sample, all days, the crash and all other days; null where m has no row
        S2, D2, C2 = dsum(num, m), dsum(den, m), dcnt(m); return {name: {g: (R(scale * ser(S2, col)[D].sum() / ser(D2, col)[D].sum(), k) if ser(C2, col)[D].sum() > 0 and ser(D2, col)[D].sum() != 0 else None) for g, D in splits(name, per_)} for name, per_, col in SAMP}
    def exact(v, m, name):   # for a comparison with a threshold, unrounded: the sum of v over the rows of m in a sample (None if it has no such row) and its statistic on daily sums over the sample's days
        per_, col = next((p_, c_) for n_, p_, c_ in SAMP if n_ == name); S = ser(dsum(v, m), col); return (float(S[per_].sum()) if ser(dcnt(m), col)[per_].sum() > 0 else None), nw(S[per_])
    count = lambda m=None: {name: {g: int(ser(dcnt(m), col)[D].sum()) for g, D in splits(name, per_)} for name, per_, col in SAMP}
    r0s, r1s, ros, aFs, aBs, aNs, mBs, onBs, hols = (x[ix] for x in (r0, r1, ro, aF, aB, aN, mB, onB, hol)); KIN = (("all days", None), ("reaction days", r0s), ("day after", r1s), ("ordinary days", ros)); KD5 = (("reaction days", r0s), ("day after", r1s), ("ordinary days after a firm-specific shock", aFs), ("ordinary days after a market-wide shock", aBs), ("other ordinary days", aNs))
    OUTR = ~mBs & ~onBs; REG = (("ordinary days within %d trading days after a market-wide shock date" % WIN, mBs), ("the market-wide shock dates themselves: the rows of such a date that are not in the cell above (a label known only after the day)", onBs & ~mBs), ("outside the regime: all other days of the sample", OUTR)); assert np.array_equal(sum(m.astype(int) for _, m in REG), np.ones(ns, int)), "the three cells of the regime do not divide the scored rows"
    OUT["share of scored stock-days by kind of day, pct"] = {g: quot(m.astype(float), ONE, None, 100, 2) for g, m in KD5 + REG + (("within %d rows after a hole" % HROWS, hols),)}; RULE = {}; ESR = {}
    for li, a in enumerate(AL):
        lev = "level %g%%" % (100 * a); zq = ZQ[("L", a)].astype(float); ea_raw = ZQ[("es_%d" % li, None)].astype(float); eb_raw = np.mean([ZQ[("L", t)].astype(float) for t in SUB(a)], axis=0)
        qP, qR = (float(x) for x in PQ["L"][li]); eP, eR = (float(x) for x in PE[li])
        # standardised VaR and ES of each forecast on the scale L; the trees' ES capped at their VaR
        ZV = {LV: per(M.tq, a, nuL), LE: PT[0][nid, IV(li)], LP: np.full(n, qP), RP: mlt * qR, RE: mlt * PT[1][nid, IV(li)], TR: zq}
        ZE = {LV: per(L7.tes, a, nuL), LE: PT[0][nid, IE(li)], LP: np.full(n, eP), RP: mlt * eR, RE: mlt * PT[1][nid, IE(li)], TA: np.minimum(ea_raw, zq), TB: np.minimum(eb_raw, zq), TC: np.minimum(zq * CT[li], zq)}
        Q = {G0: mu + sig * per(M.tq, a, nu), MD: muM + sM * per(M.tq, a, nuM), **{k: muL + sL * v for k, v in ZV.items()}}; E = {G0: mu + sig * per(L7.tes, a, nu), MD: muM + sM * per(L7.tes, a, nuM), **{k: muL + sL * v for k, v in ZE.items()}}; VOF = {k: (TR if k in (TA, TB, TC) else k) for k in E}   # the VaR that goes with each ES
        A2 = anchor(y, Q[MD], E[MD], Q[LV], E[LV], o9, GRP, a); assert A2["rows"] == ANC[a]["rows"] and max(off(A2, ANC[a])) < 1e-9, "the VaR and ES that are scored are not the ones that were anchored to r157"
        def ratio(k, m):   # mean return on the forecast's breach days among rows m over its mean ES on those days (all rows; used for the estimation sample)
            bz = m & (y <= Q[VOF[k]]); return R(float(y[bz].mean() / E[k][bz].mean())) if bz.any() else None
        o = {"pooled numbers of z before 2016: quantile, mean at or below it; the same for z over the rule's multiplier": [R(qP, 4), R(eP, 4), R(qR, 4), R(eR, 4)], "ES (c): the pooled ratio used (the mean of z over the mean of the trees' quantile on the trees' tail days before 2016); the ratio from raw z (pooled mean at or below the pooled quantile over that quantile), not used": [R(CT[li], 4), R(eP / qP, 4)]}
        o["the trees' ES: share of days on which the cap at their VaR binds, pct (2016-2024, 2025)"] = {k: [R(100 * (raw > zq)[pm].mean(), 3) if pm.any() else None for _, pm in PER] for k, raw in ((TA, ea_raw), (TB, eb_raw), (TC, zq * CT[li]))}; o["days on which the trees' standardised quantile is not negative: 2016-2024, 2025"] = [int((zq >= 0)[pm].sum()) for _, pm in PER]
        o["standardised ES over standardised VaR on scored days: mean, 5th and 95th percentile"] = {k: [R(x, 4) for x in (lambda r_: (r_.mean(), np.quantile(r_, 0.05), np.quantile(r_, 0.95)))((ZE[k] / (zq if VOF[k] == TR else ZV[k]))[te])] for k in ZE}
        TEST[lev] = all(np.isfinite(q[te]).all() for q in Q.values()) and all(np.isfinite(e[te]).all() for e in E.values()) and all(bool((E[k] <= Q[VOF[k]] + 1e-12)[te].all()) for k in E); TEST[lev + ", share of scored days on which every ES is negative, pct"] = R(100 * np.all([e[te] < 0 for e in E.values()], axis=0).mean(), 3); TEST[lev + ", cap binds on pct of scored days: second set of trees, five quantiles"] = [R(100 * (raw > zq)[te].mean(), 3) for raw in (ea_raw, eb_raw)]
        TEST[lev + ", ES (c): the pooled ratio, the ratio from raw z that it replaces, and its shortfall ratio in the estimation sample on the standardised scale and in returns"] = [R(CT[li], 4), R(eP / qP, 4), R(CSR[li], 4), ratio(TC, okp)]
        o["before 2016 (the estimation sample; every forecast on the days with every input)"] = {"breach, pct": {k: R(100 * (y <= Q[k])[okp].mean(), 3) for k in Q}, "shortfall ratio: mean return on breach days over the mean forecast ES on those days": {k: ratio(k, okp) for k in E}}
        # from here on the scored rows only. First the tables on the scale L
        Qs = {k: q[ix] for k, q in Q.items()}; Es = {k: e[ix] for k, e in E.items()}; del Q, E, ZV, ZE; L = {k: M.pin(ys, q, a) for k, q in Qs.items()}; BASE = dsum(L[G0]); BR = {k: ys <= q for k, q in Qs.items()}; okz = np.all([e < 0 for e in Es.values()], axis=0); FZ = {k: L7.fz0(ys, Qs[VOF[k]], np.minimum(Es[k], -1e-9), a) for k in Es}; CONV = (LV, LE, LP, RP, RE)
        sr = lambda k, m=None: (lambda bz: quot(ys * bz, Es[k] * bz, bz if m is None else bz & m))(BR[VOF[k]])   # the shortfall ratio on the scored rows of m
        ok7 = ~s25 & (Es[MD] < 0) & (Es[LV] < 0); bz7 = ~s25 & BR[LV]; assert abs(FZ[MD][ok7].mean() - ANC[a]["fz"][0]) < 1e-9 and abs(FZ[LV][ok7].mean() - ANC[a]["fz"][1]) < 1e-9 and abs(ys[bz7].mean() / Es[LV][bz7].mean() - ANC[a]["ratio"]["all days"]) < 1e-9 and abs(sr(LV)[P9]["all days"] - ANC[a]["ratio"]["all days"]) < 0.00051,"the joint loss or the shortfall ratio that is reported is not the one that was anchored to r157"
        pts = lambda k1, k2, m=None: cells(L[k2] - L[k1], m, BASE, 3, L[G0])   # k1 ahead of k2 in quantile loss on the rows of m
        jl = lambda k1, k2, m=None: cells(FZ[k2] - FZ[k1], okz if m is None else okz & m, None, 5)   # k1 ahead of k2 in mean FZ0 on the rows of m where every forecast's ES is negative
        o["tables on the scale of the model with a leverage term"] = {
            "gain over GARCH-t in quantile loss, pct of its loss": {k: pts(k, G0) for k in list(Qs)[1:]},
            "breach, pct, by kind of day": {k: {g: quot(BR[k].astype(float), ONE, m, 100, 2) for g, m in KIN} for k in Qs},
            "quantile loss: the trees ahead of each conventional form, by kind of day": {k: {g: pts(TR, k, m) for g, m in KIN} for k in CONV},
            "quantile loss: each form ahead of the scale's own Student-t quantile": {k: pts(k, LV) for k in (LE, LP, RP, RE, TR)},
            "joint loss (FZ0): days used, those where every forecast's ES is negative": count(okz), "joint loss (FZ0): days used, pct of the sample's days": quot(okz.astype(float), ONE, None, 100, 3),
            "joint loss (FZ0), mean, by kind of day": {k: {g: quot(FZ[k], ONE, okz if m is None else okz & m, 1.0, 4) for g, m in KIN} for k in Es},
            "joint loss (FZ0): the trees with each ES ahead of a conventional forecast, difference in mean FZ0, by kind of day": {"%s | %s" % (k1, k2): {g: jl(k1, k2, m) for g, m in KIN} for k1 in (TA, TB, TC) for k2 in (LV, RE, RP)},
            "joint loss (FZ0): an ES of the trees' own ahead of the pooled ratio on the same VaR, difference in mean FZ0": {k1: jl(k1, TC) for k1 in (TA, TB)},
            "joint loss (FZ0): each form ahead of the scale's own Student-t forecast, difference in mean FZ0": {k: jl(k, LV) for k in (LE, LP, RP, RE, TA, TB, TC)},
            "shortfall ratio: mean return on breach days over the mean forecast ES on those days, by kind of day": {k: {g: sr(k, m) for g, m in KIN} for k in Es},
            "breach days behind the shortfall ratio, by kind of day": {k: {g: count(BR[k] if m is None else BR[k] & m) for g, m in KIN} for k in Qs}}
        TL_ = o["tables on the scale of the model with a leverage term"]; e_ac = TL_["joint loss (FZ0): an ES of the trees' own ahead of the pooled ratio on the same VaR, difference in mean FZ0"][TA]; (u9, sac), (u25, _) = exact(FZ[TC] - FZ[TA], okz, P9), exact(FZ[TC] - FZ[TA], okz, P25); assert (sac is None) == (e_ac[P9]["all days"][2] is None) and (sac is None or abs(sac - e_ac[P9]["all days"][2]) <= 0.00501), "the statistic that decides (B) is not the one that is written"
        ESR[lev] = {"(a) ahead of (c) on the trees' one VaR, difference in mean FZ0 and two statistics: %s; %s; %s" % (P9, P9S, P25): [e_ac[s_]["all days"] for s_ in (P9, P9S, P25)], "(a) ahead of the rule with one pooled quantile and the pooled mean below it, the same": [TL_["joint loss (FZ0): the trees with each ES ahead of a conventional forecast, difference in mean FZ0, by kind of day"]["%s | %s" % (TA, RP)]["all days"][s_]["all days"] for s_ in (P9, P9S, P25)], "S": S_STAT,
                    "outcome on 2016-2024, all stocks, by the statistic on daily sums": outcome_es(sac, S_STAT), "the sign of (a) less (c) in 2025 is that of 2016-2024, all stocks": same_sign(u25, u9)}
        # the pair on each scale: T the trees, R the rule with one pooled quantile, P one pooled quantile, and the scale's own Student-t quantile
        PAIR = {}
        for lab, (mu_, sc_, nu_) in SC.items():
            fl = RF[lab]; qPl, qRl = (float(x) for x in PQ[lab][li]); zqs = (ZQ[("L", a)][ix] if lab == "L" else ZQ[(lab, a)]).astype(float); mt, st, fs = mu_[ix], sc_[ix], fl[ix]
            qT, QR, QP, QO = mt + st * zqs, mt + st * np.exp(fs) * qRl, mt + st * qPl, (mu_ + sc_ * per(M.tq, a, nu_))[ix]; LT, LR, LPL, LO = (M.pin(ys, q, a) for q in (qT, QR, QP, QO)); d = LR - LT; bT, bR = (ys <= qT).astype(float), (ys <= QR).astype(float); pc_ = lambda v, m=None: cells(v, m, BASE, 3, L[G0])
            if lab == "L": assert np.allclose(qT, Qs[TR], rtol=1e-12, atol=0) and np.allclose(QR, Qs[RP], rtol=1e-12, atol=0) and np.allclose(QP, Qs[LP], rtol=1e-12, atol=0) and np.allclose(QO, Qs[LV], rtol=1e-12, atol=0), "the pair on the scale with a leverage term is not built from the forecasts of the tables on that scale"
            if S9 is not None and "q_%s_%d" % (lab, li) in S9.files: CK9["%s, %s: the trees' quantile of 2016-2024 against r169's stored one, 99.9th percentile of the relative difference" % (lev, SCN[lab])] = float(np.quantile(np.abs(qT[~s25] / S9["q_%s_%d" % (lab, li)][:int((~s25).sum())].astype(float) - 1), 0.999))
            e = {"pooled quantiles of z before 2016: plain, after the rule": [R(qPl, 4), R(qRl, 4)], "gain over GARCH-t in quantile loss, pct of its loss": {k: pc_(L[G0] - l) for k, l in (("the scale's own Student-t quantile", LO), ("one pooled quantile", LPL), ("the rule and one pooled quantile", LR), ("the trees", LT))},
                 "breach, pct: the trees, the rule with one pooled quantile; by kind of day and by regime": {g: [quot(bT, ONE, m, 100, 2), quot(bR, ONE, m, 100, 2)] for g, m in KIN + KD5[2:] + REG}, K1: pc_(d),
                 KLAD: {"the trees ahead of one pooled quantile": pc_(LPL - LT), "the rule ahead of one pooled quantile": pc_(LPL - LR), "the trees ahead of the scale's own quantile": pc_(LO - LT), "share of the trees' gain over one pooled quantile that the rule reproduces, pct": quot(LPL - LR, LPL - LT, None, 100, 1)},
                 KKIND: {g: pc_(d, m) for g, m in KD5}, K2: {g: pc_(d, m) for g, m in REG}, "the pair on the scored stock-days within %d rows after a hole in the stock's rows" % HROWS: pc_(d, hols)}
            # (3) combination, as r175: the equal-weight average, the convexity term, the slopes at the two ends, the best weight on a grid of 0.02
            LC = M.pin(ys, 0.5 * qT + 0.5 * QR, a); s0 = ((ys <= QR) - a) * (qT - QR); s1 = ((ys <= qT) - a) * (qT - QR); LWF = np.stack([dsum(M.pin(ys, w * qT + (1 - w) * QR, a)) for w in WF]); ST, SR_, SC_ = dsum(LT), dsum(LR), dsum(LC); WB = {}; LOW = {}
            for name, per_, col in SAMP:
                Sw = ser(LWF, col); Bs = ser(BASE, col)[per_].sum(); WB[name] = {}; LOW[name] = {}
                for g, D in splits(name, per_):
                    tw = Sw[:, D].sum(1); three = (ser(SC_, col)[D].sum(), ser(ST, col)[D].sum(), ser(SR_, col)[D].sum()); LOW[name][g] = ("the equal-weight average", "the trees", "the rule")[int(np.argmin(three))]
                    if g != "the crash": WB[name][g] = {"within [0, 1]": float(WF[IN01][int(np.argmin(tw[IN01]))]), "from -0.5 to 1.5": float(WF[int(np.argmin(tw))]), "loss of w T + (1 - w) R ahead of R, points, w = 0, 0.1, ..., 1": [R(100 * (tw[W0] - x) / Bs) for x in tw[WGI]]}
            e[K3] = {"the equal-weight average ahead of the rule": pc_(LR - LC), "the equal-weight average ahead of the trees": pc_(LT - LC), "which of the three has the lowest loss": LOW, "G, the mean of the two losses less the loss of the average (never negative)": pc_(0.5 * (LT + LR) - LC),
                     "slope of the loss of w T + (1 - w) R at w = 0, points per unit weight (negative: weight on the trees lowers the rule's loss)": pc_(s0), "slope at w = 1, points per unit weight (positive: weight on the rule lowers the trees' loss)": pc_(s1), KW: WB}
            # (4) the loss in units of scale, as r175; (5) rows by the trees' own log multiplier, edges from the scored rows of 2016-2024 on all stocks
            e[K4] = cells(d / st, None, dsum(LR / st)); okq = zqs < 0; lt = np.where(okq, np.log(np.where(okq, zqs / qPl, 1.0)), np.nan); lr = fs + math.log(qRl / qPl); edges = np.quantile(lt[okq & ~s25], BINQ); bn = np.searchsorted(edges, lt)
            e[K5] = {"the log multipliers": "the trees: log of their standardised quantile over the pooled quantile; the rule: x'b plus the log of the ratio of the two pooled quantiles", "edges: the 1st, 10th, 50th and 90th percentile of the trees' log multiplier over the scored rows of 2016-2024, all stocks": [R(x, 4) for x in edges], "rows on which the trees' quantile is not below the mean (left out)": count(~okq),
                     "bins": {nm: {"share of the sample's rows, pct": quot(mk.astype(float), ONE, None, 100, 2), "mean log multiplier: the trees, the rule": [quot(np.where(mk, lt, 0.0), ONE, mk, 1.0, 4), quot(lr, ONE, mk, 1.0, 4)], "the pair": pc_(d, mk), "breach, pct: the trees, the rule": [quot(bT, ONE, mk, 100, 2), quot(bR, ONE, mk, 100, 2)]} for nm, mk in ((nm, (bn == j) & okq) for j, nm in enumerate(BINN))}}
            PAIR[SCN[lab]] = e
            if lab == "L":   # the reading rule: three comparisons of the pair between 2025 and 2016-2024 on the stocks with rows in 2025, each in percent of GARCH-t's loss on the same rows; unrounded until written
                def compare(m, Dref, decides):   # m: the rows (None: all); Dref: the days of 2016-2024 that are the reference. The standard error of x is that of the daily sums of the numerator over the base, the base taken as fixed
                    Sd, Bd = ser(dsum(d, m), 1), ser(dsum(L[G0], m), 1); xq = lambda D: float(100 * Sd[D].sum() / Bd[D].sum()) if Bd[D].sum() > 0 else None
                    def side(per_, D): sq = np.where(D, Sd, 0.0)[per_]; se = sesum(sq); return xq(D), (None if se is None or xq(D) is None else float(100 * se / Bd[D].sum())), nw(sq)
                    (x25, e25, t25), (x9, e9, _) = side(d25, d25), side(~d25, Dref); xy = {str(j): xq(Dref & (dyr == j)) for j in YRS}; dx = None if x25 is None or x9 is None else x25 - x9; dy = {j: (None if x is None or x9 is None else x - x9) for j, x in xy.items()}; dv = [x for x in dy.values() if x is not None]
                    c = {KX: RN(x25), "standard error of x(2025), from daily sums": RN(e25), KXT: RN(t25, 2), KXR: RN(x9), "standard error of x(reference), from daily sums": RN(e9), "x(2025) less x(reference)": RN(dx),
                         "standard error of the difference: the square root of the sum of the two squared standard errors (the periods do not overlap)": None if e25 is None or e9 is None else R(math.hypot(e25, e9)), KXY: {j: RN(x) for j, x in xy.items()}, "each single year less x(reference)": {j: RN(x) for j, x in dy.items()},
                         "single years less x(reference): root mean square, largest in absolute value": [R(math.sqrt(np.mean(np.square(dv)))), R(max(abs(x) for x in dv))] if dv else None}
                    if decides: c.update({"outcome": outcome_pair(dx, T_PAIR[a]), "2025 on its own tells the two forecasts apart on these days (statistic on daily sums of S or more in absolute value)": apart(t25, S_STAT)})
                    return c
                RULE[lev] = {"what is compared": "x, the trees' lead over the rule with one pooled quantile in quantile loss, in percent of GARCH-t's loss on the same rows, on the stocks with rows in 2025; every comparison with T or with S is made on unrounded numbers", KR2: compare(OUTR, ~d25, True), KR1: compare(None, ~d25, True), KR3: compare(None, ~d25 & ~dcr, False), "T": T_PAIR[a], "S": S_STAT, "which of the three has the lowest loss in 2025": LOW[P25]["all days"]}
                r2, r1, r3, c2, c1 = RULE[lev][KR2], RULE[lev][KR1], RULE[lev][KR3], e[K2][REG[2][0]], e[K1]; el = lambda c, i: None if c is None else c[i]   # the rule's numbers are the cells' numbers: the fourth element of a whole sample, the fifth of the cell outside the regime
                assert (r1[KX], r1[KXT], r1[KXR], r3[KX], r3[KXR], r2[KX], r2[KXT], r2[KXR]) == (el(c1[P25]["all days"], 3), el(c1[P25]["all days"], 2), el(c1[P9S]["all days"], 3), el(c1[P25]["all days"], 3), el(c1[P9S]["all other days"], 3), el(c2[P25]["all days"], 4), el(c2[P25]["all days"], 2), el(c2[P9S]["all days"], 4)) and all(r1[KXY][str(j)] == el(c1[P9S]["by year"][str(j)], 3) and r2[KXY][str(j)] == el(c2[P9S]["by year"][str(j)], 4) for j in YRS), "the numbers of the reading rule are not those of the cells"
            del LWF
        o["the pair on each scale"] = PAIR; OUT[lev] = o
        if FULL: lg("%s: %s" % (lev, json.dumps(o)[:8000]))
    OUT["the reading rule: the pair on the scale of the model with a leverage term"] = RULE; OUT["the reading of (B): the trees' own ES"] = ESR
    # published numbers of 2016-2024 on the 1,830 stocks that this run computes again, each beside this run's (this run's sample "2016-2024, all stocks"). Compared in the code test too, where they cannot agree and nothing is printed
    PUB = {}; rd = lambda p: json.load(open(p)) if os.path.exists(p) else None; J9, JY, J5 = rd(F9), rd(os.path.join(DIAG, "r169", "by_year.json")), rd(os.path.join(DIAG, "r175", "universe.json")); R5 = {"all days": "all days", "the crash": "the crash", "outside the crash": "all other days"}
    for a in AL:
        lev = "level %g%%" % (100 * a); PUB[lev] = {}
        for lab in SC:
            e = OUT[lev]["the pair on each scale"][SCN[lab]]; rows = []; add = lambda what, pub, own: rows.append({"what": what, "published": pub, "this run": own, "largest difference": (lambda x: None if x is None else R(x, 4))(differ(pub, own))}); cell9 = lambda c, g="all days": c[P9][g]
            if J9 is not None:
                lad = J9[lev]["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][SCN[lab]]; g9 = J9[lev]["gain over GARCH-t, pct of its loss (Diebold-Mariano)"]
                for what, pub, own in (("r169, the pair, all days: points, statistic on daily means", lad["trees ahead of the rule with one pooled quantile"]["all days"], cell9(e[K1])[:2]), ("r169, the trees ahead of one pooled quantile", lad["trees ahead of one pooled quantile"]["all days"], cell9(e[KLAD]["the trees ahead of one pooled quantile"])[:2]), ("r169, the rule ahead of one pooled quantile", lad["the rule, one pooled quantile on both sides"]["all days"], cell9(e[KLAD]["the rule ahead of one pooled quantile"])[:2]),
                                       ("r169, the trees ahead of the scale's own quantile", lad["trees ahead of the scale's own quantile"]["all days"], cell9(e[KLAD]["the trees ahead of the scale's own quantile"])[:2]), ("r169, share of the trees' gain over one pooled quantile that the rule reproduces, pct", [lad["share of the trees' gain over one pooled quantile that the rule reproduces, pct"]], [e[KLAD]["share of the trees' gain over one pooled quantile that the rule reproduces, pct"][P9]["all days"]])): add(what, pub, own)
                if lab == "L":
                    for k in (LV, LE, LP, RP, RE, TR): add("r169, gain over GARCH-t (r169 prints two decimals): " + k, g9[k], cell9(OUT[lev]["tables on the scale of the model with a leverage term"]["gain over GARCH-t in quantile loss, pct of its loss"][k])[:2])
            if JY is not None:
                by = JY[lev][SCN[lab]]; kd = by["by kind of day: points; statistic on daily means of that kind; statistic on daily sums"]["all years"]
                for what, pub, own in [("r169 by year, the crash", by["February to April 2020"], cell9(e[K1], "the crash")[:2]), ("r169 by year, all other days", by["all but February to April 2020"], cell9(e[K1], "all other days")[:2])] + [("r169 by year, %d" % j, by["by year"][str(j)], cell9(e[K1], "by year")[str(j)][:2]) for j in YRS] + [("r169 by year, %s: points and two statistics" % g, kd[g], cell9(e[KKIND][g])[:3]) for g, _ in KD5]: add(what, pub, own)
            if J5 is not None:
                r5 = J5[lev][SCN[lab]]; A5 = r5["A. combination"]; B5 = next(v for k, v in r5.items() if k.startswith("B. weighting")); w5 = A5["the same on a grid of 0.02: within [0, 1]; from -0.5 to 1.5; outside the crash within [0, 1]; outside the crash from -0.5 to 1.5"]; wo = e[K3][KW][P9]
                for g5, g in R5.items():
                    for what, pub, own in (("r175, the pair, %s: points and two statistics" % g5, r5["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"][g5], cell9(e[K1], g)[:3]), ("r175, the equal-weight average ahead of the rule, %s" % g5, A5["equal weight ahead of R"][g5], cell9(e[K3]["the equal-weight average ahead of the rule"], g)[:3]), ("r175, the equal-weight average ahead of the trees, %s" % g5, A5["equal weight ahead of T"][g5], cell9(e[K3]["the equal-weight average ahead of the trees"], g)[:3]),
                                           ("r175, slope at w = 0, %s: points per unit weight, statistic on daily sums" % g5, A5["slope of the loss at w = 0"][g5], (lambda c: None if c is None else [c[0], c[2]])(cell9(e[K3]["slope of the loss of w T + (1 - w) R at w = 0, points per unit weight (negative: weight on the trees lowers the rule's loss)"], g))), ("r175, slope at w = 1, %s" % g5, A5["slope of the loss at w = 1"][g5], (lambda c: None if c is None else [c[0], c[2]])(cell9(e[K3]["slope at w = 1, points per unit weight (positive: weight on the rule lowers the trees' loss)"], g))),
                                           ("r175, units of scale, %s: pct of the rule's loss and two statistics" % g5, B5["units of scale (each row's loss over the scale both stand on)"][g5], cell9(e[K4], g)[:3])): add(what, pub, own)
                add("r175, best weight on a grid of 0.02: within [0, 1]; from -0.5 to 1.5; outside the crash within [0, 1]; outside the crash from -0.5 to 1.5", w5, [wo["all days"]["within [0, 1]"], wo["all days"]["from -0.5 to 1.5"], wo["all other days"]["within [0, 1]"], wo["all other days"]["from -0.5 to 1.5"]])
            dv = [r_["largest difference"] for r_ in rows if r_["largest difference"] is not None]; PUB[lev][SCN[lab]] = {"largest difference of any number below": max(dv) if dv else None, "numbers": rows}
    OUT["published numbers of 2016-2024 on the 1,830 stocks and this run's"] = {"note": "on L the forecasts are r169's; on g GARCH-t's mean is estimated again where r169 read the stored one, a difference in the eighth digit of the inputs; on m this run estimates the model again where r169 read r127's stored rows, so small differences are expected there. Statistics are in the same list as the figures; a difference is the largest over the list", "r169's stored rows against this run's": {k: (R(v, 6) if isinstance(v, float) else v) for k, v in CK9.items()}, **PUB}
    near = lambda r_, tol: all(p is not None and q is not None and abs(p - q) <= t_ for p, q, t_ in zip(r_["published"], r_["this run"], tol)); REP = {lev: {SCN[lab]: (lambda rows: bool(rows and rows[0]["what"].startswith("r169, the pair, all days") and near(rows[0], TOL9[lab])))(PUB[lev][SCN[lab]]["numbers"]) for lab in ("g", "L")} for lev in PUB}; OUT[KREP] = REP
    nnum, bad, nul = walk(OUT); OUT["every number in this file is finite"] = not bad; OUT["numbers that are not finite"] = bad; OUT["seconds"] = R(time.time() - t0, 0); RESF = os.path.join(OUTD if FULL else TMP.name, "universe.json"); os.makedirs(os.path.dirname(RESF), exist_ok=True)
    with open(RESF, "w") as fh: json.dump(OUT, fh, indent=1)   # written before the last checks, so that a failure there loses no number; the file says whether r169's pair was reproduced and whether every number is finite
    with open(RESF) as fh: back = walk(json.load(fh))   # the result as it was written, read back and walked
    fail = (["numbers of the result that are not finite: %s" % (bad + back[1])[:20]] if bad or back[1] else []) + ([] if back[0] == nnum + 1 else ["the result file read back holds %d numbers, not %d" % (back[0], nnum + 1)])
    if MAXN: lg("code test on %d stocks: every forecast finite and no ES above its VaR %s; %s" % (MAXN, all(v for k, v in TEST.items() if k in ("level 2.5%", "level 1%")), json.dumps(TEST))); lg("the result holds %d numbers; every one finite: %s%s; %d null cells; no score of the trees, the rule or a tail and no score of 2025 is printed; the stored rows and the result were written to a temporary folder, read back and removed, and nothing else is written" % (back[0], not (bad or back[1]), "" if not bad else " (not finite: %s)" % bad[:20], len(nul))); print("null cells:\n" + "\n".join(nul), flush=True); TMP.cleanup()
    else:
        lg("wrote the result file (%d numbers, every one finite: %s, %d null cells); r169's pair of 2016-2024 reproduced: %s" % (back[0], not (bad or back[1]), len(nul), json.dumps(REP)))
        if all(v for o_ in REP.values() for v in o_.values()): lg("r169's pair of 2016-2024 reproduced on g and L; largest difference from a published number, by level and scale: %s" % json.dumps({l: {s: v["largest difference of any number below"] for s, v in PUB[l].items()} for l in PUB}))
        else: fail.append("r169's pair of 2016-2024 is not reproduced (the stored rows and the result file are written, and the file says so): %s" % json.dumps({lev: {SCN[lab]: PUB[lev][SCN[lab]]["numbers"][:1] for lab in ("g", "L")} for lev in PUB}))
    assert not fail, "; ".join(fail)   # the last statement: the walk over the whole result as written found every number finite (the code test fails here too if one is not), and in the full run r169's pair of 2016-2024 is reproduced
