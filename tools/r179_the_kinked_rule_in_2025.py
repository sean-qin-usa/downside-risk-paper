# r179: the kinked rule in 2025. The conventional forms with kinks of r172, scored on a year that no form had
# seen and in which no kinked form has been scored.
#
# The question. r171 (Section 92 of the results note) appended the trading days of 2025 to the universe, kept
# every fit where r169 left it, and scored one pair there: pooled boosted trees against "the rule with one pooled
# quantile", seven regression numbers on the trees' own five inputs. r172 then made the rule additive and
# piecewise linear ("the kinked rule"), added one product of two inputs ("the kinked rule with the interaction"),
# fitted each of the two by the quantile loss as well, and fitted the rule's own form, exp(x'b), by the quantile
# loss (its block E). Each of those is estimated on stock-days before 2016, as the rule and the trees are, and
# r172 scored them on 2016 to 2024 only. Those nine years are the years on which the pair was found, split and
# read, and on which the kinked forms were designed after the pair had been seen. 2025 had no part in any of
# that, and it holds a market-wide episode of its own (four market-wide shock dates, Section 92). This script
# asks what the kinked forms of r172 do in 2025: against the rule, against the trees, and in the slope of the
# combined loss that says whether a form holds what the trees hold. Nothing is estimated on a day after 2015.
#
# Design.
# Rows. The stored rows of r171 (data/panels/crsp_universe/r171rows.npz): the 1,830 stocks of r116 with the
# trading days of 2025 appended, every row kept. From that file are read the dates, the stocks, the kinds of day,
# the returns, the three scales with their means and degrees of freedom (g: GARCH-t; m: the model; L: the model
# with a leverage term), the trees' standardised quantiles on each scale, the rule's stored exponent and pooled
# quantiles, r169's two flags for days after a shock, and r171's two flags of the market-wide regime. No scale is
# estimated or filtered here and no tree is fitted: the scales and the trees are those r171 stored, in the
# precision in which it stored them (the scales in double precision, the trees' quantiles in single). The
# ordinary variance hL is not read, because r169's function for the inputs does not use it.
# What is fitted again, on the stock-days before 2016 on which every input is present, and on no other row:
#   the five inputs     rebuilt for every row from the stored returns, means and scales by r169's own function;
#   the rule            r169's least-squares regression of log|z| (floored at 0.02) on its seven terms, with one
#                       pooled quantile of z / exp(x'b). On a full run it must be r171's stored rule: the
#                       exponent on every row, the seven numbers and the pooled quantiles (asserted);
#   the kinked rule     the same regression with each of the rule's five inputs entered as a linear spline,
#                       knots at the input's 1st, 10th, 50th, 90th and 99th percentile over the estimation rows,
#                       one more knot at zero for yesterday's z, then one pooled quantile (r172's block H);
#   the kinked rule with the interaction   the same with one more number, the product of the log scale and the
#                       log of the five-day mean |z|, each less its mean over the estimation rows;
#   the kinked rule fitted by the quantile loss   the quantile of z is -exp(s(x)), s the same splines on the same
#                       knots, chosen to minimise the quantile loss on the estimation rows by r172's search,
#                       which starts at the least-squares fit with its pooled quantile (asserted: it does not
#                       end above its start);
#   exp(x'b) fitted by the quantile loss   the rule's own form with b chosen in the same way, the search starting
#                       at the rule with its pooled quantile (r172's block E).
# The kinked rule with the interaction is not fitted by the quantile loss here. On a scored row where one of the
# five inputs is missing the rule and the two kinked rules use their own pooled quantile with the exponent set to
# zero and the two forms fitted by the quantile loss use the plain pooled quantile, as in r172.
# Imported and used unchanged. From r169: feat (the five inputs) and, through r172, design (the rule's seven
# terms) with the floor and the cap. From r172: rule, kinked, job (the search by the quantile loss), and through
# them trans, basis and qloss; its knots, its names and its routine that writes the result file. From r171: the
# long-run variance, the statistic and the standard error of a daily series (lrv, nw, sesum), the walk over a
# result, and the names of its samples and cells. From r175: counts, the circular block bootstrap over days.
# From r122: the quantile loss and the Student-t quantile. r171 builds its cells inside its main block, where
# they cannot be imported, so the arithmetic of its cells, of its ratios and of its comparison of 2025 with the
# reference is written again here (class Scored) and must find r171's own figures again (below).
# The three scales. The pair that is read stands on L. g and m are printed beside it and decide nothing, as in
# r171; they are here because r171's rows hold both scales with their trees for every scored row, so that no
# scale has to be estimated for them. Two things differ from r172 and are the reason that only L is tied to
# r172's result file by an assertion. On g r171 estimated GARCH-t's mean again and fitted the trees again (a
# difference in the eighth digit of the inputs). On m r171 estimated the model again where r169 and r172 read
# r127's stored rows, and its variance differs from the stored one by more than 1% on 0.59% of rows (Section
# 92): a kinked form on m here stands on r171's scale and is not the forecast r172 scored.
#
# What is scored. Samples, units and cells are r171's, so that every figure can be laid beside Section 92.
# Samples: 2016-2024 on all stocks (the figures r172 and r171 already hold, found again); 2016-2024 on the
# stocks with rows in 2025 (1,382 of the 1,830), which is the reference; and 2025. In every comparison of two
# forecasts a positive figure means that the first-named has the lower loss. Points are points of GARCH-t's loss
# over all scored days of the sample. A cell is [points; statistic on daily means over the rows of the subset;
# statistic on daily sums over all scored days of the sample, a day with no row of the subset counting as zero;
# the figure in percent of GARCH-t's loss on all rows of the sample on the days of the cell], and for a subset
# of rows a fifth element, the figure in percent of GARCH-t's loss on the subset's own rows on the days of the
# cell. For the two samples of 2016-2024 each table is given for all days, for the crash (February to April
# 2020), for all other days and by year; 2025 has one cell. A statistic is null on fewer than twelve days and
# where the estimate of the long-run variance (ten lags) is not positive, and a cell with no row is null; each
# null is recorded with its reason when it is made, and the run ends by asserting that the result holds no
# other null and no number that is not finite. Ratios are computed from unrounded sums.
# The regime is r171's, read from its stored flags: the ordinary days within ten trading days after a
# market-wide shock date; the rows of such a date itself that are not in the first cell (a label known only
# after the day); and every other row, "outside the regime".
# Pairs, at 2.5% and at 1%, on each scale:
#   each of the three kinked forms ahead of the rule with one pooled quantile;
#   the trees ahead of each of the three kinked forms and ahead of exp(x'b) fitted by the quantile loss;
#   the trees ahead of the rule with one pooled quantile (r171's pair, found again);
#   the target: the kinked rule (least squares) ahead of the kinked rule fitted by the quantile loss, and the
#   rule (the least-squares fit of exp(x'b)) ahead of exp(x'b) fitted by the quantile loss.
# For each pair: its cells over all rows, in the three cells of the regime and by r169's kinds of day, and two
# comparisons of 2025 with the reference, which are r171's (ii) and (i). Let x be the first forecast's lead over
# the second in percent of GARCH-t's loss on the same rows. (ii) sets x on the rows outside the regime in 2025
# against x on the rows outside the regime in 2016-2024 on the stocks with rows in 2025; (i) does the same for
# all days. Each gives x(2025) with its standard error from daily sums (ten lags, the base taken as fixed) and
# its statistic on daily sums, x(reference) with the same, the difference "2025 less the reference" with the
# square root of the sum of the two squared standard errors, the nine single years of the reference, and the
# 5th and 95th percentile of x(2025), of x(reference) and of the difference over a circular block bootstrap of
# days (blocks of 63 trading days, 2,000 draws, seed 0, the base taken as fixed; the two periods do not
# overlap and are drawn apart, and every quantity is drawn on the same days).
# Slopes of the combined loss, for the trees and each of the five conventional forms (the rule among them),
# r175's definition as in r172: the derivative of the loss of w trees + (1 - w) form at w = 0, the form's end,
# which is zero in expectation if the form holds what the trees hold and negative if weight on the trees lowers
# the form's loss, and at w = 1, the trees' end. Each with the same cells, the regime and comparisons (ii), (i).
# Also: breach rates of every forecast by kind of day and by cell of the regime; the gain over GARCH-t (it
# contains a number already seen and is description); r172's table by the trees' own log multiplier (its eight
# bins; the edges are percentiles over the scored rows of 2016-2024 on all stocks and are used unchanged for
# 2025), with the breach rate and the mean log multiplier of every forecast in each bin; and the mean log
# multiplier of the trees and of each form in each cell of the regime, for 2025 and for 2016-2024. A log
# multiplier is the log of a forecast's standardised quantile over the plain pooled quantile; rows on which the
# trees' quantile is not below the mean are left out of these means and counted.
#
# Order of work and checks. (1) The inputs are rebuilt and everything is fitted. (2) On a full run the rule must
# be r171's stored rule on all three scales. (3) An experiment on the first 40 stocks, in every run, before
# anything is stored or scored: everything above is estimated four times, from the stored returns, with every
# return from 2016 on changed (2025 included), with every return from July 2025 on changed, and with every
# return before 2016 changed. In the second and the third every estimated number (coefficients, constants,
# knots, pooled quantiles, both searches) must be bit for bit what it was in the first, and so must the five
# inputs and every exponent and standardised quantile on every row before the change and on each stock's first
# row in it; in the fourth the estimates must move, which shows that the comparison can fail. The scales are
# r171's stored ones and are not rebuilt in the experiment; r171's own experiment covers them. (4) What was
# estimated, with every exponent and standardised quantile on the scored rows, is written to
# data/panels/crsp_universe/r179rows.npz and read back, and every table is computed from that file and from
# r171's stored rows. (5) The result file is written. (6) Then the assertions. r171's figures for the trees and
# the rule (its pair in every sample and cell, the regime, the kinds of day, both slopes, the breach rates, the
# gains and, on L, both comparisons) must be found again on all three scales, in r171's units: points and
# percent within 0.0011, statistics and breach rates within 0.011. r172's figures for 2016-2024 on all 1,830
# stocks (its block H, its block E for exp(x'b), its block A for the rule: each form ahead of the rule, the
# trees ahead of it, the target, both slopes, the breach rates, the gains and the table by the trees' own log
# multiplier; all days, the crash, all other days, by year and by kind of day) must be found again on L. For the
# rule, the two kinked rules by least squares and the trees the tolerances are r172's own (points 0.0011,
# statistics 0.011, breach rates 0.011). For the two forms fitted by the quantile loss they are wider (points
# 0.0051, statistics 0.21, breach rates 0.011), for a reason that is not an error: r172 built the inputs on L
# from r169's scale stored in single precision and r171's rows hold it in double, and a search on a loss with
# kinks that starts from inputs differing in the eighth digit need not stop at the same point. The wider
# tolerances were set before any full run, on the first 40 stocks: with the scale rounded to single precision
# before the inputs were built, the figures of 2016-2024 of these two forms moved by up to 0.004 points and by
# up to 0.19 in a statistic, and those of the least-squares forms by one statistic in its second decimal. The
# largest differences are written to the result file by tier, for L (asserted) and for g and m (recorded). A
# statistic that is null in r172's file (it asks for thirty days, r171 for twelve) is not compared and is counted.
# (7) The last statement walks the result as written and asserts that every number is finite and that the nulls
# are the recorded ones.
#
# Known when this was written (2027-01-01).
# Sections 89, 90 and 92 of the results note: the rule does not contain the trees (slope of the loss at the
# rule's end, statistic -2.3 over the nine years on L at 2.5% and -14.8 outside the crash; at 1% on L it is not
# decided); the crash deficit of the trees is four days of March 2020 and no cause of it is named; equal loss is
# not containment; and the difference between the trees and the rule cannot yet be assigned to form or to
# target. In 2025 (Section 92, r171's result file; L, 2.5%, and 1% in brackets): four market-wide shock dates
# (3, 4 and 9 April, 22 August); outside the regime the trees lead the rule by 0.557% of GARCH-t's loss on those
# rows (standard error 0.164, statistic 3.40) against 0.539 for the reference (at 1%: 0.450 against 0.583); over
# all days 0.188 (0.371; 0.51) against 0.004 (at 1%: -0.000 against -0.091); in points of the year's loss -0.104
# on the shock dates, -0.169 on the ordinary days within ten days after one and 0.461 outside the regime; the
# slope at the rule's end is -0.726 (statistic -2.55; at 1%: -0.458, -1.19) and at the trees' end 0.671 (1.28);
# on reaction days the rule is breached on 3.45% and the trees on 3.55%.
# r172's result file, 2016-2024, all 1,830 stocks, L, points with the statistic on daily sums, in the order all
# days, the crash, all other days. At 2.5%: the trees ahead of the rule 0.023, -0.388, 0.411 (5.68). The kinked
# rule ahead of the rule 0.036, -0.327, 0.363 (9.35), and the trees ahead of it -0.013, -0.061, 0.048 (0.66).
# With the interaction 0.072, -0.291, 0.362 and -0.048, -0.098, 0.049 (0.67). The kinked rule fitted by the
# quantile loss ahead of the rule 0.143, -0.275, 0.418 (7.03), the trees ahead of it -0.120, -0.113, -0.006
# (-0.18), and its least-squares fit ahead of it -0.107, -0.053, -0.054 (-0.96). The rule ahead of exp(x'b)
# fitted by the quantile loss 0.176, 0.346, -0.171 (-3.39), and the trees ahead of that form 0.199, -0.042, 0.241
# (6.21). Slope at the form's end, all days and all other days: the rule -0.597 (-2.34) and -0.833 (-14.78); the
# kinked rule -0.601 (-6.48) and -0.567 (-7.37); the kinked rule fitted by the quantile loss -0.234 (-3.12) and
# -0.276 (-4.55). Slope at the trees' end: against the rule 0.719 (1.55) and 0.128 (1.27); against the kinked
# rule 0.506 (3.63) and 0.362 (4.22); against the kinked rule fitted by the quantile loss 0.362 (2.59) and 0.181
# (4.44). At 1%: the trees ahead of the rule -0.132, -0.529, 0.397 (5.21); the kinked rule ahead of the rule
# -0.199, -0.452, 0.253 (5.04) and the trees ahead of it 0.067, -0.077, 0.144 (1.82); the kinked rule fitted by
# the quantile loss ahead of the rule 0.040, -0.343, 0.383 (5.83), the trees ahead of it -0.172, -0.186, 0.014
# (0.35), its least-squares fit ahead of it -0.239, -0.109, -0.130 (-2.04); the slope at the kinked rule's end
# -0.925 (-6.50) and -0.849 (-7.83). Breach rates at 2.5% over all days, in the crash and on reaction days: the
# rule 2.59%, 6.86% and 3.21%; the trees 2.63%, 7.69% and 3.36%; the kinked rule 2.63%, 7.50% and 3.05%; the
# kinked rule fitted by the quantile loss 2.61%, 7.52% and 3.50%. On the lowest 0.1% and the 0.1% to 1% of scored
# rows by the trees' own log multiplier the mean log multiplier is -0.88 and -0.40 for the trees, -0.25 and
# -0.14 for the rule and -0.82 and -0.42 for the kinked rule.
# Not scored on any day of 2025 on the universe when this was written: any kinked form, and exp(x'b) fitted by
# the quantile loss. Not scored for 2016-2024 either: any of these forms on the 1,382 stocks with rows in 2025,
# in the cells of the regime, or in percent of GARCH-t's loss on the rows compared.
# The code test (R179_MAXN=40) was run when the script was written. It scores every form on 40 stocks, 29 of
# them with rows in 2025, and prints counts, times and whether each check holds: no loss, no breach rate, no
# coefficient and no multiplier of any scored day. Its rows and its result go to a temporary folder that is removed.
# Beyond the paragraphs above I had read, when the predictions below were written: the whole result files of
# r171 and r172 and their run logs (of r172's, the single years of each kinked form on all 1,830 stocks among
# them); Sections 93 to 95 of the results note with the result files of r176 (the pair in 2008 to 2013 on 199
# stocks and in 2012 to 2015) and r178 (confidence sets over the ladder); and the progress lines of r177, which
# was under way and had printed counts of fits and no loss. Of this script's code test I read counts, times and
# exit statuses. I had seen no figure of a kinked form, or of exp(x'b) fitted by the quantile loss, on any day of
# 2025 on any number of stocks, and no figure of these forms for 2016-2024 on the 1,382 stocks with rows in 2025,
# in the cells of the regime, or in percent of GARCH-t's loss on the rows compared.
# When the forms were fixed. The kinked rule, its knots, the interaction and both ways of fitting were committed
# with r172 on 2027-01-01 at 16:11, while r171 was still running; r171's result file, the first score of
# the trees and the rule on 2025, was written at 17:13. So the forms were fixed before either side of the pair had
# been scored there. The conventional model itself had been scored on 2025 before that (r160, Section 80).
# They were written after Sections 89 and 90 had shown where the trees narrow the quantile in 2016-2024, which
# is why 2016-2024 cannot test them and 2025 can. The predictions below were written with r171's result for the
# trees and the rule in 2025 known, and with r172's result for the kinked forms in 2016-2024 known.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2027-01-01). Scale L and 2.5% unless another is named. x is the
# first-named forecast's lead in percent of GARCH-t's loss on the rows compared; "the statistic" is the one on
# daily sums; "the kinked rule" is the least-squares one without the interaction; "the regime" is the two cells
# of the regime together, in points of the year's loss (K6, first element, the two cells added).
#  V1  (K1, comparison (ii), outside the regime) The kinked rule ahead of the rule: x(reference) is between 0.36
#      and 0.60, and x(2025) is between 0.20 and 0.70, positive with a statistic of 2 or more, and within T of
#      x(reference). Reason: on all stocks outside the crash the kinked rule led the rule by 0.363 points with a
#      statistic of 9.35, a steadier lead than the trees' (0.411, 5.68), the trees' lead was found again in 2025
#      (0.557 against 0.539), and nothing in the form was fitted after 2015.
#  V2  (K2, (ii)) The trees ahead of the kinked rule: x(reference) is between -0.03 and 0.17, and x(2025) is
#      between -0.25 and 0.30 with a statistic below 2 in size. Reason: 0.048 points (0.66) in 2016-2024, and one
#      year's standard error near 0.15.
#  V3  (K1 and K2, comparison (i), all days) The kinked rule ahead of the rule: x(2025) is between -0.40 and
#      0.60 with a statistic below 2 in size. The trees ahead of the kinked rule: x(2025) is between -0.35 and
#      0.35 with a statistic below 2 in size.
#  V4  (K6) In the regime of 2025 the kinked rule is behind the rule: the two cells together are between -0.45
#      and 0.00 points, my central figure being -0.20, about three quarters of the trees' -0.273. I put the chance
#      of a negative sign near three in four, so that this clause is expected to fail one time in four with the
#      conjecture true. On the ordinary days within ten trading days after a market-wide shock date, taken alone,
#      the figure is between -0.30 and 0.05. The trees ahead of the kinked rule in the regime: between -0.25 and
#      0.15 points. Reason: in February to April 2020 the kinked rule took on 0.327 of the trees' 0.388 points.
#  V5  (K7, 2025, all days) The slope at the kinked rule's end is negative, between -0.95 and -0.10, with a
#      statistic between -4.5 and -0.5; I put the chance that the statistic is -2 or lower near six in ten. The
#      slope at the trees' end is between -0.10 and 1.10 with a statistic between -0.5 and 3.5. Reason: the
#      rule's own slope in 2025 was -0.726 (-2.55); over 2016-2024 the kinked rule's is as large and better
#      measured (-0.601, -6.48), which is about -2.2 for a ninth of the days.
#  V6  (K3) The interaction changes nothing that can be seen: each x(2025) of the kinked rule with the
#      interaction, in (ii) and in (i), against the rule and against the trees, is within 0.06 of the same
#      figure without it.
#  V7  (K4) The kinked rule fitted by the quantile loss. Ahead of the rule in (ii): x(2025) between 0.20 and
#      0.85 with a statistic of 2 or more. The trees ahead of it in (ii): between -0.35 and 0.25 with a statistic
#      below 2 in size. The least-squares kinked rule ahead of it in (ii): between -0.25 and 0.10 with a statistic
#      below 2 in size. In the regime it is behind the rule: between -0.40 and 0.05 points.
#  V8  (K5) The rule ahead of exp(x'b) fitted by the quantile loss: in (ii) x(2025) is negative, between -0.50
#      and 0.00; in the regime it is positive, between 0.00 and 0.35 points. The trees ahead of exp(x'b) fitted
#      by the quantile loss in (ii): x(2025) between 0.05 and 0.60 with a statistic of 1.5 or more.
#  V9  (K8) Breach rates in 2025. On reaction days the kinked rule is breached on 2.9% to 3.7% of rows, and on
#      fewer than the trees' 3.55%. On the ordinary days within ten trading days after a market-wide shock date
#      the kinked rule is breached more often than the rule (chance near three in four).
#  V10 (K9) On the rows of 2025 in the lowest bin by the trees' own log multiplier (the lowest 0.1% of 2016-2024)
#      the mean log multiplier of the kinked rule is between -0.95 and -0.62 and the rule's between -0.40 and
#      -0.12; in the next bin (0.1% to 1%) the kinked rule's is between -0.52 and -0.30. If either bin holds fewer
#      than 100 rows of 2025 its clause is not graded.
#  V11 (1%, (ii)) The kinked rule ahead of the rule: x(2025) is positive, between 0.00 and 0.65, and within T of
#      x(reference). The trees ahead of the kinked rule: x(2025) between -0.30 and 0.55. The trees ahead of the
#      kinked rule fitted by the quantile loss: x(2025) between -0.40 and 0.40 with a statistic below 2 in size.
#  Not predicted: anything on the scales g and m; the gains over GARCH-t; the shares of rows in the bins; the
#  single years of the reference; the trees against the rule, which is r171's pair and is known.
#
# Thresholds, fixed here and not to be moved after the run. Every comparison with one is made on unrounded
# numbers.
#  T = 0.30 at 2.5% and 0.40 at 1%, in percent of GARCH-t's loss on the rows compared, and S = 2 for a statistic
#      on daily sums: r171's, unchanged, so that the kinked rule in 2025 is read by the rule by which the trees
#      were.
#  C = a quarter of the trees' lead over the rule on the same rows of 2025, which r171 found before this was
#      written: 0.139 at 2.5% (a quarter of 0.557) and 0.113 at 1% (a quarter of 0.450). It is r172's T1 (a
#      quarter of the rule's deficit) carried to the units of 2025.
#  One year's standard error of a lead is near 0.15, as large as C. So "closes the lead" below can be said of
#  2025 only together with its standard error, and a lead between C and 0.30 with a statistic under S is
#  reported as not distinguished from either.
#
# How it will be read. One form, one scale and one year. The form is the kinked rule fitted by least squares
# without the interaction, on L; 2.5% is read first and 1% beside it with its own thresholds; comparison (ii) is
# read first and (i) second, as in r171. The kinked rule with the interaction, both forms fitted by the quantile
# loss, the scales g and m, the breach rates and the bins are description and are reported as such.
#  (a) The lead over the rule in ordinary times. "Found again in 2025": x(2025) of the kinked rule ahead of the
#      rule in (ii) is positive with a statistic of S or more and lies within T of x(reference). "Not found":
#      x(2025) is zero or negative, or is more than T below x(reference). Anything else is "one year does not
#      settle it", with the figures.
#  (b) The trees' lead over the kinked rule in ordinary times. "Closed in 2025 as in 2016-2024": x(2025) of the
#      trees ahead of the kinked rule in (ii) is at or below C with a statistic at or below S. "A lead remains":
#      the statistic is above S. Above C with a statistic at or below S: "not distinguished from closed or from
#      open".
#  (c) Containment. "The kinked rule does not contain the trees in 2025 either": the slope at the kinked rule's
#      end over all days of 2025 has a statistic of -S or lower. Otherwise nothing is written about containment
#      from this year: a slope whose statistic is above -S is not evidence that the form holds what the trees
#      hold.
#  (d) The regime. A sign and no more: whether the kinked rule is behind the rule on the two cells of the regime
#      of 2025 together, in points. No statistic is asked of it, because the regime of 2025 is four dates and the
#      days after them, and none will be claimed.
# The conjecture of r172 was that the trees' lead in ordinary times and their deficit in a market-wide episode
# are one thing, a deeper narrowing of the quantile in certain states, and that a conventional form acquires
# both to the extent that it fits that narrowing. In 2016-2024 the kinked rule had both, on years that its
# design had seen. Read on 2025: if (a) is "found again" and the sign of (d) is negative, I shall write that both
# halves appear again in a year that had no part in the design of the form, and that this is one more episode
# and not a law. If (a) is "found again" and (d) is zero or positive, I shall write that the half in ordinary
# times is found again and the other half is not, in this episode. If (a) is "not found", I shall write that the
# kinked rule's lead of 2016-2024 is not found in 2025, and the caution of Section 94, that the form was written
# after those years had been seen, stands without relief. If (a) is not settled, that is what is written. In no
# case does one year say why a difference is there, and in no case is it written that the trees have learned
# these kinks or that either forecast contains the other.
#
# Quantities to predict, with their keys in the result file. Every table of a scale is under
#     "level 2.5%" or "level 1%" / "the model with a leverage term" (or "GARCH-t", "the model").
# The forms are named "the rule with one pooled quantile", "the kinked rule", "the kinked rule with the
# interaction", "the kinked rule fitted by the quantile loss", "exp(x'b) fitted by the quantile loss" and "the
# trees"; a pair is "<first> ahead of <second>"; the samples are "2016-2024, all stocks", "2016-2024, the stocks
# with rows in 2025" and "2025".
#   K1  The kinked rule against the rule in 2025: "pairs: the first-named forecast ahead of the second" / "the
#       kinked rule ahead of the rule with one pooled quantile" / "(ii) days outside the market-wide regime:
#       2025 against 2016-2024 on the stocks with rows in 2025" and "(i) all days: 2025 against 2016-2024 on the
#       stocks with rows in 2025", and in each the entries "x(2025), pct of GARCH-t's loss on the same rows",
#       "statistic of x(2025) on daily sums", "x(reference): ..." and "x(2025) less x(reference)".
#   K2  The trees against the kinked rule in 2025: the same entries under "the trees ahead of the kinked rule".
#   K3  The interaction: the same under "the kinked rule with the interaction ahead of the rule with one pooled
#       quantile" and "the trees ahead of the kinked rule with the interaction".
#   K4  The target, kinked form: "the kinked rule fitted by the quantile loss ahead of the rule with one pooled
#       quantile", "the trees ahead of the kinked rule fitted by the quantile loss" and "the kinked rule ahead
#       of the kinked rule fitted by the quantile loss".
#   K5  The target, log-linear form: "the rule with one pooled quantile ahead of exp(x'b) fitted by the quantile
#       loss" and "the trees ahead of exp(x'b) fitted by the quantile loss".
#   K6  The regime in 2025, in points: under a pair, "by regime" / the cell / "2025" / "all days" (the first
#       element is points of the year's loss, the fifth percent of GARCH-t's loss on the cell's own rows). The
#       cells are "ordinary days within 10 trading days after a market-wide shock date", "the market-wide shock
#       dates themselves: ..." and "outside the regime: all other days of the sample".
#   K7  Containment in 2025: "slopes of the combined loss, the trees first and each form second" / the form /
#       "at w = 0 (the second forecast's end)" or "at w = 1 (the first forecast's end)" / "all rows" / "2025" /
#       "all days" (slope and two statistics), and the same two comparisons (ii) and (i) under each slope.
#   K8  Breach rates in 2025: "breach, pct, by kind of day and by regime" / the forecast / the kind of day or
#       the cell of the regime / "2025" / "all days".
#   K9  Where the trees narrow most: "rows by the trees' own log multiplier (...)" / "bins" / the bin / "share
#       of the sample's rows, pct", "mean log multiplier", "breach, pct" and "the trees ahead of <form>", each
#       with "2025" / "all days"; and "mean log multiplier of each forecast by cell of the regime (...)" / the
#       forecast / the cell / the sample.
#   Not a prediction: the figures of "2016-2024, all stocks", which are r172's and r171's found again; the gains
#   over GARCH-t; and, unless the author says otherwise, the scales g and m.
#
# Code test: R179_MAXN=40 R179_WORKERS=2 keeps the first 40 stocks of the stored rows (29 of them have rows in
# 2025), so that the pooled fits use those stocks' rows only, and runs every step. The comparisons with the
# result files of r171 and r172, which hold figures of 1,830 stocks, are then made and not enforced, and so is
# the comparison of the rule with the stored one. It prints counts, times and whether each check holds, and no
# loss, breach rate, coefficient or multiplier; it writes its rows and its result to a temporary folder that is
# removed. R179_MAXN below 0 or above 300 is refused, and a run without R179_MAXN is refused while a line of this
# header still holds the words that mark what the author has to write.
# Usage: python tools/r179_the_kinked_rule_in_2025.py
#        (needs data/panels/crsp_universe/r171rows.npz and the result files of r171 and r172, and gcc, because
#        importing r169, r171 and r172 compiles their filters when the shared objects are not in the temporary
#        directory. R179_WORKERS sets the worker processes, default 8: all of them build the inputs, then half
#        of them fit the kinked rule by the quantile loss while the other half fit exp(x'b). A full run writes
#        data/panels/crsp_universe/r179rows.npz before anything is scored and
#        results/paper/diagnostics/r179/universe.json before the final assertions; python -O is refused,
#        because the checks are assertions.)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, tempfile, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
import r122_model_final_form as M                                  # pin and tq: the quantile loss and the Student-t quantile of a standardised return
import r169_what_the_learner_learns as W9                          # feat: the five inputs by stock; FLOOR, WIN and the names of the rule's terms
import r171_learners_in_2025_and_on_expected_shortfall as Y1       # lrv, nw, sesum, walk; the names of its samples, cells and comparisons
import r172_the_rule_and_the_trees_like_for_like as K2             # rule, kinked, job (with trans, basis, qloss); its knots, names and dump
import r175_the_pair_from_the_stored_rows as P5                    # counts: the circular block bootstrap over days
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(DIAG, "r179"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXTEST = 300   # R179_MAXN is the number of stocks of a code test; above MAXTEST the script refuses to run
_m = os.environ.get("R179_MAXN", "0").strip(); MAXN = int(_m) if _m.isdigit() else -1; NW = int(os.environ.get("R179_WORKERS", "8")); NB, BLOCK, NEXP = 2000, 63, 40; MARK = "PLACEHOLDER FOR THE " + "AUTHOR"; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
LABS = ("L", "g", "m"); G0, MD, LV, SCN = Y1.G0, Y1.MD, Y1.LV, Y1.SCN; TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": Y1.TR}; P9, P9S, P25 = Y1.P9, Y1.P9S, Y1.P25; Y25 = Y1.A7.Y.Y25; D16 = np.datetime64("2016-01-01"); DJUL = int((np.datetime64("2025-07-01") - np.datetime64("1970-01-01")).astype(int))
FORMS = ("R", "K1", "K2", "KQ1", "EXP"); SHORT = {"P": "one pooled quantile", "R": "the rule with one pooled quantile", "K1": "the kinked rule", "K2": "the kinked rule with the interaction", "KQ1": "the kinked rule fitted by the quantile loss", "EXP": "exp(x'b) fitted by the quantile loss", "T": "the trees"}
PAIRS = (("T", "R"), ("K1", "R"), ("K2", "R"), ("KQ1", "R"), ("T", "K1"), ("T", "K2"), ("T", "KQ1"), ("T", "EXP"), ("K1", "KQ1"), ("R", "EXP")); pname = lambda k1, k2: "%s ahead of %s" % (SHORT[k1], SHORT[k2])   # the first ahead of the second
LSQ, QLS = "the rule, the two kinked rules fitted by least squares, and the trees", "the two forms fitted by the quantile loss"; TIER = lambda *ks: QLS if any(k in ("KQ1", "EXP") for k in ks) else LSQ
TOL1 = dict(points=0.0011, statistics=0.011, breach=0.011)                                                   # r171's figures: the same rows and the same arithmetic
TOL2 = {LSQ: dict(points=0.0011, statistics=0.011, breach=0.011, gains=0.0061, shares=0.011, multipliers=0.00011), QLS: dict(points=0.0051, statistics=0.21, breach=0.011, gains=0.0101, shares=0.011, multipliers=0.00011)}   # r172's figures; r172 prints a gain to two decimals
KGAIN, KBR, KPAIR, KSL = "gain over GARCH-t in quantile loss, pct of its loss", "breach, pct, by kind of day and by regime", "pairs: the first-named forecast ahead of the second", "slopes of the combined loss, the trees first and each form second"
KALL, KREG, KKIND = "all rows", "by regime", "by r169's kinds of day"; KR2, KR1 = "(ii) days outside the market-wide regime: 2025 against 2016-2024 on the stocks with rows in 2025", "(i) all days: 2025 against 2016-2024 on the stocks with rows in 2025"
KBIN = "rows by the trees' own log multiplier (r172's bins; the edges are percentiles over the scored rows of 2016-2024 on all stocks and are used unchanged for 2025)"; KLM = "mean log multiplier of each forecast by cell of the regime (rows on which the trees' quantile is below the mean)"; KOUT = "rows on which the trees' quantile is not below the mean (left out of the log multipliers)"
CX, CXE, CXT, CR, CRE, CRT, CD = "x(2025), pct of GARCH-t's loss on the same rows", "standard error of x(2025), from daily sums", "statistic of x(2025) on daily sums", "x(reference): 2016-2024 on rows of the same kind, pct of GARCH-t's loss on those rows", "standard error of x(reference), from daily sums", "statistic of x(reference) on daily sums", "x(2025) less x(reference)"
CDE, CB = "standard error of the difference: the square root of the sum of the two squared standard errors (the periods do not overlap)", "circular block bootstrap over days (blocks of %d, %d draws, seed 0, the base taken as fixed), 5th and 95th percentile: x(2025); x(reference); x(2025) less x(reference)" % (BLOCK, NB)
CY, CYD, CYS = "single years of 2016-2024 on rows of the same kind, pct of GARCH-t's loss on the year's own rows", "each single year less x(reference)", "single years less x(reference): root mean square, largest in absolute value"
INTER = "log scale less its mean, times log mean |z| of the last 5 days less its mean"; BYROW = ("rule_f_", "k1_f_", "k2_f_", "kq1_z_", "exp_z_", "fin_")   # r172's name of the interaction; the arrays of an estimate that hold one number for each scored row
NOROW, NOSTAT = "a cell with no row", "a statistic or a standard error on fewer than twelve days, or without a positive estimate of the long-run variance"; NUL = {NOROW: 0, NOSTAT: 0}
def null(why): NUL[why] += 1; return None   # every null of the result is made here, so that the last statement of the run can assert that the result holds no other
def marks():   # the numbers of the header lines that still hold the words which mark what the author has to write; a full run does not start while there is one
    with open(os.path.abspath(__file__)) as fh: return [i + 1 for i, l in enumerate(fh) if l.startswith("#") and MARK in l]
def same(a, b): a, b = np.asarray(a), np.asarray(b); return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()   # bit for bit
def changed(y, rows): x = y.copy(); x[rows] = 0.01 - 2.5 * x[rows][::-1]; return x   # the returns of the given rows replaced: 0.01 less 2.5 times the returns of the same rows in reverse order
def stat(s):   # r171's statistic of a daily series as it is written (two decimals); null under r171's two conditions
    t = Y1.nw(s); return null(NOSTAT) if t is None else R(t, 2)
def named(KT, mid, b):   # the numbers of a kinked form by name (r172 names them inside its main block: each input, then its positive part beyond each knot)
    nms = ["constant"] + [x for j in range(5) for x in [K2.KIN5[j]] + ["%s, beyond %.4f" % (K2.KIN5[j], kt) for kt in KT[j]]] + ([INTER] if mid else []); assert len(nms) == len(b); return {n_: R(b_, 5) for n_, b_ in zip(nms, b)}
def estimate(y, te, cut, SC, nwk, direct=False):
    # Everything this script estimates, on each scale. y: returns by row; te: the scored rows (2016 on); cut: where each stock's rows start; SC: mean and scale by row. Only rows before 2016 on which
    # every input is present enter a fit (ok). Returns the estimates with every exponent and standardised quantile on the scored rows (E), the inputs by row (FE) and what is used for checks only (AUX)
    pre = ~te; N = len(cut) - 1; W9.G.update(S=cut, y=y, SC={l: (SC[l][0], SC[l][1]) for l in LABS})   # r169's feat reads its own module's globals, which the workers inherit
    with Pool(nwk) as pool: res = pool.map(W9.feat, range(N), chunksize=4)
    for k_ in ("S", "y", "SC"): W9.G.pop(k_, None)
    FE = {l: np.concatenate([o[l] for o in res]) for l in LABS}; del res; E = {}; AUX = {}; KR = {}
    for d_ in (K2.POOLS, K2.START, K2.KSTART): d_.clear()
    for l in LABS:
        F = FE[l]; X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar, ru = K2.rule(X5, z, fin, ok, te, (W9.FLOOR,)); r_ = ru[W9.FLOOR]; AUX["rule_f_all_" + l] = r_["f"]; AUX["ok_" + l] = ok
        E.update({"rows_" + l: np.array([int(ok.sum())]), "lbar_" + l: np.array([lbar]), "fin_" + l: fin[te], "q_plain_" + l: np.array([np.quantile(z[ok], a) for a in AL]), "rule_b_" + l: r_["b"], "rule_c_" + l: np.array([r_["c"]]), "rule_f_" + l: r_["ft"], "rule_q_" + l: np.array([r_["q"][a] for a in AL]), "rule_mse_" + l: np.array([r_["mse"]])})
        K2.POOLS[l] = (X5[ok], F[ok, 5], X5[te])
        for a in AL: p0 = r_["b"].copy(); p0[0] += math.log(-r_["q"][a]) - r_["c"]; K2.START[(l, a, "exp")] = (lbar, p0)   # the rule with its pooled quantile, as the quantile -exp(x'b): where the search of exp(x'b) starts
        for inter, tag in ((False, "k1"), (True, "k2")):
            k_ = K2.kinked(X5, z, fin, ok, te, lbar, inter, direct=direct); KR[(l, inter)] = k_; AUX["%s_dev_%s" % (tag, l)] = k_["dev"]
            E.update({"%s_b_%s" % (tag, l): k_["b"], "%s_c_%s" % (tag, l): np.array([k_["c"]]), "%s_f_%s" % (tag, l): k_["ft"], "%s_q_%s" % (tag, l): np.array([k_["q"][a] for a in AL]), "%s_ql_%s" % (tag, l): np.array([k_["ql"][a] for a in AL]), "%s_mse_%s" % (tag, l): np.array([k_["mse"]]), "%s_chol_%s" % (tag, l): k_["chol"]})
            if inter: E["k2_mid_" + l] = np.array(k_["mid"])
            else:
                E.update({"knots_" + l: np.array([x for kt in k_["KT"] for x in kt]), "nknots_" + l: np.array([len(kt) for kt in k_["KT"]]), "zmed_" + l: np.array([k_["med"][0], float(k_["med"][1])])})
                for a in AL: p0 = k_["b"].copy(); p0[0] += math.log(-k_["q"][a]) - k_["c"]; K2.KSTART[(l, a, False)] = (lbar, k_["KT"], k_["mid"], k_["chol"], p0)   # the least-squares fit with its pooled quantile, as the quantile -exp(s(x)): where the search of the kinked rule starts
        assert KR[(l, False)]["KT"] == KR[(l, True)]["KT"], "the two kinked rules do not have the same knots"; assert KR[(l, False)]["mse"] <= r_["mse"] + 1e-10 and KR[(l, True)]["mse"] <= KR[(l, False)]["mse"] + 1e-10, "on the estimation rows a kinked rule fits worse than the form it contains (%s)" % l
    JOBS = [(l, a, "exp", None) for l in LABS for a in AL]; KJOBS = [(l, a, "kink", False) for l in LABS for a in AL]; nk = max(1, nwk // 2)   # a fit of the kinked rule by the quantile loss holds a design of about thirty columns, so these fits have half the workers to themselves, as in r172
    with Pool(min(max(1, nwk - nk), len(JOBS))) as pool, Pool(min(nk, len(KJOBS))) as kpool: rk = kpool.map_async(K2.job, KJOBS, chunksize=1); FT = dict(pool.map(K2.job, JOBS, chunksize=1)); FT.update(rk.get())
    for d_ in (K2.POOLS, K2.START, K2.KSTART): d_.clear()
    for l in LABS:
        for li, a in enumerate(AL):
            fe, fk = FT[(l, a, "exp", None)], FT[(l, a, "kink", False)]; assert fe[3] <= fe[2] + 1e-12, "the search of exp(x'b) ended above its start"; assert abs(fk[2] - KR[(l, False)]["ql"][a]) < 1e-9 and fk[3] <= fk[2] + 1e-12, "the search of the kinked rule did not start at the least-squares fit with its pooled quantile, or ended above it"
            for tag, f_ in (("exp", fe), ("kq1", fk)): E.update({"%s_z_%s_%d" % (tag, l, li): f_[0], "%s_b_%s_%d" % (tag, l, li): np.asarray(f_[1], float), "%s_loss_%s_%d" % (tag, l, li): np.array([f_[2], f_[3]]), "%s_nf_%s_%d" % (tag, l, li): np.array([f_[4]])})
    return E, FE, AUX
class Scored:
    # The scored rows with their sums by day, apart for the stocks without and with rows in 2025. The arithmetic of a cell, of a ratio and of the comparison of 2025 with the reference is r171's, which
    # builds them inside its main block; a subset of rows is prepared once (sub) and passed where r171 passes a mask. Every null is made by null()
    def __init__(self, dd, nid, is25, te):
        ix = np.flatnonzero(te); self.ix, self.ns = ix, len(ix); has25 = np.zeros(int(nid.max()) + 1, bool); has25[np.unique(nid[is25])] = True; self.n25 = int(has25.sum()); self.s25 = is25[ix]; days = np.unique(dd[ix]); self.nd = len(days); dpos = np.searchsorted(days, dd[ix]); dday = days.astype("datetime64[D]")
        self.dyr = dday.astype("datetime64[Y]").astype(int) + 1970; self.d25 = days >= Y25; self.dcr = (dday >= Y1.CRASH[0]) & (dday <= Y1.CRASH[1]); in25 = has25[nid[ix]]; self.grp = dpos * 2 + in25; self.ONE = np.ones(self.ns); assert in25[self.s25].all() and np.array_equal(self.d25[dpos], self.s25) and (np.diff(self.d25.astype(int)) >= 0).all()
        self.CALL = self.dsum(self.ONE); self.SAMP = ((P9, ~self.d25, None), (P9S, ~self.d25, 1), (P25, self.d25, 1)); self.YRS = range(2016, 2025)
    def sub(self, m): i = np.flatnonzero(m); g = self.grp[i]; return (i, g, np.bincount(g, minlength=2 * self.nd).reshape(self.nd, 2).astype(float))   # a subset of the scored rows: its rows, their place by day and sample, its counts
    def dsum(self, v, s=None): return (np.bincount(self.grp, weights=v, minlength=2 * self.nd) if s is None else np.bincount(s[1], weights=v[s[0]], minlength=2 * self.nd)).reshape(self.nd, 2)
    def dcnt(self, s=None): return self.CALL if s is None else s[2]
    def splits(self, name, per_): return (("all days", per_),) if name == P25 else (("all days", per_), ("the crash", per_ & self.dcr), ("all other days", per_ & ~self.dcr))
    def cells(self, v, s=None, den=None, k=3, own=None):   # r171's cells: a row quantity v summed over the rows of s, for each sample and each cell. den: sums by day of the quantity whose total is the base (GARCH-t's loss for points); own: that quantity by row, from which a cell for a subset takes the base of its fifth element
        ser = lambda S2, col: S2.sum(-1) if col is None else S2[..., col]; S2, C2 = self.dsum(v, s), self.dcnt(s); O2 = None if own is None or s is None else self.dsum(own, s); o = {}
        for name, per_, col in self.SAMP:
            S, Cn = ser(S2, col), ser(C2, col); B = None if den is None else ser(den, col); Bo = None if O2 is None else ser(O2, col)
            def one(D):
                kk = D & (Cn > 0)
                if not kk.any(): return null(NOROW)
                t = S[D].sum(); r = [R(t / Cn[D].sum(), k) if B is None else R(100 * t / B[per_].sum(), k), stat(S[kk] / Cn[kk]), stat(np.where(D, S, 0.0)[per_])]; r = r if B is None else r + [R(100 * t / B[D].sum(), k)]; return r if Bo is None else r + [R(100 * t / Bo[D].sum(), k)]
            e = {g: one(D) for g, D in self.splits(name, per_)}
            if name != P25: e["by year"] = {str(j): one(per_ & (self.dyr == j)) for j in self.YRS}
            o[name] = e
        return o
    def quot(self, num, den, s=None, scale=1.0, k=3):   # r171's ratio: scale times the sum of num over the sum of den on the rows of s, for each sample, all days, the crash and all other days
        ser = lambda S2, col: S2.sum(-1) if col is None else S2[..., col]; S2, D2, C2 = self.dsum(num, s), self.dsum(den, s), self.dcnt(s)
        return {name: {g: (R(scale * ser(S2, col)[D].sum() / ser(D2, col)[D].sum(), k) if ser(C2, col)[D].sum() > 0 and ser(D2, col)[D].sum() != 0 else null(NOROW)) for g, D in self.splits(name, per_)} for name, per_, col in self.SAMP}
    def count(self, s=None): return {name: {g: int((self.dcnt(s).sum(-1) if col is None else self.dcnt(s)[:, col])[D].sum()) for g, D in self.splits(name, per_)} for name, per_, col in self.SAMP}
    def compare(self, v, base, s, CN):
        # r171's comparison of 2025 with 2016-2024 on the stocks with rows in 2025, for the rows of s (None: all days): x is the sum of v in percent of the sum of base (GARCH-t's loss) on the same rows.
        # Standard errors from daily sums, the base taken as fixed; the statistic of each period on its daily sums; the bootstrap draws the days of each period apart (CN: counts for 2016-2024, for 2025)
        Sd, Bd = self.dsum(v, s)[:, 1], self.dsum(base, s)[:, 1]; d25 = self.d25; ref = ~d25; RN = lambda x, k=3: R(x, k)
        def side(D):
            b = float(Bd[D].sum())
            if not b > 0: return None, None, None, None
            sq = Sd[D]; se, t = Y1.sesum(sq), Y1.nw(sq); return float(100 * sq.sum() / b), (None if se is None else float(100 * se / b)), t, b
        (x25, e25, t25, b25), (x9, e9, t9, b9) = side(d25), side(ref); xy = {}; dy = {}
        for j in self.YRS: D = ref & (self.dyr == j); b = float(Bd[D].sum()); xy[str(j)] = float(100 * Sd[D].sum() / b) if b > 0 else None; dy[str(j)] = None if xy[str(j)] is None or x9 is None else xy[str(j)] - x9
        dv = [x for x in dy.values() if x is not None]; both = x25 is not None and x9 is not None; q2 = lambda u: [R(np.quantile(u, 0.05)), R(np.quantile(u, 0.95))]
        if both: u25 = 100 * (Sd[d25] @ CN[1].T) / b25; u9 = 100 * (Sd[ref] @ CN[0].T) / b9
        return {CX: null(NOROW) if x25 is None else RN(x25), CXE: null(NOROW) if x25 is None else (null(NOSTAT) if e25 is None else RN(e25)), CXT: null(NOROW) if x25 is None else (null(NOSTAT) if t25 is None else RN(t25, 2)),
                CR: null(NOROW) if x9 is None else RN(x9), CRE: null(NOROW) if x9 is None else (null(NOSTAT) if e9 is None else RN(e9)), CRT: null(NOROW) if x9 is None else (null(NOSTAT) if t9 is None else RN(t9, 2)),
                CD: RN(x25 - x9) if both else null(NOROW), CDE: null(NOROW) if not both else (null(NOSTAT) if e25 is None or e9 is None else R(math.hypot(e25, e9))), CB: [q2(u25), q2(u9), q2(u25 - u9)] if both else null(NOROW),
                CY: {j: (null(NOROW) if x is None else RN(x)) for j, x in xy.items()}, CYD: {j: (null(NOROW) if x is None else RN(x)) for j, x in dy.items()}, CYS: [R(math.sqrt(np.mean(np.square(dv)))), R(max(abs(x) for x in dv))] if dv else null(NOROW)}
class Check:   # this run's figures against a result file: the largest absolute difference by kind of figure, how many were compared, how many are null on one side only
    def __init__(self, tol): self.tol, self.dv, self.n, self.skipped, self.onesided = tol, {k: 0.0 for k in tol}, 0, 0, 0
    def num(self, what, x, x9):
        if x is None and x9 is None: return
        if x is None or x9 is None or not math.isfinite(float(x) - float(x9)): self.onesided += 1; return
        self.n += 1; self.dv[what] = max(self.dv[what], abs(float(x) - float(x9)))
    def st(self, x, x9, skip):   # a statistic. With skip, one that is null in the other file and not here is not compared and is counted (r172 asks for thirty days, r171 for twelve)
        if skip and x9 is None and x is not None: self.skipped += 1
        else: self.num("statistics", x, x9)
    def cell(self, x, x9, skip=False):   # a cell: points, two statistics, and the elements in percent where both files hold them
        if x is None or x9 is None: self.onesided += (x is None) != (x9 is None); return
        self.num("points", x[0], x9[0]); self.st(x[1], x9[1], skip); self.st(x[2], x9[2], skip)
        for u, w in zip(x[3:], x9[3:]): self.num("points", u, w)
    def ok(self): return self.n > 0 and self.onesided == 0 and all(self.dv[k] <= self.tol[k] for k in self.tol)
    def report(self, how): return {"numbers compared": self.n, "largest absolute differences": {k: R(v, 5) for k, v in self.dv.items()}, "tolerances": self.tol, "statistics null in the other file and not compared": self.skipped, "figures null on one side only": self.onesided, "within the tolerances": bool(self.ok()), "enforced": how}
def check171(J1, OUT, l, lev, C):   # r171's figures for the trees and the rule, in r171's units: the pair in every sample and cell, the regime, the kinds of day, both slopes, the breach rates, the gains; on L the two comparisons of its reading rule
    e1 = J1[lev]["the pair on each scale"][SCN[l]]; e = OUT[lev][SCN[l]]; pr = e[KPAIR][pname("T", "R")]; sl = e[KSL][SHORT["R"]]; k3 = e1[Y1.K3]
    def cells_(mine, theirs):
        for s_ in (P9, P9S, P25):
            for g, x9 in theirs[s_].items():
                for x, w in ([(mine[s_][g][j], v) for j, v in x9.items()] if g == "by year" else [(mine[s_][g], x9)]): C.cell(x, w)
    cells_(pr[KALL], e1[Y1.K1])
    for key1, key in ((Y1.K2, KREG), (Y1.KKIND, KKIND)):
        for g, v in e1[key1].items(): cells_(pr[key][g], v)
    cells_(sl[K2.S0K][KALL], next(v for k, v in k3.items() if k.startswith("slope of the loss of w T + (1 - w) R at w = 0"))); cells_(sl[K2.S1K][KALL], next(v for k, v in k3.items() if k.startswith("slope at w = 1")))
    for g, both in e1["breach, pct: the trees, the rule with one pooled quantile; by kind of day and by regime"].items():
        for k, theirs in zip(("T", "R"), both):
            for s_ in (P9, P9S, P25):
                for p, x9 in theirs[s_].items(): C.num("breach", e[KBR][SHORT[k]][g][s_][p], x9)
    for k, k1 in (("P", "one pooled quantile"), ("R", "the rule and one pooled quantile"), ("T", "the trees")): cells_(e[KGAIN][SHORT[k]], e1["gain over GARCH-t in quantile loss, pct of its loss"][k1])
    if l == "L":
        r1 = J1["the reading rule: the pair on the scale of the model with a leverage term"][lev]
        for key1, key in ((Y1.KR2, KR2), (Y1.KR1, KR1)):
            c1, c = r1[key1], pr[key]; sd = next(v for k, v in c1.items() if k.startswith("standard error of the difference"))
            for x, x9 in ((c[CX], c1[Y1.KX]), (c[CXE], c1["standard error of x(2025), from daily sums"]), (c[CR], c1[Y1.KXR]), (c[CRE], c1["standard error of x(reference), from daily sums"]), (c[CD], c1["x(2025) less x(reference)"]), (c[CDE], sd)) + tuple((c[CY][j], v) for j, v in c1[Y1.KXY].items()): C.num("points", x, x9)
            C.st(c[CXT], c1[Y1.KXT], False)
def check172(J2, OUT, EST, l, lev, C):   # r172's figures for 2016-2024 on all stocks: its block H, its block E for exp(x'b), its block A for the rule. C: one Check for each tier
    n0 = SCN[l]; o2 = J2[lev]; e = OUT[lev][n0]; H = o2["H. a conventional form with kinks"][n0]; A = o2["A. like for like on r169's inputs"][n0]; E2 = o2["E. two other fits of the rule's form"]["all stocks"][n0]["inputs as in r169"][K2.EN["exp"][2:]]; P3 = ("all days", "the crash", "all other days")
    FULLN = {"R": n0 + K2.rn("", K2.FLOORS[0]), "K1": n0 + K2.KN1, "K2": n0 + K2.KN2, "KQ1": n0 + K2.KQ1, "EXP": n0 + K2.EN["exp"], "T": TN[l], "P": n0 + K2.PQ}   # r172's names of the forecasts
    def pair(k1, k2, p2):   # a pair of r172: all days, the crash, all other days, by year, by kind of day
        c = C[TIER(k1, k2)]; pr = e[KPAIR][pname(k1, k2)]
        for p in P3: c.cell(pr[KALL][P9][p], p2[p], True)
        for j, x9 in p2["by year"].items(): c.cell(pr[KALL][P9]["by year"][j], x9, True)
        for g, v in p2["by kind of day"].items():
            for p in P3: c.cell(pr[KKIND][g][P9][p], v[p], True)
    def slopes(k, s2):
        for key in (K2.S0K, K2.S1K):
            for p in P3: C[TIER(k)].cell(e[KSL][SHORT[k]][key][KALL][P9][p], s2[key][p], True)
    def breach(k, b2):
        for g, x9 in b2.items(): C[TIER(k)].num("breach", e[KBR][SHORT[k]]["all days" if g in P3[1:] else g][P9][g if g in P3[1:] else "all days"], x9)
    pair("T", "R", A[K2.PAIR]); slopes("R", A["slopes of the combined loss, the trees first and the rule second"])
    for k, hk in (("K1", "the kinked rule"), ("K2", "the kinked rule with the interaction"), ("KQ1", K2.KQ1[2:])): h = H[hk]; pair(k, "R", h["ahead of the rule with one pooled quantile"]); pair("T", k, h["trees ahead of it"]); slopes(k, h["slopes of the combined loss, the trees first and this form second"])
    pair("K1", "KQ1", H[K2.KQ1[2:]]["the same form fitted by least squares ahead of it"]); pair("R", "EXP", E2["the rule with one pooled quantile on the same inputs ahead of it"]); pair("T", "EXP", E2["trees on the same inputs ahead of it"])
    for k in ("P", "R", "K1", "K2", "KQ1", "EXP", "T"):
        breach(k, o2[K2.BK][FULLN[k]]); g2 = o2[K2.GK][FULLN[k]]; g = e[KGAIN][SHORT[k]][P9]["all days"]; c = C[TIER(k)]; c.num("gains", g[0], g2[0]); c.st(g[1], g2[1], True); c.st(g[2], g2[2], True)
    for b, t2 in H["rows by the trees' own log multiplier (percentiles over the scored rows)"].items():   # r172's table by the trees' own log multiplier
        mb = e[KBIN]["bins"][b]; sh = mb["share of the sample's rows, pct"][P9]
        if t2 is None: C[LSQ].onesided += sh["all days"] != 0; continue
        C[LSQ].num("shares", sh["all days"], t2["share of scored rows, pct"]); C[LSQ].num("shares", sh["the crash"], t2["share of crash rows, pct"])
        for k, nm in (("T", "the trees"), ("R", "the rule"), ("K1", "the kinked rule"), ("K2", "the kinked rule with the interaction")):
            C[LSQ].num("multipliers", mb["mean log multiplier"][SHORT[k]][P9]["all days"], t2["mean log multiplier"][nm])
            for p, x9 in zip(P3[:0:-1], t2["breach rate of %s, pct: all other days, the crash" % nm]): C[LSQ].num("breach", mb["breach, pct"][SHORT[k]][P9][p], x9)
            if k != "T":
                for p in P3: C[LSQ].cell(mb[pname("T", k)][P9][p], t2["trees less %s: points and two statistics" % nm][p], True)
    # estimates of the two files, recorded and not enforced: the rows of the pooled fits, the plain pooled quantile, the mean squared errors, the numbers of each kinked form, the losses of the search on the estimation rows
    li = 0 if lev == "level 2.5%" else 1; nk = EST["nknots_" + l]; KT = np.split(EST["knots_" + l], np.cumsum(nk)[:-1]); mse2 = next(v for k, v in J2.items() if k.startswith("the rule's and the kinked rule's mean squared error"))[n0]; num2 = next(v for k, v in J2.items() if k.startswith("the kinked rule's numbers"))[n0]; mq = "its numbers (the constant holds the log of the pooled quantile)"
    ls2 = next(v for k, v in H[K2.KQ1[2:]].items() if k.startswith("mean quantile loss on the stock-days before 2016")); mine = {"the kinked rule": named(KT, None, EST["k1_b_" + l]), "the kinked rule with the interaction": named(KT, True, EST["k2_b_" + l]), "fitted by the quantile loss": named(KT, None, EST["kq1_b_%s_%d" % (l, li)])}
    theirs = {"the kinked rule": num2["the kinked rule"], "the kinked rule with the interaction": num2["the kinked rule with the interaction"], "fitted by the quantile loss": H[K2.KQ1[2:]][mq]}; co = lambda k: max([abs(mine[k][n_] - theirs[k][n_]) for n_ in mine[k] if n_ in theirs[k]] or [0.0])
    return {"stock-days before 2016 in the pooled fits: here, in r172's file": [int(EST["rows_" + l][0]), J2["stock-days before 2016 in the pooled fits"][n0]], "the plain pooled quantile: largest difference": R(abs(R(EST["q_plain_" + l][li], 4) - o2["pooled quantile of z before 2016"][n0]), 5),
            "mean squared error of log|z| before 2016 (the rule, the kinked rule, the kinked rule with the interaction): largest difference": R(max(abs(R(EST[k + "_mse_" + l][0], 6) - w) for k, w in zip(("rule", "k1", "k2"), mse2)), 7), "the names of the numbers of each kinked form, which hold the knots to four decimals, are the same": {k: list(mine[k]) == list(theirs[k]) for k in mine},
            "the numbers of each kinked form (five decimals): largest difference": {k: R(co(k), 6) for k in mine}, "the kinked rule fitted by the quantile loss, mean quantile loss before 2016 at the start of the search and at its end: largest difference": R(max(abs(R(x, 8) - w) for x, w in zip(EST["kq1_loss_%s_%d" % (l, li)], ls2)), 9)}
if __name__ == "__main__":
    if not __debug__: sys.exit("r179 stops: the checks of this script are assertions, and python -O switches them off. Nothing was computed.")
    if not 0 <= MAXN <= MAXTEST: sys.exit("r179 stops: R179_MAXN=%s. A code test takes 1 to %d stocks (R179_MAXN=40 R179_WORKERS=2); a full run is started with R179_MAXN unset. Nothing was computed." % (os.environ.get("R179_MAXN"), MAXTEST))
    PL = marks(); FULL = not MAXN
    if FULL and PL: sys.exit("r179 stops: the header of this script still holds %d lines marked '%s' (lines %s). The author completes them (what was known, the predictions, the thresholds, how the result will be read) and commits them before a full run; R179_MAXN=40 R179_WORKERS=2 runs the code test. Nothing was computed." % (len(PL), MARK, ", ".join(str(i) for i in PL)))
    F71, F1, F2 = os.path.join(UD, "r171rows.npz"), os.path.join(DIAG, "r171", "universe.json"), os.path.join(DIAG, "r172", "universe.json"); miss = [os.path.relpath(f, ROOT) for f in (F71, F1, F2) if not os.path.exists(f)]
    if miss: sys.exit("r179 stops: missing %s. r171 writes its stored rows and its result file and r172 its result file; none of them is rebuilt here. Nothing was computed." % ", ".join(miss))
    J1, J2 = json.load(open(F1)), json.load(open(F2)); K = np.load(F71); assert tuple(K["levels"]) == AL; nid = K["nid"].astype(np.int64); te0 = K["te"]; keep = (nid < MAXN) if MAXN else np.ones(len(nid), bool); kt = keep[te0]; n0 = len(te0); take = lambda k: (lambda v: v[keep] if len(v) == n0 else v[kt])(K[k])   # the trees on g and m are stored on the scored rows only
    nid = nid[keep]; dd, typ, te, is25, y = (take(k) for k in ("d", "typ", "te", "is25", "y")); n = len(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n].astype(np.int64); N = len(cut) - 1; pre = ~te; day = dd.astype("datetime64[D]")
    assert int(nid.max()) + 1 == N and ((np.diff(dd) > 0) | (np.diff(nid) != 0)).all() and (np.diff(nid) >= 0).all(), "the rows are not ordered by stock and date"; assert (day[pre] < D16).all() and (day[te] >= D16).all() and (np.diff(te.astype(np.int8))[np.diff(nid) == 0] >= 0).all(), "the split between estimation rows and scored rows is not at 2016"
    assert not (is25 & pre).any() and (dd[is25] >= Y25).all() and (dd[~is25] < Y25).all(), "the rows of 2025 are not the rows dated 2025"
    SC = {"L": (take("muL"), np.sqrt(take("vL")), None), "g": (take("muG"), take("sigG"), take("nuG")), "m": (take("muM"), np.sqrt(take("vM")), None)}; ZQT = {"L": [take("zq_%d" % li)[te].astype(float) for li in (0, 1)], "g": [take("zq_g_%d" % li).astype(float) for li in (0, 1)], "m": [take("zq_m_%d" % li).astype(float) for li in (0, 1)]}   # mean, scale (and GARCH-t's degrees of freedom); the trees' standardised quantiles on the scored rows
    STO = {"L": ("rule", "pooled_quantiles"), "g": ("rule_g", "pooled_quantiles_g"), "m": ("rule_m", "pooled_quantiles_m")}; nte = int(te.sum()); assert all(len(q) == nte for v in ZQT.values() for q in v) and all(v[0].dtype == np.float64 and v[1].dtype == np.float64 for v in SC.values())
    lg("r171's stored rows opened: %d stocks, %d stock-days, %d before 2016, %d in 2016-2024, %d in 2025 on %d stocks; %d worker processes" % (N, n, int(pre.sum()), int((te & ~is25).sum()), int(is25.sum()), len(np.unique(nid[is25])), NW))
    if FULL: assert [N, len(np.unique(nid[is25]))] == [J1["stocks"], J1["stocks with rows in 2025"]] and [int((te & ~is25).sum()), int(is25.sum())] == [next(v for k, v in J1.items() if k.startswith("stock-days scored"))[i] for i in (0, 2)], "the stored rows are not those of r171's result file"
    # 1. Everything is estimated, from the stock-days before 2016 on which every input is present
    E, FE, AUX = estimate(y, te, cut, SC, NW, direct=bool(MAXN)); assert np.array_equal(AUX["ok_L"], take("every_input_before_2016")), "the stock-days of the pooled fits are not r171's"; nfit = [int(E["%s_nf_%s_%d" % (t_, l, li)][0]) for t_ in ("kq1", "exp") for l in LABS for li in (0, 1)]
    lg("the five inputs rebuilt on %d scales; the rule, the kinked rule and the kinked rule with the interaction fitted by least squares on %s stock-days before 2016 (%s numbers in a kinked rule); the kinked rule and exp(x'b) fitted by the quantile loss (%d searches, %d to %d evaluations of the loss); each search ended at or below its start: True" % (len(LABS), sorted({int(E["rows_" + l][0]) for l in LABS}), sorted({len(E["k1_b_" + l]) for l in LABS}), len(nfit), min(nfit), max(nfit)))
    # 2. The rule must be the one r171 stored: its exponent on every row, its seven numbers, its pooled quantiles. On a subset of stocks the fit is another and nothing is compared
    RULE_DIFF = {SCN[l]: [float(np.abs(AUX["rule_f_all_" + l] - take(STO[l][0])).max()), float(np.abs(np.column_stack([E["q_plain_" + l], E["rule_q_" + l]]) - K[STO[l][1]]).max())] for l in LABS} if FULL else None
    if FULL: bdev = float(np.abs(E["rule_b_L"] - K["rule_b"]).max()); assert max(max(v) for v in RULE_DIFF.values()) < 1e-9 and bdev < 1e-9, "the rule fitted here is not r171's stored rule: %s, %.2e" % (json.dumps(RULE_DIFF), bdev); lg("r171's stored rule found again on three scales: largest difference in the exponent on any row and in a pooled quantile %.1e, in its seven numbers on L %.1e" % (max(max(v) for v in RULE_DIFF.values()), bdev))
    else: lg("code test on %d stocks: the rule is fitted on these stocks alone, so r171's stored rule cannot be found again and is not compared; the kinked rule by normal equations against least squares on the whole design agrees to 1e-6: %s" % (N, max(AUX["%s_dev_%s" % (t_, l)] for t_ in ("k1", "k2") for l in LABS) < 1e-6))
    # 3. The experiment on the first stocks: the returns of the scored period are changed and everything estimated must stay bit for bit what it was, with every input, exponent and standardised
    #    quantile on the rows before the change and on each stock's first row in it; the returns before 2016 are changed and the estimates must move
    n4 = min(NEXP, N); r4 = int(cut[n4]); y4, te4, nid4, dd4, c4 = y[:r4], te[:r4], nid[:r4], dd[:r4], cut[:n4 + 1]; SC4 = {l: (v[0][:r4], v[1][:r4]) for l, v in SC.items()}; base = (E, FE) if r4 == n else estimate(y4, te4, c4, SC4, NW)[:2]
    ARMS = (("every return from 2016 on changed", te4), ("every return from July 2025 on changed", dd4 >= DJUL), ("every return before 2016 changed", ~te4)); KEST = [k for k in base[0] if not k.startswith(BYROW)]; KROW = [k for k in base[0] if k.startswith(BYROW)]; MOVE = [k for k in KEST if not k.startswith(("rows_", "lbar_", "nknots_")) and "_nf_" not in k]; EXP = {"stocks": n4, "what is changed": "a return r of a changed row becomes 0.01 less 2.5 times the return of the row that mirrors it among the changed rows", "arrays of estimates compared": len(KEST), "numbers in them": int(sum(base[0][k].size for k in KEST)), "arrays by scored row compared (exponents, standardised quantiles, whether every input is present)": len(KROW)}
    for tag, ch in ARMS:
        Ea, Fa, _ = estimate(changed(y4, ch), te4, c4, SC4, NW); first = ch & ~np.r_[False, ch[:-1] & (nid4[1:] == nid4[:-1])]; rs = ~ch | first; rt = rs[te4]   # rs: the rows before the change and each stock's first row in it
        if ch is ARMS[2][1]: mv = [not same(base[0][k], Ea[k]) for k in MOVE]; EXP[tag] = {"stock-days changed": int(ch.sum()), "arrays of estimates that must move (all but the counts of rows and knots, the mean of the log scale and the counts of evaluations)": len(MOVE), "of them moved": int(sum(mv))}; okx = all(mv)
        else:
            se = [same(base[0][k], Ea[k]) for k in KEST]; sr = [same(base[0][k][rt], Ea[k][rt]) for k in KROW]; si = [same(base[1][l][rs, :5], Fa[l][rs, :5]) and same(base[1][l][~ch, 5], Fa[l][~ch, 5]) for l in LABS]
            EXP[tag] = {"stock-days changed": int(ch.sum()), "stocks with a changed row": int(first.sum()), "arrays of estimates bit for bit the same": int(sum(se)), "scored rows before the change or first in it": int(rt.sum()), "arrays by scored row bit for bit the same on those rows": int(sum(sr)), "scales on which the five inputs on those rows and the standardised return before the change are bit for bit the same": int(sum(si))}; okx = all(se) and all(sr) and all(si) and int(ch.sum()) > 0
        assert okx, "the experiment failed (%s): an estimate or a forecast changes with a return it may not use, or does not change with a return it must use. Nothing was stored or scored. %s" % (tag, json.dumps(EXP)); del Ea, Fa
    lg("the experiment on the first %d stocks passed: with the returns from 2016 on changed, and with those from July 2025 on changed, %d arrays of estimates (%d numbers) and %d arrays by scored row are bit for bit the same, on every row before the change and each stock's first row in it; with the returns before 2016 changed %d of %d arrays of estimates move" % (n4, len(KEST), EXP["numbers in them"], len(KROW), EXP[ARMS[2][0]]["of them moved"], len(MOVE)))
    # 4. What was estimated is stored before anything is scored, and read back: every table below is computed from this file and from r171's stored rows
    TMP = None if FULL else tempfile.TemporaryDirectory(prefix="r179_test_"); ROWF = os.path.join(UD if FULL else TMP.name, "r179rows.npz"); np.savez_compressed(ROWF, d=dd[te], nid=nid[te], levels=np.array(AL), scales=np.array(LABS), experiment=np.array(json.dumps(EXP)), **E); nest = len(E)   # licensed returns are behind the rows: the file stays in data/
    del E, FE, AUX, base; B = (lambda Zs: {k: Zs[k] for k in Zs.files})(np.load(ROWF)); assert np.array_equal(B["d"], dd[te]) and np.array_equal(B["nid"], nid[te]) and tuple(B["levels"]) == AL and tuple(B["scales"]) == LABS, "the stored rows read back are not the scored rows of r171"
    lg("what was estimated and every exponent and standardised quantile on the %d scored rows written to %s before scoring (%d arrays), and read back" % (nte, "data/panels/crsp_universe/r179rows.npz" if FULL else "a temporary folder", nest))
    # 5. The scored rows, the kinds of day and the cells of the regime (r171's names), the bootstrap draws
    S = Scored(dd, nid, is25, te); ix = S.ix; ys = y[ix]; WIN = W9.WIN; r0, r1, ro = (typ[ix] == j for j in (0, 1, 2)); aF, aB, mB, onB = (take(k)[ix] for k in ("aF", "aB", "after_market_wide_date", "on_market_wide_date")); aN = ro & ~(aB | aF); assert not (aF & aB).any() and not ((aF | aB) & ~ro).any(), "the kinds of day overlap"
    KINm = (("reaction days", r0), ("day after", r1), ("ordinary days", ro)); KD3m = (("ordinary days after a firm-specific shock", aF), ("ordinary days after a market-wide shock", aB), ("other ordinary days", aN)); OUTR = ~mB & ~onB
    REGm = (("ordinary days within %d trading days after a market-wide shock date" % WIN, mB), ("the market-wide shock dates themselves: the rows of such a date that are not in the cell above (a label known only after the day)", onB & ~mB), ("outside the regime: all other days of the sample", OUTR)); assert np.array_equal(sum(m.astype(int) for _, m in REGm), np.ones(S.ns, int)), "the three cells of the regime do not divide the scored rows"
    KINDS = tuple((g, S.sub(m)) for g, m in KINm + KD3m); REG = tuple((g, S.sub(m)) for g, m in REGm); CELLS = (("all days", None),) + KINDS + REG; n9 = int((~S.d25).sum()); n25 = int(S.d25.sum()); rng = np.random.default_rng(0); CN = (P5.counts(n9, min(BLOCK, n9), NB, rng), P5.counts(n25, min(BLOCK, n25), NB, rng))   # the days of 2016-2024 are drawn first, then those of 2025
    first = cut[:-1]; QG = (lambda mu, sig, nu: [(mu + sig * M.tq(a, nu[first])[nid])[ix] for a in AL])(*SC["g"])   # GARCH-t's own quantile: the base of every figure in points or percent
    OUT = {"universe": "the stored rows of r171: the 1,830 stocks of r116 with the trading days of 2025 appended, every row kept; the scales and the trees are those r171 stored; every form is estimated on stock-days before 2016 and applied unchanged to 2016-2024 and to 2025", "predictions_written_before_run": "see the script header",
           "samples": "%s; %s (the reference); %s" % (P9, P9S, P25), "signs": "A ahead of B: the loss of B less the loss of A, so positive means that A, the first-named, has the lower loss",
           "how a cell is laid out": "[points of GARCH-t's loss over all scored days of the sample; statistic on daily means over the rows of the subset; statistic on daily sums over all scored days of the sample, a day with no row of the subset counting as zero; the figure in percent of GARCH-t's loss over all rows of the sample on the days of the cell]; a cell for a subset of rows (a cell of the regime, a kind of day, a bin) has a fifth element, the figure in percent of GARCH-t's loss on the subset's own rows on the days of the cell. A slope is per unit of weight. A statistic is null on fewer than twelve days and where the estimate of the long-run variance (ten lags) is not positive; a cell with no row is null. The crash is February to April 2020.",
           "stocks": N, "stocks with rows in 2025": S.n25, "stock-days scored: %s; %s; %s" % (P9, P9S, P25): [S.count()[s_]["all days"] for s_ in (P9, P9S, P25)], "scored days: 2016-2024, 2025": [n9, n25], "the rule's terms": W9.RULE, "knots of a kinked rule: percentiles of each input over the estimation rows, and one at zero for yesterday's z": list(K2.KNOTS),
           "the scales": {LV: "r171's stored scale (double precision); the scale the pair is read on", G0: "r171's stored GARCH-t (its mean estimated again by r171); description", MD: "the model as r171 estimated it again, which is not the stored scale of r127 that r169 and r172 used; description"},
           "forecasts": {SHORT["P"]: "the scale times the pooled quantile of z", SHORT["R"]: "the scale times exp(x'b) times the pooled quantile of z / exp(x'b); b by least squares on log|z|, seven numbers (r169)", SHORT["K1"]: "the same with each input as a linear spline, by least squares, and its own pooled quantile (r172)", SHORT["K2"]: "the same with one product of two inputs", SHORT["KQ1"]: "the quantile -exp(s(x)) on the kinked rule's splines, fitted by the quantile loss", SHORT["EXP"]: "the quantile -exp(x'b) on the rule's seven terms, fitted by the quantile loss", SHORT["T"]: "r171's stored trees on the same scale"},
           "the experiment: no return of the scored period enters an estimate or an earlier forecast": EXP, "the rule against r171's stored rule, largest difference: the exponent on any row, a pooled quantile (full run only)": RULE_DIFF if FULL else "not compared on a subset of stocks", "the stored rows": "data/panels/crsp_universe/r179rows.npz, written before anything was scored (%d arrays); every table is computed from it as read back and from r171's stored rows" % nest}
    EST = {}
    for l in LABS:   # what was estimated, by scale, from the file as read back
        KT = [[float(x) for x in kt] for kt in np.split(B["knots_" + l], np.cumsum(B["nknots_" + l])[:-1])]; lv = lambda li: "level %g%%" % (100 * AL[li])
        EST[SCN[l]] = {"stock-days before 2016 in the pooled fits": int(B["rows_" + l][0]), "scored rows where one of the five inputs is missing: 2016-2024, 2025": [int((~B["fin_" + l] & ~S.s25).sum()), int((~B["fin_" + l] & S.s25).sum())], "the rule's coefficients": {W9.RULE[j]: R(B["rule_b_" + l][j], 4) for j in range(7)},
                       "pooled quantiles of z before 2016, at 2.5% and at 1%: plain; after the rule; after the kinked rule; after the kinked rule with the interaction": [[R(B[k + l][li], 4) for k in ("q_plain_", "rule_q_", "k1_q_", "k2_q_")] for li in (0, 1)], "mean squared error of log|z| (floor %g) on the stock-days before 2016: the rule, the kinked rule, the kinked rule with the interaction" % W9.FLOOR: [R(B[k + "_mse_" + l][0], 6) for k in ("rule", "k1", "k2")],
                       "the median of yesterday's z capped at 5 either way over the stock-days before 2016, and whether it is left out as a knot": [R(B["zmed_" + l][0], 4), bool(B["zmed_" + l][1])], "the numbers of the kinked rule (each input, then its positive part beyond each knot)": named(KT, None, B["k1_b_" + l]), "the numbers of the kinked rule with the interaction": named(KT, True, B["k2_b_" + l]),
                       SHORT["KQ1"]: {lv(li): {"its numbers (the constant holds the log of the pooled quantile)": named(KT, None, B["kq1_b_%s_%d" % (l, li)]), "mean quantile loss on the stock-days before 2016: the least-squares fit with its pooled quantile (the start of the search), this fit": [R(x, 8) for x in B["kq1_loss_%s_%d" % (l, li)]], "evaluations of the loss in the search": int(B["kq1_nf_%s_%d" % (l, li)][0])} for li in (0, 1)},
                       SHORT["EXP"]: {lv(li): {"its coefficients (the constant holds the log of the pooled quantile)": {W9.RULE[j]: R(B["exp_b_%s_%d" % (l, li)][j], 4) for j in range(7)}, "mean quantile loss on the stock-days before 2016: the rule with its pooled quantile (the start of the search), this fit": [R(x, 8) for x in B["exp_loss_%s_%d" % (l, li)]], "evaluations of the loss in the search": int(B["exp_nf_%s_%d" % (l, li)][0])} for li in (0, 1)}}
    OUT["estimated here, from the stock-days before 2016"] = EST; FINITE = []
    for li, a in enumerate(AL):   # 6. Every table, at each level and on each scale
        lev = "level %g%%" % (100 * a); LG = M.pin(ys, QG[li], a); BASE = S.dsum(LG); o = {}
        for l in LABS:
            mt, st = SC[l][0][ix], SC[l][1][ix]; fin = B["fin_" + l]; qP = float(B["q_plain_" + l][li]); ql = lambda tag: np.where(fin, B["%s_z_%s_%d" % (tag, l, li)].astype(float), qP)   # a form fitted by the quantile loss falls back on the plain pooled quantile where an input is missing
            Z = {"P": np.full(S.ns, qP), "R": np.exp(B["rule_f_" + l]) * B["rule_q_" + l][li], "K1": np.exp(B["k1_f_" + l]) * B["k1_q_" + l][li], "K2": np.exp(B["k2_f_" + l]) * B["k2_q_" + l][li], "KQ1": ql("kq1"), "EXP": ql("exp"), "T": ZQT[l][li]}   # the standardised quantile of each forecast on the scored rows
            Q = {k: mt + st * z for k, z in Z.items()}; FINITE.append(all(bool(np.isfinite(q).all()) for q in Q.values())); L = {k: M.pin(ys, q, a) for k, q in Q.items()}; HIT = {k: (ys <= q).astype(float) for k, q in Q.items()}; pc = lambda v, s=None: S.cells(v, s, BASE, 3, LG); sOUT = REG[2][1]
            full = lambda v: {KALL: pc(v), KREG: {g: pc(v, s) for g, s in REG}, KR2: S.compare(v, LG, sOUT, CN), KR1: S.compare(v, LG, None, CN)}
            e = {KGAIN: {SHORT[k]: pc(LG - L[k]) for k in Z}, KBR: {SHORT[k]: {g: S.quot(HIT[k], S.ONE, s, 100, 2) for g, s in CELLS} for k in Z}, KPAIR: {}, KSL: {}}
            for k1, k2 in PAIRS: d = L[k2] - L[k1]; e[KPAIR][pname(k1, k2)] = dict(full(d), **{KKIND: {g: pc(d, s) for g, s in KINDS}})
            for k in FORMS: dq = Q["T"] - Q[k]; e[KSL][SHORT[k]] = {K2.S0K: full((HIT[k] - a) * dq), K2.S1K: full((HIT["T"] - a) * dq)}   # r175's two slopes of the loss of w trees + (1 - w) form, as r172 writes them
            e[KSL]["how to read"] = "d/dw of the loss of w (the trees) + (1 - w) (the form), per unit weight. At w = 0, the form's end, a negative slope means that weight on the trees lowers the form's loss (the form does not contain the trees). At w = 1, the trees' end, a positive slope means that weight on the form lowers the trees' loss (the trees do not contain the form)."
            okq = Z["T"] < 0; LM = {k: np.where(okq, np.log(np.where(okq, Z[k] / qP, 1.0)), 0.0) for k in ("T",) + FORMS}; lt = LM["T"]; edges = np.quantile(lt[okq & ~S.s25], K2.QS8); bn = np.searchsorted(edges, lt); BINS = {}   # the log multiplier of a forecast: the log of its standardised quantile over the plain pooled quantile
            for j, nm in enumerate(K2.BIN8):
                mk = (bn == j) & okq; sb = S.sub(mk); BINS[nm] = dict({"share of the sample's rows, pct": S.quot(mk.astype(float), S.ONE, None, 100, 2), "mean log multiplier": {SHORT[k]: S.quot(LM[k], S.ONE, sb, 1.0, 4) for k in LM}, "breach, pct": {SHORT[k]: S.quot(HIT[k], S.ONE, sb, 100, 2) for k in LM}}, **{pname("T", k): pc(L[k] - L["T"], sb) for k in FORMS})
            e[KBIN] = {"edges: the 0.1st, 1st, 10th, 50th, 90th, 99th and 99.9th percentile of the trees' log multiplier over the scored rows of 2016-2024, all stocks": [R(x, 4) for x in edges], "bins": BINS}; e[KOUT] = S.count(S.sub(~okq))
            e[KLM] = {SHORT[k]: {g: S.quot(LM[k], S.ONE, S.sub(okq if m is None else m & okq), 1.0, 4) for g, m in (("all days", None),) + REGm} for k in LM}; o[SCN[l]] = e; del Z, Q, L, HIT, LM
        OUT[lev] = o; lg("%s: %d forecasts on each of %d scales scored from the stored rows and every table made" % (lev, len(SHORT), len(LABS)))
        if FULL: lg("%s, %s: %s" % (lev, LV, json.dumps({p: {c: {k: o[LV][KPAIR][p][c][k] for k in (CX, CXT, CR, CD)} for c in (KR2, KR1)} for p in (pname("K1", "R"), pname("T", "K1"), pname("T", "R"))})))
    # 7. r171's and r172's figures found again; recorded here, enforced on a full run after the result file is written
    C1 = {l: Check(TOL1) for l in LABS}; C2 = {l: {t_: Check(TOL2[t_]) for t_ in (LSQ, QLS)} for l in LABS}; REC = {}
    for l in LABS:
        for lev in ("level 2.5%", "level 1%"): check171(J1, OUT, l, lev, C1[l]); REC.setdefault(SCN[l], {})[lev] = check172(J2, OUT, B, l, lev, C2[l])
    how = lambda asserted: "not enforced: a code test on a subset of stocks cannot find the figures of 1,830 stocks" if MAXN else ("asserted" if asserted else "recorded, not asserted")
    OUT["checks"] = {"r171's figures for the trees and the rule, in r171's units, all three samples": {SCN[l]: C1[l].report(how(True)) for l in LABS},
                     "r172's figures for 2016-2024 on all 1,830 stocks (its blocks H, E and A)": {SCN[l]: {t_: C2[l][t_].report(how(l == "L")) for t_ in (LSQ, QLS)} for l in LABS}, "estimates against r172's result file (recorded, not enforced)": REC,
                     "why the tolerances of the two forms fitted by the quantile loss are wider": "r172 built the inputs on the scale with a leverage term from r169's scale stored in single precision and r171's rows hold it in double; a search on a loss with kinks that starts from inputs differing in the eighth digit need not stop at the same point",
                     "why g and m are not enforced against r172": "on g r171 estimated GARCH-t's mean again and fitted the trees again; on m r171 estimated the model again, so a form on m here does not stand on the scale r172 used"}
    nnum, bad, nul = Y1.walk(OUT); OUT["every forecast is finite"] = all(FINITE); OUT["every number in this file is finite"] = not bad; OUT["numbers that are not finite"] = bad; OUT["null cells, by reason (each was recorded when it was made)"] = dict(NUL); OUT["seconds"] = R(time.time() - t0, 0)
    RESF = os.path.join(OUTD if FULL else TMP.name, "universe.json"); os.makedirs(os.path.dirname(RESF), exist_ok=True); K2.dump(OUT, RESF)   # written before the last checks, so that a failure there loses no number
    with open(RESF) as fh: back = Y1.walk(json.load(fh))   # the result as it was written, read back and walked
    fail = (["numbers of the result that are not finite: %s" % (bad + back[1])[:20]] if bad or back[1] else []) + ([] if len(back[2]) == len(nul) == sum(NUL.values()) else ["the result holds %d nulls (%d as read back) and %d were recorded as empty cells or statistics" % (len(nul), len(back[2]), sum(NUL.values()))]) + ([] if all(FINITE) else ["a forecast is not finite"])
    said = "r171's figures for the trees and the rule: %s; r172's figures: %s" % (json.dumps({SCN[l]: [C1[l].n, C1[l].ok()] for l in LABS}), json.dumps({SCN[l]: {t_[:24]: [C2[l][t_].n, C2[l][t_].ok()] for t_ in (LSQ, QLS)} for l in LABS}))
    if MAXN: lg("code test on %d stocks: every forecast finite %s; the result holds %d numbers, every one finite %s; %d null cells, every one recorded when it was made %s (%s); figures compared with r171's file %d and with r172's %d (not enforced on a subset); rows and result were written to a temporary folder, read back and removed; no loss, breach rate, coefficient or multiplier is printed" % (N, all(FINITE), back[0], not (bad or back[1]), len(nul), len(back[2]) == len(nul) == sum(NUL.values()), json.dumps(NUL), sum(C1[l].n for l in LABS), sum(C2[l][t_].n for l in LABS for t_ in (LSQ, QLS)))); TMP.cleanup()
    else:
        lg("wrote results/paper/diagnostics/r179/universe.json (%d numbers, every one finite %s, %d null cells: %s); [numbers compared, within the tolerances] %s" % (back[0], not (bad or back[1]), len(nul), json.dumps(NUL), said))
        fail += ["r171's figures for the trees and the rule are not found again on %s: %s" % (SCN[l], json.dumps(C1[l].report("asserted"))) for l in LABS if not C1[l].ok()] + ["r172's figures for 2016-2024 are not found again on %s (%s): %s" % (LV, t_, json.dumps(C2["L"][t_].report("asserted"))) for t_ in (LSQ, QLS) if not C2["L"][t_].ok()]
    assert not fail, "; ".join(fail) + " (the stored rows and the result file were written)"   # the last statement: every number of the result as written is finite, its nulls are the recorded ones, and on a full run r171's and r172's figures are found again
