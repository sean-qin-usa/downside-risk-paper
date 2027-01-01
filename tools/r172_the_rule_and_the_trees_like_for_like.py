# r172: the rule and the trees, like for like. The follow-up to r169 and r175.
#
# The question. r169 (Section 89 of the results note) stacks pooled boosted trees and a conventional log-linear
# rule on three scales. One of its comparisons holds the information fixed: on a given scale, the trees on five
# inputs against "the rule with one pooled quantile" on the same five inputs, so that neither side has a number
# per stock and the two differ in functional form (and, as Section 90 notes, in the target each is fitted to).
# Section 89 reads that pair, r169_by_year.py splits it by year, and r175 (Section 90) asks of the stored rows
# whether either forecast contains the other. What they found is listed under "Known" below; in short, the two
# have the same nine-year loss, the trees are ahead outside February to April 2020 and behind in those three
# months (four days of March carry it), equal loss is not containment and the rule does not contain the trees,
# the crash deficit does not sit where a failure to extrapolate would put it and no cause of it is named, and
# both the trees' remaining lead and their crash deficit sit on the rows where the trees narrow the quantile
# most. Block A of this script reproduces that pair and is not a result of its own. Six things are left open.
# Four are about how the pair was built:
#   (i)   Both forms are fed, as the first input, the log of a scale that on the two scheduled days includes the
#         announcement variance. The rule's coefficient on it is negative, so the rule reads a scheduled day as a
#         day of high ordinary volatility and narrows the quantile there; the trees are free to do the same. Is
#         the pair changed when that one input is the ordinary variance? (With the change neither form can see
#         the date through its first input, although z is still the return over the full scale. Information
#         stays equal on the two sides, but the change takes something from both; it is not only a repair of
#         the rule.)
#   (ii)  The rule is a regression of log|z| with |z| floored at 0.02. How much of its gain depends on the floor?
#   (iii) The trees hold out a random tenth of the estimation rows to decide when to stop (scikit-learn's default
#         for more than 10,000 rows), so they are fitted on nine tenths of the rows the rule uses. Does it matter?
#   (iv)  Is the rule handicapped by being a mean regression of log|z| and not a fit of the quantile itself?
# and two are about what the trees hold that the rule lacks:
#   (v)   Which inputs define the states in which the trees narrow the quantile? Section 90 leaves this to this
#         run, with a prediction. (Block G.)
#   (vi)  Does a conventional form with kinks close the trees' lead in ordinary times? (Block H.) "Closes the
#         lead" is a statement about loss. If the kinked additive rule closes it, a form with kinks in single
#         inputs has the trees' loss in ordinary times, and the kinks have names; if only the kinked rule with
#         the interaction closes it, one named product of two inputs is needed as well; if neither does, a
#         remainder is left, and D, E and H say how much of it goes with the estimation rows, with the target
#         and with the form. Whether a form that closes the lead also contains the trees is a second question,
#         which the slope of the combined loss answers (Section 90: equal loss is not containment).
#
# Design. Universe, split and scales are r169's: 1,830 stocks, every form estimated on days before 2016 and
# scored on 2016 to 2024; the scales are g (GARCH-t), m (the model) and L (the model with a leverage term, read
# from the rows r169 stores). Imported from r169 and used unchanged: the function that builds the five inputs,
# the rule's seven terms and its constants. The tree settings are r140's. The kinds of day are read from r169's
# stored rows. The scoring is written again here for scored rows only and must reproduce r169's result file. On
# each scale, at each level (2.5% and 1%):
#   A. The like-for-like pair: the trees against the rule with one pooled quantile, both exactly as in r169 (the
#      trees are r169's stored forecasts; the rule is fitted again and must agree with the stored one). Also the
#      two slopes of r175 (below, under H). On a full run the figures of A that r169's result file, r169's
#      by-year file and r175's result file also hold must agree with them (asserted at the end: gains, breach
#      rates, the pair by kind of day, by year, in the crash and outside it with its statistics, the share, and
#      the two slopes).
#   B. The ordinary variance in the log-scale input (scales m and L; on g the two are the same). The first input
#      becomes the log of the square root of the ordinary variance h; the scale that divides the return and
#      multiplies the quantile stays the full one, and the other four inputs are unchanged. The rule is fitted
#      again with it, and so are the trees. Reported: each form against itself before the change, the pair after
#      the change, the movement of the pair (the pair after the change less the pair before it, the trees being
#      those fitted again here in both), the gains over the pooled quantile and the breach rate on reaction days
#      before and after.
#   C. The floor on |z|: 0.02 (r169's), 0.1 and 0.3, for the rule as in r169 and for the rule of B, with the
#      movement of the pair from floor 0.02 at each of the other two floors.
#   D. Early stopping off: the trees with all 250 iterations on every estimation row, the settings otherwise
#      unchanged, with the inputs of r169 and with the inputs of B. They are compared with the same trees fitted
#      here with early stopping, and with the rule. (The trees fitted here with early stopping should be r169's
#      own on g and m; on L the scale is stored in single precision and they may differ a little. Whether and by
#      how much is in the result file.) The hold-out is one random draw, so on scale L the trees with early
#      stopping are also fitted with two other seeds, to show how much of any difference in D is the draw.
#   E. Two other fits of the rule's form, on r169's inputs and on B's: a linear quantile regression of z on the
#      seven terms, and -exp(x'b), that is exp(x'b) times a pooled quantile, with b chosen to minimise the
#      quantile loss on the rows before 2016. Both are fitted by a quasi-Newton search on the exact loss with its
#      subgradient; the second starts at the rule with its pooled quantile, so on the estimation rows it cannot
#      be worse than the rule (asserted). The code test checks the first against the iterated least-squares
#      routine of statsmodels. Each is compared with the pooled quantile, the rule, the trees, and the trees
#      without early stopping. The last is the comparison that is like for like in inputs, estimation rows and
#      loss: the two sides differ in form and in the fitting procedure (250 boosting steps at a fixed rate
#      against a search for the minimum of the loss).
#   F. One more conventional row with no trees: the Beta-t-EGARCH scale with the model's announcement variance
#      (r140's "robust scale with the model's announcement variance", the scale under the best trees so far),
#      read from r140's stored rows, with one pooled quantile, with the rule, and with the rule of B. The stock's
#      own Student-t quantile is not available on it (r140 stores the scale and not the degrees of freedom) and
#      nothing is estimated here but the rule and the pooled quantile. r140's stored trees on this scale have
#      three calendar inputs as well, so the comparison with them is not like for like and is labelled so.
#   G. Which inputs define the states where the trees narrow the quantile (scales L and g). The trees' log
#      multiplier is the log of their standardised quantile over the pooled quantile.
#      (a) The mean and the 10th, 50th and 90th percentile of each of the five inputs on the lowest 1% and the
#      lowest 10% of scored rows by that multiplier, beside the same for all scored rows, outside the crash and
#      in it, with the share of each kind of day. (b) The pair of A (trees less the rule) with rows binned by
#      each input in turn, the bin edges being the 1st, 10th, 50th, 90th and 99th percentile of that input over
#      the estimation rows, for the crash and for all other days, with the breach rates of both forecasts. The
#      share of down days takes six values and is binned by its value instead: 0, 1, 2, 3, 4 or 5 down days
#      among the last five, the cells being named so. (A row whose share is not a multiple of a fifth, the
#      window holding three or four days at the start of a stock, is in no cell; the number of such scored rows
#      is printed.)
#      (c) The same for the two-way table of the log scale by the five-day mean |z|, cut at the terciles of each
#      over the estimation rows. (d) The same with rows binned by the level of the scale, in percentiles of the
#      scale over the estimation rows of all stocks together: below the 10th, 10th to 50th, 50th to 90th, 90th
#      to 99th, 99th to 99.9th, and above. This is the table that r175_after_the_run.py printed after r175's
#      run, made again here from this script's own forecasts, and it is not a new result. On the scale of the
#      model with a leverage term a full run must find that file's figures again (asserted at the end: the
#      shares of rows, the mean log multipliers, the points, both statistics and the breach rates); on
#      GARCH-t's scale the differences are recorded. Three of its bins (10th to 50th, 50th to 90th, 90th to
#      99th) are also bins of (b) for the first input, and the figures those share with that file are compared
#      as well, the differences being recorded and not asserted, because the edges of (b) are percentiles of a
#      log scale held in single precision.
#   H. A conventional form with kinks (scales g, m and L). H is run on r169's inputs only; if the input of B
#      becomes the paper's, H has to be run again with it. "The kinked rule" is the rule made additive and
#      piecewise linear: the same least-squares regression of log|z| (floored at 0.02) over all stock-days before
#      2016, with each of the rule's five inputs (the log scale less its pooled mean, yesterday's z capped at 5
#      either way, the log of the mean |z| of five days, the log of the standard deviation of z over 21, the
#      share of down days in five less one half) entered as a linear spline. The knots are the input's 1st,
#      10th, 50th, 90th and 99th percentile over the estimation rows where these lie inside its range: a knot
#      at an end of the range is dropped, so the share of down days, which takes six values, keeps fewer than
#      five (three on the 40 stocks of the code test). Yesterday's z has one more knot at zero, so that the
#      rule is a special case of the kinked rule (asserted: its squared error on the estimation rows is not
#      above the rule's), and its median knot is dropped when it lies within 0.05 of the knot at zero (on the
#      40 stocks the two were 0.007 apart; two kinks that close act as one step at zero, and their
#      coefficients could not be read one by one). That is about thirty numbers. Then one pooled quantile of
#      z / exp(fit), as for the rule. "The kinked rule with the interaction" adds one number: the product of
#      the log scale and the log of the five-day mean |z|, each less its mean over the estimation rows. These
#      two are fitted to the mean of log|z| and to no quantile. No knot is chosen from the scored years, and
#      beyond its last knot the kinked rule continues in a straight line as the rule does.
#      Each of the two forms is also fitted by the quantile loss: the quantile of z is -exp(s(x)), with s the
#      same splines on the same knots (and the same interaction), chosen to minimise the quantile loss on the
#      rows before 2016 by the search of E, which starts at the least-squares fit with its pooled quantile, so
#      that on the estimation rows it cannot be worse than that fit (asserted). The search runs in coordinates
#      in which the columns of the design are orthonormal on the estimation rows, which changes its speed and
#      not the form. The least-squares fit against the fit by the quantile loss separates the target from the
#      form for the kinked form, as E does for the log-linear one. These twelve fits (two forms, three scales,
#      two levels) hold a design of about thirty columns each and are given half of the worker processes.
#      Each of the four is reported against the rule, against the trees, against the trees without early
#      stopping and against the equal-weight average of the trees and the rule (r175's combination, which
#      needs no fitted number), with the two slopes of r175 for the trees and that form: the derivative of the
#      loss of w trees + (1 - w) form with respect to w at w = 0, the form's end, where no weight is on the
#      trees, which is zero in expectation if the form contains the trees, and at w = 1, the mirror. Each
#      slope is given for all days, the crash and all other days with both statistics. Each fit by the quantile
#      loss is also reported against the same form fitted by least squares, with its numbers and its loss on
#      the estimation rows beside the loss at which the search started. r175's table by the trees' own log
#      multiplier is given with the two least-squares forms beside the rule.
# In A to H neither side of a comparison has a tail number per stock: the quantile is pooled throughout, and the
# scale's own Student-t quantile appears only for reference in the tables of gains and breach rates.
#
# Conventions (those of r175's addendum). In every table that compares two forecasts a positive figure means
# that the first-named forecast has the lower loss. Points are points of GARCH-t's loss over all scored days.
# Every figure in points is followed by two statistics: the Diebold-Mariano statistic on daily means over the
# rows of the subset (r124's routine, ten lags) and the same statistic on daily sums over all scored days, a day
# with no row of the subset counting as zero (dms in r169_by_year.py), which is the test of the points. Every
# pair is given for all days, for the crash (February to April 2020, 62 trading days), for all other days, by
# calendar year, and by r169's kinds of day within the first three, with the standard error of the points from
# daily sums. Ratios are computed from unrounded sums. A cell with no row is null. So is a statistic on fewer
# than thirty days, or one whose variance estimate is not positive: with ten lags on a few days the estimate can
# be negative, and r124's routine then prints a figure in the thousands. (r175 gave a statistic from twelve days
# on; no figure it shares with this script rests on fewer than thirty. Where G(d) is set against
# r175_after_the_run's file, a statistic that is null here is not compared, and the number of such cells is
# recorded beside the differences.)
#
# What is not blind. B, C, D and E were not designed blind. Before this script was written each of them was
# tried on the scored years of the first 300 stocks (16% of the scored rows) in a pilot, a check of r169's code
# that no tracked script reproduces, and B was proposed because of the breach rates seen there; the figures
# that were seen are quoted under "Known" below, marked as from that pilot. Every table of B to E is therefore
# given twice: for all stocks, and for the other 1,530 stocks alone (stock number 300 and above), on which no
# variant of B to E had been scored before this run. The pooled fits use every stock's rows before 2016, so this
# is a split of the scoring only; in the second set of tables points are points of GARCH-t's loss on those 1,530
# stocks. G and H were designed after r175's results on all 1,830 stocks had been seen, so no part of the test
# is unseen for the pair they start from; in G the table by the level of the scale, (d), is known in full, and
# with it a good part of the table of (b) by the first input (see "Known"). What had not been computed on any
# stock is listed there too; it includes every forecast of H. Every variant is reported; one pair is read (see
# "How it will be read").
#
# Timing of information. Every scale is a filter's forecast for day t from returns to day t-1, with parameters
# estimated before 2016; the ordinary variance h of B is the filter's state before the day's multiple is applied
# and uses no more. The four inputs built from z are lagged one day in the shared routine. Whether a day is
# scheduled is known in advance. The rule's and the kinked rule's coefficients, the centring constants, the
# knots, the bin edges of G (those of the scale in (d) included), the pooled quantiles, the trees with their
# hold-out, the two fits of E and the fits of the kinked forms by the quantile loss are computed from rows that
# are finite and before 2016 and from no other row. That the split is at 2016 is asserted on the dates: every
# estimation row is dated before 1 January 2016, every scored row on or after it, and within each stock no
# estimation row follows a scored one. The bins of G(a) and of the table by the trees' own log multiplier are
# percentiles of a forecast over the scored rows (the only rows on which r169 stores it); they select rows for
# description and enter no forecast.
#
# Known when this was written (2026-12-31): everything in Sections 89 and 90, in r169's two result files, and in
# r175's header, addendum and two result files. What Section 90 concluded, and this script takes as its starting
# point: equal loss is not containment; the rule does not contain the trees (rejected at 2.5% on all three
# scales and at 1% on two of them; at 1% on scale L it is not decided), and the trees are not shown to contain
# the rule; the trees' crash deficit is four days of March 2020; no cause of that deficit is named (the
# reading that the trees lose in the crash because they do not extrapolate was withdrawn); and the difference
# between the trees and the rule cannot be assigned to the form or to the target from the stored rows.
# In particular, on scale L at 2.5%, trees less the rule with one pooled quantile: 0.02 points over all days
# (statistics 0.1 and 0.1; standard error 0.34 from daily sums), -0.39 in the crash (-1.3, -1.2), 0.41 on all
# other days (5.7, 5.7); by year 0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03, 0.04, 0.05; at 1% -0.13, -0.53 and
# 0.40. On g and m at 2.5%: 0.39 and 0.20 over all days, -0.42 and -0.30 in the crash, 0.81 and 0.51 on all
# other days. The rule reproduces 82%, 86% and 97% of the trees' gain over one pooled quantile over all years
# and 56%, 56% and 51% without 2020. r175, scale L at 2.5%: the slope of the combined loss at the rule's end is
# -0.60 (statistic on daily sums -2.3) and -0.83 outside the crash (-14.8); at the trees' end 0.72 (1.6) and
# 0.13 outside the crash (1.3); the equal-weight average is ahead of the rule by 0.17 points and of the trees
# by 0.15, and outside the crash behind the trees by 0.09 (-2.1); 2.6% of the crash deficit falls on rows
# whose x'b is above its 99th percentile over the estimation rows; with rows binned
# by the trees' own log multiplier, the lowest 1% of scored rows hold 0.19 of the 0.41 points of the trees'
# lead outside the crash (46%) and the lowest 10% hold 0.20 of the 0.39 points of their crash deficit, and on
# those rows the trees are breached far more often than the rule (outside the crash 2.0% to 2.5% against 0.3%
# to 0.9% on the lowest 1%; in the crash 4.6% to 9.1% against 1.1% to 3.6% on the lowest 10%). From
# r175_after_the_run.py, same scale and level: four days (9, 12, 16 and 18 March 2020) carry -0.38 of the -0.39
# points of the crash; rows whose scale is above its 90th percentile over the estimation rows are 8% of scored
# rows and 53% of the rows of the crash, and hold 70% of the crash deficit and 0.23 of the 0.41 points of the
# lead outside it; on them the trees narrow the quantile by 7%, 21% and 35% (90th to 99th, 99th to 99.9th,
# above) where the rule narrows it by 4%, 8% and 11%. That file's table by the level of the scale, which G(d)
# makes again, gives trees less the rule in its six bins, from the lowest, as 0.02, 0.03, 0.13, 0.10, 0.05 and
# 0.08 points outside the crash and -0.00, -0.02, -0.10, -0.22, -0.06 and 0.01 in it; the same table is in that
# file for the other two scales and for the 1% level. From r175's table by the size of yesterday's standardised
# return: 95% of the crash deficit is below its 99th percentile, and outside the crash the trees are breached on
# 3.0% and 3.9% of rows in the top two bins against 2.2% and 2.5% for the rule. The slope of the trees' log
# multiplier on the rule's is 0.49 between the 10th and 90th percentile of x'b. The rule's coefficient on the
# log scale is -0.069 (g), -0.059 (m) and -0.048 (L). Breach rates on reaction days at 2.5% on scale L: 2.57%
# for the scale's own quantile, 3.21% with the rule, 3.36% with the trees; on the model's scale 2.54%, 3.27% and
# 3.47%.
# From a pilot that no tracked script reproduces, a check of r169's code on its first 300 stocks, scales g and
# m only, in which blocks B to E were tried and these scored-period figures were seen (not a result of the
# paper; they are the figures meant under "What is not blind"): with the rule the breach rate on reaction
# days on the model's scale goes from 2.55% (pooled quantile) to 3.09% at 2.5% and from 1.13% to 1.46%
# at 1%; with the ordinary variance in the log-scale term it is 2.53% and 1.16%, and the rule's gain over the
# pooled quantile is 1.191 points against 1.179 at 2.5% and 1.427 against 1.401 at 1%. The rule's gain at floors
# 0.02, 0.1 and 0.3 is 1.709, 1.554 and 1.240 points on g and 1.179, 1.065 and 0.842 on m (2.5%), and the
# coefficient on the log scale goes from -0.064 to -0.035 on g. Without early stopping the trees' gain was lower
# by 0.01 to 0.11 points in the three cells tried. Gains over the pooled quantile of the rule, a linear quantile
# regression, the exponential form fitted by the quantile loss, and the trees: 1.709, 1.652, 1.594, 1.809 (g,
# 2.5%); 2.074, 1.868, 1.814, 1.912 (g, 1%); 1.179, 1.013, 0.977, 1.044 (m, 2.5%). On 40 stocks the rule took the
# breach rate on reaction days from 2.29% to 3.22% on the model's scale and from 2.88% to 3.98% on the scale with
# a leverage term. In a 300-stock code check of an earlier draft of this script, which also is a pilot that no
# tracked script reproduces, the ten fits with early stopping used 92 to 202 of 250 iterations (median 143).
# Not computed on any stock when this was written: in G, the inputs on the rows where the trees narrow the
# quantile most (a), the pair binned by yesterday's z with its sign, by the five-day mean |z|, by the 21-day
# standard deviation and by the share of down days (b), and the two-way table (c); the kinked rule, with or
# without the interaction, by least squares or by the quantile loss; E on B's inputs; the trees without early
# stopping against the forms of E; other seeds; and, on the 1,530 stocks outside the earlier check, any variant
# of B to E.
# A code test on 40 stocks (R172_MAXN=40) was run when this script was written and again after each revision.
# It builds every forecast and every table, walks the whole result and prints whether every number is finite,
# how many there are, how many cells are empty, how many evaluations of the loss the searches used, and the
# checks of reproduction; it prints no loss on scored days, no breach rate and no coefficient, and writes no
# file. R172_MAXN above 300 is refused: a run on more stocks is a full run.
#
# PREDICTIONS, written on 2027-01-01 before the full run. What I knew is what stands under "Known" above, which I
# have read in full, with this added: of the code tests on 40 stocks I knew counts, times and that the checks held,
# and no loss, breach rate or coefficient; r174's run had started and I had read nothing from it that holds a score;
# and I had written the predictions of r170 and r176 earlier the same day, with the same conjecture behind them as
# here. The conjecture: the trees' lead in ordinary times and their deficit in the crash are one thing, a deeper
# narrowing of the quantile where the scale is high, which pays in ordinary times and costs when a crisis builds. A
# form acquires both halves to the extent that it is able to fit that narrowing, whether it is a form with kinks or
# a fit by the quantile loss. Figures are for scale L at 2.5% unless said; "outside" is all scored days other than
# February to April 2020. Every range is where I expect the figure to fall, and a figure outside it is a failed
# prediction whatever its sign.
#  U1 H, the kinked rule by least squares. Outside, the trees are ahead of it by 0.12 to 0.33 points (0.41 for the
#      rule) with a statistic on daily sums above 3: it closes between a fifth and seven tenths of the lead and does
#      not close it by T1. In the crash it is behind the rule by 0.03 to 0.20 points, so that it takes on part of
#      the deficit, and over the nine years it is within 0.15 points of the rule either way. The slope at its end
#      outside has a statistic of -5 or lower: it does not contain the trees.
#  U2 H, the one interaction. It adds under 0.05 points in size outside and under 0.05 in the crash.
#  U3 H, the kinked forms fitted by the quantile loss. Outside, the trees are ahead of the kinked rule so fitted by
#      0.03 to 0.25 points, less than of its least-squares fit; in the crash it is further behind the rule than the
#      least-squares fit is. The trees without early stopping are ahead of the kinked rule with the interaction
#      fitted by the quantile loss, outside, by 0.00 to 0.22 points.
#  U4 H, on the rows where the trees narrow most. On the lowest 0.1% and the 0.1% to 1% of scored rows by the trees'
#      own log multiplier the kinked rule's mean log multiplier is between the rule's and the trees': -0.30 to -0.60
#      and -0.16 to -0.30 (the trees -0.88 and -0.40, the rule -0.25 and -0.14). Its slope in the log scale turns
#      more negative beyond the top two knots, and the squared error of log|z| on the estimation rows falls by under
#      1% from the rule's.
#  U5 H, elsewhere. Outside, the trees are ahead of the kinked rule by 0.35 to 0.65 points on g (0.81 for the rule)
#      and by 0.20 to 0.42 on m (0.51), and at 1% on L by 0.15 to 0.35 (0.40).
#  U6 G, the states. On the hundredth of scored rows where the trees narrow most, outside, against all scored rows:
#      the log scale has its median above the 90th percentile of all rows; so has the 21-day standard deviation of
#      z; the five-day mean |z| has its median below the median of all rows; the share of down days differs by under
#      0.05. Ordinary days after a firm-specific shock are at least twice as frequent among them as among all rows.
#      So the state is a scale that one large return drove up some days ago and that has not come down, while the
#      returns since have been small.
#  U7 G, by input. Rows whose 21-day standard deviation of z is above its 90th percentile hold at least two fifths
#      of the lead outside. Rows whose five-day mean |z| is above its 90th percentile hold at least half of the
#      crash deficit, and so do rows whose yesterday's z is below its 10th percentile. In the two-way table the
#      largest lead outside is in the cell with the log scale in its high third and the five-day mean |z| in its low
#      third, and the largest crash deficit in the cell with both in their high third.
#  U8 B, the ordinary variance in the first input. The breach rates on reaction days of the rule and of the trees
#      fall to between 2.3% and 2.9% (3.21% and 3.36%), and the pair moves by under 0.10 points outside and in the
#      crash.
#  U9 C, the floor. The rule's gain over the pooled quantile falls as the floor rises, as in the pilot, so that 0.02
#      is the best of the three for the rule: the pair outside is 0.42 to 0.60 at a floor of 0.1 and 0.55 to 0.90 at
#      0.3.
#  U10 D, the estimation rows. The trees without early stopping are between 0.12 points behind and 0.03 ahead of the
#      same trees with it, outside; another draw of the hold-out moves the trees by under 0.04 points.
#  U11 E, the target for the log-linear form. The form exp(x'b) fitted by the quantile loss is between 0.03 points
#      behind and 0.15 ahead of the rule outside, behind it in the crash by 0.05 to 0.35, and behind it over all
#      days by 0.00 to 0.30 (the pilot saw it behind over all days on g and m). The trees without early stopping are
#      ahead of it outside by 0.20 to 0.45. The quantile loss does not hand the log-linear form the trees' lead;
#      what it adds outside it gives back in the crash.
#  U12 F. On the Beta-t-EGARCH scale with the model's announcement variance the rule is between 0.10 points behind
#      and 0.40 ahead of the rule on L outside, and behind it in the crash (three chances in five).
#  U13 The trees on L fitted again here give the pair of A within 0.02 points of r169's stored trees in every
#      period.
# The thresholds, fixed here and not to be moved after the run. "The statistic" is the one on daily sums.
#  T1 "Closes the lead": the pair outside is at or below 0.10 points (a quarter of the rule's 0.41) and its
#      statistic is at or below 2, both required. At or below 0.10 with a statistic above 2 is reported as "narrowed
#      to under a quarter, and a small lead remains". Above 0.10 is "does not close it", with the share closed.
#  T2 "Contains the trees" is rejected when the slope at the form's end outside is negative with a statistic of -2
#      or lower, as in r175's addendum. A slope whose statistic is above -2 decides nothing, and "contains" is not
#      written from it.
#  T3 Each of the three is read outside, on all stocks, and "matters" means at least 0.05 points in size with a
#      statistic of 2 or more in size. The estimation rows: the trees without early stopping against the same trees
#      with it (D). The target: the same form fitted by least squares against its fit by the quantile loss (E for
#      the log-linear form, H for the kinked ones); the sign says which target the form does better with, and the
#      figure in the crash is given beside it. The form: the trees without early stopping ahead of the kinked rule
#      with the interaction fitted by the quantile loss; at 0.10 points or more with a statistic of 2 or more a
#      remainder of form (and of the fitting procedure) is left and its size is reported, and below that no
#      remainder of form is shown once the target and the rows are the same.
#  T4 A variant of B to E moves the pair when, on the 1,530 stocks, the movement outside is at least 0.05 points in
#      size with a statistic of 2 or more in size, or the movement in the crash is at least 0.10 points in size with
#      a statistic of 2 or more in size. Anything smaller is reported as not moving it.
#  If U1 and U3 hold with U11, the paper says that the two halves of Section 90 come together in the conventional
#      forms as well, which is the conjecture; if the kinked rule closes the lead outside without taking on the
#      deficit in the crash, the conjecture has failed and is reported as failed, and the paper says that a
#      conventional form with named kinks does what the trees do in ordinary times without their cost in the crash.
#
# How it will be read. One pair is read; everything else in the result file is sensitivity or description.
# The pair: the trees (r169's stored trees: its five inputs, early stopping as in r169) less a conventional form
# with one pooled quantile, on the scale of the model with a leverage term, on r169's five inputs, the floor on
# |z| at 0.02, at the 2.5% level, over all scored days other than February to April 2020, all 1,830 stocks, in
# points with the statistic on daily sums. For the rule it is 0.41 points with a statistic of 5.7 (known). It is
# read for two forms, in this order.
#   1. The kinked rule of H, fitted by least squares. It "closes the lead" if the pair is at or below a
#      threshold in points and its statistic on daily sums at or below a threshold, both being required (T1,
#      after the predictions). "Closes the lead" is a statement about loss and
#      no more: if it does, a conventional form with kinks in single inputs has the trees' loss in ordinary
#      times, and the kinks say in which inputs. It is not the statement that the kinked rule contains the
#      trees, because equal loss is not containment (Section 90). "Contains the trees" is decided by the slope
#      of the combined loss at the kinked rule's end (w = 0, no weight on the trees) over all scored days other
#      than February to April 2020, with its statistic on daily sums. It is rejected beyond a bound that is
#      set after the predictions (T2; for the rule, r175's addendum rejected on a negative slope with a
#      statistic below -2). The key of the slope is
#      "slopes of the combined loss, the trees first and this form second", "at w = 0 (the second forecast's
#      end)", "all other days"; the cell holds the slope and its two statistics, the second on daily sums.
#   2. If the kinked rule does not close the lead, the kinked rule with the interaction, on the same
#      thresholds. If that closes the lead, a form with kinks and that one product (the log scale times the
#      log of the five-day mean |z|) has the trees' loss in ordinary times; whether it contains the trees is
#      decided by its own slope, as in 1.
#   3. If neither closes it, a remainder is left that a least-squares fit of an additive form with kinks and
#      one interaction does not reproduce, and the paper reports its size. The remainder is not thereby given
#      to the flexible form, because the pair that is read differs in three things and not in one: the form;
#      the target (the kinked rule is fitted to the mean of log|z| by least squares, the trees to the
#      quantile loss); and the estimation rows (r169's stored trees stop early on a random tenth and are
#      fitted on the other nine tenths). The three are answered by different blocks and are reported side by
#      side, never as one number. The estimation rows: D, and in H "trees without early stopping ahead of
#      it" beside "trees ahead of it". The target: for the log-linear form E ("the rule with one pooled
#      quantile on the same inputs ahead of it"), and for the kinked forms H ("the same form fitted by least
#      squares ahead of it", under each form fitted by the quantile loss). The form: in H, "trees without
#      early stopping ahead of it" under the kinked rule with the interaction fitted by the quantile loss,
#      where inputs, estimation rows and loss are the same on both sides and the two differ in form and in
#      the fitting procedure. The threshold on which each of the three is read is T3, after the predictions.
# In each case the paper also reports what the same form does in the crash and the slope at that form's end
# for all days, the crash and all other days, for the least-squares fit and for the fit by the quantile loss.
# Neither changes which of the three readings is selected; the slope outside the crash decides the separate
# statement about containment.
# B to E are sensitivity of the pair for the rule: whether a variant moves the remainder outside the crash or
# the deficit inside it is read from the tables on the 1,530 stocks outside the earlier check, on a threshold
# that is T4, after the predictions. The movement is a printed pair with both statistics
# in every block, for all days, the crash, all other days and by year: in B the key that begins "the movement
# of the pair with the ordinary variance on both sides", in C the key that begins "the movement of the pair
# from floor 0.02" (under floor 0.1 and under floor 0.3), in D "trees without early stopping ahead of the same
# trees with it", and in E "the rule with one pooled quantile on the same inputs ahead of it". Each is the pair
# with the variant less the pair without it, so a positive figure means that the variant widens the trees'
# lead. (In C and E the trees are the same on both sides, so the pair moves by exactly the difference between
# the two conventional forecasts; in D the conventional forecast is the same, so it moves by the difference
# between the two sets of trees.) The share of the trees' gain that a form reproduces is printed and is not
# part of any rule: it is a ratio of two noisy gains with no standard error. G is read against the author's
# prediction of which inputs define the rows where the trees narrow the quantile most; it selects none of the
# three readings above, and its bins by the trees' own multiplier are selected on one side. G(d) is a table
# already known and is not predicted.
#
# Usage: python tools/r172_the_rule_and_the_trees_like_for_like.py
#        (needs r116rows, r127rows_wide, r140rows, r140q and r169rows under data/panels/crsp_universe/, r169's
#        two result files and r175_after_the_run's (r175's own is used when it is there), and gcc, because
#        importing r122, r157 and r169 compiles their filters when the shared objects are not in the temporary
#        directory. A full run stops at once if the predictions are a placeholder, or if r169rows or one of
#        those three result files is missing. R172_WORKERS sets the number of worker processes (default 8, for
#        a peak of about 13 GB; half of them fit the kinked forms by the quantile loss while the other half fit
#        the trees and the forms of E). R172_MAXN=40 R172_WORKERS=2 for a code test, which estimates the model
#        with a leverage term on those stocks by r169's own steps and splits the stocks in the middle for the
#        second set of tables; R172_MAXN above 300 is refused. R172_ROWS, R172_CHECK, R172_CHECK_BY_YEAR,
#        R172_CHECK_R175 and R172_CHECK_R175_AFTER name a rows file of r169 and result files of r169,
#        r169_by_year, r175 and r175_after_the_run made on the same stocks, to test the reading path and the
#        final check. A full run stores the forecasts of both levels in data/panels/crsp_universe/r172rows_0.npz
#        and r172rows_1.npz before the first table is made (the only losses on scored rows computed earlier are
#        those of r169's rule and of its stored trees, in a first check against r169's result file that stops a
#        run on the wrong rows before the long fits), and stores its tables beside them before the final check,
#        in r172_tables_before_the_final_check.npz: the text of the result file as one array, read with
#        str(numpy.load(file)["tables"]), under a name that .gitignore covers, since the tables may be ones
#        that fail the check. It writes results/paper/diagnostics/r172/universe.json when the check passes, and
#        its last step asserts that every number of the result is finite.)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import io, json, math, re, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import optimize
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import nvda_engine_case as C
import r169_what_the_learner_learns as R9
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(DIAG, "r172"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = R9.AL; MAXN = int(os.environ.get("R172_MAXN", "0")); NW = int(os.environ.get("R172_WORKERS", "8")); FLOORS = (R9.FLOOR, 0.1, 0.3); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
ROWS = os.environ.get("R172_ROWS") or os.path.join(UD, "r169rows.npz"); HAVE = bool(os.environ.get("R172_ROWS")) or not MAXN
CHECK = os.environ.get("R172_CHECK") or (None if MAXN else os.path.join(DIAG, "r169", "universe.json")); CHECK_BY = os.environ.get("R172_CHECK_BY_YEAR") or (None if MAXN else os.path.join(DIAG, "r169", "by_year.json")); CHECK_75 = os.environ.get("R172_CHECK_R175") or (None if MAXN else os.path.join(DIAG, "r175", "universe.json")); CHECK_AFT = os.environ.get("R172_CHECK_R175_AFTER") or (None if MAXN else os.path.join(DIAG, "r175", "after_the_run.json"))
SEEN = 300 if not MAXN else min(300, MAXN // 2)   # stocks numbered below this were scored in the earlier check; a code test splits its stocks in the middle
SEEDS = (1, 2); KNOTS = (0.01, 0.10, 0.50, 0.90, 0.99); NEAR = 0.05; CR0, CR1 = np.datetime64("2020-02-01"), np.datetime64("2020-04-30"); CHUNK = 500000; MINDAYS = 30; MAXTEST = 300; MARK = "PLACEHOLDER FOR THE " + "AUTHOR"
POOLS = {}; START = {}; KSTART = {}
GK, BK, LK = "gain over GARCH-t, pct of its loss (Diebold-Mariano)", "breach, pct", "the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"   # r169's keys
SHK = "share of the trees' gain over one pooled quantile that the rule reproduces, pct"; PAIR = "trees ahead of the rule with one pooled quantile"; S0K, S1K = "at w = 0 (the second forecast's end)", "at w = 1 (the first forecast's end)"
PQ, ORD, OFF, AGAIN = ", one pooled quantile", ", the ordinary variance in the log-scale input", ", early stopping off", ", fitted again here"; KN1, KN2 = ", the kinked rule and one pooled quantile", ", the kinked rule with the interaction and one pooled quantile"; KQ1, KQ2 = ", the kinked rule fitted by the quantile loss", ", the kinked rule with the interaction fitted by the quantile loss"
rn = lambda var, fl: ", the rule%s%s and one pooled quantile" % (" with the ordinary variance in its log-scale term" if var else "", "" if fl == FLOORS[0] else " (floor %g)" % fl)   # at r169's floor and inputs this is r169's name
tv = lambda var, es: ((ORD if var else "") + ("" if es else OFF)) or AGAIN
EN = {"lin": ", linear quantile regression on the rule's terms", "exp": ", exp(x'b) fitted by the quantile loss"}; en = lambda var, kind: EN[kind] + (" (the ordinary variance in the log-scale term)" if var else "")
IN5 = ["log scale less its pooled mean", "yesterday's z", "mean |z| of the last 5 days", "standard deviation of z over the last 21 days", "share of down days in the last 5"]   # the trees' five inputs, in the order of C.ZX
KIN5 = ["log scale less its pooled mean", "yesterday's z capped at 5 either way", "log mean |z| of the last 5 days", "log standard deviation of z over the last 21 days", "share of down days in the last 5, less one half"]   # the rule's own transforms of them
BIN6 = ("at or below the 1st percentile", "1st to 10th", "10th to 50th", "50th to 90th", "90th to 99th", "above the 99th"); QS8 = (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999); BIN8 = ("below the 0.1st percentile", "0.1st to 1st", "1st to 10th", "10th to 50th", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th"); TER = ("low third", "middle third", "high third")
DWN6 = tuple("%d down day%s among the last 5" % (k, "" if k == 1 else "s") for k in range(6)); QSL = (0.1, 0.5, 0.9, 0.99, 0.999); BINL = ("below the 10th percentile", "10th to 50th", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th")   # BINL: r175_after_the_run's names
TB75 = "rows by the level of the scale (percentiles over the estimation rows of all stocks together)"   # r175_after_the_run's key
def placeholder():   # true while a header line of this file still holds the words that mark what the author has to write
    with open(os.path.abspath(__file__)) as fh: return any(l.startswith("#") and MARK in l for l in fh)
def rule(X5, z, fin, ok, te, floors):   # r169's rule (its line 146) at each floor; X5 holds the five inputs, the first being the log-scale input
    lbar = float(X5[ok, 0].astype(float).mean()); Dm = R9.design(np.where(fin[:, None], X5, 0.0), lbar); Dk = Dm[ok]; o = {}
    for i, fl in enumerate(floors):
        lz = np.log(np.maximum(np.abs(z), fl)); b = np.linalg.lstsq(Dk, lz[ok], rcond=None)[0]; f = Dm @ b; c = float(f[ok].mean()); f = np.where(fin, f - c, 0.0)
        o[fl] = dict(b=b, c=c, ft=f[te], q={a: float(np.quantile((z / np.exp(f))[ok], a)) for a in AL}, at=100 * float((np.abs(z[ok]) <= fl).mean()), mse=float(np.mean((lz[ok] - Dk @ b) ** 2)), f=f if i == 0 else None)
    return lbar, o
def trans(F, lbar):   # the rule's own transforms of the five inputs (r169's design), one column each
    F = np.asarray(F, float); return np.column_stack([F[:, 0] - lbar, np.clip(F[:, 1], -R9.CAP, R9.CAP), np.log(np.maximum(F[:, 2], 0.05)), np.log(np.maximum(F[:, 3], 0.05)), F[:, 4] - 0.5])
def basis(U, KT, mid):   # a constant; for each input the input and its positive part beyond each knot; with mid, the product of the first and third inputs less their means
    cols = [np.ones(len(U))]
    for j in range(5): cols += [U[:, j]] + [np.maximum(U[:, j] - k, 0.0) for k in KT[j]]
    if mid is not None: cols.append((U[:, 0] - mid[0]) * (U[:, 2] - mid[1]))
    return np.column_stack(cols)
def kinked(X5, z, fin, ok, te, lbar, inter, direct=False):   # the kinked rule: least squares of the floored log|z| on linear splines of the rule's five inputs, rows before 2016; normal equations summed in pieces to hold memory down
    Uo = trans(X5[ok], lbar); n = len(Uo); zo = z[ok]; lzo = np.log(np.maximum(np.abs(zo), R9.FLOOR)); KT = []; med = None
    for j in range(5):
        k = np.quantile(Uo[:, j], KNOTS)
        if j == 1: med = (float(k[2]), bool(abs(k[2]) < NEAR)); k = np.r_[np.delete(k, 2) if med[1] else k, 0.0]   # yesterday's z: a knot at zero, and the median knot dropped when it lies within NEAR of it
        KT.append([float(x) for x in np.unique(k) if Uo[:, j].min() < x < Uo[:, j].max()])   # a knot at an end of the range would add nothing
    mid = (float(Uo[:, 0].mean()), float(Uo[:, 2].mean())) if inter else None; G = 0.0; g = 0.0
    for s in range(0, n, CHUNK): B = basis(Uo[s:s + CHUNK], KT, mid); G = G + B.T @ B; g = g + B.T @ lzo[s:s + CHUNK]
    sc = np.sqrt(np.diag(G) / n); assert (sc > 0).all(), "a column of the kinked rule is zero on the estimation rows"; b = np.linalg.lstsq(G / np.outer(sc, sc) / n, g / sc / n, rcond=1e-12)[0] / sc
    Rc = np.linalg.cholesky(G / np.outer(sc, sc) / n).T * sc[None, :]   # upper triangular, Rc'Rc = B'B / n: the columns of B inv(Rc) are orthonormal on the estimation rows (the coordinates of the search by the quantile loss)
    fo = np.concatenate([basis(Uo[s:s + CHUNK], KT, mid) @ b for s in range(0, n, CHUNK)]); c = float(fo.mean()); ft = np.zeros(int(te.sum())); ft_ = fin[te]; Ut = trans(X5[te][ft_], lbar); ft[ft_] = np.concatenate([basis(Ut[s:s + CHUNK], KT, mid) @ b for s in range(0, len(Ut), CHUNK)]) - c
    dev = float(np.abs(basis(Uo, KT, mid) @ np.linalg.lstsq(basis(Uo, KT, mid), lzo, rcond=None)[0] - fo).max()) if direct else None   # code test only: the same fit by least squares on the whole design
    q = {a: float(np.quantile(zo / np.exp(fo - c), a)) for a in AL}; ql = {a: float((lambda d: np.where(d >= 0, a * d, (a - 1) * d).mean())(zo - np.exp(fo - c) * q[a])) for a in AL}   # ql: the mean quantile loss of this fit with its pooled quantile on the estimation rows, where the search by the quantile loss starts
    return dict(b=b, c=c, ft=ft, q=q, ql=ql, mse=float(np.mean((lzo - fo) ** 2)), KT=KT, mid=mid, dev=dev, chol=Rc, med=med)
def qloss(p, D, z, t, kind):   # mean quantile loss of q = x'p ("lin") or q = -exp(x'p) ("exp"), and its subgradient
    q = D @ p if kind == "lin" else -np.exp(np.minimum(D @ p, 30.0)); d = z - q; g = (d < 0) - t; return float(np.where(d >= 0, t * d, (t - 1) * d).mean()), D.T @ (g if kind == "lin" else g * q) / len(z)
def job(a):
    key, t, how, seed = a; X, z, Xte = POOLS[key]
    if how in ("auto", False):   # pooled boosted trees for the quantile of z, r169's settings; "auto" is scikit-learn's default (early stopping on a random tenth when there are more than 10,000 rows)
        h = HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=seed, early_stopping=how, **C.HGB).fit(X, z); return a, (h.predict(Xte).astype(np.float32), int(h.n_iter_))
    if how == "kink":   # a kinked form (seed: with the interaction or not) as the quantile -exp(s(x)), from its least-squares fit with its pooled quantile; the design in coordinates in which its columns are orthonormal on the estimation rows
        lbar, KT, mid, Rc, p0 = KSTART[(key, t, seed)]; Ri = np.linalg.inv(Rc); U = trans(X, lbar); D = np.empty((len(U), len(p0))); p0 = Rc @ p0; kind = "exp"
        for s in range(0, len(U), CHUNK): D[s:s + CHUNK] = basis(U[s:s + CHUNK], KT, mid) @ Ri
        del U
    else: lbar, p0 = START[(key, t, how)]; D = R9.design(X, lbar); kind = how
    z = z.astype(float); f0 = qloss(p0, D, z, t, kind)[0]; best = (f0, np.array(p0, float)); nf = 1
    for _ in range(3):   # restarted, because the loss has kinks and a line search can stop early
        r = optimize.minimize(qloss, best[1], args=(D, z, t, kind), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000, "ftol": 1e-13, "gtol": 1e-9, "maxcor": 20}); nf += int(r.nfev)
        if r.fun < best[0]: best = (float(r.fun), r.x)
    if how == "kink": b = Ri @ best[1]; Ut = trans(Xte, lbar); return a, (-np.exp(np.concatenate([basis(Ut[s:s + CHUNK], KT, mid) @ b for s in range(0, len(Ut), CHUNK)])).astype(np.float32), b, f0, best[0], nf)
    Dt = R9.design(Xte, lbar); return a, ((Dt @ best[1] if how == "lin" else -np.exp(Dt @ best[1])).astype(np.float32), best[1], f0, best[0], nf)
def nw(s):   # a daily series' mean over its standard error, Bartlett weights on ten lags (r124's routine). Null on fewer than MINDAYS days, or when the variance estimate is not positive, where r124's routine would print a figure in the thousands
    if len(s) < MINDAYS: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(v / len(s))), 2) if v > 0 else None
def lrse(s):   # standard error of the sum of a daily series, the same weights (r175's)
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return math.sqrt(max(v, 0.0) * len(s))
class Sample:   # the scored rows of a set of stocks (rows None: all of them), with daily sums of a row-level series by cell
    def __init__(self, name, rows, dpos, nd, kind): self.name, self.rows, self.nd, self.tot = name, rows, nd, float("nan"); self.dpos = dpos if rows is None else dpos[rows]; self.kidx, self.kcnt = self.cells(kind, 5)
    def take(self, v): return v if self.rows is None else v[self.rows]
    def cells(self, code, nc): idx = self.dpos * nc + self.take(code); return idx, np.bincount(idx, minlength=self.nd * nc).reshape(self.nd, nc).astype(float)   # the cell of each row, and rows by day and cell
    def daily(self, v, idx, nc): return np.bincount(idx, weights=np.asarray(self.take(v), float), minlength=self.nd * nc).reshape(self.nd, nc)
    def day(self, v): return np.bincount(self.dpos, weights=np.asarray(self.take(v), float), minlength=self.nd)
def walk(o, path=()):   # every leaf of the result that is a number or null, with its path
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, path + (k,))
    elif isinstance(o, (list, tuple)):
        for v in o: yield from walk(v, path)
    elif o is None or (isinstance(o, (int, float)) and not isinstance(o, bool)): yield path, o
def dump(o, path=None):   # the result as JSON with each list of numbers on one line; read back and compared with the plain form before anything is written. A path that ends in .npz gets the same text as one array of a compressed archive
    s = json.dumps(o, indent=1); t = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", s); assert json.dumps(json.loads(t), indent=1) == s, "the compact form of the result does not read back"
    if path and path.endswith(".npz"): np.savez_compressed(path, tables=np.array(t)); assert str(np.load(path)["tables"]) == t, "the stored tables do not read back"
    elif path: open(path, "w").write(t)
    return len(t)
if __name__ == "__main__":
    if MAXN < 0 or MAXN > MAXTEST: sys.exit("r172 stops: R172_MAXN is the number of stocks of a code test and may not be above %d (it is %d). A run on more stocks is a full run, which takes no R172_MAXN and needs the predictions written first." % (MAXTEST, MAXN))
    if not MAXN and placeholder(): sys.exit("r172 stops: the predictions and the thresholds of the reading rule in the header of this script are still a placeholder. They are written and committed by the author before the full run; R172_MAXN=40 runs the code test.")
    if HAVE and not os.path.exists(ROWS): sys.exit("r172 stops: %s is missing. r169 writes it when its full run ends (data/panels/crsp_universe/r169rows.npz). This script does not estimate the model with a leverage term or r169's trees again on the full universe; run tools/r169_what_the_learner_learns.py first." % os.path.basename(ROWS))
    for nm_, f_ in (("r169's result file", CHECK), ("r169's by-year file", CHECK_BY)):
        if f_ and not os.path.exists(f_): sys.exit("r172 stops: %s is missing (%s); the pair of A is checked against it." % (nm_, os.path.basename(f_)))
    if CHECK_75 and not os.path.exists(CHECK_75): CHECK_75 = None   # r175's two result files are used when they are there
    if CHECK_AFT and not os.path.exists(CHECK_AFT):
        if not MAXN: sys.exit("r172 stops: results/paper/diagnostics/r175/after_the_run.json is missing; the table of G(d) on the scale of the model with a leverage term is checked against it.")
        CHECK_AFT = None
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); B4 = np.load(os.path.join(UD, "r140rows.npz")); TQ = np.load(os.path.join(UD, "r140q.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); bsd, bmu = (B4[k].astype(float) for k in ("bsd", "bmu"))
    if MAXN: keep = nid < MAXN; assert keep[:int(keep.sum())].all(); nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7, bsd, bmu = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7, bsd, bmu))
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; nte = int(te.sum())
    day = dd.astype("datetime64[D]"); D16 = np.datetime64("2016-01-01"); assert (day[pre] < D16).all() and (day[te] >= D16).all() and (np.diff(te.astype(np.int8))[np.diff(nid) == 0] >= 0).all(), "the split between estimation rows and scored rows is not at 2016"
    if HAVE:
        K9 = np.load(ROWS); assert len(K9["vL"]) == len(y) and len(K9["q_L_0"]) == nte, "the rows file of r169 is not on these stocks"; vL, muL, nuL, hL = (K9[k].astype(float) for k in ("vL", "muL", "nuL", "hL")); lg("the scale of the model with a leverage term, r169's trees and its kinds of day read from %s" % os.path.basename(ROWS))
    else:   # code test only: r169's own steps (its lines 132 and 133)
        Clock, gd, nrs = C7.clock_factory(C7._lib(), y, nid, dd, typ, te, 0.01, 100.0)
        with Pool(NW) as pool: S0 = L7.routine((y, typ, te, nid, cut), Clock, False, None, pool); S1 = L7.routine((y, typ, te, nid, cut), Clock, True, S0["X"], pool)
        vL, muL, nuL, hL = S1["v"], S1["mu"], S1["nu"], S1["h"]; lg("code test: the model with a leverage term estimated on %d stocks by r169's steps" % N)
    bj = np.sqrt(np.where(r0, bsd ** 2 + (v7 - h7), bsd ** 2 * v7 / h7))   # r140's line 91: the Beta-t-EGARCH variance plus the model's announcement variance on a reaction day, times the model's multiple on the day after
    SCL = {"g": (mu, sig, nu, None), "m": (mu7, np.sqrt(v7), nu7, np.sqrt(h7)), "L": (muL, np.sqrt(vL), nuL, np.sqrt(hL)), "j": (bmu, bj, None, bsd)}   # mean, scale, degrees of freedom, ordinary scale
    NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term", "j": "Beta-t-EGARCH with the model's announcement variance"}; TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": "trees on the scale of the model with a leverage term"}; TJ = "trees on the robust scale with the model's announcement variance, calendar inputs"; TS = lambda s: TN["L"] + ", fitted again here with seed %d" % s
    R9.G.update(S=cut, y=y, SC={k: (np.broadcast_to(v[0], y.shape), v[1]) for k, v in SCL.items()})
    with Pool(NW) as pool: res = pool.map(R9.feat, range(N), chunksize=4)
    FE = {lab: np.concatenate([o[lab] for o in res]) for lab in SCL}; del res; lg("%d stocks, %d stock-days, %d scored: inputs built on four scales" % (N, len(y), nte))
    RU = {}; KR = {}; QP = {}; NOK = {}; FINT = {}; EDG = {}; zLfull = None
    for lab, (mu_, sc, nu_, ho) in SCL.items():
        F = FE.pop(lab); X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; QP[lab] = {a: float(np.quantile(z[ok], a)) for a in AL}; NOK[lab] = int(ok.sum()); FINT[lab] = fin[te]
        if lab == "L" and not HAVE: zLfull = z
        for var, X in (("", X5),) + (() if ho is None else (("o", np.column_stack([np.log(np.maximum(ho, 1e-6)).astype(np.float32), X5[:, 1:]])),)):
            RU[lab + var] = rule(X, z, fin, ok, te, FLOORS if lab != "j" else FLOORS[:1])
            if lab == "j": continue
            POOLS[lab + var] = (X[ok], F[ok, 5], X[te]); r_ = RU[lab + var][1][FLOORS[0]]
            for a in AL: p0 = r_["b"].copy(); p0[0] += math.log(-r_["q"][a]) - r_["c"]; START[(lab + var, a, "exp")] = (RU[lab + var][0], p0); START[(lab + var, a, "lin")] = (RU[lab + var][0], np.r_[QP[lab][a], np.zeros(6)])
        if lab != "j":
            KR[lab] = {inter: kinked(X5, z, fin, ok, te, RU[lab][0], inter, direct=bool(MAXN)) for inter in (False, True)}; Xo = POOLS[lab][0]; EDG[lab] = {"bins": [np.quantile(Xo[:, j].astype(float), KNOTS) for j in range(5)], "terciles": {j: np.quantile(Xo[:, j].astype(float), [1 / 3, 2 / 3]) for j in (0, 2)}, "scale": np.quantile(sc[ok], QSL)}
            for inter, k_ in KR[lab].items():
                for a in AL: p0 = k_["b"].copy(); p0[0] += math.log(-k_["q"][a]) - k_["c"]; KSTART[(lab, a, inter)] = (RU[lab][0], k_["KT"], k_["mid"], k_["chol"], p0)   # the least-squares fit with its pooled quantile, as the quantile -exp(s(x))
            assert KR[lab][False]["mse"] <= RU[lab][1][FLOORS[0]]["mse"] + 1e-10 and KR[lab][True]["mse"] <= KR[lab][False]["mse"] + 1e-10, "on the estimation rows the kinked rule fits worse than the form it contains (%s)" % lab
    del FE, F, X5, z; miss = {NM[l]: int((~FINT[l]).sum()) for l in SCL}; lg("the rule fitted on four scales at each floor, as in r169 and with the ordinary variance in its log-scale term; the kinked rule fitted on three scales, with and without the interaction (%s numbers)" % ", ".join("%d and %d" % (len(KR[l][False]["b"]), len(KR[l][True]["b"])) for l in KR))
    if HAVE: dev = {l: float(np.abs(RU[l][1][FLOORS[0]]["f"] - K9["rule_" + l]).max()) for l in TN}; assert max(dev.values()) < 1e-4, "r169's stored rule is not reproduced: %s" % dev; lg("r169's stored rule reproduced on three scales (largest difference in x'b %.1e)" % max(dev.values()))
    for l in RU: RU[l][1][FLOORS[0]]["f"] = None
    if CHECK:   # before the long fits: r169's gains for its rule and for its stored trees must be the ones found from these rows
        J9 = json.load(open(CHECK)); d0 = 0.0
        for li, a in enumerate(AL):
            tot = M.pin(y[te], (mu + sig * M.tq(a, nu))[te], a).sum()
            for lab in TN:
                mu_, sc = SCL[lab][:2]; r_ = RU[lab][1][FLOORS[0]]; qs = {NM[lab] + rn("", FLOORS[0]): mu_[te] + sc[te] * np.exp(r_["ft"]) * r_["q"][a], **({TN[lab]: K9["q_%s_%d" % (lab, li)].astype(float)} if HAVE else {})}
                for k, q in qs.items(): d0 = max(d0, abs(100 * (1 - M.pin(y[te], q, a).sum() / tot) - J9["level %g%%" % (100 * a)][GK][k][0]))
        assert d0 < 0.011, "r169's gains for its rule and its trees are not reproduced (largest difference %.3f)" % d0; lg("first check against r169's result file passed: its gains for the rule and for its stored trees are found again")
    TREES = [(lab + var, a, es, 0) for es in (False, "auto") for lab in TN for var in ("", "o") if lab + var in POOLS for a in AL] + [("L", a, "auto", s) for s in SEEDS for a in AL]; JOBS = TREES + [(key, a, kind, None) for key, a, kind in START]; KJOBS = [(lab, a, "kink", inter) for lab, a, inter in KSTART]   # the fits with all 250 iterations first
    NK = max(1, NW // 2)   # a fit of a kinked form by the quantile loss holds a design of about thirty columns, four times that of E, so these fits have half the workers to themselves and run beside the others
    with Pool(min(max(1, NW - NK), len(JOBS))) as pool, Pool(min(NK, len(KJOBS))) as kpool: rk = kpool.map_async(job, KJOBS, chunksize=1); FT = dict(pool.map(job, JOBS, chunksize=1)); FT.update(rk.get())
    for key, a, kind in START: assert FT[(key, a, kind, None)][3] <= FT[(key, a, kind, None)][2] + 1e-12, "a fit of E ended above its start"
    for lab, a, inter in KSTART: f_ = FT[(lab, a, "kink", inter)]; assert abs(f_[2] - KR[lab][inter]["ql"][a]) < 1e-9 and f_[3] <= f_[2] + 1e-12, "a fit of a kinked form by the quantile loss did not start at the least-squares fit with its pooled quantile, or ended above it"
    lg("%d tree fits, %d fits of the two other forms and %d fits of the kinked forms by the quantile loss done (evaluations of the loss in a search: %d to %d for the two other forms, %d to %d for the kinked forms)" % ((len(TREES), len(START), len(KJOBS)) + tuple(f(FT[k][4] for k in ks) for ks in (JOBS[len(TREES):], KJOBS) for f in (min, max)))); XT = {k: v[2] for k, v in POOLS.items()}
    if not MAXN: POOLS.clear()
    if HAVE: aF, aB = K9["aF"], K9["aB"]
    else:   # code test only: days after a shock, r169's lines 156 to 158
        shock = np.abs(zLfull) > R9.ZS; cnt = pd.Series(shock).groupby(dd).mean(); sb = shock & np.isin(dd, cnt[cnt >= R9.BROAD].index.values); sf = shock & ~sb
        def after(flag): c = np.concatenate([[0], np.cumsum(flag.astype(np.int64))]); idx = np.arange(len(flag)); lo = np.maximum(idx - R9.WIN, cut[:-1][nid]); return (c[idx] - c[lo]) > 0
        aB = after(sb) & ro; aF = after(sf) & ro & ~aB
    assert not (aF & aB).any() and not ((aF | aB) & ~ro).any(), "the kinds of day overlap"
    # ---- the scored rows: days, periods, kinds of day, the two sets of stocks, and the figures every table is made of
    yt = y[te]; dte = dd[te]; days = np.unique(dte); nd = len(days); dpos = np.searchsorted(days, dte); dday = days.astype("datetime64[D]"); dcr = (dday >= CR0) & (dday <= CR1); dyr = dday.astype("datetime64[Y]").astype(int) + 1970; YEARS = sorted(set(dyr.tolist())); crash = dcr[dpos]; calm = ~crash
    kind = np.where(r0, 0, np.where(r1, 1, np.where(aF, 2, np.where(aB, 3, 4))))[te].astype(np.int64); KINDS = (("reaction days", [0]), ("day after", [1]), ("ordinary days", [2, 3, 4]), ("ordinary days after a firm-specific shock", [2]), ("ordinary days after a market-wide shock", [3]), ("other ordinary days", [4])); PER3 = (("all days", None), ("the crash", dcr), ("all other days", ~dcr))
    ALLS = Sample("all stocks", None, dpos, nd, kind); OUTS = Sample("the stocks not in the earlier check", np.flatnonzero(nid[te] >= SEEN), dpos, nd, kind); SAMPLES = (ALLS, OUTS); dmT = T.dmf(dte); assert len(OUTS.rows) > 0 and (OUTS.kcnt.sum(1) > 0).all()
    def fig(s, c, tot, dk=None):   # s, c: daily sums and daily row counts of a set of rows; dk: the days of a period. Points, statistic on daily means over the rows of the set, statistic on daily sums over all scored days
        if dk is not None: s = np.where(dk, s, 0.0); c = np.where(dk, c, 0.0)
        if not c.any(): return None
        ok = c > 0; return [R(100 * s.sum() / tot), nw(s[ok] / c[ok]), nw(s)]
    def three(S, v): s = S.day(v); c = S.kcnt.sum(1); return {p: fig(s, c, S.tot, dk) for p, dk in PER3}
    def pair(S, d):   # d by scored row: the loss of the second-named forecast less the loss of the first-named, so positive means the first-named has the lower loss
        D = S.daily(d, S.kidx, 5); s = D.sum(1); c = S.kcnt.sum(1); o = {p: fig(s, c, S.tot, dk) for p, dk in PER3}; o["by year"] = {str(k): fig(s, c, S.tot, dyr == k) for k in YEARS}
        o["by kind of day"] = {g: {p: fig(D[:, cols].sum(1), S.kcnt[:, cols].sum(1), S.tot, dk) for p, dk in PER3} for g, cols in KINDS}
        o["standard error of the points from daily sums: all days, the crash, all other days"] = [R(100 * lrse(s if dk is None else np.where(dk, s, 0.0)) / S.tot) for _, dk in PER3]; return o
    def breach(S, hit):   # breach rate, pct, over all days, by kind of day, in the crash and on all other days
        H = S.daily(hit, S.kidx, 5); c = S.kcnt; pc = lambda h, n: R(100 * h / n, 2) if n > 0 else None
        return {"all days": pc(H.sum(), c.sum()), **{g: pc(H[:, cols].sum(), c[:, cols].sum()) for g, cols in KINDS}, **{p: pc(H[dk].sum(), c[dk].sum()) for p, dk in PER3[1:]}}
    def bintable(S, code, names, cmp, hitT, lm):   # rows by cell. cmp: {name of a conventional forecast: (its loss less the trees', its breaches)}; hitT: the trees' breaches; lm: {name: log multiplier by row}. A row whose code is len(names) is in no cell.
        nc = len(names) + 1; idx, cnt = S.cells(code, nc); HT = S.daily(hitT, idx, nc); DD = {k: (S.daily(d, idx, nc), S.daily(h, idx, nc)) for k, (d, h) in cmp.items()}; LM = {k: S.daily(np.where(code < nc - 1, v, 0.0), idx, nc).sum(0) for k, v in lm.items()}; o = {}
        for b, nm_ in enumerate(names):
            c = cnt[:, b]; n = c.sum()
            if n == 0: o[nm_] = None; continue
            br = lambda H: [R(100 * H[dk, b].sum() / c[dk].sum(), 2) if c[dk].sum() > 0 else None for dk in (~dcr, dcr)]
            e = {"share of scored rows, pct": R(100 * n / cnt.sum(), 2), "share of crash rows, pct": R(100 * c[dcr].sum() / max(cnt[dcr].sum(), 1.0), 2), "mean log multiplier": {k: R(v[b] / n, 4) for k, v in LM.items()}, "breach rate of the trees, pct: all other days, the crash": br(HT)}
            for k, (Dk, Hk) in DD.items(): e["trees less %s: points and two statistics" % k] = {p: fig(Dk[:, b], c, S.tot, dk) for p, dk in PER3}; e["breach rate of %s, pct: all other days, the crash" % k] = br(Hk)
            o[nm_] = e
        return o
    co = lambda b: {R9.RULE[j]: R(b[j], 4) for j in range(7)}; VAR = {"": "inputs as in r169", "o": "the ordinary variance in the log-scale input"}
    def kco(k):   # the kinked rule's numbers, named
        nms = ["constant"] + [x for j in range(5) for x in [KIN5[j]] + ["%s, beyond %.4f" % (KIN5[j], kt) for kt in k["KT"][j]]] + (["log scale less its mean, times log mean |z| of the last 5 days less its mean"] if k["mid"] is not None else []); assert len(nms) == len(k["b"]); return {n_: R(b_, 5) for n_, b_ in zip(nms, k["b"])}
    OUT = {"universe": "the 1,830 stocks and rows of r116; every form estimated on days before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header",
           "signs": "A ahead of B, or A less B: the loss of B minus the loss of A, so positive means that the first-named forecast has the lower loss. Points are points of GARCH-t's loss over all scored days (of the same set of stocks).",
           "statistics": "each figure in points is followed by two statistics: Diebold-Mariano on daily means over the rows of the subset (r124's routine), and the same on daily sums over all scored days, a day with no row of the subset counting as zero (the test of the points). Null: no row in the cell, fewer than %d days, or a variance estimate that is not positive." % MINDAYS,
           "the crash": "February to April 2020 (%d scored days of %d)" % (int(dcr.sum()), nd), "ratios": "computed from unrounded sums",
           "stocks": N, "the two sets of stocks": {ALLS.name: N, OUTS.name: int(N - SEEN), "what the second is": "stock number %d and above. B to E were tried on the scored years of the stocks below that number before this run; the pooled fits use every stock's rows before 2016, so this is a split of the scoring only, and points are points of GARCH-t's loss on these stocks" % SEEN},
           "stock-days before 2016 in the pooled fits": {NM[l]: NOK[l] for l in SCL}, "stock-days scored": {ALLS.name: nte, OUTS.name: int(len(OUTS.rows))}, "scored days": nd,
           "scored rows where one of the five inputs is missing (there the rule and the kinked rule use their own pooled quantile with x'b set to zero, the two forms of E and the kinked forms fitted by the quantile loss use the plain pooled quantile, and the trees their own handling of a missing value)": miss,
           "tree settings": C.HGB, "inputs": C.ZX, "the rule's terms": R9.RULE, "floors on |z|": list(FLOORS), "share of scored days, pct": {g: R(100 * ALLS.kcnt[:, cols].sum() / nte, 2) for g, cols in KINDS},
           "the rule's coefficients": {NM[l[0]] + rn(l[1:], fl)[:-24]: co(r_["b"]) for l in RU for fl, r_ in RU[l][1].items()},
           "the rule's and the kinked rule's mean squared error of log|z| (floor %g) on the stock-days before 2016: the rule, the kinked rule, the kinked rule with the interaction" % FLOORS[0]: {NM[l]: [R(RU[l][1][FLOORS[0]]["mse"], 6), R(KR[l][False]["mse"], 6), R(KR[l][True]["mse"], 6)] for l in KR},
           "the kinked rule's numbers (each input, then its positive part beyond each knot)": {NM[l]: {"the kinked rule": kco(KR[l][False]), "the kinked rule with the interaction": kco(KR[l][True])} for l in KR},
           "the median of yesterday's z capped at 5 either way over the stock-days before 2016, and whether it is left out as a knot (it is when it lies within %g of the knot at zero)" % NEAR: {NM[l]: [R(KR[l][False]["med"][0], 4), KR[l][False]["med"][1]] for l in KR},
           "evaluations of the loss in the search of each fit by the quantile loss": {"the two other forms of E": {"%s, %s%s, %g%%" % (NM[k[0][0]], EN[k[2]][2:], ORD if k[0][1:] else "", 100 * k[1]): FT[k][4] for k in JOBS[len(TREES):]}, "the kinked forms": {"%s, %s, %g%%" % (NM[k[0]], (KQ2 if k[3] else KQ1)[2:], 100 * k[1]): FT[k][4] for k in KJOBS}},
           "iterations the trees used (of %d): with early stopping, without" % C.HGB["max_iter"]: {"%s, %s, %g%%" % (TN[lab], VAR[var], 100 * a): [FT[(lab + var, a, "auto", 0)][1], FT[(lab + var, a, False, 0)][1]] for lab in TN for var in VAR if lab + var in XT for a in AL},
           "iterations the trees on the scale of the model with a leverage term used with early stopping, by seed": {"%g%%" % (100 * a): {"seed %d" % s: FT[("L", a, "auto", s)][1] for s in (0,) + SEEDS} for a in AL}}
    FINITE = []; DEV = {}; NSAVED = 0
    MVB = "the movement of the pair with the ordinary variance on both sides (that pair less the pair on r169's inputs, the trees fitted again here in both)"; MVC = "the movement of the pair from floor %g (the pair at this floor less the pair at floor %g, which is the rule at floor %g ahead of the rule at this floor: the trees are the same in both)" % ((FLOORS[0],) * 3)
    GBK, GDK = "(b) trees less the rule with rows binned by one input", "(d) trees less the rule with rows binned by the level of the scale (percentiles of the scale over the estimation rows of all stocks together; every scored row is in a bin)"; LSK, SLK = "the same form fitted by least squares ahead of it", "slopes of the combined loss, the trees first and this form second"
    AKEY, BKEY, CKEY, DKEY, EKEY, FKEY, GKEY, HKEY = "A. like for like on r169's inputs", "B. the ordinary variance in the log-scale input", "C. the floor on |z|", "D. early stopping off", "E. two other fits of the rule's form", "F. Beta-t-EGARCH with the model's announcement variance, no trees", "G. the states where the trees narrow the quantile", "H. a conventional form with kinks"
    QD = []
    for li, a in enumerate(AL):   # first pass: every forecast of both levels is built and stored; no loss is computed in it (the only losses on scored rows before this point are those of r169's rule and of its stored trees in the first check against r169's result file)
        Q = {}; KEEP = set()
        def put(k, q, keep=False):
            assert k not in Q, k; FINITE.append(bool(np.isfinite(q).all())); Q[k] = q
            if keep: KEEP.add(k)
        for lab, (mu_, sc, nu_, ho) in SCL.items():
            n0 = NM[lab]; mt, st = mu_[te], sc[te]; qP = QP[lab][a]
            if nu_ is not None: put(n0, mt + st * M.tq(a, nu_[te]))
            put(n0 + PQ, mt + st * qP)
            for var in VAR:
                if lab + var not in RU: continue
                for fl, r_ in RU[lab + var][1].items(): put(n0 + rn(var, fl), mt + st * np.exp(r_["ft"]) * r_["q"][a], keep=not var and fl == FLOORS[0])
                if lab + var in XT:
                    for es in ("auto", False): put(TN[lab] + tv(var, es), mt + st * FT[(lab + var, a, es, 0)][0])
                    for kd in EN: put(n0 + en(var, kd), mt + st * np.where(FINT[lab], FT[(lab + var, a, kd, None)][0].astype(float), qP))
            if lab in TN:
                put(TN[lab], K9["q_%s_%d" % (lab, li)].astype(float) if HAVE else mt + st * FT[(lab, a, "auto", 0)][0], keep=True)   # r169's own trees
                for inter, kn, kq in ((False, KN1, KQ1), (True, KN2, KQ2)): k_ = KR[lab][inter]; put(n0 + kn, mt + st * np.exp(k_["ft"]) * k_["q"][a], keep=True); put(n0 + kq, mt + st * np.where(FINT[lab], FT[(lab, a, "kink", inter)][0].astype(float), qP), keep=True)
                put("the equal-weight average of the %s and the rule" % TN[lab], 0.5 * Q[TN[lab]] + 0.5 * Q[n0 + rn("", FLOORS[0])])
            if lab == "L":
                for s in SEEDS: put(TS(s), mt + st * FT[("L", a, "auto", s)][0])
        tj = TQ["%s|%s" % (TJ, a)].astype(float)[:nte]; assert len(tj) == nte; put(TJ, tj)
        if not MAXN: np.savez_compressed(os.path.join(UD, "r172rows_%d.npz" % li), names=np.array(list(Q)), bj=bj.astype(np.float32), **{"q%03d" % i: v.astype(np.float32) for i, v in enumerate(Q.values())}); NSAVED += len(Q)   # stored before any table is made; licensed returns are behind the rows, so they stay in data/
        else: buf = io.BytesIO(); np.savez_compressed(buf, names=np.array(list(Q)), bj=bj.astype(np.float32), **{"q%03d" % i: v.astype(np.float32) for i, v in enumerate(Q.values())}); NSAVED += len(Q); del buf   # code test: the same arrays written to memory and thrown away
        QD.append((Q, KEEP))
    assert all(FINITE), "a forecast is not finite"; lg("%d forecasts at each of %d levels built and stored (in memory only in a code test) before any table is made" % (len(FINITE) // len(AL), len(AL)))
    for li, a in enumerate(AL):   # second pass: the losses and every table
        Q, KEEP = QD[li]; QD[li] = None; L = {k: M.pin(yt, q, a) for k, q in Q.items()}; HIT = {k: yt <= q for k, q in Q.items()}; QQ = {k: Q[k] for k in KEEP}; del Q; o = {"pooled quantile of z before 2016": {NM[lab]: R(QP[lab][a], 4) for lab in SCL}}
        for lab in TN: DEV["%s, %g%%" % (TN[lab], 100 * a)] = float(np.quantile(np.abs(L[TN[lab] + AGAIN] - L[TN[lab]]), 0.999))
        ALLS.tot = float(L["GARCH-t"].sum()); OUTS.tot = float(L["GARCH-t"][OUTS.rows].sum()); BR = {S.name: {k: breach(S, h) for k, h in HIT.items()} for S in SAMPLES}
        P = lambda S, k1, k2: pair(S, L[k2] - L[k1])   # k1 ahead of k2
        sums = lambda S, v: (lambda s: [s.sum(), s[dcr].sum(), s[~dcr].sum()])(S.day(v))   # unrounded: all days, the crash, all other days
        gp = lambda S, k1, k2: R(100 * sums(S, L[k2] - L[k1])[0] / S.tot)
        share = lambda S, kn, kd, base: [R(100 * x / x2, 1) if x2 != 0 else None for x, x2 in zip(sums(S, L[base] - L[kn]), sums(S, L[base] - L[kd]))]   # the gain of kn over base as a share of the gain of kd over base, pct: all days, the crash, all other days
        slopes = lambda S, k1, k2: {S0K: three(S, ((yt <= QQ[k2]) - a) * (QQ[k1] - QQ[k2])), S1K: three(S, ((yt <= QQ[k1]) - a) * (QQ[k1] - QQ[k2])), "how to read": "d/dw of the loss of w (first) + (1 - w) (second), points of GARCH-t's loss per unit weight, with the two statistics. At w = 0 a negative slope means that weight on the first forecast lowers the second's loss (the second does not contain the first). At w = 1 a positive slope means that weight on the second lowers the first's loss (the first does not contain the second)."}
        x0 = P(ALLS, TN["L"], NM["L"] + rn("", FLOORS[0])); d_ = L[NM["L"] + rn("", FLOORS[0])] - L[TN["L"]]; assert abs(x0["all days"][1] - dmT(d_, np.ones(nte, bool))) < 0.011 and abs(x0["the crash"][1] - dmT(d_, crash)) < 0.011 and abs(x0["by kind of day"]["reaction days"]["all days"][1] - dmT(d_, kind == 0)) < 0.011, "the statistic on daily means is not r124's"
        o[GK] = {k: [R(100 * (1 - L[k].sum() / ALLS.tot), 2)] + three(ALLS, L["GARCH-t"] - L[k])["all days"][1:] for k in L if k != "GARCH-t"}; o[BK] = BR[ALLS.name]
        o["the same two tables on " + OUTS.name] = {GK: {k: [R(100 * (1 - L[k][OUTS.rows].sum() / OUTS.tot), 2)] + three(OUTS, L["GARCH-t"] - L[k])["all days"][1:] for k in L if k != "GARCH-t"}, BK: BR[OUTS.name]}
        A_ = {}; G_ = {}; H_ = {}; B2 = {}; C2 = {}; D2 = {}; E2 = {}
        for S in SAMPLES:
            B_ = {}; C_ = {}; D_ = {}; E_ = {}; brk = lambda ks, g="reaction days": [BR[S.name][k][g] for k in ks]
            for lab in TN:
                n0 = NM[lab]; P_, R_, T_, T2 = n0 + PQ, n0 + rn("", FLOORS[0]), TN[lab], TN[lab] + AGAIN
                if S is ALLS:
                    A_[n0] = {PAIR: P(S, T_, R_), "the rule ahead of one pooled quantile": P(S, R_, P_), "trees ahead of one pooled quantile": P(S, T_, P_), SHK + ": all days, the crash, all other days": share(S, R_, T_, P_),
                              "breach, pct, by kind of day and period: one pooled quantile, the rule, the trees": {g: [BR[S.name][k][g] for k in (P_, R_, T_)] for g in BR[S.name][P_]}, "slopes of the combined loss, the trees first and the rule second": slopes(S, T_, R_)}
                if lab + "o" in RU:
                    RO, TO = n0 + rn("o", FLOORS[0]), T_ + ORD
                    B_[n0] = {"the rule's coefficient on the log-scale term: as in r169, with the ordinary variance": [R(RU[lab][1][FLOORS[0]]["b"][1], 4), R(RU[lab + "o"][1][FLOORS[0]]["b"][1], 4)], "the rule with the ordinary variance ahead of the rule as in r169": P(S, RO, R_), "trees with the ordinary variance ahead of the trees fitted again here": P(S, TO, T2),
                              "like for like with the ordinary variance on both sides: trees ahead of the rule with one pooled quantile": P(S, TO, RO), MVB: pair(S, (L[RO] - L[TO]) - (L[R_] - L[T2])), "with the ordinary variance on both sides: " + SHK + ": all days, the crash, all other days": share(S, RO, TO, P_),
                              "gain over one pooled quantile, points, all days: the rule as in r169, the rule with the ordinary variance, the trees fitted again here, the trees with the ordinary variance": [gp(S, R_, P_), gp(S, RO, P_), gp(S, T2, P_), gp(S, TO, P_)],
                              "breach on reaction days, pct: the scale's own quantile, one pooled quantile, the rule as in r169, the rule with the ordinary variance, the trees fitted again here, the trees with the ordinary variance": brk((n0, P_, R_, RO, T2, TO))}
                C_[n0] = {VAR[var]: {"floor %g" % fl: {"share of stock-days before 2016 at or under the floor, pct": R(r_["at"], 2), "coefficient on the log-scale term": R(r_["b"][1], 4), "the rule ahead of one pooled quantile": P(S, n0 + rn(var, fl), P_), "trees on the same inputs ahead of the rule with one pooled quantile": P(S, T_ + ORD if var else T_, n0 + rn(var, fl)), **({MVC: P(S, n0 + rn(var, FLOORS[0]), n0 + rn(var, fl))} if fl != FLOORS[0] else {}), "breach on reaction days, pct": BR[S.name][n0 + rn(var, fl)]["reaction days"]} for fl, r_ in RU[lab + var][1].items()} for var in VAR if lab + var in RU}
                D_[n0] = {VAR[var]: {"iterations used with early stopping, of %d" % C.HGB["max_iter"]: FT[(lab + var, a, "auto", 0)][1], "trees without early stopping ahead of the same trees with it": P(S, T_ + tv(var, False), T_ + tv(var, "auto")), "trees without early stopping ahead of the rule with one pooled quantile on the same inputs": P(S, T_ + tv(var, False), n0 + rn(var, FLOORS[0])),
                                     "the same trees with early stopping, fitted again here, ahead of the rule with one pooled quantile on the same inputs": P(S, T_ + tv(var, "auto"), n0 + rn(var, FLOORS[0])), "trees without early stopping ahead of one pooled quantile": P(S, T_ + tv(var, False), P_),
                                     "breach on reaction days, pct: with early stopping, without": brk((T_ + tv(var, "auto"), T_ + tv(var, False)))} for var in VAR if lab + var in XT}
                D_[n0]["the trees fitted again here ahead of r169's stored trees (zero if reproduced)"] = P(S, T2, T_)["all days"]
                if lab == "L": D_[n0]["other draws of the hold-out (the trees with early stopping, r169's inputs, another seed)"] = {"seed %d" % s: {"iterations used, of %d" % C.HGB["max_iter"]: FT[("L", a, "auto", s)][1], "ahead of the trees fitted again here with seed 0": P(S, TS(s), T2), "ahead of the rule with one pooled quantile": P(S, TS(s), R_), "trees without early stopping ahead of it": P(S, T_ + OFF, TS(s))} for s in SEEDS}
                E_[n0] = {VAR[var]: {"mean quantile loss on the stock-days before 2016: one pooled quantile, the rule and one pooled quantile, the linear quantile regression, exp(x'b) fitted by the quantile loss": [R(FT[(lab + var, a, k_, None)][i_], 8) for i_ in (2, 3) for k_ in ("lin", "exp")],
                                     "coefficients of the linear quantile regression (units of z)": co(FT[(lab + var, a, "lin", None)][1]), "coefficients of exp(x'b) fitted by the quantile loss (the constant holds the log of the pooled quantile)": co(FT[(lab + var, a, "exp", None)][1]),
                                     **{EN[kd][2:]: {"ahead of one pooled quantile": P(S, n0 + en(var, kd), P_), "the rule with one pooled quantile on the same inputs ahead of it": P(S, n0 + rn(var, FLOORS[0]), n0 + en(var, kd)), "trees on the same inputs ahead of it": P(S, T_ + ORD if var else T_, n0 + en(var, kd)),
                                                     "trees without early stopping on the same inputs ahead of it (the same inputs, the same estimation rows and the same loss on both sides)": P(S, T_ + tv(var, False), n0 + en(var, kd))} for kd in EN}} for var in VAR if lab + var in XT}
            B2[S.name], C2[S.name], D2[S.name], E2[S.name] = B_, C_, D_, E_
        S = ALLS; brk = lambda ks, g="reaction days": [BR[S.name][k][g] for k in ks]; nj = NM["j"]; PJ, RJ, RJO = nj + PQ, nj + rn("", FLOORS[0]), nj + rn("o", FLOORS[0]); PL, RL = NM["L"] + PQ, NM["L"] + rn("", FLOORS[0]); RLO = NM["L"] + rn("o", FLOORS[0])
        F_ = {"the scale": "r140's stored Beta-t-EGARCH scale; its square plus the model's announcement variance on a reaction day, times the model's multiple on the day after; nothing estimated here but the rule and the pooled quantile", "the rule's coefficient on the log-scale term: full scale, Beta-t-EGARCH scale alone": [R(RU["j"][1][FLOORS[0]]["b"][1], 4), R(RU["jo"][1][FLOORS[0]]["b"][1], 4)],
              "with one pooled quantile, ahead of the model with one pooled quantile": P(S, PJ, NM["m"] + PQ), "with one pooled quantile, ahead of the model with a leverage term with one pooled quantile": P(S, PJ, PL), "the rule ahead of one pooled quantile, both on this scale": P(S, RJ, PJ), "the rule with the Beta-t-EGARCH scale alone in its log-scale term ahead of the rule": P(S, RJO, RJ),
              "with the rule, ahead of the model with a leverage term with the rule": P(S, RJ, RL), "the same, the ordinary variance in the log-scale term on both sides": P(S, RJO, RLO), "trees on the scale of the model with a leverage term ahead of it with the rule": P(S, TN["L"], RJ),
              "r140's stored trees on this scale ahead of it with the rule (not like for like: the trees have three calendar inputs as well)": P(S, TJ, RJ), "the same, against the rule with the Beta-t-EGARCH scale alone in its log-scale term": P(S, TJ, RJO), "breach on reaction days, pct: one pooled quantile, the rule, the rule with the Beta-t-EGARCH scale alone in its log-scale term, r140's stored trees": brk((PJ, RJ, RJO, TJ))}
        for lab in TN:   # G (scales L and g) and H (all three), all stocks
            n0 = NM[lab]; mu_, sc = SCL[lab][:2]; mt, st = mu_[te], sc[te]; qP = QP[lab][a]; P_, R_, T_, K1, K2, K1Q, K2Q = n0 + PQ, n0 + rn("", FLOORS[0]), TN[lab], n0 + KN1, n0 + KN2, n0 + KQ1, n0 + KQ2; AV = "the equal-weight average of the %s and the rule" % T_; r_ = RU[lab][1][FLOORS[0]]; X = XT[lab]; fin = FINT[lab]
            zq = (QQ[T_] - mt) / st; okq = zq < 0; lt = np.where(okq, np.log(np.where(okq, zq / qP, 1.0)), 0.0); lm = {"the trees": lt, "the rule": r_["ft"] + math.log(r_["q"][a] / qP), "the kinked rule": KR[lab][False]["ft"] + math.log(KR[lab][False]["q"][a] / qP), "the kinked rule with the interaction": KR[lab][True]["ft"] + math.log(KR[lab][True]["q"][a] / qP)}
            cmpR = {"the rule": (L[R_] - L[T_], HIT[R_])}; cmpK = {**cmpR, "the kinked rule": (L[K1] - L[T_], HIT[K1]), "the kinked rule with the interaction": (L[K2] - L[T_], HIT[K2])}; cut8 = np.quantile(lt[okq], QS8); code8 = np.where(okq, np.searchsorted(cut8, lt), len(BIN8))
            if lab in ("L", "g"):
                lbar = RU[lab][0]; XC = [X[:, j].astype(float) - (lbar if j == 0 else 0.0) for j in range(5)]; edges = [EDG[lab]["bins"][j] - (lbar if j == 0 else 0.0) for j in range(5)]; p1, p10 = cut8[1], cut8[2]; ga = {}
                for gname, gm in (("the lowest 1% of scored rows by the trees' log multiplier", okq & (lt <= p1)), ("the lowest 10%", okq & (lt <= p10)), ("all scored rows", np.ones(nte, bool))):
                    for pname, pm in (("all other days", calm), ("the crash", crash)):
                        mk = gm & pm & fin; n_ = int(mk.sum()); four = lambda v: [R(v.mean(), 4)] + [R(x, 4) for x in np.quantile(v, [0.1, 0.5, 0.9])]
                        ga.setdefault(gname, {})[pname] = None if n_ == 0 else {"rows": n_, "share of the period's scored rows, pct": R(100 * n_ / max(int(pm.sum()), 1), 2), "share of these rows by kind of day, pct": {g: R(100 * np.isin(kind[mk], cols).mean(), 2) for g, cols in KINDS},
                                                                                "mean, 10th, 50th and 90th percentile": {**{IN5[j]: four(XC[j][mk]) for j in range(5)}, **{"log multiplier of %s" % k: four(v[mk]) for k, v in lm.items() if k in ("the trees", "the rule")}}}
                lm2 = {k: v for k, v in lm.items() if k in ("the trees", "the rule")}; gb = {IN5[j]: {"bin edges (the 1st, 10th, 50th, 90th and 99th percentile of the input over the estimation rows; a value equal to an edge is in the lower bin)": [R(x, 4) for x in edges[j]], "bins": bintable(S, np.where(fin, np.searchsorted(edges[j], XC[j]), len(BIN6)), BIN6, cmpR, HIT[T_], lm2)} for j in range(4)}
                x5 = 5.0 * XC[4]; k5 = np.rint(x5); in5 = fin & (np.abs(x5 - k5) < 1e-3)   # the share of down days by its value: the number of down days among the last five
                gb[IN5[4]] = {"how the rows are binned": "by the value of the input, which is the number of down days among the last five over five; a cell is one value", "scored rows in no cell (the share is not a multiple of a fifth, the window holding fewer than five days)": int((fin & ~in5).sum()), "bins": bintable(S, np.where(in5, k5, len(DWN6)).astype(np.int64), DWN6, cmpR, HIT[T_], lm2)}
                gd = {"bin edges (the 10th, 50th, 90th, 99th and 99.9th percentile of the scale over the estimation rows; a value equal to an edge is in the lower bin)": [R(x, 6) for x in EDG[lab]["scale"]], "bins": bintable(S, np.searchsorted(EDG[lab]["scale"], st).astype(np.int64), BINL, cmpR, HIT[T_], lm2)}
                t0_, t2_ = EDG[lab]["terciles"][0] - lbar, EDG[lab]["terciles"][2]; code9 = np.where(fin, 3 * np.searchsorted(t0_, XC[0]) + np.searchsorted(t2_, XC[2]), 9); names9 = ["log scale: %s; five-day mean |z|: %s" % (u, v) for u in TER for v in TER]
                G_[n0] = {"the trees' log multiplier": "the log of the trees' standardised quantile over the pooled quantile; its percentiles are taken over the scored rows, the only rows on which r169 stores the trees", "rows where the trees' quantile is not below the mean (left out)": int((~okq).sum()),
                          "the 1st and 10th percentile of the trees' log multiplier over the scored rows": [R(p1, 4), R(p10, 4)], "(a) the five inputs where the trees narrow the quantile most (the log scale less its pooled mean over the estimation rows; the others as the trees see them)": ga,
                          GBK: gb, "(c) trees less the rule by thirds of the log scale and of the five-day mean |z|": {"terciles over the estimation rows: the log scale less its pooled mean; the five-day mean |z|": [[R(x, 4) for x in t0_], [R(x, 4) for x in t2_]], "cells": bintable(S, code9, names9, cmpR, HIT[T_], lm2)}, GDK: gd}
            led = sums(S, L[R_] - L[T_])   # the trees' lead over the rule, unrounded: all days, the crash, all other days
            def hk(K, inter=None):   # inter: for a form fitted by the quantile loss, whether it has the interaction
                cl = sums(S, L[R_] - L[K]); f_ = None if inter is None else FT[(lab, a, "kink", inter)]
                return {**({} if f_ is None else {LSK: P(S, K2 if inter else K1, K), "mean quantile loss on the stock-days before 2016: the same form fitted by least squares with its pooled quantile (the start of the search), this fit": [R(f_[2], 8), R(f_[3], 8)], "its numbers (the constant holds the log of the pooled quantile)": kco(dict(KR[lab][inter], b=f_[1]))}), "ahead of the rule with one pooled quantile": P(S, K, R_), "trees ahead of it": P(S, T_, K), "trees without early stopping ahead of it": P(S, T_ + OFF, K), "ahead of the equal-weight average of the trees and the rule": P(S, K, AV), "ahead of one pooled quantile": P(S, K, P_),
                                                                   "its gain over one pooled quantile as a share of the trees', pct: all days, the crash, all other days": share(S, K, T_, P_), "its lead over the rule as a share of the trees' lead over the rule, pct: all other days (the share of the trees' lead in ordinary times that it closes); the crash (the share of the trees' deficit that it takes on)": [R(100 * cl[2] / led[2], 1) if led[2] != 0 else None, R(100 * cl[1] / led[1], 1) if led[1] != 0 else None],
                                                                   SLK: slopes(S, T_, K), "breach, pct, by kind of day and period": BR[S.name][K]}
            H_[n0] = {"the kinked rule": hk(K1), "the kinked rule with the interaction": hk(K2), KQ1[2:]: hk(K1Q, False), KQ2[2:]: hk(K2Q, True), "the kinked rule with the interaction ahead of the kinked rule": P(S, K2, K1), "the same, both fitted by the quantile loss": P(S, K2Q, K1Q), "the equal-weight average of the trees and the rule ahead of the rule; ahead of the trees": [P(S, AV, R_), P(S, AV, T_)],
                      "rows by the trees' own log multiplier (percentiles over the scored rows)": bintable(S, code8, BIN8, cmpK, HIT[T_], lm)}
        o[AKEY] = A_; o[BKEY] = B2; o[CKEY] = C2; o[DKEY] = D2; o[EKEY] = E2; o[FKEY] = F_; o[GKEY] = G_; o[HKEY] = H_; OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %d forecasts scored and every table made" % (100 * a, len(L)))
        if not MAXN: lg("%g%%, scale L: %s" % (100 * a, json.dumps({"A": {k: A_[NM["L"]][PAIR][k] for k in ("all days", "the crash", "all other days")}, "H": {k: {k2: H_[NM["L"]][k]["trees ahead of it"][k2] for k2 in ("all days", "the crash", "all other days")} for k in ("the kinked rule", "the kinked rule with the interaction")}})))
    OUT["99.9th percentile of the absolute difference in loss between the trees fitted again here and r169's stored trees"] = {k: R(v, 6) for k, v in DEV.items()}
    if HAVE: bad = {k: v for k, v in DEV.items() if v > 1e-6 and not k.startswith(TN["L"])}; OUT["r169's stored trees reproduced by the trees fitted again here on GARCH-t's scale and the model's (on the scale with a leverage term the stored scale is in single precision)"] = not bad; lg("r169's stored trees on GARCH-t's scale and the model's reproduced: %s; on the scale with a leverage term the 99.9th percentile of the difference in loss is %.1e" % (not bad, max(v for k, v in DEV.items() if k.startswith(TN["L"]))))
    if not MAXN: dump(OUT, os.path.join(UD, "r172_tables_before_the_final_check.npz")); lg("the forecasts (%d arrays) and the tables are stored under data/ before the final check" % NSAVED)
    if CHECK:   # the figures that r169, r169_by_year and r175 already hold for the pair of A must be the ones found here
        dv = dict(gains=0.0, breach=0.0, points=0.0, statistics=0.0, shares=0.0, n=0); TOL = dict(gains=0.011, breach=0.011, points=0.0011, statistics=0.011, shares=0.11)
        def cmp(what, x, x9): dv["n"] += 1; dv[what] = max(dv[what], abs(x - x9) if x is not None and x9 is not None else (0.0 if x is x9 else float("inf")))   # a figure that is null on one side only counts as a failure
        JB = json.load(open(CHECK_BY)) if CHECK_BY else None; J5 = json.load(open(CHECK_75)) if CHECK_75 else None
        for a in AL:
            lv = "level %g%%" % (100 * a); o, o9 = OUT[lv], J9[lv]
            for k in set(o[GK]) & set(o9[GK]): cmp("gains", o[GK][k][0], o9[GK][k][0]); cmp("statistics", o[GK][k][1], o9[GK][k][1])
            for k in set(o[BK]) & set(o9[BK]):
                for g in o9[BK][k]: cmp("breach", o[BK][k][g], o9[BK][k][g])
            for lab in TN:
                Am = o[AKEY][NM[lab]]
                for mine, theirs in ((PAIR,) * 2, ("the rule ahead of one pooled quantile", "the rule, one pooled quantile on both sides"), ("trees ahead of one pooled quantile",) * 2):
                    for g in ["all days"] + [g for g, _ in KINDS]: x = Am[mine]["all days"] if g == "all days" else Am[mine]["by kind of day"][g]["all days"]; x9 = o9[LK][NM[lab]][theirs][g]; cmp("points", x[0], x9[0]); cmp("statistics", x[1], x9[1])
                cmp("shares", Am[SHK + ": all days, the crash, all other days"][0], o9[LK][NM[lab]][SHK])
                if JB:   # r169_by_year.py: the pair by year, in the crash and outside it, and by kind of day with both statistics (its third statistic outside the crash is on the days outside the crash only and is not compared)
                    e9 = JB[lv][NM[lab]]; mp = Am[PAIR]; kd9 = e9["by kind of day: points; statistic on daily means of that kind; statistic on daily sums"]
                    for x, x9 in [(mp["by year"][k], v) for k, v in e9["by year"].items()] + [(mp["all days"], e9["all years"]), (mp["the crash"], e9["February to April 2020"]), (mp["all other days"], e9["all but February to April 2020"])] + [(mp["by kind of day"][g]["all other days"], v) for g, v in kd9["all but February to April 2020"].items()]: cmp("points", x[0], x9[0]); cmp("statistics", x[1], x9[1])
                    for g, x9 in kd9["all years"].items(): x = mp["by kind of day"][g]["all days"]; cmp("points", x[0], x9[0]); cmp("statistics", x[1], x9[1]); cmp("statistics", x[2], x9[2])
                    cmp("shares", Am[SHK + ": all days, the crash, all other days"][2], e9[SHK]["all but February to April 2020"])
                if J5:   # r175: the pair with both statistics, and the two slopes with the statistic on daily sums
                    e5 = J5[lv][NM[lab]]; mp = Am[PAIR]; sl = Am["slopes of the combined loss, the trees first and the rule second"]
                    for mine, theirs in (("all days",) * 2, ("the crash",) * 2, ("all other days", "outside the crash")):
                        x, x9 = mp[mine], e5["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"][theirs]; cmp("points", x[0], x9[0]); cmp("statistics", x[1], x9[1]); cmp("statistics", x[2], x9[2])
                        for mk, tk in ((S0K, "slope of the loss at w = 0"), (S1K, "slope of the loss at w = 1")): x, x9 = sl[mk][mine], e5["A. combination"][tk][theirs]; cmp("points", x[0], x9[0]); cmp("statistics", x[2], x9[1])
        said = "largest differences: gains %.3f, breach rates %.3f, points %.4f, statistics %.3f, shares %.2f" % tuple(dv[k] for k in ("gains", "breach", "points", "statistics", "shares")); OUT["final check"] = {"numbers compared with r169's result file, with r169_by_year's and with r175's": dv["n"], "r169_by_year's file compared": bool(JB), "r175's result file compared": bool(J5), "largest absolute differences": {k: R(dv[k], 4) for k in TOL}, "tolerances": TOL}
        assert dv["n"] > 100 and all(dv[k] < TOL[k] for k in TOL), "the committed figures for the pair of A are not reproduced (%s). The forecasts and the tables are stored under data/; nothing is written under results/." % said
        lg("r169's result file%s%s reproduced on %d numbers (%s)" % (", r169_by_year's" if JB else "", " and r175's" if J5 else "", dv["n"], said))
        if CHECK_AFT:   # recorded and not asserted: three bins of G(b) by the log scale are bins of r175_after_the_run's table by the level of the scale (the same rows up to the precision of the edges)
            JA = json.load(open(CHECK_AFT)); da = dict(points=0.0, statistics=0.0, breach=0.0, shares=0.0, multipliers=0.0, n=0); TB = TB75
            def cma(what, x, x9): da["n"] += 1; da[what] = max(da[what], abs(x - x9) if x is not None and x9 is not None else (0.0 if x is x9 else float("inf")))
            for a in AL:
                for lab in ("L", "g"):
                    mine = OUT["level %g%%" % (100 * a)][GKEY][NM[lab]][GBK][IN5[0]]["bins"]; theirs = JA["level %g%%" % (100 * a)][NM[lab]][TB]
                    for b in ("10th to 50th", "50th to 90th", "90th to 99th"):
                        m_, t_ = mine[b], theirs[b]; mp = m_["trees less the rule: points and two statistics"]; cma("shares", m_["share of scored rows, pct"], t_["share of scored rows, pct"]); cma("shares", m_["share of crash rows, pct"], t_["share of crash rows, pct"]); cma("points", mp["the crash"][0], t_["in the crash, points"])
                        for x, x9 in ((mp["all days"], t_["trees less the rule, points and two statistics: all years"]), (mp["all other days"], t_["outside the crash, points and two statistics"])): cma("points", x[0], x9[0]); cma("statistics", x[1], x9[1]); cma("statistics", x[2], x9[2])
                        for i_, k in enumerate(("the trees", "the rule")):
                            cma("multipliers", m_["mean log multiplier"][k], t_["mean log multiplier: the trees, the rule"][i_])
                            for j_ in (0, 1): cma("breach", m_["breach rate of %s, pct: all other days, the crash" % k][j_], (t_["breach rate, pct, the trees and the rule: outside the crash; in the crash"][j_] or [None, None])[i_])
            OUT["final check"]["G(b) by the log scale against r175_after_the_run's table by the level of the scale, the three bins they share on scales L and g (recorded, not asserted): numbers compared, largest absolute differences"] = [da["n"], {k: (R(v, 4) if math.isfinite(v) else "null on one side only") for k, v in da.items() if k != "n"}]
            lg("G(b) by the log scale against r175_after_the_run's table, %d numbers on the three bins they share: largest differences %s" % (da["n"], ", ".join("%s %.4f" % (k, v) for k, v in da.items() if k != "n")))
            # G(d) is r175_after_the_run's table made again. On scale L it must be that table (asserted on a full run); on GARCH-t's scale the differences are recorded.
            TOLD = dict(points=0.0011, statistics=0.011, breach=0.011, shares=0.011, multipliers=0.00011); GD = {}; nn = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else x   # an empty cell is NaN in that file where it holds a mean, and null here
            for lab in ("L", "g"):
                dd_ = dict(points=0.0, statistics=0.0, breach=0.0, shares=0.0, multipliers=0.0); cn = dict(n=0, skipped=0, onesided=0, empty=0)
                def cmd(what, x, x9):   # a statistic that is null here (fewer than MINDAYS days, or a variance estimate that is not positive) is not compared and is counted; any other figure null on one side only is a failure
                    x9 = nn(x9)
                    if x is None and x9 is None: return
                    if x is None and what == "statistics": cn["skipped"] += 1; return
                    if x is None or x9 is None: cn["onesided"] += 1; return
                    cn["n"] += 1; dd_[what] = max(dd_[what], abs(x - x9))
                for a in AL:
                    mine = OUT["level %g%%" % (100 * a)][GKEY][NM[lab]][GDK]["bins"]; theirs = JA["level %g%%" % (100 * a)][NM[lab]][TB75]; assert list(mine) == list(theirs), "the bins of G(d) are not those of r175_after_the_run's table"
                    for b, t_ in theirs.items():
                        m_ = mine[b]
                        if m_ is None: cn["empty"] += 1; cn["onesided"] += t_["share of scored rows, pct"] != 0; continue   # no scored row in the bin here: their share must be zero
                        mp = m_["trees less the rule: points and two statistics"]; pt = lambda c: 0.0 if c is None else c[0]; br9 = t_["breach rate, pct, the trees and the rule: outside the crash; in the crash"]   # a period with no row of the bin is null here and zero points there
                        cmd("shares", m_["share of scored rows, pct"], t_["share of scored rows, pct"]); cmd("shares", m_["share of crash rows, pct"], t_["share of crash rows, pct"]); cmd("points", pt(mp["the crash"]), t_["in the crash, points"])
                        for x, x9 in ((mp["all days"], t_["trees less the rule, points and two statistics: all years"]), (mp["all other days"], t_["outside the crash, points and two statistics"])): cmd("points", pt(x), x9[0]); cmd("statistics", (x or [None] * 3)[1], x9[1]); cmd("statistics", (x or [None] * 3)[2], x9[2])
                        for i_, k in enumerate(("the trees", "the rule")):
                            cmd("multipliers", m_["mean log multiplier"][k], t_["mean log multiplier: the trees, the rule"][i_])
                            for j_ in (0, 1): cmd("breach", m_["breach rate of %s, pct: all other days, the crash" % k][j_], (br9[j_] or [None, None])[i_])
                okd = cn["n"] > 0 and cn["onesided"] == 0 and all(dd_[k] < TOLD[k] for k in TOLD); GD[lab] = (okd, cn["n"], cn["skipped"], dd_)
                OUT["final check"]["G(d) on %s against r175_after_the_run's table by the level of the scale (%s)" % (NM[lab], "asserted on a full run" if lab == "L" else "recorded, not asserted")] = {"numbers compared": cn["n"], "largest absolute differences": {k: R(v, 5) for k, v in dd_.items()}, "tolerances": TOLD, "statistics null here and not compared": cn["skipped"], "other figures null on one side only": cn["onesided"], "bins with no scored row here": cn["empty"], "within the tolerances": okd}
            lg("G(d) against r175_after_the_run's table by the level of the scale: %s" % "; ".join("%s, %d numbers, %d statistics null here and not compared, within the tolerances %s (largest differences %s)" % (NM[l], v[1], v[2], v[0], ", ".join("%s %.5f" % kv for kv in v[3].items())) for l, v in GD.items()))
            assert MAXN or GD["L"][0], "r175_after_the_run's table by the level of the scale is not reproduced by G(d) on the scale of the model with a leverage term. The forecasts and the tables are stored under data/; nothing is written under results/."
    lv = list(walk(OUT)); nnum = sum(v is not None for _, v in lv); bad = [p for p, v in lv if v is not None and not math.isfinite(v)]; empty = [p for p, v in lv if v is None]; okn = not bad; size = dump(OUT)
    if MAXN:
        import statsmodels.api as sm; chk = []
        for a in AL: X, z, _ = POOLS["g"]; lbar = START[("g", a, "lin")][0]; D = R9.design(X, lbar); z = z.astype(float); p = sm.QuantReg(z, D).fit(q=a, max_iter=3000, p_tol=1e-7).params; chk.append(FT[("g", a, "lin", None)][3] / qloss(p, D, z, a, "lin")[0] - 1)
        blk = lambda p: next((k[:2] for k in p if k[:3] in ("A. ", "B. ", "C. ", "D. ", "E. ", "F. ", "G. ", "H. ")), "other"); ecount = {b: sum(blk(p) == b for p in empty) for b in sorted(set(blk(p) for p in empty))}
        lg("code test on %d stocks: every forecast finite %s (%d forecasts at each of %d levels, %d arrays written to memory before any table was made); the result holds %d numbers, all finite %s, and %d empty cells or statistics left null (by block: %s); it serialises to JSON and reads back (%d characters); the kinked rule by normal equations against least squares on the whole design, largest difference in the fit %.1e; the linear quantile regression's loss before 2016 relative to that of statsmodels' routine, less one: %s; no file written" % (N, all(FINITE), len(FINITE) // len(AL), len(AL), NSAVED, nnum, okn, len(empty), ecount, size, max(KR[l][i]["dev"] for l in KR for i in KR[l]), ", ".join("%.1e" % c for c in chk)))
        if bad: lg("not finite: %s" % [" | ".join(p) for p in bad[:20]])
        sys.exit(0 if okn else 1)
    os.makedirs(OUTD, exist_ok=True); dump(OUT, os.path.join(OUTD, "universe.json")); lg("wrote results/paper/diagnostics/r172/universe.json (%d numbers, all finite: %s; %d empty cells)" % (nnum, okn, len(empty)))
    assert okn, "a number of the result is not finite: %s" % [" | ".join(p) for p in bad[:20]]
