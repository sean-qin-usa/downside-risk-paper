# r176: a sample that holds another crisis. The pair of r169 (pooled boosted trees against a log-linear rule with
# one pooled quantile, on the same scale and the same five inputs), with every form and setting fixed, estimated
# and scored on two samples on which it has not been scored: 199 stocks whose scored years hold the crisis of 2008
# to 2009, and the universe split four years earlier, whose scored years are calm. The trees are run in two arms,
# with the library's early stopping as in r169 and without it.
#
# The question. The paper asks what a machine-learning model has learned when it improves a tail-risk forecast, and
# how much of its lead is left once a conventional model has the same information and its known faults are
# repaired. On the 1,830 stocks scored from 2016 to 2024 the answer for this pair has two halves (Sections 89 and
# 90 of the results note, and r175). On the scale of the model with a leverage term at the 2.5% level, pooled
# boosted trees on five summaries of past returns are ahead of a seven-number log-linear rule on the same five
# summaries by 0.41 points of GARCH-t's loss outside February to April 2020 and behind it by 0.39 points inside
# those three months, so that over the nine years the two losses are 0.02 points apart. Equal loss is not
# containment: the rule does not contain the trees (the slope of the loss at the rule's end has a statistic of
# -2.3 over the nine years and of -14.8 outside the crash). The deficit of the trees in the crash is four days of
# March 2020, no cause of it is named, and the difference between the trees and the rule cannot yet be assigned to
# the form or to the target each is fitted to. The second half therefore rests on a single market-wide crash.
# Whether the trees give their ordinary-times lead back whenever the market breaks, or whether March 2020 was an
# accident of one sample, cannot be learned from the sample that raised the question. This script scores the same
# pair on a period that holds a different crisis, and on a second period that holds none, with nothing about
# either forecast chosen on the new samples.
#
# The data that exist, which decide the design. The universe's rows begin in July 2005 (126 trading days after its
# first return), so that before 2008 a stock of the universe has at most two and a half years of rows and about
# ten reaction days, which is too little to estimate a daily clock and an announcement clock per stock and to fit
# pooled trees before the crisis; the file of index members begins in 2004 and is short for the same reason. The
# sample that reaches back far enough is the 200-stock panel of 2000 to 2013 used in Sections 14 and 21 of the
# results note: daily returns from 3 January 2000 to 31 December 2013 and report dates with times from October
# 1999, of which 199 stocks have at least 44 timed reports (the rule of those sections, kept here).
#
# Design A, the primary one: the 199 stocks, estimated on every row before 1 January 2008 and scored on 2008 to
# 2013. The split is one calendar date for all stocks, where Sections 14 and 21 split each stock at its own 60%
# point; one date is needed because the model's common level of announcement variance is passed from firm to firm
# in calendar time, and with stock-specific splits it would carry scored returns of one stock into the estimation
# rows of another. The date is the first day of the year in which the crisis broke, so that the scored period has
# six whole calendar years and the estimation period is as long as the data allow. A stock's rows begin 126
# trading days after its first return with a calendar, as in the universe, and the rows so built are asserted to
# equal the stored table of r102 (returns, dates and reaction days) where that file is present. 186 stocks have
# 1,884 estimation rows (3 July 2000 to 31 December 2007, seven and a half years) and the other 13 have between
# 1,171 and 1,882 (4.6 to 7.5 years); a stock has 18 to 31 reaction days before 2008. There are 371,467 estimation
# rows. The pooled fits stand on those with complete inputs, 369,875 by arithmetic (each stock's first eight rows
# lack an input; the count by scale is in the result), where r169's stood on 4.7 million such rows, and the trees
# with early stopping are fitted to nine tenths of them. 300,382 stock-days on 1,511 days are scored.
# Design B, the secondary one: the stocks of the universe, estimated on every row before 1 January 2012 and scored
# on 2012 to 2015; rows from 2016 on are dropped before anything is computed. It is a check that the lead of the
# trees in ordinary times is not special to 2016 to 2024, on stocks and a sample size nearer to r169's. A stock is
# kept under the rule of r124's split-date check (at least 1,000 rows and 12 reaction days before the split and 250
# rows after it): 1,749 of the 1,830 stocks, with a median of six and a half estimation years (July 2005 to
# December 2011; 89% have at least 1,600 rows and the shortest has 1,017, four years), 2,802,780 estimation rows
# (2,788,788 with complete inputs by the same arithmetic) and 1,756,371 scored rows on 1,006 days. The same rule
# is applied in A and removes no stock there.
#
# The forms and settings are r169's and are taken from its code. Three scales: g, a GARCH(1,1) with Student-t
# innovations per stock (fitted here by the model's own routine with every day treated as ordinary, as in r124's
# split-date check, because r116's fit ends in 2015); m, the model (r157's routine with the leverage term fixed at
# zero, which is the paper's model); L, the model with a leverage term in each stock's daily clock (r157's
# routine). On each scale:
#   own     the scale's own Student-t quantile;
#   P       one pooled quantile: the empirical quantile of the standardised return z over the estimation rows;
#   R       the rule and one pooled quantile: the scale times exp(x'b), with b from one least-squares regression of
#           log|z| (floored at 0.02) on the trees' five inputs written as seven terms (r169's design function),
#           followed by one pooled quantile of z / exp(x'b);
#   T       the trees: r140's pooled boosted trees for the quantile of z on the five inputs (the log scale,
#           yesterday's z, the mean |z| of five days, the standard deviation of z over 21 days, the share of down
#           days in five), depth 3, at most 250 iterations, learning rate 0.06, one fit per level, in two arms that
#           were both fixed before any run:
#           Ts  with the library's default early stopping, which is r169's call unchanged: a random tenth of the
#               estimation rows is held out, the fit is made on the other nine tenths, and it ends when the loss
#               on the held-out tenth has stopped improving over ten iterations;
#           Tf  without early stopping: 250 iterations on every estimation row, the settings otherwise unchanged
#               (block D of r172 defines the same arm for the universe).
# Why two arms. The number of iterations at which a fit with early stopping ends is set by the sample: it comes
# from one random tenth of the estimation rows, and on a small sample it can be a small part of the 250. A fit
# that ends after few iterations at a learning rate of 0.06 is close to the constant it starts from, which is the
# pooled quantile. On such a sample Ts against R is not r169's learner against the rule: the two then differ in
# how far the flexible side was allowed to fit as well as in form, and "the trees are behind" cannot be told from
# "the trees were stopped early". This can happen on B as well as on A. Tf takes the dependence on the sample
# away, at the cost of leaving r169's call. r169 did not store the number of iterations its fits ran. Both arms are
# stored and reported on both samples, with the number of iterations each fit ran and with Tf less Ts. Which arm
# the predictions are about is named with the predictions, below.
# The pair is T against R on the same scale. Both sides use the same scale and the same five inputs, and neither
# has a number per stock beyond the scale they share. They differ in form (a log-linear multiplier with one pooled
# quantile against trees whose quantile may bend and change shape with the inputs); in what is fitted (the rule's
# b is one least-squares regression of log|z| that serves both levels, followed by one pooled quantile per level,
# where the trees are fitted to the quantile loss, one fit per level, and have no single number for the tail); and,
# for Ts, in the rows (nine tenths against all) and in the stopping rule. A difference between T and R is a
# difference between two fitted forecasts. This design does not assign it to the form or to the target.
#
# What is estimated on which rows. "Estimation rows" are a sample's rows before its split date.
#   1. Each stock's GARCH-t (five numbers) and each stock's daily clock in the model and in the model with a
#      leverage term (three passes; five numbers a pass, six with the leverage term, and in the first pass two
#      multiples of the stock's own besides, which makes seven or eight): the Student-t likelihood of the stock's
#      estimation rows; the recursion starts from the variance of the stock's ordinary-day returns in those rows.
#   2. The announcement clock's five numbers and the day-after multiple, one set per sample and scale: the
#      likelihood of the reaction days and of the days after in the estimation rows; a firm's long-run level is
#      the mean of its daily-clock variance over its ordinary estimation rows.
#   3. The rule's seven coefficients, the pooled mean of the log scale and the centring constant: all estimation
#      rows with complete inputs. The two pooled quantiles: the same rows.
#   4. The trees: the same rows. In the arm with early stopping the library holds out a random tenth of them and
#      stops on it; in the arm without, every one of them is fitted.
#   5. The percentile edges of the three tables by bin (by the trees' own log multiplier, by the rule's x'b and by
#      the size of yesterday's standardised return), and the line of the trees' log multiplier on the rule's: the
#      estimation rows, on which the trees' fitted quantile, x'b and yesterday's z are stored for the purpose.
#      (r175 took the edges of its table by the trees' own multiplier from scored rows because r169 had stored the
#      trees' quantile on no others.)
#   6. Which stocks are in a sample: counts of rows and of reports, and no return. The counts do reach into the
#      scored period (see the limits).
# Scored-period returns enter the forecasts only as any one-day forecast uses the past: the variance recursions,
# the announcement clock and its common level, and the five inputs run through the scored period with every
# estimated number held fixed, and a forecast for day t uses returns to day t - 1. Nothing is refitted, and no
# fit, moment, quantile, edge or stopping rule uses a scored row; no weight of a combination is fitted (the
# average has equal weights and the slopes are derivatives at the two ends). Two descriptions are selected on the
# scored loss and are labelled so in the result: the five days worst for the trees and the five days best for
# them, each with the pair computed again without them. Removing the five most negative of some 1,500 daily sums
# raises the pair and its statistic under any distribution with a heavy left tail, which is why the mirror is
# printed beside it.
# The experiment that shows it. On the first 40 stocks of each sample everything in 1 to 4 is estimated twice, once
# on the returns as they are and once with every scored-period return replaced by a draw, with replacement, from
# the estimation-period returns of the same 40 stocks (generator seed 1), so that the second series holds no
# scored-period return at all. The script asserts that each stock's parameters at every pass, the pooled numbers of
# the announcement clock, the rule's coefficients and constants, the pooled quantiles, the number of iterations
# each tree fit ran and, on every estimation row, the scale, the six columns of inputs (the five inputs and z; of
# these, yesterday's z is also stored), x'b and the fitted quantile of the trees in both arms are equal byte for
# byte between the two, and that the scored-period forecasts are not equal, so that the replacement is known to
# have reached them. The edges and the line of 5 are functions of arrays in that list. The experiment runs in the
# code test and in the full run, and a run stops if it fails.
# The code test. R176_MAXN (40 at most; a larger value is refused) takes the first stocks of each sample. A code
# test stores and scores the rows of the experiment's second estimate, in which no scored-period return is left.
# Every table is built and walked on returns that say nothing about either scored period, and the first 40 stocks
# of A, a fifth of that sample, are not scored before the full run. The test prints counts and whether every
# number is finite; it writes to a temporary folder and removes what it wrote (R176_KEEP=1 leaves the stored rows
# and the result there, for a recomputation).
#
# The crisis window, fixed here before any forecast of this script was scored: 1 September 2008 to 30 April 2009,
# 167 trading days and 33,233 of A's scored stock-days (11%). It is a reasoned choice and not the application of a
# rule that existed before. r169_by_year states the dates February to April 2020 and no rule, and it was written
# after r169's results by year had been seen. The window here is made of whole calendar months, from the month in
# which Lehman Brothers failed (15 September 2008) to the month after the index's low (the close of 9 March 2009).
# Between the close of 12 September 2008 and that low the S&P 500 lost 46.0%, and from the close of 15 September
# 43.3%. The two windows are not dated alike. In 2020 the fall is dated from the index's high of 19 February. Here
# it is dated eleven months after the high of 9 October 2007, by when the index had lost 20% (with one day of 2008
# beyond 4% before that September), because a window dated from the high would begin inside the estimation rows.
# The choice was made with the yearly signs that Section 21 found for the rule's ancestor on these stocks already
# known (-1.2% of the loss in 2008 and +0.8% in 2009; see "Known" below). Of the 47 days of 2008 to 2013 on which
# the index moved by more than 4%, 38 are in the window and 6 are in August 2011, which the window leaves out and
# the tables by year and by month show. "Outside the window" in A is not the counterpart of "outside the crash" in
# r169: it holds January to August 2008 (five index moves beyond 3%, and the index 18% below its high at the end of
# August), May 2010 and August 2011. B has no window: its three index moves beyond 3% are all in late August 2015.
#
# The cell the design is about, and the unit. A reports the pair in 108 cells (two arms, three scales, two levels,
# nine cells of days) and B in 60. As in r175 (point i of its addendum) the design is about scale L at the 2.5%
# level; every other scale, level and cell is description. The window holds 11% of A's scored rows and February to
# April 2020 held 2.8% of r169's, so that points of a whole sample's loss are not comparable between the two
# windows. The unit in which the crisis window of A is set beside the crash of 2020 is the pair in percent of
# GARCH-t's loss on the rows of the cell, which the result gives for every cell. The check of the scoring code
# prints the same figure for r169's rows on scale L (all days, February to April 2020, outside them and each
# year); that figure had not been computed when this was written.
#
# What is reported, for each sample, on scales g, m and L, at 2.5% and 1%, and for each arm of the trees. Positive
# means that the first-named forecast has the lower loss. Points are points of that sample's GARCH-t loss over all
# its scored days. A difference of two losses in points carries, in each cell for which it is given, two
# statistics and an interval: the statistic on daily means over the rows of the cell (r124's routine); the
# statistic on daily sums over all scored days, a day with no row of the cell counting as zero, which is the test
# of the points; and the 5th and 95th percentiles of a circular block bootstrap over scored days (blocks of 63
# days, 2,000 draws, seed 0). Each statistic is a mean over its standard error with Bartlett weights on ten lags,
# the sum of products at lag k being divided by the number of its terms, T - k, which is the repository's
# convention and not the textbook's T. A statistic is None where its series has fewer than 30 days or where the
# estimate of the long-run variance is not positive. The draws resample all scored days, so that the interval of a
# year or of the window is an interval for that cell's contribution in points and not for the cell's own mean.
#   Given for all days, the crisis window, outside it and each year: the pair T less R; T less P and R less P; the
#   equal-weight average of the two quantiles less R and less T; the two slopes; Tf less Ts.
#   Given for all days, the window and outside it only: the gains of own, P, R and T over GARCH-t, which mix the
#   scale's information with the form and are not like for like; their breach rates; the tables by bin.
#   Given without a statistic or an interval: the pair in percent of GARCH-t's loss on the rows of the cell; the
#   pair by month; the convexity term; the two terms of each slope; the standard error of the pair.
#   The rule's share of the trees' gain over P (R less P over T less P, from unrounded sums) is None unless the
#   trees' gain in the cell exceeds twice its standard error from daily sums, because a ratio whose denominator is
#   near zero has no meaning. Where it is given it carries the 5th and 95th percentiles over the bootstrap draws
#   in which the denominator is positive, and the share of draws in which it is not.
#   The average less each member is arithmetic of the pair (r175's addendum, point b): row by row the average's
#   lead over R is half the pair plus a convexity term that is never negative. It adds nothing to the pair.
#   The slopes of the loss of w T + (1 - w) R at w = 0 and at w = 1. The slope at w = 0 is the sum of
#   (1{y <= R} - a)(T - R), which is (the breach rate of R less a) times the sum of T - R, plus a covariance; the
#   slope at w = 1 is the same with the breaches of T. Each slope is printed with these two terms, the level term
#   and the covariance term. In a cell where the member at that end is breached far above the level (in February to
#   April 2020 both members were breached on about 7% of days at 2.5%) the level term can decide the sign, and the
#   slope then says which forecast is the wider on average and not that one holds what the other lacks. In the
#   crisis window a slope is read only together with its two terms.
#   The five days worst for the trees and the five days best for them, and the pair without each set with both
#   statistics on the days that remain (description, selected on the scored loss).
#   Three tables of the pair by bin, with the breach rates of T and R and the number of scored rows in every entry:
#   by the trees' own log multiplier (r175's block C), by the rule's x'b, and by the size of yesterday's
#   standardised return, which neither forecast owns.
#   The number of iterations each tree fit ran.
# A check of the scoring code runs first. In a full run r169's stored rows on scale L are put through the same
# routine, and the pair, the average, the slopes, the standard error and the bootstrap interval must equal r175's
# result file, or the run stops before anything is estimated. In a code test the routine is only run, on the first
# stocks of r169's rows, and nothing is compared: the comparison with the stored file is made for the first time
# in the full run.
#
# What the design cannot identify, and its limits.
#   a. A differs from r169's sample in the episode, the decade, the stocks (199 large firms against 1,830), the
#      size of the pooled estimation sample (a twelfth of the stock-days), the length of each stock's estimation
#      sample (seven and a half years and 18 to 31 reaction days against ten and a half years and a median of 42),
#      the source of the report dates (g below), the routine that fits GARCH-t, and the rule by which a stock is
#      in the sample. A difference between the two results cannot be assigned to one of these. B differs from
#      r169's sample in the period, in the stocks (1,749 of the 1,830), in the length of each stock's estimation
#      sample (a median of six and a half years against ten and a half, 2.8 million rows against 4.7 million, a
#      median of 26 reaction days against 42) and in the routine that fits GARCH-t. A's own calm years stand in
#      the table by year, but nothing here separates the crisis from the small sample inside the crisis window.
#   b. With 2008 the pair will have been scored on two crises. Agreement of 2008 with 2020 would not make a law of
#      two regimes, and disagreement would not say which of the two is the exception.
#   c. The cause of any deficit or lead is not identified. A table by bin says on which rows a difference sits and
#      not why it is there, and where it sits is partly selection: rows on which the trees narrow the quantile most
#      are rows on which the trees are narrower than the rule, so that a difference of either sign collects in
#      those bins, and the trees are breached more often there than the rule, whatever the cause (r175's addendum,
#      point f, says the same of x'b). That is why the table is printed along three variables, one that each side
#      owns and one that neither owns. An extreme bin can hold few rows; the count stands beside every entry.
#   d. The earlier decade is not untouched. Sections 14 and 21 scored older forms on these 199 stocks from
#      January 2008: trees with these five inputs and these settings on GARCH-t's scale and on two others, with
#      and without calendar inputs, a network, and a six-number rescaling of GARCH volatility that is an ancestor
#      of the rule. What they found is listed below. New to this panel are the model with its common level, the
#      leverage term, the rule, the pooled quantile, and the trees stacked on the model's scales. B's scored
#      years were estimation years in every earlier run on the universe, so the conventional forms were chosen on
#      likelihoods that include them.
#   e. Survivorship. The panel's stocks were chosen as present through 2000 to 2013 and 196 of the 199 have rows in
#      December 2013, so that no firm that failed in the crisis is in A. The universe's rule is dated at the end
#      of 2015 and asks for 500 returns after it, so that every stock of B outlives its scored period. Both
#      selections use dates and counts and no forecast. Whether they favour a side of the pair is not known: the
#      firms they remove are those with the worst returns of the crisis, and the rows of such firms are where a
#      quantile that is too narrow costs most.
#   f. With 199 stocks a day's cross-section is small and the intervals are wide; at the 1% level a correct
#      forecast is breached on about 3,000 of A's scored stock-days, and an extreme bin of a table would hold
#      about 300 scored rows if the scored period resembled the estimation period.
#   g. The floor of 0.02, the cap of 5 on yesterday's z and the tree settings are r169's and are not varied.
#      Scale g is not r116's fit, and A's report dates are I/B/E/S dates and times (a report at or after 16:00 is
#      placed on the next trading day), without the checks of r167.
#   h. The two arms of the trees differ in two things at once, the stopping rule and the tenth of the rows that is
#      held out, and Tf less Ts does not separate them. The held-out tenth is one random draw (seed 0), and no
#      other draw is tried here. A fit of 250 iterations on a small sample can also turn on the last bit of its
#      inputs: on the first 40 stocks of A, one of the six fits without early stopping, refitted from inputs
#      rebuilt out of the scale as it is stored in single precision, moved a row's standardised quantile by up to
#      0.5, with a loss on the estimation rows 0.1% apart; the other eleven fits, and all twelve with early
#      stopping on the two samples, were reproduced to the sixth decimal. From the same bytes every fit is
#      reproduced exactly, and the tables are computed from the stored quantile.
#
# Known when this was written (2027-01-01).
#   The list below was drawn up on 2026-12-31 and I have read it in full. Added on the day of the predictions:
#   Section 90 and the file written after r175's run (after_the_run.json) are known to me in full; none of r172,
#   r173 and r174 had a result on the universe (r174's run had started and I had read its log to the end of its
#   estimation stock by stock, which holds no score; the predictions of r170, r171 and r174 are committed and r170
#   and r171 were waiting their turn); and of this script's last code test I knew that it ended without error, that
#   the experiment on timing held, that 23 of 24 tree fits were reproduced to the sixth decimal, and the one
#   exception of limit h.
#   From r169, r169_by_year and Section 89: on 2016 to 2024 the pair is 0.39, 0.20 and 0.02 points on g, m and L at
#   2.5% (0.14, 0.01 and -0.13 at 1%); outside February to April 2020 0.81, 0.51 and 0.41 (0.79, 0.42, 0.40) and
#   inside it -0.42, -0.30 and -0.39 (-0.66, -0.41, -0.53); the trees are ahead in eight years of nine on every
#   scale; by year on L 0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03, 0.04, 0.05; the rule matches 82%, 86% and 97% of
#   the trees' gain over P in all years and 51% to 56% without 2020; the rule's coefficients (negative on the log
#   scale and on the 21-day standard deviation, positive on the others); breach rates in the crash of 7.69% for
#   the trees and 6.86% for the rule; and, among the limits of that design, that the trees hold out a random tenth
#   of the estimation rows for early stopping where the rule uses all of them.
#   From r175's result file and Section 90, scale L at 2.5%: the pair 0.023 (statistics 0.10 and 0.07), -0.388 in
#   the crash and 0.411 outside it (5.73 and 5.68); the equal-weight average ahead of R by 0.171 and of T by 0.148,
#   0.321 and -0.090 outside the crash. The rule does not contain the trees: the slope at w = 0 is -0.597 (-2.34)
#   in all years and -0.833 (-14.78) outside the crash. In the other direction nothing is established: the slope
#   at w = 1 is 0.719 (1.55) and 0.128 (1.27). Equal loss is not containment. A standard error of 0.34 points and a
#   bootstrap interval of -0.75 to 0.49 (0.30 to 0.51 outside the crash). The deficit of the trees in the crash is
#   four days of March 2020 (9, 12, 16 and 18 March, -0.383 of the -0.388 points). No cause of that deficit is
#   named: the reading that the trees lose because they do not extrapolate was withdrawn. The difference between
#   the trees and the rule cannot yet be assigned to the form or to the target (the trees are fitted to the
#   quantile loss and the rule to the mean of log|z|). In the table by the trees' own log multiplier, the trees'
#   lead outside the crash and their deficit inside it both sit in the bins where the trees narrow the quantile
#   most, where the trees are breached far more often than the rule; that table is selected on the trees' own
#   adjustment.
#   Of early stopping: r169 stored no count of iterations. The header of r172 records two things from checks on
#   300 stocks of the universe that no tracked script reproduces: ten fits with early stopping used 92 to 202 of
#   the 250 iterations (median 143), and without early stopping the trees' gain was lower by 0.01 to 0.11 points
#   in the three cells tried.
#   From Sections 14 and 21 on the 199 stocks, with each stock split at its 60% point (scored from 25 January
#   2008): GARCH-t is breached on 18.4% and 12.6% of reaction days; a calendar with two multiples gains 5.1% and
#   7.9% and the firm's announcement variance adds 0.28 and 0.46 points; trees on the five inputs without the
#   calendar gain 0.58% and 0.79% over GARCH-t (0.52% and 1.40% on a robust scale; a network 1.94% and 3.19%) and
#   are breached on 2.9% to 3.0% of days at 2.5%; the six-number rescaling takes 0.14 and 0.17 points away, and its
#   contribution by year is -1.2% of the loss in 2008, +0.8% in 2009, -0.5%, -0.8%, +0.5% and +0.7% in 2010 to
#   2013; the best flexible model's margin over the classical model without the rescaling is positive in two of
#   the six years (2009 and 2013); the pooled fits there end near 2006.
#   From r124 on the universe: with a split at the end of 2012 the model gains 8.20% and 12.92% over GARCH-t on
#   2013 to 2024. The years 2012 to 2015 had not been a scored period of this pair. r174 takes 2012 to 2015 as its
#   validation sample and r173 takes 2014 to 2015; neither had a result file on the universe when this paragraph
#   was written.
#   Of the two samples: the counts of stocks, rows, days and reaction days given above, and the index dates and
#   counts of large index moves given under the crisis window. No forecast of this script had been scored on
#   either sample beyond the code tests described next.
#   Of the code tests. In its first version this script scored the true returns of the first 40 stocks of each
#   sample in its code test. That test printed counts of rows and whether every number was finite, and its result
#   file went to a temporary folder. The file was opened once to check its layout, and the places of its empty
#   entries were seen: on the first 40 stocks of A the rule's share of the trees' gain over one pooled quantile was
#   empty in 26 of 54 cells (three scales, two levels, nine cells), which says that the trees with early stopping
#   gained nothing over the pooled quantile there, and among those cells were all days, the crisis window, 2008,
#   2009 and 2013 on scale L at 2.5%; on the first 40 stocks of B it was empty in 2 of 30 cells. In a check of that
#   version the pair on those 40 stocks was also computed in every cell, on the three scales at both levels and
#   for both samples, with its statistics and intervals, together with the number of iterations at which each of
#   the twelve tree fits of that test stopped. That table and those counts are kept outside the repository.
#   I had not read that table or those counts of iterations when the predictions below were written. What I knew of
#   that first test is what this paragraph says of its empty entries.
#   The code test of this version scores no scored-period return (see "The code test"). It was run on 40 stocks,
#   and its result, which stands on replaced returns, was computed again by separate code. From the estimation rows
#   of those 40 stocks the result holds the rule's coefficients, the pooled quantiles, the numbers of the clocks
#   and the number of iterations each tree fit ran. Of these it was read only that each of the twelve fits with
#   early stopping ended before 250 iterations (six on the first 40 stocks of A and six on those of B); no
#   coefficient, quantile or number of iterations was read. Beyond that, counts of rows and of numbers, and the
#   differences between refits given under limit h, nothing of these tests was read.
#
# The arm the predictions are about: Ts, the trees with the library's early stopping, because it is r169's call with
# nothing changed and the design is the same pair on new samples. Tf is predicted beside it, and the reading below
# says what is done when the two arms disagree or when Ts ran too few iterations to be called the learner.
#
# PREDICTIONS, written on 2027-01-01 before the full run and before any forecast of this script had been scored on
# the true returns of either sample beyond what is listed under Known. They are for scale L at the 2.5% level and
# for Ts unless said. Every range is where I expect the figure to fall, and a figure outside its range is a failed
# prediction whatever its sign. The idea behind them: both sides narrow the quantile when the scale is high, which
# pays in ordinary times and costs at the onset of a crisis, when returns keep outrunning a scale that is already
# high; the side that narrows more there loses more. In 2020 that was the trees, fitted on 4.7 million rows that
# held 2008. On A the trees with early stopping are fitted on 370,000 rows, should stop early and stay near the
# pooled quantile, and so should narrow less than the rule.
#  V1 The fits. On A the six fits with early stopping run fewer than 80 of the 250 iterations, and the fit on L at
#      2.5% fewer than 60. On B they run between 50 and 220.
#  V2 The figure 2020 is compared with: the pair of r169 in the crash in percent of GARCH-t's loss on the rows of
#      the crash is between -8% and -2%.
#  V3 A, the crisis window. The pair is between -1.5% and +2.5% of GARCH-t's loss on the rows of the window, and it
#      is above the 2020 figure of V2 (less negative, or positive). Its statistic on daily sums is between -2 and 2.
#      I put the chance that it is positive at three in five. In the window the rule is breached more often than the
#      trees (in 2020 it was the other way, 6.86% against 7.69%), and both are breached on 3.5% to 9% of rows.
#  V4 A, by year. The pair is positive in 2008 and negative in 2009 (three chances in five each): the rule's
#      narrowing costs while the crisis builds and pays once the scale is high and the returns calm down. Over the
#      six years the trees are ahead in two to four.
#  V5 A, outside the window and over all days. Outside the window the pair is between -0.60 and +0.20 points and I
#      expect it negative (two chances in three): a learner that stopped early has little to set against seven
#      numbers. Over all days it is between -0.60 and +0.50 points with a statistic on daily sums between -2 and 2.
#      So I expect A to settle neither half: no lead of the trees in its calm years, and no deficit of the 2020 kind
#      in its crisis.
#  V6 A, against one pooled quantile, all days. The rule is ahead of the pooled quantile by -0.30 to +0.60 points
#      and the trees by -0.20 to +0.40; the trees' gain is within twice its standard error, so that the rule's share
#      is None.
#  V7 A, the other arm. Tf less Ts is negative outside the window (-0.50 to +0.05 points) and negative in the window
#      (three chances in five), and in the window the trees without early stopping are breached more often than the
#      trees with it. The pair in the window has a lower value in Tf than in Ts.
#  V8 B, which has 2.8 million estimation rows that hold 2008 and four calm scored years. The pair over all days is
#      between +0.10 and +0.55 points of B's GARCH-t loss (0.41 points outside the crash in r169 is about 0.45% of
#      the loss there), with a statistic on daily sums above 2 (three chances in four), and the trees are ahead in
#      at least three of the four years. The slope at w = 0 is negative with a statistic on daily sums of -3 or
#      lower; the slope at w = 1 is positive with a statistic under 2. The rule is ahead of the pooled quantile by
#      0.30 to 1.00 points and the trees by 0.50 to 1.40, and the rule's share of the trees' gain is 50% to 90%. Tf
#      less Ts is between -0.15 and +0.05 points.
#  V9 Where the difference sits. In B, in the table by the trees' own log multiplier, the trees' lead is largest in
#      the bins where they narrow the quantile most, as in r175. In A's window the entries of those bins are
#      negative or the bins hold fewer than 300 scored rows.
#
# How the result will be read. The thresholds are fixed here and are not to be moved after the run. The cell is
# scale L at 2.5%; the 1% level and the other scales are description, and a verdict that holds at one level only is
# stated so. "The statistic" is the one on daily sums.
#  The crisis, on A's window. "Again": the pair is negative with a statistic of -2 or lower in Ts and negative in
#      Tf. Then the trees lost to the rule in a second crisis, on other stocks and in another decade, and the second
#      half of Section 90 no longer rests on March 2020 alone; by limit b that is two episodes and not a law. "Not
#      again": the statistic in Ts is above -2 and the 5th percentile of the bootstrap of the window's contribution,
#      put into percent of the window's GARCH-t loss by the same factor as the figure, is above half the 2020 figure
#      of V2. Then a deficit of even half the size of 2020's is excluded on this sample, and I say that March 2020
#      was not repeated in 2008 on it, which by limit a cannot be assigned to the episode, the stocks or the size of
#      the sample. Anything else: A does not settle it, and I say so in those words.
#  The arms. If the fit on L at 2.5% with early stopping ran fewer than 50 iterations on A, Ts is described as close
#      to the pooled quantile, its verdict on the window is called a verdict on a learner that was stopped early and
#      not on the trees, and the window is read on Tf beside it with the statement that Tf is not r169's call. If
#      the pair in the window has opposite signs in the two arms, I say that the answer depends on how far the trees
#      were allowed to fit and give both, and neither "again" nor "not again" is claimed.
#  Ordinary times, on B over all days. Positive with a statistic of 2 or more: the trees' lead over the rule in
#      ordinary times is not special to 2016 to 2024. A statistic between -2 and 2: the lead is not confirmed on the
#      earlier years, with the shorter estimation sample named. A statistic of -2 or lower: the first half fails on
#      B and the paper says so. A's years outside the window are set beside B and decide nothing by themselves,
#      because of the size of the sample.
#  Containment on B is read as in Section 90: the rule is said not to contain the trees only if the slope at w = 0
#      has a statistic of -2 or lower, and nothing is written from a slope at w = 1 whose statistic is under 2. In
#      A's window a slope is read only with its two terms, as the design says.
#  The tables by bin, the five worst and five best days, the months and the breach rates are description and carry
#      no verdict. The mechanism written above the predictions is a conjecture that V3, V4 and V7 test; if they fail
#      it is reported as failed, and no cause is named in its place.
#
# Usage: GBC_PROJ=<folder that holds holdout_panel_2000_2013.csv> python tools/r176_a_sample_that_holds_another_crisis.py
#        (needs that file, data/panels/earnings_ibes_holdout/, r116rows and r169rows under data/panels/crsp_universe/,
#        results/paper/diagnostics/r175/universe.json, and gcc; data/panels/holdout_r102rows.pkl is compared with
#        the rows if it is there. R176_MAXN=40 R176_WORKERS=2 runs the code test, which writes only to a temporary
#        folder. A full run stops at once while a line of this header is marked as a placeholder. Forecast rows go to
#        data/panels/r176/ before anything is scored, and every table is computed from those files; the result goes
#        to results/paper/diagnostics/r176/two_samples.json.)
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
PANEL_DIR = os.environ.get("GBC_PROJ"); os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, shutil, tempfile, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import r169_what_the_learner_learns as L9   # its feat and design, and the settings of the rule and of the trees
import r175_the_pair_from_the_stored_rows as P5   # its standard error of a sum and its block bootstrap
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r176"); DP = os.path.join(ROOT, "data", "panels"); UD = os.path.join(DP, "crsp_universe"); RD = os.path.join(DP, "r176")
AL = (0.025, 0.01); LABS = ("g", "m", "L"); NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}; MAXN = int(os.environ.get("R176_MAXN", "0")); NW = int(os.environ.get("R176_WORKERS", "14")); KEEP = os.environ.get("R176_KEEP") == "1"
NTREE = 6; NB = 200 if MAXN else 2000; BLK = 63; NPROOF = 40; TESTMAX = 40; MINDAYS = 30; ITMAX = L9.C.HGB["max_iter"]
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) + 0.0; day = lambda s: int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))   # adding zero prints a rounded -0.0 as 0.0
MARK = "PLACEHOLDER FOR THE " + "AUTHOR"
CRISIS, CALM = "the crisis window, September 2008 to April 2009", "outside the crisis window"
DESIGNS = {"A": dict(name="A. the 199-stock panel of 2000 to 2013: estimated before 2008, scored 2008 to 2013", split="2008-01-01", end=None, window=("2008-09-01", "2009-04-30"), years=range(2008, 2014), file="panel_2000_2013"),
           "B": dict(name="B. the universe: estimated before 2012, scored 2012 to 2015", split="2012-01-01", end="2016-01-01", window=None, years=range(2012, 2016), file="universe_2012_2015")}
TS, TF = "Ts. the trees with the library's default early stopping (r169's call)", "Tf. the trees without early stopping (%d iterations on every estimation row)" % ITMAX
ARMS = (("zq", "auto", TS), ("zf", False, TF)); FVS = "Tf less Ts: the trees without early stopping less the trees with it"; SAME = "forecasts that are the same in both arms"
OWN, ONE, RUL = "the scale's own Student-t quantile", "one pooled quantile", "the rule and one pooled quantile"
PAIR, PCT, SEKEY = "the pair: the trees less the rule with one pooled quantile", "the pair in pct of GARCH-t's loss on the rows of the cell", "the pair: standard error from daily sums, points, and the lead detected with 80% power at the 5% level (2.8 standard errors)"
QS = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]; NM8 = ("below the 0.1st percentile", "0.1st to 1st", "1st to 10th", "10th to 50th", "50th to 90th", "90th to 99th", "99th to 99.9th", "above the 99.9th"); NMZ = ("below the 50th percentile",) + NM8[4:]
NMT = (NM8[0] + " (the trees narrow the quantile most)",) + NM8[1:7] + (NM8[7] + " (the trees widen the quantile most)",); NMX = (NM8[0] + " (the rule narrows the quantile most)",) + NM8[1:7] + (NM8[7] + " (the rule widens the quantile most)",)
TABT = "the pair in bins of the trees' own log multiplier (the log of the trees' standardised quantile over the pooled quantile; percentiles over the estimation rows)"
TABX = "the pair in bins of the rule's x'b (percentiles over the estimation rows with complete inputs)"; TABZ = "the pair in bins of the size of yesterday's standardised return on this scale (percentiles over the estimation rows)"
SIGNS = "A less B is the loss of B minus the loss of A, so that positive means that A, the first named, has the lower loss. Points are points of the sample's GARCH-t loss over all its scored days."
STATS = "a figure in points is given as [points, statistic on daily means over the rows of the cell, statistic on daily sums over all scored days, [5th, 95th percentile of the points over the bootstrap draws]]; a statistic is None where its series has fewer than %d days or where the estimate of the long-run variance is not positive, and a cell with no row is None. The interval of a cell is an interval for its contribution in points, from draws of all scored days." % MINDAYS
SLOPES = "d/dw of the loss of w T + (1 - w) R, in points per unit weight, with the same two statistics and interval. At w = 0 the slope is the sum of (1{y <= R} - a)(T - R); it is negative where weight on the trees lowers the rule's loss. At w = 1 it is the sum of (1{y <= T} - a)(T - R); it is positive where weight on the rule lowers the trees' loss. Each slope is also given as two terms: the level term, (the breach rate of the member at that end, less a) times the sum of T - R over the rows of the cell, and the covariance term, which is the rest. Where a member is breached far above the level the level term can decide the sign, and the slope then says which forecast is the wider on average."
SHARE = "share of the trees' gain over one pooled quantile that the rule has: [pct from unrounded sums, [5th, 95th percentile over the bootstrap draws in which the trees' gain is positive], pct of draws in which it is not]; None unless the trees' gain in the cell exceeds twice its standard error from daily sums"

def fit_job(a):   # r169's fit_job with three additions: the arm without early stopping, the quantile read on every row, and the number of iterations run
    key, t, how = a; X, z, Xall = L9.POOLS[key]; kw = L9.C.HGB if how == "auto" else dict(L9.C.HGB, early_stopping=False)   # "auto" is r169's call, word for word
    h = HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **kw).fit(X, z); return key, t, how, h.predict(Xall).astype(np.float32), int(h.n_iter_)
def stat(s):
    """A daily series' mean over its standard error, Bartlett weights on ten lags (r175's arithmetic); None on fewer than MINDAYS days or where the variance estimate is not positive."""
    if len(s) < MINDAYS: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return R(s.mean() / math.sqrt(v / len(s)), 2) if v > 0 else None
def rows_panel():
    """Design A's rows from the returns of the 200-stock panel and its report dates, built as r116 builds the universe's."""
    fn = os.path.join(PANEL_DIR or "", "holdout_panel_2000_2013.csv")
    if not PANEL_DIR or not os.path.exists(fn): sys.exit("the returns of the 200-stock panel (holdout_panel_2000_2013.csv) were not found in the folder named by GBC_PROJ; nothing is put in their place and nothing was estimated")
    rr = pd.read_csv(fn, dtype={"permno": "int32"}); rr["date"] = pd.to_datetime(rr["date"]); rr["ret"] = pd.to_numeric(rr["ret"], errors="coerce") * 100.0; rr = rr.dropna(subset=["ret"]); out = []; names = []
    for k, g in rr.groupby("permno"):
        fa = os.path.join(DP, "earnings_ibes_holdout", "%d.csv" % k)
        if not os.path.exists(fa): continue
        a = pd.read_csv(fa)["announcement"].astype(str); a = a[a.str.len() >= 16]
        if len(a) < 44: continue
        g = g.sort_values("date"); y = g["ret"].values.astype(float); dates = g["date"].values.astype("datetime64[ns]"); n = len(y); d0 = pd.DatetimeIndex(a.str[:10]).values; hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0
        p = np.searchsorted(dates, d0); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == d0[inr]; p = p + ((hr >= 16) & same); p = p[p < n]   # a report at or after 16:00 on a trading day belongs to the next one
        r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0; k0 = int(np.argmax(dates >= d0.min())); i = np.arange(k0 + 126, n)
        out.append((np.full(len(i), len(names)), dates[i].astype("datetime64[D]").astype(np.int32), np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8), y[i])); names.append(int(k))
    nid, dd, typ, y = (np.concatenate([o[j] for o in out]) for j in range(4)); names = np.array(names); f2 = os.path.join(DP, "holdout_r102rows.pkl")
    if os.path.exists(f2):   # the stored table of r102 holds the same stocks and rows; the rows built here must equal it
        B = pd.read_pickle(f2)[["name", "date", "y", "r0"]]; A = pd.DataFrame({"name": names[nid], "date": dd.astype("datetime64[D]").astype("datetime64[ns]"), "y": y, "r0": typ == 0}); B["name"] = B["name"].astype(int); B = B.sort_values(["name", "date"]).reset_index(drop=True); A = A.sort_values(["name", "date"]).reset_index(drop=True)
        assert len(A) == len(B) and np.array_equal(A["name"].values, B["name"].values) and np.array_equal(A["date"].values, B["date"].values) and np.array_equal(A["y"].values, B["y"].values.astype(float)) and np.array_equal(A["r0"].values, B["r0"].values == 1), "the rows built from the returns and the report dates are not r102's stored rows"
        lg("design A: the rows equal r102's stored table (%d rows, %d stocks)" % (len(A), len(names)))
    return names, nid.astype(np.int64), dd, typ, y
def rows_universe():
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); return Z["names"], Z["nid"].astype(np.int64), Z["d"], Z["typ"].astype(np.int8), Z["y"].astype(float)
def select(names, nid, dd, typ, y, des):
    """One calendar split for every stock; r124's rule for which stocks have enough rows on each side of it. No return is used."""
    k = np.ones(len(nid), bool)
    if MAXN: k &= nid < MAXN
    if des["end"]: k &= dd < day(des["end"])
    nid, dd, typ, y = nid[k], dd[k], typ[k], y[k]; te = dd >= day(des["split"]); g = pd.DataFrame({"n": nid, "pre": ~te, "r0": (~te) & (typ == 0), "te": te}).groupby("n").sum(); keep = g.index[(g["pre"] >= 1000) & (g["r0"] >= 12) & (g["te"] >= 250)].values
    m = np.isin(nid, keep); nid2 = pd.factorize(nid[m])[0].astype(np.int64); assert np.all(np.diff(nid2) >= 0); return names[keep], nid2, dd[m], np.ascontiguousarray(typ[m]), te[m], np.ascontiguousarray(y[m]), int(len(g))

def estimate(nid, dd, typ, te, y, nw):
    """Everything that is estimated for one sample, and the rows that follow from it. Returns the rows to store and, for the experiment, every estimated quantity."""
    y = np.ascontiguousarray(y, dtype=float); n = len(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; N = len(cut) - 1; pre = ~te; D = (y, typ, te, nid, cut); Clock, _, _ = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0)
    with Pool(nw) as pool:
        G0 = L7.stage((y, np.full(n, 2, dtype=np.int8), te, nid, cut), np.zeros(n), 1.0, False, None, pool)   # GARCH-t: the model's routine with every day ordinary and no announcement variance
        S0 = L7.routine(D, Clock, False, None, pool); S1 = L7.routine(D, Clock, True, S0["X"], pool)
    SCL = {"g": (G0["mu"], np.sqrt(G0["h"]), G0["nu"]), "m": (S0["mu"], np.sqrt(S0["v"]), S0["nu"]), "L": (S1["mu"], np.sqrt(S1["v"]), S1["nu"])}
    EST = {"GARCH-t: each stock's numbers": np.array(G0["X"])}; INFO = {"median daily clock": {NM["g"]: G0["med"], NM["m"]: S0["med"], NM["L"]: S1["med"]}, "leverage term positive, pct of stocks": S1["pos"]}
    for lab, S_ in (("m", S0), ("L", S1)):
        for ps in ("A", "C", "S"): EST["%s: each stock's daily clock, pass %s" % (NM[lab], ps)] = np.array(S_["X"][ps])
        EST[NM[lab] + ": the announcement clock's five numbers and the day-after multiple"] = np.array(list(S_["p5"]) + [S_["k5"]]); EST[NM[lab] + ": the same in the firm-only case"] = np.array(list(S_["pD"]) + [S_["kD"]])
        INFO["%s: theta, phi, rho, gamma, lambda, kappa_1" % NM[lab]] = [R(v, 5) for v in list(S_["p5"]) + [S_["k5"]]]
    L9.G.clear(); L9.G.update(S=cut, y=y, SC={k: (v[0], v[1]) for k, v in SCL.items()})
    with Pool(nw) as pool: res = pool.map(L9.feat, range(N), chunksize=4)
    FE = {lab: np.concatenate([o[lab] for o in res]) for lab in LABS}; del res; L9.G.clear(); L9.POOLS.clear()
    ROWS = dict(qP=np.zeros((3, 2)), qR=np.zeros((3, 2)), b=np.zeros((3, 7)), lbar=np.zeros(3), cen=np.zeros(3)); OK = {}
    for j, lab in enumerate(LABS):   # the rule, as in r169: one least-squares regression of log|z| on the five inputs, estimation rows with complete inputs
        F = FE[lab]; X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar = float(X5[ok, 0].astype(float).mean()); Dm = L9.design(np.where(fin[:, None], X5, 0.0), lbar); lz = np.log(np.maximum(np.abs(z), L9.FLOOR))
        b = np.linalg.lstsq(Dm[ok], lz[ok], rcond=None)[0]; f = np.where(fin, Dm @ b, np.nan); c = float(f[ok].mean()); f = np.where(fin, f - c, 0.0); mu_, sc, nu_ = SCL[lab]; OK[lab] = ok
        ROWS["b"][j] = b; ROWS["lbar"][j] = lbar; ROWS["cen"][j] = c; ROWS["mu_" + lab] = mu_[cut[:-1]].astype(float); ROWS["nu_" + lab] = nu_[cut[:-1]].astype(float); ROWS["sc_" + lab] = sc.astype(np.float32); ROWS["xb_" + lab] = f.astype(np.float32); ROWS["ok_" + lab] = fin
        ROWS["z1_" + lab] = np.ascontiguousarray(F[:, 1])   # yesterday's z, the trees' second input, for the table by its size
        for li, a in enumerate(AL): ROWS["qP"][j, li] = float(np.quantile(z[ok], a)); ROWS["qR"][j, li] = float(np.quantile((z / np.exp(f))[ok], a))
        L9.POOLS[lab] = (X5[ok], F[ok, 5], X5)   # the trees are fitted on the estimation rows and their quantile is read on every row
        EST.update({NM[lab] + ": the rule's seven coefficients, the pooled mean of the log scale, the centring constant": np.r_[b, lbar, c], NM[lab] + ": the two pooled quantiles at each level": np.r_[ROWS["qP"][j], ROWS["qR"][j]], NM[lab] + ": mean, degrees of freedom and scale on the estimation rows": np.column_stack([mu_, nu_, sc])[pre], NM[lab] + ": the six columns of inputs on the estimation rows": F[pre], NM[lab] + ": x'b on the estimation rows": f[pre]})
    with Pool(max(1, min(nw, NTREE))) as pool: fitted = pool.map(fit_job, [(lab, a, how) for _, how, _ in ARMS for lab in LABS for a in AL], chunksize=1)
    L9.POOLS.clear(); FT = {(lab, a, how): (q, it) for lab, a, how, q, it in fitted}; ROWS["iters"] = np.array([[[FT[(lab, a, how)][1] for a in AL] for lab in LABS] for _, how, _ in ARMS]); EST["the trees: iterations run by each fit (arm, scale, level)"] = ROWS["iters"]
    for tag, how, arm in ARMS:
        for lab in LABS:
            for li, a in enumerate(AL): q = FT[(lab, a, how)][0]; ROWS["%s_%s_%d" % (tag, lab, li)] = q; EST["%s: %s, fitted quantile on the estimation rows, level %g" % (NM[lab], arm, a)] = q[pre]
    INFO["estimation rows with complete inputs, by scale"] = {NM[lab]: int(OK[lab].sum()) for lab in LABS}; INFO["the rule's coefficients"] = {NM[lab]: {L9.RULE[i]: R(ROWS["b"][j, i], 4) for i in range(7)} for j, lab in enumerate(LABS)}
    INFO["pooled quantiles of z over the estimation rows: plain, after the rule; at 2.5% and at 1%"] = {NM[lab]: [[R(ROWS["qP"][j, li], 4), R(ROWS["qR"][j, li], 4)] for li in range(2)] for j, lab in enumerate(LABS)}
    return ROWS, EST, INFO
def experiment(nid, dd, typ, te, y, base):
    """Scored-period returns are replaced and everything estimated must stay byte for byte the same (the first NPROOF stocks of the sample). Returns its report and the second estimate with its rows, which is what a code test stores and scores."""
    k = min(int(nid.max()) + 1, NPROOF); m = nid < k; a = (nid[m], dd[m], typ[m], te[m]); ys = y[m]; t_ = a[3]; r1, e1, _ = base if base is not None else estimate(*a, ys, NW)
    y2 = ys.copy(); y2[t_] = np.random.default_rng(1).choice(ys[~t_], size=int(t_.sum()))   # draws from the estimation-period returns: no scored-period return is left in y2
    r2, e2, i2 = estimate(*a, y2, NW); assert list(e1) == list(e2) and list(r1) == list(r2)
    diff = [key for key in e1 if e1[key].shape != e2[key].shape or e1[key].dtype != e2[key].dtype or e1[key].tobytes() != e2[key].tobytes()]; fc = [key for key in r1 if key[:3] in ("sc_", "xb_", "z1_", "zq_", "zf_")]; moved = all(not np.array_equal(r1[key][t_], r2[key][t_], equal_nan=True) for key in fc)
    assert not diff, "a scored-period return reached something estimated: %s" % diff[:5]
    assert len(fc) == 21 and moved, "the replaced returns did not reach the scored-period forecasts, so the experiment shows nothing"
    return {"stocks": int(k), "estimation rows": int((~t_).sum()), "scored rows whose returns were replaced": int(t_.sum()), "the replacement": "draws with replacement from the estimation-period returns of the same stocks, generator seed 1", "estimated arrays compared": len(e1), "bytes compared": int(sum(v.nbytes for v in e1.values())),
            "every estimated array equal byte for byte": True, "stored arrays of scored-period forecasts, every one changed": len(fc)}, (a, y2, r2, i2)

class Cells:
    """Scored rows of one sample, their days and cells, and the bootstrap draws; every figure in points is made here."""
    def __init__(s, dayt, win, years):
        s.days = np.unique(dayt); s.nd = len(s.days); s.dpos = np.searchsorted(s.days, dayt); s.n = len(dayt); s.ALL = np.ones(s.n, bool); yr = dayt.astype("datetime64[Y]").astype(int) + 1970; s.mon = dayt.astype("datetime64[M]").astype(int); s.cnt = np.bincount(s.dpos, minlength=s.nd)
        s.WIN = [("all days", s.ALL)] + ([(win[0], win[2]), (win[1], ~win[2])] if win else []); s.CELLS = s.WIN + [(str(k), yr == k) for k in years]; s.CB = P5.counts(s.nd, min(BLK, s.nd), NB, np.random.default_rng(0)).T
    def dsum(s, v, mk): return np.bincount(s.dpos[mk], weights=v[mk], minlength=s.nd)
    def three(s, v, mk, tot):
        if not mk.any(): return None
        x = s.dsum(v, mk) * (100.0 / tot); c = np.bincount(s.dpos[mk], minlength=s.nd); ok = c > 0; dr = x @ s.CB
        return [R(x.sum()), stat(x[ok] / c[ok]), stat(x), [R(np.quantile(dr, 0.05)), R(np.quantile(dr, 0.95))]]
    def per(s, v, tot, cells=None): return {k: s.three(v, mk, tot) for k, mk in (s.CELLS if cells is None else cells)}
    def brc(s, h, r0t): return {**{k: (R(100 * h[mk].mean(), 2) if mk.any() else None) for k, mk in s.WIN}, "reaction days": (R(100 * h[r0t].mean(), 2) if r0t.any() else None)}
def common(X, yt, a, QR, QP, QO, LG, tot, r0t):
    """What does not depend on the arm of the trees: the scale's own quantile, the pooled quantile and the rule."""
    pin = lambda q: M.pin(yt, q, a); LR, LP, LO = pin(QR), pin(QP), pin(QO)
    return {"gain over GARCH-t, pct of its loss, and breach rate, pct": {nm: {"gain": X.per(LG - L_, tot, X.WIN), "breached": X.brc(yt <= q, r0t)} for nm, L_, q in ((OWN, LO, QO), (ONE, LP, QP), (RUL, LR, QR))}, "the rule with one pooled quantile less one pooled quantile": X.per(LP - LR, tot)}
def block(X, yt, a, QT, QR, QP, LG, tot, r0t):
    """The pair on one scale at one level for one arm of the trees: every table that needs the trees' quantile, the rule's, the pooled one and the returns, and nothing else."""
    pin = lambda q: M.pin(yt, q, a); LT, LR, LP = pin(QT), pin(QR), pin(QP); d = LR - LT; LA = pin(0.5 * (QT + QR)); bT, bR = yt <= QT, yt <= QR; wd = QT - QR; s0 = (bR - a) * wd; s1 = (bT - a) * wd; gT = LP - LT; gR = LP - LR; u = 100.0 / tot
    ds = X.dsum(d, X.ALL) * u; dmn = ds / X.cnt; order = np.argsort(ds, kind="stable"); worst, best = order[:5], order[-5:][::-1]; bym = pd.Series(d).groupby(X.mon).sum() * u
    def without(idx): rest = np.ones(X.nd, bool); rest[idx] = False; return [R(ds[rest].sum()), stat(dmn[rest]), stat(ds[rest])]
    def share(mk):   # None unless the denominator exceeds twice its standard error; the interval from the draws in which it is positive
        num, den = X.dsum(gR, mk) * u, X.dsum(gT, mk) * u
        if not mk.any() or den.sum() <= 2.0 * P5.lrse(den): return None
        nb_, db_ = num @ X.CB, den @ X.CB; pos = db_ > 0; rt = 100 * nb_[pos] / db_[pos]; return [R(100 * num.sum() / den.sum(), 1), ([R(np.quantile(rt, 0.05), 1), R(np.quantile(rt, 0.95), 1)] if pos.any() else None), R(100 * (~pos).mean(), 1)]
    def terms(br, s_, mk):   # a slope as (breach rate less a) times the sum of T - R, and the rest
        if not mk.any(): return None
        lev = (br[mk].mean() - a) * wd[mk].sum() * u; return [R(lev), R(s_[mk].sum() * u - lev)]
    e = {"gain over GARCH-t, pct of its loss, and breach rate, pct": {"gain": X.per(LG - LT, tot, X.WIN), "breached": X.brc(bT, r0t)},
         PAIR: X.per(d, tot), PCT: {k: (R(100 * d[mk].sum() / LG[mk].sum()) if mk.any() else None) for k, mk in X.CELLS}, SEKEY: {k: [R(se), R(2.8 * se)] for k, se in ((k, P5.lrse(X.dsum(d, mk) * u)) for k, mk in X.WIN)},
         "the pair by calendar month, points": {str(np.datetime64(int(k), "M")): R(v) for k, v in bym.items()}, "months in which the trees are ahead, of scored months": [int((bym > 0).sum()), int(len(bym))], "days on which the trees are ahead, of scored days": [int((ds > 0).sum()), int(X.nd)],
         "description selected on the scored loss: the five days worst for the trees, date and points": [[str(X.days[i]), R(ds[i])] for i in worst], "the pair with those five days removed: points, statistic on the daily means of the other days, statistic on their daily sums": without(worst),
         "description selected on the scored loss: the five days best for the trees, date and points": [[str(X.days[i]), R(ds[i])] for i in best], "the pair with the five best days removed: points, statistic on the daily means of the other days, statistic on their daily sums": without(best),
         "the trees less one pooled quantile": X.per(gT, tot), SHARE: {k: share(mk) for k, mk in X.CELLS},
         "the equal-weight average of the two quantiles less the rule": X.per(LR - LA, tot), "the equal-weight average less the trees": X.per(LT - LA, tot), "the convexity term (the mean of the two losses less the loss of the average), points": {k: R(100 * (0.5 * (LT + LR) - LA)[mk].sum() / tot) for k, mk in X.CELLS},
         "slope of the loss at w = 0": X.per(s0, tot), "slope of the loss at w = 0: the level term and the covariance term, points": {k: terms(bR, s0, mk) for k, mk in X.CELLS}, "slope of the loss at w = 1": X.per(s1, tot), "slope of the loss at w = 1: the level term and the covariance term, points": {k: terms(bT, s1, mk) for k, mk in X.CELLS}}
    return e, d, bT, bR
def bins(X, var, valid, edges, names, d, bT, bR, tot, ltt, lrt, gap, negt, wt):
    """One table: the scored rows by the place of var among edges taken from the estimation rows, with the number of rows in every entry."""
    bn = np.searchsorted(edges, np.where(valid, var, 0.0)); tab = {}
    for b_, nm in enumerate(names):
        mk = (bn == b_) & valid; mn = mk & negt
        if not mk.any(): tab[nm] = None; continue
        tab[nm] = {"share of scored rows, pct": R(100 * mk.mean(), 2), "scored rows": {k: int((mk & c).sum()) for k, c in X.WIN}, "mean log multiplier: the trees, the rule": [(R(ltt[mn].mean(), 4) if mn.any() else None), R(lrt[mk].mean(), 4)], "the trees' mean distance from their own line continued": (R(gap[mn].mean(), 4) if mn.any() else None),
                   "the trees less the rule": {k: X.three(d, mk & c, tot) for k, c in X.WIN}, "breached, pct: the trees, the rule": {k: ([R(100 * bT[mk & c].mean(), 2), R(100 * bR[mk & c].mean(), 2)] if (mk & c).any() else None) for k, c in X.WIN}}
        if wt is not None: tab[nm]["share of the crisis window's rows, pct"] = R(100 * (mk & wt).sum() / max(int(wt.sum()), 1), 2)
    return tab

def anchor(ref=None):
    """The scoring routine on r169's stored rows (the universe, 2016 to 2024, scale L), against r175's result file (or against ref, r175's own routine run on the stocks of a code test)."""
    bind = ref is not None or not MAXN; need = [os.path.join(UD, "r116rows.npz"), os.path.join(UD, "r169rows.npz"), os.path.join(ROOT, "results", "paper", "diagnostics", "r175", "universe.json")]; miss = [os.path.relpath(f, ROOT) for f in need if not os.path.exists(f)]
    if miss and not MAXN: sys.exit("the check of the scoring code needs %s; nothing was estimated" % miss)
    if miss: return {"run": False, "missing": miss}
    Z = np.load(need[0], allow_pickle=True); S = np.load(need[1]); REF = ref if ref is not None else json.load(open(need[2])); nid, dd, te = Z["nid"], Z["d"].astype("datetime64[D]"), Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); keep = (nid < MAXN) if MAXN else np.ones(len(y), bool); m = te & keep; kt = keep[te]
    muL, scL, nuL, f_ = S["muL"].astype(float), np.sqrt(S["vL"].astype(float)), S["nuL"].astype(float), S["rule_L"].astype(float); z_ = (y - muL) / scL; okp = (~te) & (f_ != 0.0) & np.isfinite(z_); dt = dd[m]; yt = y[m]; cr = (dt >= np.datetime64("2020-02-01")) & (dt <= np.datetime64("2020-04-30"))
    X = Cells(dt, ("the crash", "outside the crash", cr), range(2016, 2025)); CH = []; r0t = Z["typ"][m] == 0; INPCT = {}
    def chk(what, got, want, tol): CH.append({"check": what, "found": got, "wanted": want, "passes": bool(got is not None and abs(got - want) <= tol)})
    for li, a in enumerate(AL):
        qP = float(np.quantile(z_[okp], a)); qR = float(np.quantile((z_ / np.exp(f_))[okp], a)); LG = M.pin(yt, mu[m] + sig[m] * M.tq(a, nu[m]), a); tot = LG.sum(); mt, st = muL[m], scL[m]
        e, d, _, _ = block(X, yt, a, S["q_L_%d" % li].astype(float)[kt], mt + st * np.exp(f_[m]) * qR, mt + st * qP, LG, tot, r0t); INPCT["level %g%%" % (100 * a)] = e[PCT]
        if not bind: continue   # r175's file is the universe's; on the stocks of a code test the routine is only run
        ref = REF["level %g%%" % (100 * a)][NM["L"]]; A_ = ref["A. combination"]; lv = "%g%%" % (100 * a); bw = A_["bootstrap, by block length in days"]["63"]["E. the pair, points, 5th and 95th percentile: all days, outside the crash"]
        se = A_["E. standard error of the pair from daily sums, points, and the lead detected with 80% power at the 5% level (2.8 standard errors): all days; outside the crash"]; mine = e[SEKEY]
        for c in ("all days", "the crash", "outside the crash"):
            for key, k5, idx in ((PAIR, ref["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"][c], (0, 1, 2)), ("the equal-weight average of the two quantiles less the rule", A_["equal weight ahead of R"][c], (0, 1, 2)), ("the equal-weight average less the trees", A_["equal weight ahead of T"][c], (0, 1, 2)), ("slope of the loss at w = 0", A_["slope of the loss at w = 0"][c], (0, 2)), ("slope of the loss at w = 1", A_["slope of the loss at w = 1"][c], (0, 2))):
                for j, i in enumerate(idx): chk("%s, %s, %s, entry %d" % (lv, key, c, i), e[key][c][i], k5[j], 0.0011 if i == 0 else 0.011)
            chk("%s, the convexity term, %s" % (lv, c), e["the convexity term (the mean of the two losses less the loss of the average), points"][c], A_["G, the convexity term (mean of the two losses less the loss of the average), points"][c], 0.0011)
        for yk, v in A_["equal weight ahead of R"]["by year, points"].items(): chk("%s, the equal-weight average less the rule, %s" % (lv, yk), e["the equal-weight average of the two quantiles less the rule"][yk][0], v, 0.0011)
        for j, c in enumerate(("all days", "outside the crash")):
            for i in (0, 1): chk("%s, the pair, bootstrap percentile %d, %s" % (lv, i, c), e[PAIR][c][3][i], bw[j][i], 0.0011); chk("%s, the pair, standard error entry %d, %s" % (lv, i, c), mine[c][i], se[j][i], 0.0011)
    bad = [c["check"] for c in CH if not c["passes"]]
    if bad: sys.exit("the scoring routine does not reproduce r175's result file on r169's stored rows (%d of %d comparisons fail, the first: %s); nothing was estimated" % (len(bad), len(CH), bad[0]))
    return {"run": True, "binding": bind, "stock-days scored": int(m.sum()), "comparisons with r175's result file": len(CH), "of them failed": 0, "share of these scored rows in February to April 2020, pct": R(100 * cr.mean(), 2),
            "r169's pair on scale L in pct of GARCH-t's loss on the rows of the cell (the unit in which the crisis window of A is set beside the crash of 2020)": INPCT}

def score(path, des):
    """Every table of one sample, from its stored rows and nothing else."""
    S = np.load(path); nid = S["nid"].astype(np.int64); te = S["te"]; y = S["y"].astype(float); typ = S["typ"]; dd = S["d"].astype("datetime64[D]"); pre = ~te; m = te; yt, dt, nidt = y[m], dd[m], nid[m]; r0t = typ[m] == 0; w = des["window"]; IT = S["iters"]
    wt = (dt >= np.datetime64(w[0])) & (dt <= np.datetime64(w[1])) if w else None; X = Cells(dt, (CRISIS, CALM, wt) if w else None, des["years"]); N = int(nid.max()) + 1; ne = np.bincount(nid[pre], minlength=N); r0e = np.bincount(nid[pre & (typ == 0)], minlength=N); last = pd.Series(dd).groupby(nid).max().values
    o = {"stocks": N, "estimation rows": int(pre.sum()), "scored rows": int(m.sum()), "scored days": int(X.nd), "first and last scored day": [str(X.days[0]), str(X.days[-1])], "estimation rows per stock: smallest, median, largest; the same in years of 252 days": [[int(ne.min()), R(np.median(ne), 0), int(ne.max())], [R(ne.min() / 252, 2), R(np.median(ne) / 252, 2), R(ne.max() / 252, 2)]],
         "reaction days per stock in the estimation rows: smallest, median, largest": [int(r0e.min()), R(np.median(r0e), 0), int(r0e.max())], "share of scored rows that are reaction days, pct": R(100 * r0t.mean(), 2), "stocks whose rows end before the last scored month": int((last.astype("datetime64[M]") < X.days[-1].astype("datetime64[M]")).sum()),
         "scored rows where an input is missing (the rule is switched off there), by scale": {NM[lab]: int((m & ~S["ok_" + lab]).sum()) for lab in LABS},
         "the trees: iterations each fit ran, of %d, at 2.5%% and at 1%%" % ITMAX: {arm: {NM[lab]: [int(IT[ai, j, li]) for li in range(2)] for j, lab in enumerate(LABS)} for ai, (_, _, arm) in enumerate(ARMS)}}
    if w: o["the crisis window: first day, last day, scored days, scored rows, share of scored rows in pct"] = [w[0], w[1], int(len(np.unique(dt[wt]))), int(wt.sum()), R(100 * wt.mean(), 2)]
    for li, a in enumerate(AL):
        tqs = {lab: M.tq(a, S["nu_" + lab]) for lab in LABS}; LG = M.pin(yt, S["mu_g"][nidt] + S["sc_g"][m].astype(float) * tqs["g"][nidt], a); tot = float(LG.sum()); ol = {"GARCH-t's loss over all scored days (the unit of every figure in points is a hundredth of it)": R(tot, 1)}
        for j, lab in enumerate(LABS):
            mt = S["mu_" + lab][nidt]; st = S["sc_" + lab].astype(float)[m]; f = S["xb_" + lab].astype(float); qP, qR = float(S["qP"][j, li]), float(S["qR"][j, li]); ok = S["ok_" + lab]; QR_, QP_ = mt + st * np.exp(f[m]) * qR, mt + st * qP
            es = {SAME: common(X, yt, a, QR_, QP_, mt + st * tqs[lab][nidt], LG, tot, r0t)}; lr = f + math.log(qR / qP); th = np.quantile(f[pre & ok], [0.1, 0.9]); az = np.abs(S["z1_" + lab].astype(float)); zok = np.isfinite(az); D = {}
            for tag, _, arm in ARMS:   # the tables by bin take their edges, and the trees' own line, from the estimation rows
                zq = S["%s_%s_%d" % (tag, lab, li)].astype(float); e, d, bT, bR = block(X, yt, a, mt + st * zq[m], QR_, QP_, LG, tot, r0t); D[tag] = d
                neg = zq < 0; lt = np.full(len(y), np.nan); lt[neg] = np.log(zq[neg] / qP); est = pre & ok & neg; mid = est & (f >= th[0]) & (f <= th[1]); sl, ic = np.polyfit(lr[mid], lt[mid], 1); gap = lt - (ic + sl * lr); rest = (d, bT, bR, tot, lt[m], lr[m], gap[m], neg[m], wt)
                e[TABT] = bins(X, lt[m], neg[m], np.quantile(lt[est], QS), NMT, *rest); e[TABX] = bins(X, f[m], ok[m], np.quantile(f[pre & ok], QS), NMX, *rest); e[TABZ] = bins(X, az[m], zok[m], np.quantile(az[pre & zok], QS[3:]), NMZ, *rest)
                e["the trees' own line: slope of their log multiplier on the rule's, estimation rows between the 10th and 90th percentile of x'b"] = R(sl, 3); e["scored rows where the trees' quantile is not below the mean (left out of the log multipliers)"] = int((~neg[m]).sum()); es[arm] = e
            es[FVS] = X.per(D["zf"] - D["zq"], tot); ol[NM[lab]] = es
        o["level %g%%" % (100 * a)] = ol
    return o
def walk(o, c=None):
    """Counts the numbers of a result, those that are not finite, and the entries that are None."""
    c = [0, 0, 0] if c is None else c
    if isinstance(o, dict): [walk(v, c) for v in o.values()]
    elif isinstance(o, (list, tuple)): [walk(v, c) for v in o]
    elif o is None: c[2] += 1
    elif isinstance(o, (bool, str)): pass
    else: c[0] += 1; c[1] += 0 if np.isfinite(o) else 1
    return c

if __name__ == "__main__":
    if MAXN < 0 or MAXN > TESTMAX: sys.exit("R176_MAXN is %d: a code test takes at most the first %d stocks of each sample, and a full run takes no R176_MAXN; nothing was estimated" % (MAXN, TESTMAX))
    HEAD = open(os.path.abspath(__file__)).read().split("\nimport os", 1)[0].split("\n"); marks = [i + 1 for i, l in enumerate(HEAD) if MARK in l]
    if not MAXN and marks: sys.exit("the header still holds %d lines marked '%s' (lines %s): the author completes them first, and then a full run starts (R176_MAXN=40 R176_WORKERS=2 runs the code test); nothing was estimated" % (len(marks), MARK, ", ".join(str(i) for i in marks)))
    if not PANEL_DIR or not os.path.exists(os.path.join(PANEL_DIR, "holdout_panel_2000_2013.csv")): sys.exit("the returns of the 200-stock panel (holdout_panel_2000_2013.csv) were not found in the folder named by GBC_PROJ; nothing is put in their place and nothing was estimated")
    ALIB = C7._lib(); TD = tempfile.mkdtemp(prefix="r176_test_") if MAXN else None
    if not MAXN: os.makedirs(RD, exist_ok=True)
    OUT = {"what this is": "the pair of r169 (the trees against the rule with one pooled quantile, on scales g, m and L), every form and setting fixed, the trees in two arms (with the library's early stopping, as in r169, and without it), estimated on a sample's rows before its split date and scored after it, on two samples", "predictions_written_before_run": "see the script header",
           "signs": SIGNS, "statistics": STATS, "bootstrap": "circular blocks of %d scored days, %d draws, seed 0" % (BLK, NB), "slopes, how to read": SLOPES, "tree settings": L9.C.HGB, "inputs": L9.C.ZX, "the rule's terms": L9.RULE, "floor on |z| in the rule, cap on yesterday's z": [L9.FLOOR, L9.CAP], "workers": NW}
    if MAXN: OUT["a code test"] = "the first %d stocks of each sample; the rows scored below are those of the experiment's second estimate, in which every scored-period return is replaced by a draw from the estimation-period returns, so that no figure below says anything about either scored period" % MAXN
    OUT["check of the scoring code on r169's stored rows"] = anchor(); lg("the scoring routine was run on r169's stored rows: %s" % json.dumps({k: v for k, v in OUT["check of the scoring code on r169's stored rows"].items() if not isinstance(v, dict)}))
    for key, des in DESIGNS.items():
        names, nid, dd, typ, te, y, n0 = select(*(rows_panel() if key == "A" else rows_universe()), des); N = int(nid.max()) + 1; lg("design %s: %d stocks of %d kept, %d estimation rows, %d rows to score" % (key, N, n0, int((~te).sum()), int(te.sum())))
        base = estimate(nid, dd, typ, te, y, NW); lg("design %s: every form estimated on the estimation rows" % key)
        prf, (a2, y2, r2, i2) = experiment(nid, dd, typ, te, y, base if N <= NPROOF else None); lg("design %s: scored-period returns replaced on %d stocks, %d estimated arrays (%d bytes) equal byte for byte, scored forecasts changed" % (key, prf["stocks"], prf["estimated arrays compared"], prf["bytes compared"]))
        if MAXN: assert N <= NPROOF and len(y2) == len(y); (nid, dd, typ, te), y, rows, info = a2, y2, r2, i2   # a code test stores and scores the rows that hold no scored-period return
        else: rows, info = base[0], base[2]
        del base, a2, y2, r2, i2
        path = os.path.join(TD if MAXN else RD, ("test_" if MAXN else "rows_") + des["file"] + ".npz"); np.savez_compressed(path, names=names, nid=nid.astype(np.int32), d=dd.astype(np.int32), typ=typ, te=te, y=y, **rows); del rows   # licensed returns behind the rows: they stay in data/
        lg("design %s: forecast rows stored in %s; scoring starts from that file" % (key, "the test's temporary folder" if MAXN else os.path.relpath(path, ROOT)))
        o = score(path, des); o["stocks before the rule on rows"] = n0; o["estimates, all from estimation rows"] = info; o["the experiment: scored-period returns replaced"] = prf; OUT[des["name"]] = o
    cnt = walk(OUT); OUT["numbers in this file, of them not finite, entries that are None"] = list(cnt); OUT["seconds"] = R(time.time() - t0, 0); txt = json.dumps(OUT, indent=1)
    if MAXN:
        open(os.path.join(TD, "test.json"), "w").write(txt); kept = KEEP or cnt[1] > 0
        if not kept: shutil.rmtree(TD)
        assert cnt[1] == 0, "%d numbers of the test's result are not finite; the result and the rows are left in %s" % (cnt[1], TD)
        lg("code test on %d stocks per sample, scored on replaced returns: the result holds %d numbers, every one finite, and %d entries that are None; %s; no estimate and no score is printed" % (MAXN, cnt[0], cnt[2], ("the rows and the result are left in %s" % TD) if kept else "the rows and the result were written to a temporary folder and removed")); sys.exit(0)
    os.makedirs(OUTD, exist_ok=True); open(os.path.join(OUTD, "two_samples.json"), "w").write(txt)
    assert cnt[1] == 0, "%d numbers of the result are not finite; the result file was written and holds them" % cnt[1]
    lg("wrote results/paper/diagnostics/r176/two_samples.json (%d numbers, every one finite; %d entries that are None) from the stored rows in data/panels/r176/" % (cnt[0], cnt[2]))
