# r177: both sides refitted each year. Does the trees' lead over the rule in ordinary times, or their deficit in a
# market-wide shock, depend on every fit having been frozen at the end of 2015?
#
# The question. The paper asks what a machine-learning model has learned when it improves a tail forecast, and how
# much of its lead survives once a conventional model has the same information and its structural faults are
# repaired. Its answer rests on one pair (r169, Section 89 of the results note; r175, Section 90): on a given
# scale, pooled boosted trees on five inputs against "the rule with one pooled quantile", a log-linear form of
# seven numbers on the same five inputs. In r169 both members of the pair, and the per-stock scales under them,
# are estimated once on the rows before 2016 and held fixed for the nine scored years. Two things make that freeze
# a possible source of the result and not only a convention. A learner fitted again at the end of 2020 would have
# had the market-wide shock of February to April 2020 among its estimation rows, and 2020 is the only one of the
# nine years in which the trees are behind the rule, with four days of March 2020 carrying that deficit. And for
# realised volatility a published comparison of learners with a conventional model (Chassot and Audrino, 2026,
# read for this script in its first public version and not in print) sets a linear model that is estimated again
# every day on a rolling window against learners that are fitted once and never again, finds that the learners do
# not beat it, and maps the linear model's error against the window and the frequency of re-estimation. Its two
# sides are not refitted alike; what becomes of a pair whose two sides are refitted alike is measured here.
# Section 65 checked the freeze for the model alone (r147), and it has not been checked for a learner or for the
# rule. This script fits both sides again at the end of each year from 2015 to 2023 and scores the following
# year, so that the pair is reported under the fixed fit and under each refitting scheme side by side.
#
# What is fitted again, and on which rows. The universe (1,830 stocks, 8,415,104 stock-days from July 2005 to
# 2024, of which 3,701,370 are scored), the three scales (g: GARCH-t; m: the model; L: the model with a leverage
# term), the five inputs, the rule's seven terms, the floor of 0.02 on |z|, the trees' settings and their early
# stopping are r169's and are not changed. On every scale an arm gives, for each scored row and at 2.5% and 1%,
# three forecasts, each the stock's mean plus a multiple of the scale: P, the scale times one pooled quantile of
# the standardised return z; R, the scale times exp(x'b) times one pooled quantile of z / exp(x'b), which is the
# rule with one pooled quantile; and T, the scale times the trees' quantile of z. The multiple is negative for P
# and for R. The trees' quantile of z is not constrained to be negative, and the scored rows on which it is not
# are counted in the result. The pooled forms of an arm are, for a scored year Y: the pooled mean of the log scale
# that centres the rule's second term, the seven least-squares numbers b, the mean of x'b that is taken out of it,
# the two pooled quantiles at each level, and one fit of the trees at each level, whose early stopping holds out a
# random tenth of the same rows. The arms differ in the rows these are computed from.
#   fixed          r169's design again: the stored scales and the rows before 2016, for all nine scored years. It
#                  is fitted here by the functions that fit every other arm, and a full run stops unless it
#                  reproduces r169: the rule's x'b within 1e-4 on every scale, the trees' quantile within 1e-5 of
#                  the scale on g and on m, and the pair of r169's result file within 0.002 points and 0.02 in the
#                  statistic on every scale. On L the trees are not r169's bit for bit. r169 fitted them to the
#                  scale in double precision, as it came from the filter, and this script reads the scale as r169
#                  stored it, in single precision, so that a few rows fall on the other side of a bin edge. The
#                  size of that is in "Known" below and in the result file.
#   expanding      the stored scales (per-stock numbers estimated before 2016, as in r169); the pooled forms for
#                  year Y from every row dated before 1 January of Y. For 2016 this is the fixed arm.
#   rolling        the stored scales; the pooled forms for year Y from the rows of the ten calendar years before Y.
# Those three are the default run. Two more arms are a second mode, which is run only on request
# (R177_YEARLY_SCALES=1), fits the three arms above as well, and writes rows and a result file of its own, so that
# the result of the default run is not replaced.
#   yearly scales  the per-stock numbers of all three scales estimated again at the end of each year on every row
#                  before Y (GARCH-t by r122's routine with no scheduled days, as r147 did it; the model and the
#                  model with a leverage term by r157's routine, which is the paper's passes and includes the
#                  pooled numbers of the announcement clock), z and the five inputs rebuilt on those scales over
#                  the whole history, and the pooled forms for year Y fitted on the rows before Y. This is r169's
#                  whole design moved forward one year at a time.
#   fixed, scales estimated again   the first of those nine estimations (rows before 2016) held for all nine
#                  years: the fixed arm that the yearly scales are set against, made by the same routines.
# Why two options and which is primary. The arms on the stored scales are the primary ones: between "fixed" and
# "expanding" or "rolling" the scale under both sides is the same array, so that the comparison isolates the
# fitting scheme of the pooled forms, which is where the learner sits. Their cost is that after 2015 the pooled
# forms are fitted to standardised returns that are out of sample for the per-stock numbers, where in r169 they
# were in sample. The arm with yearly scales removes that mismatch and is the forecaster who refits everything, at
# the price that its scale, its inputs and its pooled forms all change at once; the scale's own Student-t quantile
# is therefore scored under yearly estimation as well, so that the part that belongs to the scale can be seen in
# the loss. The yearly scales cost about nine minutes a year on 14 workers (r169 took 474 seconds for the two runs
# of r157's routine, of three passes each, on a busy machine), one and a half to three hours in all, and that is
# why they are a mode of their own and not part of the default run. The arm uses the expanding window only: a
# rolling ten-year window for the per-stock numbers is not done, because r122's and r157's routines take an
# estimation period that starts at a stock's first row, and a second set of nine yearly estimations would add
# about an hour and a half.
# Why the yearly scales have a fixed arm of their own. For the model and the model with a leverage term the
# estimation on the rows before 2016 is the stored scale estimated a second time, and a full run stops unless it
# reproduces the stored one (the model within 1% of the variance on 99% of scored rows, which is what r157
# required of the same routine; the model with a leverage term within 0.1% on 99.9%). GARCH-t cannot be
# reproduced from the stored rows: r116 fitted it with another package on each stock's whole history, of which
# the stored rows leave out the first half-year or more, and r122's routine on the stored rows gives a variance
# that differs from the stored one by about 2% at the median on the stocks of the code test. Setting the yearly
# scales against their own first estimation keeps that difference of routine out of "refitted less fixed" on
# every scale; the two fixed arms are also compared with each other, which shows what the difference is worth.
# The second seed, and the cap on iterations. One more fit is made as a measure of the noise from one fit to the
# next: the trees of the fixed arm with a second seed. In the library's version used here the seed draws two
# things, both from the rows of the window: the tenth of them that is held out for early stopping, and, when the
# window has more than 200,000 rows, the 200,000 from which the 255 bin edges of each input are computed. The
# second seed draws both again (on the 40 stocks of the code test the windows are shorter than 200,000 rows and
# it draws the hold-out only). A change "from refitting" is set against the change the second seed makes. r169's
# settings cap a fit at 250 iterations. In a check of the fixed arm on the universe made while this script was
# written, all six fits (three scales, two levels) ran the full 250: the hold-out stopped none of them, so that on
# the universe it takes a tenth of the rows out of the training and, for those fits, selects nothing. The cap is
# r169's and is not raised here, because a higher cap would change the fixed arm. The result file gives the
# iterations of every fit and counts the fits that end at the cap. Where they do, a longer window gives the trees
# more rows and no more iterations, and "refitted on more rows" is a comparison at a fixed capacity.
#
# No row of a scored year enters anything this script fits for that year: not a fit, a moment, a quantile, the
# centring, the early-stopping hold-out, the rows from which the bin edges are computed or the number of
# iterations. Every window is a set of rows dated before the scored year, and the five inputs of a row use returns
# up to the day before it. This is shown by an experiment and not only asserted. For a scored year Y every return
# dated in Y or later is changed (within each stock the returns from Y on are reversed in time, their sign is
# flipped, they are multiplied by 1.25 and noise is added), the inputs are rebuilt from the changed returns, and
# everything fitted for year Y is computed again by the same functions. The run stops unless the two worlds give,
# bit for bit: the estimation rows themselves (a digest of the inputs and of z on them), the centring, the seven
# numbers, the mean of x'b, the pooled quantiles, and, for the trees, the number of iterations and the predictions
# on 20,000 fixed points and on every seventh estimation row. With the returns changed from 2016 on, this is the
# experiment for the fixed arm: every return of the scored period is changed and every number of r169's pair
# stays as it was. For the rule and the quantiles the experiment is run for every year, both windows and all
# three scales. For the trees it is run for every fit in the code test and, in a full run, by default for scale L
# at 2.5% in every year and both windows (R177_PROOF=all runs it for every tree fit on the stored scales, 90 more
# fits); the identity of the estimation rows, which is checked for every fit on the stored scales (on the yearly
# scales for the years of the experiment), already implies the identity of a deterministic fit on them. For the
# yearly scales the experiment estimates the three scales again from the changed returns and requires every
# per-stock number of every pass, the pooled numbers of the announcement clock and each scale on the rows before Y
# to be bit-identical, before the pooled forms on those scales are compared in the same way; in a full run it is
# made for 2016 and for 2021, the first fit that has seen 2020 (R177_PROOF_YEARLY names other years, or "all").
# Two controls show that the experiment can fail: the inputs on the rows of the scored year must differ between
# the two worlds, and a pooled quantile that is allowed the rows of year Y must differ.
# What the experiment does not reach. On the arms with stored scales the scale is read from the rows of r116,
# r127 and r169 and is not computed again from the changed returns, so for those arms the timing of the scale
# rests on the runs that wrote it. For the model and the model with a leverage term that timing is what the
# experiment on the yearly scales tests, since the routines are the same: the filter is started from the
# estimation rows alone and a day's variance is set before the day's return enters. For the stored GARCH-t it does
# not hold exactly. The package r116 used starts the filter, when it is given fixed parameters, from residuals
# around the mean of the whole series it is handed, so a stock's stored GARCH-t scale in its first months depends
# on its later returns through that one mean. The dependence decays at the rate of the filter's persistence. On
# the 40 stocks of the code test, filtered again from their stored rows with every return from 2016 on changed as
# above, the scale moved by 0.3% at the filter's first row at the median, by 1e-7 at its 127th row (7.6e-5 for the
# worst stock; the stored rows begin at least 126 rows after the filter does) and by nothing representable in
# single precision after 670 rows, years before 2016. It is therefore absent from every scored row and present,
# at that size, in the earliest estimation rows of scale g in r169's fit and in every window here; the yearly
# GARCH-t of this script does not have it.
#
# What is compared. Positive always means that the first-named forecast has the lower loss. Points are points of
# the loss of the stored GARCH-t (r116's, estimated before 2016) over all scored days, at the same level, whatever
# the arm; ratios are taken from unrounded sums.
#   the pair            T less R within an arm: the trees against the rule with one pooled quantile, same scale,
#                       same estimation rows. Reported for the fixed arm and for each refitted arm.
#   the pair, refitted less fixed   the difference of the two pairs, row by row: expanding and rolling against
#                       fixed, the yearly scales against "fixed, scales estimated again".
#   each side's own change          T of a refitted arm against T of its fixed arm; R against R; P against P; and
#                       for the yearly scales the scale's own Student-t quantile against that of the scale
#                       estimated once.
#   each side's gain over one pooled quantile within an arm (T against P, R against P), and that gain in a
#                       refitted arm less the same gain in its fixed arm, which is the side's own change net of
#                       the pooled quantile's own change.
#   the slopes of the loss of w T + (1 - w) R at w = 0 and at w = 1, within each arm (r175's two tests of whether
#                       one forecast contains the other): at w = 0 a negative slope means that weight on the trees
#                       lowers the rule's loss, at w = 1 a positive slope that weight on the rule lowers the trees'.
# The periods. Each comparison is reported for all days, for February to April 2020 ("the crash", 62 trading
# days), outside it, for each year from 2016 to 2024, for 2021 to 2024 (every fit of a refitted arm that scores
# those years has seen 2020), for seven sets of stress days after 2020, and for 2021 to 2024 without the stress
# days of the top 5%, which is their complement.
# The stress days are fixed here by a rule that uses returns and no forecast. For each scored day take the median
# over stocks of the absolute return, which is the size of the market's move, and the median over stocks of the
# return, which is its direction. "Top 1%" are the days of 2021 to 2024 on which the size is above its 99th
# percentile over the days of 2021 to 2024 (eleven days of 1,005); "top 1% and the next trading day" adds the day
# after each (22 days); "top 5%" uses the 95th percentile (51 days). Each of "top 1%" and "top 5%" is then split
# by the direction: a broad fall is a stress day on which the median return is below zero, a broad rally one on
# which it is not. Of the eleven days of the top 1% five are broad falls and six are broad rallies, and of the 51
# days of the top 5% 25 are falls and 26 are rallies, so the unsplit sets are half rallies. The two kinds are
# opposite cases for a forecast of the lower tail. On a broad rally almost no stock falls through its quantile and
# the narrower quantile has the lower loss; on a broad fall many do and the wider one has, with 39 times the
# weight on a breached row that an unbreached row carries at 2.5%. The four days that carry the trees' deficit in
# the crash were all broad falls. The title's question is therefore a question about broad falls, and the headline
# stress set is "stress days after 2020: top 5%, broad falls" (25 days). The broad falls of the top 1% are five
# days, too few for a statistic, and are printed with the rallies and the unsplit sets as description. The rule
# is applied after the fact to the returns of the scored years. It enters no forecast, and it selects days on the
# outcome of the scored day itself, which bears on how an own change is read (below).
# The statistics. Beside every figure in points there are two statistics, as in r175, and the 5th and 95th
# percentile from a circular block bootstrap over days (blocks of 63 trading days, 2,000 draws, seed 0). The
# statistic on daily sums runs over all scored days, a day outside the period counting as zero, with Bartlett
# weights on ten lags (r124's convention); it is the test of the points. The statistic on daily means runs over
# the days of the period. For a period of days that follow one another (all days, the crash, outside it, a year,
# 2021 to 2024, and 2021 to 2024 without the top 5%, which has 51 gaps) it is r124's with ten lags, as in r175,
# and it is given where the period has at least 40 days. On a set of stress days that statistic is wrong: the
# days are scattered, the k-th neighbour in the list is not the k-th lag in time, and ten lag terms on a few dozen
# days can bring the estimate of the variance to zero or below it, after which the statistic is of any size. For
# the seven stress sets the statistic on daily means is therefore the mean of the daily means over its standard
# error with no lag term, given where the set has at least 20 days; in "top 1% and the next trading day" it
# treats a stress day and the day after it as independent. Either statistic is null where the days are too few or
# the estimate of the variance is not positive.
# Small sets. Points are points of the nine-year loss, so on a short set they are bounded by the set's share of
# that loss, which the result file gives for every period; a bound in points that a long period could miss can
# hardly be missed on eleven days or in one calm year. The statistic on daily sums of a series that is zero
# outside k days cannot exceed about the square root of k in size: 3.3 for eleven days, 5 for 25. Every
# comparison is therefore also given in percent of the stored GARCH-t's loss on the period's own rows, which is
# the unit for a bound on a short set. Shares of the fixed pair (refitting "removes so many percent of the
# deficit") are not printed: the fixed pair is 0.023 points over nine years and near zero in most periods, so
# that such a share would have a denominator near zero.
# Zero by construction. For 2016 the expanding arm is the fixed arm and the arm with yearly scales is "fixed,
# scales estimated again": the same fits on the same rows. Every comparison of the two is zero in 2016 whatever
# the data. Those cells hold a sentence that says so in place of numbers, the run checks that each is exactly
# zero, and "all days" of such a comparison rests on the eight years from 2017.
# How an own change is read. A refitted form can be ahead of its fixed counterpart on a set of days for a reason
# that has nothing to do with what it has learned about returns. On the stored scales the standardised returns
# after 2015 are out of sample for per-stock numbers frozen in 2015, so a pooled quantile fitted again on those
# rows can move; if it moves out, every refitted form on that scale is the wider one. On days selected for a
# broad fall the wider quantile has the lower loss whatever made it wider, and on days selected for a broad rally
# the narrower. "The trees (or the rule) refitted ahead of fixed" on the stress days can therefore hold with no
# learning at all. An own change of T or of R is read against the own change of P on the same days, which is
# printed and is also netted out (the fourth comparison above), and together with the complement, 2021 to 2024
# without the top 5%. The pair, T less R, takes most of the level out, since both members stand on the same scale
# and are refitted on the same rows; it is the cleaner object and the one the reading rests on.
# Also printed, as description: the rule's coefficients, the pooled quantiles, the rows and the trees' iterations
# of every fit; the pooled numbers of the yearly scales; breach rates; and the mean log ratio of the trees'
# quantile to the rule's.
#
# What the design cannot identify.
#  1. Whether refitting removes the trees' deficit in a market-wide shock is observed only if 2021 to 2024 hold a
#     shock of that kind, and they do not. From the stored returns (see "Known"), the largest daily median
#     absolute return of 2021 to 2024 is 4.8% against 12.0% in the crash, and 32 of the 62 days of the crash are
#     above the threshold of the top 1%. The comparison on the later days says what refitting does on the broad
#     falls there were; it says little about a second March 2020, and 2025 (r171) is not in these rows. Nor can
#     the crash itself show what a fit that has seen a crash does: every form that scores February to April 2020,
#     in every arm, was fitted on rows that end in 2019 at the latest.
#  2. On the stored scales a pooled form fitted on rows after 2015 can learn the drift of per-stock numbers that
#     were frozen in 2015 as well as anything about returns. The arm with yearly scales removes the drift but
#     changes scale, inputs and pooled forms together; neither arm separates the three.
#  3. Expanding against rolling changes the number of rows and their age together (4.7 to 8.1 million rows against
#     4.5 to 4.3 million), so a difference between them is not attributed to either. What the rolling window holds
#     of the financial crisis changes over the scored years: it has no row of 2008 from scored year 2019 on and
#     none of 2009 from 2020 on, so that the forms of the rolling arm which score the crash were fitted on 2010 to
#     2019. The fixed and the expanding arm hold 2008 and 2009 in every year. In the crash, then, "expanding less
#     fixed" measures four more calm years in the window, and "rolling less fixed" measures those years together
#     with the loss of every row before 2010, 2008 and 2009 among them; the rolling arm is the only arm whose
#     pooled forms have not seen the financial crisis when they meet the crash. The per-stock scales under all
#     three arms are the stored ones, which were estimated on every row before 2016, 2008 and 2009 included.
#  4. The trees have one source of randomness, the seed, which draws the hold-out for early stopping and the rows
#     for the bin edges. One second seed on the fixed arm gives the size of that noise once; it is not a
#     distribution. A hold-out of the latest year, which is the scheme a forecaster who refits would be likely to
#     use, is not tried, and where the fits end at the cap of 250 iterations the hold-out selects nothing.
#  5. The schemes refit at the end of a calendar year. A learner or a rule refitted each month or each day, as the
#     linear model is in the published comparison for realised volatility, is not tried, so a finding that yearly
#     refitting leaves the pair where it was does not extend to faster schemes.
#  6. The forms themselves (the leverage term, the rule's seven terms, the trees' settings) were chosen with the
#     scored years in view or before them, as Section 89 sets out, and refitting their numbers does not repair
#     that. The crash is one episode under every arm.
#  7. In the windows after 2015 the rows are those of stocks still listed: scored rows per day fall from 1,830 on
#     the first scored day to 1,381 on the last (a mean of 1,829 in 2016 and of 1,403 in 2024), and the refitted
#     forms are pooled over a population that changes.
#
# Known when this was written (2026-12-31, revised 2027-01-01).
# What follows in this paragraph was drawn up on 2026-12-31 and revised on 2027-01-01, and I have read it in full.
# Known in addition on the day of the predictions (2027-01-01): Section 91 (r174), in which the daily recursion
# under the pair is estimated stock by stock, shrunk across stocks or pooled. On scale L at 2.5% the pair outside
# the crash is 0.411, 0.488 and 0.554 points on those three and in the crash -0.388, -0.527 and -0.449, so that a
# change of the scale under both sides moved the trees' lead in ordinary times up and left the deficit in the crash.
# r171 (2025 and expected shortfall) was running and r172, r176, r173 and r170 were waiting for it; of those five I
# had seen no scored figure, only the lines of r171's log that report how it reproduced earlier runs. I had not read
# the table of the 40-stock code test that is named at the end of this paragraph, nor any scored figure of any code
# test of this script.
# From Sections 89 and 90 and the result files of r169, r169_by_year and r175, on scale L at 2.5%: the fixed pair
# is 0.023 points over the nine years (statistic 0.10 on daily means, 0.07 on daily sums; standard error 0.341;
# block interval -0.751 to 0.486), -0.388 in the crash (-1.34, -1.17) and 0.411 outside it (5.73, 5.68; interval
# 0.299 to 0.512); by year 0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03, 0.04, 0.05; four days of March 2020 carry
# -0.38; the slope at w = 0 is -0.597 (statistic -2.34) over all days, 0.236 (0.97) in the crash and -0.833
# (-14.78) outside it, and the slope at w = 1 is 0.719 (1.55), 0.591 (1.30) and 0.128 (1.27). On m the pair is
# 0.202 (0.80, 0.74), -0.304 and 0.506 (7.77), and on g 0.388 (1.13, 1.07), -0.424 and 0.812 (11.70); at 1% on L
# it is -0.132, -0.529 and 0.397 (5.28). What Section 90 established from those rows, and what this script takes
# as its starting point: the rule does not contain the trees (the slope at the rule's end, above); equal loss
# over nine years is not containment in either direction, and the trees are not shown to contain the rule; the
# trees' deficit in the crash is four days of March 2020; no cause of that deficit is named, the reading that the
# trees lose there because they do not extrapolate having been withdrawn; and the difference between the trees
# and the rule cannot yet be assigned to the form (trees against a log-linear index) or to the target (the trees
# are fitted to the quantile loss, the rule to the mean of log absolute returns). Section 90 also describes the
# rows on which the trees lead in ordinary times and the rows on which they lost in March 2020 as the same kind
# of row, those where the trees pull the quantile in further than a log-linear form does; it gives that as a
# description selected on the trees' own adjustment which rests on one episode, and not as a finding. The rule's
# coefficients before 2016 are in Section 89 (on the log scale -0.069, -0.059 and -0.048 on g, m and L) and the
# pooled quantiles of z on g are -1.908 and -2.498. From Section 65 (r147): the model estimated again each year
# gains 8.32% and 13.28% over the yearly GARCH-t where the fixed model gains 8.42% and 13.36%; its pooled numbers
# move little except at the estimation that first includes 2020, at which gamma falls from 0.454 to 0.423 and
# theta from 3.48 to 3.12. From r169's run: the model with a leverage term has gamma 0.473 and kappa_1 1.82. From
# earlier code checks of r169 on subsets, which are not results: on 300 stocks the pair on g was 0.10 points
# (statistic 0.4) at 2.5%.
# From the stored returns alone, with no forecast and no fit, computed while this script was written: rows per
# calendar year fall from about 461,000 in 2015 to 354,000 in 2024; the thresholds of the stress days are a median
# absolute return of 3.13% for the top 1% and 2.35% for the top 5%; the eleven days of the top 1% are 6 January
# and 27 January 2021, 13 June, 16 June, 13 September, 4 October and 10 November 2022, 2 June and 14 November
# 2023, 6 November and 18 December 2024, of which 27 January 2021, the two days of June 2022, 13 September 2022
# and 18 December 2024 are broad falls; the 51 days of the top 5% fall 10, 26, 6 and 9 to the years 2021 to 2024
# and their 25 broad falls 6, 14, none and 5; the largest daily median absolute return is 4.81% in 2021 to 2024
# and 11.98% in the crash, where 32 days are above the threshold of the top 1% and 40 above that of the top 5%.
# From a check of the fixed arm on the universe, made with this script's functions while it was written and
# printing differences from r169 and counts of iterations only: the rule's x'b is r169's to 6e-8; the trees'
# quantile is r169's to 2.2e-7 of the scale on g and on m; on L it differs by more than 1e-5 of the scale on
# 0.0002% of scored rows (by 0.04 at most) and the pair by 0.0004 points, for the reason given under "fixed"; and
# all six fits ran the full 250 iterations.
# Not computed by anything before this script: any pooled form, rule or trees, fitted on a row after 2015; the
# scale L, or the rule or the trees on any scale, under yearly estimation; the pair on the stress days after 2020
# as defined here. The code test (R177_MAXN=40) builds every forecast and every table on 40 stocks, stores the
# rows in a temporary folder, walks the result and prints whether every number is finite, how many fits the
# experiment compared, and, in the second mode, how closely GARCH-t estimated on the stored rows before 2016
# reproduces the stored one; it prints no loss, no breach rate and no coefficient. Seen in it and in the checks
# made while the script was written: on those 40 stocks the variance of GARCH-t estimated on the stored rows
# differs from the stored one by 0.32 at the 99th percentile of rows (about 0.02 at the median on a dozen stocks,
# with either routine), so the two fixed arms will differ on g; the dependence of the stored GARCH-t on later
# returns described above; that the experiment passed for every fit on those stocks; that on those stocks the
# fits of the trees do stop before the cap; and that the ten-lag statistic on daily means, before it was replaced
# on the stress sets, read in the millions in some cells of the 22-day set. One more thing exists and is named
# here so that it can be accounted for: while the code test was recomputed by separate code, the pair by arm on
# those 40 stocks (scale L at 2.5%; all days, the crash, outside it, 2021 to 2024 and the stress days of the top
# 5%) was written to a table that is kept outside the repository. Forty stocks are not the universe.
#
# PREDICTIONS, written on 2027-01-01 before the full run, for scale L at 2.5% and the two arms of the default run.
# The reasoning behind them, which can fail. The rule is seven numbers from a least-squares fit on millions of rows,
# and four more years in the window, or ten years in place of ten and a half, move them little. The trees at a cap
# of 250 iterations are a form of fixed capacity, and more rows change them where rows are scarce, which is where
# the scale is high and the last week was violent. Those are the rows on which Section 90 describes both their lead
# in ordinary times and their deficit in the crash. A window that gains the crash should make the trees a little
# wider on such rows, and a window that loses 2008 and 2009 a little narrower; I expect both movements to be small
# beside the fixed pair.
#  X1 The rule. In every scored year and both windows the rule's coefficient on the log scale on L is between -0.065
#      and -0.035 (-0.048 in the fixed arm). "The rule ahead of one pooled quantile, refitted less fixed" is under
#      0.05 points in size over all days, outside the crash and in 2021 to 2024, in both windows.
#  X2 The fits. Every fit of the trees in the expanding and in the rolling arm ends at the cap of 250 iterations, as
#      the six fixed fits did.
#  X3 Outside the crash (b). The pair, refitted less fixed, is between -0.04 and +0.10 points in the expanding arm
#      and between -0.06 and +0.12 in the rolling arm, and in neither is the lead said to depend on the freeze. The
#      pair itself outside the crash is 0.30 points or more in both refitted arms, with a statistic on daily sums
#      above 4: the lead survives refitting.
#  X4 The crash (description; not one of a to d). The pair is negative in the crash in every arm, at -0.25 points or
#      lower. Expanding less fixed is between -0.10 and +0.06 points there. Rolling less fixed is between -0.30 and
#      +0.03, and I expect it negative (two chances in three), because the rolling arm is the only one whose pooled
#      forms have not seen 2008 and 2009.
#  X5 All days (a). Expanding less fixed, over the eight years from 2017, is between -0.12 and +0.14 points; rolling
#      less fixed is between -0.32 and +0.15. Both statistics on daily sums are under 2 in size, so that neither arm
#      is said to depend on the freeze. I expect "not decided" and not "does not depend" in the rolling arm, and I
#      do not call it in the expanding arm, because most of the variance is the crash.
#  X6 2021 to 2024 (c). The pair, refitted less fixed, is between -0.05 and +0.05 points in the expanding arm and
#      between -0.07 and +0.05 in the rolling arm. I expect it negative in the rolling arm (three chances in five):
#      forms that have seen the crash narrow the quantile less on the rows that pay in ordinary times, and the crash
#      is a larger part of a ten-year window. The pair itself in 2021 to 2024 is 0.12 points or more in every arm
#      (0.21 in the fixed arm).
#  X7 The broad falls after 2020 (d). The pair, refitted less fixed, is between -0.5% and +1.0% of GARCH-t's loss on
#      the rows of the set in both windows, and positive in at least one of them (trees that have seen 2020 are the
#      wider ones on a broad fall). In neither window does it reach 1.0% with both statistics at 2 or more:
#      refitting is not said to change the pair on broad falls. On the broad rallies of the top 5% the same entry is
#      lower than on the broad falls, in both windows.
#  X8 Which side moved (e). Wherever the pair, refitted less fixed, is 0.05 points or more in size over all days,
#      outside the crash, in the crash or in 2021 to 2024, "the trees ahead of one pooled quantile, refitted less
#      fixed" is larger in size than the same entry for the rule.
#  X9 The second seed. The trees of the fixed arm with the second seed differ from those with the first by less than
#      0.04 points outside the crash and by less than 0.06 points in the crash.
# If X3 to X7 hold, the sentence the paper may write is narrow: on the stored scales, refitting the pooled forms
# each year, on either window, leaves the trees' lead in ordinary times where it was, and nothing in 2021 to 2024
# shows what a fit that has seen a crash does in the next one. A lead that falls by 0.10 points or more in both
# windows would mean that part of the lead in ordinary times belonged to the freeze, and the paper would say so.
#
# How it will be read. The form is fixed here. The bounds are the author's, are written before the full run, and
# each is marked where it is missing. What is graded is scale L at 2.5% in the default run: the expanding and the
# rolling arm, each against the fixed arm. Everything else in the result file is description, the other scales,
# the 1% level and the second mode included. Each of a to d is the entry of one period in "the pair, refitted less
# fixed", for each of the two windows, read as its figure, its two statistics and its block interval.
#  a. All days (for the expanding arm, the eight years from 2017): whether the nine-year pair depends on the
#     freeze. In points, with the statistic on daily sums.
#     Bounds of a: the nine-year pair is said to depend on the freeze if the figure is 0.10 points or more in size
#     and the statistic on daily sums is 2 or more in size; said not to depend on it if the figure is under 0.10
#     points in size and its block interval lies between -0.10 and +0.10; in every other case not decided. The fixed
#     pair has a standard error of 0.341 points over the nine years; the difference of two pairs on the same rows is
#     a far less noisy thing, except in the crash.
#  b. Outside the crash: whether the trees' lead in ordinary times depends on the freeze. In points, with the
#     statistic on daily sums.
#     Bounds of b: the trees' lead in ordinary times is said to depend on the freeze if the figure is 0.10 points or
#     more in size and the statistic on daily sums is 2 or more in size; said not to depend on it if the figure is
#     under 0.10 points in size and its block interval lies between -0.10 and +0.10; in every other case not
#     decided. The fixed lead is 0.411 points, so 0.10 is a quarter of it. Beside it, whatever the difference: the
#     lead is said to survive refitting in an arm if the pair of that arm outside the crash is 0.20 points or more
#     with a statistic on daily sums of 2 or more.
#  c. 2021 to 2024: the years scored by refitted forms that have seen 2020. In points, with the statistic on
#     daily sums.
#     Bounds of c: the pair in 2021 to 2024 is said to depend on the freeze if the figure is 0.05 points or more in
#     size and the statistic on daily sums is 2 or more in size; said not to depend on it if the figure is under
#     0.05 points in size and its block interval lies between -0.05 and +0.05; in every other case not decided. The
#     fixed pair is 0.21 points in those four years, so 0.05 is a quarter of it.
#  d. The headline stress set, "stress days after 2020: top 5%, broad falls": whether refitting changes the pair
#     on the broad falls after 2020. Read in percent of GARCH-t's loss on the set's own rows (the entry under
#     "in pct of the stored GARCH-t's loss on the period's own rows"), with the statistic on daily means, which
#     has no lag term there, and the statistic on daily sums, which on 25 days cannot exceed about 5 in size.
#     Bounds of d: refitting is said to change the pair on broad falls if the figure is 1.0% or more in size and
#     both statistics are 2 or more in size; it is said not to change it if the figure is under 1.0% in size and its
#     block interval, put in the same unit by the ratio of the figure in percent to the figure in points, lies
#     between -1.0% and +1.0%; in every other case not decided. For scale: in r169 the pair is about 0.45% of
#     GARCH-t's loss on the rows outside the crash, and several percent of it, negative, on the rows of the crash.
#  e. Each side's own change, on the same four periods: "the trees ahead of one pooled quantile, refitted less
#     fixed" and "the rule ahead of one pooled quantile, refitted less fixed". They say which side moved where the
#     pair moved. The own changes that are not net of the pooled quantile ("the trees, refitted ahead of fixed"
#     and the two like it) are printed and are not graded, for the reason given under "How an own change is read".
#     Bounds of e: a side is said to have moved on a period if its figure is 0.10 points or more in size over all
#     days or outside the crash, 0.05 points or more in 2021 to 2024, or 1.0% or more on the headline stress set,
#     and the statistic on daily sums (on the stress set both statistics) is 2 or more in size. Where the pair moved
#     by its bound and neither side did, the movement is not assigned to a side. In a to e alike, a change that is
#     not larger in size than twice the change the second seed makes on the same period ("the trees of the fixed arm
#     with a second seed, ahead of the first seed") is not said to come from refitting, whatever its statistic.
# Fixed whatever the bounds. A statement about refitting needs both windows, unless it names one. A figure within
# its bound whose block interval reaches beyond the bound reads "not decided", and no sentence of the form
# "refitting changes nothing" is written from it. Nothing read in the crash is a statement about a fit that has
# seen a crash, and nothing read on the days after 2020 is a statement about a second March 2020 (item 1 of what
# the design cannot identify). A finding that yearly refitting leaves the pair where it was is not extended to
# faster schemes (item 5).
#
# Usage: python tools/r177_both_sides_refitted_each_year.py
#        (needs r116rows, r127rows_wide and r169rows under data/panels/crsp_universe/, r169's result file, and
#        gcc for the filters of r122, r127 and r157. A full run stops at once, and names the lines, while a line
#        of this header is still marked for the author to complete. It stores every forecast in
#        data/panels/crsp_universe/r177rows.npz before anything is scored, computes every table from that file,
#        writes results/paper/diagnostics/r177/universe.json, and ends with an assertion that a walk over the
#        whole result found every number finite. R177_YEARLY_SCALES=1 is the second mode: it adds the two arms
#        on scales estimated again, stores the yearly scales in r177scales.npz as soon as they are estimated,
#        and writes r177rows_yearly_scales.npz and universe_yearly_scales.json beside the files of the default
#        run. R177_WORKERS sets the worker processes (default 14). A fit is started only while the fits that
#        are running hold no more than R177_FIT_GB between them (default 9), each counted at its measured peak:
#        145 bytes for each row of its window for a fit of the trees, 210 for the rule and the quantiles of a
#        window, and 40 for each row of the panel where a worker builds the inputs itself. With the 2.3 GB of
#        the main process and the workers' own overhead the default run on 14 workers peaks at about 12 GB;
#        R177_FIT_GB=6 brings it to about 9 GB, with fewer fits at one time. R177_PROOF=all runs the experiment
#        for every tree fit on the stored scales, 90 more fits; R177_PROOF_YEARLY names the years of the
#        experiment on the yearly scales (default 2016,2021; "all" for every year). R177_REUSE_SCALES=1 reads
#        r177scales.npz from an interrupted run of the second mode, and R177_SCORE_ONLY=1 makes the tables
#        again from the stored rows. Expected time of the default run on 14 workers: an hour to an hour and a
#        quarter on a quiet machine, about two hours at a load of 25, more under a heavier load. The second
#        mode adds one and a half to three hours, most of it the estimation of the scales. R177_MAXN=40
#        R177_WORKERS=2 is the code test, about five minutes for the default run and about half an hour with
#        R177_YEARLY_SCALES=1 on a busy machine; R177_MAXN below 0 or above 300 is refused, and
#        R177_YEARS=2016,2021 shortens a code test.)
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_k] = "1"
os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time, hashlib, tempfile, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import nvda_engine_case as C
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(DIAG, "r177"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe")
AL = (0.025, 0.01); FLOOR, CAP = 0.02, 5.0; Y0, ROLL, BLOCK = 2016, 10, 63; LAGS, LEAST, LEAST0, MAXTEST = 10, 40, 20, 300   # lags and fewest days of the statistic on a run of days; fewest days of the statistic with no lag term on scattered days; most stocks of a code test
_m = os.environ.get("R177_MAXN", "0").strip(); MAXN = int(_m) if _m.isdigit() else -1; NW = int(os.environ.get("R177_WORKERS", "14")); MEM = float(os.environ.get("R177_FIT_GB", "9")) * 1e9; NB = 200 if MAXN else 2000   # MEM: bytes that the fits running at one time may hold between them
YEARS = sorted(int(x) for x in os.environ.get("R177_YEARS", "2016,2017,2018,2019,2020,2021,2022,2023,2024").split(","))
YEARLY = os.environ.get("R177_YEARLY_SCALES", "0") == "1"; SUF = "_yearly_scales" if YEARLY else ""; PROOF = os.environ.get("R177_PROOF", "all" if MAXN else "some"); PROOF_YEARLY = YEARS if os.environ.get("R177_PROOF_YEARLY") == "all" else [int(x) for x in os.environ.get("R177_PROOF_YEARLY", "2016,2021").split(",") if x]
REUSE = os.environ.get("R177_REUSE_SCALES", "0") == "1"; SCORE_ONLY = os.environ.get("R177_SCORE_ONLY", "0") == "1"
MARK = "PLACEHOLDER FOR THE " + "AUTHOR"; ZERO = "zero by construction: for 2016 the two arms are one and the same fit"; HEAD = "stress days after 2020: top 5%, broad falls"   # the headline stress set
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}; LABS = ("g", "m", "L")
RULE = ["constant", "log scale less its pooled mean", "positive part of yesterday's z", "negative part of yesterday's z", "log mean |z| of the last 5 days", "log standard deviation of z over the last 21 days", "share of down days in the last 5, less one half"]
SCHEMES = {"stored": ("expanding", "rolling"), "yearly": ("expanding",)}   # the windows fitted on each kind of scale
ARMS = {"fixed": "stored scales; every pooled form fitted on the rows before 2016 (r169)", "expanding": "stored scales; pooled forms fitted again each year on all rows before the scored year", "rolling": "stored scales; pooled forms fitted again each year on the ten calendar years before the scored year",
        "fixed2": "the scales estimated on the rows before 2016 by the routines of the yearly arm and the pooled forms fitted on the same rows, held for all nine years", "yearly": "scales and pooled forms estimated again each year on all rows before the scored year"}
SHOW = {"fixed": "fixed", "expanding": "expanding", "rolling": "rolling", "fixed2": "fixed, scales estimated again", "yearly": "yearly scales"}; BASE = {"expanding": "fixed", "rolling": "fixed", "yearly": "fixed2"}   # the fixed arm each refitted arm is set against
PROBE = (np.random.default_rng(7).normal(size=(20000, 5)) * [1.5, 2.5, 0.8, 0.8, 0.3] + [-3.5, 0.0, 0.8, 1.0, 0.5]).astype(np.float32)   # fixed points at which two fits of the trees are compared
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
G = {}; _CACHE = {}; BYTES = {"trees": 145, "rule": 210, "inputs": 40}   # measured peak of one fit, bytes for each row of its window (one fit of the trees; the rule and the quantiles of one window), and bytes for each row of the panel when a worker builds the inputs itself
sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in a)).hexdigest()
def marks():   # the numbers of the header lines that still hold the words which mark what the author has to write; a full run does not start while there is one
    with open(os.path.abspath(__file__)) as fh: return [i + 1 for i, l in enumerate(fh) if l.startswith("#") and MARK in l]
def design(F, lbar):   # r169's design of the rule, unchanged. F: the five inputs by row (log scale, yesterday's z, mean |z| of 5 days, standard deviation of z over 21, share of down days in 5)
    F = F.astype(float); zl = np.clip(F[:, 1], -CAP, CAP); return np.column_stack([np.ones(len(F)), F[:, 0] - lbar, np.maximum(zl, 0), np.maximum(-zl, 0), np.log(np.maximum(F[:, 2], 0.05)), np.log(np.maximum(F[:, 3], 0.05)), F[:, 4] - 0.5])
def inputs(y, mu, sig):   # the five inputs and z by row, stock by stock, as r169 builds them; every input of a row uses returns up to the day before
    cut = G["cut"]; out = np.empty((len(y), 6), np.float32)
    for s, e in zip(cut[:-1], cut[1:]): df = C.feats(y[s:e], sig[s:e], mu[s:e]); out[s:e, :5] = df[C.ZX].values; out[s:e, 5] = df["z"].values
    return out
def changed(W):   # the experiment's returns: every return dated in year W or later is changed (reversed in time within the stock, sign flipped, times 1.25, plus noise); earlier returns are untouched
    y = G["y"].copy(); m = G["yr"] >= W; cut = G["cut"]
    for s, e in zip(cut[:-1], cut[1:]):
        k = s + np.flatnonzero(m[s:e])
        if len(k): y[k] = -1.25 * y[k][::-1]
    y[m] += 0.3 * G["sd"] * np.random.default_rng(W).standard_normal(int(m.sum())); return y
def scale(opt, Y, lab, W):   # mean, scale and degrees of freedom by row: the stored scale, or the one estimated on rows before year Y (in the world W)
    if opt == "stored": return G["SC"][lab]
    mu_s, sig32, nu_s = G["YS"][(Y, lab, W)]; return mu_s[G["nid"]], sig32.astype(float), nu_s[G["nid"]]
def feats_for(opt, Y, lab, W):   # inputs and z on a scale; W = 0 is the data, W = a year is the experiment's world in which the returns from that year on are changed
    if opt == "stored" and not W: return G["FE"][lab]
    key = (opt, Y if opt == "yearly" else 0, lab, W)
    if key not in _CACHE: _CACHE.clear(); mu, sig, _ = scale(opt, Y, lab, W); _CACHE[key] = inputs(changed(W) if W else G["y"], mu, sig)
    return _CACHE[key]
def window(scheme, Y):   # the rows a fit for scored year Y may use: dated before the year, and for the rolling scheme in the ten calendar years before it
    yr = G["yr"]; return ((yr < Y) & (yr >= Y - ROLL)) if scheme == "rolling" else (yr < Y)
def target(opt, scheme, Y):   # the rows a fit forecasts: its scored year; a fit on all rows before 2016 forecasts every scored row (the two fixed arms)
    return G["te"] if (scheme, Y) == ("expanding", Y0) else (G["yr"] == Y)
def light(job):   # the rule and the pooled quantiles of one scale for one scored year, on each window (r169's line for the rule, with the window in place of "before 2016")
    opt, Y, lab, W = job; F = feats_for(opt, Y, lab, W); yr = G["yr"]; fin = np.isfinite(F).all(1); z = F[:, 5].astype(float); out = {}
    for scheme in SCHEMES[opt]:
        ok = fin & window(scheme, Y); assert ok.any() and int(yr[ok].max()) < Y, "a row of the scored year is in the window"
        X = F[ok, :5]; zk = z[ok]; lbar = float(X[:, 0].astype(float).mean()); Dk = design(X, lbar); b = np.linalg.lstsq(Dk, np.log(np.maximum(np.abs(zk), FLOOR)), rcond=None)[0]; fk = Dk @ b; c = float(fk.mean()); fk = fk - c; del Dk
        tg = target(opt, scheme, Y); o = dict(b=b, lbar=lbar, c=c, qP=np.array([np.quantile(zk, a) for a in AL]), qR=np.array([np.quantile(zk / np.exp(fk), a) for a in AL]), n=int(ok.sum()), first=int(yr[ok].min()), last=int(yr[ok].max()), dig=sha(X, F[ok, 5]), tdig=sha(F[tg]), leak=float(np.quantile(z[fin & (yr <= Y)], AL[0])))
        if not W: ft = design(np.where(fin[tg][:, None], F[tg, :5], 0.0), lbar) @ b - c; o["f"] = np.where(fin[tg], ft, 0.0).astype(np.float32); o["mis"] = ~fin[tg]   # where an input is missing the rule is switched off, as in r169
        out[scheme] = o
    _CACHE.clear(); return job, out
def trees(job):   # one fit of r169's pooled boosted trees for the quantile of z on the five inputs, on one window; its early stopping holds out a random tenth of the window's rows
    opt, scheme, Y, lab, li, W, seed = job; F = feats_for(opt, Y, lab, W); ok = np.isfinite(F).all(1) & window(scheme, Y); assert int(G["yr"][ok].max()) < Y
    X = np.empty((int(ok.sum()), 5)); zk = F[ok, 5].astype(float)   # the window's rows in double precision, which is what the fit would make of them; filled column by column so that no second copy is held
    for j in range(5): X[:, j] = F[ok, j]
    h = HistGradientBoostingRegressor(loss="quantile", quantile=AL[li], random_state=seed, **C.HGB).fit(X, zk); del X, zk
    res = job, (None if W else h.predict(F[target(opt, scheme, Y), :5]).astype(np.float32)), int(h.n_iter_), sha(h.predict(PROBE), h.predict(F[np.flatnonzero(ok)[::7], :5]))
    _CACHE.clear(); return res
def yearly_scales(Y, W, pool, Clockf):   # every per-stock number of g, m and L and the pooled numbers of the announcement clock, from rows dated before year Y (r147's and r157's steps)
    y = np.ascontiguousarray(changed(W) if W else G["y"]); typ, nid, cut = G["typ"], G["nid"], G["cut"]; te_ = G["yr"] >= Y; first = cut[:-1]
    res = pool.map(M.work, [(i, y[s:e].copy(), np.full(e - s, 2, np.int8), te_[s:e].copy(), np.zeros(e - s), 1.0) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))], chunksize=4)
    bad = [k for k, r in res if not isinstance(r, dict)]; assert not bad, "failed fits: %s" % bad[:5]; col = lambda c: np.array([r[c] for k, r in res], float)
    D = (y, typ, te_, nid, cut); Clock, _, _ = Clockf(y, te_); S0 = L7.routine(D, Clock, False, None, pool); S1 = L7.routine(D, Clock, True, S0["X"], pool)
    sc = {"g": (col("mu"), np.sqrt(np.concatenate([r["v"] for k, r in res]).astype(float)).astype(np.float32), col("nu"))}; est = {"g_" + c: col(c) for c in ("mu", "alpha", "beta", "nu", "ll")}
    for tag, S in (("m", S0), ("L", S1)):
        sc[tag] = (S["mu"][first].astype(float), np.sqrt(S["v"]).astype(np.float32), S["nu"][first].astype(float)); est.update({"%s_X%s" % (tag, p): np.array(S["X"][p], float) for p in "ACS"})
        est.update({tag + "_p5": np.array(S["p5"], float), tag + "_k5": np.array([S["k5"]]), tag + "_pD": np.array(S["pD"], float), tag + "_kD": np.array([S["kD"]]), tag + "_med": np.array([S["med"][c] for c in ("alpha", "delta", "beta", "nu")], float)})
    return sc, est
def reproduced():   # the scales estimated on the rows before 2016 against the stored ones; a full run stops here, after the first estimation, if the model or the model with a leverage term is not reproduced
    te = G["te"]; rep = {NM[l]: float(np.quantile(np.abs(G["YS"][(Y0, l, 0)][1][te].astype(float) ** 2 / G["SC"][l][1][te] ** 2 - 1), 0.999 if l == "L" else 0.99)) for l in LABS}
    if not MAXN: assert rep[NM["m"]] < 0.01 and rep[NM["L"]] < 1e-3, "the scales estimated on the rows before 2016 do not reproduce the stored model or the stored model with a leverage term: %s" % rep   # GARCH-t is not expected to: see the header
    lg("GARCH-t estimated on the stored rows before 2016 against the stored GARCH-t, 99th percentile of the relative difference in variance: %.2e (another routine and a shorter history; see the header)%s" % (rep[NM["g"]], "" if MAXN else "; the model %.2e; the model with a leverage term (99.9th) %.2e" % (rep[NM["m"]], rep[NM["L"]]))); return rep
def nw(s, lags=LAGS, least=LEAST):   # statistic of a daily series: mean over its standard error. Ten lags with Bartlett weights (r124's convention) for days that follow one another; lags = 0, no lag term, for a set of scattered days. Not a number (null in the result) where the series has fewer than least days or the estimate of the variance is not positive
    if len(s) < least: return float("nan")
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, lags + 1): v += 2 * (1 - k / (lags + 1)) * np.mean(x[k:] * x[:-k])
    return s.mean() / math.sqrt(v / len(s)) if v > 0 else float("nan")
def counts(nd, blk, nb, rng):   # circular block bootstrap over days: nb rows giving how often each day is drawn
    nbk = int(math.ceil(nd / blk)); st = rng.integers(0, nd, size=(nb, nbk)); bi = ((st[:, :, None] + np.arange(blk)[None, None, :]) % nd).reshape(nb, -1)[:, :nd]
    return np.stack([np.bincount(r, minlength=nd) for r in bi]).astype(float)
def walk(o, path=()):   # every leaf of the result that is a number or null, with its path
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, path + (str(k),))
    elif isinstance(o, (list, tuple)):
        for v in o: yield from walk(v, path)
    elif o is None or (isinstance(o, (int, float, np.integer, np.floating)) and not isinstance(o, bool)): yield path, o
def run_pool(fn, jobs, nproc, what, cost):   # jobs in a pool of worker processes, results as they finish. cost(job) is the memory a job holds at its peak, in bytes; a job is started, in the order of the list, only while the jobs running stay within MEM between them (one job always runs), so that the peak of a run does not depend on which fits happen to overlap
    out = {}; todo = list(jobs); live = {}
    if not jobs: return out
    with Pool(min(nproc, len(jobs))) as pool:
        while todo or live:
            for j in [j for j in live if live[j].ready()]:
                r = live.pop(j).get(); out[r[0]] = r[1:] if len(r) > 2 else r[1]
                if len(out) % 20 == 0 or len(out) == len(jobs): lg("%s: %d of %d done" % (what, len(out), len(jobs)))
            used = sum(cost(j) for j in live)
            for j in list(todo):
                if len(live) >= nproc: break
                if not live or used + cost(j) <= MEM: live[j] = pool.apply_async(fn, (j,)); todo.remove(j); used += cost(j)
            time.sleep(0.02 if MAXN else 0.5)
    return out
def mix(jobs):   # largest, smallest, second largest, ...: large and small fits are started in turn
    return [jobs[i // 2] if i % 2 == 0 else jobs[-(i // 2) - 1] for i in range(len(jobs))]
def same(a, b):   # bit for bit
    a, b = np.asarray(a), np.asarray(b); return a.shape == b.shape and a.tobytes() == b.tobytes()
if __name__ == "__main__":
    if not 0 <= MAXN <= MAXTEST: sys.exit("r177 stops: R177_MAXN=%s. A code test takes 1 to %d stocks (R177_MAXN=40 R177_WORKERS=2); a full run is started with R177_MAXN unset. Nothing was estimated." % (os.environ.get("R177_MAXN"), MAXTEST))
    PL = marks()
    if not MAXN and PL: sys.exit("r177 stops: the header of this script still holds %d lines marked '%s' (lines %s). The author completes them (what was known, the predictions, the thresholds of the reading) and commits them before a full run; R177_MAXN=40 R177_WORKERS=2 runs the code test. Nothing was estimated." % (len(PL), MARK, ", ".join(str(i) for i in PL)))
    need = [os.path.join(UD, f) for f in ("r116rows.npz", "r127rows_wide.npz", "r169rows.npz")] + ([] if MAXN else [os.path.join(DIAG, "r169", "universe.json")]); miss_ = [os.path.relpath(f, ROOT) for f in need if not os.path.exists(f)]
    if miss_: sys.exit("r177 stops: missing %s. The stored rows are written by r116, r127 and r169 and are not rebuilt here." % ", ".join(miss_))
    Z = np.load(need[0], allow_pickle=True); W7 = np.load(need[1]); S9 = np.load(need[2]); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"], Z["typ"], Z["te"]; keep = (nid < MAXN) if MAXN else np.ones(len(nid), bool); kt = keep[te]
    nid, dd, te = nid[keep], dd[keep], te[keep]; typ = np.ascontiguousarray(typ[keep].astype(np.int8)); y = np.ascontiguousarray(Z["y"].astype(float)[keep]); f64 = lambda x: x.astype(float)[keep]
    SCL = {"g": (f64(Z["mu"]), f64(Z["sig"]), f64(Z["nu"])), "m": (f64(W7["mu"]), np.sqrt(f64(W7["v"])), f64(W7["nu"])), "L": (f64(S9["muL"]), np.sqrt(f64(S9["vL"])), f64(S9["nuL"]))}
    n = len(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; N = int(nid.max()) + 1; day = dd.astype("datetime64[D]"); yr = day.astype("datetime64[Y]").astype(int) + 1970; nte = int(te.sum()); yrt = yr[te]; SY = list(range(Y0, int(yr.max()) + 1))
    assert (te == (yr >= Y0)).all(), "the scored rows are not the rows from 2016 on"; assert len(cut) == N + 1 and ((np.diff(dd) > 0) | (np.diff(nid) != 0)).all(), "rows are not ordered by stock and date"; assert set(YEARS) <= set(SY) and Y0 in YEARS and (MAXN or YEARS == SY), "a full run scores every year from 2016 on; R177_YEARS is for the code test"
    G.update(y=y, yr=yr, te=te, nid=nid, cut=cut, typ=typ, dd=dd, SC=SCL, YS={}, sd=float(np.std(y[~te]))); ARML = ["fixed", "expanding", "rolling"] + (["fixed2", "yearly"] if YEARLY else []); TMP = tempfile.TemporaryDirectory() if MAXN else None
    ROWS = os.path.join(TMP.name if MAXN else UD, "r177rows%s.npz" % SUF); SCALES = os.path.join(TMP.name if MAXN else UD, "r177scales.npz"); INFO = {}
    if not SCORE_ONLY:
        with Pool(min(NW, 3)) as pool: G["FE"] = dict(zip(LABS, pool.starmap(inputs, [(y,) + SCL[l][:2] for l in LABS])))
        lg("%d stocks, %d stock-days, %d scored: inputs built on the three stored scales" % (N, n, nte))
        BEFORE = {Y: int((yr < Y).sum()) for Y in SY}; built = lambda o_, W: BYTES["inputs"] * n * (o_ != "stored" or W != 0)   # rows dated before each scored year; what a worker holds when it builds the inputs itself (a changed world, or a scale estimated again)
        cost_l = lambda j: BYTES["rule"] * BEFORE[j[1]] + built(j[0], j[3]); cost_t = lambda j: BYTES["trees"] * LI[(j[0], j[2], j[3], 0)][j[1]]["n"] + built(j[0], j[5])
        # the fixed arm first, and its check against r169, before anything that takes long
        LI = run_pool(light, [("stored", Y0, l, 0) for l in LABS], min(NW, 4), "the rule on the rows before 2016", cost_l); TR = run_pool(trees, [("stored", "expanding", Y0, l, li, 0, sd_) for sd_ in (0, 1) for l in LABS for li in (0, 1)], NW, "the trees on the rows before 2016, two seeds", cost_t)
        if not MAXN:
            REF = json.load(open(os.path.join(DIAG, "r169", "universe.json"))); CHK = {}
            for l in LABS:
                mu_, sc_, _ = SCL[l]; fx = LI[("stored", Y0, l, 0)]["expanding"]; dev = float(np.max(np.abs(fx["f"] - S9["rule_" + l][keep][te]))); assert dev < 1e-4, "r169's stored rule is not reproduced on %s (%.2e)" % (l, dev); CHK[NM[l]] = {"largest difference from r169's stored x'b": dev}
                for li, a in enumerate(AL):
                    zq = TR[("stored", "expanding", Y0, l, li, 0, 0)][0].astype(float); qT = mu_[te] + sc_[te] * zq; dv = np.abs(qT - S9["q_%s_%d" % (l, li)][kt].astype(float)) / sc_[te]; dq = float(dv.max()); d = M.pin(y[te], mu_[te] + sc_[te] * np.exp(fx["f"].astype(float)) * fx["qR"][li], a) - M.pin(y[te], qT, a); tot = M.pin(y, SCL["g"][0] + SCL["g"][1] * M.tq(a, SCL["g"][2]), a)[te].sum()
                    s = pd.Series(d).groupby(dd[te]).mean().values; got = [100 * d.sum() / tot, nw(s)]; want = REF["level %g%%" % (100 * a)]["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][NM[l]]["trees ahead of the rule with one pooled quantile"]["all days"]
                    assert abs(got[0] - want[0]) <= 0.002 and abs(got[1] - want[1]) <= 0.02, "r169's pair is not reproduced on %s at %g: %s against %s" % (l, a, got, want); assert l == "L" or dq < 1e-5, "r169's stored trees are not reproduced on %s at %g (%.2e in units of the scale)" % (l, a, dq); CHK[NM[l]]["%g%%: the trees' quantile against r169's stored trees, in units of the scale: largest difference, and pct of scored rows on which it is above 1e-5" % (100 * a)] = [dq, float(100 * (dv > 1e-5).mean())]; CHK[NM[l]]["%g%%: the pair against r169's result file: difference in points, and in the statistic on daily means" % (100 * a)] = [abs(got[0] - want[0]), abs(got[1] - want[1])]
            INFO["the fixed arm against r169"] = CHK; lg("the fixed arm against r169: the rule's x'b within 1e-4 on every scale, the trees within 1e-5 of the scale on GARCH-t and on the model, and the pair of r169's result file within 0.002 points and 0.02 in the statistic on every scale. On the model with a leverage term the trees are fitted to the scale as stored, in single precision, and are not r169's bit for bit; the size of that is the last figure: %s" % json.dumps(CHK))
        # the yearly scales, and the experiment on them
        EST = {}; EXP = {"what is compared": "the data against a world in which every return dated in the scored year or later is changed; everything fitted for that year must be bit-identical", "pooled forms: fits compared": 0, "trees: fits compared": 0, "yearly scales: years compared": []}
        if YEARLY:
            if REUSE and os.path.exists(SCALES):
                SS = np.load(SCALES); assert int(SS["n"]) == n and sorted(SS["years"].tolist()) == sorted(YEARS) and sorted(SS["proof"].tolist()) == sorted(set(PROOF_YEARLY) & set(YEARS)), "the stored yearly scales are those of another run"
                for Y in YEARS:
                    for W in ([0, Y] if Y in PROOF_YEARLY else [0]):
                        for l in LABS: G["YS"][(Y, l, W)] = (SS["mu_%d_%s_%d" % (Y, l, W)], SS["sig_%d_%s_%d" % (Y, l, W)], SS["nu_%d_%s_%d" % (Y, l, W)])
                        EST[(Y, W)] = {k.split("|", 1)[1]: SS[k] for k in SS.files if k.startswith("est_%d_%d|" % (Y, W))}
                lg("the yearly scales read from %s" % ("a temporary folder" if MAXN else os.path.relpath(SCALES, ROOT)))
            else:
                import r127_common_level as C7, r157_model_with_a_leverage_term as L7   # imported here, before the worker processes are started, because both compile a filter
                ALIB = C7._lib(); Clockf = lambda y_, te_: C7.clock_factory(ALIB, y_, nid, dd, typ, te_, 0.01, 100.0); SV = {"n": np.array(n), "years": np.array(YEARS), "proof": np.array(sorted(set(PROOF_YEARLY) & set(YEARS)))}
                with Pool(NW) as pool:
                    for Y in YEARS:
                        for W in ([0, Y] if Y in PROOF_YEARLY else [0]):
                            sc, est = yearly_scales(Y, W, pool, Clockf); EST[(Y, W)] = est; SV.update({"est_%d_%d|%s" % (Y, W, k): v for k, v in est.items()})
                            for l in LABS: G["YS"][(Y, l, W)] = sc[l]; SV.update({"mu_%d_%s_%d" % (Y, l, W): sc[l][0], "sig_%d_%s_%d" % (Y, l, W): sc[l][1], "nu_%d_%s_%d" % (Y, l, W): sc[l][2]})
                            lg("scales estimated on rows before %d%s" % (Y, " (returns from %d on changed)" % W if W else ""))
                            if (Y, W) == (Y0, 0): INFO["rep"] = reproduced()
                np.savez(SCALES, **SV); lg("the yearly scales stored in %s" % ("a temporary folder" if MAXN else os.path.relpath(SCALES, ROOT)))   # licensed returns are behind the rows: they stay in data/
            for l in LABS: assert all(np.isfinite(G["YS"][k][1]).all() and (G["YS"][k][1] > 0).all() for k in G["YS"] if k[1] == l), "a yearly scale is not finite and positive"
            if "rep" not in INFO: INFO["rep"] = reproduced()
            INFO["the scales estimated on the rows before 2016 against the stored scales: relative difference in variance on scored rows, 99th percentile (99.9th for the model with a leverage term)"] = INFO.pop("rep")
            for Y in [Y for Y in YEARS if Y in PROOF_YEARLY]:
                a_, b_ = EST[(Y, 0)], EST[(Y, Y)]; pre_ = yr < Y; assert set(a_) == set(b_); bad = [k for k in a_ if not same(a_[k], b_[k])] + ["scale " + l for l in LABS if not (same(G["YS"][(Y, l, 0)][1][pre_], G["YS"][(Y, l, Y)][1][pre_]) and same(G["YS"][(Y, l, 0)][0], G["YS"][(Y, l, Y)][0]) and same(G["YS"][(Y, l, 0)][2], G["YS"][(Y, l, Y)][2]))]
                assert not bad, "the experiment fails for the yearly scales of %d: %s change when returns from %d on are changed" % (Y, bad, Y); assert not any(same(G["YS"][(Y, l, 0)][1][~pre_], G["YS"][(Y, l, Y)][1][~pre_]) for l in LABS), "the experiment has no force: the scales of the scored years did not change"; EXP["yearly scales: years compared"].append(Y)
            lg("the experiment on the yearly scales: every estimated number and every scale before the scored year bit-identical for %s" % EXP["yearly scales: years compared"])
        # the pooled forms: every window, and the experiment on every one of them
        units = [("stored", sch, Y) for sch in ("expanding", "rolling") for Y in YEARS] + ([("yearly", "expanding", Y) for Y in YEARS] if YEARLY else [])
        jl = [(o_, Y, l, 0) for o_ in (("stored", "yearly") if YEARLY else ("stored",)) for Y in YEARS for l in LABS if (o_, Y) != ("stored", Y0)]; jp = [("stored", Y, l, Y) for Y in YEARS for l in LABS] + ([("yearly", Y, l, Y) for Y in YEARS if Y in PROOF_YEARLY for l in LABS] if YEARLY else [])
        LI.update(run_pool(light, mix(sorted(jl + jp, key=lambda j: -j[1])), min(NW, 6), "the rule and the pooled quantiles, data and changed worlds", cost_l))
        for (o_, Y, l, W) in jp:
            for sch in SCHEMES[o_]:
                a_, b_ = LI[(o_, Y, l, 0)][sch], LI[(o_, Y, l, W)][sch]; bad = [k for k in ("b", "lbar", "c", "qP", "qR", "n", "first", "last", "dig") if not (same(a_[k], b_[k]) if isinstance(a_[k], np.ndarray) else a_[k] == b_[k])]
                assert not bad, "the experiment fails: %s of the %s window for %d on %s (%s scales) change when returns from %d on are changed" % (bad, sch, Y, l, o_, W); assert a_["tdig"] != b_["tdig"] and a_["leak"] != b_["leak"], "the experiment has no force for %d on %s" % (Y, l); EXP["pooled forms: fits compared"] += 1
        lg("the experiment on the rule and the pooled quantiles: %d fits bit-identical, and in each the inputs of the scored year and a quantile allowed that year do change" % EXP["pooled forms: fits compared"])
        jt = [(o_, sch, Y, l, li, 0, 0) for (o_, sch, Y) in units for l in LABS for li in (0, 1) if (o_, sch, Y) != ("stored", "expanding", Y0)]   # the fit on the stored scales before 2016 is done already
        jq = [(o_, sch, Y, l, li, Y, 0) for (o_, sch, Y) in units for l in LABS for li in (0, 1) if (o_ == "yearly" and Y in PROOF_YEARLY) or (o_ == "stored" and (PROOF == "all" or (l == "L" and li == 0)))]
        TR.update(run_pool(trees, mix(sorted(jt + jq, key=lambda j: -LI[(j[0], j[2], j[3], 0)][j[1]]["n"])), NW, "the trees, data and changed worlds", cost_t))
        for j in jq:
            a_, b_ = TR[j[:5] + (0, 0)], TR[j]; assert a_[1] == b_[1] and a_[2] == b_[2], "the experiment fails: the trees of %s change when returns from %d on are changed" % (str(j[:5]), j[5]); EXP["trees: fits compared"] += 1
        lg("the experiment on the trees: %d fits bit-identical (iterations, predictions at fixed points and on every seventh estimation row)" % EXP["trees: fits compared"])
        # every forecast on the scored rows, stored before anything is scored
        SAVE = {"nid": nid[te].astype(np.int32), "d": dd[te].astype(np.int32), "years": np.array(SY), "fitted": np.array(YEARS), "arms": np.array(ARML)}; yi = {Y: yrt == Y for Y in SY}
        for arm in ARML:
            o_, sch = ("yearly", "expanding") if arm in ("yearly", "fixed2") else ("stored", "rolling" if arm == "rolling" else "expanding"); own = o_ == "yearly"
            for l in LABS:
                f = np.full(nte, np.nan, np.float32); qP = np.full((len(SY), 2), np.nan); qR = qP.copy(); bb = np.full((len(SY), 7), np.nan); it = np.full((len(SY), 2), np.nan); nr = np.full(len(SY), np.nan); span = np.full((len(SY), 2), np.nan); zq = [np.full(nte, np.nan, np.float32) for _ in AL]; ms = 0
                mu_, sc_, nu_ = (np.full(nte, np.nan) for _ in range(3)) if own else (x[te] for x in SCL[l])
                for Y in SY:
                    Yf = Y0 if arm in ("fixed", "fixed2") else Y
                    if Y not in YEARS: continue
                    r_ = LI[(o_, Yf, l, 0)][sch]; whole = (sch, Yf) == ("expanding", Y0); k = yi[Y]; i = Y - Y0; f[k] = r_["f"][k] if whole else r_["f"]; qP[i], qR[i], bb[i], nr[i], span[i] = r_["qP"], r_["qR"], r_["b"], r_["n"], (r_["first"], r_["last"]); ms += int(r_["mis"][k].sum() if whole else r_["mis"].sum())
                    for li in (0, 1): t_ = TR[(o_, sch, Yf, l, li, 0, 0)]; zq[li][k] = t_[0][k] if whole else t_[0]; it[i, li] = t_[1]
                    if own: m_s, s32, n_s = G["YS"][(Yf, l, 0)]; mu_[k] = m_s[nid[te][k]]; sc_[k] = s32[te][k].astype(float); nu_[k] = n_s[nid[te][k]]
                SAVE.update({"f_%s_%s" % (arm, l): f, "qP_%s_%s" % (arm, l): qP, "qR_%s_%s" % (arm, l): qR, "b_%s_%s" % (arm, l): bb, "iter_%s_%s" % (arm, l): it, "n_%s_%s" % (arm, l): nr, "span_%s_%s" % (arm, l): span, "miss_%s_%s" % (arm, l): np.array(ms)})
                for li in (0, 1): SAVE["T_%s_%s_%d" % (arm, l, li)] = (mu_ + sc_ * zq[li].astype(float)).astype(np.float32)
                if own: SAVE.update({"mu_%s_%s" % (arm, l): mu_.astype(np.float32), "sig_%s_%s" % (arm, l): sc_.astype(np.float32), "nu_%s_%s" % (arm, l): nu_.astype(np.float32)})
                if arm == "fixed":
                    for li in (0, 1): t_ = TR[("stored", "expanding", Y0, l, li, 0, 1)]; SAVE["T_seed1_%s_%d" % (l, li)] = np.where(np.isin(yrt, YEARS), mu_ + sc_ * t_[0].astype(float), np.nan).astype(np.float32); SAVE["iter_seed1_%s_%d" % (l, li)] = np.array(t_[1])
        if YEARLY: SAVE.update({"est_%d_%s" % (Y, k): EST[(Y, 0)][k] for Y in YEARS for k in ("m_p5", "m_k5", "m_med", "L_p5", "L_k5", "L_med")})
        SAVE["info"] = np.array(json.dumps({"checks": INFO, "experiment": EXP})); np.savez_compressed(ROWS, **SAVE); lg("every forecast stored in %s before scoring (%d arrays)" % (os.path.relpath(ROWS, ROOT) if not MAXN else "a temporary folder", len(SAVE))); del SAVE, LI, TR, G["FE"]
    # ---- scoring: everything below is computed from the stored rows
    if not os.path.exists(ROWS): sys.exit("r177 stops: %s is missing; run without R177_SCORE_ONLY first." % os.path.relpath(ROWS, ROOT))
    S7 = np.load(ROWS); assert same(S7["nid"], nid[te].astype(np.int32)) and same(S7["d"], dd[te].astype(np.int32)), "the stored rows are not the rows of this universe"; ARML = [str(a) for a in S7["arms"]]; FIT = [int(v) for v in S7["fitted"]]; info = json.loads(str(S7["info"]))
    yt, ddt = y[te], dd[te]; days = np.unique(ddt); nd = len(days); dpos = np.searchsorted(days, ddt); dday = days.astype("datetime64[D]"); dyr = dday.astype("datetime64[Y]").astype(int) + 1970; scored = np.isin(yrt, FIT)
    dcr = (dday >= np.datetime64("2020-02-01")) & (dday <= np.datetime64("2020-04-30")); med = pd.Series(np.abs(yt)).groupby(dpos).median().values; sgn = pd.Series(yt).groupby(dpos).median().values; fall = sgn < 0; late = dyr >= 2021; th1, th5 = (float(v) for v in np.quantile(med[late], [0.99, 0.95])) if late.any() else (np.inf, np.inf); s1 = late & (med > th1); s5 = late & (med > th5); sn = s1.copy(); sn[1:] |= s1[:-1]; sn &= late   # med: the size of the market's move on a day, the median over stocks of the absolute return; sgn: its direction, the median over stocks of the return; a broad fall is a day on which sgn is below zero. Returns only: no forecast enters a set of days
    SETS = [("stress days after 2020: top 1%", s1), ("stress days after 2020: top 1% and the next trading day", sn), ("stress days after 2020: top 5%", s5), (HEAD, s5 & fall), ("stress days after 2020: top 5%, broad rallies", s5 & ~fall), ("stress days after 2020: top 1%, broad falls", s1 & fall), ("stress days after 2020: top 1%, broad rallies", s1 & ~fall)]   # sets of scattered days: their statistic on daily means has no lag term
    DAYSETS = [("all days", np.ones(nd, bool), LAGS), ("the crash (February to April 2020)", dcr, LAGS), ("outside the crash", ~dcr, LAGS)] + [(str(Y), dyr == Y, LAGS) for Y in SY] + [("2021 to 2024", late, LAGS)] + [(k, m_, 0) for k, m_ in SETS] + [("2021 to 2024 without the top 5%", late & ~s5, LAGS)]
    PER = [(k, np.flatnonzero(dm_[dpos] & scored), lg_) for k, dm_, lg_ in DAYSETS]; PER = [(k, ix, np.bincount(dpos[ix], minlength=nd), lg_) for k, ix, lg_ in PER if len(ix)]; CN = counts(nd, min(BLOCK, nd), NB, np.random.default_rng(0)); SUB = ("all days", "the crash (February to April 2020)", "outside the crash", "2021 to 2024", "stress days after 2020: top 1%", "stress days after 2020: top 5%", HEAD, "stress days after 2020: top 5%, broad rallies")
    IX0 = [ix for k, ix, c, lg_ in PER if k == str(Y0)][0]; SHARE = "pct of the stored GARCH-t's loss over all scored days, at 2.5% and at 1%"; PCT = "in pct of the stored GARCH-t's loss on the period's own rows"; CAPI = int(C.HGB["max_iter"])
    def cell(v, ix, c, tot, lags=LAGS):   # points; statistic on daily means over the subset's rows (ten lags for a run of days, no lag term for scattered days); statistic on daily sums over all scored days; 5th and 95th percentile of the points over the bootstrap draws
        ds = np.bincount(dpos[ix], weights=v[ix], minlength=nd); ok = c > 0; a_ = nw(ds[ok] / c[ok], lags, LEAST if lags else LEAST0); b_ = nw(ds); bt = (100 * ds / tot) @ CN.T
        return [R(100 * ds.sum() / tot), (R(a_, 2) if math.isfinite(a_) else None), (R(b_, 2) if math.isfinite(b_) else None), [R(np.quantile(bt, 0.05)), R(np.quantile(bt, 0.95))]]
    OUT = {"universe": "the 1,830 stocks and rows of r116, scored 2016-2024; the fixed arm is r169's design, the others fit the pooled forms (and in one arm the scales) again at the end of each year", "option": ("the arms on the stored scales and the two arms on scales estimated again (R177_YEARLY_SCALES=1)" if "yearly" in ARML else "the arms on the stored scales (the default run)"), "predictions_written_before_run": "see the script header", "stocks": N, "stock-days scored": int(scored.sum()), "scored days": int(nd), "arms": {SHOW[a]: ARMS[a] for a in ARML}, "each refitted arm is set against": {SHOW[a]: SHOW[BASE[a]] for a in ARML if a in BASE},
           "signs": "A less B, or A ahead of B: the loss of B minus the loss of A, so positive means A has the lower loss. Points are points of the stored GARCH-t's loss over all scored days at the same level.",
           "cells": "each cell is [points, statistic on daily means over the rows of the subset, statistic on daily sums over all scored days, [5th, 95th percentile of the points over %d circular-block draws of days, blocks of %d, seed 0]]. The statistic on daily sums has Bartlett weights on %d lags. The statistic on daily means has the same lags for a period of days that follow one another, and is given if the period has at least %d days; for a set of scattered stress days it has no lag term and is given if the set has at least %d days. Either statistic is null where the days are too few or the estimate of the variance is not positive. A cell that is zero by construction holds a sentence in place of numbers." % (NB, BLOCK, LAGS, LEAST, LEAST0),
           "zero by construction": "for 2016 the expanding arm is the fixed arm and the arm with yearly scales is 'fixed, scales estimated again' (the same fit on the same rows), so every comparison of the two is zero whatever the data; those cells say so, each is checked to be exactly zero, and 'all days' of such a comparison rests on the eight years from 2017",
           "small sets": "points are points of the nine-year loss, so on a short set they are bounded by the set's share of that loss, which 'days' gives; the statistic on daily sums of a series that is zero outside k days cannot exceed about the square root of k in size; '%s' gives every comparison in percent of the stored GARCH-t's loss on the period's own rows" % PCT,
           "slopes, how to read": "d/dw of the loss of w T + (1 - w) R, points per unit weight, in the same cell layout. At w = 0 a negative slope means that weight on the trees lowers the rule's loss (the rule does not contain the trees). At w = 1 a positive slope means that weight on the rule lowers the trees' loss (the trees do not contain the rule).",
           "days": {k: {"days": int((c > 0).sum()), "stock-days": int(len(ix)), "lags of the statistic on daily means": lg_} for k, ix, c, lg_ in PER}, "stress days after 2020": {"rule": "days of 2021-2024 on which the median over stocks of the absolute return is above its 99th (95th) percentile over the days of 2021-2024; a broad fall is such a day on which the median over stocks of the return is below zero, a broad rally one on which it is not; no forecast is used", "the headline stress set": HEAD, "broad falls and broad rallies among the top 1%, among the top 5%": [[int((s1 & fall).sum()), int((s1 & ~fall).sum())], [int((s5 & fall).sum()), int((s5 & ~fall).sum())]], "the top-1% dates that are broad falls": [str(d_) for d_ in dday[s1 & fall]], "thresholds, 99th and 95th percentile": [R(th1, 5), R(th5, 5)], "largest daily median absolute return: 2021 to 2024, the crash": [R(med[late].max(), 5) if late.any() else None, R(med[dcr].max(), 5) if dcr.any() else None], "days of the crash above the 99th-percentile threshold, of its days": [int((med[dcr] > th1).sum()), int(dcr.sum())], "the top-1% dates": [str(d_) for d_ in dday[s1]]},
           "checks before scoring": info["checks"], "the experiment": info["experiment"], "the rule's terms": RULE, "cap on the iterations of a fit of the trees (r169's setting)": CAPI, "fits": {}}
    yix = yrt - Y0
    for l in LABS:
        ft = {}
        for arm in ARML: it_ = S7["iter_%s_%s" % (arm, l)]; it_ = it_[:1] if arm in ("fixed", "fixed2") else it_[np.isfinite(it_[:, 0])]; ft[SHOW[arm]] = {"fits of the trees that ended at the cap on iterations, and fits counted (a fixed arm has two, at 2.5% and 1%; a refitted arm two for each scored year)": [int((it_ == CAPI).sum()), int(it_.size)], "rows in the window, by scored year": {str(Y): (int(v) if np.isfinite(v) else None) for Y, v in zip(SY, S7["n_%s_%s" % (arm, l)])}, "first and last calendar year of the window": {str(Y): ([int(v[0]), int(v[1])] if np.isfinite(v[0]) else None) for Y, v in zip(SY, S7["span_%s_%s" % (arm, l)])}, "the rule's coefficients, by scored year": {str(Y): ([R(x, 4) for x in v] if np.isfinite(v[0]) else None) for Y, v in zip(SY, S7["b_%s_%s" % (arm, l)])},
                                      "pooled quantile of z at 2.5% and 1%, plain and after the rule, by scored year": {str(Y): ([R(x, 4) for x in list(p) + list(q)] if np.isfinite(p[0]) else None) for Y, p, q in zip(SY, S7["qP_%s_%s" % (arm, l)], S7["qR_%s_%s" % (arm, l)])}, "iterations of the trees at 2.5% and 1%, by scored year": {str(Y): ([int(x) for x in v] if np.isfinite(v[0]) else None) for Y, v in zip(SY, S7["iter_%s_%s" % (arm, l)])}, "scored rows where an input is missing (the rule is switched off there)": int(S7["miss_%s_%s" % (arm, l)])}
        ft["fixed, second seed"] = {"iterations of the trees at 2.5% and 1%": [int(S7["iter_seed1_%s_%d" % (l, li)]) for li in (0, 1)]}; OUT["fits"][NM[l]] = ft
    if "yearly" in ARML: OUT["the scales estimated again: theta, phi, rho, gamma, lambda, kappa_1 and the median alpha, leverage term, beta and degrees of freedom of the daily clocks, by scored year"] = {NM[l]: {str(Y): [R(x, 5) for x in list(S7["est_%d_%s_p5" % (Y, l)]) + list(S7["est_%d_%s_k5" % (Y, l)]) + list(S7["est_%d_%s_med" % (Y, l)])] for Y in FIT} for l in ("m", "L")}
    for li, a in enumerate(AL):
        gq = SCL["g"][0][te] + SCL["g"][1][te] * M.tq(a, SCL["g"][2][te]); LG = M.pin(yt, gq, a); tot = float(LG[scored].sum()); o = {}; per = lambda v: {k: cell(v, ix, c, tot, lg_) for k, ix, c, lg_ in PER}; LGP = {k: float(LG[ix].sum()) for k, ix, c, lg_ in PER}; own = lambda v: {k: R(100 * v[ix].sum() / LGP[k]) for k, ix, c, lg_ in PER}   # own: in percent of the stored GARCH-t's loss on the period's own rows
        for k in LGP: OUT["days"][k].setdefault(SHARE, []).append(R(100 * LGP[k] / tot))
        for l in LABS:
            Q = {}; L = {}; MS = {}
            for arm in ARML:
                MS[arm] = mu_, sc_, nu_ = tuple(S7["%s_%s_%s" % (k, arm, l)].astype(float) for k in ("mu", "sig", "nu")) if arm in ("yearly", "fixed2") else tuple(x[te] for x in SCL[l]); f = S7["f_%s_%s" % (arm, l)].astype(float); qP = S7["qP_%s_%s" % (arm, l)][yix, li]; qR = S7["qR_%s_%s" % (arm, l)][yix, li]
                Q[arm] = {"T": S7["T_%s_%s_%d" % (arm, l, li)].astype(float), "R": mu_ + sc_ * np.exp(f) * qR, "P": mu_ + sc_ * qP, "O": mu_ + sc_ * M.tq(a, np.where(scored, nu_, 5.0))}; assert all(np.isfinite(q[scored]).all() for q in Q[arm].values()), "a stored forecast is not finite: %s on %s" % (arm, l)
                L[arm] = {k: np.where(scored, M.pin(yt, np.where(scored, q, 0.0), a), 0.0) for k, q in Q[arm].items()}
            Q["seed"] = {"T": S7["T_seed1_%s_%d" % (l, li)].astype(float)}; L["seed"] = {"T": np.where(scored, M.pin(yt, Q["seed"]["T"], a), 0.0)}; REF_ = [x for x in ARML if x in BASE]; F = L["fixed"]; pair = lambda A: L[A]["R"] - L[A]["T"]; vs = lambda A: "%s less %s" % (SHOW[A], SHOW[BASE[A]]); by = lambda fn, arms=ARML: {SHOW[A]: fn(A) for A in arms}; gain = lambda A, k: L[A]["P"] - L[A][k]; own_ = lambda A, k: L[BASE[A]][k] - L[A][k]
            def ref(fn, how=per, arms=None):   # a comparison of each refitted arm with its fixed arm, by period. For 2016 the expanding arm and the arm with yearly scales are their fixed arms: the difference is checked to be exactly zero and the cell says so
                o_ = {}
                for A in (arms or REF_):
                    v = fn(A); o_[vs(A)] = how(v)
                    if A != "rolling": assert not v[IX0].any(), "%s in %d is not zero" % (vs(A), Y0); o_[vs(A)][str(Y0)] = ZERO
                return o_
            CMP = {"the pair, refitted less fixed": lambda A: pair(A) - pair(BASE[A]), "the trees, refitted ahead of fixed": lambda A: own_(A, "T"), "the rule with one pooled quantile, refitted ahead of fixed": lambda A: own_(A, "R"), "one pooled quantile, refitted ahead of fixed": lambda A: own_(A, "P"),
                   "the trees ahead of one pooled quantile, refitted less fixed": lambda A: gain(A, "T") - gain(BASE[A], "T"), "the rule ahead of one pooled quantile, refitted less fixed": lambda A: gain(A, "R") - gain(BASE[A], "R")}   # the last two are each side's own change net of the pooled quantile's own change
            e = {"the pair (the trees less the rule with one pooled quantile), by arm": by(lambda A: per(pair(A)))}; e.update({k: ref(fn) for k, fn in CMP.items()})
            e.update({"the trees ahead of one pooled quantile, by arm": by(lambda A: per(gain(A, "T"))), "the rule ahead of one pooled quantile, by arm": by(lambda A: per(gain(A, "R"))),
                 "slope of the loss at w = 0 (weight on the trees added to the rule), by arm": by(lambda A: per(np.where(scored, ((yt <= Q[A]["R"]) - a) * (Q[A]["T"] - Q[A]["R"]), 0.0))), "slope of the loss at w = 1 (all weight on the trees), by arm": by(lambda A: per(np.where(scored, ((yt <= Q[A]["T"]) - a) * (Q[A]["T"] - Q[A]["R"]), 0.0))),
                 "the trees of the fixed arm with a second seed, ahead of the first seed": per(F["T"] - L["seed"]["T"]), "the pair of the fixed arm with the second seed's trees": per(F["R"] - L["seed"]["T"]),
                 "gain over the stored GARCH-t, pct of its loss, with the two statistics: the trees (T), the rule with one pooled quantile (R), one pooled quantile (P), the scale's own Student-t (O)": by(lambda A: {k: cell(LG * scored - L[A][k], PER[0][1], PER[0][2], tot)[:3] for k in "TRPO"}),
                 "breach, pct: the trees, the rule with one pooled quantile": by(lambda A: {k: [R(100 * (yt <= Q[A]["T"])[ix].mean(), 2), R(100 * (yt <= Q[A]["R"])[ix].mean(), 2)] for k, ix, c, lg_ in PER if k in SUB}),
                 PCT: dict({"the pair, by arm": by(lambda A: own(pair(A)))}, **{k: ref(fn, own) for k, fn in CMP.items()})})
            if "yearly" in ARML: e["the scale's own Student-t quantile: estimated again each year ahead of estimated once on the rows before 2016; estimated once by these routines ahead of the stored scale's"] = [ref(lambda A: own_(A, "O"), arms=["yearly"])[vs("yearly")], per(F["O"] - L["fixed2"]["O"])]; e["the pair, fixed with the scales estimated again less fixed on the stored scales"] = per(pair("fixed2") - pair("fixed"))
            lr = {}
            for A in ARML:
                mu_, sc_ = MS[A][:2]; zT, zR = (Q[A]["T"] - mu_) / sc_, (Q[A]["R"] - mu_) / sc_; okq = scored & (zT < 0) & (zR < 0); lq = np.where(okq, np.log(np.where(okq, zT / zR, 1.0)), 0.0)
                lr[SHOW[A]] = {k: R(lq[ix].sum() / max(int(okq[ix].sum()), 1), 4) for k, ix, c, lg_ in PER if k in SUB}; lr[SHOW[A]]["scored rows left out because a quantile is not below the mean"] = int((scored & ~okq).sum())
            e["mean log of the trees' quantile over the rule's, both from the mean in units of the scale (negative: the trees' quantile is the narrower)"] = lr; o[NM[l]] = e
        OUT["level %g%%" % (100 * a)] = o
    lv = list(walk(OUT)); nnum = sum(v is not None for _, v in lv); bad = [" | ".join(p) for p, v in lv if v is not None and not math.isfinite(v)]; empty = sum(v is None for _, v in lv); txt = json.dumps(OUT, indent=1)
    DEST = TMP.name if MAXN else OUTD; os.makedirs(DEST, exist_ok=True); ex = info["experiment"]
    with open(os.path.join(DEST, "universe%s.json" % SUF), "w") as fh: fh.write(txt)   # the result is written first; the assertion on the walk is the last line
    if MAXN: lg("code test on %d stocks, scored years %s, arms %s: the result holds %d numbers, all finite %s, and %d empty cells (a statistic on too few days or with no positive variance, or a year not fitted); the experiment compared %d fits of the pooled forms, %d fits of the trees and the yearly scales of %s; rows and result were written to a temporary folder and are gone; no score is printed" % (N, FIT, ARML, nnum, not bad, empty, ex["pooled forms: fits compared"], ex["trees: fits compared"], ex["yearly scales: years compared"])); TMP.cleanup()
    else: lg("wrote results/paper/diagnostics/r177/universe%s.json (%d numbers, all finite %s; %d empty cells)" % (SUF, nnum, not bad, empty))
    assert not bad, "numbers that are not finite: %s" % bad[:20]
