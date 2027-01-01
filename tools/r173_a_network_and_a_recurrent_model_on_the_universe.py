# r173: learners a specialist would accept, on the ladder of r169. Tuned trees and two-stage trees, a feed-forward
# network, recurrent networks that read 21, 63 and 252 days, one pooled recurrent network on raw returns with a
# Gaussian scale, and learners that are handed the model's announcement information.
#
# The question. When a machine-learning model improves a tail-risk forecast, what has it learned, and how much of
# its advantage is left once a conventional model has the same information and its known faults are repaired?
# r169 and r175 answer for one learner: pooled boosted trees of depth three on five summaries of past returns that
# reach back 21 days, never tuned, set against a log-linear rule on the same five inputs. On the best conventional
# scale the two have the same loss over 2016 to 2024, the trees lead by 0.4 points outside February to April 2020
# and give that back in those three months, and the rule does not contain the trees. An answer that rests on one
# untuned learner with a memory of a month says little about learners in general, and five things stand between
# it and that wider statement. Each is a part of this script.
#   (1) Tuning and form of the trees. The trees were never tuned and they fit the quantile directly. Trees tuned
#       inside the estimation sample, and trees that fit the scale and leave the tail to one pooled quantile, show
#       whether the remainder belongs to these settings or to this way of using trees.
#   (2) Another family. A feed-forward network on the same five inputs shows whether the answer belongs to trees.
#   (3) Memory. A recurrent network reads the standardised returns day by day and makes its own summaries. With
#       21 days it has the information of the five inputs and little more; with 63 and 252 days it can see the
#       quarterly spacing of large moves, which no summary of a month can. Whether a learner without the date
#       finds the schedule in the returns is shown by its breach rate on reaction days, which is reported for
#       every forecast.
#   (4) The published design. The published results that are hardest to set beside this paper's are for pooled
#       recurrent networks: one network fitted to thousands of stocks at once, which reads each stock's last 252
#       daily returns and gives a Gaussian variance, compared with Gaussian GARCH-family models fitted stock by
#       stock, with no scheduled date on either side. Liu, Tran, Wang, Gerlach and Kohn (2026) report that such a
#       network has a lower quantile loss at 1% and 2.5% than the best GARCH-family model fitted stock by stock, and
#       that the same network fitted stock by stock is worse than GARCH. By my arithmetic on the tables of their
#       preprint the difference is some 13% to 14%. I have not read the printed article, so that figure is the
#       preprint's and mine, it is quoted nowhere as theirs, and no threshold below depends on it.
#       A network of that kind is fitted here to the 1,830 stocks, and its lead over Gaussian GARCH fitted stock
#       by stock is placed on the ladder: how much of it a Student-t tail takes, how much the date, how much a
#       leverage term and the rule, and what is left.
#   (5) Equal announcement information. The learner "with the date" has so far had three calendar inputs, where
#       the model has each firm's announcement history through its announcement variance. A learner that is also
#       given the model's announcement multiple for the day and the days to the next report is set against the
#       model and against the model with the rule.
# In every part a learner is set against a partner, and beside each pair the result file says what the partner
# is and how its inputs and its pooling compare with the learner's.
#
# Design. Universe, split, rows, scales, the five inputs, the rule, the unit and the kinds of day are r169's:
# 1,830 stocks, everything estimated on days before 2016 and scored on 2016 to 2024; the scales are g (GARCH-t, no
# date), m (the model) and L (the model with a leverage term, read from the rows r169 stores); z is the return
# less the scale's mean, over the scale. The five inputs of day t are the log scale, yesterday's z, the mean |z|
# of the last 5 days, the standard deviation of z over the last 21 and the share of down days in the last 5.
# "The rule" is the scale times exp(x'b), with b from one least-squares regression of the floored log|z| on those
# inputs over all stock-days before 2016, followed by one pooled quantile; it is fitted again here and must
# equal r169's stored one.
# The learners. Each is one fit for all stocks and has no number per stock beyond the scale it stands on.
#   trees               r169's: boosted trees for the quantile of z on the five inputs with r140's settings (depth
#                       3, 250 iterations, learning rate 0.06, scikit-learn's default early stopping on a random
#                       tenth of the rows), one fit per level. On g, m and L they are read from r169's stored
#                       rows; on the rungs r169 does not have they are fitted here with the same settings.
#   tuned trees         the same trees with early stopping off and a grid of sixty settings: depth 2, 3 or 5,
#                       learning rate 0.03 or 0.06, and 50 to 500 iterations in steps of 50 (r140's depth, rate
#                       and number of iterations are among them). Every setting is fitted on the rows before
#                       2014 and scored on 2014 and 2015; the one with the lowest quantile loss there is fitted
#                       again on every row before 2016. One choice for each scale and level.
#   two-stage trees     the rule with trees in place of its regression: trees with r140's settings fitted by
#                       squared loss to the floored log|z|, used as a multiplier of the scale, then one pooled
#                       quantile of z over that multiplier. They can move the scale and cannot bend the tail.
#   network             a feed-forward network, two layers of 32 rectified units, on the five inputs.
#   recurrent network   one LSTM layer of 16 units reads the stock's last S values of z in order, S being 21, 63
#   reading S days      or 252; its last state is joined with the log-scale input of the day (and the calendar
#                       inputs of the rung, if any) and passed through one layer of 16 rectified units. It is a
#                       hybrid: the conventional recursion gives the scale that divides the returns it reads and
#                       multiplies its quantile, and the level of that scale is an input. It has no summary of
#                       the S days and must make its own.
#   Gaussian recurrent  one LSTM layer of 32 units reads the stock's last 252 raw returns in order (in units of the
#   network on 252      pooled standard deviation of returns before 2016), and a linear layer on its last state
#   raw returns         gives the log variance of the day's return. No conventional model stands under it, it has
#                       no number per stock, and the mean is zero. It is fitted by the Gaussian likelihood and
#                       scored as VaR twice: with the Gaussian quantile, and with the pooled quantile of its own
#                       standardised returns before 2016. This is the kind of design of the pooled-network
#                       papers (one network for all stocks, a year of raw returns, a Gaussian scale, a Gaussian
#                       likelihood); the sizes, the rows, the single fit that is never updated and the way it
#                       is trained are this script's, and it is not a replication of any one paper.
# The quantile networks give the 2.5% and the 1% quantile of z together, the second as the first less a positive
# amount, so the two cannot cross. Their inputs enter as the log scale, asinh of yesterday's z, the logs of the
# mean |z| and of the standard deviation of z (both floored at 0.05, as in the rule) and the share of down days;
# the sequence is asinh of z. Every input is centred and scaled with its mean and standard deviation over the
# stock-days before 2016 that enter the fit, and a missing input is set to that mean.
# The rungs.
#   g     GARCH-t's scale, inputs from past returns only
#   gc    the same with r140's three calendar inputs: scheduled reaction day, the day after, and trading days
#         since the stock's last reaction day, capped at 63. This is r140's calendar rung (on r140's trees the
#         calendar inputs were worth 6.5 points).
#   ga    the same with two more inputs: trading days to the stock's next scheduled reaction day, capped at 10,
#         and the log of the model's announcement multiple for the day (the model's variance for the day over
#         its ordinary variance: zero on an ordinary day, the firm's announcement variance relative to its
#         ordinary variance on a reaction day, the common multiple on the day after). With them the learner has
#         the announcement information that the model has, on a scale that does not.
#   m, L  the model's scale and the scale of the model with a leverage term, inputs from past returns only,
#         as for r169's trees
#   mo,   the same two scales with the square root of the ordinary variance in the log-scale input. This is the
#   Lo    fault r169 found, stated here because every learner on m and L inherits it. On m and L the first input
#         is the log of the full scale, which on a scheduled day includes the announcement variance. The rule's
#         coefficient on it is negative, so the rule treats a scheduled day as a day of high ordinary volatility
#         and narrows the quantile there, and the trees do the same (r169: on L the breach rate on reaction days
#         at 2.5% is 2.57% for the scale's own quantile, 3.21% with the rule and 3.36% with the trees). The breach
#         rate on reaction days is reported for every learner on m and L. On mo and Lo the input is the ordinary
#         variance for the learner, for the rule and for the trees alike; the scale that divides the return and
#         multiplies the quantile stays the full one. The change also takes from both sides the sight of the
#         date that the first input gave, so it is not only a repair.
# The network and the recurrent network reading 21 days are on all seven rungs; the recurrent networks reading
# 63 and 252 days, the tuned trees and the two-stage trees are on g, m and L; r169's trees are fitted here on gc,
# ga, mo and Lo. Two things are assumed on the calendar rungs. The reaction day is taken as it turned out to be,
# as for every date-aware forecast of this paper. And days to the next reaction day read the calendar up to ten
# trading days ahead, which is more than the paper assumes elsewhere (that the day is known the evening before).
#
# How the networks are fitted. The loss of a quantile learner is the quantile loss of z at the two levels, each
# divided by the loss of the pooled quantile before 2016 so that the levels weigh the same, unweighted over
# stock-days as for the trees; that of the Gaussian network is the Gaussian log-likelihood with zero mean. The
# output layer starts at zero, so a fit starts from the pooled quantiles (or the pooled variance). Adam, batches
# drawn without replacement from a fresh random order at each pass, the last incomplete batch of a pass left
# out, the learning rate multiplied by a constant after each pass, and in the recurrent fits the gradient norm
# clipped at 1. The sizes, with batch, first learning rate, its multiplier by pass and the passes allowed:
#   network                              4,096   0.002   0.75   12
#   recurrent network reading 21 days    4,096   0.003   0.6     6
#   recurrent network reading 63 days    2,048   0.003   0.7     8
#   recurrent network reading 252 days   1,024   0.003   0.8    12
#   Gaussian recurrent network           1,024   0.003   0.8    12
# A recurrent fit uses the estimation rows that have as many earlier rows of the same stock as its sequence is
# long, so that no sequence is padded (every stock has at least 1,578 rows before 2016).
# The subsample of rows in the long fits. A pass of the network and of the 21-day recurrent network reads every
# row. A pass of the 63-day one reads a random third of the rows, and a pass of the 252-day ones, the Gaussian
# network included, a random twelfth, drawn afresh at each pass, because a row costs in proportion to the length
# of its sequence and the fits run on the processor. Over the twelve passes allowed the 252-day networks
# therefore read about as many rows as there are, each once on average. The subsample is of the rows a fit
# reads; every scored row is forecast by every learner.
# Validation uses no day from 2016 on. The rows before 2016 are split by time at 2014-01-01. One fit (the first
# seed) on the rows before it runs for all the passes allowed, and after each pass its loss is computed on the
# rows of 2014 and 2015 (every row for the network and the 21-day recurrent network, every second row for the
# 63-day one and every fourth for the 252-day ones). The passes kept are the first whose loss is within 0.0005
# of the lowest (as a ratio to the pooled quantiles' loss; nats a stock-day for the Gaussian network), so that a
# flat curve does not send the choice to wherever its noise is lowest. Each of five seeds is then fitted on
# the rows before 2016 for that number of passes. The learning rate depends on the pass only, so the schedule is
# the same by pass, although a pass over all rows before 2016 has about a quarter more steps than a pass of the
# validation fit. The forecast of a learner is the average over the five seeds of the quantile of z (of the log
# variance for the Gaussian network), and each seed is also scored alone. One configuration of each network is
# run. It was not compared with another on any scored day; what was looked at when the sizes were set is listed
# under "Known" below.
#
# What is estimated, and on which rows. No row from 2016 on enters any fit, moment, quantile, selection or
# stopping rule. In full:
#   - stored by earlier runs and not estimated here: GARCH-t (r116), the model (r127) and the model with a
#     leverage term (r157, as r169 stores it), every number of which comes from days before 2016; the scale of
#     day t is a forecast made from returns through t-1 and, for the model, the schedule;
#   - the rule, five times (on g, m and L as in r169, and on m and L with the ordinary variance in its log-scale
#     term): one regression over all stock-days before 2016 on which the inputs exist, and its pooled quantile
#     from the same rows;
#   - Gaussian GARCH(1,1) and Gaussian EGARCH(1,1,1) with a constant mean, for each stock on its own rows before
#     2016 (the benchmark of the pooled-network papers; GARCH-t is r116's). They are then filtered through all
#     rows by the recursion written out in this script, started from a weighted mean of the stock's first 75
#     squared estimation-period deviations, which is how the fitting package starts its own likelihood. The
#     package's filter is not used, because it would start from a value that depends on the whole series passed
#     to it;
#   - the mean and standard deviation that centre and scale each input, the pooled quantiles from which a fit
#     starts and the weights of the two levels in the loss: the stock-days before 2016 that enter the fit;
#   - every validation fit: the rows before 2014; the passes kept: the rows of 2014 and 2015; every final fit:
#     the rows before 2016;
#   - r169's trees on the rungs it lacks, and the first stage of the two-stage trees: the rows before 2016, of
#     which scikit-learn holds out a random tenth to stop early; the grid of the tuned trees: fitted before 2014
#     and chosen on 2014 and 2015; the tuned trees: the rows before 2016;
#   - the pooled quantile of the two-stage trees: all rows before 2016; that of the Gaussian network: every
#     fourth row before 2016 that has 252 earlier rows. Both are taken from fitted values on rows that were in
#     the fit, as every second-stage quantile of this paper is.
# Two things read the scored period without being estimates. The check on the inputs (below) compares the mean
# of each input on the scored days with its mean before 2016 and can stop the run; it is a gate, and it reads
# inputs, which are made of returns through the day before. And the kinds of day (after a firm-specific or a
# market-wide shock) are r169's classification of scored days from returns through the day before.
# The experiment that shows it. The code test is run twice on the same 40 stocks, the second time with
# R173_CHANGE_SCORED=1, which multiplies every return from 2016 on by a random sign and a lognormal factor before
# anything is built from it. Each run writes a fingerprint (a hash of the bytes) of everything estimated: the
# fitted numbers of every validation fit and every final fit of every network, the validation losses, the
# passes kept, the fitted values of every tree fit on estimation rows, the grid's losses and the settings
# chosen, the rule, every pooled quantile, the moments of every input, the loss weights, the standardised
# inputs and sequences of every row before 2016, the Gaussian GARCH and EGARCH numbers and their filtered scale
# before 2016, and (in a code test, where it is estimated) the scale of the model with a leverage term before
# 2016. The second run stops with an error unless every fingerprint equals the first run's, and it counts how
# many of the stored arrays of scored-row forecasts differ, which shows that the change reached the forecasts.
# On 1 January 2027 the two runs were made on the first 40 stocks with this file: all 124 fingerprints of what is
# estimated were bit-identical, and 65 of the 70 stored arrays of scored-row forecasts differed. The five that did
# not are constants by stock estimated before 2016 (the mean and the degrees of freedom of the model with a
# leverage term, the means of Gaussian GARCH and EGARCH) and the count of scored rows. The experiment does not
# apply the check on the inputs, because its returns are not real.
#
# What is compared, with both sides named. Positive always means that the first named has the lower loss. In the
# result file every pair of a learner is stored under the partner's name, with a sentence that says what the
# partner is and whether the two have the same inputs and the same pooling.
#   - Every learner on a rung against the scale's own Student-t quantile (which has a number per stock), one
#     pooled quantile on the scale, the rule with one pooled quantile on the scale, and the trees on the rung.
#   - The like-for-like pair, for every learner on g, m, L, mo and Lo: the learner against the rule with one
#     pooled quantile on the same scale (on mo and Lo, the rule with the ordinary variance in its log-scale
#     term). For the network, the tuned trees and the two-stage trees the two sides have the same five inputs and
#     the same pooling, and differ in form and in how they are fitted: the network minimises the quantile loss
#     at two levels at once, is averaged over five seeds and is stopped on a validation curve, where the rule is
#     a least-squares fit of log|z| and one pooled quantile. Only for the two-stage trees is the target the
#     same as the rule's. For a recurrent network the pair is not at equal information: it reads the returns of
#     which the rule has five summaries, so its lead mixes what the sequence adds with form.
#   - The same learner against the trees on the same rung, which says whether a result belongs to trees. The
#     network is an average of five fits and the trees are one.
#   - For each of those pairs the slope of the loss of w A + (1 - w) B at w = 0 and at w = 1, as in r175: at
#     w = 0 the sum of (1{y <= B} - a)(A - B), which is zero in expectation if B is the conditional quantile
#     given both forecasts, and at w = 1 the sum of (1{y <= A} - a)(A - B). A negative slope at zero says that
#     weight on A lowers B's loss, and a positive slope at one that weight on B lowers A's.
#   - On gc: the learner against itself without the calendar inputs (what the calendar adds), against trees
#     with the same inputs, and against the model, which has the date and each firm's history where the learner
#     has the date only. The rule and the pooled quantile on g have no date, and that pair is labelled so.
#   - On ga: the learner against the model, against the model with the rule and one pooled quantile, against
#     trees with the same inputs and against itself on gc and on g; and the loss on reaction days as a ratio to
#     the model's.
#   - On mo and Lo: the learner against itself with the full scale in the first input.
#   - A recurrent network against the network on the same rung, and the 63-day and 252-day ones against the
#     21-day one, which is what a longer memory adds.
#   - The Gaussian recurrent network, with the Gaussian quantile and with its own pooled quantile, against
#     Gaussian GARCH by stock with the Gaussian quantile and with one pooled quantile, Gaussian EGARCH by stock
#     likewise, GARCH-t, GARCH-t with one pooled quantile, GARCH-t with the rule, r169's trees on g, the model,
#     the model with the rule, the model with a leverage term, and that scale with the rule. Its lead over
#     Gaussian GARCH is then set beside the steps of the conventional ladder (a Student-t tail and its
#     likelihood by stock, the date and the announcement variance, a leverage term, the rule), with what is left
#     after the last; the steps and what is left add up to the lead, and each is given for all days, for the
#     crash and outside it. For each pair the ratio of the summed losses is given beside the median over stocks
#     of the ratio by stock and the share of stocks for which the first has the lower loss.
#
# What the design cannot identify.
#   - Pooling. No learner is fitted stock by stock, so the published explanation of a pooled network's lead
#     (that it is pooled) is not tested here; r174 gives the conventional side pooling instead.
#   - The published number. The Gaussian network differs from the published ones in its universe, in being
#     fitted once on rows before 2016 and never updated, in its size, and in reading a random twelfth of the
#     rows at each pass. A small lead here does not contradict a published figure and a large one does not
#     confirm it. What the run identifies is where on this ladder the lead of such a design over Gaussian GARCH
#     falls on these stocks. The steps of the ladder are taken in one order and each depends on that order; the
#     first step changes the tail and the likelihood by which the scale is fitted together.
#   - Form apart from fitting, except for the two-stage trees. Whether a network's lead or deficit against the
#     rule comes from its form, its loss, its stopping rule or the averaging over seeds is not separated.
#   - What a sequence holds beyond the five summaries, apart from form. A recurrent network has no conventional
#     partner with its information.
#   - Whether a learner could find the announcement variance. On ga it is handed the model's own multiple, so
#     the rung shows whether a learner can use that information and not whether it could have estimated it from
#     each firm's history.
#   - A learner tuned for a crisis. The grid and the passes are chosen on 2014 and 2015, two calm years, and
#     nothing is refitted after 2015; both sides are frozen for nine years.
#   - Convergence beyond the validation years. Whether twelve passes over a twelfth of the rows suffice for the
#     252-day networks is seen only in their validation curves, which the result file holds, together with the
#     list of learners whose lowest validation loss is at the last pass allowed.
#   - Sampling error of the fit. The statistics treat the averaged forecast as fixed. Beside every lead of a
#     network the lead of each seed alone is given as a range (lowest and highest of five).
#   - Anything about expected shortfall, about 2025, or about a learner with intraday or option data.
#
# The check on the inputs. For every input on every rung, for yesterday's value in each sequence and for
# yesterday's raw return, the mean over the scored days is compared with the mean over the estimation days, in
# estimation-period standard deviations. The run stops before any fit if one has moved by more than 0.5, and
# the whole table, with the range of the yearly means before and after 2016, goes to the result file; the run
# prints the worst case only. A learner cannot be trusted on days whose inputs lie where it saw no data. What
# is done if the check stops the run is fixed now, because by then the inputs of the scored days will have been
# seen: the input that moved is entered as its difference from its own mean over the stock's previous 252 days
# on every rung that uses it, this header records the change, and nothing else is altered.
#
# Reported (the conventions of r175's addendum). Gains are in percent of GARCH-t's quantile loss over all scored
# days and differences in points of it, at 2.5% and 1%. Beside every figure in points stand two statistics: the
# one on daily means over the rows of the subset (r124's routine, Bartlett weights, ten lags) and the one on
# daily sums over all scored days, which is the test of the points; a slope has the statistic on daily sums.
# Every pair is given for all days, for February to April 2020 ("the crash"), outside it, by year, and by kind
# of day (reaction day, day after, ordinary days after a firm-specific shock, after a market-wide shock, other
# ordinary days) for all days and outside the crash. Intervals are the 5th and 95th percentile of a circular
# block bootstrap over days (blocks of 63 days, 2,000 draws, seed 0). Every ratio is taken from sums that are
# not rounded, and no ratio is stored when its denominator is under 0.1 points: the share of a learner's lead
# over the pooled quantile that the rule has, and the shares of the Gaussian network's lead over Gaussian
# GARCH, are empty cells then. For each forecast the breach rate is given on all days, in the crash, outside it
# and by kind of day.
#
# The order of a full run. (1) It stops at once if a line of this header still stands for something the author
# has to write (those lines end with the same words as the PREDICTIONS line below), or if r169's rows or result
# file are missing. (2) Before any fit: r157's stored forecast must be rebuilt from r169's stored scale, the
# rule fitted here must equal r169's stored one, the model and the model with a leverage term must gain
# 8.42 / 13.36 and 9.26 / 14.51, the gains of eleven forecasts must equal those in r169's result file, and the
# check on the inputs must pass. (3) The fits. (4) The forecasts of the scored rows are written to
# data/panels/crsp_universe/r173rows.npz (every seed of every network, every tree fit, the rule's exponents,
# the Gaussian scales, the kinds of day), and what was estimated to r173_fits.json and r173_fingerprints.json
# beside it. (5) Every table is then made from the stored rows alone: the scoring reads the files and nothing
# that is in memory from the fits, asserts that the stored rows give the gains computed in (2), and can be run
# again without any fit (R173_SCORE_ONLY=1). (6) The result file is written, and the run ends with a walk over
# the whole result, first as built and then as read back from the file, asserting that every number is finite.
#
# Sizes, time and memory. The fits run on the processor: every fit uses one thread, and the fits run side by side
# in R173_WORKERS processes. A full run makes 126 fits of networks (for each of the 20 quantile learners and for
# the Gaussian network, one validation fit and five final fits) and 53 fits of trees (36 of the grid, 6 tuned, 8
# with r169's settings on the rungs it lacks, 3 first stages). A network has about 1,300 fitted numbers, a
# recurrent network about 1,500 and the Gaussian network about 4,500, against 4.71 million stock-days before 2016
# (4.25 million of them with 252 earlier rows, 3.33 million of those before 2014) and 3.70 million scored.
# The cost was measured in the code test with the full sizes (40 stocks, two processes, on an eight-core machine
# that was doing other work). Reading one day of one sequence costs about 1.5 microseconds in a pass of a fit and
# a third of that in a forecast for the recurrent networks of 16 units, and about 3 and 1 for the Gaussian network
# of 32. On the 1,830 stocks, with every pass allowed kept, one final fit with its forecasts of the scored rows
# then takes about 15 minutes of one processor for the recurrent network reading 21 days, 20 for the one reading
# 63, 30 to 45 for the one reading 252 and 75 for the Gaussian network, and a validation fit about three quarters
# of that. The whole run is then about 37 processor-hours, of which the Gaussian network is 7 and the trees 3, and
# less if the validation rule keeps fewer passes, as it did on 40 stocks. On 14 worker processes and eight cores
# that is about 4 hours when nothing else runs and 5 to 7 beside other work. The Gaussian network alone, its
# validation fit followed by its five final fits side by side, takes a little over 2 hours when each process has a
# core to itself and about 3 when it does not.
# The subsample of rows is what keeps the 252-day fits to that. With every row read at each pass, one fit of the
# Gaussian network would take about 11 processor-hours and its six fits more than 60, so each pass of a 252-day
# fit reads a random twelfth of the estimation rows (354 thousand rows and 346 steps a pass in a final fit, about
# 4,150 steps in twelve passes) and each pass of the 63-day fit a third.
# Memory, by arithmetic from the sizes of the arrays: the parent process holds about 4.5 GB of rows, inputs and
# sequences before the fits and about 3.5 GB of forecasts after them, and each worker shares those pages and adds
# 0.3 GB of its own for a network and up to 1 GB for a fit of trees, so about 12 to 15 GB at the peak on 14
# workers (measured on 40 stocks: 1.1 GB in the parent). The rows file is about 3.5 GB and is not compressed. The
# code test on 40 stocks takes 4 to 10 minutes with two workers, depending on what else the machine is doing, and
# 1.5 GB.
#
# Known when this was written (2026-12-31). What follows is everything that was in view while the script was
# written and that a prediction could be about.
# - r169's result file and Section 89 of the results note. Gains over GARCH-t in percent of its loss, 2.5% / 1%:
#   GARCH-t with one pooled quantile -0.09 / 0.13, with the rule 1.69 / 2.30, trees on its scale 2.07 / 2.44; the
#   model 8.42 / 13.36, with one pooled quantile 8.23 / 13.56, with the rule 9.51 / 15.14, trees on its scale 9.71
#   / 15.15; the model with a leverage term 9.26 / 14.51, with one pooled quantile 9.16 / 14.80, with the rule
#   10.05 / 15.85, trees on its scale 10.08 / 15.71; a GJR model with a skewed t and no date 0.99 / 1.37; r140's
#   trees on a robust scale 2.80 / 3.38, with calendar inputs 9.31 / 14.70, and on that scale with the model's
#   announcement variance 10.02 / 15.59. GARCH-t is breached on 22.3% of reaction days at 2.5% and on 17.0% at 1%.
#   On reaction days at 2.5% the breach rate is 2.57% for the quantile of the model with a leverage term, 3.21%
#   with the rule and 3.36% with the trees, and on the model's scale 2.54%, 3.27% and 3.47%. Trees less the rule
#   on GARCH-t's scale at 2.5%: 0.39 points over all days, of which -0.10 on reaction days, 0.05 on the day after,
#   0.21 on ordinary days after a firm-specific shock, -0.28 after a market-wide shock and 0.50 on other ordinary
#   days.
# - r175's result file and Section 90, on scale L at 2.5%. Trees less the rule: 0.02 points over all days
#   (statistics 0.1 and 0.1), -0.39 in the crash (-1.3, -1.2) and 0.41 outside it (5.7, 5.7), with a bootstrap
#   interval of -0.75 to 0.49 over all days and 0.30 to 0.51 outside the crash. The rule does not contain the
#   trees: the slope of the loss at the rule's end is -0.60 (statistic -2.3) over the nine years and -0.83 (-14.8)
#   outside the crash, and 0.24 (1.0) in it. At the trees' end the slope is 0.72 (1.6), 0.59 (1.3) in the crash
#   and 0.13 (1.3) outside it, so nothing is established in the other direction. The crash deficit of the trees is
#   four days of March 2020 (the 9th, 12th, 16th and 18th: -0.383 of -0.388 points). No cause of that deficit is
#   named: the prediction that it would sit on rows where the rule's index lies beyond what the estimation years
#   made common failed. Equal loss is not containment. And the difference between the trees and the rule cannot
#   yet be assigned to form (trees against a log-linear index) or to target (the trees are fitted to the quantile
#   loss and the rule to the mean of the log absolute return).
# - The header of r172 (r172 has not been run). That pair by year; that the rule reproduces 82%, 86% and 97% of
#   the trees' gain over one pooled quantile on g, m and L and about half without 2020; that the rule's
#   coefficient on the log scale is -0.069, -0.059 and -0.048; and, from a code check on 300 stocks, that with the
#   ordinary variance in the rule's log-scale term the rule is breached on 2.53% of reaction days on the model's
#   scale at 2.5% where it is breached on 3.09% with the full scale, and gains 1.19 points over the pooled
#   quantile against 1.18. The rungs mo and Lo of this script are therefore not blind for the rule.
# - An earlier exploratory fit of a feed-forward network to these 1,830 stocks, scored on 2016 to 2024 and not
#   part of this repository. It had two layers of 32 rectified units, fitted the two quantiles together and
#   averaged three seeds, which is the network of this script without its validation rule. On past returns alone
#   it gained 2.18% / 2.29% over GARCH-t and was breached on 22.8% of reaction days at 2.5% (the trees beside it
#   1.74% and 22.6%). Calendar indicators added 6.4 points to it (6.3 to the trees), to 8.62% / 13.55%, and with
#   them it was level with a GARCH-t given two multiples per stock (0.82 points ahead, statistic 1.5). Single
#   seeds differed by up to 0.8 points, and fitting the 1% level apart added nothing to it. The network on g and
#   on gc is therefore not blind either.
# - The published figures given under (4) above.
# - The check on the inputs. On 40 stocks the largest shift of a mean is -0.20 estimation-period standard
#   deviations (the log standard deviation of z over 21 days, on L) and the furthest a year lies outside the
#   earlier years is 0.26; on 300 stocks, from an earlier draft, -0.05 and 0.12. On the 1,830 stocks the mean of
#   the log scale on the scored days is 0.05, 0.07 and 0.06 standard deviations below its mean before 2016 on g, m
#   and L. No scored row of the 40 stocks had a missing input.
# - Losses on the validation rows (2014 and 2015), which belong to the estimation period, on 40 stocks with the
#   full sizes. Lowest loss as a ratio to the pooled quantiles', on g, gc, ga, m, L, mo and Lo: network 0.996,
#   0.892, 0.890, 0.994, 1.000, 0.994, 1.000 (2, 3, 2, 2, 1, 2 and 1 passes kept); recurrent network reading 21
#   days 0.996, 0.900, 0.891, 0.992, 0.999, 0.993, 0.998 (3, 6, 5, 5, 1, 5, 1). On g, m and L: reading 63 days
#   0.998, 0.997, 0.999 (2 passes each); reading 252 days 0.999, 0.999, 0.999 (3, 3, 1). With every row read at
#   each pass, in a sizing run on the same stocks: reading 63 days on g 0.995 at the third pass and rising after
#   it; reading 252 days on g 0.997 after the first two passes and above one from the third on, and on L 0.999 and
#   then above one. On 300 stocks, from an earlier draft with the network and the recurrent network reading 21
#   days: recurrent network 0.993 (g), 0.914 (gc), 0.993 (m), 0.998 (L), network 0.993, 0.915, 0.996, 0.998, the
#   curves flat from the second or third pass. So on these validation rows no network was more than 1% ahead of
#   the pooled quantiles without the date, the longer sequences were not ahead of the shorter, and the calendar
#   inputs were worth about 10%.
# - The Gaussian network on 40 stocks, loss on the validation rows in nats a stock-day. With the sizes of this
#   script, on every fourth validation row: a constant variance 1.41, Gaussian GARCH by stock, whose fit includes
#   those rows, 1.14, and the network fitted on the rows before 2014, 1.39 (a twelfth of 75 thousand rows is six
#   steps a pass, so it had hardly moved from the constant). With every row read at each pass, on every validation
#   row: 1.40, 1.16 and 1.18 (nine passes kept, 1.19 after the first). In a first sizing run on the same stocks,
#   where GARCH was also fitted before 2014: a constant 1.415, GARCH 1.170, a network of 16 units 1.181 and one of
#   32 units 1.178 after about 600 steps. On 40 stocks the pooled network did not reach Gaussian GARCH by stock in
#   likelihood on the validation years. The published claim is about thousands of stocks, and no quantile loss was
#   computed in any of this.
# - The tuned trees on 40 stocks: depth 2 was chosen in all six cells, with 50 to 250 iterations, and its loss on
#   the validation rows was 0.2% to 0.8% below that of r140's setting.
# - Gaussian GARCH by stock on 40 stocks: the median of alpha is 0.067 and of beta 0.921; the median persistence
#   of the EGARCH is 0.983. No fit failed to converge.
# - Coarse facts about the scores of code tests, which were not meant to be seen. In a code test of an earlier
#   draft on 40 stocks with the small sizes, five of twelve shares of a learner's lead over the pooled quantile
#   that the rule has lay outside 0 to 300 per cent (the reason no ratio is stored now when its denominator is
#   small), and on 300 stocks with the full sizes none did. And the last log line of the code tests on 40 stocks
#   named the empty cells of the result, which showed that there the Gaussian network's lead over Gaussian GARCH
#   by stock was under 0.1 points or negative, with the small sizes and with the full ones (in both its fit had
#   hardly moved from the constant variance), and that the lead of some recurrent networks over the pooled
#   quantile on the scale with a leverage term was under 0.1 points or negative. A code test no longer names its
#   empty cells; it prints their number (69 with the small sizes and 67 with the full ones, of some 35 thousand
#   numbers, three shares being empty for each lead under 0.1 points).
# - Otherwise the code test prints no loss, breach rate or statistic of the scored days, and none of this script's
#   learners was scored on 2016 to 2024 in any other way. The result file of the code test was opened by a program
#   that computed its entries again from the stored rows and printed only how many numbers it compared and the
#   largest difference.
# - The rest, on the day the predictions were written (2027-01-01). I have read the list above in full. Beyond it I
#   knew Sections 89 and 90 and the file written after r175's run; I had written the predictions of r170, r172 and
#   r176 earlier the same day, with one conjecture behind them (that a learner fitted to the quantile loss narrows
#   the quantile more deeply where the scale is high, which pays in ordinary times and cost the trees four days of
#   March 2020); r174's run had started and I had read nothing from it that holds a score; and of exploratory fits
#   of networks and trees outside this repository I remembered the figures given above and no others.
#
# PREDICTIONS, written on 2027-01-01 before the full run. Figures are at 2.5% / 1%, gains are over GARCH-t in
# percent of its loss, differences are in points, and "outside" is all scored days other than February to April
# 2020. Every range is where I expect the figure to fall, and a figure outside it is a failed prediction whatever
# its sign. What I expect in one sentence: the answer of Sections 89 and 90 does not belong to trees, no learner
# finds the schedule in past returns, a longer memory adds nothing, and the pooled Gaussian network fitted once is
# not ahead of GARCH fitted stock by stock on these stocks.
#  N1 Gains. The network: 1.6 to 2.6 / 1.6 to 3.0 on g, 9.2 to 9.9 / 14.5 to 15.5 on m, 9.5 to 10.3 / 15.0 to 16.1
#      on L (the trees 2.07, 9.71, 10.08; the rule 1.69, 9.51, 10.05). The recurrent network reading 21 days within
#      0.3 points of the network on each of the three. The tuned trees within 0.25 points of r169's trees on each of
#      the three, and the settings chosen are shallower or shorter than r140's in at least four of the six cells.
#      The two-stage trees between 1.7 and 2.3 on g and between 9.9 and 10.3 on L at 2.5%.
#  N2 The schedule. On reaction days every learner without the date on g is breached on 19% to 25% of rows at 2.5%
#      (GARCH-t 22.27%, the trees 22.70%), the recurrent networks reading 63 and 252 days and the Gaussian network
#      with its own pooled quantile among them. None is below 19%.
#  N3 The like-for-like pair on L at 2.5%, the network less the rule with one pooled quantile: -0.35 to +0.25 over
#      all days with a statistic on daily sums between -2 and 2; 0.00 to +0.40 outside; behind the rule in the crash
#      by 0.00 to 0.50. The slope at the rule's end outside is negative with a statistic of -3 or lower. On g the
#      network is ahead of the rule by 0.0 to 0.9 over all days and by 0.3 to 1.0 outside.
#  N4 Trees or not. On L at 2.5% the network is within 0.25 points of r169's trees over all days and within 0.15
#      outside. The two-stage trees, which share the rule's target, are ahead of the rule outside by 0.05 to 0.40
#      and behind it in the crash (three chances in five).
#  N5 Memory. On g, m and L the recurrent network reading 63 days and the one reading 252 days are not ahead of the
#      one reading 21 days by more than 0.15 points, and the one reading 252 days, which reads each row about once,
#      is behind it by 0.0 to 1.0 on g.
#  N6 The ordinary variance in the first input. On mo and Lo every learner is breached on 2.3% to 2.9% of reaction
#      days at 2.5% (3.2% to 3.5% on m and L), and each learner on mo and on Lo is within 0.10 points of itself on m
#      and on L.
#  N7 The date. The calendar inputs add 5.5 to 7.5 / 10.0 to 13.5 points to the network and to the recurrent network
#      reading 21 days on g (6.54 / 11.53 to r140's trees). With them each is between 0.6 points behind the model
#      and 0.6 ahead at 2.5%, and is breached on 3.5% to 6% of reaction days.
#  N8 The model's announcement information. On ga each learner is ahead of the model by 0.3 to 1.6 points at 2.5%
#      and is between 0.8 points behind the model with the rule and 0.3 ahead of it (behind, two chances in three).
#      Its loss on reaction days is 0.98 to 1.10 times the model's and its breach rate there 2.5% to 4.0%.
#  N9 The Gaussian steps. Gaussian GARCH by stock is behind GARCH-t by 0.2 to 2.0 points at 2.5%, where the two
#      quantiles nearly coincide and the difference is in the fitted scale, and by 1.5 to 5.0 at 1%.
#  N10 The published design. With the Gaussian quantile on both sides the Gaussian recurrent network is between 4
#      points behind Gaussian GARCH by stock and 2 ahead at 2.5%, and I expect it behind (two chances in three). It
#      is behind GARCH-t by 0.5 to 6 points and behind the model by 9 to 15. It is breached on 19% to 26% of
#      reaction days at 2.5%. Its loss on the validation rows is not below that of Gaussian GARCH by stock, whose
#      fit includes those rows. With its own pooled quantile it gains 0 to 4 points at 1% over itself with the
#      Gaussian quantile.
#  N11 The fits. Without the date no learner's lowest validation loss is under 0.990 of the pooled quantiles'; with
#      calendar inputs it is 0.89 to 0.93. Without the date at most four passes are kept. The range across the five
#      seeds of a learner's gain is under 0.6 points at 2.5% on every rung. The check on the inputs passes, with a
#      worst shift under 0.3.
#  N12 The rule's share of the network's lead over one pooled quantile on L at 2.5% is between 70% and 130% over all
#      days, or the cell is empty.
#
# HOW IT WILL BE READ. The thresholds are fixed here and are not to be moved after the run. "The statistic" is the
# one on daily sums. A lead "counts" when it is at least 0.15 points in size, its statistic is at least 2 in size,
# and it is larger than the range of the same lead across the five seeds taken one at a time; a lead that meets the
# first two and not the third is reported as not distinguishable from the draw of the fit. For trees, which are one
# fit, the third condition does not apply. The 2.5% level is read first; a verdict that holds at one level only is
# stated so. The network on g and on gc and the rule on mo and Lo are not blind (see Known), and are reported with
# that said.
#  Does the answer belong to trees? Read on L over all days and outside, for the network, the three recurrent
#      networks, the tuned trees and the two-stage trees, each against the rule with one pooled quantile. If none
#      has a lead over all days that counts, the nine-year statement of Section 89 is extended to these learners in
#      those words: none of them is ahead of the rule over the nine years. If one has, it is named and its lead
#      becomes the remainder the paper reports. Outside the crash a lead that counts extends the first half of
#      Section 90 to that learner, and what it does in the crash is given beside it with its statistic; for a
#      recurrent network the paper adds that the pair is not at equal information.
#  Does a learner find the schedule? Yes for a learner without the date whose 2.5% VaR on g is breached on fewer
#      than 15% of reaction days (GARCH-t 22.27%; forecasts with the date 2.5% to 4.6%); otherwise no, and the paper
#      says that a sequence of up to 252 days did not show it the date. A longer memory adds something when the
#      network reading 63 or 252 days has a lead over the one reading 21 days that counts.
#  The published design. Its lead is present on these stocks when the Gaussian network, with the Gaussian quantile,
#      is ahead of Gaussian GARCH by stock by at least 1 point at 2.5% with a statistic of 2 or more. If present,
#      the ladder is read: the share of the lead each conventional step takes, and whether what is left after the
#      rule is a lead that counts. If absent, the paper says that one such network fitted once on 1,830 stocks and
#      never updated does not show a lead of that kind here, that this does not contradict the published results for
#      the reasons listed under what the design cannot identify, and the ladder's shares are printed and not read.
#  Equal announcement information. On ga a learner uses the announcement information as well as the model does when
#      its loss on reaction days is at most 1.02 times the model's, and it is ahead of the model with the rule only
#      on a lead that counts.
#  Tuning matters when the tuned trees have a lead over r169's trees, or a deficit, that counts on g, m or L; the
#      ordinary variance in the first input matters when a learner on mo or Lo differs from itself on m or L by a
#      lead that counts.
#
# Usage: python tools/r173_a_network_and_a_recurrent_model_on_the_universe.py
#        (needs r116rows, r127rows_wide, r157rows and r169rows under data/panels/crsp_universe/, r169's result
#        file, torch, scikit-learn, the arch package, and gcc, because importing r122, r127, r157 and r169
#        compiles their filters into the temporary directory when the shared objects are not there and creates
#        their result folders if they are missing. A full run stops at once while a line of this header still
#        stands for something the author has to write; it takes hours and should be started detached from the
#        terminal. R173_WORKERS sets the number of worker processes (default 14); each fit uses one thread.
#        R173_MAXN=40 R173_WORKERS=2 is the code test, and R173_MAXN above 300 is refused: small sizes, two
#        seeds, a grid of two settings, 200 bootstrap draws; it estimates the model with a leverage term on
#        those stocks by r169's own steps, fits r169's trees on g, m and L as well, runs every step of a full
#        run including the store and the scoring from the stored rows, writes only under the temporary
#        directory, and prints no loss, breach rate or statistic of the scored days. R173_SHOW=1 also prints
#        the validation losses of the code test, which belong to the estimation period. R173_FULL_SIZES=1
#        keeps the full sizes and five seeds in a code test, to time them. R173_ROWS and R173_CHECK name a rows
#        file and a result file of r169 made on the same stocks, to test the reading path and to compare the
#        trees fitted here with stored ones. R173_CHANGE_SCORED=1, after a plain code test, is the experiment
#        described above. R173_SCORE_ONLY=1 makes the tables again from the stored rows.)
import os, sys
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_k] = "1"
os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import hashlib, json, math, tempfile, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from arch import arch_model
import r122_model_final_form as M
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import nvda_engine_case as C
import r169_what_the_learner_learns as R9
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = R9.AL
MAXN = int(os.environ.get("R173_MAXN", "0")); NW = int(os.environ.get("R173_WORKERS", "14")); SHOW = os.environ.get("R173_SHOW") == "1"; CHANGE = os.environ.get("R173_CHANGE_SCORED") == "1"; SCORE_ONLY = os.environ.get("R173_SCORE_ONLY") == "1"
ROWS = os.environ.get("R173_ROWS") or os.path.join(UD, "r169rows.npz"); HAVE = bool(os.environ.get("R173_ROWS")) or not MAXN; CHECK = os.environ.get("R173_CHECK") or (None if MAXN else os.path.join(DIAG, "r169", "universe.json"))
TESTD = os.path.join(tempfile.gettempdir(), "r173_code_test" + ("_full_sizes" if os.environ.get("R173_FULL_SIZES") else "")); OUTD = (TESTD + ("_changed" if CHANGE else "")) if MAXN else os.path.join(DIAG, "r173"); STORE = OUTD if MAXN else UD   # a code test writes under the temporary directory only
ROWF, FITF, FPF = (os.path.join(STORE, f) for f in ("r173rows.npz", "r173_fits.json", "r173_fingerprints.json")); MARK = "to be written by the " + "author before the full run"   # every header line that still stands for something the author has to write ends with these words
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
# Sizes and rules. One configuration of each network is run and it is not compared with another on any scored day.
TINY = bool(MAXN) and not os.environ.get("R173_FULL_SIZES")
SEEDS = (0, 1) if TINY else (0, 1, 2, 3, 4)   # fits of each network on each rung; their forecasts are averaged, and each is also scored alone
VAL_FROM = "2014-01-01"    # validation rows: the stock-days from this date to the end of 2015
TOL = 0.0005               # the passes kept are the first whose validation loss is within this of the lowest
DRIFT = 0.5                # largest admitted shift of an input's mean on the scored days, in estimation-period standard deviations
CALCAP, SINCECAP = 10, 63  # caps on trading days to the next scheduled reaction day and since the last one
FLO = 0.05                 # floor under the mean |z| and the standard deviation of z before the log (r169's)
CLIP = 1.0                 # largest gradient norm in a recurrent fit
LVB = 8.0                  # the Gaussian network's log variance stays within this of the pooled log variance
QSTEP = 4                  # the pooled quantile of the Gaussian network's standardised returns uses every QSTEP-th estimation row
MINPTS = 0.1               # no ratio is stored when its denominator is under this many points of GARCH-t's loss
BLK, NB = 63, (200 if MAXN else 2000)   # circular block bootstrap over days: block length and draws (seed 0)
CR0, CR1 = np.datetime64("2020-02-01"), np.datetime64("2020-04-30")   # "the crash", as in r175
FF = dict(hidden=32, batch=4096, epochs=12, lr=2e-3, decay=0.75, share=1.0, valstep=1)
R21 = dict(seq=21, hidden=16, head=16, batch=4096, epochs=6, lr=3e-3, decay=0.6, share=1.0, valstep=1)
R63 = dict(seq=63, hidden=16, head=16, batch=2048, epochs=8, lr=3e-3, decay=0.7, share=1 / 3, valstep=2)
R252 = dict(seq=252, hidden=16, head=16, batch=1024, epochs=12, lr=3e-3, decay=0.8, share=1 / 12, valstep=4)
GN = dict(seq=252, hidden=32, batch=1024, epochs=12, lr=3e-3, decay=0.8, share=1 / 12, valstep=4)
GRID = tuple((d, r) for d in (2, 3, 5) for r in (0.03, 0.06)); ITMAX, ITSTEP = 500, 50   # the tuning grid of the trees: depth, learning rate, and the number of iterations read every ITSTEP up to ITMAX
if TINY:
    FF = dict(FF, hidden=8, batch=1024, epochs=2); R21 = dict(R21, hidden=4, head=4, batch=1024, epochs=2); R63 = dict(R63, hidden=4, head=4, batch=1024, epochs=2); R252 = dict(R252, hidden=4, head=4, batch=512, epochs=2); GN = dict(GN, hidden=4, batch=512, epochs=2)
    GRID = ((2, 0.06), (3, 0.06)); ITMAX, ITSTEP = 60, 20
SZ = {"ff": FF, "r21": R21, "r63": R63, "r252": R252, "gn": GN}; PAD = 252
RUNG = {"g": ("g", False, None), "gc": ("g", False, "cal"), "ga": ("g", False, "ann"), "m": ("m", False, None), "L": ("L", False, None), "mo": ("m", True, None), "Lo": ("L", True, None)}   # rung: scale, the ordinary variance in the log-scale input, further inputs
ON = {"g": " on GARCH-t's scale", "gc": " on GARCH-t's scale, calendar inputs", "ga": " on GARCH-t's scale, calendar inputs and the model's announcement multiple", "m": " on the model's scale", "L": " on the scale of the model with a leverage term",
      "mo": " on the model's scale, the ordinary variance in the log-scale input", "Lo": " on the scale of the model with a leverage term, the ordinary variance in the log-scale input"}
KN = {"ff": "network", "r21": "recurrent network reading 21 days", "r63": "recurrent network reading 63 days", "r252": "recurrent network reading 252 days", "tr": "trees", "tt": "tuned trees", "ts": "two-stage trees"}
ONR = {"ff": tuple(RUNG), "r21": tuple(RUNG), "r63": ("g", "m", "L"), "r252": ("g", "m", "L"), "tt": ("g", "m", "L"), "ts": ("g", "m", "L")}; NETS = ("ff", "r21", "r63", "r252"); LN = lambda k, r: KN[k] + ON[r]
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term"}; PQ, RQ, ROQ = ", one pooled quantile", ", the rule and one pooled quantile", ", the rule with the ordinary variance in its log-scale term and one pooled quantile"
TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": "trees on the scale of the model with a leverage term"}   # r169's names; LN("tr", lab) is the same string
GGN, EGN, GNN, OWNQ = "Gaussian GARCH by stock", "Gaussian EGARCH by stock", "Gaussian recurrent network on 252 raw returns", ", the pooled quantile of its own standardised returns"
INP = ["log scale", "asinh of yesterday's z", "log mean |z| of the last 5 days", "log standard deviation of z over the last 21 days", "share of down days in the last 5"]; INPO = ["log of the square root of the ordinary variance"] + INP[1:]
XN = {"cal": ["scheduled reaction day", "day after", "trading days since the last reaction day, capped"], "ann": ["scheduled reaction day", "day after", "trading days since the last reaction day, capped", "trading days to the next scheduled reaction day, capped", "log of the model's announcement multiple for the day"]}
GK = "gain over GARCH-t, pct of its loss (Diebold-Mariano)"   # r169's key
A_ = torch.tensor(AL, dtype=torch.float32); OFFS = {s: np.arange(-s, 0) for s in (21, 63, 252)}
G = {}; POOLS = {}; SEQS = {}; ZS = {}; FE = {}; EXTRA = {}; LOGO = {}; GNP = {}   # arrays the worker processes share with the parent
def placeholder():   # the header lines that still stand for something the author has to write (the predictions, the reading rule and its thresholds, what else was known)
    with open(os.path.abspath(__file__), encoding="utf-8") as fh: return [i for i, l in enumerate(fh, 1) if l.startswith("#") and MARK in l]   # their line numbers
def dig(*xs):   # a fingerprint of numbers: bit-identical inputs give the same string
    h = hashlib.sha256()
    for x in xs: h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
    return h.hexdigest()[:24]
def tqrow(a, nu_): u, inv = np.unique(nu_, return_inverse=True); return M.tq(a, u)[inv]   # the Student-t quantile with unit variance, by row
def since_to(r0, nid, cut):   # trading days since the stock's last reaction day before today (r140's input, SINCECAP when there is none) and to its next scheduled one (0 on it, CALCAP when it is further or not in the rows)
    n = len(r0); idx = np.arange(n); last = np.maximum.accumulate(np.where(r0, idx, -1)); lastp = np.r_[-1, last[:-1]]; since = np.where(lastp >= cut[:-1][nid], np.minimum(idx - lastp, SINCECAP), SINCECAP)
    nx = np.minimum.accumulate(np.where(r0, idx, n + CALCAP)[::-1])[::-1]; return since.astype(float), np.where(nx < cut[1:][nid], np.minimum(nx - idx, CALCAP), CALCAP).astype(float)
def gauss(i):   # Gaussian GARCH(1,1) and EGARCH(1,1,1) with a constant mean for one stock: fitted on its rows before 2016, then filtered through every row by the recursion written out here, started from a value made of the first estimation rows
    s, e = G["S"][i], G["S"][i + 1]; y = G["y"][s:e]; ye = y[G["pre"][s:e]]; n = len(y); r0_ = ye - ye.mean(); tau = min(75, len(ye)); w = 0.94 ** np.arange(tau); bc = float(np.sum(r0_[:tau] ** 2 * w / w.sum())); v0 = float(np.var(ye)); out = {}
    for kind in ("GARCH", "EGARCH"):
        kw = dict(vol=kind, p=1, q=1, dist="normal", rescale=False); kw.update(o=1) if kind == "EGARCH" else None; flag = -1; p = None; dev = None
        try: res = arch_model(ye, **kw).fit(disp="off", show_warning=False); p = res.params.values.astype(float); flag = int(res.convergence_flag)
        except Exception: pass
        if p is None or not np.isfinite(p).all(): p = np.array([ye.mean(), 0.05 * v0, 0.05, 0.90]) if kind == "GARCH" else np.array([ye.mean(), 0.05 * math.log(v0), 0.10, 0.0, 0.95]); flag = -1; res = None
        h = np.empty(n); eps = y - p[0]; hit = 0
        if kind == "GARCH":
            c = p[1] + (p[2] + p[3]) * bc
            for t in range(n): h[t] = c; c = p[1] + p[2] * eps[t] ** 2 + p[3] * c
        else:
            c = p[1] + p[4] * math.log(bc); lo, hi = math.log(v0) - 12.0, math.log(v0) + 12.0
            for t in range(n):
                h[t] = math.exp(c); z = eps[t] / math.sqrt(h[t]); c = p[1] + p[2] * (abs(z) - math.sqrt(2 / math.pi)) + p[3] * z + p[4] * c
                if not lo <= c <= hi: c = min(max(c, lo), hi); hit += 1
        if MAXN and res is not None: he = h[:len(ye)]; ll = -0.5 * float(np.sum(math.log(2 * math.pi) + np.log(he) + eps[:len(ye)] ** 2 / he)); dev = abs(ll - float(res.loglikelihood)) / abs(float(res.loglikelihood))   # code test: the likelihood of the recursion written here against the package's own, on the estimation rows
        out[kind] = (float(p[0]), np.sqrt(h).astype(np.float32), p, flag, dev, hit)
    return out
class Net(torch.nn.Module):   # the two quantiles of z from the inputs of the day; a recurrent one reads the sequence first and joins its last state with the inputs
    def __init__(self, nx, S, q0):
        super().__init__(); nn = torch.nn; H = S["hidden"]; self.rec = "seq" in S
        if self.rec: self.rnn = nn.LSTM(1, H, batch_first=True); self.body = nn.Sequential(nn.Linear(H + nx, S["head"]), nn.ReLU()); H = S["head"]
        else: self.body = nn.Sequential(nn.Linear(nx, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.out = nn.Linear(H, 2); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias); self.c0 = float(q0[0]); self.c1 = math.log(math.expm1(float(q0[0] - q0[1])))   # at zero output: the pooled quantiles
    def forward(self, x, seq):
        if self.rec: x = torch.cat([self.rnn(seq)[1][0][-1], x], 1)
        o = self.out(self.body(x)); q = self.c0 + o[:, 0]; return torch.stack([q, q - torch.nn.functional.softplus(o[:, 1] + self.c1)], 1)   # the 2.5% quantile of z, and the 1% quantile below it
class Gauss(torch.nn.Module):   # the log variance of the day's return from the stock's last 252 raw returns; at zero output: the pooled variance
    def __init__(self, S, b0): super().__init__(); self.rnn = torch.nn.LSTM(1, S["hidden"], batch_first=True); self.out = torch.nn.Linear(S["hidden"], 1); torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias); self.b0 = float(b0)
    def forward(self, seq): return self.b0 + torch.clamp(self.out(self.rnn(seq)[1][0][-1])[:, 0], -LVB, LVB)
def fit(job):   # one fit of a network. "val": on the rows before VAL_FROM, giving the loss on the validation rows after each pass. "all": on the rows before 2016 for nep passes, giving the forecast on the scored rows
    kind, rung, seed, mode, nep = job; S = SZ[kind]; seq = S.get("seq", 0); gn = kind == "gn"; P = GNP if gn else POOLS[rung]; torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed); t1 = time.time(); PP, POS = G["PP"], G["POS"]
    tr = P["fit"] if mode == "val" else P["pre"]; tr = tr[POS[tr] >= seq] if seq else tr; npass = len(tr) if S["share"] >= 1 else int(math.ceil(S["share"] * len(tr))); bs = min(S["batch"], npass)
    if gn:
        net = Gauss(S, P["b0"]); yy = P["y"]
        def fwd(rows): return net(torch.from_numpy(P["YP"][PP[rows][:, None] + OFFS[seq]]).unsqueeze(-1))
        def loss(rows): lv = fwd(rows); return 0.5 * (lv + torch.from_numpy(yy[rows]) ** 2 * torch.exp(-lv))   # the Gaussian log-likelihood with zero mean, less a constant
    else:
        cols = P["st"] if seq else list(range(P["X"].shape[1])); w = torch.tensor(P["w"], dtype=torch.float32); zz = ZS[P["lab"]]; sq = SEQS[P["lab"]] if seq else None; net = Net(len(cols), S, P["q0"])
        def fwd(rows): return net(torch.from_numpy(P["X"][rows][:, cols]), torch.from_numpy(sq[PP[rows][:, None] + OFFS[seq]]).unsqueeze(-1) if seq else None)
        def loss(rows): d = torch.from_numpy(zz[rows])[:, None] - fwd(rows); return (torch.maximum(A_ * d, (A_ - 1) * d) * w).sum(1)
    opt = torch.optim.Adam(net.parameters(), lr=S["lr"]); ch = max(1024, 32768 * 21 // max(seq, 21)); curve = []
    def over(rows, f):
        with torch.no_grad(): return np.concatenate([f(rows[i:i + ch]).numpy() for i in range(0, len(rows), ch)])
    if mode == "val":
        vr = P["val"][::S["valstep"]]; assert POS[vr].min() >= seq
        base = float(np.mean(0.5 * (P["b0"] + yy[vr].astype(float) ** 2 * math.exp(-P["b0"])))) if gn else float(sum(P["w"][j] * M.pin(zz[vr].astype(float), P["q0"][j], a).mean() for j, a in enumerate(AL)))
    for ep in range(nep):
        for g_ in opt.param_groups: g_["lr"] = S["lr"] * S["decay"] ** ep
        perm = rng.permutation(tr)[:npass]
        for i in range(0, len(perm) - bs + 1, bs):
            opt.zero_grad(); loss(perm[i:i + bs]).mean().backward()
            if seq: torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
        if mode == "val": v = float(over(vr, loss).mean()); curve.append(v - base if gn else v / base)   # the Gaussian network: its loss less that of a constant variance, nats a stock-day; the others: ratio to the pooled quantiles' loss
    par = [p_.detach().numpy() for p_ in net.parameters()]; out = curve if mode == "val" else over(P["out"] if gn else G["TEI"], fwd).astype(np.float32)
    return (kind, rung, seed, mode), out, time.time() - t1, int(sum(p_.size for p_ in par)), dig(*par)
def rawX(rung, rows):   # the inputs of the trees on a rung, as r169 feeds them (not centred)
    lab, ordv, ex = RUNG[rung]; X = FE[lab][rows, :5].copy()
    if ordv: X[:, 0] = LOGO[lab][rows]
    return X if ex is None else np.hstack([X, EXTRA[ex][rows]])
def tree(job):   # one fit of boosted trees on the rows before 2016 of a rung (before VAL_FROM for the grid)
    what, rung, li, cfg = job; t1 = time.time(); ok = POOLS[rung]["pre"]; lab = RUNG[rung][0]; X = rawX(rung, ok); z = ZS[lab][ok]; a = None if li is None else AL[li]; Xte = None if what == "grid" else rawX(rung, G["TEI"]); HG = HistGradientBoostingRegressor
    if what == "plain": h = HG(loss="quantile", quantile=a, random_state=0, **C.HGB).fit(X, z); out = h.predict(Xte).astype(np.float32); d_ = dig(h.predict(X[:200000]), int(h.n_iter_))   # r169's fit (r140's settings, scikit-learn's default early stopping)
    elif what == "grid":
        f = G["DD"][ok] < G["VALD"]; h = HG(loss="quantile", quantile=a, random_state=0, max_iter=ITMAX, max_depth=cfg[0], learning_rate=cfg[1], early_stopping=False).fit(X[f], z[f]); zv = z[~f].astype(float)
        out = [float(M.pin(zv, p_, a).mean()) for it, p_ in enumerate(h.staged_predict(X[~f]), 1) if it % ITSTEP == 0]; d_ = dig(np.array(out))
    elif what == "tuned": h = HG(loss="quantile", quantile=a, random_state=0, max_iter=cfg[2], max_depth=cfg[0], learning_rate=cfg[1], early_stopping=False).fit(X, z); out = h.predict(Xte).astype(np.float32); d_ = dig(h.predict(X[:200000]))
    else:   # "lz": the first stage of the two-stage trees, a squared-loss fit of the floored log|z| (r169's settings); the second stage is one pooled quantile of z over the fitted multiplier
        h = HG(random_state=0, **C.HGB).fit(X, np.log(np.maximum(np.abs(z), R9.FLOOR))); fo = h.predict(X); c = float(fo.mean()); qs = [float(np.quantile(z.astype(float) / np.exp(fo - c), a_)) for a_ in AL]; out = ((h.predict(Xte) - c).astype(np.float32), qs); d_ = dig(fo[:200000], c, qs)
    return job, out, time.time() - t1, d_
def nw(s):   # a daily series' mean over its standard error, Bartlett weights on ten lags (r124's convention); null on fewer than twelve days
    if len(s) < 12: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
def counts(nd, blk, nb, rng):   # circular block bootstrap over days: nb rows giving how often each day is drawn (r175's)
    nbk = int(math.ceil(nd / blk)); st = rng.integers(0, nd, size=(nb, nbk)); bi = ((st[:, :, None] + np.arange(blk)[None, None, :]) % nd).reshape(nb, -1)[:, :nd]; return np.stack([np.bincount(r_, minlength=nd) for r_ in bi]).astype(float)
def walk(o, path=()):   # every leaf of the result that is a number or null, with its path
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, path + (str(k),))
    elif isinstance(o, (list, tuple)):
        for v in o: yield from walk(v, path)
    elif o is None or (isinstance(o, (int, float)) and not isinstance(o, bool)): yield path, o
def fit_and_store():   # everything that is estimated, then the forecasts of the scored rows written to the rows file; no table is made here
    if HAVE and not os.path.exists(ROWS): sys.exit("r173 stops: %s is missing. r169 writes it when its full run ends (data/panels/crsp_universe/r169rows.npz). This script does not estimate the model with a leverage term or r169's trees again on the full universe; run tools/r169_what_the_learner_learns.py first." % os.path.basename(ROWS))
    if CHECK and not os.path.exists(CHECK): sys.exit("r173 stops: r169's result file is missing (%s); the conventional forecasts and the trees are checked against it before any fit." % os.path.basename(CHECK))
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu, nu = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    if MAXN: keep = nid < MAXN; assert keep[:int(keep.sum())].all(); nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7))
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); n = len(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; nte = int(te.sum())
    day = dd.astype("datetime64[D]"); D16 = np.datetime64("2016-01-01"); assert (day[pre] < D16).all() and (day[te] >= D16).all() and (np.diff(te.astype(np.int8))[np.diff(nid) == 0] >= 0).all(), "the split between estimation rows and scored rows is not at 2016"
    yr = day.astype("datetime64[Y]").astype(int) + 1970; VALD = int((np.datetime64(VAL_FROM) - np.datetime64("1970-01-01")).astype(int)); FPE = {}; FPS = {}; SEC = {}
    if CHANGE:   # the experiment of the header: every return of the scored period is changed, and whatever is estimated must stay bit-identical
        rng = np.random.default_rng(12345); k = int(te.sum()); y = y.copy(); y[te] = y[te] * rng.choice([-1.0, 1.0], k) * np.exp(0.5 * rng.standard_normal(k)); lg("the experiment: every return from 2016 on has been changed (random sign, lognormal factor); nothing will be scored")
    if HAVE:
        K9 = np.load(ROWS); assert len(K9["vL"]) == n and len(K9["q_L_0"]) == nte, "the rows file of r169 is not on these stocks"; vL, muL, nuL, hL = (K9[k].astype(float) for k in ("vL", "muL", "nuL", "hL")); aF, aB = K9["aF"], K9["aB"]; lg("the scale of the model with a leverage term, r169's trees and its kinds of day read from %s" % os.path.basename(ROWS))
        if not MAXN:
            K7 = np.load(os.path.join(UD, "r157rows.npz"))
            for li, a in enumerate(AL): dev = float(np.quantile(np.abs((muL + np.sqrt(vL) * tqrow(a, nuL))[te] / K7["lev_%d" % li].astype(float)[te] - 1), 0.999)); assert dev < 1e-3, "r157's stored forecast is not reproduced (%.5f)" % dev
            del K7; lg("r157's stored forecasts reproduced")
    else:   # code test only: r169's own steps (its lines 132 and 133)
        Clock, gd, nrs = C7.clock_factory(C7._lib(), y, nid, dd, typ, te, 0.01, 100.0)
        with Pool(NW) as pool: S0 = L7.routine((y, typ, te, nid, cut), Clock, False, None, pool); S1 = L7.routine((y, typ, te, nid, cut), Clock, True, S0["X"], pool)
        vL, muL, nuL, hL = (np.ascontiguousarray(np.broadcast_to(S1[k], y.shape)).astype(float) for k in ("v", "mu", "nu", "h")); lg("code test: the model with a leverage term estimated on %d stocks by r169's steps" % N)
    FPE["the scale of the model with a leverage term on the rows before 2016"] = dig(vL[pre], muL[pre], nuL[pre], hL[pre])
    SCL = {"g": (mu, sig, nu, None), "m": (mu7, np.sqrt(v7), nu7, np.sqrt(h7)), "L": (muL, np.sqrt(vL), nuL, np.sqrt(hL))}   # mean, scale, degrees of freedom, square root of the ordinary variance
    R9.G.update(S=cut, y=y, SC={k: (np.broadcast_to(v[0], y.shape), v[1]) for k, v in SCL.items()})
    with Pool(NW) as pool: res = pool.map(R9.feat, range(N), chunksize=4)
    for lab in SCL: FE[lab] = np.concatenate([o[lab] for o in res]); ZS[lab] = np.ascontiguousarray(FE[lab][:, 5])
    del res; lg("%d stocks, %d stock-days, %d scored: r169's inputs built on three scales" % (N, n, nte))
    for lab in ("m", "L"): LOGO[lab] = np.log(np.maximum(SCL[lab][3], 1e-6)).astype(np.float32)
    since, to = since_to(r0, nid, cut); EXTRA["cal"] = np.column_stack([r0, r1, since]).astype(np.float32); EXTRA["ann"] = np.column_stack([r0, r1, since, to, np.log(v7 / h7)]).astype(np.float32); assert np.isfinite(EXTRA["ann"]).all()
    RU = {}
    for key in ("g", "m", "L", "mo", "Lo"):   # r169's line 146: the rule, fitted on the rows before 2016; on "mo" and "Lo" its log-scale term holds the ordinary variance
        lab, ordv, _ = RUNG[key]; F = FE[lab]; X5 = F[:, :5].copy(); z = F[:, 5].astype(float)
        if ordv: X5[:, 0] = LOGO[lab]
        fin = np.isfinite(F).all(1) & np.isfinite(X5[:, 0]); ok = fin & pre; lbar = float(X5[ok, 0].astype(float).mean()); Dm = R9.design(np.where(fin[:, None], X5, 0.0), lbar); lz = np.log(np.maximum(np.abs(z), R9.FLOOR)); b = np.linalg.lstsq(Dm[ok], lz[ok], rcond=None)[0]; f = Dm @ b; c = float(f[ok].mean()); f = np.where(fin, f - c, 0.0); del Dm, lz
        RU[key] = dict(f=f, ok=ok, b=b, qP=[float(np.quantile(z[ok], a)) for a in AL], qR=[float(np.quantile((z / np.exp(f))[ok], a)) for a in AL]); FPE["the rule and its pooled quantiles, rung " + key] = dig(b, c, lbar, RU[key]["qP"], RU[key]["qR"], f[pre])
        if HAVE and not ordv: m_ = pre if CHANGE else np.ones(n, bool); dev = float(np.abs(f - K9["rule_" + lab].astype(float))[m_].max()); assert dev < 1e-3, "the rule on the scale %s is not r169's stored one (%.5f)" % (lab, dev)
    lg("the rule fitted on three scales%s, and with the ordinary variance in its log-scale term on two" % (" and equal to r169's stored one" if HAVE else ""))
    if not HAVE:   # code test only: r169's kinds of ordinary day (its lines 156 to 158)
        zL = ZS["L"].astype(float); shock = np.abs(zL) > R9.ZS; cnt = pd.Series(shock).groupby(dd).mean(); sb = shock & np.isin(dd, cnt[cnt >= R9.BROAD].index.values); sf = shock & ~sb
        def after(flag): c_ = np.concatenate([[0], np.cumsum(flag.astype(np.int64))]); idx = np.arange(n); lo = np.maximum(idx - R9.WIN, cut[:-1][nid]); return (c_[idx] - c_[lo]) > 0
        aB = after(sb) & ro; aF = after(sf) & ro & ~aB
    # the checks that can stop a run, before any fit: the conventional forecasts and r169's trees against what is known of them
    yte = y[te]; CONV = {}
    for li, a in enumerate(AL):
        Qc = {}
        for lab, (mu_, sc, nu_, _) in SCL.items():
            n0 = NM[lab]; ru = RU[lab]; Qc[n0] = mu_[te] + sc[te] * tqrow(a, nu_[te]); Qc[n0 + PQ] = mu_[te] + sc[te] * ru["qP"][li]; Qc[n0 + RQ] = mu_[te] + sc[te] * np.exp(ru["f"][te]) * ru["qR"][li]
            if HAVE: Qc[TN[lab]] = K9["q_%s_%d" % (lab, li)].astype(float)
        tot = float(M.pin(yte, Qc["GARCH-t"], a).sum()); gn_ = {k: 100 * (1 - float(M.pin(yte, q, a).sum()) / tot) for k, q in Qc.items() if k != "GARCH-t"}; CONV["level %g%%" % (100 * a)] = gn_
        if not MAXN:
            for k, ref in ((NM["m"], (8.42, 13.36)), (NM["L"], (9.26, 14.51))): assert abs(round(gn_[k], 2) - ref[li]) < 0.011, "%s does not reproduce its known gain (%.2f against %.2f)" % (k, gn_[k], ref[li])
        if CHECK and not CHANGE:
            ref = json.load(open(CHECK))["level %g%%" % (100 * a)][GK]; com = [k for k in gn_ if k in ref]; dv = max(abs(round(gn_[k], 2) - ref[k][0]) for k in com); assert len(com) >= (11 if HAVE else 8) and dv < 0.011, "r169's result file is not reproduced (%d forecasts in common, largest difference %.3f)" % (len(com), dv); lg("%g%%: %d forecasts in common with r169's result file, largest difference in the gain %.3f" % (100 * a, len(com), dv))
    del Qc
    # the learners' inputs, centred and scaled on the rows before 2016, and the check that none has moved on the scored days
    PP = np.arange(n) + PAD * (nid + 1); POS = np.arange(n) - cut[:-1][nid]; TEI = np.flatnonzero(te).astype(np.int32); assert POS[te].min() >= PAD, "a scored row has fewer than %d earlier rows" % PAD; G.update(PP=PP, POS=POS, TEI=TEI, DD=dd, VALD=VALD)
    DR = {}; MISS = {}; worst = (0.0, "", ""); out = (0.0, "", "")
    def drift(X, names, where):   # each column: the mean on the scored days less the mean before 2016, in estimation-period standard deviations; and how far a year of the test lies outside the yearly means before 2016
        nonlocal worst, out; by = pd.DataFrame(X).groupby(yr).mean(); e_ = by[by.index < 2016]; t_ = by[by.index >= 2016]; sh = np.nanmean(X[te], 0); DR[where] = {}
        for j, nm_ in enumerate(names):
            lo, hi = float(e_[j].min()), float(e_[j].max()); ex = max(float(t_[j].max()) - hi, lo - float(t_[j].min()), 0.0); DR[where][nm_] = {"shift of the mean on the scored days, in estimation-period standard deviations": R(sh[j]), "yearly means before 2016, lowest and highest": [R(lo), R(hi)], "yearly means 2016-2024, lowest and highest": [R(t_[j].min()), R(t_[j].max())], "furthest a year of 2016-2024 lies outside the range of the years before 2016": R(ex)}
            if abs(sh[j]) > abs(worst[0]): worst = (float(sh[j]), nm_, where)
            if ex > out[0]: out = (ex, nm_, where)
    for lab in SCL:   # the sequences: asinh of z, centred and scaled, with PAD zeros before each stock's first row
        ok = RU[lab]["ok"]; sa = np.arcsinh(ZS[lab].astype(float)); ms, ss = float(sa[ok].mean()), float(sa[ok].std()); sa = (sa - ms) / ss; ZP = np.zeros(n + PAD * (N + 1) + 1, np.float32); ZP[PP] = sa; SEQS[lab] = ZP; FPE["the sequence on scale %s: moments and the rows before 2016" % lab] = dig(ms, ss, sa[pre].astype(np.float32))
        lagged = np.r_[np.nan, sa[:-1]]; lagged[cut[:-1]] = np.nan; drift(lagged[:, None], ["asinh of yesterday's z, the last day of the sequence"], "the sequence" + ON[lab])
    for key, (lab, ordv, ex) in RUNG.items():
        F = FE[lab]; ok = RU[key if key in RU else lab]["ok"]; X = np.column_stack([LOGO[lab] if ordv else F[:, 0], np.arcsinh(F[:, 1]), np.log(np.maximum(F[:, 2], FLO)), np.log(np.maximum(F[:, 3], FLO)), F[:, 4]] + ([] if ex is None else [EXTRA[ex]])).astype(float); names = (INPO if ordv else INP) + (XN[ex] if ex else [])
        m_, s_ = X[ok].mean(0), X[ok].std(0); assert np.isfinite(m_).all() and (s_ > 0).all(); X = (X - m_) / s_; drift(X, names, ON[key].strip()); MISS[ON[key].strip()] = int((te & ~np.isfinite(X).all(1)).sum()); X = np.nan_to_num(X, nan=0.0).astype(np.float32)
        zo = ZS[lab][ok].astype(float); q0 = np.quantile(zo, AL); w = np.array([1.0 / M.pin(zo, q0[j], a).mean() for j, a in enumerate(AL)])
        POOLS[key] = dict(lab=lab, X=np.ascontiguousarray(X), st=[0] + list(range(5, X.shape[1])), q0=q0, w=w, pre=np.flatnonzero(ok).astype(np.int32), fit=np.flatnonzero(ok & (dd < VALD)).astype(np.int32), val=np.flatnonzero(ok & (dd >= VALD)).astype(np.int32))
        assert not te[POOLS[key]["pre"]].any() and len(POOLS[key]["val"]) and len(POOLS[key]["fit"]); FPE["inputs%s: moments, pooled quantiles, loss weights, the rows before 2016" % ON[key]] = dig(m_, s_, q0, w, X[pre], POOLS[key]["pre"]); del X
    gpre = np.flatnonzero(pre & (POS >= PAD)).astype(np.int32); s0 = float(y[gpre].std()); YP = np.zeros(n + PAD * (N + 1) + 1, np.float32); YP[PP] = y / s0; b0 = math.log(float(np.mean(y[gpre] ** 2))); qrows = gpre[::QSTEP]
    GNP.update(YP=YP, y=y.astype(np.float32), b0=b0, pre=gpre, fit=gpre[dd[gpre] < VALD], val=gpre[dd[gpre] >= VALD], out=np.concatenate([TEI, qrows])); FPE["the Gaussian network: unit of its input, pooled log variance, the rows before 2016"] = dig(s0, b0, YP[PP[pre]], gpre)
    lagged = np.r_[np.nan, (y[:-1] - y[gpre].mean()) / s0]; lagged[cut[:-1]] = np.nan; drift(lagged[:, None], ["yesterday's raw return, the last day of the sequence"], "the Gaussian recurrent network")
    lg("inputs centred and scaled on %d stock-days before 2016 (%d before %s, %d from it); the Gaussian network has %d with 252 earlier rows; largest shift of an input's mean on the scored days: %.3f estimation-period standard deviations (%s, %s); furthest a year of 2016-2024 lies outside the range of the yearly means before 2016: %.3f (%s, %s); scored rows with a missing input: %d"
       % (len(POOLS["g"]["pre"]), len(POOLS["g"]["fit"]), VAL_FROM, len(POOLS["g"]["val"]), len(gpre), worst[0], worst[1], worst[2], out[0], out[1], out[2], sum(MISS.values())))
    if not CHANGE: assert abs(worst[0]) < DRIFT, "an input has moved on the scored days by more than %.2f estimation-period standard deviations: %s, %s (%.3f). The header says what is done then." % (DRIFT, worst[1], worst[2], worst[0])
    # Gaussian GARCH and EGARCH by stock
    G.update(S=cut, y=y, pre=pre)
    with Pool(NW) as pool: res = pool.map(gauss, range(N), chunksize=8)
    GM = {}; GS = {}; GQ = {}; GINFO = {}; ln_ = np.diff(cut)
    for kind, nm_ in (("GARCH", GGN), ("EGARCH", EGN)):
        GM[kind] = np.repeat([o[kind][0] for o in res], ln_); GS[kind] = np.concatenate([o[kind][1] for o in res]).astype(float); zg = ((y - GM[kind]) / GS[kind])[pre]; GQ[kind] = [float(np.quantile(zg, a)) for a in AL]; par = np.array([o[kind][2] for o in res]); assert np.isfinite(GS[kind]).all() and (GS[kind] > 0).all()
        dv = [o[kind][4] for o in res if o[kind][4] is not None]; GINFO[nm_] = {"stocks whose fit did not report convergence": int(sum(o[kind][3] != 0 for o in res)), "median of each fitted number over stocks": [R(x, 4) for x in np.median(par, 0)], "rows at which the log variance met its bound": int(sum(o[kind][5] for o in res))}
        FPE[nm_ + ": fitted numbers, filtered scale before 2016, pooled quantiles"] = dig(par, GS[kind][pre], GQ[kind])
        if MAXN and dv: assert max(dv) < 1e-6, "the recursion written here does not give the package's likelihood for %s (%.2e)" % (kind, max(dv))
    del res; lg("Gaussian GARCH and EGARCH fitted by stock on the rows before 2016 and filtered by the recursion written here%s" % ("; on the estimation rows its likelihood equals the package's" if MAXN else ""))
    # the fits: validation fits and the trees' grid first; when a validation fit ends its final fits are queued, and when a grid is complete so is the tuned fit
    HERE_ = ("gc", "ga", "mo", "Lo") + (("g", "m", "L") if MAXN else ())   # rungs on which r169's trees are fitted here (a code test also fits them on r169's own three rungs, to compare with stored ones or to stand in for them)
    VJ = [("gn", None, SEEDS[0], "val", GN["epochs"])] + [(k, r, SEEDS[0], "val", SZ[k]["epochs"]) for k in ("r252", "r63", "r21", "ff") for r in ONR[k]]
    TJ = [("grid", r, li, cfg) for r in ONR["tt"] for li in range(len(AL)) for cfg in GRID] + [("plain", r, li, None) for r in HERE_ for li in range(len(AL))] + [("lz", r, None, None) for r in ONR["ts"]]
    VC = {}; EP = {}; NP = {}; ZQS = {}; TRE = {}; GR = {}; TUNE = {}; TS = {}; SEC = {"validation fits, seconds": {}, "final fits, seconds, by seed": {}, "trees, seconds": {}}; name = lambda k, r: GNN if k == "gn" else LN(k, r)
    with Pool(NW) as pool:
        pv = {j[:2]: pool.apply_async(fit, (j,)) for j in VJ}; pt = [pool.apply_async(tree, (j,)) for j in TJ]; pf = []
        while pv or pt:
            for kr in [kr for kr, ar in pv.items() if ar.ready()]:
                key, curve, sec, npar, d_ = pv.pop(kr).get(); cf = [v if math.isfinite(v) else math.inf for v in curve]; nep = next((i for i, v in enumerate(cf) if v <= min(cf) + TOL), 0) + 1; VC[name(*kr)] = [R(x, 4) for x in curve]; EP[kr] = nep; NP[kr[0]] = npar; SEC["validation fits, seconds"][name(*kr)] = R(sec, 0)
                FPE["validation fit of the %s: fitted numbers, loss by pass, passes kept" % name(*kr)] = dig(d_, np.array(curve), nep); pf += [pool.apply_async(fit, ((kr[0], kr[1], sd, "all", nep),)) for sd in SEEDS]
            for ar in [ar for ar in pt if ar.ready()]:
                pt.remove(ar); job, o_, sec, d_ = ar.get(); what, rung, li, cfg = job; FPE["trees: %s" % json.dumps(job)] = d_; SEC["trees, seconds"][json.dumps(job)] = R(sec, 0)
                if what == "plain": TRE[(rung, li)] = o_
                elif what == "tuned": TRE[("tt", rung, li)] = o_
                elif what == "lz": TS[rung] = o_
                else:
                    GR[(rung, li, cfg)] = o_
                    if all((rung, li, c_) in GR for c_ in GRID):   # the grid of this rung and level is complete: the setting with the lowest loss on the validation rows, the first of equals
                        best = min(((GR[(rung, li, c_)][i], gi, i) for gi, c_ in enumerate(GRID) for i in range(len(o_))), key=lambda t_: (t_[0], t_[1], t_[2])); c_ = GRID[best[1]]; TUNE[(rung, li)] = (c_[0], c_[1], ITSTEP * (best[2] + 1), best[0]); pt.append(pool.apply_async(tree, (("tuned", rung, li, TUNE[(rung, li)][:3]),)))
            time.sleep(0.2)
        lg("validation fits and trees done; passes kept: %s%s" % (json.dumps({name(*k): v for k, v in EP.items()}), ("; loss on the validation rows by pass: %s" % json.dumps(VC)) if SHOW or not MAXN else ""))
        for ar in pf:
            key, q, sec, npar, d_ = ar.get(); ZQS[key[:3]] = q; FPE["final fit of the %s, seed %d: fitted numbers" % (name(*key[:2]), key[2])] = d_; SEC["final fits, seconds, by seed"].setdefault(name(*key[:2]), []).append(R(sec, 0))
    lg("final fits done: %d fits of networks" % len(ZQS))
    # the Gaussian network's pooled quantiles, from every QSTEP-th estimation row with 252 earlier rows
    yq = y[qrows]; LVQ = {sd: ZQS[("gn", None, sd)][nte:].astype(float) for sd in SEEDS}; qgn = {str(sd): [float(np.quantile(yq / np.exp(0.5 * LVQ[sd]), a)) for a in AL] for sd in SEEDS}; qgn["mean"] = [float(np.quantile(yq / np.exp(0.5 * np.mean([LVQ[sd] for sd in SEEDS], 0)), a)) for a in AL]; FPE["the Gaussian network: pooled quantiles of its standardised returns"] = dig(json.dumps(qgn), *[LVQ[sd] for sd in SEEDS])
    vr = GNP["val"][::GN["valstep"]]; hv = GS["GARCH"][vr] ** 2; base = float(np.mean(0.5 * (b0 + y[vr] ** 2 * math.exp(-b0)))); GVAL = [R(base, 4), R(float(np.mean(0.5 * (np.log(hv) + (y[vr] - GM["GARCH"][vr]) ** 2 / hv))), 4), R(base + VC[GNN][EP[("gn", None)] - 1], 4)]
    for k_, v in TUNE.items(): FPE["tuned trees, the setting chosen%s, %g%%" % (ON[k_[0]], 100 * AL[k_[1]])] = dig(list(v))
    # the rows, stored before anything is scored
    SAVE = dict(n_scored=np.array([nte]), vL=vL[te].astype(np.float32), muL=muL[te].astype(np.float32), nuL=nuL[te].astype(np.float32), aF=aF[te], aB=aB[te], gg_mu=GM["GARCH"][te].astype(np.float32), gg_sig=GS["GARCH"][te].astype(np.float32), eg_mu=GM["EGARCH"][te].astype(np.float32), eg_sig=GS["EGARCH"][te].astype(np.float32))
    for key in RU: SAVE["rule_" + key] = RU[key]["f"][te].astype(np.float32)
    for (kind, rung, sd), q in ZQS.items(): SAVE["gn_%d" % sd if kind == "gn" else "%s_%s_%d" % (kind, rung, sd)] = q[:nte] if kind == "gn" else q
    for rung in sorted({k[0] for k in TRE if len(k) == 2}): SAVE["tr_" + rung] = np.column_stack([TRE[(rung, li)] for li in range(len(AL))])
    for rung in ONR["tt"]: SAVE["tt_" + rung] = np.column_stack([TRE[("tt", rung, li)] for li in range(len(AL))])
    for rung in ONR["ts"]: SAVE["ts_" + rung] = TS[rung][0]
    for k, v in SAVE.items(): FPS[k] = dig(np.asarray(v))
    if HAVE and MAXN and not CHANGE:
        for lab in SCL:
            for li in range(len(AL)): dev = float(np.abs(TRE[(lab, li)] - (K9["q_%s_%d" % (lab, li)].astype(float) - SCL[lab][0][te]) / SCL[lab][1][te]).max()); assert dev < 2e-3, "the trees fitted here on scale %s are not r169's stored ones (%.4f)" % (lab, dev)
        lg("code test: the trees fitted here on r169's three rungs equal its stored ones")
    us = lambda kind: R(np.median([1e6 * s_ / (EP[(kind, r)] * max(1, int(math.ceil(SZ[kind]["share"] * (len(GNP["pre"]) if kind == "gn" else len(POOLS[r]["pre"]))))) * max(SZ[kind].get("seq", 1), 1)) for r in ([None] if kind == "gn" else ONR[kind]) for s_ in SEC["final fits, seconds, by seed"][name(kind, r)]]), 2)
    SEC["final fits, microseconds per stock-day read, per day of the sequence and per pass, the forecasts included"] = {KN.get(k, GNN): us(k) for k in SZ}
    FITS = {"stocks": N, "stock-days": n, "stock-days scored": nte, "stock-days before 2016 in the fits: all, before the validation rows, validation rows": [len(POOLS["g"]["pre"]), len(POOLS["g"]["fit"]), len(POOLS["g"]["val"])], "stock-days before 2016 with 252 earlier rows (the Gaussian network): all, before the validation rows, validation rows, rows behind its pooled quantile": [len(gpre), len(GNP["fit"]), len(GNP["val"]), len(qrows)],
            "pooled quantiles of z before 2016: plain, after the rule": {k: [RU[k]["qP"], RU[k]["qR"]] for k in RU}, "the rule's coefficients": {k: [R(x, 4) for x in RU[k]["b"]] for k in RU}, "pooled quantiles of the standardised return before 2016": {GGN: GQ["GARCH"], EGN: GQ["EGARCH"], GNN: qgn}, "two-stage trees: pooled quantiles of z over the fitted multiplier": {r: TS[r][1] for r in TS},
            "tuned trees: depth, learning rate and iterations chosen on the validation rows; that loss as a ratio to the loss of r140's setting without early stopping": {"%s, %g%%" % (ON[r].strip(), 100 * AL[li]): [v[0], v[1], v[2], R(v[3] / GR[(r, li, (3, 0.06))][min(250, ITMAX) // ITSTEP - 1], 5)] for (r, li), v in TUNE.items()},
            "validation loss after each pass (the quantile learners: ratio to the pooled quantiles' loss; the Gaussian network: its loss less that of a constant variance, nats a stock-day)": VC, "passes kept": {name(*k): v for k, v in EP.items()}, "learners whose lowest validation loss is at the last pass allowed": [name(*k) for k, v in EP.items() if v == SZ[k[0]]["epochs"]], "numbers fitted in one network": {KN.get(k, GNN): v for k, v in NP.items()},
            "the Gaussian network on its validation rows, loss in nats a stock-day: a constant variance; Gaussian GARCH by stock, whose fit includes those rows; the network of the validation fit at the pass kept, whose fit does not": GVAL,
            "stock-days before 2016 that a recurrent fit can use (the five inputs present and as many earlier rows as the sequence is long)": {str(s_): int((POS[POOLS["g"]["pre"]] >= s_).sum()) for s_ in (21, 63, 252)}, "the check on the inputs": DR, "scored rows where an input is missing (set to its mean before 2016)": MISS, GGN + " and " + EGN: GINFO, "gain over GARCH-t before the fits, pct (not rounded)": CONV, "time": SEC, "trees fitted here with r169's settings": list(HERE_), "seeds": list(SEEDS), "seconds to the end of the fits": R(time.time() - t0, 0)}
    os.makedirs(STORE, exist_ok=True); np.savez(ROWF, **SAVE); json.dump(FITS, open(FITF, "w"), indent=1); json.dump({"estimated before 2016": FPE, "forecasts of the scored rows": FPS}, open(FPF, "w"), indent=1)
    lg("the forecasts of the scored rows (%d arrays) and what was estimated are stored%s before anything is scored" % (len(SAVE), " under the temporary directory" if MAXN else " under data/panels/crsp_universe"))
    bad = [k for k, v in SAVE.items() if not np.isfinite(np.asarray(v, float)).all()]; assert not bad, "stored, and not finite: %s" % bad   # checked after the store, so that the fits are not lost with it
    for d_ in (G, POOLS, SEQS, ZS, FE, EXTRA, LOGO, GNP): d_.clear()   # the scoring reads the stored rows and nothing of the fits
    if CHANGE:
        ref = json.load(open(os.path.join(TESTD, "r173_fingerprints.json"))); a_, b_ = ref["estimated before 2016"], FPE; assert set(a_) == set(b_), "the two runs did not estimate the same things"; bad = [k for k in a_ if a_[k] != b_[k]]; sa_, sb_ = ref["forecasts of the scored rows"], FPS; moved = sum(sa_[k] != sb_[k] for k in sa_)
        assert not bad, "changing the returns of the scored period changed something estimated before it: %s" % bad[:10]
        lg("the experiment: with every return from 2016 on changed, all %d fingerprints of what is estimated (fitted numbers of every network and tree, moments, pooled quantiles, the rule, validation losses, passes kept, the trees' settings) are bit-identical to the unchanged run's, and %d of the %d stored arrays of scored-row forecasts differ" % (len(a_), moved, len(sa_))); sys.exit(0)
def partners(kind, rung):   # what a learner on a rung is set against: (what the partner is and how its inputs and pooling compare with the learner's, the partner's name)
    lab, ordv, ex = RUNG[rung]; n0 = NM[lab]; rec = kind in ("r21", "r63", "r252"); tre = TN[lab] if rung in TN else LN("tr", rung); P = [("the scale's own Student-t quantile, which has a number per stock", n0), ("one pooled quantile on the same scale", n0 + PQ)]
    if ex: P.append(("the rule and one pooled quantile on the same scale; the rule has no calendar input, so the two do not have the same information", n0 + RQ))
    elif rec: P.append(("the rule and one pooled quantile on the same scale; same pooling; the rule has five summaries of the returns that the learner reads day by day, so the learner has more", n0 + (ROQ if ordv else RQ)))
    else: P.append(("the rule and one pooled quantile on the same scale; same five inputs, same pooling; the two differ in form and in how they are fitted", n0 + (ROQ if ordv else RQ)))
    if kind == "tr": pass
    elif kind == "tt": P.append(("r169's trees on the same scale; same inputs and pooling, r140's settings with scikit-learn's default early stopping", tre))
    elif kind == "ts": P.append(("r169's trees on the same scale; same inputs and pooling; they fit the quantile directly", tre))
    elif rec: P.append(("trees on the same rung; same pooling; the trees have five summaries of the returns that the learner reads day by day", tre))
    else: P.append(("trees on the same rung; same inputs, same pooling; another learner", tre))
    if rung == "gc": P += [("the same learner without the calendar inputs", LN(kind, "g") if kind != "tr" else TN["g"]), ("the model, which has the date and each firm's announcement history where the learner has the date only", NM["m"])]
    if rung == "ga": P += [("the same learner with the three calendar inputs only", LN(kind, "gc")), ("the same learner without calendar inputs", LN(kind, "g") if kind != "tr" else TN["g"]), ("the model, whose announcement multiple the learner is given", NM["m"]), ("the model with the rule and one pooled quantile", NM["m"] + RQ)]
    if ordv: P.append(("the same learner with the full scale in its log-scale input", LN(kind, lab) if kind != "tr" else TN[lab]))
    if rec: P.append(("the network on the same rung, which has five summaries in place of the sequence", LN("ff", rung)))
    if kind in ("r63", "r252"): P.append(("the recurrent network reading 21 days on the same rung", LN("r21", rung)))
    return P
def score():   # every table, from the stored rows alone
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K = np.load(ROWF); FITS = json.load(open(FITF)); K9 = np.load(ROWS) if HAVE else None; te_ = Z["te"]; keep = (Z["nid"] < MAXN) if MAXN else np.ones(len(te_), bool); ks = keep & te_; kt = keep[te_]
    y = Z["y"][ks].astype(float); dd = Z["d"][ks]; nid = Z["nid"][ks].astype(np.int64); typ = Z["typ"][ks]; nte = len(y); assert nte == int(K["n_scored"][0]), "the stored rows are not on these stocks"; f64 = lambda v: np.asarray(v, float); SEEDS_ = tuple(FITS["seeds"])
    SCL = {"g": (f64(Z["mu"][ks]), f64(Z["sig"][ks]), f64(Z["nu"][ks])), "m": (f64(W["mu"][ks]), np.sqrt(f64(W["v"][ks])), f64(W["nu"][ks])), "L": (f64(K["muL"]), np.sqrt(f64(K["vL"])), f64(K["nuL"]))}; del Z, W
    day = dd.astype("datetime64[D]"); crash = (day >= CR0) & (day <= CR1); yr = day.astype("datetime64[Y]").astype(int) + 1970; Y0 = int(yr.min()); YEARS = list(range(Y0, int(yr.max()) + 1)); kind_ = np.where(typ == 0, 0, np.where(typ == 1, 1, np.where(K["aF"], 2, np.where(K["aB"], 3, 4))))
    days = np.unique(dd); nd = len(days); dpos = np.searchsorted(days, dd); NC = 10 * len(YEARS); code = (yr - Y0) * 10 + crash * 5 + kind_; cell = dpos * NC + code; CNT = np.bincount(cell, minlength=nd * NC).reshape(nd, NC).astype(float); cy, cc, ck = np.arange(NC) // 10 + Y0, (np.arange(NC) // 5) % 2, np.arange(NC) % 5
    ALLC = np.ones(NC, bool); CRC = cc == 1; CALM = cc == 0; KINDS = (("reaction days", ck == 0), ("day after", ck == 1), ("ordinary days after a firm-specific shock", ck == 2), ("ordinary days after a market-wide shock", ck == 3), ("other ordinary days", ck == 4)); THREE = (("all days", ALLC), ("the crash", CRC), ("outside the crash", CALM))
    BRG = THREE + (("reaction days", ck == 0), ("day after", ck == 1), ("ordinary days", ck >= 2)) + KINDS[2:]; su, sidx = np.unique(nid, return_inverse=True); CN = counts(nd, min(BLK, nd), NB, np.random.default_rng(0)); NCNT = np.bincount(code, minlength=NC).astype(float)
    daily = lambda v: np.bincount(cell, weights=v, minlength=nd * NC).reshape(nd, NC)
    def stats2(Dm, cols): s = Dm[:, cols].sum(1); c = CNT[:, cols].sum(1); okd = c > 0; return [nw(s[okd] / c[okd]), nw(s)]   # the statistic on daily means over the rows of the subset (r124's), and on daily sums over all scored days (the test of the points)
    OUT = {"universe": "the 1,830 stocks and rows of r116; every form estimated on days before 2016 and scored on 2016-2024; every table is made from the stored rows", "predictions_written_before_run": "see the script header", "stock-days scored": nte, "scored days": nd,
           "signs": "A ahead of B, or A less B: the loss of B minus the loss of A, so positive means that A, the first named, has the lower loss. Points are points of GARCH-t's loss over all scored days.",
           "statistics": "each figure in points is followed by two statistics: on daily means over the rows of the subset (r124's routine, Bartlett weights on ten lags), and on daily sums over all scored days (the test of the points). A statistic is null when the subset has fewer than twelve days.",
           "bootstrap": "circular blocks of %d days, %d draws, seed 0; the 5th and 95th percentile" % (min(BLK, nd), NB), "ratios": "every ratio is taken from sums that are not rounded, and none is stored (null) when its denominator is under %g points" % MINPTS,
           "slopes": "d/dw of the loss of w A + (1 - w) B, points per unit weight, with the statistic on daily sums. At weight zero a negative slope means that weight on A lowers B's loss (B does not contain A). At weight one a positive slope means that weight on B lowers A's loss (A does not contain B).",
           "seeds": "a network's forecast is the average over %d seeds; beside its figures the same figure for each seed alone is given as the lowest and the highest" % len(SEEDS_), "sizes": {"network": FF, "recurrent networks": {"21 days": R21, "63 days": R63, "252 days": R252}, "Gaussian recurrent network": GN, "validation rows from": VAL_FROM, "tolerance for the passes kept": TOL, "tuning grid of the trees (depth, learning rate), iterations to %d by %d" % (ITMAX, ITSTEP): [list(c) for c in GRID], "r169's tree settings": C.HGB},
           "inputs": {"network": INP, "recurrent networks": ["asinh of z on each day of the sequence", INP[0]], "Gaussian recurrent network": ["the raw return on each of the last 252 days, in units of the pooled standard deviation before 2016"], "calendar inputs": XN["cal"], "calendar inputs and the model's announcement multiple": XN["ann"], "rungs with the ordinary variance": INPO}, "what was estimated, and the time it took": FITS}
    WHAT = {}; pool_ = "one fit for all stocks; no number per stock beyond the scale it stands on"
    for li, a in enumerate(AL):
        Q = {}; SD = {}; o = {}; zq = lambda lab, v: SCL[lab][0] + SCL[lab][1] * f64(v)
        for lab, (mu_, sc, nu_) in SCL.items():   # the conventional forecasts and r169's trees, named as in r169
            n0 = NM[lab]; qP, qR = FITS["pooled quantiles of z before 2016: plain, after the rule"][lab]; Q[n0] = mu_ + sc * tqrow(a, nu_); Q[n0 + PQ] = mu_ + sc * qP[li]; Q[n0 + RQ] = mu_ + sc * np.exp(f64(K["rule_" + lab])) * qR[li]
            if HAVE: q9 = f64(K9["q_%s_%d" % (lab, li)]); Q[TN[lab]] = q9[kt] if len(q9) == len(kt) else q9; assert len(Q[TN[lab]]) == nte, "r169's stored trees are not on these stocks"
            WHAT[n0] = "per stock: the scale and a Student-t quantile"; WHAT[n0 + PQ] = "the scale per stock; one quantile for all stocks"; WHAT[n0 + RQ] = "the scale per stock; seven regression numbers and one quantile for all stocks; r169's five inputs"
        for key in ("mo", "Lo"): lab = RUNG[key][0]; Q[NM[lab] + ROQ] = SCL[lab][0] + SCL[lab][1] * np.exp(f64(K["rule_" + key])) * FITS["pooled quantiles of z before 2016: plain, after the rule"][key][1][li]; WHAT[NM[lab] + ROQ] = "as the rule, with the ordinary variance in its log-scale term"
        for nm_, k_ in ((GGN, "gg"), (EGN, "eg")):
            Q[nm_] = f64(K[k_ + "_mu"]) + f64(K[k_ + "_sig"]) * stats.norm.ppf(a); Q[nm_ + PQ] = f64(K[k_ + "_mu"]) + f64(K[k_ + "_sig"]) * FITS["pooled quantiles of the standardised return before 2016"][nm_][li]; WHAT[nm_] = "per stock: four or five numbers fitted on its rows before 2016, a Gaussian quantile; past returns only"; WHAT[nm_ + PQ] = "the same scale; one quantile for all stocks"
        for key in K.files:   # trees fitted here
            if key[:3] == "tr_" and not (HAVE and key[3:] in TN): Q[LN("tr", key[3:])] = zq(RUNG[key[3:]][0], K[key][:, li]); WHAT[LN("tr", key[3:])] = "%s; r169's settings; inputs: %s" % (pool_, "the five" + (" with the ordinary variance in the first" if RUNG[key[3:]][1] else "") + ("" if RUNG[key[3:]][2] is None else " and " + "; ".join(XN[RUNG[key[3:]][2]])))
        for r in ONR["tt"]: Q[LN("tt", r)] = zq(r, K["tt_" + r][:, li]); WHAT[LN("tt", r)] = "%s; r169's five inputs; depth, learning rate and iterations chosen on %s to 2015" % (pool_, VAL_FROM)
        for r in ONR["ts"]: Q[LN("ts", r)] = SCL[r][0] + SCL[r][1] * np.exp(f64(K["ts_" + r])) * FITS["two-stage trees: pooled quantiles of z over the fitted multiplier"][r][li]; WHAT[LN("ts", r)] = "%s; trees fitted to the floored log|z| by squared loss on r169's five inputs, then one quantile for all stocks" % pool_
        for k in NETS:
            for r in ONR[k]:
                lab = RUNG[r][0]; SD[LN(k, r)] = [(lambda sd_=sd, k_=k, r_=r, lab_=lab: zq(lab_, K["%s_%s_%d" % (k_, r_, sd_)][:, li])) for sd in SEEDS_]; Q[LN(k, r)] = zq(lab, np.mean([K["%s_%s_%d" % (k, r, sd)][:, li] for sd in SEEDS_], 0))
                WHAT[LN(k, r)] = "%s; %d seeds averaged; inputs: %s%s%s" % (pool_, len(SEEDS_), ("the stock's last %d values of z in order and the " % SZ[k]["seq"] + (INPO[0] if RUNG[r][1] else INP[0])) if "seq" in SZ[k] else ("the five" + (" with the ordinary variance in the first" if RUNG[r][1] else "")), "" if RUNG[r][2] is None else " and " + "; ".join(XN[RUNG[r][2]]), "" if SZ[k]["share"] >= 1 else "; each pass of a fit reads a random %.3f of the estimation rows" % SZ[k]["share"])
        qg = FITS["pooled quantiles of the standardised return before 2016"][GNN]; LV = {sd: f64(K["gn_%d" % sd]) for sd in SEEDS_}; lvm = np.mean([LV[sd] for sd in SEEDS_], 0); Q[GNN] = np.exp(0.5 * lvm) * stats.norm.ppf(a); Q[GNN + OWNQ] = np.exp(0.5 * lvm) * qg["mean"][li]
        SD[GNN] = [(lambda sd_=sd: np.exp(0.5 * LV[sd_]) * stats.norm.ppf(a)) for sd in SEEDS_]; SD[GNN + OWNQ] = [(lambda sd_=sd: np.exp(0.5 * LV[sd_]) * qg[str(sd_)][li]) for sd in SEEDS_]
        WHAT[GNN] = "one fit for all stocks and no number per stock; %d seeds averaged in the log variance; inputs: the stock's last 252 raw returns; zero mean; a Gaussian quantile; each pass of a fit reads a random %.3f of the estimation rows" % (len(SEEDS_), GN["share"]); WHAT[GNN + OWNQ] = "the same scale; one quantile for all stocks, from every %d-th estimation row" % QSTEP
        assert all(np.isfinite(q).all() for q in Q.values()), "a forecast is not finite"; Lc = {}
        def Ls(nm_):
            if nm_ not in Lc: Lc[nm_] = M.pin(y, Q[nm_], a)
            return Lc[nm_]
        tot = float(Ls("GARCH-t").sum()); pts = lambda Dm, cols: R(100 * Dm[:, cols].sum() / tot); P3 = lambda Dm, cols: [pts(Dm, cols)] + stats2(Dm, cols)
        def seedl(nm_): return [M.pin(y, f(), a) for f in SD[nm_]] if nm_ in SD else None
        def pair(nA, nB, LS=None):   # A less B on every cut, the two slopes, the interval, and the two ratios of the losses
            LA, LB = Ls(nA), Ls(nB); d = LB - LA; Dm = daily(d); g_ = Q[nA] - Q[nB]; S0 = daily(((y <= Q[nB]) - a) * g_); S1 = daily(((y <= Q[nA]) - a) * g_); db = (Dm.sum(1) * 100 / tot) @ CN.T; dc = (Dm[:, CALM].sum(1) * 100 / tot) @ CN.T; ra = np.bincount(sidx, weights=LA) / np.bincount(sidx, weights=LB)
            p = {k: P3(Dm, c) for k, c in THREE}; p["by year"] = {str(k): P3(Dm, cy == k) for k in YEARS}; p["by kind of day: all days, outside the crash"] = {k: [P3(Dm, c), P3(Dm, c & CALM)] for k, c in KINDS}
            p["interval, points, 5th and 95th percentile: all days, outside the crash"] = [[R(np.quantile(db, 0.05)), R(np.quantile(db, 0.95))], [R(np.quantile(dc, 0.05)), R(np.quantile(dc, 0.95))]]
            p["slope of the loss at weight zero on the first, points per unit weight and its statistic: all days, the crash, outside the crash"] = [[R(100 * S0[:, c].sum() / tot), nw(S0[:, c].sum(1))] for k, c in THREE]; p["slope of the loss at weight one on the first: the same"] = [[R(100 * S1[:, c].sum() / tot), nw(S1[:, c].sum(1))] for k, c in THREE]
            p["loss of the first over loss of the second: ratio of the sums over all scored days; median over stocks of the ratio by stock; stocks with a ratio under one, pct"] = [R(LA.sum() / LB.sum(), 4), R(np.median(ra), 4), R(100 * (ra < 1).mean(), 1)]
            if LS is not None: sl = np.array([[100 * (LB - l_)[m_].sum() / tot for m_ in (slice(None), crash, ~crash)] for l_ in LS]); p["each seed alone, points, lowest and highest: all days, the crash, outside the crash"] = [[R(sl[:, j].min()), R(sl[:, j].max())] for j in range(3)]
            return p
        o[GK] = {}; o["gain over GARCH-t of each seed alone, pct of its loss"] = {}; o["breach, pct"] = {}
        for nm_, q in Q.items():
            if nm_ != "GARCH-t": o[GK][nm_] = [R(100 * (1 - Ls(nm_).sum() / tot), 2)] + stats2(daily(Ls("GARCH-t") - Ls(nm_)), ALLC)   # the gain and its two statistics
            hb = np.bincount(code, weights=(y <= q).astype(float), minlength=NC); o["breach, pct"][nm_] = {k: (R(100 * hb[c].sum() / NCNT[c].sum(), 2) if NCNT[c].sum() > 0 else None) for k, c in BRG}
        for k_, ref in FITS["gain over GARCH-t before the fits, pct (not rounded)"]["level %g%%" % (100 * a)].items(): assert k_ in o[GK] and abs(o[GK][k_][0] - ref) < 0.011, "the stored rows do not give the gain computed before the fits: %s" % k_
        PR = {}; SH = {}; gap = lambda n1, n2: float((Ls(n2) - Ls(n1)).sum())   # n1 ahead of n2, in units of loss
        for k in NETS + ("tt", "ts", "tr"):
            for r in (ONR[k] if k != "tr" else [key[3:] for key in K.files if key[:3] == "tr_" and key[3:] not in TN]):
                nA = LN(k, r); LS = seedl(nA); lab, ordv, ex = RUNG[r]; PR[nA] = {nB: dict({"the partner": what}, **pair(nA, nB, LS)) for what, nB in partners(k, r)}
                if LS is not None: o["gain over GARCH-t of each seed alone, pct of its loss"][nA] = [R(100 * (1 - l_.sum() / tot), 2) for l_ in LS]
                if ex is None: den = gap(nA, NM[lab] + PQ); SH[nA] = R(100 * gap(NM[lab] + (ROQ if ordv else RQ), NM[lab] + PQ) / den, 1) if 100 * den / tot >= MINPTS else None
                del LS
        o["the learners: each ahead of each partner (named, with what it is), points and the two statistics, by period, by year and by kind of day"] = PR; o["share of the learner's lead over one pooled quantile that the rule with one pooled quantile on the same scale has, pct (null when that lead is under %g points)" % MINPTS] = SH
        # the Gaussian recurrent network on the ladder
        LADDER = [GGN, GGN + PQ, EGN, EGN + PQ, "GARCH-t", "GARCH-t" + PQ, "GARCH-t" + RQ, TN["g"], NM["m"], NM["m"] + RQ, NM["L"], NM["L"] + RQ]; GP = {}
        for nA in (GNN, GNN + OWNQ): LS = seedl(nA); GP[nA] = {nB: pair(nA, nB, LS) for nB in LADDER}; o["gain over GARCH-t of each seed alone, pct of its loss"][nA] = [R(100 * (1 - l_.sum() / tot), 2) for l_ in LS]; del LS
        STEPS = (("a Student-t tail and its likelihood by stock (Gaussian GARCH to GARCH-t)", GGN, "GARCH-t"), ("the date and the announcement variance (GARCH-t to the model)", "GARCH-t", NM["m"]), ("a leverage term (the model to the model with a leverage term)", NM["m"], NM["L"]), ("the rule and one pooled quantile on that scale", NM["L"], NM["L"] + RQ))
        place = {}; Dg = lambda n1, n2: daily(Ls(n2) - Ls(n1)); DS = {s_: Dg(n2, n1) for s_, n1, n2 in STEPS}   # n1 ahead of n2, by day and cell; the steps add up, with what is left, to the network's lead over Gaussian GARCH
        for nA in (GNN, GNN + OWNQ):
            Dl, Dr = Dg(nA, GGN), Dg(nA, NM["L"] + RQ); place[nA] = {}
            for per, c in THREE:
                lead = float(Dl[:, c].sum()); big = 100 * lead / tot >= MINPTS; sh = lambda Dm: [R(100 * Dm[:, c].sum() / lead, 1) if big else None]
                place[nA][per] = {"lead over Gaussian GARCH by stock: points and the two statistics": P3(Dl, c), "the steps of the conventional ladder: points, the two statistics, and pct of that lead (null when the lead is under %g points)" % MINPTS: {s_: P3(Dm, c) + sh(Dm) for s_, Dm in DS.items()}, "what is left, the network's lead over the last rung: the same": P3(Dr, c) + sh(Dr)}
        o["the Gaussian recurrent network ahead of each rung of the ladder"] = GP; o["where the Gaussian recurrent network's lead over Gaussian GARCH falls on the ladder"] = place
        # a learner with the model's announcement information: the reaction days
        rr = typ == 0; lm = float(Ls(NM["m"])[rr].sum()); o["loss on reaction days as a ratio to the model's"] = {nm_: R(float(Ls(nm_)[rr].sum()) / lm, 4) for nm_ in Q if nm_ in (NM["m"] + RQ, NM["L"], NM["L"] + RQ, "GARCH-t", GGN, GNN, GNN + OWNQ) or any(nm_.endswith(ON[r_]) for r_ in ("g", "gc", "ga"))}
        OUT["level %g%%" % (100 * a)] = o
        if not MAXN: lg("%g%%: %s" % (100 * a, json.dumps({GK: o[GK], "reaction days, breach pct": {k: v["reaction days"] for k, v in o["breach, pct"].items()}, "share": SH, "place": place})[:12000]))
        Q.clear(); Lc.clear(); SD.clear()
    OUT["what each forecast is"] = WHAT; os.makedirs(OUTD, exist_ok=True)
    with open(os.path.join(OUTD, "universe.json"), "w") as fh: json.dump(OUT, fh, indent=1)   # the result file is written before the last check
    leaves = list(walk(OUT)); nul = [" / ".join(p) for p, v in leaves if v is None]; bad = [" / ".join(p) for p, v in leaves if v is not None and not math.isfinite(v)]
    with open(os.path.join(OUTD, "universe.json")) as fh: back = list(walk(json.load(fh)))
    assert not bad and len(back) == len(leaves) and all(v is None or math.isfinite(v) for p, v in back), "the result file was written and holds a number that is not finite: %s" % bad[:10]   # the last step: a walk over the whole result, as built and as read back from the file
    lg("%s: the result holds %d numbers, every one finite, and %d empty cells%s; written to %s" % ("code test on %d stocks (%s sizes)" % (MAXN, "small" if TINY else "full") if MAXN else "full run", len(leaves) - len(nul), len(nul), " (%s)" % "; ".join(sorted(set(n_.split(" / ")[-1][:60] for n_ in nul))[:6]) if nul and not MAXN else "", "the temporary directory; no loss, breach rate or statistic of the scored days is printed, and the empty cells are not named" if MAXN else "results/paper/diagnostics/r173/universe.json"))   # which cells are empty says which leads are small, so a code test gives their number only
if __name__ == "__main__":
    if MAXN > 300: sys.exit("r173 stops: R173_MAXN is %d. A code test runs on at most 300 stocks; R173_MAXN=40 R173_WORKERS=2 is the usual one." % MAXN)
    if not MAXN and placeholder(): sys.exit("r173 stops: %d line(s) of the header of this script still stand for something the author has to write before the full run (line %s). They are written and committed first; R173_MAXN=40 R173_WORKERS=2 runs the code test." % (len(placeholder()), ", ".join(map(str, placeholder()))))
    if CHANGE and not MAXN: sys.exit("r173 stops: R173_CHANGE_SCORED belongs to the code test only")
    if not SCORE_ONLY: fit_and_store()
    score()
