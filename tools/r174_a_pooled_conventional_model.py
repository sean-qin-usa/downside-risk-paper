# r174: a pooled conventional model, with the rule and the trees on each of its clocks.
#
# The question. What does it cost the conventional model, out of sample, that each stock's daily clock is
# estimated from that stock's own days alone? And does r169's like-for-like pair (pooled boosted trees against
# "the rule with one pooled quantile", the same five inputs on the same scale) change when that cost is removed
# from the scale under both? That is all the design identifies. It does not say how much of a learner's lead "is
# pooling". For a learner, pooling means that one flexible function is fitted to the rows of 1,830 stocks, which is
# what makes a function with many parameters estimable at all, and no learner is fitted stock by stock here. For
# the conventional model, pooling here means six numbers of a fixed form that each stock already estimates from
# 1,578 to 2,643 days of its own. What this adds to r169: r169's rule pools a correction of seven numbers on top
# of per-stock clocks; here the clocks themselves are pooled, or shrunk towards the pooled one, and the rule and
# the trees are then fitted again on each of them.
#
# Why it is asked. One published result on single stocks is that a recurrent network fitted to thousands of
# stocks at once does better than volatility models fitted stock by stock (Liu, Tran, Wang, Gerlach and Kohn,
# 2026). What has been checked of that paper for this script is that it exists, with these authors and this
# year. The following is taken from its preprint and has not been checked against the printed paper: the pooled
# network has a lower tail quantile loss than the best GARCH-family model fitted stock by stock; the same network
# fitted stock by stock is behind GARCH; and a GARCH with one parameter vector for all stocks is much worse than
# GARCH fitted stock by stock. That last exercise is the one (a) below performs, with a difference: the
# preprint's pooled GARCH has one intercept for every stock, so it cannot match stocks' different levels of
# variance, where (a) writes each stock's dynamics in the stock's own variance unit. In this paper the learners
# are pooled (the trees are one model for 1,830 stocks) and the conventional model is not: each stock has its own
# mean, omega, alpha, leverage term, beta and degrees of freedom, and only the announcement clock (five numbers
# and kappa_1) is common.
#
# Design. Rows, split and loss are those of r157 and r169: the 1,830 stocks of r116, everything estimated on days
# before 2016, scored on 2016 to 2024, quantile loss at 2.5% and 1%. Every forecast for day t uses returns
# through day t-1 and numbers estimated before 2016.
# Three clocks, all of them the model with a leverage term (r157):
#   (c) per stock, as it stands. r157's routine is written out again here (it has to return the announcement
#       variance of its last pass, which r157's function does not). On a full run it must reproduce r157's stored
#       forecasts and r169's stored scale.
#   (a) fully pooled. Each stock keeps one number of its own, the variance of its ordinary-day returns before 2016
#       (v0, the unit in which its dynamics are written and the start value of r157's filter). Everything else is
#       one number for all stocks: the mean in units of sqrt(v0); omega in units of v0; alpha; the leverage term;
#       beta; the degrees of freedom; and the announcement clock's five numbers and kappa_1. Twelve numbers. They
#       are estimated by r157's passes with the per-stock step replaced by one maximisation of the likelihood
#       summed over all stocks and all days before 2016: the pooled daily clock with two pooled announcement
#       multiples; the firm-only announcement clock and kappa_1 on it; the pooled clock again given that
#       announcement variance; the announcement clock with its scale term and common level; the pooled clock
#       again; the five numbers and kappa_1 on it. The pooled model forces every stock's long-run ordinary
#       variance to be the same multiple of its v0.
#   (b) shrunk. Each stock's six numbers of the last pass are moved towards the pooled ones,
#           psi_i(k) = psi_pooled + w_i (psi_i - psi_pooled),     w_i = n_i / (n_i + k),
#       where n_i is the stock's number of days in the estimation sample and psi = (mean / sqrt(v0), omega / v0,
#       alpha, leverage term, beta, 1 / nu). The admissible set of r157's fit is convex in these coordinates, so
#       every shrunk vector is admissible. w = n / (n + k) is the weight of an empirical-Bayes estimator when the
#       sampling variance of a stock's estimate is proportional to 1 / n; k is the number of days of a stock's own
#       history that the pooled estimate is worth. The shrunk clocks are filtered given the announcement variance
#       under which the per-stock clocks were estimated (r157's last pass), and the announcement clock's five
#       numbers and kappa_1 are then estimated on them, as r157's routine ends.
#       The rule for k, fixed here and using the estimation sample only: the rows before 2016 are split at the
#       end of 2011; (c) and (a) are estimated again, by the same routines, on the days before 2012; for each k of
#       the grid 0, 150, 300, 600, 1,200, 2,400, 4,800, 9,600, 19,200 and infinity the shrunk clocks (with n_i the
#       days before 2012) are filtered through 2012 to 2015 given that fit's announcement variance, and k is the
#       grid value with the highest Student-t log-likelihood summed over all stock-days of 2012 to 2015. That k is
#       then applied to the estimates from all days before 2016. No row after 2015 enters the choice: the
#       validation works on arrays from which the scored rows have been removed.
#       Why this rule and not the alternative. The alternative is to compute empirical-Bayes weights directly
#       from the cross-section of the per-stock estimates and their standard errors, parameter by parameter. It
#       needs a standard error for each of 1,830 times six estimates; where an estimate sits at or near a
#       boundary (alpha at zero, the persistence near one) a Hessian is a poor guide to it, and alpha, beta and
#       omega are strongly correlated within a stock, so weights set one parameter at a time are not the weights
#       of the joint problem. The validated k asks the question directly (which mixture forecasts held-out days
#       best) and needs no standard error; its cost is one number for all six parameters and all stocks, and a
#       validation sample (2012 to 2015) that has no crisis in it. A k for each parameter, and a multivariate
#       random-coefficient likelihood, are the other alternatives; neither is run.
#       The ends of the grid. At k = 0, (b) is (c): the script then reports (c)'s forecasts under (b)'s name, and
#       every pair of (b) against (c) is zero. At k = infinity, (b) is its limit, defined next.
#   The limit of (b): the pooled daily clock (the six pooled numbers of (a)) filtered given the announcement
#       variance of the per-stock fit, with the announcement clock estimated on it. It is built and scored in
#       every run, in all four quantile forms, whatever k is chosen. From (c) to the limit the daily clock is
#       pooled and the announcement variance inside the filter is held at the per-stock fit's; from the limit to
#       (a) only that announcement variance changes (to the one of the pooled passes) and the announcement clock
#       is estimated again. If the rule chooses infinity, "(b) against (a)" is this second step and nothing else.
# Four forms of the quantile on each clock, so that every comparison across clocks holds the form fixed and every
# comparison across forms holds the clock fixed:
#   own      the clock's Student-t quantile (the stock's degrees of freedom on (c), shrunk on (b), pooled on (a)).
#   pooled   one number for all stocks: the empirical quantile of the standardised return z on that clock over the
#            stock-days before 2016 on which the five inputs exist (r169's rows; the result file gives their count).
#   rule     r169's rule on that clock: the scale times exp(x'b), with b from one least-squares regression of
#            log|z| (floored at 0.02) on r169's five inputs built on that clock's scale, over the same stock-days
#            before 2016 (seven numbers), then one pooled quantile of z / exp(x'b) over those stock-days.
#   trees    r169's pooled boosted trees for the quantile of z on those five inputs, with r169's settings, fitted
#            to the same stock-days.
#   The inputs, the design matrix and the tree fit are r169's functions, imported; on (c) the rule and the trees
#   must reproduce r169's stored rows.
# One more input, on (a) and on (c). On each of these two clocks the trees are also given one stock-level input,
# the mean over the stock's days before 2016 of the log of that clock's variance forecast (six inputs), and, so
# that the pair with the input is like for like, the rule is given the same number as an eighth term. The input
# is defined in the same way on both clocks, so every comparison across the two clocks that involves it sets six
# inputs against six, and every comparison on one clock sets the input against its absence with the clock held
# fixed. The design does not say in advance on which clock, if on either, the input matters; the pairs measure it.
#
# Conventions of every table that compares two forecasts. "A against B" is the loss of B less the loss of A:
# positive means that A, the first named, has the lower loss. Points are points of GARCH-t's loss over all scored
# days. Every figure in points carries two statistics, both Diebold-Mariano with Bartlett weights on ten lags: on
# daily means over the rows of the subset (r124's routine, which r157 and r169 printed), and on daily sums over
# all scored days, a day with no row of the subset counting as zero (dms in r169_by_year.py; the test of the
# points). Every pair is given for all days, for the crash (February to April 2020, 62 trading days), for all
# other days, by calendar year and by kind of day. Ratios are computed from unrounded sums and are description.
#
# Reported at 2.5% and 1% (keys of the result file in the list at the end of the header):
#   every forecast against GARCH-t (the gain); (a), (b) and the limit against (c) with the same quantile form; the
#   trees against the rule on each clock, and that pair less the same pair on (c); the steps between forms on each
#   clock; (b) against (a), (b) against its limit and the limit against (a); the pairs with the stock-level input
#   on (a), on (c) and across the two; breach rates by kind of day, in the crash and outside it; the pooled clocks
#   against (c) by length of the stock's estimation sample; and, for reference only, r140's stored best trees,
#   which stand on another scale and have calendar inputs and so are not like for like with anything here.
#   The groups by length. Equal thirds do not exist: no stock's sample starts before July 2005, and 1,519 of the
#   1,830 stocks have all 2,643 days from then to the end of 2015. The groups are the stocks with the full sample
#   (1,519) and the other 311 split at their median length of 2,246 days (158 and 153). The shortest sample is
#   1,578 days, so the weights w_i differ little across stocks (at k = 2,400 from 0.40 to 0.52) and this is a
#   weak test of "pooling helps most where there is least history". For each group, (a), (b) and the limit against
#   (c) (own Student-t on both sides) are given for all days, for the crash, for all other days and by calendar
#   year, each with both statistics; the statistic on daily means is over the group's rows of the cell. The
#   group's gain over GARCH-t in percent of GARCH-t's loss in the group is a ratio of two sums and has no
#   statistic.
# Checks on a full run, each recorded in the result file with what it found: (c) against r157's stored forecasts
# and r157's result file; (c)'s scale, rule and trees against r169's stored rows; (c)'s four forms and the steps
# between them against r169's result file; the pair on (c) by year against r169_by_year's file and with both
# statistics, in the crash and outside it, against r175's file. The rows are stored before any of them is
# enforced: a run in which one fails writes its rows and its result file, with the failure in it, and then stops
# with an error. Each search of the pooled likelihood writes its number of evaluations and its exit status to the
# result file, and the run stops at once if one of them ends at its cap.
#
# Known when this was written (2026-12-31).
#   Gains over GARCH-t at 2.5% / 1% on the universe: the model 8.42 / 13.36; on (c)'s scale the own Student-t
#   9.26 / 14.51, one pooled quantile 9.16 / 14.80, the rule 10.05 / 15.85, the trees 10.08 / 15.71 (r157, r169);
#   r140's stored best trees 10.02 / 15.59. Breach on reaction days on (c)'s scale at 2.5%: 2.57% for the own
#   quantile, 3.21% with the rule, 3.36% with the trees.
#   The pair on (c)'s scale at 2.5% (r169, r169_by_year, r175; Sections 89 and 90 of the results note): the trees
#   are ahead of the rule by 0.02 points over the nine years (statistics 0.10 on daily means and 0.07 on daily
#   sums), ahead by 0.41 outside the crash (5.73, 5.68) and behind by 0.39 in it (-1.34, -1.17); by year 0.03,
#   0.05, 0.05, 0.04, -0.35, 0.09, 0.03, 0.04, 0.05. At 1%: -0.13, 0.40 and -0.53.
#   Equal loss is not containment. The rule does not contain the trees (slope of the loss of a combination at the
#   rule's end -0.60, statistic -2.3; at 1% on this scale the statistic is -1.4 and the question is not decided).
#   That the trees contain the rule is not rejected (slope at the trees' end 0.72, statistic 1.6), and nothing is
#   concluded, in either direction, from a test that does not reject.
#   The crash deficit is four days of March 2020: the 9th, 12th, 16th and 18th hold 0.38 of the 0.39 points. No
#   cause of it is named. The cause predicted for it, that trees do not extrapolate, was withdrawn (2.6% of the
#   deficit falls on rows whose x'b is above the 99th percentile of the estimation rows), and r175 names no other.
#   The half of the scored rows on which the trees narrow the quantile most holds 0.35 of the 0.41 points outside
#   the crash and 0.35 of the 0.39 in it.
#   The difference between the trees and the rule cannot be assigned to form or to target: the trees are fitted to
#   the quantile loss and the rule to the mean of the log absolute standardised return, and the pair changes both
#   at once. That is true of the pair on every clock of this script as well.
#   The rule's coefficients on (c)'s scale and r157's per-stock clocks (medians: alpha 0.030, leverage term 0.076,
#   beta 0.922, nu 5.9) are known.
#   Not known: (a), (b) and the limit have not been estimated on the universe, no rule and no tree has been
#   fitted on any clock other than (c), and the stock-level input has not been given to the rule or to the trees
#   on the universe on any clock.
#   What a test showed. An earlier draft of this script had a switch that added estimation-sample numbers to the
#   log of a test, and it was run with that switch on the first 40 stocks before any prediction was written. That
#   run printed estimation-sample numbers of those 40 stocks and nothing scored: the pooled model's numbers and
#   the two pooled multiples of its first pass; the announcement clocks of (a), (b), (c) and the limit; the
#   medians of the per-stock clocks; the whole validation curve by k (the held-out log-likelihood and the
#   held-out quantile losses of 2012 to 2015) and the k it chose; and the in-sample log-likelihoods of the
#   per-stock, shrunk and pooled clocks. Forty stocks pool far less than 1,830, so these are weak hints, but they
#   bear on the first quantities to be predicted (k and the pooled clock's numbers). They are not repeated here,
#   and the switch has been removed. Later drafts printed, in the log of a test, how many entries of the 40-stock
#   result were empty (a statistic of too few days, a share with no gain under it, a rank correlation of a
#   constant). Which entries are empty depends on scored numbers of those 40 stocks, so that count is a weak
#   hint of the same kind about the scored period; it is not repeated here either, and this version does not
#   print it.
#   What I had read of them when the predictions below were written. The reports of those tests were available to
#   me. I knew that on the first 40 stocks the rule for k chose an end of its grid; I had not read which end, and I
#   did not look at the other numbers before writing S1 and S2. I cannot rule out having seen some of them earlier,
#   so S1 and S2 are to be read as predictions that may be informed by 40 stocks.
#   The code test of this version prints no estimate and nothing scored. Its log does show how many clocks were
#   built, and with that whether the rule for k chose an end of its grid on the 40 stocks; of the numbers of the
#   result it says only whether every one is finite. Checks of the arithmetic on 40 stocks compared scored
#   numbers with a separate recomputation and reported only whether the two agree.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2027-01-01; S for this script, so that they are not confused with the
# quantities P1 to P12 listed at the end of the header). Level 2.5% unless another is named.
#  S1  k. The rule for k chooses an interior value of its grid, between 300 and 4,800 inclusive. Reason: with about
#      1,640 days before 2012 the noise in six numbers costs about 6 / (2 x 1,640) a day in log-likelihood, 1.8 per
#      1,000 stock-days, and shrinkage takes back part of that, while full pooling gives up differences between stocks
#      that are real. So the held-out log-likelihood at the chosen k is above the per-stock model's by 0.3 to 3 per
#      1,000 stock-days, and the fully pooled end is within 3 per 1,000 of the per-stock model on either side (its sign
#      is not predicted).
#  S2  The pooled daily clock: alpha between 0.03 and 0.05, the leverage term between 0.05 and 0.10, beta between
#      0.90 and 0.93, alpha + half the leverage term + beta between 0.985 and 0.997, and the degrees of freedom between
#      4.5 and 5.6, below the per-stock median of 5.9 because one set of dynamics for every stock leaves differences
#      between stocks in the tails of z.
#  S3  What per-stock estimation costs (2.5%, points of GARCH-t's loss). (b) against (c) is within 0.15 points
#      either way, over all days and outside the crash, in the own Student-t form and in the rule's form, and its
#      statistic on daily sums is below 2 in size in at least three of those four cells. (a) against (c) in the own
#      Student-t form is between -0.60 and +0.10 over all days, and the limit against (c) between -0.40 and +0.15. That
#      is: the per-stock clock is not a fault of the conventional model that pooling repairs. At 1% the signs are the
#      same and the sizes up to 1.6 times as large.
#  S4  The pair. Outside the crash the trees are ahead of the rule on every clock: by 0.30 to 0.65 points on the
#      limit and on (a) (on (c): 0.41), with a statistic on daily sums above 3; in the crash they are behind on every
#      clock (-0.15 to -0.60). The figure of point 2, the pair on the limit less the pair on (c) outside the crash, is
#      between -0.10 and +0.15 with a statistic on daily sums above -2: no fall. On (a) the same figure is between -0.10
#      and +0.25; if it differs from zero it is positive, because the trees can read from the level of the scale some of
#      what the pooled clock gave up.
#  S5  The stock-level input. On (c) it moves neither the trees nor the rule by more than 0.08 points over all days
#      (the per-stock clock already holds what the stock's level says). On (a) it helps the trees by 0 to 0.20 points
#      and the rule by 0 to 0.10, the trees at least as much as the rule. Across the clocks with the input on both
#      sides, the pair on (a) less the pair on (c) outside the crash is between -0.10 and +0.20.
#  S6  The reaction-day fault is carried to every clock. At 2.5% the own Student-t of (a), (b) and the limit is
#      breached on 2.2% to 3.1% of reaction days, and on every clock the rule and the trees are breached on reaction
#      days more often than that clock's own Student-t, by 0.3 to 1.1 points of rate.
#  S7  The rule on the pooled clocks. On (a), (b) and the limit the coefficients on yesterday's z (both parts), on
#      the five-day mean, on the 21-day standard deviation and on the share of down days have the signs they have on (c)
#      and lie within a factor of two of (c)'s. The coefficient on the log scale is not predicted. The rule's gain over
#      one pooled quantile is 0.6 to 1.3 points on every clock (on (c): 0.89).
#  S8  By length of history, sign only: across stocks the gain of (b) over (c) is not positively related to the
#      length of the stock's sample (rank correlation at or below +0.03). The header says why this decides nothing.
#  Not predicted, and so not counted either way: the crash and the single years of any pair across clocks; the
#  announcement clocks of the pooled fits; the in-sample log-likelihoods (the per-stock fit cannot be below the
#  pooled one given the same announcement variance, which is arithmetic).
#
# How it will be read. The form of the reading is fixed here; every threshold is the author's and is a marked
# placeholder until it is written.
#  1. What is measured. "(a) against (c)" and "(b) against (c)" with the same quantile form are what the per-stock
#     estimation of the six numbers of the daily clock costs or earns out of sample. They are read in points with
#     both statistics, over all days and outside the crash, on the form and level named here:
#     The form is the rule and one pooled quantile (the conventional forecast the pair is read on), the level 2.5%,
#     with the own Student-t and the 1% level reported beside them. The cost is called real if a pooled or shrunk
#     clock is ahead of (c) by at least 0.15 points both over all days and outside the crash, with a statistic on
#     daily sums of at least 2 in both. If a pooled or shrunk clock is behind (c) by as much on the same terms,
#     per-stock estimation earns and does not cost. Anything between is "not shown to cost or to earn", with the
#     figure and its statistic given.
#  2. The asymmetry. The figure is "the trees against the rule on a clock, less the same pair on (c)", outside the
#     crash (on (c) the trees lead the rule there by 0.41 points). It is read on the limit of (b): from (c) to the
#     limit the daily clock is pooled and the announcement variance inside the filter is held at the per-stock
#     fit's, where on (a) that announcement variance changes as well. The figures on (a) and on (b) are reported
#     beside it and do not decide the point.
#     With its sign turned, the figure is what the rule gains from the pooled clock less what the trees gain from
#     it. So the trees' lead can fall in two ways: the rule gains more from the pooled clock than the trees do, or
#     both lose and the trees lose more, which would mean that the trees had used something in the per-stock
#     clocks that pooling destroys. A fall therefore reads as a repair (part of what the trees add to the rule on
#     (c)'s scale was a repair of noisy per-stock clocks, which a pooled conventional clock makes as well) only if
#     the rule on the limit is ahead of the rule on (c) outside the crash ("against the per-stock clock with the
#     same quantile form", the limit, form "the rule and one pooled quantile", "all other days"). If the lead does
#     not fall, the trees' lead over the rule on the per-stock scale is not a repair of the noise in six per-stock
#     clock numbers. That does not show that the trees' lead owes nothing to pooling, because this design never
#     takes pooling from the trees. What per-stock estimation costs the conventional model is point 1's figure
#     and not this one.
#     A fall is a figure at or below -0.10 points with a statistic on daily sums at or below -2. It is read as a
#     repair only if the rule on the limit is ahead of the rule on (c) outside the crash by at least 0.05 points
#     with a statistic on daily sums of at least 2. A figure at or above +0.10 with a statistic of at least 2 is
#     reported as a rise and is given no reading here.
#  3. The ends of the grid. If the rule chooses k = 0, (b) is (c) and the comparison is of (a) with (c) alone. If
#     it chooses infinity, (b) is its limit, "(b) against (a)" measures only which announcement variance entered
#     the filter, and no sentence rests on it; (c) to the limit is then the step that pools the daily clock.
#  4. The rule for k is not the forecast that (b) issues, in two ways: it maximises a likelihood where the paper's
#     loss is a tail quantile loss, and it holds the per-stock fit's announcement variance fixed for every k where
#     the final (b) estimates the announcement clock again. So "(b) does no better than (a) or (c)" is a statement
#     about this rule for k and not about shrinkage. The held-out quantile losses by k are in the result file,
#     for information; they choose nothing.
#  5. Each form on (a), (b) or the limit is read against the same form on (c), never against (c)'s own Student-t:
#     one pooled quantile in place of the Student-t changes the tail as well as the clock, and r169 measured what
#     it does to (c) alone (9.16 and 14.80 against 9.26 and 14.51).
#  6. No sentence rests on a ratio. The one ratio in the result file (the share of the trees' gain over one pooled
#     quantile that the rule has) has no standard error and is description.
#  7. The test by length of history is weak (see above) and decides nothing by itself.
#  8. What would change the paper's conventional side:
#     The pooled or the shrunk clock becomes the paper's conventional scale if, in the rule's form at 2.5%, it meets
#     point 1's terms for a real cost and is not behind (c) at 1% over all days. Otherwise (c) stays, and the paper
#     reports what per-stock estimation costs as the measured figure with its two statistics, whatever its sign.
#
# Quantities to predict, with their keys in the result file ("level 2.5%" and "level 1%" hold the scored ones;
# a pair's value is {"all days", "the crash", "all other days", "by year", "by kind of day"}, each cell
# [points, statistic on daily means, statistic on daily sums]):
#   P1  k: estimates / "k chosen"; the curve: estimates / "the validation, by k: ...".
#   P2  the pooled clock's six numbers and its persistence: estimates / "(a) the pooled model: ..." and
#       "(a): alpha + half the leverage term + beta"; its announcement clock: estimates / "(a): the announcement clock".
#   P3  the gain of each clock in each form: level / "gain over GARCH-t: ..." / "<clock>, <form>".
#   P4  what per-stock estimation costs: level / "against the per-stock clock with the same quantile form: ..." /
#       <clock> / <form>.
#   P5  the pair on each clock: level / "the trees against the rule on each clock: ..." / <clock>; and its change:
#       level / "the trees against the rule on a clock, less the same pair on the per-stock clock: ..." / <clock>
#       (point 2 of the reading rule: the limit, "all other days"), with the condition of point 2: P4's entry for
#       the limit, form "the rule and one pooled quantile", "all other days".
#   P6  the steps between forms on each clock: level / "the steps between quantile forms on each clock: ..." /
#       <clock> / <step>.
#   P7  (b) against (a), (b) against its limit, the limit against (a): level / "between the pooled clocks, same
#       quantile form: ..." / <pair> / <form>.
#   P8  the stock-level input: level / "the stock-level input on (a) and on (c): ..." / <pair>. Nine pairs: on (a)
#       and on (c) the trees with it against the trees without it, the rule with it against the rule without it
#       and the trees with it against the rule with it; across the clocks, with the input on both sides, the
#       trees on (a) against the trees on (c), the rule on (a) against the rule on (c), and the pair on (a) less
#       the pair on (c).
#   P9  breach rates, reaction days above all: level / "breach, pct" / "<clock>, <form>" / <kind of day>.
#   P10 the rule's coefficients on (a), (b) and the limit, and the coefficient on the stock-level term on (a) and
#       on (c): estimates / "the rule's coefficients on each clock".
#   P11 by length of history: level / "by length of the stock's estimation sample" / <group> / "against (c), own
#       Student-t on both sides: ..." / <clock> / <cell>, and level / "across stocks: ...".
#   P12 the in-sample cost of pooling: estimates / "log-likelihood of the daily clocks on all rows before 2016, ...".
#
# Code test: R174_MAXN=40 R174_WORKERS=2 runs every step on the first 40 stocks. R174_MAXN is the number of stocks
# of a test and the script refuses any value above 300; a run on the universe takes no R174_MAXN and is refused
# while the header holds a placeholder. The test checks that the pooled filter equals r157's filter and its
# likelihood r122's density, that the routine written out here equals r157's own, that the shrunk model at k = 0
# is the per-stock model, that the two statistics equal r124's routine and r169_by_year's definition (for all
# rows and for the rows of a group of stocks), and that the inputs stand on the clock they are named after; it
# builds the whole result, checks that each of its numbers is finite, and writes the rows to memory and the
# result to a string. It writes no file and prints no estimate and nothing scored, because pooled numbers of 40
# stocks are not the paper's (its log shows how many clocks were built and, of the result, only whether every
# number is finite). The checks against stored rows and result files are computed and not enforced in a test
# (the stored numbers are pooled over 1,830 stocks). R174_TESTK=2400 (test only) sets k by hand, so that the
# path in which (b) is neither end of the grid is exercised.
# Usage: python tools/r174_a_pooled_conventional_model.py
#        (needs r116rows, r127rows_wide, r140q, r157rows and r169rows under data/panels/crsp_universe/, the result
#        files of r157, r169, r169_by_year and r175, and gcc, with OpenMP if gcc has it. R174_WORKERS sets the
#        worker processes and the threads of the pooled filter, default 14; R174_TREEWORKERS the tree fits run at
#        once, default 6. A full run is estimated to peak at about 8 GB over all its processes, during the tree
#        fits. The pooled likelihoods are maximised in a worker process of their own; if that process dies the
#        run stops with an error and nothing is written)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("OMP_WAIT_POLICY", "passive"); os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import io, json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool, get_context
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from scipy import stats, optimize
from scipy.special import gammaln
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import r169_what_the_learner_learns as L9   # its feat, design and fit_job, and the settings of the rule and of the trees
ROOT = M.ROOT; RESD = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(RESD, "r174"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01)
MAXN = int(os.environ.get("R174_MAXN", "0")); NW = int(os.environ.get("R174_WORKERS", "14")); NTREE = int(os.environ.get("R174_TREEWORKERS", "6")); TESTK = os.environ.get("R174_TESTK"); MAXTEST = 300   # R174_MAXN is the number of stocks of a code test; above MAXTEST the script refuses to run
GRID = (0.0, 150.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0, 9600.0, 19200.0, float("inf"))   # k, in days of a stock's own history; 0 is the per-stock model, infinity the pooled clock
DAY = lambda s: int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int)); C15 = DAY("2015-12-31"); C11 = DAY("2011-12-31")
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
# One filter for every stock in one call. par holds six numbers per stock: mean / sqrt(v0), omega / v0, alpha, leverage term, beta, nu. The recursion is r157's gjfilt, started at v0.
# ll[i] is the stock's Student-t log-likelihood over its rows a0[i] <= k < a1[i] (cst[i] is the constant of the density). With whole = 0 the filter stops at a1[i] and writes no row.
CSRC = r"""#include <math.h>
void pfilt(const double* y, const signed char* typ, const double* J, const int* cut, const int* a0, const int* a1, const double* v0, const double* par, const double* cst,
           int N, double k1, double d0, int whole, double* h, double* v, double* ll, int nt){
    #pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
    for (int i = 0; i < N; i++){
        const double* p = par + 6 * i; double mu = p[0] * sqrt(v0[i]), om = p[1] * v0[i], al = p[2], de = p[3], be = p[4], nu = p[5], c = v0[i], acc = 0.0;
        int s0 = cut[i], stop = whole ? cut[i + 1] - s0 : a1[i];
        for (int k = 0; k < stop; k++){
            int t = s0 + k; double e = y[t] - mu; double s = typ[t] == 0 ? (d0 >= 0 ? 1.0 + d0 : 1.0 + J[t] / c) : (typ[t] == 1 ? k1 : 1.0); double vv = s * c;
            if (whole){ h[t] = c; v[t] = vv; }
            if (k >= a0[i] && k < a1[i]) acc += 0.5 * log(vv) + 0.5 * (nu + 1.0) * log1p(e * e / ((nu - 2.0) * vv));
            c = om + (al + (e < 0 ? de : 0.0)) * e * e / s + be * c; }
        ll[i] = (a1[i] - a0[i]) * cst[i] - acc; }
}
"""
def _lib():
    for flag in (["-fopenmp"], []):   # without OpenMP the pragma is ignored and the filter runs on one thread, with the same numbers
        so = os.path.join(tempfile.gettempdir(), "r174_%s.so" % hashlib.md5((CSRC + "".join(flag)).encode()).hexdigest()[:10])
        if not os.path.exists(so):
            src = so[:-3] + ".c"; open(src, "w").write(CSRC)
            if subprocess.call(["gcc", "-O2", "-shared", "-fPIC"] + flag + ["-o", so + ".tmp", src, "-lm"], stderr=subprocess.DEVNULL) != 0: continue
            os.replace(so + ".tmp", so)
        L = ctypes.CDLL(so); L.pfilt.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int]; L.pfilt.restype = None; return L
    raise RuntimeError("gcc could not build the filter")
LIB = _lib(); NT = [1]   # threads of the pooled filter. One in the main process, always: the pooled likelihoods are maximised in a worker process of their own (pooled_job), which sets R174_WORKERS threads,
PJOB = {}; CHECKS = []   # so the main process never holds a thread of the filter when it starts worker processes again (for the inputs and the trees)
def pdata(D):   # what the filter needs for one set of rows and one estimation period (te False): each stock's rows, its number of estimation days and v0 as in r157's fit
    y, typ, te, nid, cut = D; n = np.diff(cut).astype(np.int32); ne = np.add.reduceat((~te).astype(np.int64), cut[:-1]).astype(np.int32)
    assert all(not te[s:s + k].any() and te[s + k:e].all() for s, e, k in zip(cut[:-1], cut[1:], ne)), "the estimation rows are not each stock's first rows"
    v0 = np.array([float(np.var(y[s:s + k][typ[s:s + k] == 2])) for s, k in zip(cut[:-1], ne)])
    return dict(y=y, typ=typ, nid=nid, cut=np.ascontiguousarray(cut.astype(np.int32)), n=n, ne=ne, zero=np.zeros(len(n), np.int32), v0=v0, N=len(n), J0=np.zeros(len(y)))
def pfilt(P, par, J, k1, d0, a0, a1, whole=False):   # par: six numbers for all stocks, or one row per stock
    N = P["N"]; par = np.ascontiguousarray(np.broadcast_to(np.asarray(par, float), (N, 6))); nu = par[:, 5]; cst = np.ascontiguousarray(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(math.pi * (nu - 2)))
    ll = np.empty(N); h = np.empty(len(P["y"])) if whole else None; v = np.empty(len(P["y"])) if whole else None; J = np.ascontiguousarray(J); a0 = np.ascontiguousarray(a0); a1 = np.ascontiguousarray(a1)
    LIB.pfilt(P["y"].ctypes.data, P["typ"].ctypes.data, J.ctypes.data, P["cut"].ctypes.data, a0.ctypes.data, a1.ctypes.data, P["v0"].ctypes.data, par.ctypes.data, cst.ctypes.data, N, k1, d0, int(whole), h.ctypes.data if whole else None, v.ctypes.data if whole else None, ll.ctypes.data, NT[0])
    return ll, h, v
def pstage(P, J, k1, starts):   # the pooled daily clock, by the likelihood summed over all stocks and estimation days. J None: with two pooled multiples (r157's first pass); else given the announcement variance by row
    A = J is None; Jc = P["J0"] if A else J; nrow = float(P["ne"].sum()); nf = [0]; runs = []
    def full(th): return tuple(th[:6]) + ((th[6], th[7]) if A else (-1.0, k1 - 1.0))   # mean, omega, alpha, leverage term, beta, nu, d0, kappa_1 - 1
    def nll(th):
        m, c, al, de, be, nu, d0, kk = full(th); nf[0] += 1
        if c <= 1e-8 or al < 0 or al + de < 0 or be < 0 or al + 0.5 * de + be >= 0.9999 or nu <= 2.05 or nu > 200 or (A and (d0 < 0 or kk <= -0.9 or d0 > 80 or kk > 80)): return 1e6
        return -float(pfilt(P, (m, c, al, de, be, nu), Jc, 1.0 + kk, d0, P["zero"], P["ne"])[0].sum()) / nrow   # per row, so that the tolerances do not depend on the number of stocks
    opt = {"maxiter": 8000, "maxfev": 8000, "xatol": 1e-6, "fatol": 1e-10}; best = None
    def go(x0, what): r = optimize.minimize(nll, x0, method="Nelder-Mead", options=opt); runs.append({"search": what, "evaluations": int(r.nfev), "iterations": int(r.nit), "exit status (0 converged, 1 the cap on evaluations, 2 the cap on iterations)": int(r.status), "the caps": [opt["maxfev"], opt["maxiter"]]}); return r
    for j, x0 in enumerate(starts):
        r = go(x0, "start %d" % (j + 1)); best = r if best is None or r.fun < best.fun else best
    r = go(best.x, "again from the optimum"); best = r if r.fun < best.fun else best   # once more from the optimum, against a simplex that stopped early
    m, c, al, de, be, nu, d0, kk = full(best.x); _, h, _ = pfilt(P, (m, c, al, de, be, nu), Jc, 1.0 + kk, d0, P["zero"], P["ne"], whole=True)
    return dict(h=h, mu=(m * np.sqrt(P["v0"]))[P["nid"]], nu=np.full(len(h), nu), x=np.array(best.x, float), ll=-float(best.fun) * nrow, nfev=nf[0], runs=runs)
def proutine(P, Clock):   # r157's passes with the per-stock step replaced by the pooled one
    typ = P["typ"]; r0 = typ == 0; r1 = typ == 1; m0 = float(np.mean([P["y"][s:s + k].mean() for s, k in zip(P["cut"][:-1], P["ne"])] / np.sqrt(P["v0"])))
    cold = [[m0, 0.03, 0.04, 0.05, 0.90, 6.0], [m0, 0.10, 0.08, 0.04, 0.80, 5.0]]; clk = lambda S: Clock(S["h"], S["mu"], S["nu"])   # r157's two cold starts, in this script's order of the numbers
    A = pstage(P, None, 1.0, [c + [6.0, 0.8] for c in cold]); CA = clk(A); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); kB = CA.kappa1()
    C = pstage(P, JB, kB, [list(A["x"][:6]), cold[0]]); CC = clk(C); pD, _ = CC.fit(False, False, pB[:3]); kD = CC.kappa1(); p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3)
    S = pstage(P, J3, kD, [list(C["x"]), cold[0]]); C5 = clk(S); p5, _ = C5.fit(True, True, p3[:3]); J5, _, _ = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"]))
    return dict(x=S["x"], h=S["h"], v=v5, p5=p5, k5=k5, ll=S["ll"], multiples=(1.0 + A["x"][6], 1.0 + A["x"][7]), nfev=(A["nfev"], C["nfev"], S["nfev"]),
                runs={"first pass, the pooled clock with two pooled multiples": A["runs"], "second pass, given the firm-only announcement variance": C["runs"], "last pass, given the announcement variance with its scale term and common level": S["runs"]})
def pooled_job(tag):   # runs in a worker process of its own, with the filter on R174_WORKERS threads
    NT[0] = NW; return proutine(*PJOB[tag])
def routine(D, Clock, lev, SYM, pool):   # r157's routine, pass by pass, with r157's own per-stock step; it returns as well the announcement variance of the last pass (J3, kD) and that pass's start (p3)
    y, typ, te, nid, cut = D; r0 = typ == 0; r1 = typ == 1; xs = (lambda k: SYM[k]) if SYM else (lambda k: None)
    A = L7.stage(D, None, 1.0, lev, xs("A"), pool); CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); kB = CA.kappa1()
    C = L7.stage(D, JB, kB, lev, xs("C"), pool); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); kD = CC.kappa1(); p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3)
    S = L7.stage(D, J3, kD, lev, xs("S"), pool); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, _ = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"]))
    return dict(mu=S["mu"], nu=S["nu"], h=S["h"], v=v5, p5=p5, k5=k5, p3=p3, kD=kD, J3=J3, med=S["med"], pos=S["pos"], ll_clock=S["ll"], X={"A": A["X"], "C": C["X"], "S": S["X"]})
def to_psi(X, v0): X = np.asarray(X, float); return np.column_stack([X[:, 0] / np.sqrt(v0), X[:, 1] / v0, X[:, 2], X[:, 5], X[:, 3], 1.0 / X[:, 4]])   # r157's (mu, omega, alpha, beta, nu, leverage term) in the coordinates of the shrinkage
def shrink(PSI, xp, n, k):   # each stock's six numbers moved towards the pooled ones with weight n / (n + k) on its own; returned in the filter's order, nu and not 1 / nu
    w = np.zeros(len(n)) if np.isinf(k) else n / (n + k); tp = np.array(xp[:6], float); tp[5] = 1.0 / tp[5]; S = tp + w[:, None] * (PSI - tp); S[:, 5] = 1.0 / S[:, 5]; return S, w
def shrunk(P, Clock, FIT, PSI, xp, k):   # the shrunk model: the clocks filtered given the announcement variance of the per-stock fit's last pass, then the announcement clock estimated on them as r157's routine ends
    typ = P["typ"]; r0 = typ == 0; r1 = typ == 1; par, w = shrink(PSI, xp, P["ne"].astype(float), k); ll, h, _ = pfilt(P, par, FIT["J3"], FIT["kD"], -1.0, P["zero"], P["ne"], whole=True)
    mu = (par[:, 0] * np.sqrt(P["v0"]))[P["nid"]]; nu = par[:, 5][P["nid"]]; CB = Clock(h, mu, nu); p, _ = CB.fit(True, True, FIT["p3"][:3]); J, _, _ = CB.rows(p); k1 = CB.kappa1()
    return dict(mu=mu, nu=nu, h=h, v=np.where(r0, h + J, np.where(r1, k1 * h, h)), p5=p, k5=k1, par=par, w=w, ll=float(ll.sum()))
def rule(F, pre, te, extra=None):   # r169's rule on one scale, line for line (F: r169's five inputs and z by row). extra: one more term, a number per row, less its mean over the rows of the fit
    X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar = float(X5[ok, 0].astype(float).mean()); Dm = L9.design(np.where(fin[:, None], X5, 0.0), lbar)
    if extra is not None: Dm = np.column_stack([Dm, extra - float(extra[ok].mean())])
    lz = np.log(np.maximum(np.abs(z), L9.FLOOR)); b = np.linalg.lstsq(Dm[ok], lz[ok], rcond=None)[0]; f = np.where(fin, Dm @ b, np.nan); c = float(f[ok].mean()); f = np.where(fin, f - c, 0.0)
    return dict(b=b, f=f, z=F[:, 5].copy(), ok=ok, miss=int((te & ~fin).sum()))
def tqi(a, nu):   # the Student-t quantile by row: evaluated once for each distinct value of the degrees of freedom (one a stock) and indexed, which gives the numbers of a row-by-row evaluation
    u, inv = np.unique(nu, return_inverse=True); return M.tq(a, u)[inv]
def nw(s):   # a daily series' mean over its standard error, Bartlett weights on ten lags (r124's convention, to two decimals); None for fewer than 12 days
    if len(s) < 12: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
def walk(o):   # numbers in a result, how many of them are not finite, and how many entries are None
    if isinstance(o, dict): o = list(o.values())
    if isinstance(o, (list, tuple)): c = [walk(v) for v in o]; return tuple(sum(x[j] for x in c) for j in range(3))
    if o is None: return (0, 0, 1)
    if isinstance(o, (str, bool)): return (0, 0, 0)
    return (1, 0 if np.isfinite(o) else 1, 0)
def chk(what, got, want, tol, universe=True):   # a check, recorded now and enforced only after the rows and the result file are written. universe: it compares with numbers of the 1,830 stocks, so it binds on a full run only
    CHECKS.append({"check": what, "found": None if got is None else float("%.6g" % got), "wanted": float("%.6g" % want), "tolerance": tol, "binding": bool(not MAXN or not universe), "passes": bool(got is not None and np.isfinite(got) and abs(got - want) <= tol)})
if __name__ == "__main__":
    if MAXN < 0 or MAXN > MAXTEST: sys.exit("R174_MAXN is the number of stocks of a code test, from 1 to %d (it is %d): a run on more stocks is a full run, which takes no R174_MAXN and needs the predictions written first" % (MAXTEST, MAXN))
    if not MAXN and (">>> " + "PLACEHOLDER") in open(os.path.abspath(__file__)).read(): sys.exit("the header still holds a placeholder (the predictions, a threshold of the reading rule, or the statement of what had been read): write them before a full run (R174_MAXN=40 runs the code test)")
    if not MAXN and TESTK is not None: sys.exit("R174_TESTK sets k by hand and belongs to the code test only")
    ref = lambda *p: json.load(open(os.path.join(RESD, *p))); REF7, REF9, REFY, REF5 = ref("r157", "universe.json"), ref("r169", "universe.json"), ref("r169", "by_year.json"), ref("r175", "universe.json")
    ALIB = C7._lib(); Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); K7 = np.load(os.path.join(UD, "r157rows.npz")); TQ = np.load(os.path.join(UD, "r140q.npz")); S9 = np.load(os.path.join(UD, "r169rows.npz"))
    nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; keep = (nid < MAXN) if MAXN else np.ones(len(nid), bool); ks = keep & te; kt = keep[te]; sco = lambda F_, k: F_[k][ks].astype(float)   # what is only scored is read on the scored rows only
    G0, MD, TJ = "GARCH-t", "the model", "trees on the robust scale with the model's announcement variance, calendar inputs"
    Gs = (sco(Z, "mu"), sco(Z, "sig"), sco(Z, "nu")); Ms = (sco(W, "mu"), np.sqrt(sco(W, "v")), sco(W, "nu")); lev7 = [sco(K7, "lev_%d" % li) for li in (0, 1)]; tj = [TQ["%s|%s" % (TJ, a)][kt].astype(float) for a in AL]
    y = np.ascontiguousarray(Z["y"][keep].astype(float)); nid, dd, typ, te = (x[keep] for x in (nid, dd, typ, te)); del Z, W, K7, TQ
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; D = (y, typ, te, nid, cut); N = int(nid.max()) + 1; pre = ~te; r0 = typ == 0; r1 = typ == 1; FULL = not MAXN
    assert np.array_equal(te, dd > C15), "the scored rows are not the days after 2015"
    # the scored rows, and the cells of every table: all days, the crash, all other days, each year, each kind of day
    yt, ddt, nidt, typt = y[te], dd[te], nid[te], typ[te]; days = np.unique(ddt); nd = len(days); dpos = np.searchsorted(days, ddt); dayt = ddt.astype("datetime64[D]"); yrt = dayt.astype("datetime64[Y]").astype(int) + 1970
    crt = (dayt >= np.datetime64("2020-02-01")) & (dayt <= np.datetime64("2020-04-30")); ALLT = np.ones(len(yt), bool); assert yrt.min() >= 2016 and yrt.max() <= 2024 and set(np.unique(typt).tolist()) <= {0, 1, 2}
    NC = 54; key = dpos * NC + ((yrt - 2016) * 2 + crt) * 3 + typt; CNT = np.bincount(key, minlength=nd * NC).reshape(nd, NC).astype(float); col = np.arange(NC); KIND = ("reaction days", "day after", "ordinary days"); YRS = [str(k) for k in range(2016, 2025)]
    SEL = {"all days": col >= 0, "the crash": (col // 3) % 2 == 1, "all other days": (col // 3) % 2 == 0, **{k: col // 6 == j for j, k in enumerate(YRS)}, **{k: col % 3 == j for j, k in enumerate(KIND)}}; CC = {c: CNT[:, s].sum(1) for c, s in SEL.items()}
    BRC = (("all days", ALLT), ("reaction days", typt == 0), ("day after", typt == 1), ("ordinary days", typt == 2), ("the crash", crt), ("all other days", ~crt))
    def cells(d, tot, rw=None, kinds=True):   # one loss difference by scored row (positive: the first-named forecast has the lower loss) in every cell: points of tot, statistic on daily means over the cell's rows, statistic on daily sums over all scored days
        # rw: the scored rows of a group of stocks. A cell is then the group's rows of the cell, and the daily means are over those rows. kinds False leaves out the cells by kind of day
        S = np.bincount(key if rw is None else key[rw], weights=d if rw is None else d[rw], minlength=nd * NC).reshape(nd, NC); CG = None if rw is None else np.bincount(key[rw], minlength=nd * NC).reshape(nd, NC).astype(float)
        def one(c): s = S[:, SEL[c]].sum(1); n = CC[c] if rw is None else CG[:, SEL[c]].sum(1); g = n > 0; return [R(100 * s.sum() / tot, 3), nw(s[g] / n[g]), nw(s)]
        o = {"all days": one("all days"), "the crash": one("the crash"), "all other days": one("all other days"), "by year": {k: one(k) for k in YRS}}
        if kinds: o["by kind of day"] = {k: one(k) for k in KIND}
        return o
    # code test 0: the two statistics are r124's routine and r169_by_year's definition, on numbers drawn at random
    dchk = np.random.default_rng(1740).standard_normal(len(yt)) * (1.0 + (typt == 0)); gchk = nidt % 3 == 1; cchk = cells(dchk, 1.0); cgrp = cells(dchk, 1.0, gchk, kinds=False); dmT = T.dmf(ddt); cell = lambda o, lab: o[lab] if lab in o else (o["by year"][lab] if lab in o["by year"] else o["by kind of day"][lab])
    assert set(cgrp) == {"all days", "the crash", "all other days", "by year"} and set(cchk) == set(cgrp) | {"by kind of day"}
    for lab, m_ in (("all days", ALLT), ("the crash", crt), ("all other days", ~crt), ("2020", yrt == 2020), ("2017", yrt == 2017), ("reaction days", typt == 0), ("ordinary days", typt == 2)):
        for o_, mm, what in ((cchk, m_, "all rows"), (cgrp, m_ & gchk, "the rows of a group of stocks")):
            if o_ is cgrp and lab in KIND: continue
            got = cell(o_, lab); want = [100 * dchk[mm].sum(), dmT(dchk, mm), nw(pd.Series(np.where(mm, dchk, 0.0)).groupby(ddt).sum().reindex(days).fillna(0.0).values)]
            assert abs(got[0] - want[0]) <= 0.002 and abs(got[1] - want[1]) <= 0.011 and abs(got[2] - want[2]) <= 0.011, "the statistics of the cell '%s' (%s) are not r124's and r169_by_year's" % (lab, what)
    lg("code test passed: points and both statistics by cell equal r124's routine and r169_by_year's definition, for all rows and for the rows of a group of stocks (%d scored days, %d cells)" % (nd, len(SEL)))
    # the validation's rows: the estimation sample only, split at the end of 2011. Nothing below that carries a v is given a row after 2015
    yv, typv, ddv, nidv = (np.ascontiguousarray(x[pre]) for x in (y, typ, dd, nid)); tev = ddv > C11; cutv = np.r_[0, np.flatnonzero(np.diff(nidv)) + 1, len(nidv)]; Dv = (yv, typv, tev, nidv, cutv); assert int(nidv.max()) + 1 == N and len(cutv) == N + 1 and ddv.max() <= C15
    P = pdata(D); Pv = pdata(Dv); Clock, gd, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, 0.01, 100.0); Clock_v, _, _ = C7.clock_factory(ALIB, yv, nidv, ddv, typv, tev, 0.01, 100.0)
    # code test 1: the pooled filter is r157's filter, in both of its modes, and its likelihood is r122's density
    rng = np.random.default_rng(174); par = np.column_stack([rng.uniform(-0.05, 0.05, N), rng.uniform(0.02, 0.1, N), rng.uniform(0.01, 0.08, N), rng.uniform(0.0, 0.1, N), rng.uniform(0.7, 0.85, N), rng.uniform(3, 12, N)]); Jt = np.where(r0, 3.0 * P["v0"][nid], 0.0)
    for d0 in (-1.0, 5.0):
        ll, h, v = pfilt(P, par, Jt, 1.8, d0, P["zero"], P["ne"], whole=True); ll2, _, _ = pfilt(P, par, Jt, 1.8, d0, P["zero"], P["ne"])
        for i in range(min(N, 25)):
            s, e_ = cut[i], cut[i + 1]; m_ = par[i, 0] * math.sqrt(P["v0"][i]); e = np.ascontiguousarray(y[s:e_] - m_); hG, vG = L7.gjfilt(e, typ[s:e_], np.ascontiguousarray(Jt[s:e_]), par[i, 1] * P["v0"][i], par[i, 2], par[i, 3], par[i, 4], 1.8, d0, P["v0"][i]); k = int(P["ne"][i])
            assert np.allclose(h[s:e_], hG, rtol=1e-10) and np.allclose(v[s:e_], vG, rtol=1e-10) and abs(ll[i] - float(M.ldens(e[:k], vG[:k], par[i, 5]).sum())) < 1e-6 * abs(ll[i]) and ll[i] == ll2[i]
    del h, v, Jt; lg("code test passed: the pooled filter equals r157's and its likelihood r122's density (%d stocks, %d rows, %d before 2016, %d scored)" % (N, len(y), int(pre.sum()), int(te.sum())))
    with Pool(NW) as pool:   # every per-stock fit
        S0 = routine(D, Clock, False, None, pool); S1 = routine(D, Clock, True, S0["X"], pool); lg("(c) the model with a leverage term estimated stock by stock on the days before 2016")
        if MAXN: R1 = L7.routine(D, Clock, True, S0["X"], pool); assert np.array_equal(R1["v"], S1["v"]) and np.array_equal(R1["h"], S1["h"]) and tuple(R1["p5"]) == tuple(S1["p5"]) and R1["k5"] == S1["k5"]; R1 = None; lg("code test passed: the routine written out here equals r157's own")
        V0 = routine(Dv, Clock_v, False, None, pool); V1 = routine(Dv, Clock_v, True, V0["X"], pool); lg("the same on the days before 2012, for the validation")
    S0 = V0 = None   # from here on every check is recorded and enforced only at the end, after the rows and the result file are written
    for li, a in enumerate(AL): chk("r157's stored forecast at %g%%: 99.9th percentile of the relative difference from (c) as estimated here" % (100 * a), float(np.quantile(np.abs((S1["mu"][te] + np.sqrt(S1["v"][te]) * tqi(a, S1["nu"][te])) / lev7[li] - 1), 0.999)), 0.0, 1e-3)
    for c, k9 in (("v", "vL"), ("mu", "muL"), ("nu", "nuL"), ("h", "hL")): x9 = S9[k9][keep].astype(float); chk("r169's stored scale, %s: 99.9th percentile of the difference from (c) as estimated here, relative to the larger of the stored value and 1e-4" % c, float(np.quantile(np.abs(S1[c] - x9) / np.maximum(np.abs(x9), 1e-4), 0.999)), 0.0, 1e-3); del x9
    lg("(c) compared with r157's stored forecasts and r169's stored scale")
    # (a): the pooled likelihoods, in a worker process of their own
    PJOB.update(all=(P, Clock), val=(Pv, Clock_v))
    try:   # a pool of this kind raises when its worker process dies (multiprocessing's Pool would wait for ever); the worker is forked, so it holds PJOB
        with ProcessPoolExecutor(1, mp_context=get_context("fork")) as p1: PA, PV = list(p1.map(pooled_job, ("all", "val")))
    except BrokenProcessPool: sys.exit("the worker process that maximises the pooled likelihoods died before it returned (killed, or out of memory). Nothing was scored and nothing was written")
    PA.update(mu=(PA["x"][0] * np.sqrt(P["v0"]))[nid], nu=np.full(len(y), PA["x"][5])); RUNS = {"(a) on the days before 2016": PA["runs"], "(a) on the days before 2012": PV["runs"]}
    capped = [(w_, p_, r_["search"]) for w_, o_ in RUNS.items() for p_, rs in o_.items() for r_ in rs if r_["exit status (0 converged, 1 the cap on evaluations, 2 the cap on iterations)"] != 0]
    if capped: sys.exit("a search of the pooled likelihood ended at its cap and not by convergence: %s. Nothing was scored and nothing was written" % capped)
    lg("(a) the pooled model estimated on the days before 2016 and on the days before 2012: %d searches of the likelihood, every one ended by convergence (evaluations by pass: %s and %s)" % (sum(len(rs) for o_ in RUNS.values() for rs in o_.values()), PA["nfev"], PV["nfev"]))
    # the rule for k: held-out Student-t log-likelihood of 2012 to 2015
    PSIv = to_psi(V1["X"]["S"], Pv["v0"]); nho = int((Pv["n"] - Pv["ne"]).sum()); VAL = []; qv = {}
    for k in GRID:
        par, w = shrink(PSIv, PV["x"], Pv["ne"].astype(float), k); ll, h, v = pfilt(Pv, par, V1["J3"], V1["kD"], -1.0, Pv["ne"], Pv["n"], whole=True); VAL.append(float(ll.sum()))
        for a in AL: qv[(k, a)] = float(M.pin(yv, (par[:, 0] * np.sqrt(Pv["v0"]))[nidv] + np.sqrt(v) * M.tq(a, par[:, 5])[nidv], a)[tev].sum())   # for information; the rule does not use it. The Student-t quantile is evaluated per stock and indexed
        if k == 0: chk("at k = 0 the validation's shrunk clocks are the per-stock clocks: largest relative difference", float(np.max(np.abs(h / V1["h"] - 1))), 0.0, 1e-8, universe=False)
    kstar = GRID[int(np.argmax(VAL))]; krule = kstar; del h, v
    if MAXN and TESTK is not None: kstar = float(TESTK); assert kstar in GRID, "R174_TESTK must be a value of the grid"
    lg("k chosen on 2012 to 2015 (%d held-out stock-days, %d values of k tried)%s%s" % (nho, len(GRID), ": %s" % krule if FULL else "", "; set by hand to %s for this test" % kstar if MAXN and TESTK is not None else ""))
    # (b), its limit, and code test 2: at k = 0 the whole path of (b) gives the per-stock model back
    PSI = to_psi(S1["X"]["S"], P["v0"]); xp = PA["x"]; B0 = shrunk(P, Clock, S1, PSI, xp, 0.0)
    # v's tolerance is looser: its announcement clock is searched again by a simplex, which may stop a hair away from where r157's stopped
    for c, tol in (("h", 1e-8), ("v", 1e-3), ("mu", 1e-8), ("nu", 1e-8)): chk("at k = 0 the shrunk model is the per-stock model, %s: largest difference relative to the larger of the value and 1e-12" % c, float(np.max(np.abs(B0[c] - S1[c]) / np.maximum(np.abs(S1[c]), 1e-12))), 0.0, tol, universe=False)
    BI = shrunk(P, Clock, S1, PSI, xp, float("inf")); SB = B0 if kstar == 0 else (BI if np.isinf(kstar) else shrunk(P, Clock, S1, PSI, xp, kstar)); par_c = B0["par"]; llP = float(pfilt(P, xp[:6], S1["J3"], S1["kD"], -1.0, P["zero"], P["ne"])[0].sum())
    SAME = {"b": "c"} if kstar == 0 else ({"b": "i"} if np.isinf(kstar) else {}); CLK = {"a": PA, "i": BI, "c": S1}; res = lambda c: SAME.get(c, c)
    if not SAME: CLK["b"] = SB
    ALL4 = ("a", "b", "i", "c"); DIST = [c for c in ALL4 if c not in SAME]; EXT = {"a": "a+", "c": "c+"}; EXTS = list(EXT.values())   # DIST: the clocks that are built; a clock in SAME is another one exactly and is reported under both names. EXT: (a) and (c) with the stock-level input
    END = "k is inside the grid: (b) is a clock of its own" if not SAME else ("k = 0: (b) is (c). (c)'s forecasts are reported under (b)'s name and every pair of (b) against (c) is zero" if kstar == 0 else "k = infinity: (b) is its limit, the pooled daily clock on the per-stock fit's announcement variance. The limit's forecasts are reported under (b)'s name; '(b) against (a)' is the step from the limit to (a) and '(b) against (c)' the step from (c) to the limit")
    B0 = None if kstar != 0 else B0; lg("(b) the shrunk model and its limit built (%d clocks to carry inputs)" % len(DIST))
    PVX, PVN = np.array(PV["x"], float), PV["nfev"]; V1 = PV = Pv = Dv = yv = typv = ddv = nidv = tev = Clock_v = PSIv = None; PJOB.clear()
    # r169's five inputs on each clock's scale, r169's rule and r169's trees
    L9.G.update(S=cut, y=y, SC={c: (CLK[c]["mu"], np.sqrt(CLK[c]["v"])) for c in DIST})
    with Pool(NW) as pool: fe = pool.map(L9.feat, range(N), chunksize=4)
    FE = {c: np.concatenate([o[c] for o in fe]) for c in DIST}; del fe
    for c in DIST: sc = L9.G["SC"][c][1]; chk("the inputs of clock %s stand on its scale: largest difference between the stored z and (y - mean) / scale" % c, float(np.max(np.abs(FE[c][:, 5] - ((y - CLK[c]["mu"]) / np.maximum(sc, 1e-6)).astype(np.float32)))), 0.0, 1e-5, universe=False)
    L9.G.clear(); LVL = {c: np.add.reduceat(np.where(pre, np.log(CLK[c]["v"]), 0.0), cut[:-1]) / P["ne"] for c in EXT}   # the stock-level input on (a) and on (c): the mean over the stock's days before 2016 of the log of that clock's variance forecast
    RU = {c: rule(FE[c], pre, te) for c in DIST}
    for c, x in EXT.items(): RU[x] = rule(FE[c], pre, te, extra=LVL[c][nid])
    lg("%d stocks: r169's inputs built and r169's rule fitted on %d clocks, and with the stock-level term on (a) and on (c)" % (N, len(DIST)))
    for c in DIST: L9.POOLS[c] = (FE[c][RU[c]["ok"], :5], FE[c][RU[c]["ok"], 5], FE[c][te, :5])
    for c, x in EXT.items(): X6 = np.column_stack([FE[c][:, :5], LVL[c][nid].astype(np.float32)]); L9.POOLS[x] = (X6[RU[c]["ok"]], FE[c][RU[c]["ok"], 5], X6[te]); del X6
    del FE; jobs = [(c, a) for c in DIST + EXTS for a in AL]
    with Pool(max(1, min(NW, NTREE, len(jobs)))) as pool: ZQ = {(k, t): q for k, t, q in pool.map(L9.fit_job, jobs, chunksize=1)}
    L9.POOLS.clear(); lg("r169's trees fitted: %d fits (%d clocks and the stock-level input on (a) and on (c), two levels)" % (len(jobs), len(DIST)))
    # the forecasts that are estimated here, and the stored rows, written before anything is scored or enforced
    MUT = {c: CLK[c]["mu"][te] for c in DIST}; SCT = {c: np.sqrt(CLK[c]["v"][te]) for c in DIST}; NUT = {c: CLK[c]["nu"][te] for c in DIST}; PQ = {}; QT = {}; MLT = {}
    for c, x in EXT.items(): MUT[x], SCT[x] = MUT[c], SCT[c]
    for c in DIST + EXTS:
        z = RU[c]["z"].astype(float); ok = RU[c]["ok"]; e = np.exp(RU[c]["f"]); MLT[c] = e[te]
        for li, a in enumerate(AL): PQ[(c, li)] = (float(np.quantile(z[ok], a)), float(np.quantile((z / e)[ok], a))); QT[(c, li)] = MUT[c] + SCT[c] * ZQ[(c, a)]
    del z, e; TAG = {"a": "pooled", "b": "shrunk", "i": "limit", "c": "stock", "a+": "pooled_with_level", "c+": "stock_with_level"}
    SAVE = {"%s_%s" % (x, TAG[c]): CLK[c][x].astype(np.float32) for c in DIST for x in ("mu", "nu", "h", "v")}; SAVE.update({"rule_" + TAG[c]: RU[c]["f"].astype(np.float32) for c in DIST + EXTS}); SAVE.update({"coef_" + TAG[c]: RU[c]["b"] for c in DIST + EXTS})
    SAVE.update({"q_%s_%d" % (TAG[c], li): QT[(c, li)].astype(np.float32) for c in DIST + EXTS for li in (0, 1)}); SAVE.update({"pooled_quantiles_" + TAG[c]: np.array([PQ[(c, li)] for li in (0, 1)]) for c in DIST + EXTS})
    SAVE.update(par_pooled=np.array(xp, float), par_shrunk=SB["par"], par_stock=par_c, weight=SB["w"], k=np.array([kstar]), level_input_pooled=LVL["a"], level_input_stock=LVL["c"], shrunk_is=np.array([TAG[res("b")]]))   # q_*: the trees' forecasts on the scored rows; everything else by row or by stock
    if FULL: np.savez_compressed(os.path.join(UD, "r174rows.npz"), **SAVE); lg("stored the rows (%d arrays) before scoring" % len(SAVE))   # licensed returns are behind the rows: they stay in data/
    else: buf = io.BytesIO(); np.savez_compressed(buf, **SAVE); lg("code test: the stored rows written to memory (%d arrays, %d bytes), not to a file" % (len(SAVE), buf.getbuffer().nbytes)); buf = None
    SAVE = None; okv = all(bool(np.isfinite(CLK[c][x]).all()) for c in DIST for x in ("mu", "nu", "h", "v")) and all(bool((CLK[c]["v"] > 0).all()) for c in DIST) and all(bool(np.isfinite(RU[c]["f"]).all()) for c in RU) and all(bool(np.isfinite(q).all()) for q in ZQ.values())
    chk("r169's stored rule on (c)'s scale: largest difference of x'b", float(np.max(np.abs(RU["c"]["f"].astype(np.float32) - S9["rule_L"][keep]))), 0.0, 1e-4)
    for li, a in enumerate(AL): chk("r169's stored trees on (c)'s scale at %g%%: 99.9th percentile of the relative difference of the forecast" % (100 * a), float(np.quantile(np.abs(QT[("c", li)].astype(np.float32) / S9["q_L_%d" % li][kt] - 1), 0.999)), 0.0, 1e-3)
    # scoring, on the scored rows
    CN = {"a": "(a) the pooled clock", "b": "(b) the shrunk clock", "i": "the limit of (b), the pooled daily clock on the per-stock announcement variance", "c": "(c) the per-stock clock"}; FORM = {"own": "own Student-t", "pooled": "one pooled quantile", "rule": "the rule and one pooled quantile", "trees": "the trees"}
    FN = lambda c, f: "%s, %s" % (CN[c], FORM[f]); XT = {c: CN[c] + ", the trees with the stock-level input" for c in EXT}; XR = {c: CN[c] + ", the rule with the stock-level input and one pooled quantile" for c in EXT}; K7N = "the model with a leverage term"
    n_i = P["ne"].astype(int); short = n_i < n_i.max(); med = float(np.median(n_i[short])) if short.any() else 0.0; GR = [("stocks with the shortest estimation samples", short & (n_i <= med)), ("stocks with shorter samples", short & (n_i > med)), ("stocks with all %d days" % n_i.max(), ~short)]; GR = [(g, m_) for g, m_ in GR if m_.any()]
    STEP = (("one pooled quantile against the clock's own Student-t", "pooled", "own"), ("the rule against one pooled quantile", "rule", "pooled"), ("the trees against one pooled quantile", "trees", "pooled"), ("the trees against the clock's own Student-t", "trees", "own"))
    S9N = {"one pooled quantile against the clock's own Student-t": "one pooled quantile in place of the scale's own quantile", "the rule against one pooled quantile": "the rule, one pooled quantile on both sides", "the trees against one pooled quantile": "trees ahead of one pooled quantile", "the trees against the clock's own Student-t": "trees ahead of the scale's own quantile"}
    PAIRKEY = "points of GARCH-t's loss over all scored days, statistic on daily means over the cell's rows, statistic on daily sums over all scored days"; LEV = {}; okf = True
    GRPKEY = "points of GARCH-t's loss over all scored days, statistic on daily means over the group's rows of the cell, statistic on daily sums over all scored days; all days, the crash, all other days and by year"; NOSTAT = " (a ratio of two sums: it has no statistic)"
    for li, a in enumerate(AL):
        lv = "level %g%%" % (100 * a); Q = {G0: Gs[0] + Gs[1] * tqi(a, Gs[2]), MD: Ms[0] + Ms[1] * tqi(a, Ms[2]), TJ: tj[li]}; PQo = {}
        for c in ALL4:
            k = res(c); qP, qR = PQ[(k, li)]; PQo[CN[c]] = [R(qP, 4), R(qR, 4)]
            Q[FN(c, "own")] = MUT[k] + SCT[k] * tqi(a, NUT[k]); Q[FN(c, "pooled")] = MUT[k] + SCT[k] * qP; Q[FN(c, "rule")] = MUT[k] + SCT[k] * MLT[k] * qR; Q[FN(c, "trees")] = QT[(k, li)]
        for c, x in EXT.items(): Q[XT[c]] = QT[(x, li)]; Q[XR[c]] = MUT[x] + SCT[x] * MLT[x] * PQ[(x, li)][1]; PQo[XR[c]] = [R(PQ[(x, li)][0], 4), R(PQ[(x, li)][1], 4)]
        okf = okf and all(bool(np.isfinite(q).all()) for q in Q.values()); L = {k: M.pin(yt, q, a) for k, q in Q.items()}; tot = float(L[G0].sum()); pr = lambda k1, k2: cells(L[k2] - L[k1], tot)   # k1 against k2: positive, k1 has the lower loss
        cO, cP, cR, cT = (FN("c", f) for f in ("own", "pooled", "rule", "trees")); dif = lambda c: (L[FN(c, "rule")] - L[FN(c, "trees")]) - (L[cR] - L[cT])
        def share(c, m_): num = float((L[FN(c, "pooled")] - L[FN(c, "rule")])[m_].sum()); den = float((L[FN(c, "pooled")] - L[FN(c, "trees")])[m_].sum()); return R(100 * num / den, 1) if den > 0 else None
        o = {"one pooled quantile of the standardised return before 2016 on each clock: plain, after the rule": PQo}
        GA = o["gain over GARCH-t: " + PAIRKEY] = {k: pr(k, G0) for k in Q if k != G0}
        o["against the per-stock clock with the same quantile form: " + PAIRKEY] = {CN[c]: {FORM[f]: pr(FN(c, f), FN("c", f)) for f in FORM} for c in ("a", "b", "i")}
        TR = o["the trees against the rule on each clock: " + PAIRKEY] = {CN[c]: pr(FN(c, "trees"), FN(c, "rule")) for c in ALL4}
        o["the trees against the rule on a clock, less the same pair on the per-stock clock: " + PAIRKEY] = {CN[c]: cells(dif(c), tot) for c in ("a", "b", "i")}
        ST = o["the steps between quantile forms on each clock: " + PAIRKEY] = {CN[c]: {s: pr(FN(c, f1), FN(c, f2)) for s, f1, f2 in STEP} for c in ALL4}
        o["between the pooled clocks, same quantile form: " + PAIRKEY] = {"(b) against (a)": {FORM[f]: pr(FN("b", f), FN("a", f)) for f in FORM}, "(b) against its limit": {FORM[f]: pr(FN("b", f), FN("i", f)) for f in FORM}, "the limit of (b) against (a)": {FORM[f]: pr(FN("i", f), FN("a", f)) for f in FORM}}
        SL = o["the stock-level input on (a) and on (c): " + PAIRKEY] = {}   # on one clock the input against its absence; across the two clocks six inputs against six
        for c in EXT: SL[CN[c] + ": the trees with it against the trees without it"] = pr(XT[c], FN(c, "trees")); SL[CN[c] + ": the rule with it against the rule without it"] = pr(XR[c], FN(c, "rule")); SL[CN[c] + ": the trees with it against the rule with it"] = pr(XT[c], XR[c])
        SL["the input on both clocks: the trees with it on (a) against the trees with it on (c)"] = pr(XT["a"], XT["c"]); SL["the input on both clocks: the rule with it on (a) against the rule with it on (c)"] = pr(XR["a"], XR["c"])
        SL["the input on both clocks: the trees with it against the rule with it on (a), less the same pair on (c)"] = cells((L[XR["a"]] - L[XT["a"]]) - (L[XR["c"]] - L[XT["c"]]), tot)
        RF = o["for reference, not like for like: r140's stored best trees (another scale, calendar inputs) against each clock's forms: " + PAIRKEY] = {CN[c]: {FORM[f]: pr(TJ, FN(c, f)) for f in ("own", "rule", "trees")} for c in ALL4}
        SH = o["description, a ratio with no standard error: share of the trees' gain over one pooled quantile that the rule has, pct, all days and all other days (None where the trees gain nothing)"] = {CN[c]: [share(c, ALLT), share(c, ~crt)] for c in ALL4}
        BR = o["breach, pct"] = {k: {lab: R(100 * (yt <= Q[k])[m_].mean(), 2) for lab, m_ in BRC} for k in Q}
        BY = {}
        for g, m_ in GR:
            rw = m_[nidt]; tg = float(L[G0][rw].sum())
            BY[g] = {"stocks": int(m_.sum()), "days in the estimation sample, shortest and longest": [int(n_i[m_].min()), int(n_i[m_].max())], "scored stock-days": int(rw.sum()), "gain over GARCH-t with the clock's own Student-t, pct of GARCH-t's loss in the group" + NOSTAT: {CN[c]: R(100 * (1 - L[FN(c, "own")][rw].sum() / tg), 2) for c in ALL4},
                     "against (c), own Student-t on both sides: " + GRPKEY: {CN[c]: cells(L[cO] - L[FN(c, "own")], tot, rw, kinds=False) for c in ("a", "b", "i")},
                     "against (c), own Student-t on both sides, all days: pct of GARCH-t's loss in the group" + NOSTAT: {CN[c]: R(100 * float((L[cO] - L[FN(c, "own")])[rw].sum()) / tg, 3) for c in ("a", "b", "i")}}
        o["by length of the stock's estimation sample"] = BY; bs = lambda x: np.bincount(nidt, weights=x, minlength=N); g0 = bs(L[G0])
        def rank(c): g = (bs(L[cO]) - bs(L[FN(c, "own")])) / g0; return R(stats.spearmanr(n_i, g)[0]) if short.any() and np.ptp(g) > 0 else None   # None where every stock's gain is the same, as it is for (b) when (b) is (c)
        o["across stocks: rank correlation of the days in the estimation sample with the stock's gain over (c) in pct of its GARCH-t loss (own Student-t on both sides); share of stocks with a gain, pct"] = {CN[c]: [rank(c), R(100 * np.mean(bs(L[cO]) > bs(L[FN(c, "own")])), 1)] for c in ("a", "b", "i")}
        LEV[lv] = o
        # the checks of (c) against the result files of r157, r169, r169_by_year and r175 (they bind on a full run)
        s7 = REF7[lv]; g7 = s7["gain over GARCH-t, pct of its loss (Diebold-Mariano)"]; s9 = REF9[lv]; g9 = s9["gain over GARCH-t, pct of its loss (Diebold-Mariano)"]; l9 = s9["the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"][K7N]; g2 = lambda k: R(100 * (1 - L[k].sum() / tot), 2)
        for k, k7 in ((cO, K7N), (MD, MD), (TJ, TJ)): chk("%s, r157's result file: gain of %s" % (lv, k7), g2(k), g7[k7][0], 0.011); chk("%s, r157's result file: statistic of the gain of %s" % (lv, k7), GA[k]["all days"][1], g7[k7][1], 0.021)
        a7 = s7["the model with a leverage term ahead of, points of GARCH-t's loss (Diebold-Mariano), by type of day"][TJ]["all days"]; t7 = RF[CN["c"]][FORM["own"]]["all days"]; chk("%s, r157's result file: r140's stored trees against (c), points" % lv, t7[0], -a7[0], 0.0011); chk("%s, r157's result file: the same, statistic" % lv, t7[1], -a7[1], 0.021)
        for lab in ("all days", "reaction days", "day after", "ordinary days"): chk("%s, r157's result file: breach rate of (c) on %s" % (lv, lab), BR[cO][lab], s7["breach, pct"][K7N][lab], 0.011)
        for k, k9 in ((cO, K7N), (cP, K7N + ", one pooled quantile"), (cR, K7N + ", the rule and one pooled quantile"), (cT, "trees on the scale of the model with a leverage term")): chk("%s, r169's result file: gain of %s" % (lv, k9), g2(k), g9[k9][0], 0.011); chk("%s, r169's result file: statistic of the gain of %s" % (lv, k9), GA[k]["all days"][1], g9[k9][1], 0.021)
        for mine, theirs in [(ST[CN["c"]][s], l9[S9N[s]]) for s, _, _ in STEP] + [(TR[CN["c"]], l9["trees ahead of the rule with one pooled quantile"])]:
            for lab in ("all days",) + KIND: got = cell(mine, lab); chk("%s, r169's result file: a step on (c), %s, points" % (lv, lab), got[0], theirs[lab][0], 0.0011); chk("%s, r169's result file: the same, statistic on daily means" % lv, got[1], theirs[lab][1], 0.021)
        chk("%s, r169's result file: share of the trees' gain over one pooled quantile that the rule has" % lv, SH[CN["c"]][0], l9["share of the trees' gain over one pooled quantile that the rule reproduces, pct"], 0.051)
        p5 = REF5[lv][K7N]["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"]; py = REFY[lv][K7N]["by year"]   # these two files rebuilt the rule from rows stored in single precision, hence the wider tolerances
        for lab, lab5 in (("all days", "all days"), ("the crash", "the crash"), ("all other days", "outside the crash")):
            for j, (what, tol) in enumerate((("points", 0.0021), ("statistic on daily means", 0.031), ("statistic on daily sums", 0.031))): chk("%s, r175's result file: the trees against the rule on (c), %s, %s" % (lv, lab, what), TR[CN["c"]][lab][j], p5[lab5][j], tol)
        for k in YRS: chk("%s, r169_by_year's result file: the trees against the rule on (c) in %s, points" % (lv, k), TR[CN["c"]]["by year"][k][0], py[k][0], 0.0021); chk("%s, r169_by_year's result file: the same, statistic on daily means" % lv, TR[CN["c"]]["by year"][k][1], py[k][1], 0.031)
        Q = L = None
    med6 = lambda par: {c: R(np.median(x), 4) for c, x in zip(("mean / sqrt(v0)", "omega / v0", "alpha", "leverage term", "beta", "nu"), np.asarray(par).T)}; sd6 = lambda par: [R(np.std(x), 4) for x in to_psi(np.asarray(par)[:, [0, 1, 2, 4, 5, 3]], np.ones(N)).T]
    num = lambda S: {"theta": R(S["p5"][0]), "phi": R(S["p5"][1], 4), "rho": R(S["p5"][2], 4), "gamma": R(S["p5"][3], 4), "lambda": R(S["p5"][4], 5), "kappa_1": R(S["k5"])}; TERMS = L9.RULE + ["the stock-level input less its mean"]
    EST = {"(a) the pooled model: mean / sqrt(v0), omega / v0, alpha, leverage term, beta, nu": [R(x, 5) for x in xp[:6]], "(a): alpha + half the leverage term + beta": R(xp[2] + 0.5 * xp[3] + xp[4], 5), "(a): the two pooled multiples of its first pass, reaction day and day after": [R(x) for x in PA["multiples"]], "(a): the announcement clock": num(PA),
           "(a) on the days before 2012: the same six numbers": [R(x, 5) for x in PVX[:6]], "(c): the announcement clock": num(S1), "(c): medians over stocks of the six numbers": med6(par_c), "(c): standard deviations over stocks, in the coordinates of the shrinkage (the last is 1 / nu)": sd6(par_c),
           "the validation, by k: held-out log-likelihood of 2012-2015 less the per-stock model's, per 1,000 stock-days; quantile loss of 2012-2015 below the per-stock model's at 2.5% and 1%, pct (not used by the rule)": {("%g" % k): [R(1000 * (VAL[j] - VAL[0]) / nho, 4)] + [R(100 * (1 - qv[(k, a)] / qv[(0.0, a)]), 3) for a in AL] for j, k in enumerate(GRID)},
           "k chosen": krule if np.isfinite(krule) else "infinity", "what the chosen k means for (b)": END, "(b): weight on the stock's own estimate, smallest and largest over stocks": [R(SB["w"].min(), 4), R(SB["w"].max(), 4)], "(b): the announcement clock": num(SB), "(b): medians over stocks of the six numbers": med6(SB["par"]), "(b): standard deviations over stocks, in the coordinates of the shrinkage": sd6(SB["par"]),
           "the limit of (b): the announcement clock": num(BI),
           "log-likelihood of the daily clocks on all rows before 2016, given the per-stock fit's announcement variance: (c), (b), the pooled clock; parameters of the daily clocks: (c), the pooled clock": [R(S1["ll_clock"], 0), R(SB["ll"], 0), R(llP, 0), 6 * N, 6],
           "searches of the pooled likelihood (Nelder-Mead): evaluations, iterations and exit status of each": RUNS, "likelihood evaluations in all, by pass: (a) on the days before 2016, on the days before 2012": [list(PA["nfev"]), list(PVN)],
           "the rule's coefficients on each clock": {**{CN[c]: {L9.RULE[j]: R(RU[res(c)]["b"][j], 4) for j in range(7)} for c in ALL4}, **{XR[c]: {TERMS[j]: R(RU[x]["b"][j], 4) for j in range(8)} for c, x in EXT.items()}},
           "stock-days before 2016 in the pooled fits of the rule and the trees, and scored rows where an input is missing (the rule is switched off there)": {CN[c]: [int(RU[res(c)]["ok"].sum()), RU[res(c)]["miss"]] for c in ALL4},
           "the stock-level input (mean over the stock's days before 2016 of the log of the clock's variance forecast): smallest, median, largest over stocks": {CN[c]: [R(LVL[c].min()), R(np.median(LVL[c])), R(LVL[c].max())] for c in EXT}, "tree settings": L9.C.HGB, "inputs": L9.C.ZX}
    OUT = {"universe": "the 1,830 stocks and rows of r116; every form estimated on days before 2016 and scored on 2016-2024", "predictions_written_before_run": "see the script header", "stocks": N, "stock-days before 2016": int(pre.sum()), "stock-days scored": int(te.sum()), "scored days": int(nd), "held-out stock-days of the validation (2012-2015)": nho, "grid of k": ["%g" % k for k in GRID],
           "signs": "A against B is the loss of B less the loss of A: positive means that A, the first named, has the lower loss. Points are points of GARCH-t's loss over all scored days.",
           "statistics": "each figure in points is followed by two Diebold-Mariano statistics (Bartlett, ten lags): on daily means over the rows of the cell (r124's routine), and on daily sums over all scored days, a day with no row of the cell counting as zero (the test of the points). The crash is February to April 2020.",
           "clocks reported under two names": {CN[c]: CN[k] for c, k in SAME.items()}, "checks": {"every binding check passes": all(c["passes"] for c in CHECKS if c["binding"]), "binding checks": sum(c["binding"] for c in CHECKS), "list": CHECKS}, "estimates": EST, **LEV, "workers": NW}
    cnt = walk({k: v for k, v in OUT.items() if k != "checks"}); okall = okv and okf and cnt[1] == 0; OUT["numbers in this file outside the checks; of them not finite; entries that are None (a statistic of fewer than 12 days, a share with no gain under it, or a rank correlation of a gain that is the same for every stock)"] = list(cnt); OUT["seconds"] = R(time.time() - t0, 0); txt = json.dumps(OUT, indent=1)
    bad = [c["check"] for c in CHECKS if c["binding"] and not c["passes"]]
    if MAXN:
        lg("code test on %d stocks: every forecast and every variance finite %s; every number of the result outside the checks finite %s (the result was written to a string); %d checks computed, %d of them binding on a test, failed among those: %d; nothing scored is printed and nothing is written" % (N, okv and okf, cnt[1] == 0, len(CHECKS), sum(c["binding"] for c in CHECKS), len(bad)))
        sys.exit(0 if okall and not bad else 1)
    os.makedirs(OUTD, exist_ok=True); open(os.path.join(OUTD, "universe.json"), "w").write(txt)
    for lv, o in LEV.items(): lg("%s: %s" % (lv, json.dumps(o)[:20000]))
    lg("estimates: %s" % json.dumps({k: v for k, v in EST.items() if not k.startswith("searches")})); lg("wrote the result file and the stored rows; %d numbers, %d not finite; %d checks, failed: %s" % (cnt[0], cnt[1], len(CHECKS), bad))
    assert okall, "a forecast or a reported number is not finite (the rows and the result file were written)"
    assert not bad, "checks failed (the rows and the result file were written, with every check in the file): %s" % bad
