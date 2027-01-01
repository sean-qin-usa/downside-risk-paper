# r178: a confidence set over the ladder. Which forecasts are still standing when all of them are compared at once?
# Model confidence sets over the forecasts of r169, r175 and r174, from their stored rows, with no new fit.
#
# The question. Section 89 of the results note (r169) compares the forecasts of its ladder pair by pair, and
# Sections 90 and 91 (r175, r174) add the equal-weight average of the like-for-like pair and two more daily clocks.
# A table of pairwise statistics has no joint level: the 23 forecasts of the ladder make 253 pairs, and the pairs do
# not say which forecasts the nine scored years can tell from the best one when all of them are in the comparison
# together. The model confidence set of Hansen, Lunde and Nason (2011) is built for that. It removes forecasts one
# at a time, the worst first, for as long as a test rejects that those still in have the same expected loss, and the
# forecasts left form the set. r145 computed it for the paper's table of designs (Sections 63, 73 and 77). It has
# not been computed for the ladder.
#
# Candidates. All stand on the 1,830 stocks and rows of r116, are estimated on days before 2016 and are scored on
# 2016 to 2024 (3,701,370 stock-days on 2,264 days) by the quantile loss at 2.5% and 1%.
#   Set A, the ladder of Section 89, every cell of its table: 23 forecasts. Four scales, g (GARCH-t), m (the model),
#     L (the model with a leverage term) and k (GJR-GARCH with a skewed t and no date), and on each of them the
#     scale's own quantile (Student-t; skewed t on k), an extreme-value tail by stock, one pooled quantile, the rule
#     with one pooled quantile and the rule with an extreme-value tail by stock; on g, m and L also the trees on the
#     five inputs. No cell of the table is left out.
#   Set B, 15 forecasts: the six forecasts of Set A on scale L; the equal-weight average of the trees and the rule
#     with one pooled quantile on L (r175); and on each of r174's shrunk clock (b) and fully pooled clock (a) the
#     clock's own Student-t, one pooled quantile, the rule with one pooled quantile, and the trees.
#   Left out, and why. The three stored forecasts of r140 that Section 89 prints under its table for reference stand
#     on another scale and two of them have calendar inputs; they are not cells of the ladder. r174's limit of (b)
#     is within 0.03 points of (a) in every cell and is the same experiment (Section 91); its forms with a
#     stock-level input are not among the four forms. No weight other than one half is a candidate.
# How each forecast is rebuilt. Nothing here is random and no model is estimated that the source scripts did not
# estimate in the same way from the same rows before 2016.
#   own: the stored mean plus the stored scale times the Student-t quantile at the stored degrees of freedom (on k
#     the skewed-t quantile, r150's sk_ppf, at the stored degrees of freedom and skewness).
#   pooled: the empirical quantile of the standardised return z over the stock-days before 2016 on which the five
#     inputs exist, computed again here as r175 computes it. z is (return less mean) over scale, computed in double
#     precision and kept in single, as r169 keeps it; the rows of the fit are those before 2016 on which the stored
#     x'b is not zero (r169 sets it to zero where an input is missing). On r174's two clocks the pooled quantiles
#     are read from r174's stored rows and are not computed again.
#   rule: the scale times exp(x'b) times the pooled quantile of z / exp(x'b). The rule's x'b is stored by row, so
#     its least-squares regression is not run again.
#   tail by stock: r125's routine gpd, which is the one r169 calls (a generalised Pareto tail fitted by maximum
#     likelihood to the largest tenth of a stock's losses before 2016), run again on each stock's z before 2016 and
#     on its z / exp(x'b). This is the one estimate that is made again: 14,640 fits of two numbers. The routine is
#     deterministic. On scales L and k, and after the rule on every scale, its input differs from r169's in the
#     eighth digit, because r169 held the scale and x'b in double precision and the stored rows hold them in single.
#     So those six cells are rebuilt to that precision and not bit for bit, and the check below says whether a
#     printed digit moves. (Every form on L and k stands on a scale stored in single precision; r175 and the
#     recomputation of Section 91 rebuilt the other forms from the same rows without moving a printed figure in
#     points.)
#   trees: the stored quantiles of r169 and r174 on the scored rows. No tree is fitted.
#   average: half the trees' quantile plus half the rule's, on L.
# What is estimated here (the pooled quantiles on four scales and the tails by stock) is written to
# data/panels/crsp_universe/r178rows.npz before any loss is computed and read back from that file. Every forecast is
# then one line of arithmetic on stored rows, so the forecasts themselves are not stored a second time.
# Checks, recorded in the result file and binding on a full run. Each rebuilt forecast must reproduce, to the
# printed digit, the figure its source result file gives: the gain over GARCH-t of every forecast of Set A (r169's
# file, two decimals); the pooled quantiles and the number of rows of the pooled fits (r169's file); the trees ahead
# of the rule on g, m and L, and the average ahead of the rule and ahead of the trees, each over all days, in the
# crash and outside it (r175's file, points to three decimals); the gain of the eight forecasts on r174's clocks in
# the same three cells (r174's file). The statistics beside those figures are recorded and do not bind. The result
# file is written before a check is enforced, so a run in which one fails leaves its file, with the failure in it,
# and then stops with an error.
# No scored return enters an estimate. In every run, before anything is scored, the estimates are computed three
# times on the first 40 stocks: from the stored returns, with the returns of 2016 to 2024 changed, and with the
# returns before 2016 changed. The first two must agree bit for bit. The third must differ, which shows that the
# comparison can fail. The run stops before scoring if either does not hold.
#
# What is computed. For each set, each level and each of three periods (all days; all days outside February to April
# 2020; February to April 2020 alone, the 62 days of "the crash", as description only), and for Set A also reaction
# days alone: the model confidence set at the 90% and the 75% level, with the T-max statistic and with the range
# statistic, on two daily series, with a stationary bootstrap of days at mean block lengths of 10 and 63 trading
# days, 5,000 draws and seed 0. That is eight variants of each set. The result file gives, for each, the p-value of
# every candidate, the order of elimination and the two sets.
#   The two daily series (the convention of r175's addendum, both side by side everywhere). Daily means: the
#     cross-sectional mean loss over the cell's rows on each day that has such a row, each day counting once. Daily
#     sums: the sum of the losses of the cell's rows on each of the 2,264 scored days, a day with no such row
#     counting as zero; its mean is the cell's share of the nine-year loss, so a set on daily sums is a statement
#     about points. Rows per day fall from 1,829 to 1,403 over the test, so the two series weight days differently
#     even over all days.
#   The two statistics, as the package that r145 uses defines them. T-max: each forecast still in the set is
#     measured against the average of the set, its mean loss less the set's mean over the bootstrap standard
#     deviation of that difference; the largest of these is the statistic and its forecast is the one removed.
#     Range: the largest standardised difference between any two forecasts still in the set; the worse of that pair
#     is removed. A forecast's p-value is the largest p-value of any step up to the one that removed it, and the
#     forecast never removed has 1. A forecast is in the 90% set if its p-value is above 0.10 and in the 75% set if
#     it is above 0.25 (the package's rule and r145's; with 5,000 draws a p-value is a multiple of 0.0002).
#   The bootstrap draws days, so every candidate of a set is resampled on the same days. With the same seed, two
#     sets with the same number of days and the same block length are computed on the same draws. In the cell of the
#     crash the series of daily means has 62 days, fewer than one block of 63: that variant is computed and means
#     little.
# What is reused. From r145: the estimator it calls (the class MCS of the arch package, taken from r145's namespace)
# with r145's arguments. r145's own routine, sets(), is fixed to the 90% level, to daily means with GARCH-t among
# the candidates, and to p-values of three decimals without the order of elimination, so the tables are built by a
# routine of this script that calls the same estimator. In every run that routine is checked against sets() on one
# cell (Set A, 2.5%, all days, daily means, all four variants): the order of elimination and the 90% set must be the
# same and every p-value must equal r145's third decimal. From r125, gpd. From r150, sk_ppf. From r122, the quantile
# loss and the Student-t quantile. r169 itself is not imported: its inputs, its regression and its trees are in its
# stored rows.
#
# What a confidence set can and cannot say here.
#   1. Membership is not equality. A forecast in the set is one that these nine years do not separate from the best
#      candidate at the stated level. Two members may differ by more than the paper's effects (over all days the
#      nine years would detect a lead of 0.95 points on L with 80% power, Section 90), and a wide set is a statement
#      about the noise in the loss differences, not about the forecasts being alike. Section 90 is the example: the
#      trees and the rule have the same nine-year loss to 0.02 points, and the rule does not contain the trees.
#   2. The sets over all days will be wide, and it is known why. Four days of March 2020 carry most of the variance
#      of several loss differences (of the pair on L, 0.38 of the 0.39 points of the crash), so what a set over all
#      days measures is largely how often a bootstrap draw holds those days. That is why every set is also given
#      outside February to April 2020. That window was chosen after the results were seen.
#   3. This is a description of joint uncertainty and not a test specified in advance. The candidates were chosen
#      after their pairwise results were known, so no p-value here has the meaning it would have for a list fixed
#      beforehand. Several forms were also developed with the scored years in view, and Section 89 says which: the
#      leverage term and the extreme-value tail were added to the model after their gains on 2016 to 2024 had been
#      seen (three quarters of the leverage term's gain is 2020), whereas the trees' settings were fixed in Section
#      57 and the rule's form before r169 was run. The average was formed after the pair's tie had been seen
#      (Section 90), and the shrunk and the pooled clock were scored after Section 89 (Section 91). A set says
#      nothing about which of these would have been chosen without the scored years.
#   4. A set depends on its list. Under the T-max statistic one candidate with a variable loss widens every
#      comparison, because each forecast is measured against the average of those still in (r145 found this when the
#      model with a leverage term joined its list, Section 77). Set A holds four scales whose losses differ by up to
#      ten percent at 2.5% and sixteen at 1%, and Set B fifteen forecasts within 1.7 points of each other, so the
#      two sets answer different questions and a forecast's p-value in one is not its p-value in the other.
#   5. A set says nothing about containment, about cause, or about form against target. Whether one forecast holds
#      what another lacks is the slope test of Section 90. The cause of the trees' deficit in the crash is not named
#      there and is not named here, and the difference between the trees and the rule cannot be assigned to form or
#      to target by any comparison of losses.
#   6. The sets of the crash alone rest on 62 days of one episode and are description. The sets on reaction days
#      rest on 1.5% of the rows.
#
# Known when this was written (2027-01-01). Everything in Sections 89 to 91 of the results note and in the result
# files of r169, r169_by_year, r175 and r174; all of it is pairwise. What bears on membership:
#   Gains over GARCH-t, percent of its loss over the nine years, 2.5% / 1%, in the order own, tail by stock, pooled,
#     rule with a pooled quantile, rule with a tail by stock, trees. On g: 0, 0.23 / 0.33, -0.09 / 0.13, 1.69 /
#     2.30, 1.70 / 2.21, 2.07 / 2.44. On k: 0.99 / 1.37, 1.05 / 1.48, 0.79 / 1.33, 2.17 / 2.95, 2.19 / 2.86. On m:
#     8.42 / 13.36, 8.62 / 13.83, 8.23 / 13.56, 9.51 / 15.14, 9.63 / 15.11, 9.71 / 15.15. On L: 9.26 / 14.51, 9.46 /
#     14.97, 9.16 / 14.80, 10.05 / 15.85, 10.16 / 15.81, 10.08 / 15.71. The average on L: 10.22 at 2.5%, and 0.11
#     points ahead of the rule at 1%. On the shrunk clock (own, pooled, rule, trees): 9.13 / 14.73, 9.24 / 14.93,
#     10.33 / 16.15, 10.30 / 16.01. On the pooled clock: 8.92 / 14.61, 9.02 / 14.71, 10.32 / 16.13, 10.43 / 16.09.
#     These are sums over rows; the order of the candidates on daily means has not been computed.
#   Pairs on one scale, points of GARCH-t's loss with the statistic on daily means. The trees ahead of the rule with
#     one pooled quantile on g, m and L: 0.39 (1.1), 0.20 (0.8), 0.02 (0.1) at 2.5% and 0.14 (0.3), 0.01 (0.1),
#     -0.13 (-0.2) at 1%. Outside February to April 2020: 0.81, 0.51, 0.41 at 2.5% (statistics 11.7, 7.8, 5.7) and
#     0.79, 0.42, 0.40 at 1% (11.7, 6.4, 5.3); in those three months -0.42, -0.30, -0.39 and -0.66, -0.41, -0.53.
#     The rule ahead of one pooled quantile: 1.78 (4.2), 1.29 (3.8), 0.89 (4.0) at 2.5% and 2.18 (3.3), 1.58 (2.9),
#     1.05 (3.2) at 1%. The trees ahead of one pooled quantile: 2.17 (11.3), 1.49 (8.1), 0.92 (4.9) and 2.31 (8.2),
#     1.59 (5.8), 0.92 (4.0). The trees ahead of the scale's own quantile on L: 0.82 (3.04). One pooled quantile in
#     place of the own Student-t at 2.5%: -0.19 on m and -0.10 on L.
#   The average on L at 2.5%, statistic on daily sums: ahead of the rule by 0.17 (1.2) and of the trees by 0.15
#     (0.8) over all days; outside the crash ahead of the rule by 0.32 (10.3) and behind the trees by 0.09 (-2.1).
#     The standard error of the nine-year pair on L from daily sums is 0.34 points at 2.5% and 0.48 at 1%, and 0.07
#     outside the crash; its block interval is -0.75 to 0.49 over all days.
#   Section 90, which every reading here has to respect. The rule does not contain the trees (slope of the loss at
#     the rule's end -0.60 with a statistic of -2.3 over the nine years on L at 2.5%, and -14.8 outside the crash;
#     at 1% on L the statistic is -1.4 and the question is not decided). The crash deficit of the trees is four days
#     of March 2020. No cause of it is named. Equal loss is not containment. The difference between the trees and
#     the rule cannot yet be assigned to form or to target.
#   Section 91, 2.5%, statistic on daily sums. In the rule's form the shrunk clock is ahead of the per-stock clock
#     by 0.28 (5.3) over all days and 0.26 (8.0) outside the crash, and the pooled clock by 0.27 (3.3) and 0.25
#     (4.4); the two differ by 0.01 (0.4). With the trees on top the shrunk clock is ahead by 0.22 (2.3) and 0.34
#     (7.2) and the pooled clock by 0.35 (3.8) and 0.39 (4.9). With its own Student-t the pooled clock is behind the
#     per-stock clock by 0.34 (-2.4) and the shrunk clock by 0.13 (-1.0). The trees ahead of the rule: -0.04 (-0.1)
#     on the shrunk clock and 0.10 (0.3) on the pooled one over all days, 0.49 (7.3) and 0.55 (9.1) outside the
#     crash, -0.53 and -0.45 in it.
#   Earlier sets over another list (Section 77: the paper's table of designs with the model with a leverage term and
#     r140's stored trees, daily means only). Over all days the own quantile on L had p-values of 0.26 and 0.34
#     under the T-max statistic and 0.09 and 0.05 under the range statistic at 2.5% (0.36, 0.28, 0.07 and 0.04 at
#     1%); the model's own quantile had at most 0.006 and GARCH-t at most 0.003. On reaction days the own quantile
#     on L had the lowest loss of that list and a p-value of 1 in every variant. At 2.5% every forecast without the
#     date is breached on 22.3% to 22.8% of reaction days, and on L the own quantile on 2.57% of them, the rule on
#     3.21% and the trees on 3.36% (Section 89).
#   Not computed before this was written: a confidence set over any of these candidates, or any other statistic that
#     compares more than two of them at once.
#   The code test (R178_MAXN=40) was run when the script was written. It prints how many forecasts were rebuilt,
#     whether their arrays and the numbers of the result are finite, and whether the routine agrees with r145's; it
#     prints no loss, no gain, no p-value and no member of any set.
#   Beyond those, when the predictions below were written: the result file of r171 (the pair in 2025 and the joint
#   loss with expected shortfall), which I read and graded on the same day; it holds the ladder's figures for 2016
#   to 2024 again and no comparison of more than two forecasts at once. Of r172, which was running, and of r176,
#   r173, r170 and r177, which were waiting, I had seen no scored figure. Of this script's code test I had seen what
#   the lines above say it prints and nothing else, and I had not read the unrounded figures of r169 that were
#   looked up while the script was written.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN.
#   Written on 2027-01-01 before the full run. The reasoning, which can fail: a confidence set removes a forecast
#   when its loss difference from the others is large beside the noise of that difference, and not when it is large
#   in points. Two forecasts of one form on two clocks, or two forms on one clock, differ by little and very
#   steadily outside the crash (statistics of 5 to 9 pair by pair), while over all days four days of March 2020 make
#   most differences between a form of the trees and a form of the rule noisy. So I expect narrow sets outside the
#   crash and, over all days, sets that split the candidates by whether they use the five inputs.
#   P1 Set B, all days, 2.5%. Every one of the seven forms without the five inputs (own Student-t and one pooled
#       quantile on the three clocks, the tail by stock on L) is out of the 90% set in all four variants of the
#       range statistic and in at least six of the eight variants. The trees on the pooled clock, the rule on the
#       shrunk clock and the rule on the pooled clock are in the 90% set in all eight. The average on L is in at
#       least six of the eight. The rule with one pooled quantile on the per-stock clock is out in at least two of
#       the four variants of the range statistic (it is 0.28 points behind the same form on the shrunk clock with a
#       pairwise statistic of 5.3).
#   P2 Set B, all days, 1%. The trees and the rule on the shrunk and on the pooled clock (four forecasts) are in the
#       90% set in all eight variants. The own Student-t on each of the three clocks is out in at least six of the
#       eight. I do not call the others.
#   P3 Set B, outside February to April 2020, both levels. The trees on the shrunk clock and the trees on the pooled
#       clock are in the 90% set in all eight variants. Every form of the rule (on the three clocks, with either
#       tail), the average, and every form without the five inputs is out in all eight. The trees on the per-stock
#       clock are out in at least six of the eight (0.34 points behind the trees on the shrunk clock at 2.5%,
#       pairwise statistic 7.2). So the set is two forecasts, or three.
#   P4 The own Student-t forms and GARCH-t in Set A. Over all days and outside the crash, at both levels, every one
#       of the eleven forecasts on g and on k has a p-value under 0.05 in all eight variants, GARCH-t under 0.01.
#       The model's own quantile (scale m) has a p-value under 0.10 in all eight variants of both cells at both
#       levels. The own quantile on L is out of the 90% set in every variant outside the crash, and over all days in
#       all four variants of the range statistic; under the T-max statistic over all days I do not call it (in
#       Section 77 it had 0.26 to 0.36 on another list).
#   P5 Set A, outside the crash, both levels. The trees on L are in the 90% set in all eight variants, and the set
#       has at most three members.
#   P6 The two series and the two block lengths. In Set B the number of members of the 90% set is never smaller with
#       a mean block of 63 days than with one of 10 for the same statistic and series over all days, and the sets on
#       daily sums and on daily means differ by at most two members in any variant.
#   Not predicted: the sets of the crash alone, Set A on reaction days, the 75% sets, the order of elimination, and
#       every membership the items above say I do not call.
#
# How membership will be read.
#   Words. A candidate is "in" a cell's set if it is in the 90% set in at least seven of the eight variants, "out"
#     if it is out of it in at least seven, and "not settled" otherwise. The 75% sets, the crash alone and the order
#     of elimination carry no sentence. No threshold is used but the package's (a p-value above 0.10).
#   Periods. A sentence about a set names its cell, and the set over all days is never reported without the set
#     outside February to April 2020 beside it, nor the second without the first and without the sentence that its
#     window was chosen after the results were seen.
#   The forms without the five inputs (Set B: the own Student-t, one pooled quantile and the tail by stock, on every
#     clock). If all of them are out over all days at a level, the paper may say that at that level the nine years
#     tell every conventional forecast that makes no use of the five inputs from the best of the fifteen. If any is
#     in or not settled, it says which, and that the steps of the ladder from those forms to the rule rest on
#     pairwise statistics alone.
#   The trees and the rule outside the crash (Set B). If every form of the rule is out and the only members are
#     forms of the trees, the paper may say that outside those three months the forecasts left standing are trees,
#     on the pooled and shrunk clocks or on all three as the set has it. If a form of the rule is in, or not
#     settled, on any clock, the paper says that the trees' lead over the rule in ordinary times, which is detected
#     pair by pair (Sections 89 to 91), is not enough to remove the rule from a joint comparison of fifteen.
#   The clocks (Set B, over all days). If the rule and the trees on the per-stock clock are out while those on the
#     shrunk or the pooled clock are in, that agrees with the move of Section 91 and adds nothing to it about which
#     of the two clocks; if they are in, the paper says that the joint comparison does not separate the clocks.
#   Set A. If any forecast on g or k is in or not settled in any cell other than the crash, the paper says so at
#     once, since it has said that no forecast without the date is near those with it. Whatever the sets, they are
#     reported as a description of joint uncertainty over a list chosen after the pairwise results (item 3 above),
#     and no p-value is called a test.
#
# Quantities to predict, with their keys in the result file. A set is at
#     "level 2.5%" or "level 1%" / "Set A" or "Set B" / the cell / "daily means" or "daily sums" / "block 10" or
#     "block 63" / "T-max" or "range",
#   where the cell is "all days", "outside February to April 2020", "February to April 2020 (description only)" or,
#   in Set A, "reaction days". Under it: "in the 90% set", "in the 75% set", "p-values" (by candidate) and "order of
#   elimination, first out first; the last named was never eliminated". Beside the eight variants each cell has one
#   table, "every forecast in the eight variants (...)", which gives for each candidate its eight p-values and the
#   number of variants in which it is in the 90% set and in the 75% set, and one table of description, "each
#   forecast against GARCH-t on the cell's rows: ...". The candidates carry the names of the source files: on a
#   scale of r169 "<scale>", "<scale>, extreme-value tail by stock", "<scale>, one pooled quantile", "<scale>, the
#   rule and one pooled quantile", "<scale>, the rule and an extreme-value tail by stock" and "trees on ...", with
#   <scale> one of "GARCH-t", "the model", "the model with a leverage term" and "GJR with a skewed t, no date"; "the
#   equal-weight average of the trees and the rule with one pooled quantile, on the scale of the model with a
#   leverage term"; and on r174's clocks "(b) the shrunk clock, <form>" and "(a) the pooled clock, <form>" with
#   <form> one of "own Student-t", "one pooled quantile", "the rule and one pooled quantile" and "the trees".
#   Q1 the 90% set on L: Set B, "all days" and "outside February to April 2020", both levels, "in the 90% set" in
#       each of the eight variants, or the count in the table of the eight variants.
#   Q2 the own Student-t forms and GARCH-t: their "p-values" in Set A ("GARCH-t", "the model", "the model with a
#       leverage term", "GJR with a skewed t, no date") and in Set B ("the model with a leverage term", "(b) the
#       shrunk clock, own Student-t", "(a) the pooled clock, own Student-t"), same cells.
#   Q3 description, no prediction asked: Set A on "reaction days"; every set in the crash alone; the 75% sets; the
#       order of elimination.
#
# Code test: R178_MAXN=40 R178_WORKERS=2 restricts every stored array to the first 40 stocks and runs every step
# with 500 bootstrap draws. The pooled quantiles of r169's scales are then those of 40 stocks, and the checks
# against the result files, which hold numbers of 1,830 stocks, are computed and not enforced. It writes its rows
# and its result to a temporary folder that is removed. R178_MAXN below 0 or above 300 is refused, and a run without
# R178_MAXN is refused while a line of this header still holds the words that mark what the author has to write.
# Usage: python tools/r178_a_confidence_set_over_the_ladder.py
#        (needs r116rows, r127rows_wide, r169rows and r174rows under data/panels/crsp_universe/ and the result files
#        of r169, r175 and r174. R178_WORKERS sets the worker processes, default 14. A full run writes
#        data/panels/crsp_universe/r178rows.npz and results/paper/diagnostics/r178/universe.json; it is estimated at
#        three to six minutes on 14 workers, most of it the tails by stock and the sets, and at a peak of about 3 GB
#        over all its processes)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import json, math, time, tempfile, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M          # pin and tq: the quantile loss and the Student-t quantile of a standardised return
import r125_garch_evt as E5                # gpd: the extreme-value tail that r169 fits stock by stock
import r150_stronger_benchmark as G5       # sk_ppf: the skewed-t quantile of the GJR scale
import r145_model_confidence_set as V5     # V5.MCS, the estimator r145 calls, and V5.sets, r145's routine, against which the routine below is checked
ROOT = M.ROOT; DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); OUTD = os.path.join(DIAG, "r178"); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); MAXTEST = 300   # R178_MAXN is the number of stocks of a code test; above MAXTEST the script refuses to run
_m = os.environ.get("R178_MAXN", "0").strip(); MAXN = int(_m) if _m.isdigit() else -1; NW = int(os.environ.get("R178_WORKERS", "14")); NB = 500 if MAXN else 5000; BLOCKS = (10, 63); STAT = (("max", "T-max"), ("R", "range")); SIZE = ((0.10, "in the 90% set"), (0.25, "in the 75% set"))
MARK = "PLACEHOLDER FOR THE " + "AUTHOR"; CR0, CR1 = np.datetime64("2020-02-01"), np.datetime64("2020-04-30"); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
NM = {"g": "GARCH-t", "m": "the model", "L": "the model with a leverage term", "k": "GJR with a skewed t, no date"}; TN = {"g": "trees on GARCH-t's scale", "m": "trees on the model's scale", "L": "trees on the scale of the model with a leverage term"}   # r169's names, so that its result file is read by them
EV, PQ, RP, RE = ", extreme-value tail by stock", ", one pooled quantile", ", the rule and one pooled quantile", ", the rule and an extreme-value tail by stock"; AVG = "the equal-weight average of the trees and the rule with one pooled quantile, on the scale of the model with a leverage term"
CLK = {"shrunk": "(b) the shrunk clock", "pooled": "(a) the pooled clock"}; FORM = ("own Student-t", "one pooled quantile", "the rule and one pooled quantile", "the trees")   # r174's names
ladder = lambda lab: [NM[lab], NM[lab] + EV, NM[lab] + PQ, NM[lab] + RP, NM[lab] + RE] + ([TN[lab]] if lab in TN else [])
SETA = [k for lab in NM for k in ladder(lab)]; SETB = ladder("L") + [AVG] + ["%s, %s" % (CLK[c], f) for c in CLK for f in FORM]; A_, B_ = "Set A", "Set B"
ALLD, OUTC, CRC, REAC = "all days", "outside February to April 2020", "February to April 2020 (description only)", "reaction days"; AGG = ("daily means", "daily sums"); ORD = "order of elimination, first out first; the last named was never eliminated"
EIGHT = "every forecast in the eight variants (daily means, then daily sums; within each, block 10, then 63; within each, T-max, then range): its eight p-values; in how many of the eight it is in the 90% set; in the 75% set"
def marks():   # the numbers of the header lines that still hold the words which mark what the author has to write; a full run does not start while there is one
    with open(os.path.abspath(__file__)) as fh: return [i + 1 for i, l in enumerate(fh) if l.startswith("#") and MARK in l]
def tqi(a, nu):   # the Student-t quantile by row, evaluated once for each distinct value of the degrees of freedom and indexed (the numbers of a row-by-row evaluation)
    u, inv = np.unique(nu, return_inverse=True); return M.tq(a, u)[inv]
def nw(s):   # a daily series' mean over its standard error, Bartlett weights on ten lags (r124's convention, to two decimals); None for fewer than 12 days
    if len(s) < 12: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
def walk(o, path=()):   # every leaf of the result that is a number or null, with its path
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, path + (str(k),))
    elif isinstance(o, (list, tuple)):
        for v in o: yield from walk(v, path)
    elif o is None or (isinstance(o, (int, float, np.integer, np.floating)) and not isinstance(o, bool)): yield path, o
def same(a, b): a, b = np.asarray(a), np.asarray(b); return a.shape == b.shape and a.tobytes() == b.tobytes()   # bit for bit
def zrow(y, mu, sc): return ((y - mu) / np.maximum(sc, 1e-6)).astype(np.float32).astype(float)   # the standardised return as r169 holds it: computed in double precision, kept in single
def tail(job): key, z = job; return key, E5.gpd(z)   # r169's job: one stock's extreme-value tail from its standardised returns before 2016
def est(y, te, cut, mu, sc, f, pool):   # everything this script estimates on one scale. Only rows before 2016 are read (pre): the two pooled quantiles at each level, and each stock's tail, plain and after the rule
    pre = ~te; z = zrow(y, mu, sc); e = np.exp(f); ok = pre & (f != 0.0) & np.isfinite(z); o = {"rows": np.array([int(ok.sum())]), "pooled": np.array([[np.quantile(z[ok], a), np.quantile((z / e)[ok], a)] for a in AL])}   # r169 sets x'b to zero where an input is missing and leaves those rows out of its pooled fits
    for kind, x in enumerate((z, z / e)): res = dict(pool.map(tail, [(i, x[s:t][pre[s:t]]) for i, (s, t) in enumerate(zip(cut[:-1], cut[1:]))], chunksize=16)); o["tail%d" % kind] = np.array([res[i] for i in range(len(cut) - 1)])
    return o
def mcs(job):   # one confidence set: r145's estimator with r145's arguments (stationary bootstrap, seed 0). X: days by forecasts. A forecast is in the set of level 1 - s if its p-value is above s
    key, X, names, b, meth = job
    with warnings.catch_warnings(record=True) as wn:
        warnings.simplefilter("always"); mc = V5.MCS(pd.DataFrame(X, columns=names), size=0.10, reps=NB, block_size=b, method=meth, bootstrap="stationary", seed=0); mc.compute(); pv = mc.pvalues["Pvalue"]
    return key, dict({ORD: [str(k) for k in pv.index], "p-values": {k: R(pv[k], 4) for k in names}, "warnings raised by the routine": len(wn)}, **{lab: [k for k in names if pv[k] > s] for s, lab in SIZE})
if __name__ == "__main__":
    if not 0 <= MAXN <= MAXTEST: sys.exit("r178 stops: R178_MAXN=%s. A code test takes 1 to %d stocks (R178_MAXN=40 R178_WORKERS=2); a full run is started with R178_MAXN unset. Nothing was computed." % (os.environ.get("R178_MAXN"), MAXTEST))
    PL = marks()
    if not MAXN and PL: sys.exit("r178 stops: the header of this script still holds %d lines marked '%s' (lines %s). The author completes them (what was known, the predictions, how membership will be read) and commits them before a full run; R178_MAXN=40 R178_WORKERS=2 runs the code test. Nothing was computed." % (len(PL), MARK, ", ".join(str(i) for i in PL)))
    need = [os.path.join(UD, f) for f in ("r116rows.npz", "r127rows_wide.npz", "r169rows.npz", "r174rows.npz")] + [os.path.join(DIAG, r, "universe.json") for r in ("r169", "r175", "r174")]; miss = [os.path.relpath(f, ROOT) for f in need if not os.path.exists(f)]
    if miss: sys.exit("r178 stops: missing %s. The stored rows and result files are written by r116, r127, r169, r175 and r174 and are not rebuilt here." % ", ".join(miss))
    Z = np.load(need[0], allow_pickle=True); W = np.load(need[1]); S9 = np.load(need[2]); K4 = np.load(need[3]); REF9, REF5, REF4 = (json.load(open(f)) for f in need[4:])
    if str(K4["shrunk_is"][0]) != "shrunk": sys.exit("r178 stops: r174's stored rows say that its shrunk clock is not a clock of its own (it is '%s'), so two candidates of Set B would be one forecast. Nothing was computed." % K4["shrunk_is"][0])
    nid = Z["nid"].astype(np.int64); te = Z["te"]; keep = (nid < MAXN) if MAXN else np.ones(len(nid), bool); kt = keep[te]; F = lambda A, k: A[k][keep].astype(float)   # the trees' quantiles are stored on scored rows only (kt)
    nid, te, dd, typ = nid[keep], te[keep], Z["d"][keep], Z["typ"][keep]; y = F(Z, "y"); n = len(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, n]; N = len(cut) - 1; day = dd.astype("datetime64[D]")
    assert np.array_equal(te, day > np.datetime64("2015-12-31")), "the scored rows are not the days after 2015"; assert ((np.diff(dd) > 0) | (np.diff(nid) != 0)).all() and int(nid.max()) + 1 == N, "rows are not ordered by stock and date"
    def rows(lab):   # one scale as stored, in double precision: mean, scale, degrees of freedom, the rule's x'b, and the skewness on the GJR scale
        if lab == "g": o = [F(Z, "mu"), F(Z, "sig"), F(Z, "nu")]
        elif lab == "m": o = [F(W, "mu"), np.sqrt(F(W, "v")), F(W, "nu")]
        elif lab in CLK: o = [F(K4, "mu_" + lab), np.sqrt(F(K4, "v_" + lab)), F(K4, "nu_" + lab)]
        else: o = [F(S9, "mu" + lab.upper()), np.sqrt(F(S9, "v" + lab.upper())), F(S9, "nu" + lab.upper())]
        return o + [F(K4 if lab in CLK else S9, "rule_" + lab), F(S9, "lamK") if lab == "k" else None]
    lg("stored rows opened: %d stocks, %d stock-days, %d scored; %d worker processes, %d bootstrap draws" % (N, n, int(te.sum()), NW, NB))
    # 1. What is estimated, from rows before 2016 alone, and the experiment on the first 40 stocks: the scored returns are changed and every estimated number must stay bit for bit
    #    what it was; the returns before 2016 are changed and the pooled quantiles and the tails must move, so that the comparison is known to be able to fail
    n4 = min(40, N); r4 = int(cut[n4]); t4, c4 = te[:r4], cut[:n4 + 1]; ya = y[:r4].copy(); ya[t4] = 0.01 - 2.5 * ya[t4][::-1]; yb = y[:r4].copy(); yb[~t4] = 0.01 - 2.5 * yb[~t4][::-1]; EST = {}; SCT = {}; X = {"as stored": {}, "scored returns changed": {}, "returns before 2016 changed": {}}
    with Pool(NW) as pool:
        for lab in NM:
            mu, sc, nu, f, lam = rows(lab); e = est(y, te, cut, mu, sc, f, pool); EST.update({"%s_%s" % (k, lab): v for k, v in e.items()})
            for tag, yx in (("as stored", y[:r4]), ("scored returns changed", ya), ("returns before 2016 changed", yb)): X[tag][lab] = e if (tag == "as stored" and r4 == n) else est(yx, t4, c4, mu[:r4], sc[:r4], f[:r4], pool)
            SCT[lab] = tuple(None if x is None else x[te] for x in (mu, sc, nu, f, lam)); del mu, sc, nu, f, lam
    KE = [(lab, k) for lab in NM for k in X["as stored"][lab]]; idn = [same(X["as stored"][lab][k], X["scored returns changed"][lab][k]) for lab, k in KE]; mov = [not same(X["as stored"][lab][k], X["returns before 2016 changed"][lab][k]) for lab, k in KE if k != "rows"]
    EXP = {"stocks": n4, "scored stock-days whose return was changed": int(t4.sum()), "stock-days before 2016 whose return was changed in the second arm": int((~t4).sum()), "arrays compared (on each of four scales: the number of rows of the pooled fits, the pooled quantiles, the tails by stock plain and after the rule)": len(KE), "numbers compared": int(sum(X["as stored"][lab][k].size for lab, k in KE)),
           "arrays bit for bit the same when the scored returns are changed": int(sum(idn)), "arrays of pooled quantiles and tails that change when the returns before 2016 are changed": int(sum(mov)), "of": len(mov)}
    assert all(idn) and all(mov), "the experiment failed: a number estimated here changes with the scored returns, or does not change with the returns before 2016. Nothing was scored. %s" % json.dumps(EXP)
    # 2. What was estimated is stored before any loss is computed, and read back: every forecast below is arithmetic on stored rows
    TMP = tempfile.TemporaryDirectory() if MAXN else None; ROWS = os.path.join(TMP.name if MAXN else UD, "r178rows.npz"); np.savez_compressed(ROWS, experiment=np.array(json.dumps(EXP)), set_a=np.array(SETA), set_b=np.array(SETB), **EST); nest = len(EST); del EST, X, ya, yb   # licensed returns are behind the rows: they stay in data/
    E = np.load(ROWS); lg("the pooled quantiles and the tails by stock on %d scales stored in %s before scoring (%d arrays), and read back; the experiment on %d stocks passed" % (len(NM), "a temporary folder" if MAXN else os.path.relpath(ROWS, ROOT), nest, n4))
    # 3. The forecasts on the scored rows and their losses, summed by day and kind of day
    yt, ddt, nidt, typt = y[te], dd[te], nid[te], typ[te]; days = np.unique(ddt); nd = len(days); key = np.searchsorted(days, ddt) * 3 + typt; CNT = np.bincount(key, minlength=nd * 3).reshape(nd, 3).astype(float); cnt = CNT.sum(1); dcr = (days.astype("datetime64[D]") >= CR0) & (days.astype("datetime64[D]") <= CR1)
    assert set(np.unique(typt).tolist()) <= {0, 1, 2} and (cnt > 0).all() and dcr.any() and len(kt) == len(S9["q_L_0"]) and int(kt.sum()) == len(yt) and tuple(E5.AL) == AL
    DS = {}; okq = []
    def put(name, li, q): okq.append(bool(np.isfinite(q).all())); DS[(name, li)] = np.bincount(key, weights=M.pin(yt, q, AL[li]), minlength=nd * 3).reshape(nd, 3)   # a forecast's loss by day and kind of day (reaction day, day after, ordinary day)
    for lab in NM:
        mu, sc, nu, f, lam = SCT.pop(lab); e = np.exp(f); n0 = NM[lab]; P = E["pooled_" + lab]; T0, T1 = (E["tail%d_%s" % (j, lab)][:, [4, 6]][nidt] for j in (0, 1))
        for li, a in enumerate(AL):
            put(n0, li, mu + sc * (G5.sk_ppf(a, nu, lam) if lab == "k" else tqi(a, nu))); put(n0 + EV, li, mu + sc * T0[:, li]); put(n0 + PQ, li, mu + sc * P[li, 0]); QR = mu + sc * e * P[li, 1]; put(n0 + RP, li, QR); put(n0 + RE, li, mu + sc * e * T1[:, li])
            if lab in TN: qT = S9["q_%s_%d" % (lab, li)][kt].astype(float); put(TN[lab], li, qT)
            if lab == "L": put(AVG, li, 0.5 * qT + 0.5 * QR)
    for c in CLK:   # r174's two clocks: the pooled quantiles are read from its stored rows
        mu, sc, nu, f = (x[te] for x in rows(c)[:4]); e = np.exp(f); P = K4["pooled_quantiles_" + c]; n0 = CLK[c] + ", "
        for li, a in enumerate(AL): put(n0 + FORM[0], li, mu + sc * tqi(a, nu)); put(n0 + FORM[1], li, mu + sc * P[li, 0]); put(n0 + FORM[2], li, mu + sc * e * P[li, 1]); put(n0 + FORM[3], li, K4["q_%s_%d" % (c, li)][kt].astype(float))
    del mu, sc, nu, f, e, T0, T1, QR, qT; NAMES = sorted({k for k, _ in DS}, key=(SETA + SETB).index); assert set(NAMES) == set(SETA) | set(SETB) and len(DS) == 2 * len(NAMES); TOT = [float(DS[(NM["g"], li)].sum()) for li in (0, 1)]
    lg("%d forecasts rebuilt at two levels and their losses summed by day (%d scored days, %d of them in the crash)" % (len(NAMES), nd, int(dcr.sum())))
    # 4. Each rebuilt forecast against the source result file, to the printed digit. Recorded now; enforced, on a full run, after the result file is written
    CHECKS = []
    def chk(what, got, want, tol=0.0, binding=True): CHECKS.append({"check": what, "found": None if got is None else float(got), "in the source result file": float(want), "tolerance": tol, "binding": bool(binding and not MAXN), "passes": bool(got is not None and np.isfinite(got) and abs(got - want) <= tol + 1e-9)})
    ahead = lambda k1, k2, li: DS[(k2, li)].sum(1) - DS[(k1, li)].sum(1)   # k1 ahead of k2, by day: positive means that k1, the first named, has the lower loss
    def three(d, li): one = lambda m: [R(100 * d[m].sum() / TOT[li]), nw(d[m] / cnt[m]), nw(np.where(m, d, 0.0))]; return {"all days": one(np.ones(nd, bool)), "the crash": one(dcr), "outside the crash": one(~dcr)}   # points of GARCH-t's loss over all scored days, statistic on daily means over the cell's days, statistic on daily sums over all scored days
    def three_chk(what, mine, theirs, cells, tol):   # points to the printed digit (binding); the two statistics are recorded, with the tolerance the earlier scripts gave a statistic rebuilt from rows stored in single precision
        for c, c2 in cells:
            chk("%s, %s, points" % (what, c), mine[c][0], theirs[c2][0])
            for j, s in ((1, "statistic on daily means"), (2, "statistic on daily sums")): chk("%s, %s, %s (recorded)" % (what, c, s), mine[c][j], theirs[c2][j], tol, False)
    C5 = (("all days", "all days"), ("the crash", "the crash"), ("outside the crash", "outside the crash")); C4 = (("all days", "all days"), ("the crash", "the crash"), ("outside the crash", "all other days"))
    for lab in NM: chk("r169's result file: stock-days before 2016 in the pooled fits on the scale of %s" % NM[lab], int(E["rows_" + lab][0]), REF9["stock-days before 2016 in the pooled fits"][NM[lab]])
    for li, a in enumerate(AL):
        lv = "level %g%%" % (100 * a); g9 = REF9[lv]["gain over GARCH-t, pct of its loss (Diebold-Mariano)"]; p9 = REF9[lv]["pooled quantiles of z before 2016: plain, after the rule"]; g4 = REF4[lv][[k for k in REF4[lv] if k.startswith("gain over GARCH-t")][0]]; a5 = REF5[lv][NM["L"]]["A. combination"]
        for lab in NM:
            for j, s in enumerate(("plain", "after the rule")): chk("%s, r169's result file: the pooled quantile on the scale of %s, %s" % (lv, NM[lab], s), R(E["pooled_" + lab][li, j], 4), p9[NM[lab]][j])
        for k in SETA[1:]: chk("%s, r169's result file: gain over GARCH-t of %s, pct of its loss" % (lv, k), R(100 * (1 - DS[(k, li)].sum() / TOT[li]), 2), g9[k][0]); chk("%s, r169's result file: the same, statistic on daily means (recorded)" % lv, nw(ahead(k, NM["g"], li) / cnt), g9[k][1], 0.021, False)
        for lab in TN: three_chk("%s, r175's result file: the trees ahead of the rule with one pooled quantile on the scale of %s" % (lv, NM[lab]), three(ahead(TN[lab], NM[lab] + RP, li), li), REF5[lv][NM[lab]]["the pair (trees less the rule): points, statistic on daily means, statistic on daily sums"], C5, 0.031)
        for s, k2 in (("equal weight ahead of R", NM["L"] + RP), ("equal weight ahead of T", TN["L"])): three_chk("%s, r175's result file: the equal-weight average ahead of %s" % (lv, k2), three(ahead(AVG, k2, li), li), a5[s], C5, 0.031)
        for k in SETB[7:]: three_chk("%s, r174's result file: %s ahead of GARCH-t" % (lv, k), three(ahead(k, NM["g"], li), li), g4[k], C4, 0.021)
    # 5. The confidence sets. A cell's two series: daily means over the cell's rows, on the days that have such a row; daily sums of the cell's rows over all scored days, a day with none counting as zero
    ALLM = np.ones(nd, bool); CELL = ((ALLD, ALLM, None), (OUTC, ~dcr, None), (CRC, dcr, None), (REAC, ALLM, 0)); SETS = ((A_, SETA, CELL), (B_, SETB, CELL[:3]))
    def series(names, li, m, col): num = np.column_stack([DS[(k, li)].sum(1) if col is None else DS[(k, li)][:, col] for k in names]); den = cnt if col is None else CNT[:, col]; g = m & (den > 0); return num[g] / den[g, None], num * m[:, None]
    SER = {(li, s, c): series(names, li, m, col) for li in (0, 1) for s, names, cells in SETS for c, m, col in cells}; jobs = [((li, s, c, AGG[j], b, lab), SER[(li, s, c)][j], names, b, meth) for li in (0, 1) for s, names, cells in SETS for c, _, _ in cells for j in (0, 1) for b in BLOCKS for meth, lab in STAT]
    with Pool(max(1, min(NW, len(jobs)))) as pool: RES = dict(pool.map(mcs, jobs, chunksize=1))
    nwarn = int(sum(r["warnings raised by the routine"] for r in RES.values())); lg("%d confidence sets computed (%d bootstrap draws each)" % (len(RES), NB))
    # the routine above against r145's own, on one cell (Set A, 2.5%, all days, daily means): the same order of elimination, the same 90% set, and p-values equal to r145's third decimal
    V5.REPS, V5.TEST = NB, False; X0 = SER[(0, A_, ALLD)][0]; ref = V5.sets({k: X0[:, j] for j, k in enumerate(SETA)}, np.arange(len(X0)), ((ALLD, np.ones(len(X0), bool)),))[ALLD]; ident = True
    for b in BLOCKS:
        for _, lab in STAT: r5 = ref["the table's forecasts; block %d; %s" % (b, lab)]; mine = RES[(0, A_, ALLD, AGG[0], b, lab)]; ident = ident and list(r5["p-values"]) == mine[ORD] and sorted(r5["in the 90% set"]) == sorted(mine[SIZE[0][1]]) and all(abs(r5["p-values"][k] - mine["p-values"][k]) <= 0.00051 for k in SETA)
    OUT = {"universe": "the 1,830 stocks and rows of r116; every forecast estimated on days before 2016 and scored on 2016-2024; nothing is fitted here but the extreme-value tails by stock, again, by r169's routine", "predictions_written_before_run": "see the script header", "stocks": N, "stock-days scored": int(len(yt)), "scored days": int(nd), "days of February to April 2020": int(dcr.sum()), "dates with at least one reaction day": int((CNT[:, 0] > 0).sum()),
           "candidates": {A_: SETA, B_: SETB}, "loss": "quantile loss at 2.5% and 1%", "bootstrap": "stationary bootstrap of days, mean block length 10 and 63 trading days, %d draws, seed 0 for every set" % NB,
           "how a set is read": "A forecast is in the 90% set if its p-value is above 0.10 and in the 75% set if it is above 0.25. The p-value of a forecast is the largest p-value of the equal-loss test at any step up to the one that removed it; the forecast never removed has 1. Membership is not equality of loss: see the script header.",
           "the two series of a cell": "daily means: the cross-sectional mean loss over the cell's rows, each day that has such a row counting once. daily sums: the sum of the losses of the cell's rows on each of the scored days, a day with no such row counting as zero (the convention of r175's addendum).",
           "estimated here, from stock-days before 2016": {"stock-days in the pooled fits": {NM[l]: int(E["rows_" + l][0]) for l in NM}, "pooled quantiles of z, 2.5% then 1%: plain, after the rule": {NM[l]: [[R(x, 4) for x in r] for r in E["pooled_" + l]] for l in NM}, "median over stocks of the tail index: plain, after the rule": {NM[l]: [R(np.median(E["tail0_" + l][:, 0])), R(np.median(E["tail1_" + l][:, 0]))] for l in NM}},
           "the experiment: no scored return enters an estimate": EXP, "the routine against r145's own on one cell (order of elimination, 90% set, p-values to the third decimal)": bool(ident), "warnings raised by the confidence-set routine, all sets": nwarn,
           "checks against the source result files": {"every binding check passes": all(c["passes"] for c in CHECKS if c["binding"]), "binding checks (a full run only)": sum(c["binding"] for c in CHECKS), "checks": len(CHECKS), "list": CHECKS}}
    for li, a in enumerate(AL):
        o = {}
        for s, names, cells in SETS:
            oc = {}
            for c, m, col in cells:
                Xm, Xs = SER[(li, s, c)]; Gm, Gs = series([NM["g"]], li, m, col)
                e = {"days in the series of daily means (the days that hold a row of the cell); days in the series of daily sums (all scored days)": [int(len(Xm)), int(len(Xs))],
                     "each forecast against GARCH-t on the cell's rows: points of GARCH-t's loss over all scored days (from sums); pct by which its mean of daily means is below GARCH-t's": {k: [R(100 * (Gs[:, 0].sum() - Xs[:, j].sum()) / TOT[li]), R(100 * (1 - Xm[:, j].mean() / Gm[:, 0].mean()), 2)] for j, k in enumerate(names)}}
                for ag in AGG: e[ag] = {"block %d" % b: {lab: {k: v for k, v in RES[(li, s, c, ag, b, lab)].items() if not k.startswith("warnings")} for _, lab in STAT} for b in BLOCKS}
                var = [e[ag]["block %d" % b][lab] for ag in AGG for b in BLOCKS for _, lab in STAT]; e[EIGHT] = {k: [[v["p-values"][k] for v in var], sum(k in v[SIZE[0][1]] for v in var), sum(k in v[SIZE[1][1]] for v in var)] for k in names}; oc[c] = e
            o[s] = oc
        OUT["level %g%%" % (100 * a)] = o
    OUT["seconds"] = R(time.time() - t0, 0); lv = list(walk(OUT)); nnum = sum(v is not None for _, v in lv); bad = [" | ".join(p) for p, v in lv if v is not None and not math.isfinite(v)]; failed = [c["check"] for c in CHECKS if c["binding"] and not c["passes"]]; txt = json.dumps(OUT, indent=1)
    DEST = TMP.name if MAXN else OUTD; os.makedirs(DEST, exist_ok=True)
    with open(os.path.join(DEST, "universe.json"), "w") as fh: fh.write(txt)   # the result is written first; the assertions are the last lines
    if MAXN: lg("code test on %d stocks: %d forecasts rebuilt at two levels, every one of the %d arrays finite %s; %d confidence sets; the result holds %d numbers, every one finite %s; the routine agrees with r145's own on one cell %s; rows and result were written to a temporary folder and are gone; nothing scored is printed" % (N, len(NAMES), len(okq), all(okq), len(RES), nnum, not bad, ident)); TMP.cleanup()
    else: lg("wrote results/paper/diagnostics/r178/universe.json (%d numbers, every one finite %s; %d forecasts, every array finite %s; %d binding checks against the result files of r169, r175 and r174, failed: %s; warnings of the routine: %d)" % (nnum, not bad, len(NAMES), all(okq), sum(c["binding"] for c in CHECKS), failed, nwarn))
    assert ident, "the routine of this script does not return what r145's routine returns on the same losses (the result file was written)"
    assert not failed, "a rebuilt forecast does not reproduce its source result file to the printed digit (the result file was written, with every check in it): %s" % failed
    assert all(okq), "a rebuilt forecast is not finite (the result file was written)"
    assert not bad, "numbers that are not finite: %s" % bad[:20]
