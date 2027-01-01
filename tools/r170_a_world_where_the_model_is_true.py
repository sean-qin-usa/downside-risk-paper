# r170: the comparisons of r140 and r169 again in two simulated worlds whose truth is known: one in which the
# conventional model is true, and one in which a known departure from it has been planted.
#
# What is asked, and why it bears on the paper's question. The paper asks what a machine-learning model has
# learned when it improves a tail forecast, and how much of its lead is left once a conventional model has the
# same information and its known faults repaired. On the real returns r169 measured that lead rung by rung. When
# pooled boosted trees are ahead of a conventional forecast, three things can stand behind the lead: information
# that the conventional forecast does not use (here, the date of the earnings report); a functional form that the
# conventional model does not have (its misspecification); and estimation (every estimated forecast falls short
# of the truth by its own sampling error, and a pooled learner stacked on a model that is fitted stock by stock
# can take some of that back). The real data cannot separate the second from the third, because there the truth
# is not known. In a simulated world whose truth is the conventional model, the estimated model's own quantile
# has the true form, so that whatever the trees gain on it is not a repair of that form, and the loss of every
# forecast against the true quantile is measured and not assumed. A comparison that finds no lead is informative
# only if it would have found one, and the second world, in which a departure of known kind and size is planted,
# is there to measure that.
#
# What is compared, with both sides named, and what each comparison is about.
#  (1) The trees without the date against GARCH-t. Both are estimated on the same past returns and neither has
#      the date, so the two sides hold the same information and this is not a comparison about information. It is
#      a comparison of forms: pooled trees on five summaries of past returns against a recursion that is fitted
#      stock by stock and has no leverage term and no way of meeting an announcement day. Its simulated figure is
#      what such trees gain over such a benchmark in a world that holds nothing beyond the conventional model.
#  (2) The trees with three calendar inputs against the same trees without them, both on GARCH-t's scale. This is
#      the only comparison in this script in which one side holds information that the other lacks. The
#      difference between its real and its simulated figure carries two known biases of opposite sign and unknown
#      size (point (c) below), and the rows of the real forecast with calendar inputs were not stored by r140, so
#      that the real figure has no standard error from daily sums. It is reported and described, and this design
#      puts no threshold on it.
#  (3) The pair: the trees stacked on the scale of the estimated model with a leverage term against r169's rule with
#      one pooled quantile on that scale. Both sides see the same five inputs on the same scale, are estimated on
#      the same rows and pool the tail across stocks, in the real data and in the simulated worlds alike. Nothing is
#      held back from either side, so the pair does not measure information. The two sides differ in form (a
#      log-linear multiplier with one quantile against trees whose quantile may bend and change shape with the
#      inputs) and in target (the rule is fitted by least squares to the mean of log|z|, the trees to the quantile
#      loss at the level itself). This script does not separate form from target: both differences are present in
#      the simulated worlds and in the real data alike. In the world where the model is true the pair's figure has
#      two parts. One is the repair of estimation noise in the scale, which either side can do. The other is present
#      even on the true scale, where no estimation noise in the scale exists to be repaired, because there the rule
#      with one pooled quantile is itself not the true form: it has one tail quantile where the truth has one per
#      stock (the standardised quantile varies across stocks with a standard deviation of about 2% of itself), and
#      its regression of log|z| reads differences between stocks in the tail as differences in scale (at unit
#      variance E log|z| is -1.00 at a nu of 3 and -0.70 at 10), which is a matter of target. The same pair on the
#      true scale is therefore printed beside (3). The real figure less the simulated one holds whatever the real
#      returns have beyond the model that trees fitted to the quantile loss recover and a log-linear rule fitted to
#      log|z| does not, through form or through target (a tail whose shape varies with the inputs is a matter of
#      target and not of the scale's form), together with the differences between the two worlds that are listed
#      under what the simulated world leaves out, among them how much estimation noise there is to repair. It does
#      not measure information, it does not say whether a difference is one of form or of target, and it does not
#      show that no conventional form could do what the trees do.
#  (4) The power of (3). The pair of (3) in the planted world less the same pair in the world where the model is
#      true, for the same seed and therefore the same draws, by kind of day and by period, with both statistics, its
#      standard error from daily sums and a bootstrap interval. This is the effect of the planted departure on the
#      very comparison whose power is in question. It also holds what the planted world's higher typical variance
#      does to the pair, which the design cannot separate from the kink (see the planted world below). One part of
#      that can be taken out. The loss is larger where the variance is larger, and a stock whose variance wanders
#      high in one world need not do so in the other, so the planted world also moves the pooled loss between
#      stocks. (4) is therefore printed a second time with every stock's weight held at its weight in the world
#      where the model is true: the loss rows of each stock in the planted world are multiplied by the true
#      quantile's loss of that stock over the scored days in the world where the model is true over the same in the
#      planted world, and both worlds are stated in points of GARCH-t's loss in the world where the model is true.
#      The true quantile's loss is the normaliser because it is proportional to the stock's level of risk and holds
#      no forecaster's skill. For the truth and for every forecast fitted stock by stock, multiplying a stock's rows
#      by a constant corresponds, up to the stock's mean return, to the planted world with that stock's omega and
#      start variance rescaled; the pooled rule and trees would also change through their first input, the level of
#      the log scale, and they are not fitted again. The first version less the second is printed with the same
#      statistics: it is what the move of weight between stocks does to (4), together with the change of denominator
#      from each world's own GARCH-t loss to the first world's. No constant per stock makes the path of the variance
#      within a stock alike in the two worlds, and the second version still holds what that does. In the row without
#      the 1% of stocks both versions leave out every stock that is among the 1% of either world, the same stocks in
#      both worlds. What (4) is not: in (3) the simulated side is drawn from the model as fitted to the real
#      returns, which hold the departure if there is one; in (4) the side without the departure is the world before
#      it, with the same numbers, and not a world drawn from the model as it would be estimated on the planted
#      returns, whose persistence and leverage term would move as its level does. (4) therefore equals what real
#      minus simulated in (3) would show for the same departure only if the pair in a world where the model is true
#      depends little on which numbers that world has, and the seeds cannot say, because they share one set of
#      numbers. The exact counterpart, a third world simulated from the model as estimated on the planted returns,
#      was not built. Beside (4) are printed the real standard error of the pair on the same rows and the standard
#      error of "real minus simulated" in (3), because a departure of this kind and size is visible in (3) only if
#      its effect on the pair is large against them. What the trees and the rule each take back of the planted cost,
#      measured against the estimated model's own Student-t quantile, is printed as description and not as the
#      measure of power: a pooled tail must lose to the stock's own true tail, so those shares carry the cost of
#      pooling the tail and each side's own cost of estimation, and they can be small or negative for a form that
#      repairs the departure well. They are given both as shares of the cost in the planted world, which includes
#      the ordinary cost of estimation, and as shares of its excess over the cost in the same seed's world where the
#      model is true; the two can differ in sign.
#  Reported and not offered as a test: the trees against the scale's own quantile (in the simulated worlds the
#  stock's own Student-t is the true tail and a pooled tail must lose to it, in the real data it is not, so that
#  difference is the tail's misspecification, which a pooled or an extreme-value tail repairs as well); and, on
#  the true scale, the rule, the pooled quantile and the trees against the true quantile, to which each of them
#  can only lose. The rule's slopes on the true scale are not expected to be zero, because nu differs by stock
#  and the regression picks up those differences between stocks in the tail. What the trees lose on the true
#  scale is their own cost of estimation and of pooling the tail, and what the estimated model loses to the true
#  quantile is the conventional model's cost of estimation, with the caution of (a) below on the first.
#
# Design.
#  The truth. The model with a leverage term as it was estimated on the real returns (r157's routine on the 1,830
#  stocks, as in r169; the full run reads r169's stored rows in its place when they are there). For each stock, on
#  its real rows (the same dates and the same kind of day: reaction day, day after, ordinary day):
#      y[t] = mu + sqrt(v[t]) eps[t],         h[t+1] = omega + (alpha + delta 1{eps[t] < 0}) h[t] eps[t]^2 + beta h[t],
#      v[t] = h[t] on an ordinary day,  kappa_1 h[t] on the day after,  h[t] + m J[n] (h[t] / hbar)^gamma on the
#      firm's n-th reaction day,   J[n+1] = max{(1 - a - b) theta hbar + a (e[n]^2 - h[n]) / (m (h[n] / hbar)^gamma) + b J[n], 0},
#  with e = y - mu and J[1] = theta hbar. The recursion for h is r157's filter (there the squared return is divided
#  by the day's variance multiple, which leaves h eps^2), started at the fitted model's first h. The announcement
#  variance is r127's clock in the model's own form, exponent included, run forward on the simulated returns: a
#  firm's announcement variance responds to that firm's own simulated surprises and to the level of its simulated
#  daily clock. So the model's form is the truth on reaction days as on the others, and the routine that estimates
#  the model on the simulated returns is estimating the process that made them. The stock's six numbers (mu, omega,
#  alpha, beta, nu, delta) and theta, a, b, gamma and kappa_1 are the real estimates; hbar is the mean of the stock's
#  true h over its ordinary days before 2016, which is how the model defines it. eps is a Student-t with the stock's nu
#  and unit variance, independent across days and stocks (numpy Generator seeded by 170, the seed and the stock's
#  number, so a stock's draw does not depend on the number of workers). The true quantile is mu + sqrt(v) times
#  the Student-t quantile, exact on every scored day.
#  The common level m. In the estimated model m is a level of announcement variance common to all firms, moved by
#  each date's reaction-day surprises (lambda = 0.0038 on the 1,830 stocks). Taken as a truth that rule makes m a
#  random walk: on the real calendar the standard deviation of its log is about 1.0 by 2016 and 1.2 over the test
#  years, with a median under half its start (2,000 draws of the level alone at lambda 0.0038 and nu 5.9, a
#  calculation that is not in this repository). Each simulated world would then have its own level of
#  announcement variance, most of them far below the real fit's, and the comparisons about the date would mostly
#  measure that. The truth here holds the level at one number instead (lambda = 0, which is inside the model's
#  family): m = c, the geometric mean over the reaction days of 2016 to 2024 of the level in the real fit, so that
#  the level of the simulated announcement variance is that of the real fit's test years in every simulated year.
#  (The variance multiple of a reaction day also depends on where the firm's two simulated clocks stand, so the
#  multiples are of the real fit's order and do not match them: see (c) below.) R170_LEVEL=own runs the estimated
#  rule as the truth; R170_LEVEL=given hands the truth the real fit's path of m date by date, and then the
#  estimated model is not the truth on reaction days, because its rule has to track a path it does not generate.
#  Neither is the design of this run; their files carry the setting in their names.
#  The planted world. The same draws, the same numbers and the same announcement clock, with one change in the daily
#  recursion: the squared standardised shock enters it capped and divided by its mean,
#      h[t+1] = omega + (alpha + delta 1{eps[t] < 0}) h[t] min(eps[t]^2, PLANT_CAP^2) / k + beta h[t],
#      k = E[min(eps^2, PLANT_CAP^2)],
#  where k is computed stock by stock from the stock's nu in closed form (for a cap of 2.5 it is 0.68 at a nu of 3,
#  0.89 at the median nu of 5.9 and 0.95 at 12). A shock beyond PLANT_CAP standard deviations raises tomorrow's
#  variance no more than one of exactly that size, and a smaller shock raises it by somewhat more than in the other
#  world: large shocks have weak follow-through. Dividing by k keeps the expected news impact at one, so that alpha
#  + delta / 2 + beta and the stationary mean of the ordinary variance are those of the other world stock by stock.
#  Without the division the planted world would also be a much less persistent and calmer world (in the first draft
#  a cap of 2 without it took the median half-life of the ordinary variance from 127 trading days to 33 and the
#  median stationary variance to a third of the truth's), and the cost measured in it would not be the cost of the
#  kink.
#  What the division does not do. It does not make the two worlds alike in everything but the shape of the news
#  impact, and the checks of the code test say so. The stationary mean of the variance is set by the mean of the
#  recursion's multiplier, which the division keeps, and the typical level of a variance that is close to integrated
#  is set by the mean of the log of that multiplier, which moves toward zero because a capped shock is less
#  dispersed (at the median stock of the code test from -0.018 to -0.016 a day). The variance of a typical day is
#  therefore higher in the planted world, and over a sample of this length so is its mean. On the code test's 40
#  stocks (seed 0) the ratio of a stock's mean ordinary variance in the planted world to that in the other world on
#  the same draws had a median over stocks of 1.11 before 2016 and 1.06 in 2016 to 2024 and a 90th percentile of
#  1.65 and 1.67, the pooled mean of the ordinary variance was 1.30 and 1.82 times the other world's, and the log of
#  a day's ordinary variance was higher by 0.18 and 0.20 on average. No single divisor makes both the mean and the
#  typical level equal: a divisor that keeps the mean of the log of the recursion's multiplier was tried on the same
#  draws, outside this script, and it brought the ratio of a stock's median variance to 1.00 at the median over
#  stocks and took the ratio of its mean variance to 0.86 and the pooled one to 0.72 and 0.69. The planted cost in
#  excess of the cost in the same seed's world where the model is true therefore holds, besides the cost of the
#  kink, whatever a higher typical variance whose distribution across days and stocks differs does to the loss of
#  each forecast, and so does the difference (4). Stating every figure in points of the same world's GARCH-t loss
#  removes a common level and does not remove this; the second version of (4), with every stock's weight held fixed,
#  removes the move of weight between stocks as well and leaves what differs within a stock. Each planted world's
#  result file gives the closed-form check of k, the average of the divided shock over all simulated stock-days, the
#  ratio of a stock's mean ordinary variance to that in the other world on the same draws, the mean of the log of
#  the daily ratio, and whether the two levels agree within a stated tolerance (the median over stocks of the ratio
#  of means between 0.9 and 1.1 in both periods); in the code test they did not.
#  Why this departure and not another. It is what the real data are suspected of (r159 and r169 look at the days
#  after a large firm-specific shock). Section 90 of the results note places the trees' lead on rows where the scale
#  is high and the trees pull the quantile in further than a log-linear form does, and says that a deeper discount
#  of a high scale cannot be separated there from a weaker response to recent returns. The planted kink is the
#  second of those two and is not an established property of the real data. A GJR-type recursion cannot represent
#  it: its news impact is quadratic on each side of zero, so whatever weights it settles on when fitted to these
#  returns cannot be right after a moderate shock and after a large one at once. The rule cannot represent a kink
#  either, but it is not blind to this one: yesterday's z enters it in two linear pieces, and the 5-day and 21-day
#  summaries rise after a large shock, so the rule may take back part of the departure. The departure is a function
#  of the stock's own past returns only, so the trees' five inputs see it at least in part. Nothing in the design
#  guarantees that the trees' share is large or that the rule's is small, and for that reason the measure of power
#  is the difference (4) and not either share. The true quantile stays known exactly, so the planted cost is
#  measured and not assumed.
#  The size. PLANT_CAP = 2.5 was set by a proxy that uses no quantile loss and no row of the scored period (the
#  `size` mode of this script, on the code test's 40 stocks and seed 0): the root mean square, over rows before
#  2016, of the log of the standard deviation of the model estimated again on the simulated returns over the true
#  one, in the planted world and in the world where the model is true, and half of kappa (the curvature of the
#  quantile loss in the log scale, 2.4 at the 2.5% level) times the difference of the two mean squares, which is the
#  loss in percent that an error of scale of that size implies. The aim was a planted cost of the order of the leads
#  at issue in the real data (0.3 to 1 point). The first draft's cap of 2 without the division had 0.63% of the loss
#  by this proxy; with the division a cap of 2 has 0.97% and a cap of 2.5 has 0.62%, and the cap was moved to 2.5 so
#  that the size stays where it was. The proxy's other values are under what was known.
#  Forecasts, on the simulated returns of each world, every one estimated on the rows before 2016 and scored on
#  2016 to 2024:
#   (i)   GARCH-t fitted per stock (the call of r116);
#   (ii)  r140's pooled boosted trees for the quantile of the standardised return on GARCH-t's scale, on the five
#         inputs from past returns, without and with the three calendar inputs (reaction day, day after, trading
#         days since the last reaction day capped at 63);
#   (iii) the conventional model estimated again on the simulated returns by the same routine, first with the
#         leverage term fixed at zero and then free: the daily clock's numbers per stock from that stock's
#         simulated history, hbar from its fitted clock, and the announcement clock's five numbers and kappa_1
#         from all stocks. Its common level is free (lambda is estimated) although the truth's does not move;
#   (iv)  the same trees stacked on that estimated model's scale;
#   (v)   r169's seven-number rule (a least-squares regression of log|z| on the trees' five inputs, used as a
#         multiplier) with one pooled quantile, on GARCH-t's scale and on the estimated model's;
#   (vi)  the true quantile, which no forecaster has, and the same trees on the true scale;
#  and, because each has a counterpart in r169 and costs seconds, on each scale one pooled quantile and an
#  extreme-value tail by stock (r125) in place of the stock's own Student-t, and the rule and the pooled quantile
#  on the true scale. The trees have r140's settings, which leave scikit-learn's default early stopping on: each
#  fit holds out a random tenth of its estimation rows (seed 0) and stops if the loss on them no longer falls.
#  The number of boosting iterations that each fit used is reported.
#  Seeds. Five draws of the world where the model is true (seeds 0 to 4), each reported in its own file and
#  together as mean and standard deviation across seeds; the planted world on the first two, with the same draws
#  of eps as the world where the model is true. A world and seed fails if a fit fails, if a number is not finite
#  or if a check does not hold. A failed seed of the world where the model is true is replaced by the next unused
#  seed in order (5, then 6; at most three replacements), and a planted world that cannot be run on its seed
#  moves to the next seed in order. The collected file names every seed that failed, with the reason. Fits fail on
#  extreme draws, so the seeds that finish are then selected on not having had one, and a mean over them is to be
#  read with that in mind whenever a seed is named there.
#  Reported for each world and seed, at each level: every forecast's gain over GARCH-t; breach rates by kind of
#  day; what the calendar inputs add to the trees; r169's ladder on the three scales (GARCH-t's, the estimated
#  model's, the true one); the pair on each scale, every kind of day by every period; every forecast against the
#  true quantile; the cost of the estimated model with a leverage term against the true quantile and the share of
#  it that the trees on its scale and the rule on its scale take back. Kinds of day are all days, reaction days,
#  the day after and ordinary days, and all days again without the 1% of stocks where GARCH-t's loss is largest
#  (the truth's numbers are estimates, and a few stocks with nearly unit persistence or a nu near 2.5 can carry a
#  large part of a pooled loss; that row takes its stocks from GARCH-t's loss on the scored days of the same
#  world, seed and level, so it selects rows for a table and enters no forecast). Periods are all years, February
#  to April 2020 ("the crash"), all other days, and each calendar year. The simulated worlds have no crash: the
#  period is reported because it is the same rows, so that each real figure by period has a simulated
#  counterpart. Also reported: the share of GARCH-t's loss that falls on rows with a simulated return below -100%.
#  Conventions. "A ahead of B" is the loss of B minus the loss of A, so positive means that the first-named forecast
#  has the lower loss. Points are points of GARCH-t's loss over all scored days of the same world, also in the rows
#  by kind of day, by period and without the 1% of stocks. Beside a figure in points or percent stand two
#  statistics: the one on daily means over the rows of the kind of day and period (r124's routine, Bartlett weights,
#  ten lags), in which every date has the same weight, and the one on daily sums over all scored days, a date
#  without such a row counting as zero, which is the test of the figure. Three blocks are description and carry no
#  statistic: the cost and what is taken back (the cost and the trees' part have their statistics in the table
#  against the true quantile and in the ladder, and the rule's part has none anywhere); the planted cost in excess
#  of the other world's with its shares, where a share of a small excess says little; and the two shares of
#  GARCH-t's loss, in the 1% of stocks and on returns below -100%. Ratios and shares are formed from sums that were
#  not rounded. A figure that has statistics is stored unrounded in each seed's result file, and a real figure and
#  its standard error stay unrounded until they are printed: the mean and the standard deviation of a figure across
#  seeds, real minus simulated, its standard error, the ratio of the two and the mean of (4) over the seeds are
#  formed from the unrounded numbers, and the collected file prints them to four decimals (the ratio to two). The
#  two real figures that come from r140's result file enter as they are printed there. For an entry without
#  statistics (a breach rate, the cost block, a share, the log of a scale) the mean and the standard deviation
#  across seeds are those of the entry as each seed's file prints it. Intervals are from a circular block bootstrap
#  over days (blocks of 63 days, 2,000 draws, seed 0). Statistics are not compared across the two worlds, because
#  the simulated draws are independent across stocks; points are.
#  The real side and its standard errors. The real figures are not taken from the earlier result files. They are
#  computed again from the stored rows of r116, r127 and r169 (GARCH-t's scale, the model's and the model with a
#  leverage term's; the rule's multipliers; the trees' quantiles), with the pooled quantiles and the extreme-value
#  tails by stock fitted again on the rows before 2016, and they are scored by the same code that scores the
#  simulated rows. Every real figure then has, wherever it is printed (the pair for every kind of day by every
#  period, the other figures by kind of day over all years and by period over all days, gains over all days only),
#  both statistics and its long-run standard error from daily sums over GARCH-t's total loss (Bartlett, ten lags),
#  which is the standard error of the figure itself; the figure divided by the statistic on daily means is not,
#  because on reaction days and on the day after a date with one such row weighs as much in that statistic as a date
#  with two hundred. The collected file says how many of these figures are also printed in the result files of r169
#  and r175 and whether each agrees to within two units of the last printed digit. "Real minus simulated" is printed
#  with the standard error sqrt(se_real^2 + sd^2 / K), where sd is the standard deviation of the simulated figure
#  across the K seeds, and with the difference over it. The seeds say only how precisely the simulated mean is
#  known; the sampling error of the real figure is in se_real, and with draws that are independent across stocks it
#  should be much the larger part. This standard error holds the sampling error of the real figure and the spread of
#  the seeds; it does not hold the estimation error of the truth's own numbers, which all seeds share. A second
#  number, sd sqrt(1 + 1/K), is the spread of one more simulated draw around the simulated mean; it holds no
#  sampling error of the real figure and understates what one real draw would show, because the simulated world has
#  no common component. Two real figures have no stored rows, what the calendar inputs add in (2) and the gain of
#  the trees with calendar inputs: for them the file gives the figure and its statistic on daily means from r140's
#  result file, no standard error and no ratio. Breach rates, shares and bootstrap intervals are set side by side
#  with no difference.
#  Stored before anything is scored, per world and seed (data/panels/crsp_universe/r170rows_*.npz): the seed, the
#  simulated returns and their true variance on every row; on the scored rows every scale, the rule's multipliers
#  and the trees' quantiles; and every estimate (the pooled quantiles, the tails by stock, the rule's seven numbers
#  and its two centrings, the numbers of GARCH-t and of both estimated models by stock, the announcement clocks'
#  numbers, and each tree fit's fitted values on every fiftieth estimation row). The file is read back and the
#  tables are computed from its contents and from nothing else, so `score` reproduces them without fitting anything;
#  the comparison (4) is computed in `collect`, in both its versions, from the stored rows of the two worlds. The
#  run ends with a walk over the collected file and every seed's file that asserts that every number in them is
#  finite.
#
# What is estimated on which rows. Every forecast is estimated on rows before 2016 and scored on 2016 to 2024,
# and no row of the scored period enters any fit, moment, quantile, selection or stopping rule of a forecast.
#  GARCH-t: fitted per stock on its rows before 2016. After 2015 the fitted recursion is continued from the last
#   fitted variance with the fitted numbers. (The library's filter with fixed numbers, which r116 used, centres
#   its start variance on the mean of the whole series, test years included, an effect of the order of one part
#   in 100,000 on a stock's first rows that is gone long before 2016; it is run here only to report its largest
#   distance from the continued recursion. In r116 GARCH-t was fitted on the stock's whole history before 2016,
#   which starts at least 126 trading days before the stored rows.)
#  The conventional model (r157's routine, twice): per stock the daily clock's likelihood and start variance on
#   the stock's rows before 2016; the announcement clock's likelihood on the reaction days before 2016, kappa_1
#   from the days after before 2016, hbar from the ordinary days before 2016.
#  The rule: the pooled mean of the log scale, the regression and the centring of its multiplier, on the
#   stock-days before 2016 on which all five inputs exist.
#  The pooled quantiles, plain and after the rule: the same rows.
#  The extreme-value tails by stock: every row of the stock before 2016, whether all five inputs exist on it or
#   not (r169 does the same, so the real side and the simulated side agree).
#  The trees: the rows of the rule; the tenth held out for early stopping is drawn from those rows and from no
#   others.
#  Inputs: each of the five is lagged by one day inside the shared function and built stock by stock, the log
#   scale is the forecast for the day, and the calendar inputs use the schedule, which is known in advance.
#  Three things use the scored period and enter no forecast. The row "without the 1% of stocks" selects stocks by
#  their loss on scored days, for a table, and in (4) it leaves out the stocks selected so in either world. The
#  second version of (4) forms each stock's weight from the true quantile's loss on scored days, in `collect`, after
#  every forecast is stored. And the truth itself is built from the real fit: the constant c is the real fit's
#  common level over 2016 to 2024, which is part of how the simulated returns are made.
#  The experiment that shows it. In every code test, and in the full run on the first seed that finishes, every
#  simulated return of 2016 to 2024 is changed (its surprise is multiplied by -3, 0.2 or 2.5 at random) and
#  every forecast is estimated again from the changed returns. Everything that was estimated must then be
#  identical bit for bit: the numbers of GARCH-t and of both estimated models stock by stock, both announcement
#  clocks' numbers, the rule's seven numbers and two centrings on each scale, the pooled quantiles, the tails by
#  stock, each tree fit's fitted values on every fiftieth estimation row and its number of iterations, and the
#  fingerprint (SHA-1) of the estimation rows that each pooled fit saw. Every forecast for the first scored date,
#  which is made before any changed return, must be identical bit for bit as well, and the share of later rows
#  that do change is reported, so that the experiment is seen to have teeth. A seed whose experiment does not
#  hold counts as failed.
#
# What the simulated world leaves out, what the design cannot identify, and which way each omission pushes.
#  (a) The draws are independent across stocks. The real data have market-wide shocks, so 4.7 million stock-days
#      before 2016 carry far less information than 4.7 million independent ones. Everything pooled (the trees, the
#      rule, the announcement clock's numbers) is estimated more precisely here than in the real data, while each
#      stock's own daily clock is estimated from one history in both worlds. For the trees' own cost of
#      estimation the direction is clear: what is measured here is a lower bound on the real one. For the trees'
#      lead over the rule it is not established, because both sides are pooled.
#  (b) For the same reason a statistic here is much larger for a given difference in points than in the real
#      data, and the spread across seeds is smaller than the spread of real samples would be.
#  (c) The comparison about the date, (2), is biased in two directions. The common level does not move. In the real
#      fit it rose (it stands at 7.5 on the last date, and the median variance multiple on reaction days is 7.5
#      before 2016 and 10.6 after), which is one reason why trees fitted before 2016 with the calendar inputs
#      forecast the announcement days of the test years too narrowly in the real data (their 2.5% VaR is breached on
#      4.58% of them). Here they have no such handicap, and the conventional model's level rule, which has something
#      to follow in the real data, has nothing to track. On this count the date is worth more to the trees here than
#      in the real data, and real minus simulated in (2) is pushed downward. The other way pushes the size of the
#      announcement variance itself, where the simulated multiples of the test years fall short of the real fit's:
#      on the stocks tried the median true multiple on reaction days in the test years was 5.6 and 7.5 (40 stocks,
#      two seeds) and 7.7 (the first 300 stocks, one seed) against 8.9 and 8.6 in the real fit on the same stocks,
#      while before 2016 the simulated multiples were above the real ones (8.7 to 9.9 against 6.4). In the simulated
#      world the announcement variance therefore falls from the estimation years to the test years and in the real
#      fit it rises, so trees fitted before 2016 are too wide on scored announcement days there and too narrow here.
#      The real figure of (2) divided by its statistic on daily means is about half a point (its standard error from
#      daily sums cannot be computed, because the rows were not stored), and a difference of twice that can be
#      produced by these two biases alone. That is why (2) carries no threshold. Each result file gives the
#      multiples of its draw beside the real fit's. An alternative that was not built is to choose c so that the
#      simulated median multiple of the test years equals the real fit's.
#  (d) The truth's numbers are constant over the sample, its innovations are symmetric and its tail is a
#      Student-t per stock. Whatever in the real data is none of these is absent, which is the point of (3): the
#      real-minus-simulated difference is where such things show, and it cannot say which of them it is.
#  (e) The fitted daily clocks are close to integrated for many stocks (alpha + delta / 2 + beta is 0.999 or more
#      for 506 of the 1,830, and nu is under 3 for 19). As a filter on real returns such a clock follows the
#      data; as a truth it wanders. The simulated stocks are like the real ones in the variance of the median
#      stock and not in the mean, and their losses are more concentrated. On the first 300 stocks (one seed, a
#      calculation that is not in this repository) a stock's median simulated ordinary variance in the test years
#      was 1.0 times the real fit's at the median and between 0.6 and 1.6 times for four stocks in five, and a
#      stock's mean squared return was 0.99 times the real one at the median; but the pooled mean of squared
#      returns was 1.65 times the real one before 2016 and 1.79 times in 2016 to 2024, the 99th percentile over
#      stocks of that ratio was 13, the 1% of stocks with the largest losses held 4.3% of all losses max(-y, 0)
#      against 2.7% in the real data, 209 returns were below -50% against 19, and 39 were below -100% (a
#      simulated return is not bounded below), which at that rate is about 130 scored returns per seed on the
#      1,830 stocks. The loss is linear in the return, so the concentration that matters is that of the losses
#      and not that of the squares. The row without the 1% of stocks is the guard, and each result file reports
#      these ratios for its draw and the share of GARCH-t's loss on rows with a return below -100%.
#  (f) hbar is fixed by the stock's draws before 2016. On every scored day it is known, and the true quantile is
#      exact. Inside the estimation sample it makes a reaction day's variance depend, very slightly, on later
#      draws of the same sample (one day in some 2,600).
#  (g) The routine's last daily pass divides the squared return on the two scheduled days by the multiples of the
#      pass before, while its forecast uses those of the last pass; the truth uses one set. This is the same in
#      the real data and is reported (kappa_1 of the two passes).
#  (h) On reaction days the rule's log-scale term is fed the scale that includes the announcement variance. In the
#      real data its coefficient is negative, so the rule narrows the quantile there (r169). In the simulated
#      worlds the coefficient need not be zero either (see what is said of the rule's slopes above). Real minus
#      simulated for any pair with the rule in it therefore carries, on reaction days, an artefact of the rule's
#      input, and such pairs are read on ordinary days and over all days with this in mind.
#  (i) The planted world shows whether a departure of one kind and one size moves the pair. It says nothing about
#      departures of other kinds, and the share of a planted cost that the trees take back in a world with
#      independent draws is not the share they would take back of the same departure in the real data.
#
# Known when this was written (2027-01-01).
#  I write the predictions on 2027-01-01. On the real data I know everything in Sections 1 to 90 of the results note
#  and in the result files of r140, r169 (both) and r175, and the file written after r175's run (after_the_run.json);
#  the figures that have a counterpart here are in the list below, which was drawn up on 2026-12-31 at the last test
#  of this script and which I have read in full. Every item of it is something a prediction could be about. Since it
#  was drawn up I have also seen what is under (8) at its end. The predictions of r171 and r174 are committed and
#  r174's run had started when this was written; I had read nothing from either run beyond r174's log up to the end
#  of its estimation stock by stock, which holds no score. r172, r173, r176 and r177 had not been run on the
#  universe; their code tests are on the real returns of 40 stocks and hold nothing about a simulated world.
#  The real data, 2.5% / 1%. Everything in Sections 89 and 90 of the results note and in the result files of r140,
#  r169 (both) and r175. Of these the figures that have a counterpart here: the trees on GARCH-t's scale gain 2.07 /
#  2.44 over GARCH-t (statistic on daily means 9.0 / 5.8) and 8.61 / 13.97 with calendar inputs, so the calendar
#  inputs add 6.54 / 11.53 points (statistic 12.8 at 2.5%); the model gains 8.42 / 13.36 and the model with a
#  leverage term 9.26 / 14.51; GARCH-t's VaR is breached on 22.27% / 17.03% of reaction days, the trees' without the
#  date on 22.70% / 17.81% and with the calendar inputs on 4.58% / 2.17%. The pair of (3) on the scale with a
#  leverage term at 2.5%: 0.023 points over all days (statistic 0.10 on daily means, 0.07 on daily sums; standard
#  error from daily sums 0.341; bootstrap interval -0.75 to 0.49), -0.388 in the crash (-1.34, -1.17), 0.411 outside
#  it (5.73, 5.68; standard error 0.072; interval 0.30 to 0.51); by year 0.03, 0.05, 0.05, 0.04, -0.35, 0.09, 0.03,
#  0.04, 0.05; by kind of day over all years 0.011 on reaction days (statistic on daily means -0.54), -0.004 on the
#  day after (-0.44) and 0.016 on ordinary days (0.09); at 1% -0.13 over all days. From Section 90: the rule does
#  not contain the trees (at 2.5% on the scale with a leverage term the slope of the loss at the rule's end has a
#  statistic of -2.3 over the nine years and -14.8 outside the crash; at 1% on that scale it is -1.4 over the nine
#  years, which settles nothing). The crash deficit of the trees is four days of March 2020 (9, 12, 16 and 18 March:
#  -0.383 of the -0.388). No cause of the crash deficit is named: the reading that the trees lose there because they
#  do not extrapolate was withdrawn. Equal loss is not containment: "the trees contain the rule" is refuted nowhere
#  (the slope at the trees' end is positive and its statistic is never above 1.6), and nothing is written from that
#  in either direction. The difference between the trees and the rule cannot yet be assigned to form or to target.
#  The trees' lead and their crash deficit sit on the same kind of row, where the trees narrow the quantile most;
#  that is a description selected on the trees' own adjustment, and it rests on one episode. In r169's result file 5
#  real figures at 2.5% and 7 at 1% have the opposite sign to their statistic on daily means, all on reaction days
#  or the day after; reaction rows fall on 2,130 dates with 1 to 221 rows each.
#  The truth's numbers on the 1,830 stocks, from r169's stored rows with nothing simulated: theta 3.258, phi 0.1124,
#  rho 0.8766, gamma 0.4727, lambda 0.0038, kappa_1 1.823; c = 3.806 and the level on the last date 7.49; the real
#  fit's median multiples 7.53 and 10.55; persistence at the 10th, 50th and 90th percentile over stocks 0.977, 0.995
#  and 1.000 (half-lives of 30, 127 and 6,931 trading days); the mean of a squared shock capped at 2.5 by nu, as
#  given above (capped at 2: 0.61, 0.82 and 0.88; at 3: 0.73, 0.93 and 0.98).
#  The simulated worlds, from code tests on the first 40 stocks with two workers (R170_MAXN=40, in which the
#  truth is built from those 40 stocks) and from one test on the first 300 stocks. In every such test the tables
#  were computed on returns permuted across stock-days, so that no number in them is a score.
#  (1) Properties of a draw that involve no forecast, in the world where the model is true. On 40 stocks, seeds 0
#      and 1: c = 2.00; the median true multiple on reaction days 8.7 and 9.6 before 2016 and 5.6 and 7.5 in the
#      test years (the real fit on those stocks: 6.4 and 8.9); a stock's median simulated ordinary variance 1.06
#      to 1.20 times the real fit's; the pooled mean of squared returns 1.43 and 1.45 times the real one before
#      2016 and 1.52 and 1.70 times after; a stock's mean squared return in the test years over the real one,
#      median 1.29 and 1.18, largest 5.9 and 18.1; the one stock in forty with the largest squared returns holds
#      19% and 20% of them against 10% in the real data; no return below -100% in seed 0 and three in seed 1, two
#      of them scored. With the estimated rule as the truth (R170_LEVEL=own) the level ended at 0.58 and the
#      multiples were 3.8 and 2.6; with the real fit's path given, 5.1 and 5.1 (seed 0). On 300 stocks, seed 0:
#      c = 2.505, multiples 9.9 and 7.7 (real fit 6.4 and 8.6), and the figures of (e) above.
#  (2) The planted world as it is now, 40 stocks, seed 0, PLANT_CAP = 2.5: 2.21% of days beyond the cap; k at the
#      10th, 50th and 90th percentile over stocks 0.768, 0.890 and 0.926; the average of the divided shock 1.0017;
#      the ratio of a stock's mean ordinary variance to the other world's on the same draws 0.81, 1.11 and 1.65 at
#      those percentiles before 2016 and 0.87, 1.06 and 1.67 after, the pooled ratio 1.30 and 1.82, the mean of the
#      log of the daily ratio 0.18 and 0.20 (standard deviation 0.41), and the check of equal level false; the
#      median true multiple on reaction days 8.4 and 5.4; a stock's median ordinary variance 1.26 and 1.43 times the
#      real fit's; the pooled mean of squared returns 1.80 and 2.77 times the real one; a stock's mean squared
#      return in the test years over the real one, median 1.37 and largest 10.5; the one stock in forty with the
#      largest squared returns holds 38% of them; nine returns below -100%, seven of them scored; the log of the
#      standard deviation from the recursion without the cap on this world's returns over the true one, ordinary
#      days, mean -0.021 and root mean square 0.081 and 0.084. With a cap of 2 and the same division (the first test
#      of it): 4.87% of days beyond the cap; k 0.694, 0.814 and 0.854; the ratio of mean variances 0.80, 1.18 and
#      1.85 and 0.83, 1.11 and 1.86, pooled 1.41 and 1.74, the check false; multiples 8.3 and 5.5; variance 1.37 and
#      1.49 times the real fit's; squared returns 1.94 and 2.67 times the real ones; the one stock holds 28%; six
#      returns below -100%, five of them scored; the recursion without the cap -0.027 and 0.102 and 0.104. With a
#      cap of 3 the check of equal level held in seed 0. On the draws alone, seeds 0 and 1, by a calculation that is
#      not in this repository: with the division by the mean the ratio of a stock's median variance has a median
#      over stocks of 1.16 to 1.20 at a cap of 2.5 (1.23 to 1.28 at 2, 1.12 to 1.15 at 3) and the pooled ratio of
#      means is 1.3 to 1.8 (1.4 to 2.0 at 2, 1.3 to 1.6 at 3); with a divisor that keeps the mean of the log of the
#      recursion's multiplier (0.90, 0.93 and 0.95 at the three percentiles at a cap of 2.5) the ratio of medians is
#      1.00 to 1.01, the ratio of a stock's mean variance 0.84 to 0.93 at the median over stocks and the pooled one
#      0.69 to 0.77 (0.80 to 0.87 and 0.62 to 0.70 at a cap of 2, 0.89 to 0.95 and 0.75 to 0.83 at 3).
#  (3) The planted world as first drafted, with the capped shock not divided by its mean (no longer the design):
#      a stock's median ordinary variance 0.74 times the real fit's, the pooled mean of squared returns 0.62
#      times the real one, 4.9% of days beyond a cap of 2; on the 1,830 stocks, from the truth's numbers alone,
#      persistence 0.942, 0.979 and 0.989 at the three percentiles and a stationary variance of 0.32 times the
#      truth's at the median.
#  (4) The size of the planted departure, by the proxy described above, on rows before 2016 and with no loss
#      computed (40 stocks, seed 0, the capped shock divided by its mean): the root mean square is 0.0417 where the
#      model is true (0.0405 on ordinary days) and 0.117, 0.099, 0.083 and 0.072 with a cap of 1.5, 2, 2.5 and 3, so
#      that half of kappa (2.40) times the excess mean square is 1.45%, 0.97%, 0.62% and 0.41% of the loss; 11.2%,
#      4.9%, 2.2% and 1.1% of days are beyond those caps; the check of equal level held at 3 only. For the first
#      draft's cap without the division the same proxy had given 0.084 with a cap of 2 and 0.066 with a cap of 3
#      (0.63% and 0.32% of the loss), and the medians of the daily clocks estimated again (alpha, the leverage term
#      and beta) had been 0.034, 0.074 and 0.915 where the model is true and 0.020, 0.050 and 0.920 with that cap of
#      2.
#  (5) Estimates on simulated returns, 40 stocks, seed 0, the world where the model is true, rows before 2016.
#      The rule's coefficients on the true scale: -0.735 (constant), -0.087 on the log scale, -0.004 and -0.005
#      on the two parts of yesterday's z, 0.031 on the 5-day mean, 0.106 on the 21-day standard deviation and
#      0.015 on the share of down days. The pooled quantiles of z on the true scale -1.986 and -2.586, and after
#      the rule -1.985 and -2.570; the mean of the trees' standardised quantile there -1.983 and -2.590.
#  (6) Entries of tables on PERMUTED returns, which are not scores (40 stocks, seed 0, 2.5% / 1%, from the tests of
#      the first draft): the gain of the trees on the true scale over GARCH-t -2.35 / -3.87; the pair on ordinary
#      days -1.417 / -2.053; what the calendar inputs add on reaction days -0.363 / 0.047; breach rates 5.96 / 3.96
#      for the true quantile and 5.59 / 3.39 for GARCH-t on reaction days; the cost and what the trees and the rule
#      take back -0.278, -0.059 and 1.503 at 2.5% and -0.376, 0.818 and 3.010 at 1%. Other entries of the permuted
#      tables were on screen while the layout of the result files was checked.
#  (7) The outcome of the code tests. Every forecast and every table entry was finite and every check held. The 40
#      stocks have 182,896 stock-days, 77,636 of them scored, 2,841 reaction days on 1,602 dates and 40 rows on the
#      first scored date. The experiment on timing held: 32 arrays of estimates, the fingerprints of the estimation
#      rows, the trees' numbers of iterations and 15 arrays of forecasts on the first scored date were identical bit
#      for bit, and of the later scored rows 88% changed in the forecast that changed least.
#  (8) Seen after the list was drawn up, all of it from the checks of this file on the first 40 stocks. Tables on
#  PERMUTED returns, which are not scores (seeds 0 and 1, planted seed 0; 2.5% unless said): (1) real 0.66 and seeds
#  -0.15 and -0.65; (3) over all days real 1.10 and seeds -1.56 and -1.26 (at 1%: 1.05 and 1.42 real, 0.30, 0.13 and
#  -2.19, -2.14 simulated); (4) over all days -0.395 and with fixed weights -0.285, their difference -0.110, by year
#  from -0.216 to -0.001 and from -0.148 to 0.001, without the 1% of stocks -0.115 and -0.132, at 1% -0.198 and
#  -0.170; the pair -1.957 in the planted world, -1.562 where the model is true and -1.847 in the planted world with
#  fixed weights; the excess cost 0.138 points with shares of 59% and 345%; the gain of GARCH-t with one pooled
#  quantile, -0.69 and -0.75. From the true quantile's loss by stock on permuted returns: the weights of the second
#  version of (4), 0.59, 0.79 and 0.91 at the smallest, the median and the largest stock (0.56, 0.76 and 0.94 at 1%),
#  the share of that loss that moves between stocks, 4.1% and 5.2%, and GARCH-t's loss in the planted world over the
#  other, 1.29. Draws with no forecast, 40 and 300 stocks: between 5% and 10% of the weight moves between stocks, one
#  stock gains five points of it, and the tail index of a stock's mean variance across stocks was put at 1.9 and 2.7.
#  Estimates on rows before 2016 (40 stocks, seed 0, the world where the model is true): the boosting iterations
#  used, 17 and 11 on GARCH-t's scale, 72 and 42 with calendar inputs, 16 and 16 on the estimated model's scale and
#  21 and 10 on the true scale, of 250; kappa_1 of the two passes 1.431 and 1.432. The real data in their true order,
#  the pair on the scale with a leverage term: the standard error from daily sums by kind of day (2.5%: 0.0103 on
#  reaction days, 0.0065 on the day after and 0.334 on ordinary days, and outside the crash 0.0099, 0.0031 and 0.069;
#  1%: 0.0130, 0.0059 and 0.475, outside 0.0128, 0.0038 and 0.073), the statistics on daily sums by kind of day
#  (1.10, -0.69 and 0.05; at 1% 1.72, -1.19 and -0.31) and the pair inside and outside the crash (ordinary days
#  -0.380 and 0.397, reaction days -0.001 and 0.012, the day after -0.007 and 0.0025; at 1% ordinary days -0.523 and
#  0.3755); and from r175's result file at 1% on that scale -0.132 over all days (standard error 0.480), -0.529 in
#  the crash and 0.397 outside it (0.076).
#  No loss, breach rate or gain of any forecast on simulated returns in their true order was printed or read while
#  this script was written or before the predictions below were written, with one exception that printed no value:
#  the scoring code was once run on the true order to compare it with a second implementation, and only the largest
#  difference between the two was printed.
#
# PREDICTIONS, written on 2027-01-01, before any run above 300 stocks and before any loss, breach rate or gain on
# simulated returns in their true order had been seen. A simulated figure is the mean over the seeds of the world
# where the model is true; real minus simulated and its standard error are the collected file's; figures are at 2.5%
# / 1% and over all days and all years unless said. Every range is where I expect the figure to fall, and a figure
# outside its range is a failed prediction whatever its sign. The reasoning is given so that it can fail with the
# number.
#  W1 (1), the trees without the date ahead of GARCH-t. In the simulated world GARCH-t has two faults that the
#      trees' inputs can see: the surprise of a report enters its recursion at full size and the truth's at the size
#      of the standardised shock, so that its variance stays too high for some ten trading days after every report,
#      and it has no leverage term. It has no fault of the tail beyond the reports themselves. Simulated: 1.2 to 2.6
#      / 1.0 to 3.5, against 2.07 / 2.44 real. Real minus simulated: -0.5 to +0.9 / -1.0 to +1.4. I expect it not to
#      pass the threshold set below (two chances in three).
#  W2 (2), what the calendar inputs add. Simulated: 4.5 to 10 / 8 to 17, against 6.54 / 11.53 real; real minus
#      simulated at 2.5% between -3.5 and +2. On reaction days the 2.5% VaR of GARCH-t is breached on 17% to 26% of
#      rows (22.27% real), that of the trees without the date within two percentage points of GARCH-t's, and that of
#      the trees with calendar inputs on 1.2% to 2.6% (4.58% real): too wide, because the simulated announcement
#      variance falls from the estimation years to the test years.
#  W3 (3), the simulated side. In a world where the model is true the five inputs have almost nothing to say about
#      the scale, and what is left is the tail: it differs by stock, both sides pool it, and the rule's regression
#      of log|z| reads a fatter tail as a lower scale, which is too large a correction at 2.5% and one of the wrong
#      sign at 1%. So I expect the rule to do harm there and the trees to do little. The pair on the estimated
#      model's scale: 0.05 to 0.40 / 0.10 to 0.80, positive in every seed. The pair on the true scale: within 0.08 /
#      0.15 of it and at least half of it. Every calendar year of the simulated pair at 2.5% between 0.00 and 0.08,
#      and the 62 days of the crash under 0.03 in size. The rule's coefficient on the log scale, on the true scale,
#      between -0.15 and -0.02 (-0.048 in the real data on the scale with a leverage term).
#  W4 The ladder on the estimated model's scale in the simulated world, which is where I expect the largest
#      difference from the real data. The rule with one pooled quantile ahead of the pooled quantile alone: -0.30 to
#      +0.15 / -0.70 to +0.20, against 0.89 / 1.05 real. The trees ahead of the scale's own Student-t: -0.30 to
#      +0.05 / -0.70 to +0.05, against 0.82 / 1.20 real. On the true scale the rule is behind the pooled quantile at
#      both levels (-0.40 to -0.02 / -0.80 to -0.05) and the trees are behind the true quantile by 0.05 to 0.35 /
#      0.10 to 0.70.
#  W5 (3), real minus simulated. At 2.5% outside the crash: 0.00 to +0.36, against a standard error near 0.075; I
#      put the chance that it passes the threshold below at a little over one half. On ordinary days outside the
#      crash within 0.05 of that. Over all days within two standard errors (under 0.70 in size). At 1% outside the
#      crash: -0.40 to +0.30, and not above the threshold.
#  W6 The spread across seeds. The standard deviation across the five seeds of the pair of (3) at 2.5% is under 0.06
#      points and that of (1) under 0.40. In the row without the 1% of stocks (1), (3) and (4) keep their signs, and
#      (3) is smaller there than with all stocks.
#  W7 (4), the power. The departure is of the kind a GJR recursion cannot follow and the trees' inputs partly see
#      (yesterday's z and the 5-day mean), and the rule follows it with two straight pieces. First version, mean
#      over the two seeds: +0.05 to +0.50 / +0.05 to +0.70. With fixed weights: +0.03 to +0.40 / +0.03 to +0.60,
#      smaller than the first version (the first less the second is positive). Each is positive in each seed at 2.5%
#      with a statistic on daily sums above 2. By the rule below I expect the design NOT to reach 80% power at this
#      cap: the figure with fixed weights at 2.5% stays under 2.8 times the standard error of real minus simulated
#      outside the crash (about 0.21 points; three chances in five), and it is far under the same multiple of the
#      standard error over all days (about 0.95).
#  W8 Costs. Where the model is true the estimated model with a leverage term is behind the true quantile by 0.15 to
#      0.60 / 0.20 to 0.90 points. In the planted world it is behind by 0.2 to 1.2 points more at 2.5% (the proxy
#      said 0.62% of the loss). The estimated model with a leverage term gains 6 to 12 / 10 to 19 over GARCH-t where
#      the model is true (9.26 / 14.51 real), and the leverage term's own step is 0.4 to 1.6 / 0.5 to 2.2 (0.84 /
#      1.15 real).
#  W9 The run. All five seeds finish or one is replaced. The check of equal level fails in the planted world (the
#      median over stocks of the ratio of mean variances between 1.04 and 1.16 in both periods, above 1.1 in at
#      least one). The trees on the estimated model's scale and on the true scale stop before 150 of their 250
#      iterations in every seed, and those with calendar inputs use 150 or more. Rows with a simulated return below
#      -100% hold under 1% of GARCH-t's loss.
#
# How it will be read. The thresholds are fixed here and are not to be moved after the run. S = 2 is the number of
# standard errors of real minus simulated (the collected file's, sqrt(se_real^2 + sd^2 / K)); D1 = 0.5 points is the
# least size for (1) and D3 = 0.10 points the least size for (3), at either level. "Above" means that the real
# figure exceeds the simulated one by more than S standard errors and by at least the least size, "below" the same
# with the sign reversed, and "within" everything else. The 2.5% level is read first and the 1% level by the same
# rule with its own standard errors; a conclusion that holds at one level only is stated as holding at that level
# only. No other period, kind of day or set of seeds is used to reach a conclusion. If fewer than three seeds of the
# world where the model is true finish, nothing is concluded from (1) or (3).
#  (1) is read over all days. Above: part of what the trees gain over GARCH-t in the real data is not produced by a
#      world that holds only the conventional model; the design does not say what that part is (the tail, the form
#      of the scale, or one of the differences between the two worlds listed above). Within: the gain is of the size
#      that the conventional model's own structure produces, the echo of a report in GARCH-t's variance and the
#      missing leverage term, and (1) shows nothing that the trees found beyond it. That is "not shown" and not
#      "absent", and because pooled fits are more precise in a world of independent draws the simulated figure is,
#      if anything, too large. Below: the real data reward the trees less than the model's own world would, which is
#      read as a difference between the worlds and says nothing about form.
#  (3) is read outside the crash over all kinds of day, and the verdict over all days is given in the same sentence
#      wherever the first is given. The choice of period was made knowing the real figures: over all days the real
#      pair is 0.02 with a standard error of 0.34, so that nothing under about 0.7 points can be seen there, outside
#      the crash it is 0.41 (0.07), and the crash is four days of one episode that no simulated world holds. Above:
#      outside the crash the real returns hold something beyond the model with a leverage term that trees fitted to
#      the quantile loss recover and a log-linear rule fitted to log|z| does not. Whether that is a matter of form
#      or of target is not decided by this script, it is not information, and it does not show that no conventional
#      form could do the same. Within: the trees' lead over the rule outside the crash is of the size that arises in
#      a world in which the model is true, and what that is worth is decided by (4), below. Below: as for (1), a
#      difference between the worlds and nothing about form.
#  Ordinary days outside the crash are read beside it because of (h). If the verdict there differs from the verdict
#      over all kinds of day, the conclusion is stated for the one on which it holds and the rule's input on
#      reaction days is named as the possible reason.
#  The pair on the true scale moves no threshold. It divides the simulated figure into what is there with no
#      estimation noise in the scale (the target and the pooled tail) and the rest (the repair of that noise). If it
#      is at least half of the pair on the estimated model's scale the simulated lead is described as mostly the
#      first. If it is at least as large as the real pair outside the crash I say that a difference of target alone
#      is large enough to account for the real lead, and that (3) cannot show that it does.
#  The two ladder steps of W4 are described with the same words. If the rule's step over the pooled quantile on the
#      estimated model's scale is above by the rule of (3), I say that the rule's gain in the real data is not
#      produced by a world in which the model is true: it is a departure of the real returns from the model that
#      seven numbers recover. The trees' step over the scale's own quantile is not read so, because in the simulated
#      world the stock's own Student-t is the true tail and in the real data it is not.
#  (4) is read on the version with fixed weights, at 2.5%, as the mean over the planted seeds over all days of the
#      simulated world, against the standard error of real minus simulated in (3) for the period on which (3) is
#      read. At 2.8 such standard errors or more (the size seen with 80% power at the 5% level, as in r175) the
#      design would have seen a departure of this kind and size, and a "within" in (3) is then evidence against a
#      departure of this kind and size in the real data, and of no other. Under 2 it would not have seen it, and a
#      "within" in (3) is reported as uninformative. Between the two it is reported as marginal. If the two versions
#      of (4) differ in sign, or if (4) is negative, the power is not established and a "within" is uninformative.
#      An "above" in (3) stands whatever (4) shows, since power bears on a null only. The planted departure is one
#      kind at one size, chosen before the run; nothing is said about other kinds.
#  (2) is described and carries no threshold in this design, for the reasons of (c).
#
# Usage: python tools/r170_a_world_where_the_model_is_true.py            every seed and world, then the collected file
#        python tools/r170_a_world_where_the_model_is_true.py score      the tables again from the stored rows, nothing fitted
#        python tools/r170_a_world_where_the_model_is_true.py collect    the collected file again from the seeds' result files and stored rows
#        python tools/r170_a_world_where_the_model_is_true.py size 2 3   the proxy that sizes the planted departure (code test only)
#        (needs r116rows under data/panels/crsp_universe/, and gcc; reads r169rows and r127rows_wide there and the
#        result files of r169, r175 and r140 if they exist, and says so if they do not: `collect` can be run again
#        once they do. A full run stops at once, with a message, while the header still holds the unwritten
#        predictions line or a paragraph marked for the author; it does not start while another full run of r169 to
#        r179 is alive (a python process of one of those scripts without its R<number>_MAXN) or while less than 10
#        GB of memory are available, and it fits four trees at a time in place of eight while any other run of
#        tools/ is alive or less than 16 GB are available (R170_TREE_WORKERS overrides this). R170_SEEDS=0,1,2,3,4
#        and R170_PLANTED_SEEDS=0,1 choose the draws, R170_WORKERS the number of worker processes, R170_LEVEL the
#        common level, R170_OUT the folder of the result files. R170_MAXN is the number of stocks of a code test and
#        is refused, with a message, below 0 and above 300; without it the script is the full run. R170_MAXN=40
#        R170_WORKERS=2 is the code test: two seeds and one planted world on the first 40 stocks, written to a
#        temporary folder, with the experiment on timing, the tables computed on permuted returns and the real side
#        on the same 40 stocks, permuted as well; it prints whether every forecast and every table entry is finite
#        and exits with 1 if not.)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("GBC_PROJ", "."); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code", "case_studies"))
import json, math, time, tempfile, hashlib, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import special, stats, integrate
from arch import arch_model
from sklearn.ensemble import HistGradientBoostingRegressor
import r122_model_final_form as M
import r124_three_checks as T
import r125_garch_evt as E5
import r127_common_level as C7
import r157_model_with_a_leverage_term as L7
import r169_what_the_learner_learns as W9   # the rule's design matrix, its floor and its terms
import nvda_engine_case as C
PLANT_CAP = 2.5   # the planted world: the largest standardised shock, in standard deviations, that enters the daily recursion at its own size
PROBE, NBOOT, BLOCK, MAXREP = 50, 2000, 63, 3   # every PROBE-th estimation row carries a fitted tree's fingerprint; draws and block length (days) of the bootstrap; the most seeds that may replace failed ones
MARK = ("PREDICTIONS: to be written by the author before the full run", "TO BE COMPLETED BY THE AUTHOR")   # while a header line holds either, a full run does not start
ROOT = M.ROOT; UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); DIAG = os.path.join(ROOT, "results", "paper", "diagnostics"); AL = (0.025, 0.01); MAXN = int(os.environ.get("R170_MAXN", "0")); FULL = not MAXN; NW = int(os.environ.get("R170_WORKERS", "14")); MLO, MHI = 0.01, 100.0; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
if MAXN < 0 or MAXN > 300: sys.exit("refused: R170_MAXN is the number of stocks of a code test, 1 to 300 (it was %d); without it the script is the full run" % MAXN)
LEVEL = os.environ.get("R170_LEVEL", "constant"); assert LEVEL in ("constant", "own", "given"), "R170_LEVEL is constant, own or given"; TAG = "" if LEVEL == "constant" else "_level_" + LEVEL; ints = lambda s: [int(x) for x in s.split(",") if x.strip()]
SEEDS = ints(os.environ.get("R170_SEEDS", "0,1,2,3,4" if FULL else "0,1")); PSEEDS = ints(os.environ.get("R170_PLANTED_SEEDS", ",".join(str(s) for s in SEEDS[:2 if FULL else 1]))); assert SEEDS and min(SEEDS + PSEEDS) >= 0 and len(set(SEEDS)) == len(SEEDS), "seeds are distinct non-negative whole numbers"; assert set(PSEEDS) <= set(SEEDS), "the planted world is run on seeds of the world where the model is true, because its effect is measured against the same draws"
OUTD = os.environ.get("R170_OUT") or (os.path.join(DIAG, "r170") if FULL else os.path.join(tempfile.gettempdir(), "r170_code_test")); os.makedirs(OUTD, exist_ok=True); RWD = UD if FULL else OUTD
REAL9, REALBY, REAL75, REAL4 = (os.path.join(DIAG, *p) for p in (("r169", "universe.json"), ("r169", "by_year.json"), ("r175", "universe.json"), ("r140", "universe.json"))); STORE = os.path.join(UD, "r169rows.npz"); B = {}; G = {}; POOLS = {}
WN = {"true": "the world where the model is true", "planted": "the planted world"}; WF = {"true": "model_true", "planted": "planted"}; resfile = lambda w, s: os.path.join(OUTD, "%s_seed%d%s.json" % (WF[w], s, TAG)); rowfile = lambda w, s: os.path.join(RWD, "r170rows_%s_seed%d%s.npz" % (WF[w], s, TAG)); COLL = os.path.join(OUTD, "universe%s.json" % TAG); MANI = os.path.join(OUTD, "seeds%s.json" % TAG)
G0, M0, ML, TRUE, TS = "GARCH-t", "the model without a leverage term, estimated on the simulated returns", "the model with a leverage term, estimated on the simulated returns", "the true quantile", "the true scale"
NM = {"g": G0, "e": ML, "o": TRUE}; PF = {"g": G0, "e": ML, "o": TS}; TN = {"g": "trees on GARCH-t's scale", "e": "trees on the scale of the model with a leverage term, estimated on the simulated returns", "o": "trees on the true scale"}; TGC = TN["g"] + ", calendar inputs"; EV, PQ, RQ = ", extreme-value tail by stock", ", one pooled quantile", ", the rule and one pooled quantile"
ST3 = "(statistic on daily means, statistic on daily sums)"; GK = "gain over GARCH-t, pct of its loss " + ST3; BK = "breach, pct"; LK = "the ladder on each scale: points of GARCH-t's loss " + ST3 + ", by kind of day and, for all days, by period"; CK = "what the calendar inputs add to the trees on GARCH-t's scale: points of GARCH-t's loss " + ST3
SH = "share of the trees' gain over one pooled quantile that the rule reproduces, pct"; PAIR = "trees ahead of the rule with one pooled quantile"; NOBIG = "all days, without the 1% of stocks where GARCH-t's loss is largest"; DAYS = ("all days", "reaction days", "day after", "ordinary days"); AY, CR, OC, BP = "all years", "the crash (February to April 2020)", "outside the crash", "all days, by period"
PP = "the pair on each scale (the trees ahead of the rule with one pooled quantile on the same scale), every kind of day by every period: points of GARCH-t's loss " + ST3; PI = "the pair on each scale: 5th and 95th percentile of a circular block bootstrap over days (63 days, 2,000 draws, seed 0), points"
VT = "each forecast ahead of the true quantile: points of GARCH-t's loss " + ST3 + "; negative: behind it, which is what the forecast's estimation and what it leaves out cost"; OP = "other pairs, the first ahead of the second: points of GARCH-t's loss " + ST3
SK = "log of a forecast standard deviation over the true one, scored days, by kind of day"; PK = "the cost and what is taken back: the estimated model with a leverage term behind the true quantile, and the gain over that model of the trees on its scale and of the rule with one pooled quantile on its scale, points of GARCH-t's loss, by kind of day"; PC, PT_, PR_, ST_, SR_ = "cost", "taken back by the trees", "taken back by the rule", "share taken back by the trees, pct", "share taken back by the rule, pct"
LOWK = "simulated returns below -100% on scored days: count, and the share of GARCH-t's loss on those rows, pct"; BIGK = "share of GARCH-t's loss in the 1% of stocks where it is largest, pct"; CELLT = (GK, CK, LK, PP, VT, OP); SM, SS = "statistic on daily means, by seed", "statistic on daily sums, by seed"
RMS = "real minus simulated: the difference, its standard error (the real figure's from daily sums and that of the simulated mean), the difference over that standard error"; ONE = "spread of one more simulated draw around the simulated mean, sd sqrt(1 + 1/K)"; FPK = "fingerprints (SHA-1) of the estimation rows that each pooled fit saw: inputs, target"; TIMK = "the experiment on timing"; SAMEK = "the planted world and the world where the model is true have the same level of ordinary variance in this draw"
GK9, LK9 = "gain over GARCH-t, pct of its loss (Diebold-Mariano)", "the ladder on each scale: points of GARCH-t's loss (Diebold-Mariano), by kind of day"; P75, E75 = "the pair (trees less the rule): points, statistic on daily means, statistic on daily sums", "E. standard error of the pair from daily sums, points, and the lead detected with 80% power at the 5% level (2.8 standard errors): all days; outside the crash"   # key names of the result files of r169 and r175
RL = {G0: G0, ML: "the model with a leverage term"}   # a scale here -> its counterpart in r169's result file
RN = {**{G0 + s: G0 + s for s in (EV, PQ, RQ)}, TN["g"]: TN["g"], M0: "the model", ML: RL[ML], **{ML + s: RL[ML] + s for s in (EV, PQ, RQ)}, TN["e"]: "trees on the scale of the model with a leverage term"}   # a forecast here -> its counterpart in r169's result file
ROWK = lambda k: k == "y" or k.startswith(("s_", "f_", "zq_"))   # the stored arrays that hold one number per scored row; every other stored array is an estimate
def unwritten():   # what the author still has to write in the header of this file
    with open(os.path.abspath(__file__), encoding="utf-8") as fh: H = [l.strip() for l in fh if l.startswith("#")]
    n = sum(MARK[1] in l for l in H); return (["the PREDICTIONS line is still the unwritten one"] if "# " + MARK[0] in H else []) + (["%d header line(s) are still marked for the author to complete" % n] if n else [])
def others(full):   # other python processes that run a script of tools/ named r<number>_...; with full, only those of r169 to r179 that run without their R<number>_MAXN, which is a full run. Script name -> process numbers (read from /proc; none where there is no /proc)
    out = {}
    for p in (os.listdir("/proc") if os.path.isdir("/proc") else []):
        if not p.isdigit() or int(p) == os.getpid(): continue
        try: c = open("/proc/%s/cmdline" % p, "rb").read().decode("utf8", "replace").split("\0"); par = int(open("/proc/%s/stat" % p).read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError): continue
        if "python" not in os.path.basename(c[0]) or par == os.getpid(): continue
        for a_ in c[1:]:
            m = re.search(r"(?:^|/)r(\d{2,3})_\w+\.py$", a_)
            if not m: continue
            n = int(m.group(1))
            if full:
                if not 169 <= n <= 179: break
                try: env = open("/proc/%s/environ" % p, "rb").read().decode("utf8", "replace").split("\0")
                except OSError: env = []   # its environment cannot be read: counted as a full run
                if any(e.startswith("R%d_MAXN=" % n) and e.split("=", 1)[1].strip() not in ("", "0") for e in env): break
            out.setdefault(os.path.basename(a_), []).append(int(p)); break
    return out
def memavail():   # memory available, GB (infinite where it cannot be read)
    try: return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable:")) / 1048576.0
    except Exception: return float("inf")
def treeworkers():   # eight tree fits at once on a machine that is otherwise free; four while another run of tools/ is alive or less than 16 GB of memory is available
    if os.environ.get("R170_TREE_WORKERS"): return max(1, min(NW, int(os.environ["R170_TREE_WORKERS"])))
    return min(NW, 4 if others(False) or memavail() < 16.0 else 8)
def nw(s):   # a daily series' mean over its standard error, Bartlett weights on ten lags (r124's convention); None on fewer than twelve days
    if len(s) < 12: return None
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
def lrse(s):   # the long-run standard error of the SUM of a daily series, the same weights
    x = s - s.mean(); v = np.mean(x * x)
    for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
    return math.sqrt(max(v, 0.0) * len(s))
def counts(nd):   # the circular block bootstrap over days: for each draw, how often each scored day is drawn
    blk = min(BLOCK, nd); rng = np.random.default_rng(0); st = rng.integers(0, nd, size=(NBOOT, int(math.ceil(nd / blk)))); bi = ((st[:, :, None] + np.arange(blk)[None, None, :]) % nd).reshape(NBOOT, -1)[:, :nd]; return np.stack([np.bincount(r, minlength=nd) for r in bi]).astype(float)
def capmean(nu, cap):   # E[min(eps^2, cap^2)] for a Student-t with nu degrees of freedom scaled to unit variance, in closed form: T^2 / (nu + T^2) is Beta(1/2, nu/2)
    b0 = cap * cap / (nu - 2.0 + cap * cap); return float(special.betainc(1.5, 0.5 * nu - 1.0, b0) + cap * cap * (1.0 - special.betainc(0.5, 0.5 * nu, b0)))
def capquad(nu, cap):   # the same by numerical integration, for the check
    s = math.sqrt((nu - 2.0) / nu); return 1.0 - 2.0 * integrate.quad(lambda x: (x * x - cap * cap) * stats.t.pdf(x / s, nu) / s, cap, np.inf)[0]
def daily(job):   # one stock under the truth: its innovations (Student-t with unit variance) and its ordinary variance. cap: the planted world's limit on the standardised shock in the recursion (0: none) and k the mean of the capped squared shock; with a cap, also the truth's recursion without the cap run on the same returns (hm) and the world where the model is true on the same draws (ht)
    i, n, par, h0, seed, cap, k = job; mu, om, al, be, nu, de = (float(x) for x in par); eps = np.random.default_rng([170, seed, i]).standard_t(nu, n) * math.sqrt((nu - 2.0) / nu); e2 = eps * eps; w = al + de * (eps < 0); g0 = (w * e2 + be).tolist(); g = (w * np.minimum(e2, cap * cap) / k + be).tolist() if cap else g0; h = np.empty(n); c = float(h0); hm = ht = None
    for t in range(n): h[t] = c; c = om + g[t] * c
    if cap:
        u = (w * e2 * h).tolist(); hm = np.empty(n); c = float(h0)
        for t in range(n): hm[t] = c; c = om + u[t] + be * c
        ht = np.empty(n); c = float(h0)
        for t in range(n): ht[t] = c; c = om + g0[t] * c
    return i, eps, h, hm, ht
def announce(hr, er, nur, f, gs, hbar, th, a, b, gam, lam, given=None):   # r127's announcement clock run forward as the truth, date by date. hr, er, nur, f: the ordinary variance, the innovation, the degrees of freedom and the firm on the reaction rows in date order; gs: where each date starts. given: a path of the common level to use in place of the clock's own
    j = th * hbar.astype(float); m = 1.0 if given is None else float(given[0]); J = np.empty(len(hr)); md = np.empty(len(gs))
    for g in range(len(gs) - 1):
        k = slice(gs[g], gs[g + 1]); fk = f[k]; gg = (hr[k] / hbar[fk]) ** gam; md[g] = m; J[k] = m * j[fk] * gg; z2 = er[k] ** 2; x = (hr[k] + J[k]) * z2 - hr[k]; j[fk] = np.maximum((1.0 - a - b) * th * hbar[fk] + a * x / (m * gg) + b * j[fk], 0.0)
        if given is not None: m = float(given[g + 1])
        elif lam > 0.0: m = min(max(m * (1.0 + (1.0 - (1.0 - lam) ** len(z2)) * (float(np.mean((nur[k] + 1.0) * z2 / (nur[k] - 2.0 + z2))) - 1.0)), MLO), MHI)
    md[-1] = m; return J, md
def garch(i):   # GARCH-t as in r116, fitted on the rows before 2016. After 2015 the fitted recursion is continued from the last fitted variance with the fitted numbers, so that nothing of 2016 or later is behind any value before it; the library's filter with fixed numbers centres its start variance on the mean of the whole series and is run only to report how far it is from the continued recursion
    m = slice(G["S"][i], G["S"][i + 1]); y = G["y"][m]; n = len(y); ne = int((~G["te"][m]).sum())
    try:
        fit = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False); pr = fit.params; mu_, om, al, be = (float(pr[k]) for k in ("mu", "omega", "alpha[1]", "beta[1]")); s2 = np.empty(n); s2[:ne] = np.asarray(fit.conditional_volatility, float) ** 2; e2 = ((y - mu_) ** 2).tolist(); c = float(s2[ne - 1])
        for t in range(ne, n): c = om + al * e2[t - 1] + be * c; s2[t] = c
        lib = np.array(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility, float); sig = np.sqrt(s2); return i, (sig, mu_, float(pr["nu"]), al, be, om, float(np.max(np.abs(sig[ne:] / lib[ne:] - 1.0))) if n > ne else 0.0)
    except Exception as e: return i, "failed: %s" % str(e)[:100]
def feat(i):   # the trees' five inputs and the standardised return on each scale; the three calendar inputs as in r140
    m = slice(G["S"][i], G["S"][i + 1]); y = G["y"][m]; n = len(y); r0 = G["typ"][m] == 0; last = np.maximum.accumulate(np.where(r0, np.arange(n), -1)); lastp = np.concatenate([[-1], last[:-1]]); ds = np.minimum(np.where(lastp >= 0, np.arange(n) - lastp, 63), 63); o = {"cal": np.column_stack([r0, G["typ"][m] == 1, ds]).astype(np.float32)}
    for lab, (mu_, sc) in G["SC"].items(): df = C.feats(y, sc[m], mu_[m]); o[lab] = np.column_stack([df[C.ZX].values, df["z"].values]).astype(np.float32)
    return o
def tail(job): key, z = job; return key, E5.gpd(z)
def fit_job(a):   # one pooled tree fit: its quantile on the scored rows, its fingerprint (its fitted values on every PROBE-th estimation row) and the boosting iterations it used
    key, t = a; X, z, Xte = POOLS[key]; h = HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **C.HGB).fit(X, z); return key, t, h.predict(Xte).astype(np.float32), h.predict(X[::PROBE]).astype(np.float32), int(h.n_iter_)
def load(numbers=True):   # the rows of r116 and, with numbers, the truth's numbers: the model with a leverage term as estimated on the real returns
    if not os.path.exists(os.path.join(UD, "r116rows.npz")): lg("the rows of r116 were not found (data/panels/crsp_universe/r116rows.npz): nothing can be run without them"); sys.exit(1)
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y = Z["y"].astype(float)
    if MAXN: keep = nid < MAXN; nid, dd, typ, te, y = (x[keep] for x in (nid, dd, typ, te, y))
    nid = nid.astype(np.int64); typ = np.ascontiguousarray(typ.astype(np.int8)); y = np.ascontiguousarray(y); cut = np.r_[0, np.flatnonzero(np.diff(nid)) + 1, len(nid)]; N = int(nid.max()) + 1; r0 = typ == 0; rr = np.flatnonzero(r0); rs = rr[np.argsort(dd[rr], kind="stable")]; gd, gs0 = np.unique(dd[rs], return_index=True); gs = np.concatenate([gs0, [len(rs)]]); assert int(typ.min()) >= 0 and int(typ.max()) <= 2
    B.update(nid=nid, dd=dd, typ=typ, te=te, cut=cut, N=N, rs=rs, gs=gs, n=len(y))   # rs, gs: the reaction rows in date order and where each date starts, as r127's clock orders them
    nidt, typt = nid[te], typ[te]; days, dpos = np.unique(dd[te], return_inverse=True); nd = len(days); dayd = days.astype("datetime64[D]"); crash = (dayd >= np.datetime64("2020-02-01")) & (dayd <= np.datetime64("2020-04-30")); yrd = dayd.astype("datetime64[Y]").astype(int) + 1970; kidx = dpos * 3 + typt; pre = ~te; y2 = y * y; per = lambda m_: (np.bincount(nid, weights=y2 * m_, minlength=N), np.bincount(nid, weights=m_.astype(float), minlength=N))
    B.update(nidt=nidt, typt=typt, nt=len(nidt), dpos=dpos, nd=nd, kidx=kidx, ck=np.bincount(kidx, minlength=nd * 3).reshape(nd, 3).astype(float), PER=[(CR, crash), (OC, ~crash)] + [(str(k), yrd == k) for k in sorted(set(yrd.tolist()))], first=np.flatnonzero(dpos == 0), perm=np.random.default_rng(170).permutation(len(nidt)), CN=counts(nd), y2=(per(pre), per(te)))   # the scored rows by day and kind of day; the periods as sets of days; the rows of the first scored date; the code test's permutation; the bootstrap's draws; the real returns' squares by stock
    if not numbers: return
    ALIB = C7._lib(); Clock, gd7, nrs = C7.clock_factory(ALIB, y, nid, dd, typ, te, MLO, MHI); assert np.array_equal(gd, gd7) and nrs == len(rs); K9 = None
    if FULL and os.path.exists(STORE):
        try: K9 = np.load(STORE); vL, hL, muL, nuL = (K9[k].astype(np.float32) for k in ("vL", "hL", "muL", "nuL")); PAR = K9["clockL"].astype(float); k5 = float(K9["k5L"][0]); p5 = [float(x) for x in K9["p5L"]]; src = "read from the rows stored by r169"
        except Exception as ex: K9 = None; lg("the rows stored by r169 are there and could not be read (%s): the truth is estimated here instead" % str(ex)[:100])
    if K9 is None:
        if FULL: lg("the rows stored by r169 were not found: the truth is estimated here by r157's routine")
        with Pool(NW) as pool: S0 = L7.routine((y, typ, te, nid, cut), Clock, False, None, pool); S1 = L7.routine((y, typ, te, nid, cut), Clock, True, S0["X"], pool)
        if FULL and os.path.exists(os.path.join(UD, "r157rows.npz")):
            K7 = np.load(os.path.join(UD, "r157rows.npz"))
            for li, a in enumerate(AL): dev = float(np.quantile(np.abs((S1["mu"] + np.sqrt(S1["v"]) * M.tq(a, S1["nu"]))[te] / K7["lev_%d" % li].astype(float)[te] - 1), 0.999)); assert dev < 1e-3, "r157's stored forecast is not reproduced (%.5f)" % dev
            lg("r157's stored forecasts reproduced")
        vL, hL, muL, nuL = (np.asarray(S1[k]).astype(np.float32) for k in ("v", "h", "mu", "nu")); PAR = np.array(S1["X"]["S"], float); k5 = float(S1["k5"]); p5 = [float(x) for x in S1["p5"]]; src = "estimated in this run by r157's routine"; del S0, S1
    assert len(vL) == len(y) and PAR.shape == (N, 6) and np.allclose(PAR[nid, 0], muL, rtol=1e-4, atol=1e-5) and np.allclose(PAR[nid, 4], nuL, rtol=1e-4), "the stored rows are not the rows of these stocks"
    hL = hL.astype(float); Jr, _, md = Clock(hL, muL.astype(float), nuL.astype(float)).rows(p5); dev = float(np.quantile(np.abs((hL + Jr)[r0] / vL[r0].astype(float) - 1), 0.999)); assert dev < 1e-3, "the truth's announcement clock, run again on the real returns, does not give the stored variance (%.5f)" % dev
    c = float(np.exp(np.mean(np.log(np.repeat(md[:-1], np.diff(gs))[te[rs]])))); pers = PAR[:, 2] + 0.5 * PAR[:, 5] + PAR[:, 3]
    B.update(ALIB=ALIB, PAR=PAR, p5=p5, k5=k5, h0=hL[cut[:-1]].copy(), hL=hL, md=md, c=c, src=src, mult=[R(np.median(vL[r0 & m_].astype(float) / hL[r0 & m_])) for m_ in (~te, te)], numbers={"source": src, "daily clock, medians over stocks: alpha, leverage term, beta, nu": [R(np.median(PAR[:, j])) for j in (2, 5, 3, 4)], "leverage term positive, pct of stocks": R(100 * np.mean(PAR[:, 5] > 0), 1), "announcement clock on the real returns (theta, phi, rho, gamma, lambda, kappa_1)": [R(x, 4) for x in p5] + [R(k5)],
        "stocks with alpha + delta / 2 + beta of 0.999 or more, and with nu under 3": [int((pers >= 0.999).sum()), int((PAR[:, 4] < 3).sum())], "the common level of the real fit: geometric mean over the reaction days of 2016-2024 (the constant c), and on the last reaction date": [R(c), R(md[-1])], "the common level in the truth": {"constant": "held at c (lambda = 0, theta times c)", "own": "the estimated rule, started at one", "given": "the real fit's path"}[LEVEL]})
    lg("the truth (%s): %d stocks, %d stock-days, %d scored, %d reaction days on %d dates; real common level over 2016-2024 %.3f; the level in the truth: %s" % (src, N, len(y), int(te.sum()), len(rs), len(gd), c, LEVEL))
def truth(world, seed, cap=None):   # one world's simulated returns, their true variance and its parts, and what describes the draw without any forecast. cap: a cap other than PLANT_CAP (the `size` mode)
    nid, typ, te, cut, rs, gs, PAR, N = (B[k] for k in ("nid", "typ", "te", "cut", "rs", "gs", "PAR", "N")); cap = (PLANT_CAP if cap is None else float(cap)) if world == "planted" else 0.0; r0 = typ == 0; r1 = typ == 1; ro = typ == 2; pre = ~te; km = np.array([capmean(PAR[i, 4], cap) for i in range(N)]) if cap else np.ones(N); jobs = [(i, int(e - s), PAR[i], B["h0"][i], seed, cap, float(km[i])) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:]))]
    with Pool(NW) as pool: res = pool.map(daily, jobs, chunksize=8)
    eps = np.concatenate([r[1] for r in res]); h = np.concatenate([r[2] for r in res]); hm, ht = (np.concatenate([r[j] for r in res]) for j in (3, 4)) if cap else (None, None); again = bool(np.array_equal(daily(jobs[0])[1], res[0][1])); del res
    hbar = pd.Series(np.where(ro & pre, h, np.nan)).groupby(nid).mean().values; th, a, b, gam, lam = B["p5"]; mu = PAR[nid, 0]; nu = PAR[nid, 4]
    if LEVEL == "constant": th, lam = th * B["c"], 0.0
    J, md = announce(h[rs], eps[rs], nu[rs], nid[rs], gs, hbar, th, a, b, gam, lam, B["md"] if LEVEL == "given" else None); Jr = np.zeros(len(h)); Jr[rs] = J; v = np.where(r0, h + Jr, np.where(r1, B["k5"] * h, h)); y = np.ascontiguousarray(mu + np.sqrt(v) * eps)
    assert np.isfinite(y).all() and np.isfinite(v).all() and (v > 0).all(), "a simulated return or variance is not finite"
    sm = v / h; rat = lambda m_: R(np.median(pd.Series(h[m_]).groupby(nid[m_]).median().values / pd.Series(B["hL"][m_]).groupby(nid[m_]).median().values)); y2 = y * y; s2 = [np.bincount(nid, weights=y2 * m_, minlength=N) for m_ in (pre, te)]; rel = (s2[1] / B["y2"][1][1]) / (B["y2"][1][0] / B["y2"][1][1]); top = lambda x: R(100 * np.sort(x)[-max(1, int(round(0.01 * N))):].sum() / x.sum(), 1)
    D = {"seed": seed, "simulated returns below -100%, count: all days, scored days": [int((y < -100.0).sum()), int((y[te] < -100.0).sum())], "the true variance multiple on reaction days, median: before 2016, in 2016-2024": [R(np.median(sm[r0 & pre])), R(np.median(sm[r0 & te]))], "the same in the real fit": B["mult"],
         "the common level in the truth: on the first reaction date, on the last": [R(md[0], 4), R(md[-1], 4)], "the stock's median simulated ordinary variance over the median of the real fit's, median over stocks: before 2016, in 2016-2024": [rat(pre), rat(te)],
         "pooled mean of squared returns, simulated over real: before 2016, in 2016-2024": [R(s2[j].sum() / B["y2"][j][0].sum()) for j in (0, 1)], "a stock's mean squared return in 2016-2024, simulated over real: median, 99th percentile and largest over stocks": [R(np.median(rel)), R(np.quantile(rel, 0.99), 2), R(rel.max(), 2)], "share of the squared returns of 2016-2024 in the 1% of stocks where it is largest, pct: simulated, real": [top(s2[1]), top(B["y2"][1][0])]}
    if cap:
        mo = lambda x, m_: np.bincount(nid[m_], weights=x[m_], minlength=N) / np.maximum(np.bincount(nid[m_], minlength=N), 1); rr = [mo(h, ro & m_) / mo(ht, ro & m_) for m_ in (pre, te)]; gbar = float(np.mean(np.minimum(eps * eps, cap * cap) / km[nid])); same = bool(all(0.9 <= float(np.median(x)) <= 1.1 for x in rr) and abs(gbar - 1.0) < 0.01)
        D["the planted departure"] = {"PLANT_CAP": cap, "share of days with a standardised shock beyond it, pct": R(100 * np.mean(np.abs(eps) > cap), 2), "mean of the capped squared shock, closed form from the stock's nu: 10th, 50th and 90th percentile over stocks": [R(x) for x in np.quantile(km, [0.1, 0.5, 0.9])], "the capped squared shock divided by its mean: its average over all simulated stock-days (one in expectation)": R(gbar, 4),
            "a stock's mean ordinary variance, the planted world over the world where the model is true on the same draws: 10th, 50th and 90th percentile over stocks, before 2016 and in 2016-2024": [[R(x) for x in np.quantile(q, [0.1, 0.5, 0.9])] for q in rr], "pooled mean ordinary variance, the same ratio: before 2016, in 2016-2024": [R(h[ro & m_].mean() / ht[ro & m_].mean()) for m_ in (pre, te)], "log of the ordinary variance, the planted world less the world where the model is true on the same draws, ordinary days: mean and standard deviation before 2016, in 2016-2024": [[R(np.mean(x)), R(np.std(x))] for x in (np.log(h / ht)[ro & m_] for m_ in (pre, te))], SAMEK + " (the median over stocks of the ratio of mean ordinary variances within 0.9 to 1.1 in both periods, and the average of the divided shock within 0.01 of one)": same,
            "log of the standard deviation from the recursion without the cap (the truth's numbers, this world's returns) over the true one, ordinary days: mean and root mean square before 2016, in 2016-2024": [[R(np.mean(x), 4), R(math.sqrt(np.mean(x * x)), 4)] for x in (0.5 * np.log(hm / h)[ro & m_] for m_ in (pre, te))]}
    return dict(y=y, v=v, h=h, J=Jr, md=md, mu=mu, nu=nu, hbar=hbar, p=(th, a, b, gam, lam), again=again, cap=cap, D=D)
def checks(W):   # the simulated variance is what the estimation code's own filters give on the simulated returns with the truth's numbers
    nid, dd, typ, te, cut, rs, PAR = (B[k] for k in ("nid", "dd", "typ", "te", "cut", "rs", "PAR")); o = {"the same seed gives the same draw": W["again"]}
    if not W["cap"]: o["r157's filter on the simulated returns with the truth's numbers gives the simulated variance"] = all(np.allclose(np.concatenate(L7.gjfilt(np.ascontiguousarray(W["y"][s:e] - PAR[i, 0]), np.ascontiguousarray(typ[s:e]), np.ascontiguousarray(W["J"][s:e]), PAR[i, 1], PAR[i, 2], PAR[i, 5], PAR[i, 3], B["k5"], -1.0, B["h0"][i])), np.r_[W["h"][s:e], W["v"][s:e]], rtol=1e-8) for i, (s, e) in enumerate(zip(cut[:-1], cut[1:])))
    else: o["the mean of the capped squared shock in closed form equals numerical integration at the smallest, the median and the largest nu"] = bool(all(abs(capmean(x, W["cap"]) - capquad(x, W["cap"])) < 1e-7 for x in np.quantile(PAR[:, 4], [0.0, 0.5, 1.0])))
    if LEVEL != "given": Clock, _, _ = C7.clock_factory(B["ALIB"], W["y"], nid, dd, typ, te, MLO, MHI); J, md = Clock(W["h"], W["mu"], W["nu"]).path(*W["p"]); o["r127's announcement clock on the simulated returns with the truth's numbers gives the simulated announcement variance"] = bool(np.allclose(J, W["J"][rs], rtol=1e-8) and np.allclose(md, W["md"], rtol=1e-8))
    return o
def forecasts(ys, W):   # every forecast on one set of simulated returns, as the rows that scoring needs, together with every estimate behind them. W: the truth's mean, variance and degrees of freedom by row, used only for the scale that no forecaster has
    nid, dd, typ, te, cut, N = (B[k] for k in ("nid", "dd", "typ", "te", "cut", "N")); pre = ~te; SE = list(zip(cut[:-1], cut[1:])); first = cut[:-1]; G.clear(); POOLS.clear(); G.update(S=cut, y=ys, te=te, typ=typ)
    with Pool(NW) as pool: res = pool.map(garch, range(N), chunksize=4)   # (i) GARCH-t on the simulated returns
    bad = [(i, r) for i, r in res if isinstance(r, str)]; assert not bad, "GARCH-t failed for %d stocks, e.g. %s" % (len(bad), bad[:3]); sig = np.concatenate([r[0] for i, r in res]).astype(float); gpar = np.array([r[1:6] for i, r in res], float); mu0, nu0 = gpar[nid, 0], gpar[nid, 1]; GM = {"alpha": R(np.median(gpar[:, 2])), "beta": R(np.median(gpar[:, 3])), "nu": R(np.median(gpar[:, 1]))}; gdev = float(max(r[6] for i, r in res)); del res
    assert len(sig) == len(ys) and np.isfinite(sig).all() and (sig > 0).all() and (nu0 > 2).all(), "a GARCH-t volatility is not finite"; lg("  GARCH-t fitted to the simulated returns of %d stocks" % N)
    Ds = (ys, typ, te, nid, cut); ClockS, gd, nrs = C7.clock_factory(B["ALIB"], ys, nid, dd, typ, te, MLO, MHI)   # (iii) the conventional model estimated again: leverage term fixed at zero, then free
    with Pool(NW) as pool: E0 = L7.routine(Ds, ClockS, False, None, pool); E1 = L7.routine(Ds, ClockS, True, E0["X"], pool)
    lg("  the model estimated again on the simulated returns, without and with the leverage term"); sE0 = np.sqrt(E0["v"]); sE = np.sqrt(E1["v"]); sT = np.sqrt(W["v"]); par_e = np.array(E1["X"]["S"], float); par_e0 = np.array(E0["X"]["S"], float)
    for E_ in (E0, E1): [E_.pop(k) for k in ("firm", "X", "h", "v")]
    SCL = {"g": (mu0, sig, nu0), "e": (E1["mu"], sE, E1["nu"]), "o": (W["mu"], sT, W["nu"])}; G.update(SC={k: (v[0], v[1]) for k, v in SCL.items()})
    with Pool(NW) as pool: res = pool.map(feat, range(N), chunksize=4)
    FE = {lab: np.concatenate([o[lab] for o in res]) for lab in SCL}; CAL = np.concatenate([o["cal"] for o in res]); del res; RU = {}; ZS_ = {}; OKP = {}; sha = lambda x: hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest(); FP = {}
    for lab in SCL:   # (v) the rule of r169 on each scale: one least-squares regression of log|z| on the trees' five inputs, rows before 2016
        F = FE[lab]; X5, z = F[:, :5], F[:, 5].astype(float); fin = np.isfinite(F).all(1); ok = fin & pre; lbar = float(X5[ok, 0].astype(float).mean()); Dm = W9.design(np.where(fin[:, None], X5, 0.0), lbar); lz = np.log(np.maximum(np.abs(z), W9.FLOOR)); b = np.linalg.lstsq(Dm[ok], lz[ok], rcond=None)[0]; f = np.where(fin, Dm @ b, np.nan); cen = float(f[ok].mean()); f = np.where(fin, f - cen, 0.0)
        RU[lab] = dict(b=b, f=f, rc=np.array([lbar, cen]), miss=int((te & ~fin).sum())); ZS_[lab] = z; OKP[lab] = ok; POOLS[lab] = (X5[ok], F[ok, 5], X5[te]); FP[PF[lab]] = [sha(POOLS[lab][0]), sha(POOLS[lab][1])]
        if lab == "g": XC = np.hstack([X5, CAL]); POOLS["gcal"] = (XC[ok], F[ok, 5], XC[te]); FP[TGC] = [sha(POOLS["gcal"][0]), sha(POOLS["gcal"][1])]; del XC
    del FE, CAL; jobs = [((lab, i), ZS_[lab][s:e][pre[s:e]]) for lab in SCL for i, (s, e) in enumerate(SE)]
    with Pool(NW) as pool: TL = dict(pool.map(tail, jobs, chunksize=32))
    PT = {lab: np.array([TL[(lab, i)] for i in range(N)]) for lab in SCL}; del jobs, TL; lg("  inputs built, the rule and the extreme-value tails fitted on three scales"); NT = treeworkers(); TK = ("g", "gcal", "e", "o")
    with Pool(NT) as pool: fitted = pool.map(fit_job, [(k, t) for k in TK for t in AL], chunksize=1)   # (ii), (iv), (vi) the trees: r140's settings, one pooled fit per scale and level
    ZQ = {(k, t): q for k, t, q, p, it in fitted}; TP = {(k, t): p for k, t, q, p, it in fitted}; NIT = {(k, t): it for k, t, q, p, it in fitted}; del fitted; POOLS.clear(); lg("  trees fitted (%d at a time)" % NT); f32 = lambda x: np.asarray(x)[te].astype(np.float32); qs = lambda fn: np.array([[fn(lab, a) for a in AL] for lab in SCL])
    RW = dict(y=f32(ys), s_g=f32(sig), s_e=f32(sE), s_e0=f32(sE0), s_o=f32(sT), mu_g=mu0[first], nu_g=nu0[first], mu_e=E1["mu"][first], nu_e=E1["nu"][first], mu_e0=E0["mu"][first], nu_e0=E0["nu"][first], mu_o=W["mu"][first], nu_o=W["nu"][first], **{"f_" + l: f32(RU[l]["f"]) for l in SCL}, **{"PT_" + l: PT[l] for l in SCL},
              qP=qs(lambda l, a: float(np.quantile(ZS_[l][OKP[l]], a))), qR=qs(lambda l, a: float(np.quantile((ZS_[l] / np.exp(RU[l]["f"]))[OKP[l]], a))), **{"zq_%s_%d" % (k, li): ZQ[(k, a)] for k in TK for li, a in enumerate(AL)},
              **{"tp_%s_%d" % (k, li): TP[(k, a)] for k in TK for li, a in enumerate(AL)}, **{"b_" + l: RU[l]["b"] for l in SCL}, **{"rc_" + l: RU[l]["rc"] for l in SCL}, gpar=gpar, par_e=par_e, par_e0=par_e0, clock_e=np.array(list(E1["p5"]) + [E1["k5"]], float), clock_e0=np.array(list(E0["p5"]) + [E0["k5"]], float))   # from tp_ on: the estimates (the trees' fingerprints, the rule's seven numbers with its two centrings, every clock's numbers)
    INFO = {"stock-days before 2016 in the pooled fits": {PF[l]: int(OKP[l].sum()) for l in SCL}, "scored rows where an input is missing (the rule is switched off there)": {PF[l]: RU[l]["miss"] for l in SCL}, "the rule's coefficients": {PF[l]: {W9.RULE[j]: R(RU[l]["b"][j], 4) for j in range(7)} for l in SCL},
            "daily clock, medians over stocks": {"estimated on the simulated returns with the leverage term": E1["med"], "estimated on the simulated returns without it": E0["med"], "GARCH-t on the simulated returns": GM, "leverage term positive in the estimate, pct of stocks": E1["pos"]},
            "announcement clock (theta, phi, rho, gamma, lambda, kappa_1)": {"the truth": [R(x, 5) for x in W["p"]] + [R(B["k5"])], "estimated on the simulated returns with the leverage term": [R(x, 5) for x in E1["p5"]] + [R(E1["k5"])], "estimated on the simulated returns without it": [R(x, 5) for x in E0["p5"]] + [R(E0["k5"])]}, "kappa_1 of the pass before the last and of the last, with the leverage term": [R(E1["kD"]), R(E1["k5"])],
            "boosting iterations used by each tree fit, at 2.5%% and at 1%% (of %d; fewer would mean that the hold-out of a random tenth of the estimation rows stopped the fit)" % C.HGB["max_iter"]: {(TGC if k == "gcal" else TN[k]): [NIT[(k, a)] for a in AL] for k in TK}, "tree fits at a time": NT,
            "GARCH-t after 2015: largest relative difference between the fitted recursion continued and the library's filter with fixed numbers": gdev, FPK: FP}
    return RW, INFO
def experiment(W, RW, INFO):   # the experiment on timing: every return of the scored period is changed and everything is estimated again; whatever was estimated must be bit-identical, and so must every forecast for the first scored date
    te = B["te"]; y2 = W["y"].copy(); y2[te] = W["mu"][te] + (W["y"][te] - W["mu"][te]) * np.random.default_rng([170, 2016]).choice([-3.0, 0.2, 2.5], size=int(te.sum())); lg("  the experiment on timing: every simulated return of 2016-2024 changed, every forecast estimated again"); RW2, I2 = forecasts(y2, W); ft = B["first"]; rest = B["dpos"] > 0
    est = [k for k in RW if not ROWK(k)]; rows = [k for k in RW if ROWK(k) and k != "y"]; e_ = [k for k in est if not np.array_equal(RW[k], RW2[k])]; r_ = [k for k in rows if not np.array_equal(RW[k][ft], RW2[k][ft])]; mv = min(float(np.mean(RW[k][rest] != RW2[k][rest])) for k in rows if k != "s_o"); fp = INFO[FPK] == I2[FPK]; it = all(v == I2[k] for k, v in INFO.items() if k.startswith("boosting iterations"))
    return {"what was changed": "every simulated return of 2016-2024 (its surprise multiplied by -3, 0.2 or 2.5 at random); the returns before 2016 were left as they were", "arrays of estimates compared (per-stock numbers of every clock and of GARCH-t, tails by stock, pooled quantiles, the rule's numbers, the trees' fitted values on estimation rows)": len(est), "of them not bit-identical": e_, "the estimation rows of every pooled fit have the same fingerprint": bool(fp), "every tree fit used the same number of iterations": bool(it),
            "forecast arrays compared on the %d rows of the first scored date" % len(ft): len(rows), "of them not bit-identical there": r_, "share of the later scored rows that did change, smallest over the forecast arrays other than the true scale (the experiment has teeth where this is above zero)": R(mv, 3), "holds": bool(not e_ and not r_ and fp and it and mv > 0)}
def quantiles(RW, li, a):   # every forecast's quantile on the scored rows, from the stored rows of one world and seed
    nidt = B["nidt"]; S = {l: RW["s_" + l].astype(float) for l in ("g", "e", "e0", "o")}; mn = lambda l: (RW["mu_" + l][nidt], M.tq(a, np.asarray(RW["nu_" + l], float))[nidt]); zq = lambda k: RW["zq_%s_%d" % (k, li)].astype(float); Q = {}   # mn: the stock's mean and its Student-t quantile at unit variance, computed once per stock
    for j, lab in enumerate(("g", "e", "o")):
        mu_, tq_ = mn(lab); sc = S[lab]; p = PF[lab]
        Q[NM[lab]] = mu_ + sc * tq_; Q[p + EV] = mu_ + sc * RW["PT_" + lab][nidt, 4 + 2 * li]; Q[p + PQ] = mu_ + sc * RW["qP"][j, li]; Q[p + RQ] = mu_ + sc * np.exp(RW["f_" + lab].astype(float)) * RW["qR"][j, li]; Q[TN[lab]] = mu_ + sc * zq(lab)
        if lab == "g": Q[TGC] = mu_ + sc * zq("gcal"); m0, tq0 = mn("e0"); Q[M0] = m0 + S["e0"] * tq0
    return Q
def bykind(d): return np.bincount(B["kidx"], weights=d, minlength=B["nd"] * 3).reshape(B["nd"], 3)   # daily sums of a row-level series by kind of day (columns: reaction day, day after, ordinary day)
def cell(s, c, tot, sel=None, se=False):   # one figure with both statistics. s: daily sums of a loss difference over the rows of a subset; c: the subset's rows by day; sel: the days of a period (None: every scored day). The figure in points of GARCH-t's loss over all scored days; the statistic on daily means over the subset's rows in the period (r124's); the statistic on daily sums over all scored days, a day without such a row counting as zero (the test of the points); with se, the long-run standard error of the figure from those daily sums. The figure and its standard error are not rounded here: means over seeds, differences and ratios are formed from them, and they are rounded where the collected file prints them
    sel = np.ones(len(s), bool) if sel is None else sel; x = np.where(sel, s, 0.0); ok = sel & (c > 0); o = [float(100 * x.sum() / tot), nw(s[ok] / c[ok]), nw(x)]; return o + [float(lrse(100 * x / tot))] if se else o
def tables(Q, yt, a, se=False):   # every table whose forecasts are in Q (name -> quantile on the scored rows). The same code scores a simulated world and the real rows; se: with the standard error of each figure from daily sums
    nidt, typt, N, dpos, nd, ck, PER, CN = (B[k] for k in ("nidt", "typt", "N", "dpos", "nd", "ck", "PER", "CN")); L = {k: M.pin(yt, q, a) for k, q in Q.items()}; tot = float(L[G0].sum()); ls = np.bincount(nidt, weights=L[G0], minlength=N); big = np.argsort(ls)[-max(1, int(round(0.01 * N))):]; keepN = ~np.isin(nidt, big); cN = np.bincount(dpos, weights=keepN.astype(float), minlength=nd); ca = ck.sum(1); have = lambda *ks: all(k in L for k in ks)
    def series(k1, k2):   # k1 ahead of k2: daily sums of the loss of k2 less the loss of k1 by kind of day, and over the rows without the 1% of stocks
        d = L[k2] - L[k1]; dk = bykind(d); return (("all days", dk.sum(1), ca), ("reaction days", dk[:, 0], ck[:, 0]), ("day after", dk[:, 1], ck[:, 1]), ("ordinary days", dk[:, 2], ck[:, 2])), np.bincount(dpos, weights=np.where(keepN, d, 0.0), minlength=nd)
    def by(k1, k2): KS, sN = series(k1, k2); o = {g: cell(s, c, tot, None, se) for g, s, c in KS}; o[NOBIG] = cell(sN, cN, tot, None, se); o[BP] = {p: cell(KS[0][1], ca, tot, sel, se) for p, sel in PER}; return o
    def cross(k1, k2):   # the pair: every kind of day by every period, and the bootstrap's interval for all days and for ordinary days
        KS, _ = series(k1, k2); iv = lambda s, sel: [R(x) for x in np.quantile(CN @ (100 * (s if sel is None else np.where(sel, s, 0.0)) / tot), [0.05, 0.95])]
        return {g: {AY: cell(s, c, tot, None, se), **{p: cell(s, c, tot, sel, se) for p, sel in PER}} for g, s, c in KS}, {g: {AY: iv(s, None), **{p: iv(s, sel) for p, sel in PER[:2]}} for g, s, c in (KS[0], KS[3])}
    GRP = (("all days", np.ones(len(yt), bool)), ("reaction days", typt == 0), ("day after", typt == 1), ("ordinary days", typt == 2), (NOBIG, keepN)); sh = lambda x, c_: R(100 * x / c_, 1) if c_ > 0 else None; lo = yt < -100.0
    o = {"finite": bool(all(np.isfinite(q).all() for q in Q.values())), GK: {k: cell(bykind(L[G0] - L[k]).sum(1), ca, tot, None, se) for k in Q if k != G0}, BK: {k: {g: R(100 * (yt <= Q[k])[m_].mean(), 2) for g, m_ in GRP} for k in Q}, BIGK: R(100 * ls[big].sum() / tot, 2), LOWK: [int(lo.sum()), R(100 * L[G0][lo].sum() / tot, 3)]}; LAD = {}; PPo = {}; PIo = {}
    if have(TGC, TN["g"]): o[CK] = by(TGC, TN["g"])
    for lab in ("g", "e", "o"):
        p, n0, tn = PF[lab], NM[lab], TN[lab]; st = {"an extreme-value tail by stock in place of the scale's own quantile": (p + EV, n0), "one pooled quantile in place of the scale's own quantile": (p + PQ, n0), "the rule, one pooled quantile on both sides": (p + RQ, p + PQ), "trees ahead of the scale's own quantile": (tn, n0), "trees ahead of one pooled quantile": (tn, p + PQ), PAIR: (tn, p + RQ)}
        if not have(n0): continue
        LAD[p] = {s: by(k1, k2) for s, (k1, k2) in st.items() if have(k1, k2)}
        if have(tn, p + RQ): PPo[p], PIo[p] = cross(tn, p + RQ)
        if lab != "o" and have(tn, p + PQ, p + RQ): LAD[p][SH] = sh(float((L[p + PQ] - L[p + RQ]).sum()), float((L[p + PQ] - L[tn]).sum()))
    o[LK] = LAD; o[PP] = PPo; o[PI] = PIo; o[OP] = {"%s | %s" % (k1, k2): by(k1, k2) for k1, k2 in ((TGC, ML), (TGC, M0), (ML, M0), (TN["e"], TN["o"]), (TN["e"], TGC)) if have(k1, k2)}
    if have(TRUE): o[VT] = {k: by(k, TRUE) for k in Q if k != TRUE}
    if have(TRUE, ML, TN["e"], ML + RQ):
        o[PK] = {}
        for g, m_ in GRP: c_, t_, r_ = (float((L[ML] - L[k])[m_].sum()) for k in (TRUE, TN["e"], ML + RQ)); o[PK][g] = {PC: R(100 * c_ / tot, 3), PT_: R(100 * t_ / tot, 3), PR_: R(100 * r_ / tot, 3), ST_: sh(t_, c_), SR_: sh(r_, c_)}
    return o
def samestat(RW):   # the statistic on daily means as computed here against r124's routine, on one comparison and one kind of day
    te = B["te"]; a = AL[0]; Q = quantiles(RW, 0, a); yt = RW["y"].astype(float); d = M.pin(yt, Q[G0], a) - M.pin(yt, Q[TN["g"]], a); m_ = B["typt"] == 0; return bool(cell(bykind(d)[:, 0], B["ck"][:, 0], 1.0)[1] == T.dmf(B["dd"][te])(d, m_))
def score(RW, scramble=False):   # every table of one world and seed, from its stored rows and nothing else. scramble: the code test's switch; the scored returns are permuted across stock-days, so that the code runs and no number is a score
    typt = B["typt"]; yt = RW["y"].astype(float); assert len(yt) == B["nt"], "the stored rows are not the rows of these stocks"; S = {l: RW["s_" + l].astype(float) for l in ("g", "e", "e0", "o")}; so = S["o"]; GRP0 = tuple(zip(DAYS, (np.ones(len(yt), bool), typt == 0, typt == 1, typt == 2)))
    if scramble: yt = yt[B["perm"]]; so = so[B["perm"]]
    lr = lambda l, m_: np.log(S[l] / so)[m_]; out = {SK: {k: {g: {"mean": R(lr(l, m_).mean(), 4), "root mean square": R(math.sqrt(np.mean(lr(l, m_) ** 2)), 4)} for g, m_ in GRP0} for k, l in ((G0, "g"), (M0, "e0"), (ML, "e"))}}
    for li, a in enumerate(AL): out["level %g%%" % (100 * a)] = tables(quantiles(RW, li, a), yt, a)
    return out
def realside():   # the real rows as the same tables: the forecasts of r116, r127 and r169 on the 2016-2024 rows, rebuilt from the stored rows as r175 rebuilds them, with nothing fitted but the extreme-value tails by stock. Every figure comes with its long-run standard error from daily sums. In the code test the returns are permuted, as the simulated ones are
    fs = {k: os.path.join(UD, k + ".npz") for k in ("r116rows", "r127rows_wide", "r169rows")}; miss = [k for k, f in fs.items() if not os.path.exists(f)]
    if miss: lg("the real side was not built: %s not found under data/panels/crsp_universe/. Run `collect` again once the rows are there" % ", ".join(miss)); return None
    Z = np.load(fs["r116rows"], allow_pickle=True); W = np.load(fs["r127rows_wide"]); S9 = np.load(fs["r169rows"]); nidA, teA = Z["nid"].astype(np.int64), Z["te"]; preA = ~teA; yA = Z["y"].astype(float); keep = (nidA < MAXN) if MAXN else np.ones(len(yA), bool); m = teA & keep; kt = keep[teA]; assert int(m.sum()) == B["nt"] and np.array_equal(nidA[m], B["nidt"]), "the stored rows are not the rows of these stocks"
    SC = {"g": tuple(Z[k].astype(float) for k in ("mu", "sig", "nu")), "e0": (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float)), "e": (S9["muL"].astype(float), np.sqrt(S9["vL"].astype(float)), S9["nuL"].astype(float))}; cutA = np.r_[0, np.flatnonzero(np.diff(nidA)) + 1, len(nidA)]; N = B["N"]; ZA = {l: (yA - SC[l][0]) / SC[l][1] for l in ("g", "e")}
    with Pool(NW) as pool: TL = dict(pool.map(tail, [((l, i), ZA[l][cutA[i]:cutA[i + 1]][preA[cutA[i]:cutA[i + 1]]]) for l in ("g", "e") for i in range(N)], chunksize=32))
    yt = yA[m] if FULL else yA[m][B["perm"]]; nidt = B["nidt"]; out = {}; tqm = lambda a, nu_: (lambda u, inv: M.tq(a, u)[inv])(*np.unique(nu_[m], return_inverse=True))   # the Student-t quantile on the scored rows, computed once per distinct nu
    for li, a in enumerate(AL):
        Q = {}
        for lab, l9 in (("g", "g"), ("e", "L")):
            mu_, sc, nu_ = SC[lab]; f = S9["rule_" + l9].astype(float); z = ZA[lab]; okp = preA & (f != 0.0) & np.isfinite(z); qP = float(np.quantile(z[okp], a)); qR = float(np.quantile((z / np.exp(f))[okp], a)); p = PF[lab]; PTl = np.array([TL[(lab, i)] for i in range(N)])   # the pooled quantiles over ALL stocks, as in r169, also in the code test
            Q[NM[lab]] = mu_[m] + sc[m] * tqm(a, nu_); Q[p + EV] = mu_[m] + sc[m] * PTl[nidt, 4 + 2 * li]; Q[p + PQ] = (mu_ + sc * qP)[m]; Q[p + RQ] = (mu_ + sc * np.exp(f) * qR)[m]; Q[TN[lab]] = S9["q_%s_%d" % (l9, li)].astype(float)[kt]
            if lab == "g": m0, s0, n0 = SC["e0"]; Q[M0] = m0[m] + s0[m] * tqm(a, n0)
        out["level %g%%" % (100 * a)] = tables(Q, yt, a, se=True)
    lg("the real side built from the stored rows of r116, r127 and r169 (%d scored rows)" % len(yt)); return out
def reproduces(tab, r9, by, r75):   # one level of the real side against the result files of r169 and r175, wherever they print the same figure: how many numbers were compared, the largest differences, and the first that are outside two units of the last printed digit
    n = [0]; worst = [0.0, 0.0]; bad = []
    def cmp(path, mine, theirs, tol, j=0):
        if mine is None or theirs is None: return
        n[0] += 1; d = abs(float(mine) - float(theirs)); worst[j] = max(worst[j], d)
        if d > tol and len(bad) < 12: bad.append([path, mine, theirs])
    def both(path, c, t, tf=0.002): cmp(path, c[0], t[0], tf); cmp(path + ", statistic", c[1], t[1], 0.02, 1)
    if r9 is not None:
        for k, n9 in RN.items():
            if k in tab[GK] and n9 in r9[GK9]: both("gain of " + n9, tab[GK][k], r9[GK9][n9], 0.011)
        for k, n9 in {G0: G0, **RN}.items():
            for g in DAYS:
                if k in tab[BK] and n9 in r9[BK]: cmp("breach of %s, %s" % (n9, g), tab[BK][k][g], r9[BK][n9][g], 0.011)
        for sc, s9 in RL.items():
            for st, v in tab[LK].get(sc, {}).items():
                t9 = r9[LK9][s9].get(st)
                if st == SH: cmp("%s, %s" % (s9, st), v, t9, 0.11)
                elif isinstance(t9, dict): [both("%s, %s, %s" % (s9, st, g), v[g], t9[g]) for g in DAYS]
    for sc, s9 in RL.items():
        c = tab[PP].get(sc, {}).get("all days")
        if c is None: continue
        if by is not None: e = by[s9]; [both("the pair by period on %s, %s" % (s9, p), c[p], t) for p, t in ((AY, e["all years"]), (CR, e["February to April 2020"]), (OC, e["all but February to April 2020"]))]; [both("the pair on %s in %s" % (s9, y_), c[y_], t) for y_, t in e["by year"].items() if y_ in c]
        if r75 is not None:
            e = r75[s9]
            for p, p75 in ((AY, "all days"), (CR, "the crash"), (OC, "outside the crash")): t = e[P75][p75]; both("the pair on %s, %s (r175)" % (s9, p), c[p], t); cmp("the pair on %s, %s, statistic on daily sums (r175)" % (s9, p), c[p][2], t[2], 0.02, 1)
            t = e["A. combination"][E75]; cmp("standard error of the pair on %s, all days (r175)" % s9, c[AY][3], t[0][0], 0.0006); cmp("standard error of the pair on %s, outside the crash (r175)" % s9, c[OC][3], t[1][0], 0.0006)
    return {"numbers compared": n[0], "largest difference: a figure, a statistic": [R(worst[0], 4), R(worst[1], 4)], "outside two units of the last printed digit (the first twelve): what, here, there": bad, "holds": bool(n[0] > 0 and not bad)}
def gather(xs, cells=False, exact=False):   # one entry over the seeds: its mean, its standard deviation across seeds and each seed's value. In the tables of figures an entry is [figure, statistic on daily means, statistic on daily sums], the figure unrounded: the figure is gathered and the statistics are listed. exact: nothing is rounded, which is what `versus` computes from; otherwise the mean, the standard deviation and each seed's figure are rounded to four decimals, which is what the collected file prints
    if isinstance(xs[0], dict): return {k: gather([x[k] for x in xs], cells or k in CELLT, exact) for k in xs[0] if all(isinstance(x, dict) and k in x for x in xs)}
    r = float if exact else (lambda v: R(v, 4)); ms = lambda v: {"mean": r(np.mean(v)), "sd": r(np.std(v, ddof=1)) if len(v) > 1 else None, "by seed": v}
    if cells and all(isinstance(x, list) and len(x) >= 3 for x in xs): return {**ms([x[0] for x in xs]), "by seed": [r(x[0]) for x in xs], SM: [x[1] for x in xs], SS: [x[2] for x in xs]}
    return ms(xs) if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in xs) else {"by seed": xs}
def versus(rv, sg, sx):   # a real figure beside its simulated counterpart over the K seeds. rv: [figure, statistic on daily means, statistic on daily sums, standard error from daily sums], figure and standard error unrounded; a real figure whose rows are not stored has no standard error, and then no ratio is formed. sg: the simulated entry as it is printed; sx: the same entry unrounded, from which the difference, its standard error and their ratio are formed before anything is rounded
    K = len(sx["by seed"]); sd = sx.get("sd"); se = rv[3] if len(rv) > 3 else None; d = rv[0] - sx["mean"]; e1 = math.sqrt(se * se + sd * sd / K) if se and sd is not None else None
    return {"real": [R(rv[0], 4)] + list(rv[1:3]) + [None if v is None else R(v, 4) for v in rv[3:]], "simulated": sg, RMS: [R(d, 4), None if e1 is None else R(e1, 4), None if e1 is None else R(d / e1, 2)], ONE: None if sd is None else R(sd * math.sqrt(1.0 + 1.0 / K), 4)}
def beside(rt, GT, GX):   # the real tables beside the gathered simulated ones, entry by entry. GT: the simulated entries as printed; GX: the same unrounded
    if isinstance(rt, dict): o = {k: beside(v, GT[k], GX[k]) for k, v in rt.items() if isinstance(GT, dict) and k in GT}; return {k: v for k, v in o.items() if v is not None}
    if isinstance(rt, list) and isinstance(GT, dict) and "mean" in GT: return versus(rt, GT, GX)
    return {"real": rt, "simulated": GT}
def earlier(path, what, quiet=False):   # an earlier result file, or None with a message that says which file is missing or unreadable
    if not os.path.exists(path): quiet or lg("%s was not found (%s)" % (what, os.path.relpath(path, ROOT) if FULL else os.path.basename(path))); return None
    try: return json.load(open(path))
    except Exception as ex: lg("%s is there and could not be read as JSON (%s: %s)" % (what, os.path.basename(path), str(ex)[:100])); return None
def standin(real, res):   # for the code test only: stand-ins for the result files of r169, r175 and r140, built under their key names from the test's own (permuted) tables, so that the comparison code runs without a real result being read
    r9, by, r75, r4 = {}, {}, {}, {}
    for a in AL:
        lk = "level %g%%" % (100 * a); t = real[lk]; o = res[lk]; r9[lk] = {GK9: {n: t[GK][k][:2] for k, n in RN.items()}, BK: {n: t[BK][k] for k, n in {G0: G0, **RN}.items()}, LK9: {s9: {st: (v if st == SH else {g: v[g][:2] for g in DAYS}) for st, v in t[LK][sc].items()} for sc, s9 in RL.items()}}
        by[lk] = {s9: {"all years": t[PP][sc]["all days"][AY][:2], "February to April 2020": t[PP][sc]["all days"][CR][:2], "all but February to April 2020": t[PP][sc]["all days"][OC][:2], "by year": {p: t[PP][sc]["all days"][p][:2] for p, _ in B["PER"][2:]}} for sc, s9 in RL.items()}
        r75[lk] = {s9: {P75: {p75: t[PP][sc]["all days"][p][:3] for p, p75 in ((AY, "all days"), (CR, "the crash"), (OC, "outside the crash"))}, "A. combination": {E75: [[t[PP][sc]["all days"][p][3], None] for p in (AY, OC)]}} for sc, s9 in RL.items()}
        r4[str(a)] = {"gain over GARCH-t, all days, pct (DM)": {"trees": o[GK][TN["g"]][:2], "trees, calendar inputs": o[GK][TGC][:2]}, BK: {n: {"reaction days": o[BK][k]["reaction days"]} for k, n in ((G0, G0), (TN["g"], "trees"), (TGC, "trees, calendar inputs"))}, "calendar inputs, points of GARCH-t's loss (DM)": {"trees": o[CK]["all days"][:2]}}
    return r9, by, r75, r4
def pairrows(world, seed, li, a):   # from one world's stored rows: the row losses that (4) needs (GARCH-t, the estimated model with a leverage term, the rule with one pooled quantile and the trees on its scale, the true quantile), GARCH-t's loss over all scored days, the true quantile's loss by stock, and the 1% of stocks where GARCH-t's loss is largest in this world
    RW = np.load(rowfile(world, seed)); Q = quantiles(RW, li, a); yt = RW["y"].astype(float); yt = yt if FULL else yt[B["perm"]]; L = {k: M.pin(yt, Q[k], a) for k in (G0, ML, ML + RQ, TN["e"], TRUE)}; del Q; by = lambda k: np.bincount(B["nidt"], weights=L[k], minlength=B["N"])
    return dict(L=L, tot=float(L[G0].sum()), lt=by(TRUE), big=np.argsort(by(G0))[-max(1, int(round(0.01 * B["N"]))):])
def pairdays(W_, big, w=1.0):   # the daily sums by kind of day of the pair (the loss of the rule with one pooled quantile less the loss of the trees, both on the estimated model's scale), of the cost (the estimated model behind the true quantile) and of what the trees and the rule take back of it. W_: one world's row losses; big: the stocks left out of the last kind of day; w: a weight by scored row that multiplies every loss (one: the world as it is)
    L = W_["L"]; keepN = ~np.isin(B["nidt"], big)
    def ser(d): dk = bykind(d); return {"all days": dk.sum(1), "reaction days": dk[:, 0], "day after": dk[:, 1], "ordinary days": dk[:, 2], NOBIG: np.bincount(B["dpos"], weights=np.where(keepN, d, 0.0), minlength=B["nd"])}
    return dict(tot=W_["tot"], cnt=ser(np.ones(len(keepN))), pair=ser(w * (L[ML + RQ] - L[TN["e"]])), cost=ser(w * (L[ML] - L[TRUE])), trees=ser(w * (L[ML] - L[TN["e"]])), rule=ser(w * (L[ML] - L[ML + RQ])))
def power(seeds, li, a, rt, c3, GT, GP):   # comparison (4): what the planted departure does to the pair of (3), seed by seed, as the two worlds are and with every stock's weight held at its weight in the world where the model is true, with the real standard errors beside it; and, as description, the cost and the shares of it taken back
    KD = DAYS + (NOBIG,); PERS = ((AY, None),) + tuple(B["PER"]); per = lambda g: PERS if g != NOBIG else PERS[:1]; new = lambda: {g: {p: [] for p, _ in per(g)} for g in KD}; eff, efw, edf, su, sw, sd_ = (new() for _ in range(6)); lev = {g: [] for g in KD}; levw = {g: [] for g in KD}; exc = {g: {"excess cost, points": [], "share of the excess taken back by the trees, pct": [], "share of the excess taken back by the rule, pct": []} for g in KD}; den = []; nbig = []
    def put(E, S, g, x, c):   # one daily series of differences, by period: the figure, both statistics, its standard error from daily sums and the bootstrap's interval, as printed (E), and the figure unrounded for the mean over the seeds (S)
        for p, sel in per(g): xx = x if sel is None else np.where(sel, x, 0.0); ok = (c > 0) if sel is None else sel & (c > 0); S[g][p].append(float(xx.sum())); E[g][p].append([R(xx.sum()), nw(x[ok] / c[ok]), nw(xx), R(lrse(xx), 4), [R(q) for q in np.quantile(B["CN"] @ xx, [0.05, 0.95])]])
    for s in seeds:
        RT, RP = pairrows("true", s, li, a), pairrows("planted", s, li, a); big = np.union1d(RT["big"], RP["big"]); nbig.append(int(len(big))); T_ = pairdays(RT, big); P_ = pairdays(RP, big); F_ = pairdays(RP, big, (RT["lt"] / np.maximum(RP["lt"], 1e-300))[B["nidt"]]); del RT, RP; den.append(R(P_["tot"] / T_["tot"], 4)); pt = lambda D_, k, g: 100 * float(D_[k][g].sum()) / D_["tot"]   # F_: the planted world with the loss rows of each stock multiplied by the true quantile's loss of that stock over the scored days in the world where the model is true over the same in the planted world
        for g in KD:
            x = 100 * (P_["pair"][g] / P_["tot"] - T_["pair"][g] / T_["tot"]); xf = 100 * (F_["pair"][g] - T_["pair"][g]) / T_["tot"]; c = T_["cnt"][g]; lev[g].append([R(pt(P_, "pair", g)), R(pt(T_, "pair", g))]); levw[g].append([R(100 * float(F_["pair"][g].sum()) / T_["tot"]), R(pt(T_, "pair", g))]); put(eff, su, g, x, c); put(efw, sw, g, xf, c); put(edf, sd_, g, x - xf, c)
            ec = pt(P_, "cost", g) - pt(T_, "cost", g); e = exc[g]; e["excess cost, points"].append(R(ec)); e["share of the excess taken back by the trees, pct"].append(R(100 * (pt(P_, "trees", g) - pt(T_, "trees", g)) / ec, 1) if ec > 0 else None); e["share of the excess taken back by the rule, pct"].append(R(100 * (pt(P_, "rule", g) - pt(T_, "rule", g)) / ec, 1) if ec > 0 else None)
    def rse(g, p):   # the real pair's standard error from daily sums on the same rows, and the standard error of real minus simulated in (3)
        if rt is None: return None
        c = rt[PP][ML][g][p] if g != NOBIG else rt[LK][ML][PAIR][NOBIG]; v = (c3 or {}).get(g, {}).get(p) if g != NOBIG else None; return [R(c[3], 4), None if v is None else v[RMS][1]]
    FIVE = "points, statistic on daily means, statistic on daily sums, standard error from daily sums, 5th and 95th percentile of the bootstrap"; mean = lambda S: {g: {p: R(np.mean(v), 4) for p, v in d.items()} for g, d in S.items()}
    return {"what this is": "the pair is the trees on the scale of the estimated model with a leverage term ahead of the rule with one pooled quantile on that scale. (4) is printed twice. In the first version each world's figure is in points of that world's own GARCH-t loss over all scored days. In the second every stock's weight is held at its weight in the world where the model is true: the loss rows of each stock in the planted world are multiplied by the true quantile's loss of that stock over the scored days in the world where the model is true over the same in the planted world, and both worlds are in points of GARCH-t's loss in the world where the model is true. Each difference is formed day by day from the stored rows of the two worlds of one seed, which share their draws; its two statistics are those of every other figure (on daily means over the rows of the kind of day and period, and on daily sums over all scored days), its standard error is from its daily sums and its interval from the circular block bootstrap. The mean over the seeds is formed from figures that were not rounded. In the last kind of day the same stocks are left out of both worlds: every stock that is among the 1% where GARCH-t's loss is largest in either world",
            "seeds": list(seeds), "GARCH-t's loss over all scored days, the planted world over the world where the model is true, by seed": den, "stocks left out of the last kind of day (the 1% of either world), by seed": nbig,
            "(4) the pair in the planted world less the pair in the world where the model is true, by seed: " + FIVE: eff, "the same, mean over the seeds, points": mean(su),
            "(4) with every stock's weight held at its weight in the world where the model is true, both worlds in points of GARCH-t's loss in that world, by seed: " + FIVE: efw, "(4) with fixed weights, mean over the seeds, points": mean(sw),
            "(4) as first printed less (4) with fixed weights (what the move of weight between stocks does to it, with the change of denominator), by seed: " + FIVE: edf, "that difference, mean over the seeds, points": mean(sd_),
            "beside it, from the real rows: the pair's standard error from daily sums, and the standard error of real minus simulated in (3)": {g: {p: rse(g, p) for p in d} for g, d in eff.items()}, "the pair in each world, points, by seed: the planted world, the world where the model is true": lev, "the pair with fixed weights, points of GARCH-t's loss in the world where the model is true, by seed: the planted world with its stocks weighted again, the world where the model is true": levw,
            "description, against the estimated model's own quantile: " + PK: {WN["planted"]: GP[PK], WN["true"]: GT[PK], "the planted cost in excess of the cost in the same seed's world where the model is true (each in points of its own world's GARCH-t loss, from sums that were not rounded), and the shares of that excess taken back, by seed": exc}}
def manifest(used=None, failed=None):   # which seeds a run used and which failed. Written by a run; read by `score` and `collect`, which fall back on R170_SEEDS and R170_PLANTED_SEEDS where no run has written it
    if used is not None: json.dump({"seeds used": used, "failed": failed, "stocks": B["N"]}, open(MANI, "w"), indent=1); return
    m = earlier(MANI, "the list of seeds of the last run", quiet=True); return m if m and m.get("stocks") == B["N"] else {"seeds used": {"true": SEEDS, "planted": PSEEDS}, "failed": []}
def collect(man=None):   # the seeds' result files together: mean and spread, the real rows beside the world where the model is true, the comparisons of the header and the power of the pair
    man = man or manifest(); per = {w: [] for w in WN}; left = []
    for w in WN:
        for s in man["seeds used"][w]:
            r = earlier(resfile(w, s), "the result file of %s, seed %d" % (WN[w], s)); why = "its result file was not found or could not be read" if r is None else None if r.get("complete") and r.get("stocks") == B["N"] else "it was made with %s stocks, not %d" % (r.get("stocks"), B["N"]) if r.get("complete") else "its run did not finish cleanly"
            if why: left.append([WN[w], s, why]); lg("left out of the collected file: %s, seed %d (%s)" % (WN[w], s, why))
            else: per[w].append((s, r))
    tr = dict(per["true"]); per["planted"] = [(s, r) for s, r in per["planted"] if s in tr and os.path.exists(rowfile("planted", s)) and os.path.exists(rowfile("true", s))]
    if not per["true"]: lg("no result file of the world where the model is true was found: there is nothing to collect"); return None
    real = realside(); r9, by, r75, r4 = (earlier(REAL9, "the result file of r169"), earlier(REALBY, "r169's result file by year"), earlier(REAL75, "the result file of r175"), earlier(REAL4, "the result file of r140")) if FULL else standin(real, per["true"][0][1]) if real else (None, None, None, None)
    OUT = {"universe": "the rows of the 1,830 stocks of r116 (dates, kind of day, split), with returns simulated from the model with a leverage term as estimated on the real returns, and from the same with a planted departure; every form estimated on simulated days before 2016 and scored on simulated 2016-2024", "predictions_written_before_run": "see the script header", "stocks": B["N"], "stock-days scored": B["nt"], "scored days": B["nd"],
           "seeds": {"used": {WN[w]: [s for s, r in per[w]] for w in WN}, "failed in the run and replaced by the next seed in order: world, seed, reason": man["failed"], "left out here: world, seed, reason": left}, "PLANT_CAP": PLANT_CAP, "the common level in the truth": LEVEL,
           "code test": None if FULL else "%d stocks; the scored returns, simulated and real, were permuted across stock-days and the earlier result files replaced by stand-ins, so no number in this file is a result" % MAXN,
           "signs": "A ahead of B: the loss of B minus the loss of A, so positive means that the first-named forecast has the lower loss. Points are points of GARCH-t's loss over all scored days of the same world; gains are percent of it",
           "statistics": "a figure in points or percent is followed by two statistics: on daily means over the rows of its kind of day and period (r124's routine, Bartlett weights, ten lags), and on daily sums over all scored days, which is the test of the figure. A real figure has a fourth number, its long-run standard error from those daily sums. Statistics are not comparable across the two worlds: the simulated draws are independent across stocks",
           "periods": "the crash is February to April 2020 (62 trading days). The simulated worlds have no crash: the period is the same rows, so that each real figure has a counterpart", "bootstrap": "blocks of %d scored days drawn with wrapping, %d draws, seed 0" % (BLOCK, NBOOT),
           "the truth's numbers": per["true"][0][1].get("the truth's numbers"), "each world and seed: the draw, the checks and the estimates": {WN[w]: {"seed %d" % s: {k: r.get(k) for k in ("the draw", "checks", "the estimates", SK, "seconds")} for s, r in per[w]} for w in WN}}
    C1, C2, C3, C3T = "(1) form, the same information on both sides: the trees without the date on GARCH-t's scale, gain over GARCH-t, pct of its loss", "(2) information: what the calendar inputs add to those trees, points of GARCH-t's loss", "(3) form or target, and estimation; not information: the trees on the estimated model's scale ahead of the rule with one pooled quantile on that scale, points of GARCH-t's loss, every kind of day by every period", "(3) on the true scale, simulated worlds only: the same pair where no estimation noise in the scale exists"
    for li, a in enumerate(AL):
        lk = "level %g%%" % (100 * a); GT = gather([r[lk] for s, r in per["true"]]); GX = gather([r[lk] for s, r in per["true"]], exact=True); o = {"the comparisons of the header": None, "the power of the pair": None, "the real rows against the earlier result files": None, WN["true"] + ": mean, standard deviation across seeds, each seed": GT}; rt = real[lk] if real else None; H = {}
        if rt is None: RB = {"note": "the stored rows of the real forecasts were not found when this ran: nothing real is set beside the simulated world; run `collect` once they are there"}; H[C1] = {"simulated": GT[GK][TN["g"]]}; H[C3] = {"simulated": GT[PP][ML]}
        else:
            RB = {"note": "real: the 1,830 stocks, every forecast rebuilt from the stored rows of r116, r127 and r169 and scored by the code that scores the simulated rows. The estimated model here stands beside the model as estimated on the real returns. Breach rates, shares and bootstrap intervals are side by side without a difference", **beside({k: rt[k] for k in (GK, BK, LK, PP, PI, OP)}, GT, GX)}; H[C1] = RB[GK][TN["g"]]; H[C3] = RB[PP][ML]
            try: o["the real rows against the earlier result files"] = reproduces(rt, (r9 or {}).get(lk), (by or {}).get(lk), (r75 or {}).get(lk))
            except Exception as ex: o["the real rows against the earlier result files"] = {"holds": False, "the comparison was not built": repr(ex)[:200]}
        H[C3T] = GT[PP].get(TS); r = (r4 or {}).get(str(a))
        if r is None: H[C2] = {"simulated": GT[CK], "note": "the result file of r140 was not found when this ran; run `collect` once it is there"}
        else:
            try:
                g4, b4, c4 = r["gain over GARCH-t, all days, pct (DM)"], r[BK], r["calendar inputs, points of GARCH-t's loss (DM)"]["trees"]
                H[C2] = {**versus(c4[:2] + [None], GT[CK]["all days"], GX[CK]["all days"]), "note": "real: from r140's result file, figure and statistic on daily means. The rows of the real trees with calendar inputs were not stored, so the figure has no statistic and no standard error from daily sums and no ratio is formed", "the real figure over its statistic on daily means (not a standard error of the figure; over all days, where every date has 1,381 to 1,830 rows, the two weightings are close)": R(abs(c4[0] / c4[1]), 4) if c4[1] else None, "simulated, by kind of day and period": GT[CK]}
                RB["from r140's result file (no stored rows: figure and statistic on daily means only)"] = {GK: {TGC: versus(g4["trees, calendar inputs"][:2] + [None], GT[GK][TGC], GX[GK][TGC])}, "breach on reaction days, pct": {k: {"real": b4[n]["reaction days"], "simulated": GT[BK][k]["reaction days"]} for k, n in ((G0, G0), (TN["g"], "trees"), (TGC, "trees, calendar inputs"))}}
            except Exception as ex: H[C2] = {"simulated": GT[CK], "note": "the comparison with r140's result file was not built: %s" % repr(ex)[:200]}
        if per["planted"]: GP = gather([r[lk] for s, r in per["planted"]]); o[WN["planted"] + ": mean, standard deviation across seeds, each seed"] = GP; o["the power of the pair"] = power([s for s, r in per["planted"]], li, a, rt, H[C3] if rt else None, GT, GP)
        else: o["the power of the pair"] = "no finished planted world with its stored rows and those of the same seed's world where the model is true was found"
        o["the real rows beside the world where the model is true"] = RB; o["the comparisons of the header"] = H; OUT[lk] = o; lg("collected the %g%% level" % (100 * a))
    json.dump(OUT, open(COLL, "w"), indent=1); lg("wrote the collected file (%s): %d seeds of the world where the model is true, %d of the planted world" % (os.path.relpath(COLL, ROOT) if FULL else os.path.basename(COLL), len(per["true"]), len(per["planted"]))); return OUT
def walk(o, path=()):   # every leaf of a result with its path
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, path + (str(k),))
    elif isinstance(o, (list, tuple)):
        for j, v in enumerate(o): yield from walk(v, path + (str(j),))
    else: yield path, o
def numbers(o):   # how many numbers a result holds, and where a number is not finite
    isn = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool); L = [(p, v) for p, v in walk(o) if isn(v)]; return len(L), [" > ".join(p)[-200:] for p, v in L if not math.isfinite(v)]
def one(world, seed, fit=True, timing=False):   # one world and seed: simulate, check, forecast, store the rows, then score from the stored rows. fit False: only the scoring, from the rows stored earlier. timing: the experiment on timing as well
    t1 = time.time(); rf = rowfile(world, seed)
    if fit:
        W = truth(world, seed); chk = checks(W); lg("%s, seed %d: simulated; %s" % (WN[world], seed, json.dumps({**W["D"], **chk}))); RW, INFO = forecasts(W["y"], W)
        if timing: INFO[TIMK] = experiment(W, RW, INFO); chk["the experiment on timing: nothing estimated and no forecast for the first scored date changes when every return of the scored period is changed"] = INFO[TIMK]["holds"]; lg("  the experiment on timing: %s" % json.dumps(INFO[TIMK]))
        RW.update(ya=W["y"].astype(np.float32), va=W["v"].astype(np.float32), seed=np.array([170, seed]), cap=np.array([W["cap"]]), info=np.array(json.dumps({"the truth's numbers": B["numbers"], "the draw": W["D"], "checks": chk, "the estimates": INFO}))); fin = all(bool(np.isfinite(v).all()) for v in RW.values() if v.dtype.kind == "f"); del W
        np.savez_compressed(rf + ".tmp.npz", **RW); os.replace(rf + ".tmp.npz", rf); lg("  the seed and the rows that scoring needs are stored (%s), every stored number finite %s" % (os.path.basename(rf), fin)); del RW   # simulated from estimates on licensed returns: the rows stay in data/
    elif not os.path.exists(rf): lg("%s, seed %d: its stored rows were not found (%s); run without `score` first" % (WN[world], seed, os.path.basename(rf))); return False
    RW = dict(np.load(rf)); fin = all(bool(np.isfinite(v).all()) for v in RW.values() if v.dtype.kind == "f")   # the tables are computed from the file as it was read back
    info = json.loads(str(RW["info"])); info["checks"]["the statistic on daily means computed here equals r124's routine (one comparison, reaction days)"] = samestat(RW); res = {"world": WN[world], "seed": seed, "stocks": B["N"], "stock-days scored": B["nt"], "PLANT_CAP": float(RW["cap"][0]) or None, "the common level in the truth": LEVEL, "tree settings": C.HGB, "inputs": C.ZX, "calendar inputs": ["r0", "r1", "ds"], "the rule's terms": W9.RULE,
           "code test": None if FULL else "the scored returns were permuted across stock-days: no number below is a score", **info, **score(RW, scramble=not FULL)}; res["seconds"] = R(time.time() - t1, 0); nn, bad = numbers(res); okf = all(res["level %g%%" % (100 * a)]["finite"] for a in AL); okc = all(info["checks"].values()); res["complete"] = bool(fin and okf and not bad and okc)
    json.dump(res, open(resfile(world, seed), "w"), indent=1); lg("%s, seed %d: %d forecasts at each of %d levels, every forecast finite %s; every table entry finite %s (%d numbers%s); checks hold %s; %.0f s" % (WN[world], seed, len(res["level 2.5%"][BK]), len(AL), fin and okf, not bad, nn, "" if not bad else "; not finite: %s" % bad[:3], okc, time.time() - t1)); return res["complete"]
def campaign():   # every world and seed in order. A seed whose run fails is named and replaced by the next unused seed in order (at most MAXREP times); a planted world that cannot be run on its seed moves to the next seed of the world where the model is true
    queue = list(SEEDS); used = {"true": [], "planted": []}; failed = []; owed = 0; nrep = 0; j = 0
    def attempt(world, seed, timing=False):
        try: ok = one(world, seed, timing=timing); why = "a forecast or a table entry was not finite, or a check did not hold"
        except Exception as ex: ok = False; why = repr(ex)[:300]
        if not ok: failed.append([WN[world], seed, why]); lg("%s, seed %d did not finish (%s)" % (WN[world], seed, why))
        return ok
    while j < len(queue):
        s = queue[j]; j += 1; okt = attempt("true", s, timing=not used["true"])   # the experiment on timing runs with the first seed that finishes
        if okt: used["true"].append(s)
        elif nrep < MAXREP: nrep += 1; queue.append(max(queue) + 1); lg("seed %d replaces it" % queue[-1])
        if s in PSEEDS or (okt and owed > 0):
            okp = okt and attempt("planted", s)
            if okp: used["planted"].append(s); owed -= s not in PSEEDS
            else: owed += s in PSEEDS
        manifest(used, failed)
    return {"seeds used": used, "failed": failed}
def size(caps):   # the proxy that sized PLANT_CAP, on the stocks of the code test, from rows before 2016 and with no quantile loss: for each cap, the root mean square of the log of the estimated model's standard deviation over the true one, and half of kappa times its excess over the world where the model is true, which is the cost in percent of the loss that an error of scale of that size implies
    load(); nid, dd, typ, te, cut = (B[k] for k in ("nid", "dd", "typ", "te", "cut")); pre = ~te; ro = typ == 2; kap = float(np.mean(W9.kappa(0.025, B["PAR"][:, 4]))); ms = {}
    for cap in [0.0] + [c for c in caps if c > 0]:
        W = truth("planted" if cap else "true", 0, cap=cap); Clock, _, _ = C7.clock_factory(B["ALIB"], W["y"], nid, dd, typ, te, MLO, MHI); Ds = (W["y"], typ, te, nid, cut)
        with Pool(NW) as pool: E0 = L7.routine(Ds, Clock, False, None, pool); E1 = L7.routine(Ds, Clock, True, E0["X"], pool)
        lr = 0.5 * np.log(E1["v"] / W["v"]); ms[cap] = float(np.mean(lr[pre] ** 2)); d = W["D"].get("the planted departure", {})
        lg("%s: root mean square of the log of the estimated standard deviation over the true one, rows before 2016: all days %.4f, ordinary days %.4f%s; days beyond the cap %s%%; the same level in the draw: %s" % ("cap %.2f" % cap if cap else "no cap (the model is true)", math.sqrt(ms[cap]), math.sqrt(float(np.mean(lr[pre & ro] ** 2))), "; half of kappa (%.2f) times the excess mean square: %.2f%% of the loss" % (kap, 50 * kap * (ms[cap] - ms[0.0])) if cap else "", d.get("share of days with a standardised shock beyond it, pct"), next((v for k, v in d.items() if k.startswith(SAMEK)), None)))
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"; assert mode in ("run", "score", "collect", "size"), "run with no argument, or with score, collect or size"
    if mode == "size":
        if FULL: lg("`size` is a calculation for the code test's stocks: set R170_MAXN (for example R170_MAXN=40 R170_WORKERS=2)"); sys.exit(1)
        size([float(x) for x in sys.argv[2:]] or [1.5, 2.0, 2.5, 3.0]); sys.exit(0)
    if FULL and mode == "run":
        left = unwritten(); busy = others(True); mem = memavail()
        if left: lg("r170 stops before anything is run: %s. The predictions, the statement of what was known and the reading rules are written and committed by the author before the full run. R170_MAXN=40 R170_WORKERS=2 runs the code test." % "; ".join(left)); sys.exit(3)
        if busy: lg("r170 does not start: another full run of this project is alive (%s). The two together do not fit in memory. Start this again when it has exited." % "; ".join("%s, process %s" % (k, ", ".join(str(p) for p in v)) for k, v in sorted(busy.items()))); sys.exit(2)
        if mem < 10.0: lg("r170 does not start: %.1f GB of memory are available and the tree fits need about 10." % mem); sys.exit(2)
    load(numbers=mode == "run")
    if mode == "run": man = campaign(); short = [WN[w] for w, k in (("true", len(SEEDS)), ("planted", len(PSEEDS))) if len(man["seeds used"][w]) < k]
    else: man = manifest(); short = [] if mode == "collect" else [WN[w] for w in WN for s in man["seeds used"][w] if not one(w, s, fit=False)]
    OUT = collect(man); nn, bad = numbers(OUT) if OUT is not None else (0, ["no collected file"]); files = [earlier(resfile(w, s), "a result file") for w in WN for s in man["seeds used"][w]] if OUT is not None else []; n2 = [numbers(r) for r in files if r is not None]; nn += sum(n for n, b in n2); bad += [x for n, b in n2 for x in b]
    rep = [OUT["level %g%%" % (100 * a)]["the real rows against the earlier result files"] for a in AL] if OUT is not None else []; okr = all(r is None or r.get("holds") for r in rep) if FULL else all(r is not None and r.get("holds") for r in rep)
    if OUT is not None and not okr: lg("the real rows do not reproduce an earlier result file: see 'the real rows against the earlier result files' in the collected file")
    if short: lg("fewer finished seeds than asked for: %s" % ", ".join(sorted(set(short))))
    if not FULL: lg("code test on %d stocks, %d workers: seeds %s of the world where the model is true and %s of the planted world finished; failed: %s; the collected file built %s; the real side reproduces its stand-in %s; the tables are on permuted returns and nothing in them is a score" % (MAXN, NW, man["seeds used"]["true"], man["seeds used"]["planted"], man["failed"] or "none", OUT is not None, okr))
    lg("the walk over the whole result (the collected file and every seed's file): %d numbers, %d of them not finite%s" % (nn, len(bad), "" if not bad else ": %s" % bad[:5])); assert not bad, "a number in the result is not finite: %s" % bad[:5]
    sys.exit(0 if OUT is not None and not short and okr and (FULL or not man["failed"]) else 1)
