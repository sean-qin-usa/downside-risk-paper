# Prior-work check: calendar information, shock origin and machine learning in single-stock VaR and ES forecasting

Search date: 20 November 2026. Each source below is labelled with how much of it was actually read. Statements about a source's contents are restricted to what was read; where only an abstract or a search-engine summary was available, this is said.

## What this changes in how the results are stated

The five claims checked are those of `docs/EARNINGS_CALENDAR_RESULTS.md` (Sections 7 to 11). None was found in full; each has a precedent that must be cited and that narrows the claim.

- **Calendar (C1).** The specification is not new. Li and Engle (1998) have a multiplicative announcement filter and a separate recursion for announcement-day shocks; Maheu and McCurdy (2004) try an earnings dummy with a one-time, non-propagating effect; Deng (2008) puts earnings dummies in a GARCH for daily stock returns. The claim is the VaR backtest, the size of the effect and the attribution. "Published comparisons omit the calendar" is too broad: Christensen, Siggaard and Veliyev (2023) include an earnings indicator. Say instead that the GARCH-benchmarked single-stock VaR comparisons checked do not include it, and name them.
- **Equation (C2).** The principle is Holzmann and Eulert (2014) and a Gaussian closed form is in Dimitriadis and Puke (2026). The claim is the Student-t form, its use before estimation, and the decay with the number of names.
- **Shock origin (C3).** Connolly and Stivers (2005) have the market-shock half in regression form. The claim is the opposite sign of the two errors and their cancellation.
- **Firm-level announcement variance (C4).** Persistence of a firm's announcement moves is in Barth and So (2014). The claim is the VaR and the comparison with flexible models. The result that the firm's history beats option-implied variance runs against Govindaraj, Jin, Livnat and Zhao, who find the option measure adds information; it should be stated as a result for this panel and this estimator until it is split by company size.
- **What the flexible models add (C5).** "Little, on equal inputs" is in Christensen et al. (2023) and Audrino and Chassot (2026) for realized-variance models. The claim is the decomposition.

Open: the full text of Deng (2008, chapter 3), which is restricted to its university and is the closest precedent for C1.

Two later findings were checked on 29 November 2026 (Section 5):

- **Drift in the announcement effect (C6).** That the market response to earnings announcements has risen since about 2001 is established: Beaver, McNichols and Wang (2018, 2020) for US firms to 2016, and a 2025 working paper (Cai, Fu, Lau and Zhang) for a global panel to 2023, with dips after volatility spikes. The rise is not ours to claim. What was not found is a one-day series for large US stocks through 2024, or its consequence for a risk model fitted on earlier years.
- **The largest firms and the rest of the index (C7).** That reports by large firms move the index beyond their own weight is known (Ogneva, Xia and Ye, working paper 2022; Christensen, Timmermann and Veliyev 2025, who remove the announcer from the index and find jumps when Apple, Amazon or Microsoft report). The daily variance of the index without reporters against a GARCH forecast, and the 20% figure, were not found. The statement that other firms' reports show nothing is in tension with two papers that find effects growing with the number of announcers (Christensen et al. 2025; Kim, Schonberger, Wasley and Yang 2024) and should not be made without that qualification.

The portfolio results were checked on 29 November 2026 (Section 6): the hedged-book result (C8) and the breach rates on heavy reporting days (C9) were not found; the long-only half of C8 is stated in words by Frazzini and Lamont (2007) and Cohen et al. (2007); the bottom-up specific-risk result (C10) is partly anticipated by vendor models that adjust specific risk with option-implied volatility, and two practitioner textbooks that may bear on it have not been read.

The tail result was checked on 1 December 2026 (Section 7): that most of a stock's extreme days are earnings days, increasingly so since 2001, is in print (Ak, Rossi, Sloan and Tracy 2015 for crashes; Nguyen and Truong 2018 for maximum returns); what a masked fit does to the Student-t degrees of freedom and the residual kurtosis was not found.

## 1. Verdict by claim

| Claim | Verdict | Closest papers | What they do and do not do |
|---|---|---|---|
| C1. Earnings calendar: VaR breached on about a quarter of announcement-reaction days; giving any model the date is worth 5 to 8 percent of quantile loss; ML-versus-GARCH VaR comparisons on single stocks omit it | PARTLY ANTICIPATED | Deng (2008, dissertation chapter 3); Li and Engle (1998); also Christensen, Siggaard and Veliyev (2023) | Deng adds earnings-announcement dummies to a GARCH for daily stock returns and reports better out-of-sample volatility forecasts than GARCH(1,1), and Li and Engle specify a multiplicative announcement filter with separate persistence for announcement-day shocks (Treasury futures, macro news); neither reports a VaR or quantile backtest, a breach rate on announcement days, or the size of the calendar's value relative to the gap between models. Christensen et al. include an earnings-announcement indicator in an ML comparison on 29 single stocks that has a VaR section, so the statement that such comparisons omit the calendar holds for the GARCH-benchmarked papers checked but not for every published single-stock ML VaR exercise. |
| C2. Closed-form expected pinball loss under a rescaled Student-t on a known subset of days, used as an ex-ante value-of-information equation, with decay in the number of portfolio names | PARTLY ANTICIPATED (principle and Gaussian analogue only) | Holzmann and Eulert (2014); Dimitriadis and Puke (2026, arXiv) | Holzmann and Eulert prove that a larger information set lowers the expected consistent score of an ideal quantile forecast and relate that score to expected shortfall, and compare portfolio-history with component-history information sets, without a closed form for any parametric family; Dimitriadis and Puke derive a closed-form expected quantile score for a misspecified forecast in a Gaussian simulation design. No source gives the Student-t mixture form, uses it to predict the value of a scheduled event before estimation, or derives the decay with the number of names. |
| C3. Shock origin: GARCH variance forecast too high after a large firm-specific shock, too low after a large market-wide shock, with the two errors cancelling when origin is ignored | PARTLY ANTICIPATED | Connolly and Stivers (2000 working paper; 2005); Li and Engle (1998) | Connolly and Stivers add the lagged squared market shock to a firm-level asymmetric GARCH for the 30 Dow stocks and find it positive and significant for 25 firms, which is the market-shock half of the claim in regression form; Li and Engle find lower persistence for announcement-day shocks in Treasury futures. Neither classifies large single-stock shocks as firm-specific versus market-wide, shows opposite-signed GARCH forecast errors for the two, or documents the cancellation. Patton and Sheppard (2015) explicitly leave idiosyncratic versus systematic jumps to future work. |
| C4. Firm-level announcement variance is persistent; a VaR from the firm's last eight announcement returns beats ML with calendar inputs and beats option-implied announcement variance | PARTLY ANTICIPATED | Barth and So (2011 working paper); Govindaraj, Jin, Livnat and Zhao (SSRN working paper); also Yu, Liu and He (2024) | Barth and So show that the average absolute announcement return over the prior three years predicts the absolute return at the next announcement; Govindaraj et al. run a regression of absolute announcement returns on an option-implied measure and on the standard deviation of past announcement-window returns and report that the option measure has incremental power; Yu et al. show that the mean of a ticker's own past post-earnings volatility beats transcript-based deep models. None builds a VaR or evaluates quantile loss, none uses a short eight-announcement window against ML models with calendar dummies, and none finds that the historical measure beats the option-implied one; Govindaraj et al. point the other way on incremental information. |
| C5. With the calendar in every model, flexible models beat the best parametric model by about 1 percent of quantile loss, half of which is a six-coefficient log-linear rescaling of GARCH volatility | PARTLY ANTICIPATED (the "ML adds little" pattern), decomposition NOT FOUND | Christensen, Siggaard and Veliyev (2023); Audrino and Chassot (2026); Dimitriadis and Puke (2026, arXiv) for recalibration | Christensen et al. report that in their VaR application ML is at best on par with HAR when both use the HAR inputs, and Audrino and Chassot report that a well-fitted HAR is not beaten by ML on over a thousand stocks; both concern realized-variance models, not GARCH-type VaR with an earnings calendar. Dimitriadis and Puke formalise linear recalibration of quantile forecasts. No source attributes a stated share of an ML gain to a low-dimensional log-linear rescaling of GARCH volatility. |

## 2. Sources on the supplied list

### Maheu and McCurdy (2004)
Maheu, J. M. and McCurdy, T. H. (2004), "News arrival, jump dynamics, and volatility components for individual stock returns", Journal of Finance 59(2), 755–793.
Read: the June 2003 CIRANO working-paper version (2003s-38), full text. The published PDF on the author's site did not download.
Content bearing on the claims. The model (GARJI) writes the conditional variance of a daily stock return as a GARCH component plus a jump component with time-varying intensity, Var(r_t | Φ_{t-1}) = σ_t² + (θ² + δ²)λ_t. A subsection on prescheduled earnings announcements reports that roughly 16 percent (IBM) and 23 percent (Intel) of inferred jump days coincide with earnings announcement days, and that only about 20 percent of scheduled announcements produce an inferred jump. The authors then let an earnings-announcement dummy (switched on for the announcement day and the day after) enter both the jump intensity and the GARCH variance, try propagating and non-propagating versions, and report that the "one-time effect" specification had the best likelihood but that the dummy effects were imprecisely estimated and did not change their conclusions. Single stocks are used (IBM, Intel and others, plus indices). There is no VaR or quantile backtest and no out-of-sample evaluation of the announcement dummy.
Relevance: C1 (a calendar dummy in a single-stock conditional variance, with a non-propagating effect, is present but treated as a robustness check and found imprecise); C3 (jump versus smooth components, not firm versus market origin).

### Li and Engle (1998)
Li, L. and Engle, R. F. (1998), "Macroeconomic announcements and volatility of Treasury futures", UCSD Department of Economics Discussion Paper 98-27.
Read: full text (eScholarship PDF).
Content. The paper defines what it calls a "filtered GARCH model": r_t = c + F_t ε_t, with ε_t | Φ_{t-1} ~ N(0, h_t), a multiplicative filter F_t = (1+ρ1 I_t)(1+ρ2 I_{t-1})(1+ρ3 I_{t+1})(1+ρ4 D4)(1+ρ5 D5) in which I_t is an announcement-day indicator and D4, D5 are Thursday and Friday dummies, and a GJR-type recursion for h_t. A second specification splits the recursion into two components, h_t^A and h_t^N, so that announcement-day and non-announcement-day shocks have their own ARCH, asymmetry and GARCH coefficients. The reported result is that announcement-day shocks have lower persistence, and that without the sign asymmetry announcement-day volatility would appear not to persist at all. In-sample and out-of-sample multi-step volatility forecasts are compared with implied and realized volatility using a squared-return regression. The asset is the Treasury bond futures contract and the events are macroeconomic releases. There is no VaR or quantile evaluation, no single stock and no earnings announcement.
Relevance: C1 (the two-multiplier idea and the announcement-specific recursion are both present in structure, for a different asset and event type); C3 (heterogeneous persistence by type of day, not by firm versus market origin).

### Deng (2008)
Deng, Qian (2008), "Three Essays on Empirical Asset Pricing", PhD dissertation, University of Illinois at Urbana-Champaign, Department of Finance; committee chair Neil D. Pearson. Handle hdl.handle.net/2142/87440.
Read: abstract only. The full text is restricted to members of the University of Illinois, and no working-paper version of the third chapter was located.
Content from the abstract. The third chapter estimates the conditional variance of daily stock returns with an extended GARCH model containing "event-related dummy variables" for earnings announcements, macroeconomic announcements and day-of-the-week effects. It reports better out-of-sample forecasting than GARCH(1,1), and that the estimated dependence on the random component (persistence) rises once the predictable components are included, so that models using only past returns understate persistence. The abstract does not say how the dummies enter (additively or multiplicatively), whether announcement-day returns are excluded from the recursion, how many stocks are used, or which loss function is used; it does not mention VaR, quantiles or expected shortfall.
Relevance: C1. This is the closest precedent for a calendar-aware GARCH on single stocks, and the persistence finding is in the same direction as an announcement-skipping recursion. Its exact overlap with C1 cannot be determined without the full text.

### Christensen, Siggaard and Veliyev (2023)
Christensen, K., Siggaard, M. and Veliyev, B. (2023), "A machine learning approach to volatility forecasting", Journal of Financial Econometrics 21(5), 1680–1727.
Read: CREATES Research Paper 2021-03 (full text) and the later arXiv version 2601.13014 (searched and read in the data, variable-importance and VaR sections).
Content. One-day-ahead realized variance is forecast for 29 Dow Jones stocks, 2001–2017, with HAR-family models and regularised regressions, tree ensembles and neural networks. The extended feature set contains an earnings-announcement indicator (EA), defined as a dummy equal to one if the company makes an earnings announcement on a given day, together with implied volatility, momentum, volume and macro indicators. In the HAR-X regression table of the working paper the EA coefficient is positive and significant. The accumulated-local-effect analysis gives EA a "low VI score", which the authors attribute to the infrequency of announcements while stating that earnings information is important for short-run prediction around the announcement. The arXiv version has a section "A Value-at-Risk analysis": VaR at 95 percent (99 percent also examined) is built by filtered historical simulation from each variance forecast, evaluated with the quantile loss and Kupiec and Christoffersen tests; the figure for Apple uses open-to-close returns. The text states that HAR is hard to beat in the VaR framework, that ML is at best on par with HAR on the HAR-only feature set, and that ML improves on the unregularised HAR-X models on the extended set. The paper does not isolate the contribution of the EA variable to forecast loss, does not report coverage on announcement days, and has no GARCH-type benchmark.
Relevance: C1 (an earnings indicator is included in a published single-stock ML comparison with a VaR section, although the returns appear to be open-to-close, which excludes the overnight reaction to most announcements); C5 (ML at best on par with the linear model in VaR on equal inputs).

### Corsi, Pirino and Renò (2010)
Corsi, F., Pirino, D. and Renò, R. (2010), "Threshold bipower variation and the impact of jumps on volatility forecasting", Journal of Econometrics 159(2), 276–288.
Read: accepted version (City Research Online), abstract and the individual-stock section.
Content. With a threshold-based jump measure inside a HAR model, lagged jumps have a positive and mostly significant effect on future realized volatility for the S&P 500, for six liquid individual stocks (2001–2005) and for bond yields, and forecasts improve "especially in periods following the occurrence of a jump". Jumps are not classified by origin (firm-specific or market-wide) or by cause (earnings or other), and no VaR is evaluated.
Relevance: C3 (evidence that large discontinuous moves do raise subsequent volatility, including in single stocks, which is the opposite sign from the firm-specific half of C3 unless origin is separated).

### Patton and Sheppard (2015)
Patton, A. J. and Sheppard, K. (2015), "Good volatility, bad volatility: signed jumps and the persistence of volatility", Review of Economics and Statistics.
Read: published PDF, searched for the passages on idiosyncratic and systematic jumps and on announcements.
Content. Realized semivariances and signed jump variation are used to forecast volatility for the S&P 500 ETF and 105 individual stocks. A footnote notes that positive semivariance behaves differently for the index and for the panel of stocks, conjectures that this may reflect idiosyncratic jumps that average out in the index, and leaves the analysis of idiosyncratic and systematic jumps for "future research". No earnings calendar is used and no VaR is evaluated.
Relevance: C3 (the question is posed and explicitly left open).

### Dubinsky, Johannes, Kaeck and Seeger (2019)
Dubinsky, A., Johannes, M., Kaeck, A. and Seeger, N. (2019), "Option pricing of earnings announcement risks", Review of Financial Studies 32(2), 646–687.
Read: the 2006 working paper by Dubinsky and Johannes ("Earnings announcements and equity options", Columbia version, full text) and the authors' 2017 conference slides. The published article was not accessible.
Content. Earnings announcements are modelled as jumps at known dates with random size; the announcement jump volatility is estimated from options by a term-structure estimator (two maturities, ex ante) and a time-series estimator (implied volatility before and after). In the 2006 paper (20 firms, 1996–2002) the authors state that the physical-measure announcement volatility cannot be estimated from the "single observation" after each announcement and therefore test predictive content cross-sectionally: the across-firm correlation between average implied announcement volatility and realized announcement-day volatility is 0.54. The 2017 slides (50 most actively traded firms per year) report a firm-level cross-sectional correlation of 85 percent, a pooled test in which analyst dispersion is not informative, and implied announcement volatility above subsequent realized volatility. Neither document read uses the firm's own past announcement returns as a competing forecast, and neither builds a VaR.
Relevance: C4 (option-implied announcement variance as a forecast; no horse race against a firm-history estimator in the versions read); C1 (the view of volatility as a sequence of predictable events).

### Holzmann and Eulert (2014)
Holzmann, H. and Eulert, M. (2014), "The role of the information set for forecasting, with applications to risk management", Annals of Applied Statistics 8(1), 595–621.
Read: arXiv version 1404.7653, full text searched and the theory and portfolio sections read.
Content. For ideal forecasts under nested information sets F ⊂ G, the expected score under any strictly consistent scoring function is weakly lower for the larger set (Theorem 1 and Corollary 2), and a Diebold–Mariano test can detect the difference. For the quantile, a particular consistent scoring function is shown to equal the conditional lower-tail expected shortfall in expectation, so that more information yields VaR forecasts with smaller average expected shortfall. An application compares univariate modelling of portfolio returns with multivariate modelling of the two component stocks (simulation from a DCC-GARCH and data). There is no closed-form expression for the expected score under any parametric family, no treatment of scheduled events, and no result on how the value of component-level information varies with the number of components.
Relevance: C2 (the ordering principle and the link to expected shortfall are established; the equation, its ex-ante use and the portfolio decay are not).

### Patell and Wolfson (1979, 1981)
Not accessed. They are described in Dubinsky and Johannes (2006) as documenting that implied volatilities rise before earnings announcements and fall afterwards and as developing a time-series estimator of the rise. No further statement is made here.

### Jones, Lamont and Lumsdaine (1998)
Jones, C. M., Lamont, O. and Lumsdaine, R. L. (1998), "Macroeconomic news and bond market volatility", Journal of Financial Economics 47(3), 315–337.
Read: abstract only (RePEc); the NBER working-paper scan could not be converted to text.
Content from the abstract. For daily Treasury bond returns around employment and PPI releases, announcement-day volatility "does not persist at all", and there is a risk premium on release dates. Li and Engle (1998) describe the same finding and qualify it with sign asymmetry. No stocks, no VaR.
Relevance: C1 and C3 by analogy (non-persistence of scheduled-announcement shocks in bonds).

### Andersen, Bollerslev and Diebold (2007)
Andersen, T. G., Bollerslev, T. and Diebold, F. X. (2007), "Roughing it up: including jump components in the measurement, modeling and forecasting of return volatility", Review of Economics and Statistics.
Read: NBER Working Paper 11775, searched and the HAR-RV-J results passage read.
Content. In HAR-RV-J regressions for the DM/$ rate, the S&P 500 and T-bond futures, the coefficient on the jump component offsets the coefficient on lagged realized volatility, so that realized volatility attributable entirely to jumps has essentially no predictive power for next-day volatility. No individual stocks, no distinction by origin of the jump, no VaR.
Relevance: C3 (non-persistence of jump variation at the index level).

### Muler and Yohai (2008); Harvey (2013); Franses and Ghijsels (1999); Charles and Darné
Muler, N. and Yohai, V. J. (2008), "Robust estimates for GARCH models", Journal of Statistical Planning and Inference 138, 2918–2940: abstract-level information only (two robust estimators with consistency and asymptotic normality; the documentation of the R package robustGarch describes the method as protecting against additive outliers). Harvey, A. C. (2013), Dynamic Models for Volatility and Heavy Tails, Cambridge University Press: catalogue and secondary descriptions only (Beta-t-EGARCH is described as resistant to observations that would be outliers under a Gaussian model). Franses and Ghijsels (1999) and the Charles and Darné papers on outliers in GARCH were not accessed and are not characterised here. From what was read, none of these uses a calendar of known event dates; they bound or remove the influence of large observations after the fact, which is a related mechanism to an announcement-skipping recursion but does not use the date.
Relevance: C1 (a mechanism that limits propagation of large shocks exists without calendar information); C3 (these methods treat all large shocks alike, irrespective of origin).

## 3. Closer or additional papers found

### Connolly and Stivers (2000, 2005)
Connolly, R. and Stivers, C. (2005), "Macroeconomic news, stock turnover, and volatility clustering in daily stock returns", Journal of Financial Research 28(2), 235–259; earlier version "Evidence on the economics of equity return volatility clustering", Econometric Society World Congress 2000 Contributed Paper 1575.
Read: the 2000 working paper in part (model section and results summary); the 2005 article at abstract level.
Content. The firm-level conditional variance for each Dow 30 stock is an asymmetric GARCH with an added term in the lagged squared market return shock: V_{i,t} = α1 + δ1 ε²_{i,t-1} + δ2 D⁻ ε²_{i,t-1} + δ3 V_{i,t-1} + δ4 ε²_{Mkt,t-1}. The coefficient δ4 is positive and significant for 25 of 30 firms; the authors relate this to Engle and Lee (1993), who conclude from a factor-GARCH that individual-stock volatility forecasts depend on both market and firm-specific shocks. The market-to-firm relation weakens following macroeconomic news announcements and does not vary systematically in the months when firms report earnings. The 2005 abstract states that the relation between the index return shock and next-period volatility decreases on days with important macroeconomic news.
Relevance: C3. This is the closest statement found that a univariate GARCH misses the effect of market shocks on a firm's next-day variance. It does not condition on large shocks, does not show that own (firm-specific) shocks are over-weighted, and does not show offsetting errors.

### Barth and So (2011 working paper; published 2014)
Barth, M. E. and So, E. C., "Risk premiums and non-diversifiable earnings announcement risk", working paper dated May 2011 (published in The Accounting Review in 2014 under a revised title).
Read: the 2011 working paper, searched and the validation regressions read.
Content. Implied announcement volatility (IAV) is extracted from option prices before each quarterly announcement. The validation regressions relate both IAV and the realized absolute announcement return |RET| to firm characteristics, including HISTRET, the average absolute market-adjusted announcement return over the three years before the quarter. HISTRET is significantly positively related to |RET| and to IAV. The paper's main result is that implied announcement volatility exceeds realized announcement volatility when announcement risk is non-diversifiable. There is no VaR, no out-of-sample forecast comparison and no regression of |RET| on IAV and HISTRET together in the passages read.
Relevance: C4 (persistence of the firm's announcement-return magnitude across its own past announcements is documented in a large sample).

### Govindaraj, Jin, Livnat and Zhao (working paper)
Govindaraj, S., Jin, W., Livnat, J. and Zhao, C., "Using option implied volatilities to predict absolute stock returns: evidence from earnings announcements and annual shareholders' meetings", SSRN 2501750.
Read: full text searched; abstract, variable definitions and the discussion of the main regression table read.
Content. The dependent variable is the absolute excess return in a three-day window around the earnings announcement (about 101,000 announcements). Regressors are an option-implied predicted event volatility (IVOL3), the 60-day pre-event return volatility (HIST) and STDXRET, the standard deviation of three-day excess returns around the firm's prior earnings announcements using all data since 1986. The option-implied measure remains significant after controlling for HIST and STDXRET; within quartiles of STDXRET absolute returns still rise with IVOL3. Straddle returns are negatively related to predicted volatility.
Relevance: C4. This is the closest horse race between option-implied announcement volatility and a firm-history announcement volatility. Its finding is that the option measure has incremental information beyond the firm-history measure; it does not test the reverse ordering, uses the full history instead of a short window, and does not evaluate quantile forecasts.

### Yu, Liu and He (2024)
Yu, D., Liu, Z. and He, H. (2024), "Same company, same signal: the role of identity in earnings call transcripts", arXiv 2412.18029.
Read: abstract, introduction and the sections defining the baselines.
Content. For post-earnings volatility prediction over windows of 3 to 30 days, the authors assemble a data set with 20 earnings events per ticker, observe that each ticker has a stable post-earnings volatility distribution, and propose "training-free baselines": PEV (mean of historical post-earnings volatility) and STPEV (the same using only the same ticker's past earnings). These baselines outperform transcript-based neural and large-language-model predictors on their data set and on two established benchmarks. The paper does not consider VaR, option-implied measures, or GARCH-type models with calendar inputs.
Relevance: C4 (a firm's own announcement history beating machine-learning predictors is shown for a different target and a different class of ML models).

### Milian (2023)
Milian, J. A. (2023), "The efficiency of weekly option prices around earnings announcements", Journal of Risk and Financial Management 16(5), 270.
Read: abstract only (RePEc); the publisher page refused automated access.
Content from the abstract. The option-implied earnings move is the at-the-money weekly straddle price over the stock price. Straddle returns are higher when the firm's historical earnings-announcement move is high relative to the implied move and lower when it is low. The abstract reports no association of straddle returns with historical earnings-announcement volatility or implied volatility taken separately.
Relevance: C4 (the firm's history carries information not fully reflected in the option-implied move; evidence is in straddle returns, not in forecast loss).

### Leung and Santoli (2014)
Leung, T. and Santoli, M. (2014), "Accounting for earnings announcements in the pricing of equity options", arXiv 1412.8414.
Read: abstract and the section comparing implied and historical announcement-jump distributions.
Content. For IBM, the historical announcement-jump volatility estimated from all announcement returns since 1994 is close to the jump volatility calibrated from options under an extended Heston model at five dates in 2012–2013, and below the simple term-structure estimator. One firm, no forecast evaluation.
Relevance: C4 (a firm-history estimate of announcement volatility set beside the option-implied one).

### Dimitriadis and Puke (2026)
Dimitriadis, T. and Puke, M. (2026), "Statistical inference for score decompositions", arXiv 2603.04275.
Read: abstract, application section (searched) and the appendix passage on the Gaussian quantile score.
Content. A scoring function is decomposed into miscalibration, discrimination and uncertainty through a linear recalibration of the forecast, with inference valid for quantiles and a stated connection to the Mincer–Zarnowitz regression. In a Gaussian simulation design the authors derive closed forms: the expected quantile score of the ideal forecast is σ φ(z_α), and for a misspecified forecast with Gaussian error of mean m and standard deviation s it is m(Φ(m/s) + α − 1) + s φ(m/s). The application covers variance and 1 percent VaR forecasts for S&P 500 E-mini futures from GARCH, GJR-GARCH with Student-t errors, HAR, MIDAS and historical simulation. No single stocks, no event calendar, no Student-t closed form, no portfolio result.
Relevance: C2 (a closed-form expected pinball loss under misspecification exists for the Gaussian case, in a simulation appendix); C5 (linear recalibration of a quantile forecast as a formal object, the nearest methodological precedent for attributing part of a gain to rescaling).

### Kim, Schonberger, Wasley and Yang (2024)
Kim, J., Schonberger, B., Wasley, C. and Yang, Y. (2024), "Forecasting market volatility: the role of earnings announcements", The Accounting Review 99(4).
Read: abstract only.
Content from the abstract. In an exponential GARCH for index returns that controls for macroeconomic announcements, earnings-announcement information aggregated across firms forecasts market volatility at daily and weekly horizons, and out-of-sample forecasts with that information are better. Market level, not single stocks; no VaR.
Relevance: C1 (earnings information inside a GARCH-family model, at the aggregate level).

### Léber and Egyed (2025)
Léber, D. and Egyed, B. (2025), "The sentiment augmented GARCH-LSTM hybrid model for Value-at-Risk forecasting", Computational Economics.
Read: open-access repository PDF, abstract and data description; text searched for earnings and announcement terms.
Content. One-day-ahead VaR at the 2.5 percent level is forecast for S&P 500 constituents, 2019–2024, with GARCH, GARCH-LSTM hybrids and versions augmented with news and Twitter sentiment, evaluated by standard VaR tests and loss functions. The word "earnings" occurs only in the literature review; no announcement dates enter any model and no announcement-day results are reported.
Relevance: C1 (a published ML-versus-GARCH VaR comparison on single stocks at the same 2.5 percent level that omits the earnings calendar).

### Goel, Pasricha and Kanniainen (2025)
Goel, A., Pasricha, P. and Kanniainen, J. (2025), "Time-series foundation AI model for Value-at-Risk forecasting", arXiv 2410.11773 (version 7).
Read: abstract and data section; text searched for earnings and announcement terms (none found).
Content. A fine-tuned foundation model is compared with GARCH, GAS and non-parametric models on the S&P 100 index and 91 constituents, 2005–2023, at the 1, 2.5, 5 and 10 percent levels. The abstract states that on the quantile score the foundation model performs comparably to the best econometric model, GAS. Inputs are past returns only.
Relevance: C1 (calendar omitted); C5 (ML roughly level with the best parametric model on quantile score).

### Ardia, Bluteau, Boudt and Catania (2018)
Ardia, D., Bluteau, K., Boudt, K. and Catania, L. (2018), "Forecasting risk with Markov-switching GARCH models: a large-scale performance study", International Journal of Forecasting 34(4), 733–747.
Read: published PDF, data section; text searched for earnings and announcement terms (none found).
Content. VaR, ES and left-tail forecasts from single-regime and Markov-switching GARCH models are compared on 426 S&P 500 stocks, indices and exchange rates. No event dates are used.
Relevance: C1 (a large single-stock VaR study without the calendar; not an ML paper).

### Chronopoulos, Raftapostolos and Kapetanios (2024)
Chronopoulos, I., Raftapostolos, A. and Kapetanios, G. (2024), "Forecasting Value-at-Risk using deep neural network quantile regression", Journal of Financial Econometrics 22(3), 636–669.
Read: 2022 working-paper version ("Deep quantile regression"), abstract and empirical section.
Content. The deep quantile estimator is applied to the S&P 500 index, with GARCH, RiskMetrics, CAViaR and stochastic-volatility quantities as covariates. It is not a single-stock study.
Relevance: C1 and C5 (index only; outside the single-stock claim).

### Audrino and Chassot (2026); Branco, Rubesam and Zevallos (2024)
Audrino, F. and Chassot, J. (2026), "HARd to beat: the overlooked impact of rolling windows in the era of machine learning", International Journal of Forecasting 42(2), 330–343 (arXiv 2406.08041): abstract read; arXiv text searched for earnings and VaR terms (no earnings term; no VaR evaluation). The abstract states that a HAR model with a suitable fitting scheme is not beaten by ML models on more than a thousand stocks. Branco, R., Rubesam, A. and Zevallos, M. (2024), "Forecasting realized volatility: does anything beat linear models?", Journal of Empirical Finance 78: abstract only; ten stock indices; no evidence that nonlinear ML models statistically outperform linear ones in general.
Relevance: C5 (the general finding that flexible models add little over a well-specified simple model is established for realized-variance forecasting; neither paper concerns quantile loss with a calendar or a recalibration decomposition).

### Bu, Hizmeri, Izzeldin, Murphy and Tsionas (2023)
Bu, R., Hizmeri, R., Izzeldin, M., Murphy, A. and Tsionas, M. G. (2023), "The contribution of jump signs and activity to forecasting stock price volatility", Journal of Empirical Finance 70, 144–164.
Read: Dallas Fed Working Paper 1902 (revised 2022), abstract and the co-jump passages.
Content. For SPY and 20 stocks, co-jumps account for about 9 percent of the jump component, so that most jumps are idiosyncratic and described as stock-specific reactions to news; the small number of systematic jumps is given as a reason no extended HAR model dominates. Jump origin is not used as a forecasting variable.
Relevance: C3 (documents the mix of origins; does not test differential persistence).

### Peng and Yao (2022)
Peng, W. and Yao, C. (2022), "Co-jumps, co-jump tests, and volatility forecasting: Monte Carlo and empirical evidence", Journal of Risk and Financial Management 15(8), 334.
Read: abstract only.
Content from the abstract. Jumps are split into idiosyncratic jumps and co-jumps; in HAR-type forecasts of sector ETF volatility the predictive content of co-jumps is higher than that of idiosyncratic jumps.
Relevance: C3 (the same qualitative ordering as C3, for sector ETFs and realized volatility; no GARCH forecast-error analysis and no single stocks in the forecasting target).

### Other items read or located
- Engle, R. F., Hansen, M. K., Karagozoglu, A. K. and Lunde, A. (2021), "News and idiosyncratic volatility: the public information processing hypothesis", Journal of Financial Econometrics 19(1), 1–38. Read: abstract, and the 2012 CREATES working paper (Engle, Hansen and Lunde, "And now, the rest of the news") in part. Firm-specific news counts for 28 large US firms, including an earnings-surprise category with contemporaneous and lagged effects, explain part of firm-specific volatility. News arrival is measured ex post; there is no ex-ante calendar forecast and no VaR.
- Hwang, S. and Satchell, S. (2001), "GARCH model with cross-sectional market volatility; GARCHX models", working paper WP01-16. Read: abstract. Cross-sectional market volatility improves the specification of daily return volatility in UK and US data but does not necessarily improve forecasts. Relevant to the market-shock half of C3.
- Hizmeri, R., Izzeldin, M., Nolte, I. and Pappas, V. (2022), "A generalized heterogeneous autoregressive model using market information", Quantitative Finance 22(8), 1513–1534. Abstract only: adding market realized measures improves individual-stock volatility forecasts by about 9.8 percentage points. Relevant to the market-shock half of C3.
- Xiao, X. and Zhou, C. (2018), "The decomposition of jump risks in individual stock returns", Journal of Empirical Finance 47, 207–228. Abstract only: a GARCH-jump model with systematic and idiosyncratic jumps and diffusive volatility, used for expected returns.
- Gao, C., Xing, Y. and Zhang, X. (2018), "Anticipating uncertainty: straddles around earnings announcements", Journal of Financial and Quantitative Analysis. Read in part: straddle returns around announcements are positive on average and higher for firms with more volatile past earnings surprises and higher historical return moments; no firm-history announcement-return forecast.
- Lundquist, D. P. and Eck, D. J. (2024), "Volatility forecasting using similarity-based parameter correction and aggregated shock information", arXiv 2406.08738. Abstract and application read: a GARCH forecast immediately after a news shock is adjusted additively using estimated shock effects from similar past events in other series; the application is an ETF around US presidential elections. Related in spirit to C4 (using analogous past events), not about earnings or VaR.
- Yee, B. (2025), "Beyond the event horizon: peak risk-adjusted performance in post-event markets", MPRA Paper 125993. Model section read: event volatility is the square root of a GJR-GARCH variance times a deterministic three-phase multiplier around earnings and FDA dates; the object is a return-to-variance ratio, with no VaR backtest.
- Adamski, Ł. and Ślepaczuk, R. (2026), "When the Fed speaks: dynamics and forecasts of the volatility surface", arXiv 2608.10693. Abstract read: an FOMC-date feature is added to a neural model of the implied-volatility surface. A calendar dummy as an ML input, for a different target.
- Rahimikia, E., Zohren, S. and Poon, S.-H., "Realised volatility forecasting: machine learning via financial word embedding", arXiv 2108.00480, and Zhang, Zhang, Cucuringu and Qian, "Volatility forecasting with machine learning and intraday commonality", arXiv 2202.08962. Texts searched: the first uses news text in which earnings-related phrases appear; the second contains no earnings term. Both target realized volatility, not VaR.
- Ormaniec, W., Pitera, M., Safarveisi, S. and Schmidt, T. (2022), "Estimating value at risk: LSTM vs. GARCH", arXiv 2207.10539. Text searched: simulated data and indices; no single-stock earnings treatment.
- A 2023 master's thesis at BI Norwegian Business School, "Forecasting realized volatility with earnings announcements and overnight returns" (abstract via search summary only): earnings announcements moderately improve realized-volatility forecasts for S&P 500 stocks and gradient boosting outperforms HAR.

### What was searched for and not found
No paper was found that reports VaR or ES breach rates of standard models on earnings-announcement reaction days for single stocks, or that expresses the value of the announcement date as a share of quantile loss or as a share of the gain of the best model over GARCH-t. No paper was found that adds an earnings-announcement dummy to a CAViaR or quantile-regression VaR model. No paper was found that gives a closed-form expected pinball loss under a rescaled Student-t on a subset of days or a rule for how the value of event information decays with the number of portfolio names. No paper was found that conditions GARCH forecast errors on whether a large shock was firm-specific or market-wide and reports opposite signs. No paper was found in which a firm-history announcement variance outperforms an option-implied one in forecast loss. These are statements about the searches run on the date above, which used a general web search engine and open repositories, not a citation database.

## 4. Not accessed or only partly accessed

- Deng (2008), dissertation chapter 3: full text restricted to the University of Illinois; abstract only. This is the main gap for C1.
- Dubinsky, Johannes, Kaeck and Seeger (2019), published article: not accessible; the 2006 working paper and 2017 slides were read instead, and the published version may contain predictive regressions not seen here.
- Maheu and McCurdy (2004), published article: the 2003 working paper was read instead.
- Milian (2023): publisher refused automated access; abstract only.
- Jones, Lamont and Lumsdaine (1998): abstract only.
- Patell and Wolfson (1979, 1981); Franses and Ghijsels (1999); Charles and Darné: not accessed.
- Muler and Yohai (2008); Harvey (2013): abstract or catalogue level only.
- Barth and So: the 2011 working paper was read; the 2014 published version was not.
- Connolly and Stivers (2005), Kim et al. (2024), Peng and Yao (2022), Xiao and Zhou (2018), Hizmeri et al. (2022), Branco et al. (2024), Bekaert and Wu (2000), Gaglianone et al. (2011), Bégin, Dorion and Gauthier (2020), Jeon, McCurdy and Zhao (2022): abstracts only; the last four were located as background and are not relied on above.
- Two non-academic items appeared only as search-engine summaries and could not be opened: a practitioner blog post describing an "event-aware" GARCH with a release-day variance multiplier for economic announcements (simulation only, per the summary), and a university course exercise that pairs single-stock VaR hit ratios with an earnings-day flag. Neither could be verified.
- Vendor risk-model documentation (Barra, Axioma, Northfield, Bloomberg) on earnings-date adjustments was searched for and not found.

## 5. Two later findings: the drift in the announcement effect, and the largest firms (search date 29 November 2026)

Checked after Sections 15 and 16 of the results note. Several publishers refused automated access; neither Beaver, McNichols and Wang paper was read in full. Read levels are given per source.

| Claim | Verdict | Closest papers |
|---|---|---|
| C6. The reaction to earnings announcements, as reaction-day variance relative to ordinary days, has grown for large US stocks (a multiple of about 6 in 2008-2013, 10 to 13 in 2016-2024), lowest in crisis years and highest in calm years | PARTLY ANTICIPATED: the rise and its dips after volatility spikes are known; the one-day series for large US stocks to 2024 was not found | Beaver, McNichols and Wang (2020); Thomas, Zhang and Zhu (2022); Cai, Fu, Lau and Zhang (working paper, 2025) |
| C7. On reaction days of the ten largest S&P 500 firms the index without that day's reporters is about 20% more variable than a GARCH model expects; other firms' reports show nothing | PARTLY ANTICIPATED: large firms move the index beyond their weight, the index without the announcer included; the daily variance against a volatility model and the top-ten contrast were not found | Patton and Verardo (2012); Ogneva, Xia and Ye (working paper, 2022); Christensen, Timmermann and Veliyev (2025) |

### Sources for C6

- Beaver, W. H., McNichols, M. F. and Wang, Z. Z. (2018), Review of Accounting Studies 23(1), 95-135. Read: abstract and the authors' school summary. US-listed firms, 1971 to 2011, three-day windows: the volatility ratio at announcements is 2.54 against 1.18 otherwise, 3.51 on average in 2002 to 2011 and 4.15 in 2011; larger for big firms.
- Beaver, W. H., McNichols, M. F. and Wang, Z. Z. (2020), Journal of Accounting and Economics 69(1), 101244. Read: abstracts of the published article and the 2017 working paper. A marked increase from 2001 to 2016 in return variability and volume at announcements; bundled guidance, analyst forecasts and reported line items explain a large part and an increase remains; one-day windows show about twice the three-day response. Yearly values not verified.
- Landsman, W. R. and Maydew, E. L. (2002), Journal of Accounting Research 40(3), 797-808. Abstract only. No decline over three decades; if anything an increase.
- Ball, R. and Shivakumar, L. (2008), Journal of Accounting Research 46(5), 975-1016. Abstract only. The four announcement windows explain 5% to 9% of annual return variation; a recent increase is only partly due to concurrent management forecasts.
- Shao, S., Stoumbos, R. and Zhang, X. F. (2021), Review of Accounting Studies 26(4). Read: the April 2019 working paper. 1973 to 2015: announcement returns explain about 10% of annual returns to 2003 and about 20% after.
- Thomas, J., Zhang, F. and Zhu, W. (2022), The Accounting Review 97(6), 417-443. Abstract, and the description in Cai et al. The ratio of event to non-event volatility is distorted by noise in the denominator; they recommend the difference. This is the published basis for the dips in crisis years.
- Cai, Fu, Lau and Zhang (working paper, July 2025), "Is there a global upward trend in the information content of earnings announcements?" Read in full. 58 countries with the US, 2000 to 2023, three-day abnormal variance ratio: about 1.9 in 2000 and 3.3 in 2023, with troughs in 2009 and 2021 attributed to market volatility after the crisis and COVID; concurrent disclosures explain 28% of the trend. The closest source: it extends past 2016 and shows the dependence on volatility, for pooled global firms.
- Sammon, M. (2025), Management Science 71(6), 4582-4598. Read: 2022 slides and the abstract. The share of annual volatility on earnings days rose from the 1990s to the 2010s, partly with passive ownership.
- Andrei, D., Friedman, H. and Ozel, N. B. (2023), Journal of Financial Economics 149(2), 179-217. Read: the 2021 working paper. Earnings response coefficients are higher on days of high VIX, which suggests the crisis-year dip in a variance ratio comes from its denominator.

### Sources for C7

- Patton, A. J. and Verardo, M. (2012), Review of Financial Studies 25(9), 2789-2839. Read: the 2009 working paper. S&P 500 constituents, 1995 to 2006: the announcer's realized beta rises on the announcement day (by 0.13 for good news, 0.08 for bad), about four fifths of it from higher covariance with other stocks; little variation by market value; the effect on market variance is assumed negligible. The mechanism only.
- Savor, P. and Wilson, M. (2016), Journal of Finance 71(1), 83-138. Read: the December 2011 working paper. A portfolio of announcers earns 9.9% a year and predicts aggregate earnings growth. The mechanism only.
- Chan, K. F. and Marsh, T. (2022), Journal of Financial Economics 144(3), 1022-1042. Abstract only. Beta is priced only on days when influential S&P 500 firms report early in the season.
- Ogneva, M., Xia, J. and Ye, T. (working paper, August 2022), "What moves the market? Individual firms' earnings announcements as drivers of index returns." Read in full (archived copy). The 100 largest firms, 2004 to 2021, index futures in 15-minute windows: the absolute index return is 0.5 basis points higher, a quarter of the effect of a macroeconomic announcement and above the 0.14 basis points the firm's own weight accounts for; declining over time. No split of the ten largest, no daily index without reporters, no volatility-model benchmark.
- Christensen, K., Timmermann, A. and Veliyev, B. (2025), Journal of Financial Economics 167, 104010. Read: the arXiv version. The 50 most liquid S&P 500 names after hours, 2008 to 2020, the index fund with the announcer's weighted price removed: an after-hours jump on 3.6% of days with no announcer, 30% when Apple reports, high for Amazon, Microsoft and Facebook, low for Tesla and Salesforce; 21% with seven to nine announcers. The closest source; jumps, not daily variance.
- Kim, Schonberger, Wasley and Yang (2024), The Accounting Review 99(4), 251-279 (also Section 3). Abstract only. Aggregated earnings information forecasts index volatility in an EGARCH with macroeconomic controls, most when more firms announce. In tension with "other firms show nothing".
- Barth and So (2014), also Section 3: option-implied announcement risk premia are larger for bellwether firms. Bonsall, Bozanic and Fischer (2013), Anilowski, Feng and Skinner (2007), Foster (1981): citations confirmed, abstracts only or not read.

## 6. The portfolio results: hedged books, heavy reporting days, bottom-up specific risk (search date 29 November 2026)

Checked after Sections 23 to 25 of the results note. A web search with page fetches, not a citation-database
search; PDFs were read by keyword in extracted text ("targeted" below), not cover to cover. Read levels are given
per source and statements are restricted to what was read.

| Claim | Verdict | Closest sources |
|---|---|---|
| C8. In long-only portfolios the value of the constituents' earnings dates to the VaR is gone by ten to twenty names; in hedged and long-short books it is not: announcements are a constant share of the book's variance (16% to 26%) at every size and the dates are worth a little over 1% of 2.5% tail loss in books of 200 to 400 names | Long-only half PARTLY ANTICIPATED in words; hedged half NOT FOUND | Frazzini and Lamont (2007); Cohen, Dey, Lys and Sunder (2007); Di Maggio, Franzoni, Kogan and Xing (2023); Bollerslev, Law and Tauchen (2008); MSCI (Mashtaler and Meng 2015) |
| C9. On the days when the largest share of a hedged book reports, a standard 2.5% VaR is breached on 6% to 9% of days | NOT FOUND | Kim, Schonberger, Wasley and Yang (2024); Chan and Marsh (2022) |
| C10. A bottom-up risk model (factor variance plus name-level specific variance) has the same failure unless the specific-risk forecast knows the date; a masked filter with a variance multiple on the specific return repairs it | PARTLY ANTICIPATED: vendors know the problem and adjust specific risk around events, by option-implied volatility or news flow, not by the calendar; no published measurement by announcement day was found | Menchero, Orr and Wang (2011, Barra USE4 notes); MSCI Barra US trading model (2015); Axioma US Trading Horizon model (2022 release); Northfield near-horizon models |
| C2 again. A closed form for the value of a scheduled event to a quantile forecast, with the pairwise correlation for portfolios | Ingredients only, as in Section 1 | Holzmann and Eulert (2014); Dimitriadis and Puke (2026); Krüger and Ziegel (2018); Dubinsky, Johannes, Kaeck and Seeger (2019) |

What this changes in how the results are stated.

- **Hedged books (C8).** The identity behind the result (a reporter's variance diversifies at the same rate as any
  idiosyncratic variance, so its share of idiosyncratic variance does not depend on the number of names) is
  textbook diversification algebra and should be presented as such. The claim is the measurement and its
  consequence for a VaR. The long-only half must be credited: Frazzini and Lamont say announcement-month volatility
  is largely idiosyncratic and diversifies away in portfolios of many stocks, and Cohen et al. argue announcement
  risk should be diversifiable. The stock-level share of variance on earnings days is documented (a 2025
  practitioner note puts it near 15% of total stock variance; Ball and Shivakumar 2008 report 5% to 9% of annual
  return variation), so the 16% to 26% book-level share should be introduced as that stock-level fact surviving
  the hedge, not as a new magnitude.
- **Bottom-up specific risk (C10).** This is the most exposed claim. The comparison a reader from a risk vendor will
  ask for is against an option-implied adjustment of specific risk, which is what the MSCI and Axioma short-horizon
  models use. Section 9.3 of the results note already has the single-name version of that comparison on the CRSP
  panel (the firm's announcement history against the option-implied announcement variance); the book-level version
  is Section 26 of the results note: the implied-volatility ratio leaves 93% of the excess breaches on heavy
  reporting days and the calendar adds 84% to 97% of its own value on top of it. Do not claim that practice ignores earnings in specific risk: say that the published methods
  found use implied volatility or news flow, and that none found publishes the failure by announcement day or a
  calendar-driven forecast.
- **Not read and must be before C10 is claimed:** Paleologo (2025), The Elements of Quantitative Investing, section
  6.4.3 ("Short-Term Idio Update"), and Paleologo (2021), Advanced Portfolio Management, sections 8.2.1 and 8.3,
  which discuss risk management around earnings trades. Only tables of contents and a sample chapter were
  accessible.

### Sources for C8 and C9

- Frazzini, A. and Lamont, O. (2007), "The earnings announcement premium and trading volume", NBER Working Paper
  13090. Read: targeted full text. States that announcement-month volatility is largely idiosyncratic and
  diversifies away in portfolios holding many stocks; the announcer portfolio always holds at least 161 firms.
  Long-only; no risk forecast.
- Cohen, D., Dey, A., Lys, T. and Sunder, S. (2007), Journal of Accounting and Economics 43, 153-180. Read: the
  2004 working paper, targeted. Announcement risk should be diversifiable; dropping announcers from a diversified
  portfolio lowers its standard deviation by 3.1%. Long-only.
- Di Maggio, M., Franzoni, F., Kogan, S. and Xing, R. (2023), "Avoiding idiosyncratic volatility: flow sensitivity
  to individual stock returns", NBER Working Paper 31360. Read: abstract and targeted passages. The announcement-day
  spike is largely idiosyncratic and has a negligible effect on a diversified fund's volatility at the quarterly
  horizon; institutions cut exposure before announcements.
- Bollerslev, T., Law, T. H. and Tauchen, G. (2008), "Risk, jumps, and diversification", Journal of Econometrics
  144, 234-256. Read: targeted. Forty large stocks, 2001 to 2005: the equal-weighted index jumps far less often
  than its components. Not about earnings or hedged books.
- Mashtaler, O. and Meng, G. (2015), "Employing implied volatility to improve short-term risk forecasts of equity
  models", MSCI slides. Read: full slide text. An implied-volatility adjustment whose factor part improves forecasts
  for long portfolios and whose specific-risk part helps active portfolios: the same long-against-active contrast,
  not about earnings and without the identity.
- Kim, Schonberger, Wasley and Yang (2024), The Accounting Review 99(4) (also Sections 3 and 5): search summary
  only; earnings information forecasts index volatility best when more firms announce on a day. Chan and Marsh
  (2022), Journal of Financial Economics 144: abstract only; days when many large firms report. Both are index-side.
- Practitioner commentary on dispersion (Cboe, July 2026; S&P Dow Jones Indices, 2015 and 2024): search or fetch
  summaries only. Stock-return dispersion rises and component correlation falls in earnings months, the
  index-level mirror of C8. No academic paper on implied correlation in the reporting season was found.
- Avellaneda, M. and Lee, J.-H. (2008 working version), "Statistical arbitrage in the US equities market": keyword
  scan. Earnings appear only as a reason for the estimation window; nothing on announcement risk.

### Sources for C10

- Menchero, J., Orr, D. J. and Wang, J. (2011), "The Barra US Equity Model (USE4): Methodology Notes", MSCI. Read:
  targeted (specific-risk section). Earnings announcements can produce extreme jumps in specific returns that make
  time-series specific-risk forecasts unreliable, so fat-tailed names are blended toward a structural model. That
  makes the forecast less responsive to announcements, and there is no calendar input.
- MSCI (2015), Barra US Total Market Equity Trading Model, datasheet, with the Mashtaler and Meng slides. Read:
  targeted. The latest specific-risk forecast is scaled by the stock's implied-to-model volatility ratio to capture
  event risk; bias statistics by size decile improve. Earnings are not named.
- Qontigo (3 February 2022), press release for the Axioma US Trading Horizon model. Read: page summary. An
  implied-volatility adjustment said to capture uncertainty around events such as earnings announcements; no method
  paper found. The October 2025 worldwide trading-horizon fact sheet (read: targeted) lists an exponentially
  weighted specific variance with a cross-sectional adjustment and no earnings input.
- diBartolomeo, D. (2018), "A tale of two WYNNers", Northfield; and Northfield notes of 2011, 2015 and 2018 on
  near-horizon and news-conditioned risk. Read: full text of the first, targeted for the others. A single stock's
  near-horizon risk estimate rises ahead of a scheduled announcement through press coverage; the adjustment is
  driven by news flow, not the calendar. No portfolio, no backtest.
- Not accessed: Paleologo (2021; 2025), the sections named above; Isichenko (2021); Grinold and Kahn; diBartolomeo
  and Warrick (2005); the Axioma US Trading Horizon handbook; the Barra trading-model methodology notes.

### Searched for and not found

Any statement or measurement that earnings variance is a constant share of idiosyncratic variance or does not
diversify in a market-neutral, long-short, statistical-arbitrage or pairs book; any VaR or ES backtest for such
books tied to earnings dates, or exception clustering attributed to the reporting season; any vendor document
with a calendar-driven specific-risk forecast or bias statistics for announcers against non-announcers; any
broker or clearing-house margin add-on for scheduled earnings beyond one retail broker's notice; a closed form for
the value of scale information to a quantile forecast. Paywalled papers and client-only vendor documents may
contain what was missed.

## 7. Scheduled days in the tail of single-stock returns (search date 1 December 2026)

Checked after Section 32 of the results note. A web search with page fetches; PDFs read by keyword in extracted
text ("targeted"). Several publisher pages and SSRN were blocked, so absence is weaker than it looks.

| Claim | Verdict | Closest sources |
|---|---|---|
| C11. Reaction days are 1.6% of days and 18% to 27% of a stock's worst 1% of days by standardized return, 37% to 62% of its worst 0.1%, the same for gains | PARTLY ANTICIPATED: the fact is in print for both tails; the gradient by depth on one definition is not | Ak, Rossi, Sloan and Tracy (2015); Nguyen and Truong (2018); Maheu and McCurdy (2004) |
| C12. Leaving the reaction day and the day after out of a GARCH-t fit raises the degrees of freedom by 1.0 to 1.3 for 94% of stocks, halves the excess kurtosis of the residual, and closes a quarter to a half of the distance to equity ETFs | NOT FOUND; the mixture idea is old | Roll (1988); Blanc, Chicheportiche and Bouchaud (2014); Maheu and McCurdy (2004) |
| C13. The share is larger after 2016 than in 2008 to 2013, and low in crisis years | PARTLY ANTICIPATED through 2014 and 2015, the crisis dip included | Ak et al. (2015); Nguyen and Truong (2018) |

What this changes in how Section 32 is stated.

- **The headline share is not ours.** Ak, Rossi, Sloan and Tracy classify 686 stock price crashes of July 2012 to
  June 2014 by hand and attribute 67.9% to earnings announcements and another 9.9% to preannouncements or guidance;
  their crash is a stock-half-year in the top 5% of one of three measures, which is about as deep as our 0.1%. Their
  Figure 1 has the share of crashes at announcements rising from about 20% in 2001 to almost 70% in 2014, with a
  temporary decline in 2008 and 2009. Nguyen and Truong do the right tail: of the highest-decile maximum daily
  returns in a month, 18.3% fall in a five-day earnings window against about 8% by chance, 12.3% in 1973 to 1994
  and 23.3% in 1995 to 2015. So "most of a stock's extreme days are earnings days, increasingly" must be cited to
  them. What Section 32 adds is the gradient at four depths within each stock's own distribution, both tails on one
  definition with a one-day reaction window, standardized against raw returns, and the split of the rest into
  market days and the firm's own.
- **The rise from 2000 to 2003 is documented** (Ak et al.; Nguyen and Truong), so the test proposed in the worklist
  (extending the panel into the 1990s) would repeat known work and is dropped. Their 2008 and 2009 decline also
  means our holdout's test period is a depressed baseline; C13 should be stated against a pre-crisis window as
  well.
- **The effect on the fitted tail is the part to claim.** No paper was found that masks or dummies earnings days in
  a GARCH-t likelihood and reports the change in degrees of freedom or residual kurtosis for a panel of stocks, or
  that ties the gap between stocks and indices to announcements. Roll (1988) is the ancestor: removing news dates
  changes sample kurtosis, which he reads as a mixture of return distributions. Blanc et al. (2014) fit ARCH models
  with Student-t residuals to overnight and intraday returns of US stocks and get 13.5 degrees of freedom intraday
  and 3.61 overnight. Maheu and McCurdy (2004) tried an earnings dummy in a GARCH-jump model for single stocks and
  report it imprecisely estimated.
- **A contrary literature to address.** High-frequency studies find most jumps are not news (Bajgrowicz, Scaillet
  and Treccani 2016; Joulin et al. 2008). They measure the trading session; earnings arrive outside it. Aït-Sahalia,
  Li and Li (2024) find at least 85% of intraday jumps have no identifiable news and 96% of overnight jumps do.
  Kapadia and Zekhnini (2019) are reported, secondhand, to find a 13% overlap between daily idiosyncratic jump days
  and earnings days; the primary text was not accessible and must be read, since their jump is a move beyond three
  conditional standard deviations, a depth at which our share is near 20%.

### Sources

- Ak, B. K., Rossi, S., Sloan, R. and Tracy, S. (2015), "Navigating stock price crashes", working paper (a published
  version in the Journal of Portfolio Management, 2016, is an unverified lead). Read: targeted (introduction, crash
  definitions, results, Table 2, the text on Figure 1). Sample July 2001 to July 2014, returns adjusted for the
  Russell 3000.
- Nguyen, H. and Truong, C. (2018), "When are extreme daily returns not lottery? At earnings announcements!",
  Journal of Financial Markets 41, 92-116. Read: the 2017 working paper, targeted; the published abstract by search
  summary only. US stocks, 1973 to 2015.
- Maheu and McCurdy (2004), also Sections 2 and 6. Read: the working paper, targeted: 16% of IBM's inferred jump
  days and 23% of Intel's are earnings announcement days; only about 20% of scheduled announcements produce a jump.
- Roll, R. (1988), "R-squared", Journal of Finance 43(3), 541-566. Read: abstract only.
- Blanc, P., Chicheportiche, R. and Bouchaud, J.-P. (2014), Physica A 402, 58-75. Read: targeted. US stocks, 2000
  to 2009.
- Andersen, T. G., Bollerslev, T., Frederiksen, P. and Nielsen, M. Ø. (2010), Journal of Applied Econometrics 25(2),
  233-261. Read: the working paper, targeted. Returns of the 30 Dow stocks standardized by realized volatility are
  much closer to Gaussian, jumps being the remaining obstacle; the jumps are not linked to earnings.
- Albuquerque, R. (2012), Review of Financial Studies 25(5), 1630-1673. Read: the working paper, targeted. Periodic
  announcement events make the unconditional firm return a mixture of normals; applied to skewness.
- Lee and Mykland (2008); Lee (2012); Bradley, Clarke, Lee and Ornthanalai (2014); Christensen, Timmermann and
  Veliyev (2025); Bajgrowicz, Scaillet and Treccani (2016); Aït-Sahalia, Li and Li (2024); Joulin, Lefevre, Grunberg
  and Bouchaud (2008); Boudoukh, Feldman, Kogan and Richardson (2013 working paper). Read: targeted passages of
  working-paper versions. They report the probability of a jump given an announcement, or intraday jumps only; none
  gives the share of a stock's extreme daily returns that are earnings days by depth.
- Not accessed beyond abstracts or summaries: Kapadia and Zekhnini (2019); Jeon, McCurdy and Zhao (2022); Savor
  (2012); Jiang and Zhu (2017); Jiang and Yao (2013); the GARCH-outlier papers (Franses and van Dijk 1999; Carnero,
  Peña and Ruiz; Charles and Darné; Verhoeven and McAleer 2004), none of which, in what was seen, ties outliers to
  earnings dates.

### Searched for and not found

A table of the share of the top or bottom 5%, 1%, 0.5% or 0.1% of a stock's daily returns that are earnings days; a
GARCH or GARCH-t fit with earnings days masked that reports degrees of freedom or residual kurtosis; kurtosis or a
tail index of daily stock returns with and without earnings days; a paper attributing the gap between stocks and
indices in tail thickness to firm announcements; tail-specific trend evidence after 2015 beyond Christensen et al.
