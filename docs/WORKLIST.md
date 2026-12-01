# Revision worklist

What is left to do on the paper, by theme. Status: OPEN, RUNNING, DONE, DECIDE (needs the author's call). Evidence for
each DONE item is in the file named beside it. Nothing is cut from the manuscript until the writing-out pass is done;
cutting is a separate, later pass.

Last updated 2026-12-01.

## 0. Where the paper stands

The manuscript in `submission/` is revision R67. The results produced since then (`docs/SHOCK_RESPONSE_RESULTS.md`,
`docs/PANELS_PRECOMMIT.md`, `results/paper/diagnostics/r69` to `r75`) are not in the text yet. They change what the paper
is about, so the next step is a rewrite around them, not an edit of R67.

**Update, 30 November 2026.** The results of items 7.20 to 7.28 (results note, Sections 19 to 27) move the centre of
the paper. The question the evidence now answers is what an earnings announcement date is worth to a forecast of
tail risk, for one stock and for a portfolio. Four findings: (1) one stock: the 2.5% VaR is breached on 18% to 25% of
announcement days and the date is worth 5% to 9% of tail loss, on three panels; (2) with the date and the firm's own
announcement record as inputs the choice of model is worth about 1%; (3) in portfolios announcements are a constant
12% of firm-specific variance, so the value is gone by twenty names long-only, levels off near 1.2% in books with
no factor risk, and is gone once a quarter to a half of the variance is a common factor; (4) scaling risk by
option-implied volatility does not repair reporting weeks and the dates do. Withdrawn: that a combined classical
model is level with the flexible models (7.22), and that the result holds for hedged and long-short books in
general (7.28). The five steps below are the earlier plan and are kept for the record; the outline is being settled
with the advisor.

**The paper the evidence now supports.** One question: when a flexible tail-risk model beats GARCH on stocks, what has
it learned? The answer in five steps, each with its own table:

1. **Where.** The gain sits on the days after one large shock: 8 to 9% of tail loss at the 1% and 2.5% levels on the
   tenth of stock-days with the highest score, against 1 to 2% elsewhere.
2. **Why.** GARCH(1,1) carries a large shock into its variance for as long as its persistence parameter dictates. On
   stocks only about a tenth of that extra variance is real (lambda near 0.1). The closed-form response of the
   GARCH recursion predicts GARCH-t's breach rate by shock age and by name with no free parameter, and with the
   pre-test lambda it predicts the size of the flexible models' gain panel by panel.
3. **What the shocks are.** Three quarters are earnings announcements, and lambda is low for any shock that is the
   firm's own. After market-wide shocks lambda is near 1 or above, which is why nothing beats GARCH-t on equity ETFs.
4. **The other half of the same fact.** On announcement dates and the day after, 3% of days, the 2.5% VaR of every
   model is breached 13 to 15% of the time. A calendar is worth 5 to 8% of tail loss to every model at 2.5% and 9 to
   15% at 1%, two to four times the gap between GARCH-t and the best flexible model.
5. **What is left.** With the calendar as an input to every model (US large caps), the flexible models beat a GARCH-t
   fitted with announcement days masked by about 1% at both levels. Of the best model's 7.7% over GARCH-t, the
   calendar GARCH-t delivers 6.5%; the same flexible model without the calendar delivers 2.1%.

Evidence for steps 4 and 5 and for the origin split is in `docs/EARNINGS_CALENDAR_RESULTS.md`.

**Core and support.** The paper's claims are steps 1 to 5 on stocks. Everything else supports one of them and
belongs in one table or the appendix: the other asset classes (they show lambda near 1 where nothing beats GARCH-t),
the Federal Reserve days (the calendar effect is specific to earnings), the simulation (the estimator of lambda
works), the multi-model tests (the comparisons survive a formal test). No further breadth is planned. What is open
is depth on the five steps (items 7.7, 7.9, 7.11) and then the writing.

DECIDE: whether steps 4 and 5 are the paper's main result or a section of it (see 1.12).

## 1. Framing and contribution

| ID | Point | Status | Action |
|---|---|---|---|
| 1.1 | Abstract and introduction must state the question, the answer and the numbers | OPEN | Rewrite: one question, the four steps above, numbers at 1% and 2.5% |
| 1.2 | The contribution is a finding about flexible models, not a new estimator | OPEN | Introduction paragraph listing the contributions as findings; the estimator is the instrument |
| 1.3 | The scale-versus-shape decomposition must be the first result a reader meets | OPEN | Its own table in the main text, at 1% and 2.5% |
| 1.4 | Cite each ancestor of the estimator at first use (FHS, GARCH-EVT, quantile learners, pooling) | partly DONE (R65) | Sweep again after the rewrite |
| 1.5 | One specification per claim, named every time | partly DONE (configuration table, R63) | Reduce to the two-by-two design: standard or robust scale, Student-t or learned tail |
| 1.6 | Economic size of the effect | DONE (`r69_tail_levels.json`, `r71/`) | GARCH-t's VaR is about twice as wide as the corrected one in the first week; breach rate 0.4% against a nominal 2.5% |
| 1.7 | The attribution must hold for more than one flexible model | DONE (`r70_neural_quantile.json`, panels) | Pooled trees, SAV-CAViaR and a returns-space neural network |
| 1.8 | Scope across asset classes | DONE (`docs/PANELS_PRECOMMIT.md`, `r71/`) | State as a result: lambda by asset class, one table |
| 1.9 | Prior work on outliers and announcements in GARCH must be credited | OPEN | Franses and Ghijsels (1999), Carnero, Pena and Ruiz (2007), Grane and Veiga (2014), Muler and Yohai (2008), Harvey (2013), Andersen, Bollerslev and Diebold (2007); add Jones, Lamont and Lumsdaine (1998) on announcement shocks that do not persist, and the earnings-announcement volatility literature. Say exactly what is new: the attribution of flexible models' VaR gains, lambda measured across asset classes, the closed-form test, the earnings share |
| 1.10 | Title | DECIDE | Keep the R63 question title or shorten |
| 1.12 | The earnings calendar | DECIDE | Steps 4 and 5 above change the headline from "flexible models discard one-off shocks" to "single-stock VaR comparisons are mostly about a missing calendar". Decide which leads. Before either: 7.7, 7.8, 7.9 |
| 1.11 | Structure | DECIDE | Proposed: introduction; framework (location, scale, shape; the two-by-two design; model table); data and evaluation; where; why (closed form, lambda, earnings); other panels; conclusion with limitations |

## 2. Evaluation design

| ID | Point | Status | Action |
|---|---|---|---|
| 2.1 | Main criteria: 1% and 2.5% quantile loss and the joint VaR and ES loss; the eleven-level average second | DONE in results (`r69`, `r72`), text OPEN | Lead every table with the two levels |
| 2.2 | State the quantile grid and weights for every comparison | OPEN | One sentence per table |
| 2.3 | GARCH-EVT, FHS and the pooled model with and without the tail on the same rows and filter | DONE (appendix; `r75` shows EVT and FHS share GARCH-t's conditional miscoverage) | Move to the main text |
| 2.4 | Conformal adjustment reported separately from the tail model | DONE | Consider moving all conformal material to the appendix |
| 2.5 | A robust filter as a primary benchmark | DONE | Row in the main table |
| 2.6 | One paragraph on which family each multiplicity adjustment controls | OPEN | |
| 2.7 | No test statistic before the test is defined | OPEN | Reorder: design, then tests, then results |
| 2.8 | Name the HAC estimator at first use (Newey-West, Bartlett kernel, 10 lags, per-date series) | OPEN | |
| 2.9 | Define the "frontier" with an equation: the conditioning variable, the bins, the loss difference | OPEN | With D as the conditioning variable this becomes one regression (`r75`) |
| 2.10 | Sample description: how the 200 names were chosen | facts found, text OPEN | First 200 in sort order of 335 complete-history names (74 large caps, 126 small caps) from a 720-name CRSP pull; all survive to 2024. Say so, and lean on the public-data panels for replication |
| 2.11 | Holdout selection rule differs from the design panel's | OPEN | State both rules side by side |
| 2.12 | Formal multi-model tests | DONE (`r72/`) | Hansen's SPA and model confidence sets, after-shock days and other days |
| 2.13 | Formal conditional tests | DONE (`r75/`) | Coverage and predictive ability conditional on D |
| 2.14 | Simulation with known processes | DONE (`r73_simulation.json`) | One table |
| 2.15 | International stock panel | DONE (`docs/PANELS_PRECOMMIT.md`, deviation 3) | Price files contain unadjusted corporate actions and stale feeds; the screened rerun is the one to report, with the as-registered run beside it |

## 3. The score

| ID | Point | Status | Action |
|---|---|---|---|
| 3.1 | Why a maximum of three signals | OPEN | Drop the composite from the main text; the kurtosis signal alone was already the headline |
| 3.2 | Why these window lengths | DONE (`r69`, windows 21 to 250 days) | One robustness row |
| 3.3 | "Jump indicator" is neither | OPEN | Rename; reserve "jump" for the literature's use |
| 3.4 | The score mostly records one recent shock | DONE | Lead with it |
| 3.7 | What decides lambda | DONE (`r76/`, block H) | Firm-specific against market-wide shocks, within equities; does not order crypto, currencies or the other ETFs |
| 3.5 | A score derived from the model instead of chosen | DONE (`r71/`, block F; `r75/`) | D, the share of tomorrow's GARCH variance due to one past shock. DECIDE: replace the kurtosis score by D in the main text, or keep kurtosis as the pre-registered score and present D as its explanation. D is the better locator on the CRSP panel, about equal on US large caps |
| 3.6 | The cross-sectional regression of the score needs an equation and a table, or should go | OPEN | Likely superseded by the regressions on D |

## 4. Notation and exposition

| ID | Point | Status | Action |
|---|---|---|---|
| 4.1 | Write the tree estimator as a sum over the fixed level grid; define every symbol before use | OPEN | |
| 4.2 | Tail stage in the paper's own notation | OPEN | One notation table |
| 4.3 | Calibration stage described in full or moved to the appendix | OPEN | |
| 4.4 | Index sets defined once (which rows each stage is fitted on) | OPEN | |
| 4.5 | One algorithm for the whole pipeline in the main text | OPEN | |
| 4.6 | Two passages disagree on which rows the shape and tail fits use | code checked, text to verify | |
| 4.7 | Feature table: name, formula, lag | OPEN | |
| 4.8 | Define the rearrangement operator at first use | OPEN | |
| 4.9 | Spell out every abbreviation at first use | OPEN | |
| 4.10 | "Amortized" | partly DONE | Replace by "pooled" |
| 4.11 | No jargon before its definition | partly DONE | Sweep after the rewrite |
| 4.12 | Every claim names the estimate, its uncertainty and the test | partly DONE | |
| 4.13 | Delete asides that interrupt | OPEN | |
| 4.14 | Plain declarative prose; informative abstract | partly DONE | |
| 4.15 | Topic sentence per paragraph; check transitions | partly DONE | |
| 4.16 | Realized GARCH: "fitted to daily returns and a daily realized measure built from intraday data" | OPEN | |
| 4.17 | Sentence on the innovation law in the tail stage | OPEN | Rewrite or delete |
| 4.18 | Numbers in tables, findings in text | OPEN | |

## 5. Theory

| ID | Point | Status | Action |
|---|---|---|---|
| 5.1 | The elicitability lemma is standard | DONE (appendix, labelled) | Keep in the appendix or delete; DECIDE |
| 5.2 | The conformal proposition is standard | OPEN | Cite, do not state as a result |
| 5.3 | Say beside the estimator that conformal coverage is marginal | OPEN | |
| 5.4 | The closed-form shock response as the paper's formal element | DONE in results (`r71`, `r73`) | State as a proposition with a three-line proof: exact linearity of the recursion in one squared return; half-life log(0.5)/log(beta); breach rate and VaR ratio as functions of D and lambda |

## 6. Audit findings still open (`docs/AUDIT_2026-11.md`)

| ID | Point | Status |
|---|---|---|
| M2 | Capped-GARCH text still carries the unfair number; fair run is +0.35% (DM 2.65) at three sigma | text OPEN |
| M4 | Realized-volatility table's "daily core" is not the accuracy layer | OPEN |
| M5 | Cross-sectional regression is form-dependent | OPEN (see 3.6) |
| M6 | Transfer result holds names out but not dates; weak benchmark | OPEN |
| M7 | Cold-start ablation: the characteristics arm includes own trailing volatility | OPEN |
| M9 | Ten-day comparison mixes ES conventions | OPEN |
| M10 | Synthetic-truth job: VaR level and DM indexing | OPEN |
| L2 to L10 | Script-level items (missing generator for one result file, delisting rows, optimiser budgets, quadrature, labels, Kupiec conventions) | OPEN |

Several of these sit in sections that the rewrite may drop. Fix what stays; for what goes, record that it went.

## 7. Other

| ID | Point | Status | Action |
|---|---|---|---|
| 7.1 | GJR-skew-t: beaten on quantile loss, tied on the joint loss; say which | OPEN in text | `r75` adds the reason: its hit rate falls with D exactly as GARCH-t's does |
| 7.2 | The post-shock gain is smaller on US large caps (5%) than on the CRSP panel (8%) | explained (`r71`) | Smaller shocks and a higher lambda among non-earnings shocks; report both |
| 7.3 | Limitations paragraph | OPEN | Daily data only; lambda is a pooled average; survivor-tilted public panels; earnings dates from a free source and missing for a quarter of the CRSP names; the corrected GARCH-t under-covers because GARCH-t is too narrow on ordinary days |
| 7.4 | Length | deferred | Write out first, cut later |
| 7.5 | Preprint | DECIDE | Replace after the rewrite |
| 7.6 | Citations added in R65 and R67 were checked at abstract level only | OPEN | Read the full texts |
| 7.8 | Flexible models with the calendar as a training feature | DONE on US large caps (`r79/`) | Not possible on the CRSP panel without rerunning its training pipeline; DECIDE whether to do that |
| 7.9 | Prior work | READ (drift and largest firms added 29 November, Section 5), one item OPEN | `docs/PRIOR_WORK.md`: five claims checked against about thirty sources, each labelled with how much was read. Every claim is partly anticipated and none in full; the note lists the citations each claim needs and how it narrows. Open: the full text of Deng (2008, chapter 3); the published Dubinsky et al. (2019); Milian (2023) |
| 7.10 | Scheduled one-offs outside stocks | DONE for Federal Reserve decision days (`r80/`) | Small effect; one paragraph. Not pursued further |
| 7.12 | The earnings result on the CRSP panel with full coverage | DONE | `tools/r81_canon_calendar.py`: 186 names with an I/B/E/S calendar, the announcement timed, every model retrained with the calendar. Same answer as US large caps (results note, Section 7). The earlier steps (r71, r76, r78) were rerun on the I/B/E/S calendar and the tables and quoted figures in both results notes regenerated (results note 12.1; 29 November). One comparison moved: like for like, the trees on the robust scale beat the masked GARCH-t by 2.0% at 2.5% and 1.9% at 1%, not 1.3% and 0.7% |
| 7.13 | Both fixes in one GARCH-t, against every model with the calendar | DONE | `tools/r82_two_fix_garch.py`, results note Section 8. The calendar is worth 5.5 to 8.5 points to every model. The two-fix GARCH-t gets 92% (CRSP) and 85% (US large caps) of the best model's gain and stays 0.8% to 1.2% behind the flexible models. The shock correction adds 0.8% on the CRSP panel and nothing on US large caps |
| 7.14 | What the flexible models' last 1% is | HALF explained | `tools/r84_last_percent.py`, `tools/r87_last_percent_2.py`, results note 9.2 and 11. A six-coefficient rescaling fitted on pre-test rows (narrower after a firm-specific shock, wider after a market-wide one, pulled toward the panel's volatility level) closes 48% (CRSP) and 42% (US large caps) of the gap. A linear fit to the flexible models' own forecasts recovers 84% to 93% of their margin. Open: the other half |
| 7.15 | An equation for the value of information | DONE; see 7.19 for a correction | `tools/r83_information_value.py`, results note 9.1. Predicts the calendar's value within 0.2 to 1.4 points on both panels and its decay with portfolio size. Open: the variance-share formula with unequal volatilities; Fed days and the shock correction priced with the same equation; novelty check against the literature on quantile scores |
| 7.16 | A second clock for the announcement variance | DONE | `tools/r85_two_clock.py`, results note 9.3. The firm's own announcement history is worth 8% to 10% on reaction days and half a percent over all days, and beats the flexible models there. Option-implied variance from the option chain is worse than the firm's history on the CRSP panel. Open: the option comparison split by company size; the multiple-or-addition question |
| 7.17 | The equation applied to other information | DONE | `tools/r86_price_partitions.py`, results note Section 10. A placebo and Fed days price at zero; shock origin prices at 0.3% and delivers it on both panels; the volatility state prices at zero. Open: read Holzmann and Eulert (2014) and the quantile-score literature in full; intervals for V; an expected-shortfall version |
| 7.18 | The portfolio law with unequal weights; the S&P 500 | DONE | `tools/r93_sp500_weights.py`, results note Section 15. V matches the realized gain in 720 random weighted books; the index does not need the calendar (law's earnings share of variance 0.2% in 2016, 1.1% in 2024); a book needs it under about ten effective names. Open: on reaction days of the ten largest firms the rest of the index is about 20% more variable (t = 2.9, not stable by period), which the law leaves out; prior work checked (`docs/PRIOR_WORK.md`, Section 5): the effect of large firms on the index is known, the daily variance figure is not, and the null for other firms is contested; a side remark at most |
| 7.19 | One formula for information of any size; bands; the equation on its own sample | DONE, with a correction to 7.15 | `tools/r94` to `r97`, results note Section 16. A single scale family prices small information within 0.3 points after the fact and misses the calendar by 10% to 20%; the nested form (types with their own tails, a continuous scale within type) is 0.8 to 1.2 points low before the fact. The equation of 7.15 runs 0.6 and 1.4 points high on the rows it is fitted to (reaction-day returns are not symmetric and are smaller when volatility is high); its close forecasts on the two recent panels were partly that error cancelling against growth in the calendar effect (0.9 and 1.9 points between periods). Fitted on the loss side with sigma weights it is within 0.5 points of its own sample. The portfolio V of 9.1, 14 and 15 has the same fault (results note Section 17, `r98/`): with kappa matched to the sample it is a quarter to a half too high; the decay with the number of names and the index result are in the realized gains and stand. Open: restate 9.1, 14 and 15 accordingly in the paper; bands that include drift between periods. The one candidate for an expression that returns its own sample (announcement variance as a separate component, `tools/r99_additive_form.py`, results note Section 18) FAILED its pre-stated test; the equation goes into the paper as an accounting with its error stated (best version: day types, loss-side sigma-weighted tails, within about half a point), not as a predictor |
| 7.20 | The three fixes in one classical model against the flexible models with the calendar | DONE | `tools/r100_combined_classical.py`, results note Section 19. Gains 10.3% (CRSP) and 7.5% (US large caps) over GARCH-t at 2.5% against 10.7% and 7.7% for the best flexible model; within 0.2% to 0.4% of the best flexible model's loss (DM -1.2 to -0.3) and inside the 90% model confidence set at both levels on both panels; ahead by 6% to 11% on reaction days, behind by 0.6% to 1.0% on ordinary days. This is the paper's central table. On the joint VaR-ES loss (`tools/r101_combined_joint_loss.py`, Section 20): level with the flexible models on US large caps and at 1% on the CRSP panel; at 2.5% on the CRSP panel the neural network is ahead (DM -2.8, combined model outside the 90% confidence set, 92% of the best reduction over GARCH-t). The reaction-day lead counts for less on FZ0 than on quantile loss. So the claim is 92% to 99% of the gap closed on either score, not "level" without qualification. An ES of their own for the flexible models: done in 7.21 |
| 7.21 | The combined model on a panel it was not built on; the flexible models with an ES of their own | DONE | `tools/r102_frozen_test.py`, results note Section 21. The code rebuilds both development panels exactly. Holdout panel (199 CRSP stocks, test 2008 to 2013), pass rule fixed in advance: holds (DM against the best flexible model +0.4 at 2.5% and 0.0 at 1%, inside the 90% set). The calendar repeats (5.1% and 7.9% over GARCH-t) and so does the firm's announcement variance (+0.28 and +0.46 points, DM 2.8 and 3.1); the six-number rescaling does not (-0.14 and -0.17 points), and the flexible models' ordinary-day margin is absent there too: no flexible model is ahead of even the calendar-only GARCH-t by a DM below -2. An ES of their own does not improve the flexible models; Section 20's verdicts stand. For the paper: the calendar and the announcement variance are the general result (90% or more of the best flexible model's gain on all three panels); the rescaling is a description of what the flexible models learned on the two later panels, not a third general fix. Three of the predictions failed (the rescaling's gain, the cost of carrying parameters across decades, own-ES models ahead on US large caps) and are recorded |
| 7.22 | Is the classical lead on reaction days an input or a form; the calendar hybrid | DONE | `tools/r103_history_input.py`, results note Section 22. The flexible models retrained with the firm's announcement history as an input: it closes three quarters or more of the reaction-day gap for the trees on the two CRSP panels and about half on US large caps (2.5%), and the classical lead stays significant only on US large caps (3.9% to 4.5%). The hybrid (a flexible model on other days, the firm-level formula on the reaction day; nothing fitted) is the lowest-loss model of seventeen at 2.5% on both later panels; the combined classical model is behind it by 0.6% to 1.0% (DM -2.3, -3.0) and outside the 90% set on the CRSP panel; level on the holdout. For the paper: the claim is about two inputs (the date and the firm's own announcement record: 86% to 100% of the best model's gain), not about a classical model matching the flexible ones; "level with the flexible models" in 7.20 and 7.21 held against models that lacked one of its inputs. Which model when: the formula on the reaction day, a flexible model on other days where it helps (the later panels). One prediction failed in the classical model's favour (on equal inputs it stays within DM -2 on the CRSP panel at 2.5%). Open: the trees given the history do worse on ordinary days on the holdout (1.6% to 2.2%); the reason is conjectured, not tested |
| 7.23 | Does the calendar diversify away: long-only, hedged and long-short books | DONE | `tools/r104_hedged_books.py`, results note Section 23. The portfolio expression says the calendar is drowned by the common factor, not by the number of names. Tested for the first time on books with the common factor removed: the earnings share of variance stays at 16% to 26% at every size (under 1% by fifty names long-only), and the calendar is worth 1.2% to 2.2% of 2.5% tail loss at a hundred names on all three panels (nothing long-only). On the heaviest 5% of days a hedged fifty-name book's plain VaR is breached on 7% to 9% of days, the informed one on 2% to 2.5%. For the paper: this is the application. The audience is any book whose risk is mostly idiosyncratic (hedged and long-short equity, pairs, specific risk in factor models), not single names only. Failed: the gain has not levelled off by a hundred names, and the equation overstates it by a factor of about two there. Open: books chosen by a signal; unequal weights; a larger universe; a proper prior-work check (three web searches found the vendors acknowledging the problem and no measurement) |
| 7.24 | The hedged-book result under a bottom-up risk model | DONE | `tools/r105_bottom_up_books.py`, results note Section 24. Factor variance plus name-level specific variance (GARCH-t on each specific return). Without the dates it fails as the top-down model does: breached on 6.0% to 8.7% of the heaviest 5% of days in hedged and long-short books of fifty names. With the masked filter and two variance ratios at the name level: 1.6% to 2.9%, and 0.9% to 2.0% lower 2.5% loss at a hundred names. So 7.23 is not an artefact of top-down forecasting. Failed: the gain fades with size as in 7.23; the bottom-up calendar model is not better than the top-down informed one on the later panels; most of the repair (73% to 88%) is the announcement day itself, not the weeks after. Open: books chosen by a signal; unequal weights |
| 7.25 | Where the calendar's value to a hedged book levels off | DONE | `tools/r106_sp500_hedged_books.py`, results note Section 25. 478 S&P 500 firms with a full 2005 to 2024 history, books of up to 400 names. The gain levels off from two hundred names at 1.2% to 1.8% of 2.5% tail loss (hedged) and 1.2% to 1.5% (long-short); the earnings share of variance is 18% to 20% at every size; a 300-name hedged book's plain VaR is breached on 5.9% of the heaviest reporting days, the informed one on 2.2%. Floor by a weighted fit of a + b/N (a follow-up): 1.2% at 2.5% and 1.7% at 1%, standard error about 0.1. Failed: the two-point fit of a + b/N does not predict the other sizes to 0.3 points; the form is rough, and the equation overstates the large-book value two to three times. Open: books chosen by a signal; unequal weights; a fitted variance model per firm in place of the 63-day variance |
| 7.26 | Prior work on the portfolio results | DONE (web search) | `docs/PRIOR_WORK.md`, Section 6. Hedged-book result and heavy-day breach rates: not found; the long-only half is in Frazzini and Lamont (2007) and Cohen et al. (2007) in words. Bottom-up specific risk: partly anticipated, vendors adjust specific risk by option-implied volatility or news flow (MSCI trading model, Axioma Trading Horizon, Northfield), none by the calendar and none with a published measurement. Open: read Paleologo (2025, section 6.4.3; 2021, sections 8.2.1 and 8.3) before claiming the bottom-up result; a citation-database pass through the library |
| 7.27 | The calendar against the vendors' implied-volatility adjustment of specific risk | DONE | `tools/r107_implied_vol_books.py`, `code/panels/download_optionm_sp500.py`, results note Section 26. 478 S&P 500 firms, hedged and long-short books to 400 names, bottom-up model. Scaling specific risk by the implied-to-model ratio (30-day options) is worth 0.3% to 0.5% of 2.5% tail loss in books of a hundred names or more and leaves 93% of the excess breaches on heavy reporting days (7.0% to 6.6%); the calendar is worth 1.3% to 2.1% and adds 84% to 97% of that on top of the ratio. With the date known, the option-implied size of the day's variance is about 1% better than a constant ratio in books and 2.4% worse for single names. For the paper: the vendors' method and the dates are complements; date first, then size from options. Three predictions failed (the ratio's average gain, lower than predicted; calendar better than the ratio by more than predicted; the option-implied size, wrong in both directions). Open: one implementation of the vendors' description; no shorter-dated ratio (10-day options cover under half the firm-days) |
| 7.28 | Books chosen by a signal; how much factor risk the hedged-book result survives | DONE | `tools/r108_signal_books.py`, results note Section 27. Momentum, reversal, size and low-volatility long-short books (quintiles and deciles, as they are and beta-hedged): no gain from the calendar (-0.04% to 0.09%), earnings share of variance 1% to 2%. All five predictions failed. Reason (follow-up): announcements are 12% of the firm-specific part of the variance in every book, random or sorted, but a sorted book is 75% to 94% factor variance. Mixtures of a random book and the momentum book: the gain is 1.3% with no factor variance, 0.2% to 0.4% at a quarter, nothing at a half, top-down or bottom-up; the breach rates on heavy days are still repaired. For the paper: the claim for books is limited to books with three quarters or more of their variance firm-specific (single names, pairs, small or concentrated books, factor-neutral books), and to the specific-risk component and the timing of breaches elsewhere. "Hedged and long-short equity" without that qualification is wrong |
| 7.29 | Can the equation be made right for books | DONE: no | `tools/r109_filter_echo.py`, `tools/r110_calibrated_equation.py`, results note Section 28. Two explanations of its two-to-three-fold overstatement, each tested with predictions: the filter's echo of past scheduled variance (removing it makes the VaR worse and the equation more wrong), and a calibration slope below one (helps on US large caps, 10 of 24 cells within tolerance over three panels against 18 predicted; the slope is not stable across periods). For the paper: the equation is an accounting conversion and is not presented as a forecast of the calendar's value, for single stocks or for books; four attempts have failed (16.1, 18, 28). Kept as a fact: squared standardized returns of books rise with the scheduled share with a slope of 0.44 to 0.91, so reactions are smaller on crowded days |
| 7.30 | Coverage backtests on single stocks | DONE | `tools/r111_coverage_tests.py`, results note Section 29. Unconditional coverage, conditional coverage and the dynamic quantile test reject GARCH-t for no more names than they reject the calendar models (8% against 6%, 27% against 27%, 29% against 46% for unconditional coverage). A Wald test of the reaction-day and day-after flags rejects GARCH-t for 82%, 89% and 95% of names and the model with the firm's announcement variance for 12%, 10% and 20%. For the paper: the failure is invisible to the standard battery; recommend the announcement flags as backtest regressors. Caveat to state: on US large caps every model is breached on about 3.0% of all days, and the calendar GARCH-t is still rejected by the date test for a quarter of names (the drift in the announcement effect) |
| 7.31 | Books built the way a fund builds them | DONE | `tools/r112_fund_style_books.py`, results note Section 30. Signal over variance, neutral to beta, size, momentum, 21-day return and volatility, about 220 effective names. With a signal unrelated across firms the calendar is worth 2.5% of 2.5% tail loss in all 40 seeds and the plain VaR is breached on 8.0% of the heaviest reporting days against 2.9%. With residual reversal the book is 36% firm-specific risk and the calendar adds nothing. For the paper: unequal weights and neutralisation are not the limit; a signal that works across firms is itself a common factor. State the portfolio claim with that condition (separate judgements about separate firms: yes; one signal run across all firms: no) and the firm-specific share as the number to compute |
| 7.32 | A recurrent design from the literature, with and without the date | DONE | `tools/r113_lstm_hybrid.py`, results note Section 31. Our implementation of the GARCH-LSTM hybrid form (Léber and Egyed 2025 is the closest published use). Without the date it gains 0.9% to 2.6% over GARCH-t and is breached on a fifth to a quarter of reaction days; the date is worth 2.8%, 8.1% and 5.9% to it, within half a point of the feed-forward network; with the date the calendar GARCH-t with the firm's announcement variance has 98% to 108% of its gain. All four predictions hold. For the paper: finding 2 now rests on three flexible designs and SAV-CAViaR, not on our two |
| 7.33 | How much of the fat tail of single-stock returns is scheduled | DONE | `tools/r114_scheduled_tails.py`, results note Section 32. Reaction days are 1.6% of days and 18% to 27% of a stock's worst 1% of days by standardized return, 37% to 62% of its worst 0.1%, the same for gains. Beyond the 0.1% quantiles on the later panels: 58% to 61% reaction days, 11% to 17% market-wide days, a quarter unscheduled and the firm's own. Leaving the reaction day and the day after out raises the Student-t degrees of freedom by 1.0 to 1.3 for 94% of stocks and halves the excess kurtosis; it closes a quarter to a half of the distance to equity ETFs. For the paper: this is the fact underneath the forecasting results. Prior work (`docs/PRIOR_WORK.md`, Section 7): the share of extreme days at announcements and its rise since 2001 are in print (Ak, Rossi, Sloan and Tracy 2015; Nguyen and Truong 2018) and must be cited; the effect on the fitted tail (degrees of freedom, kurtosis, the distance to funds) was not found and is the part to claim. Dropped: extending the panel into the 1990s (the rise is documented). Open: read Kapadia and Zekhnini (2019) in full; state the trend against a pre-crisis window |
| 7.34 | Two published results that seem to contradict 7.33, on our data | DONE | `tools/r115_overnight_and_jump_definitions.py`, `code/panels/download_sp500_open.py`, results note Section 33. S&P 500 firms with opening prices. (1) The scheduled tail is not only overnight: reaction days are 54% of the most extreme overnight returns and 30% of the most extreme open-to-close returns (prediction failed); a large daily return and a detected intraday jump are different objects. (2) With a jump at three standard deviations and the announcement on its calendar date, 14.9% of jump days are earnings days, the size of the 13% reported for Kapadia and Zekhnini (2019); with the reaction-day rule 25.5%, and 53% at five standard deviations. Section 32's shares repeat on this fourth universe (24% and 51%). Open: read Kapadia and Zekhnini in full to confirm their definition |
| 7.35 | The core result on a broad universe | DONE | `tools/r116_broad_universe.py`, `code/panels/download_crsp_universe.py`, results note Section 34. 1,830 US common stocks under one rule fixed in advance, estimated to 2015 and scored on 3.7 million stock-days from 2016 to 2024. GARCH-t's 2.5% VaR is breached on 22.3% of reaction days; the calendar gains 7.3% at 2.5% and 12.1% at 1% (DM 14.7, 14.8) and the firm's announcement variance 0.7 points more (DM 9.0); the date test rejects GARCH-t for 88% of names against 22% and 26% for the standard tests; degrees of freedom 4.32 to 5.64; reaction days are 53% of a stock's worst 0.1% of days. Present in each third of market value. All seven predictions hold except one clause (the gain is not largest for the smallest stocks). For the paper: this is the main sample; the panels become the place where the flexible models are compared |
| 7.36 | A model and its predictions with nothing fitted in the test period | DONE | `tools/r117_model_predictions.py`, results note Section 35. Two clocks: ordinary variance on the calendar clock (scheduled days' shocks do not enter), announcement variance on the event clock. With two pooled ratios from before 2016 (9.40 and 1.86) the model predicts, for 2016 to 2024 on 1,830 stocks: the standard VaR's breach rate on reaction days (21.6% against 22.3% at 2.5%; 15.3% against 17.0% at 1%), in days 2 to 10 after (1.76% against 1.76%), the degrees of freedom the standard model fits (4.63 against 4.32; a fall of 1.01 against 0.95), and which stocks fail most (rank correlation 0.58). It over-predicts the backtests' rejection rates (99% against 88%). For the paper: this is the model and theory section. Open: a likelihood estimate of the event-clock recursion; the same test on the panels and outside the US |
| 7.11 | What the flexible models' remaining 1 to 2% on ordinary days is | OPEN | Not explained by shock age, D, the score or the volatility level (`r76/`, block S) |
| 7.7 | Earnings result needs a second source | DONE on a sample (`results/panels/earnings_dates_validation.json`) | 724 of 729 dates and 719 of 724 time classes agree with I/B/E/S for 17 US large caps, 2016 to 2026. OPEN: years before 2016 |
