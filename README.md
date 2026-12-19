# When do flexible tail-risk models beat GARCH?

[Read the paper](preprint/paper_A_ssrn.pdf) · [Online appendix](preprint/paper_A_ssrn_online_appendix.pdf) · [Paper and appendix together](preprint/paper_A_ssrn_with_appendix.pdf)

After a stock makes an unusually large move, how long should a risk model expect volatility to stay high? That question turned out to explain most of the apparent advantage of a more flexible model.

I compared next-day forecasts for 200 U.S. stocks. Each day I measured how much extreme observations dominated the previous 63 days of volatility-adjusted returns. In the highest tenth of those scores, one large move typically accounted for most of the signal.

## What happened after a shock

I measured forecast error with pinball loss, which penalizes misses on either side of a predicted quantile at different rates. Lower is better.

| Forecast | Reduction in loss relative to GARCH-t on high-score days |
| --- | ---: |
| Pooled gradient-boosted model | 2.98% |
| SAV-CAViaR | 2.81% |
| GARCH with a cap on the impact of a shock | 3.17% |

Across the other nine deciles, I couldn't distinguish either flexible model from GARCH-t with much confidence. The third row helps explain why. Standard GARCH can carry the effect of a single large return for too long. Limiting that response alone recovered most of the improvement. Allowing the shape of the residual distribution to vary still helped on a robust volatility estimate, by about 0.27%.

These estimates concern individual stocks. The [audit](docs/AUDIT_2026-11.md) documents the calendar overlap in earlier comparisons. After the correction, the gain on the 2000–2013 holdout was 0.82% (Diebold–Mariano statistic 1.88). The [case studies](code/case_studies) examine how far the result travels beyond that sample.

## Reproducing a result

For Table 1, open the [saved estimates](results/paper/composite_holdout_results.json) alongside the [script that produced them](code/paper/job_composite.py). For Figure 2 and the comparisons in §5.1, use [bench_all_results.json](results/paper/bench_all_results.json). The full-panel FZ0 run uses a different model build.

You can try the [synthetic example](code/paper/toy_example.py) without a data subscription. It simulates a change in tail thickness and prints forecast errors by decile and the frequency of losses beyond each forecast. The numbers above come from the stock panel.

```bash
python -m pip install numpy pandas scipy
python code/paper/toy_example.py
```

<details>
<summary>Data access, package versions and reproducibility</summary>

The stock experiments use licensed CRSP data through WRDS and Bloomberg data. The raw returns are excluded. See the [data scripts](code/data) for the queries. Set `GBC_PROJ` or `GBC_PROJECT_DIR` as specified in the job, or change the path at the top of scripts that use a fixed directory.

For results committed from October 1, 2026 onward, use Python 3.10.12 and the following versions.

```bash
python -m pip install numpy==1.26.4 scipy==1.15.3 pandas==2.3.3 scikit-learn==1.7.2 arch==8.0.0
```

The boosted model uses `random_state=0`. Earlier jobs ran without a fixed seed. Changing the scikit-learn build can shift pinball comparisons by about 0.04 percentage points. The [rerun notes](docs/R57_RESULTS_HARVEST.md) list the affected figures.

For expected shortfall (ES), the `es_convention` field records how a job integrated the tail. Some jobs use a closed form or report only quantile loss. See the script when that field is absent.

</details>

<details>
<summary>Index of exhibits, scripts and result files</summary>

| Script | Result file | Exhibit |
|---|---|---|
| [job_composite.py](code/paper/job_composite.py) | [composite_holdout_results.json](results/paper/composite_holdout_results.json) | Table 1, the score frontier on the 200-name panel |
| [job_wrds_holdout.py](code/paper/job_wrds_holdout.py) | [holdout_frontier_results.json](results/paper/holdout_frontier_results.json) | Figure 1, the 2000 to 2013 holdout under the frozen specification |
| [job_fz_fullpanel.py](code/paper/job_fz_fullpanel.py) | [fz_fullpanel_results.json](results/paper/fz_fullpanel_results.json) | Full-panel FZ0 joint loss on its own engine build. **Figure 2's bars and the Section 5.1 DMs are taken from `bench_all_results.json`**, the canonical accuracy-layer forecast (FZ0 2.14653 / 1.84863, conf975 -0.3426) that `job_bench_all.py`, `job_exception_battery.py`, `job_robust_engine.py` and `job_garch_evt.py` all reproduce bit-identically; it is also the GAS fit of record, since GAS is fitted per name by multi-start Nelder-Mead and its own FZ0 differs in the fourth decimal between runs |
| [frtb_table_canonical.py](code/paper/frtb_table_canonical.py) | [frtb_table_results.json](results/paper/frtb_table_results.json) | The twelve-level FRTB battery with exact tail-integral ES on the 140-name subpanel (the source of Table 4 through R57) |
| [job_pzc_taylor.py](code/paper/job_pzc_taylor.py) | [pzc_taylor_acc_results.json](results/paper/pzc_taylor_acc_results.json) | GAS and Taylor ES-CAViaR entries of Figure 2, scored against the accuracy layer. [pzc_taylor_results.json](results/paper/pzc_taylor_results.json) is **superseded**: no script in the repository writes that filename, and the two agree exactly on every benchmark FZ0, so the `_acc` file is the same computation under its current name |
| [frtb_stress_exact.py](code/paper/frtb_stress_exact.py), [job_stress_dm.py](code/paper/job_stress_dm.py) | [stress_es_results.json](results/paper/stress_es_results.json) | Ten-day sections in both eras with the boundary purge |
| [job_fz_strict_calibration.py](code/paper/job_fz_strict_calibration.py) | [fz_strict_calibration_results.json](results/paper/fz_strict_calibration_results.json) | Strict-split conformal and FZ audit with the matched-information GARCH control |
| [job_pit_universe.py](code/paper/job_pit_universe.py) | [pit_universe_results.json](results/paper/pit_universe_results.json) | Point-in-time universe with delisting returns |
| [job_calendar_split.py](code/paper/job_calendar_split.py), [job_walkforward.py](code/paper/job_walkforward.py) | [calendar_split_results.json](results/paper/calendar_split_results.json), [walkforward_results.json](results/paper/walkforward_results.json) | Calendar splits and the annual-refit walk-forward |
| [job_nurel.py](code/paper/job_nurel.py), [job_mechanism.py](code/paper/job_mechanism.py) | [nurel_results.json](results/paper/nurel_results.json), [mechanism_results.json](results/paper/mechanism_results.json) | The nu-relative score and the Fama-MacBeth mechanism test |
| [job_coherent.py](code/paper/job_coherent.py) | [coherent_results.json](results/paper/coherent_results.json) | Monotonized curve audit; ES as the converged integral of the same curve |
| [es_integral.py](code/paper/es_integral.py) | --- | The one implementation of the converged ES integral, imported by every job that integrates one: the body on an interpolant over `[alpha/40, alpha]`, the GPD branch evaluated exactly at each node, and the sub-floor region in closed form. Self-tests against two analytic cases (`python es_integral.py`) |
| [job_es_converged.py](code/paper/job_es_converged.py) | [es_converged_results.json](results/paper/es_converged_results.json) | The ES-convention diagnostic: every affected row at 20, 200 and 2000 quadrature nodes beside the committed 20-node rule, with the two controls (VaR-only statistics and closed-form rows unchanged) reported as pass/fail |
| [job_overlay_engine.py](code/paper/job_overlay_engine.py) | [overlay_engine_results.json](results/paper/overlay_engine_results.json), `..._holdout.json` | Stage 4: the static shifts and the adaptive (Gibbs-Candes) overlay on the engine's own breaches. The pre-committed accept rule is in the script header |
| [job_scale_gate.py](code/paper/job_scale_gate.py), [gate_indep.py](tools/gate_indep.py) | [scale_gate_results.json](results/paper/scale_gate_results.json) | The score-gated Stage-1 scale under annual refits, and an independent recomputation of its FZ0 and Newey-West statistics that shares no code with the job |
| [job_tail_vs_bteg.py](code/paper/job_tail_vs_bteg.py) | [tail_vs_bteg_results_frozen.json](results/paper/tail_vs_bteg_results_frozen.json), `..._refit.json` | Where the flexible tail adds on a robust scale, pinball reported at each level rather than averaged, under frozen fits and annual refits |
| [job_tenday_envelope.py](code/paper/job_tenday_envelope.py) | [tenday_envelope_results.json](results/paper/tenday_envelope_results.json) | The ten-day envelope and the variance-ratio rescaling, both tested and neither recommended |
| [job_coldstart_peers.py](code/paper/job_coldstart_peers.py) | [coldstart_peers_results.json](results/paper/coldstart_peers_results.json) | Cold start against pooled peer-group benchmarks, with the leave-one-out median taken by sorted rank |
| [job_amort_pit.py](code/paper/job_amort_pit.py) | [amort_pit_results.json](results/paper/amort_pit_results.json) | The amortization numbers recomputed with point-in-time characteristics, and both win-rate definitions stated. The own-history benchmark is an expanding-window Gaussian on the name's own prior returns, scored over seven levels from 0.05 to 0.95 |
| [r61_diag.py](tools/r61_diag.py) | `results/paper/diagnostics/r61_diag_{canon200,holdout}.json` | Read-only diagnostics behind the Section 5.1 mechanism sentence: breach, FZ0 and the EVT-binding share by mk63 decile, the per-date breach structure that gives the holdout test's power, and McNeil-Frey by decile. Derived from `job_garch_evt.py` so the engine is the canonical one |
| [r62_splice.py](tools/r62_splice.py) | [r62_splice_canon200.json](results/paper/diagnostics/r62_splice_canon200.json) | The state-anchored GPD splice, pre-registered in `docs/R62_SPLICE_PRECOMMIT.md` and rejected by its own decision rule (`docs/R62_SPLICE_RESULTS.md`). It supplies the price of the unconditional tail that Section 5.1 reports. Nests the shipped construction, so anchoring at the pooled threshold reproduces it exactly |
| [r63_mk63_anatomy.py](tools/r63_mk63_anatomy.py) | `results/paper/diagnostics/r63_mk63_anatomy_{canon200,holdout}.json` | Read-only: what the 63-day window behind a top-decile score holds (largest term's share of the fourth moment, its size and age, the dispersion of the rest, the score without it). Predictions in the header, graded in `docs/CHANGE_LEDGER_R63.md`. Online Appendix Table OA.18 |
| [make_r63_oa_tables.py](tools/make_r63_oa_tables.py) | --- | Table bodies of OA.18 (anatomy) and OA.19 (every flexible model against GARCH-t and against Beta-t-EGARCH, from `bench_all_bteg_results.json`) |
| [r63_coldstart_vs_peer.py](tools/r63_coldstart_vs_peer.py) | [r63_coldstart_vs_peer.json](results/paper/diagnostics/r63_coldstart_vs_peer.json) | Post hoc, no prediction attached: the paper's amortized model (point-in-time features) against the pooled peer proxy of `job_coldstart_peers.py` on genuine new listings (303 names from 2018), out of time, with the Gaussian own-history benchmark. Section 6, *New listings* |
| [job_synthetic_truth.py](code/paper/job_synthetic_truth.py), [make_synthetic_truth_results.py](code/paper/make_synthetic_truth_results.py) | [synthetic_truth_results.json](results/paper/synthetic_truth_results.json) | Table OA.16: two data-generating processes with a known answer, three shift placebos, and the quadrature size check that motivated the ES convention |
| [job_frontier_robust.py](code/paper/job_frontier_robust.py) | [frontier_robust_results.json](results/paper/frontier_robust_results.json) | Table 2 and the jump-robust GARCH decomposition of the top-decile edge (Section 4): the frontier rebuilt on a bounded-news filter at three- and four-sigma caps |
| [job_scaleshape_canonical.py](code/paper/job_scaleshape_canonical.py) | [scaleshape_canonical_results.json](results/paper/scaleshape_canonical_results.json) | Realized-variance scale decomposition on large caps |
| [job_perasset_v2.py](code/paper/job_perasset_v2.py) | [perasset_v2_results.json](results/paper/perasset_v2_results.json) | Per-asset exception tests at 99% and 97.5% |
| [job_garch_evt.py](code/paper/job_garch_evt.py), [job_holdout_garch_evt.py](code/paper/job_holdout_garch_evt.py) | [garch_evt_results.json](results/paper/garch_evt_results.json), [holdout_garch_evt_results.json](results/paper/holdout_garch_evt_results.json) | GARCH-EVT on the same rows, design era and holdout (online appendix) |
| [job_bench_all.py](code/paper/job_bench_all.py) | [bench_all_results.json](results/paper/bench_all_results.json) | Every benchmark on the same rows (online appendix Tables OA.10 to OA.12) |
| [job_walkforward_hybrid.py](code/paper/job_walkforward_hybrid.py) | [walkforward_hybrid_results.json](results/paper/walkforward_hybrid_results.json) | Residual-hybrid annual refit |
| [job_tenday_diag.py](code/paper/job_tenday_diag.py) | [tenday_diag_results.json](results/paper/tenday_diag_results.json) | Ten-day extension against iterated GARCH-t, simulated GARCH-t paths and bootstrapped filtered paths, both eras, with the variance term-structure ratio and coverage by year |
| [job_composite_profiles.py](code/paper/job_composite_profiles.py) | [composite_profiles_results.json](results/paper/composite_profiles_results.json) | Table 1 rerun with the full decile profile of each signal (Online Appendix Figure OA.6) |
| [job_feature_ablation.py](code/paper/job_feature_ablation.py) | [feature_ablation_results.json](results/paper/feature_ablation_results.json) | Table 1 learner retrained without the residual-dispersion features and with the GARCH scale alone; decile profiles under each |
| [job_arcd_bench.py](code/paper/job_arcd_bench.py) | [arcd_bench_results.json](results/paper/arcd_bench_results.json) | State-adaptive parametric benchmark: GARCH-t with a time-varying degrees-of-freedom law fitted per name, scored on the Table 1 rows |
| [job_frtb200.py](code/paper/job_frtb200.py) | [frtb_table_200_results.json](results/paper/frtb_table_200_results.json) | Table 4 and Figure OA.4, the twelve-level FRTB battery on the 200-name panel of Table 1, and the per-asset pass rates of Figure OA.2 |
| [job_robust_engine.py](code/paper/job_robust_engine.py) | [robust_engine_results.json](results/paper/robust_engine_results.json), `..._taq30.json`, `..._holdout.json` | Beta-t-EGARCH (score-driven) Stage-1 scale beside GARCH-t and a bounded-news GARCH, as a benchmark and as the scale under the flexible shape; design era, the 30-name realized-variance panel and the frozen 2000-2013 holdout |
| [job_exception_battery.py](code/paper/job_exception_battery.py) | [exception_battery_results.json](results/paper/exception_battery_results.json), `..._holdout.json` | The per-asset and date-clustered exception tests and the ES backtests on every Stage-1 scale and Stage-4 variant, one row set; holdout run reports 2008-2009 on its own dates |
| [job_bench_all_bteg.py](code/paper/job_bench_all_bteg.py) | [bench_all_bteg_results.json](results/paper/bench_all_bteg_results.json) | Every benchmark of `job_bench_all.py` re-scored against a Beta-t-EGARCH Stage 1 on the identical rows, with the decile profile referenced to that scale's own parametric tail |
| [job_walkforward_bteg.py](code/paper/job_walkforward_bteg.py) | [walkforward_bteg_results.json](results/paper/walkforward_bteg_results.json) | The annual-refit walk-forward run for both Stage-1 scales side by side, pinball and FZ0 |
| [job_coldstart_peers.py](code/paper/job_coldstart_peers.py) | [coldstart_peers_results.json](results/paper/coldstart_peers_results.json) | Cold start measured against pooled peer-group benchmarks by listing age, with leave-one-out point-in-time peer scales |
| [make_table_deployed.py](code/paper/make_table_deployed.py) | [tab_deployed.tex](submission/tables/tab_deployed.tex) | Every recorded metric for one deployed configuration as a single exhibit |
| [make_table_scaleshape.py](code/paper/make_table_scaleshape.py) | [tab_scaleshape_bteg.tex](submission/tables/tab_scaleshape_bteg.tex) | The Beta-t-EGARCH block for the scale-shape decomposition table |
| [make_table_frtb200.py](code/paper/make_table_frtb200.py) | [tab_frtb200.tex](submission/tables/tab_frtb200.tex) | The FRTB battery table regenerated on the 200-name panel of Table 1, so the battery and the frontier share one set of rows |

Some jobs refit the model on their own rows. This can move FZ0 in the fourth decimal. For example, the 2.5% value in `coherent_results.json` is 1.84806, compared with 1.84863 in `bench_all_results.json`. Compare splice choices and calibration settings within the same run.

</details>

## Versions and follow-up work

Sean Qin, Northwestern University. I submitted the original paper to the *Journal of Financial Econometrics* in September 2026. The [review copy](submission) and [reading copy](preprint) here include revisions through R67. The [revision history](docs/DEVELOPMENT_HISTORY.md) explains what changed after the submission tagged `r32-submitted`.

The following studies extend the paper. Their results are separate from the R67 manuscript.

- [Response to a shock](docs/SHOCK_RESPONSE_RESULTS.md) compares the volatility path implied by GARCH with what happened after large moves.
- [Earnings announcements](docs/EARNINGS_CALENDAR_RESULTS.md) asks how forecasts change when the model knows the reporting date in advance. The [literature notes](docs/PRIOR_WORK.md) track related work.
- [Six additional panels](docs/PANELS_PRECOMMIT.md) cover stocks, ETFs, currencies and crypto. The [panel scripts](code/panels) and [results](results/panels) include the public-data checks.
