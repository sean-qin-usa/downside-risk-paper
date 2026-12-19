# Does the result hold outside the stock panel?

The [paper](../../preprint/paper_A_ssrn.pdf) studies individual stocks. These checks ask how the forecasts compare with standard benchmarks on a single stock and across asset classes.

Start with [crossasset.py](crossasset.py) and the [study plan](../../docs/CASE_STUDY_PRECOMMIT.md). I set a tolerance of 0.01 in FZ0, the joint loss for value-at-risk and expected shortfall. The confirmatory sample contains 15 instruments. The other 17 had already appeared in exploratory work.

## How the comparisons developed

| Script | Question |
| --- | --- |
| [NVDA benchmark](nvda_gjr_case.py) | How did GJR with skewed Student-t errors perform on NVIDIA in 2020–26? |
| [NVDA forecast](nvda_engine_case.py) | How well did the pooled model transfer to NVIDIA when training excluded it and ended before 2020? |
| [Training variants](nvda_engine_variants.py) | What changed when I included NVIDIA or refit the model each year? |
| [First cross-asset test](multiasset_case.py) | How did the choice of model affect results across the first 17 instruments? |

The first cross-asset test gave each calendar date equal weight. On weekends, bitcoin alone could represent the entire sample. The confirmatory comparison uses NYSE trading dates to avoid that effect.

## Inputs and outputs

Run from the repository root. The scripts use adjusted closes from yfinance in `data/case_studies/`. Jobs that fit the pooled model also need `GBC_PROJ` pointing to the licensed CRSP panel. [nvda_engine_case.py](nvda_engine_case.py) contains the shared volatility filter, feature construction and tail fit.

Each script header records its predictions. Compare them with the [saved JSON results](../../results/case_studies).
