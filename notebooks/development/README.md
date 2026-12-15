# Group 16 — Final project development

This directory is the group's proposed working continuation of the first delivery. It is not a second independent project or a submission-ready handout. The original `notebooks/handout/`, the original notebooks outside this directory, and any teammates' branches remain untouched.

## Responsibilities

| File | Role |
|---|---|
| `02_preprocessing_final.ipynb` | Original data diagnostics, cleaning, imputation, baseline feature engineering, encoding and scaling; preserves the previous preprocessing decisions. |
| `03_feature_selection.ipynb` | Original variance filter and L1 feature selection; reproduces the baseline, and will host the comparative selection experiments (Lecture 3). |
| `04_model.ipynb` | Historical first-delivery baseline; optional reproduction only, not current model selection. |
| `05_model_comparison.ipynb` | Current eight-model benchmark, temporal folds, threshold selection and A/B/C/D feature experiment (Lectures 3–4). |
| `ml_preprocessing.py` | Shared implementations for 02 and 05, including the optional 17 candidate features. |
| `ml_feature_selection.py` | Shared fold-local variance filtering and L1 selection for 03 and 05. |

## Run order

1. Run 02, then 03 using the existing project environment. They generate development-only matrices and baseline feature lists under `data/processed/`.
2. Run 05 with a fresh kernel. It loads the original CSVs itself and fits preprocessing and selection inside each training fold, not on the matrices exported by 02. Saved benchmark outputs in 05 come from the supplied pre-refactor notebook; rerun to refresh them and write `results/feature_experiment/*.csv`.
3. Run 04 only if historical reproduction is needed; its holdout was already used in the first delivery and is not an independent final assessment. Its reproduced submission is written to `results/historical_baseline/`, not to the original handout.

Raw data are read from `notebooks/handout/data/raw/` without modification. Keep both `.py` modules next to the development notebooks. No extra package dependencies were added. Generated processed matrices and Python bytecode are excluded from Git by the local `.gitignore`.

## Verification of this integration

- Original vs integrated 02: eight output matrices/series compared exactly, including labels and IDs.
- Integrated 03: executed all code cells; 47 development and 48 full-training selected features in the test environment.
- Original vs integrated 05: all 12 configuration/fold combinations compared exactly, including matrices and labels.
- Eight smoke-test model fits (logistic regression and a small random forest, all four representations on the first fold) passed.
- Tested with scikit-learn 1.8.0. The complete 96-fit benchmark and historical 04 were not rerun in this integration; original results are retained explicitly as historical or pre-refactor outputs.

## Next work

Compare filter (ANOVA, mutual information), wrapper (RFE), embedded (L1) and variance-only reference using the same temporal folds. Do not select any method based on the reserved last window. The extended feature set remains experimental, not adopted into the baseline. The previously inspected holdout is not an untouched test set; threshold-optimized development scores are selection scores. The provenance and point-in-time availability of customer attributes still need verification. Agree the final merge and naming with the group before delivery.
