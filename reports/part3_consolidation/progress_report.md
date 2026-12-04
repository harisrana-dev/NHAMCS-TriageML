# Part 3 Progress Report — Hospital-Grouped Triage Model Comparison

## Completed work and protocol

The project now carries one verified NHAMCS 2022 Emergency Department dataset
through Parts 1–3. The source file has SHA-256
`0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`; the
eligible cohort is 10,207 visits from 147 hospitals, with `IMMEDR` classes
1–5. Part 2 baselines use five shared `HOSPCODE`-grouped folds. Part 3 uses
five outer and three inner `StratifiedGroupKFold` folds, seed 42, and selects
by fixed-label macro-F1. Each held-out outer fold is scored once.

The table reports mean outer-fold Macro-F1 ± sample SD (`ddof=1`) separately
from pooled out-of-fold (OOF) Macro-F1. Part 2 fold values were recovered from
saved notebook outputs at four-decimal precision; no full-precision fold CSV
was committed or reconstructed by rerunning models. Part 3 values come from
committed result CSVs. The full comparison and per-class tables are in the
[canonical notebook](../../notebooks/nhamcs_ed_triage_ml_project.ipynb) and
[`model_comparison.csv`](model_comparison.csv).

| Model | Condition | Mean outer-fold Macro-F1 ± sample SD | Pooled OOF Macro-F1 |
|---|---|---:|---:|
| Dummy (most frequent) | full | 0.1374 ± 0.0008 | 0.1374 |
| Dummy (most frequent) | no-RFV | 0.1374 ± 0.0008 | 0.1374 |
| GaussianNB | full | 0.1585 ± 0.0069 | 0.1585 |
| GaussianNB | no-RFV | 0.0987 ± 0.0507 | 0.1106 |
| Decision Tree (Gini) | full | 0.2799 ± 0.0198 | 0.2800 |
| Decision Tree (Gini) | no-RFV | 0.2456 ± 0.0151 | 0.2450 |
| Random Forest | full | 0.3335 ± 0.0115 | 0.3384 |
| Random Forest | no-RFV | 0.2778 ± 0.0130 | 0.2795 |
| AdaBoost | full | 0.2390 ± 0.0124 | 0.2476 |
| XGBoost | full | 0.3260 ± 0.0133 | 0.3262 |
| Ridge logistic (L2) | full | 0.3485 ± 0.0183 | 0.3491 |
| Lasso logistic (L1) | full | 0.3487 ± 0.0184 | 0.3492 |
| Elastic Net logistic | full | **0.3489 ± 0.0185** | 0.3495 |

Elastic Net logistic has the highest full-condition mean outer-fold Macro-F1;
pooled OOF Macro-F1 is the predeclared tie-breaker, and no tie occurs at
stored precision. This is a descriptive leader, not a significance claim.
The RF/AdaBoost family rule selected Random Forest using mean best inner-CV
Macro-F1, so it is the only Part 3 no-RFV run. AdaBoost, XGBoost, and the
logistic models have no no-RFV results; no values are imputed. XGBoost was
evaluated in the full condition only.

## Provenance and limitations

The Part 3 experiment entry points, search grids, per-fold selections, and
historical environment records are linked from the notebook and the
[consolidation README](README.md). Historical environments differ: Part 2 records
Python 3.13.5 and scikit-learn 1.9.1; Random Forest/AdaBoost used Windows
Python 3.12.10; XGBoost used Python 3.14.2; regularized logistic regression
used Linux x86_64 Python 3.12.3. Only one seed and one outer-fold partition
were used, so fold SD is not a multi-seed confidence interval. Class imbalance
is substantial and these results are not clinical validation.

The cross-member reproduction relevant to Issue #13 was completed by Fiza in
PR #32 at `2026-12-02T16:19:03Z`, after XGBoost PR #30 opened on
`2026-11-27T08:47:44Z`. It therefore did not meet the original pre-PR timing
condition. The maintainer explicitly accepted it as substantive reproduction
evidence and waived only that timing condition on 2026-12-03; PR #33 merged
and Issue #13 was closed with the exception recorded. This report does not
claim the reproduction occurred before PR #30.

## Remaining plan

Part 4 will add a regularized MLP, clustering and/or PCA, and an
interpretability/fairness discussion to the same notebook, then compare the
MLP with the Part 3 full-condition leader. Part 5 will integrate Parts 1–4,
complete the final report and deployment/monitoring note, and prepare the
presentation and viva. Instructor approval of the dataset remains an
outstanding prerequisite. No Part 4 work or results are included here.
