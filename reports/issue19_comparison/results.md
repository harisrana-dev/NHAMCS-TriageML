# Issue #19: Part 3 and MLP comparison

## Result

Elastic Net logistic regression remains the Part 3 winner under the predeclared
primary metric, mean outer-fold Macro-F1. Its mean is **0.348945** (sample SD
0.018491); pooled OOF Macro-F1 is **0.349476**. The highest MLP seed mean is
0.316808 (seed 44), still below Elastic Net. The pooled OOF and mean-fold
quantities are reported separately throughout.

The comparison uses committed outputs, not a fresh training run. The Part 3
models and all three MLP seeds have exactly the same 10,207 OOF row indexes,
labels, and five outer-fold assignments. The cohort has 147 hospitals and uses
dataset SHA-256
`0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`.

## Full-condition Macro-F1 ranking

The six completed Part 3 full-condition models and the three MLP seeds are
ranked together by mean outer-fold Macro-F1. MLP seeds are listed individually
for descriptive comparison, not treated as independent evaluation folds.

| Overall rank | Model | Mean outer-fold Macro-F1 | Sample SD across folds | Pooled OOF Macro-F1 |
|---:|---|---:|---:|---:|
| 1 | Elastic Net logistic | 0.348945 | 0.018491 | 0.349476 |
| 2 | Lasso logistic (L1) | 0.348666 | 0.018398 | 0.349179 |
| 3 | Ridge logistic (L2) | 0.348532 | 0.018312 | 0.349065 |
| 4 | Random Forest | 0.333522 | 0.011481 | 0.338361 |
| 5 | XGBoost | 0.325958 | 0.013313 | 0.326150 |
| 6 | PyTorch MLP, seed 44 | 0.316808 | 0.007299 | 0.317470 |
| 7 | PyTorch MLP, seed 43 | 0.305666 | 0.005558 | 0.306855 |
| 8 | PyTorch MLP, seed 42 | 0.304151 | 0.008891 | 0.305640 |
| 9 | AdaBoost | 0.239003 | 0.012432 | 0.247600 |

Part 2 notebook baselines are included in `master_comparison.csv` as
context-only rows. Their values were saved rounded to four decimals and they
did not use the nested Part 3 selection protocol, so they are excluded from
this ranking. Only Random Forest has an evaluated Part 3 no-RFV run; the other
Part 3 no-RFV configurations are explicitly marked not evaluated.

## Paired Elastic Net versus MLP folds

Each difference is `MLP Macro-F1 − Elastic Net Macro-F1`, paired on the same
outer fold. All 15 observed differences are negative; the MLP was lower in all
five folds for each training seed.

| MLP seed | Mean paired difference | Sample SD of five fold differences | MLP higher | Elastic Net higher |
|---:|---:|---:|---:|---:|
| 42 | -0.044794 | 0.017931 | 0/5 | 5/5 |
| 43 | -0.043279 | 0.013382 | 0/5 | 5/5 |
| 44 | -0.032137 | 0.016165 | 0/5 | 5/5 |

The descriptive mean of the three seed-specific paired means is **-0.040070**;
their sample SD is **0.006912**. This SD is across three training-seed means,
not across 15 independent observations. Five grouped folds are too few to
support a significance claim; these are descriptive comparisons.

Across the three MLP seeds, mean outer-fold Macro-F1 is 0.308875 (sample SD
across seed means 0.006912). Mean accuracy is 0.579065 (SD 0.003454), mean
balanced accuracy is 0.308992 (SD 0.008261), and mean fold ROC-AUC is 0.751943
(SD 0.000340). Elastic Net has mean accuracy 0.578213, balanced accuracy
0.329825, and fold ROC-AUC 0.735419. The MLP's slightly higher ROC-AUC does not
make it the winner: Macro-F1 was the declared primary selection metric, and
the MLP is materially lower on it.

## Class performance and interpretation

The pooled cohort is imbalanced: class 3 contributes 5,340 of 10,207 visits,
while classes 1 and 5 contribute 139 and 307. Across all three MLP seeds,
pooled recall is zero for classes 1 and 5. Elastic Net recall for those classes
is also weak (0.071942 and 0.052117, respectively), but nonzero. The full
per-class precision, recall, F1, and support results are in
`class_metrics_comparison.csv`.

Accuracy is strongly influenced by the common classes and therefore does not
adequately describe minority-class performance. Macro-F1 weights the five
classes equally; the MLP's weak class-1 and class-5 predictions materially
reduce it. ROC-AUC measures ranking/discrimination and does not guarantee
useful argmax classifications at the selected operating rule.

The structured 20-feature representation and Elastic Net regularization may
favor the logistic model on this dataset; class imbalance and the MLP's
optimization/objective may also contribute. These are plausible explanations,
not causal findings. Neither these results nor ROC-AUC establish clinical
validity, safe triage use, or demographic fairness.

## Protocol, provenance, and limitations

- Part 3 uses five outer and three inner `StratifiedGroupKFold` folds grouped
  by `HOSPCODE`, seed 42, and fixed labels 1–5. The Part 3 selection is based on
  mean outer-fold Macro-F1, with pooled OOF Macro-F1 as the tie-breaker; there
  was no tie for first place.
- The CPU MLP uses 256/128 hidden units, ReLU, dropout 0.3, and seeds 42, 43,
  and 44. It uses the same five outer hospital folds as Part 3 and early-stops
  only within the outer-training partition, using three grouped inner folds.
- Historical environments differ: logistic regression ran on Linux/Python
  3.12.3, Random Forest/AdaBoost on Windows/Python 3.12.10, XGBoost on
  Python 3.14.2, and the MLP on Windows/Python 3.13.5. Runtime was recorded
  only for the MLP, so cross-model runtime comparisons are unavailable.
- Fold ROC-AUC values are included where the committed fold metrics report a
  valid value. Pooled ROC-AUC is not reported: it is absent from the committed
  pooled metric tables, and OOF probabilities are not saved for the ensemble,
  XGBoost, or MLP outputs.
- This analysis consumes committed report artifacts and does not need the raw
  dataset. It verifies artifact consistency but does not constitute a fresh
  model rerun.

## Reproduction and artifacts

From the repository root, run:

```powershell
python -m scripts.run_issue19_comparison
```

The script validates fold/label alignment, recomputes classification metrics
from OOF predictions, checks saved pooled and fold summaries, then writes:

- `master_comparison.csv` — pooled and mean-fold metrics kept distinct,
  context-only Part 2 rows, runtime availability, source paths, and ranks.
- `paired_fold_comparison.csv`, `paired_fold_summary.csv`, and
  `paired_seed_summary.csv` — fold-level differences and descriptive summaries.
- `mlp_seed_summary.csv` and `mlp_across_seed_summary.csv`.
- `class_metrics_comparison.csv`.
- Five figures in `figures/`.

Figure captions:

1. `fig01_model_macro_f1.png` — mean outer-fold Macro-F1 with sample-SD error
   bars, split into full and no-RFV conditions; Part 2 rows are context-only.
2. `fig02_mlp_seed_macro_f1.png` — each MLP seed's five outer-fold scores and
   mean ± sample SD.
3. `fig03_paired_elastic_net_mlp_macro_f1.png` — paired fold differences,
   with zero marking parity.
4. `fig04_accuracy_balanced_accuracy.png` — mean outer-fold accuracy and
   balanced accuracy with sample-SD error bars for the full condition.
5. `fig05_roc_auc.png` — mean valid fold macro one-vs-rest ROC-AUC with
   sample-SD error bars; this secondary metric does not determine the winner.
