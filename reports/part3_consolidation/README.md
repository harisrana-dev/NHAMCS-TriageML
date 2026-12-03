# Part 3 comparison artifacts

These files consolidate existing Part 2 and Part 3 results; generating them
does not fit or rerun a model:

```powershell
python -m scripts.part3_consolidation
```

`model_comparison.csv` is the master table. It contains all evaluated model
conditions and explicit `not_evaluated` rows where no result exists.
`per_class_fold_summary.csv` reports mean and sample SD (`ddof=1`) across
fold-level class metrics. `pooled_per_class_summary.csv` reports class metrics
from the pooled out-of-fold confusion matrices. Pooled metrics are kept distinct
from fold means throughout. The PNG shows outer-fold Macro-F1 means with sample
SD error bars; the no-RFV panel includes only available runs.

## Sources and recovery

- Part 2 fold means, sample SDs, and per-class fold summaries are recovered
  from saved outputs in
  `notebooks/01_assignment1_part1_eda_and_pipeline.ipynb` (P2.6, P2.8).
  Those displays are rounded to four decimal places; no full-precision Part 2
  fold-metric CSV is committed. The source values are not reconstructed by
  rerunning the models.
- Part 2 pooled metrics come from saved P2.7 output. Pooled per-class metrics
  are calculated from the six saved P2.9 pooled confusion matrices. The
  recovered intermediate tables are included with a `_recovered` suffix.
- Part 3 fold metrics, summaries, pooled metrics, and per-fold class metrics
  come from the committed CSVs under `reports/ensemble_nested/`,
  `reports/xgboost_full/`, and `reports/logistic_nested/`. Fold means and
  sample SDs are checked against the five fold rows. Pooled per-class metrics
  are derived from each committed pooled confusion matrix; where a
  `pooled_per_class_metrics.csv` is available, the derived values are checked
  against it.
- The source artifacts and this consolidation use the same verified NHAMCS
  2022 ED dataset (SHA-256
  `0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`),
  10,207 visits, 147 hospitals, target `IMMEDR` classes 1–5, hospital grouping
  by `HOSPCODE`, and seed 42. The Part 3 reports document five outer and three
  inner `StratifiedGroupKFold` folds. The Part 2 baseline comparison uses five
  hospital-grouped folds without nested tuning.

## Condition availability and selection

The full condition has 20 features; no-RFV has 15. Part 2 baselines were
evaluated in both conditions. Part 3 has full-condition results for Random
Forest, AdaBoost, XGBoost, and all three regularized-logistic variants.
Random Forest is the only Part 3 model with a no-RFV run: the pre-declared
Random Forest/AdaBoost family rule selected it using mean best inner-CV
Macro-F1, with ties resolved in the documented RF-then-AdaBoost order.
AdaBoost, XGBoost, and the logistic models have no no-RFV results; blank metric
cells and `not_evaluated` identify these absences rather than imputing values.

The cross-family full-condition leader is determined by mean outer-fold
Macro-F1, with pooled OOF Macro-F1 as the pre-declared tie-breaker. No tie
occurs at the stored precision. This is a descriptive comparison, not a
statistical significance claim.

## Historical environments and limitations

Environment values are taken from the corresponding experiment metadata and
reports, not normalized to the current setup: Part 2 notebook kernel Python
3.13.5 (scikit-learn 1.9.1 pinned; other package versions are not all recorded);
Random Forest/AdaBoost Windows Python 3.12.10; XGBoost Python 3.14.2; and
regularized Logistic Regression Linux x86_64 Python 3.12.3. All Part 3 result
metadata records scikit-learn 1.9.1. The differing historical environments
remain a comparability limitation.

There is one seed and one five-fold outer partition, so fold SD is not a
multi-seed uncertainty estimate. The class distribution is highly imbalanced,
and results should not be read as clinical validation. XGBoost no-RFV was not
run.

For Issue #13, the later cross-member evidence is Fiza's reproduction of
Wahad's regularized-logistic results in PR #32 (commit
`9a68cecd13a11338ba70a5c63ebc7f3a245733dc`, 2026-12-02 16:19:03 UTC;
PR #32 opened at 16:21:02 UTC). PR #30, the XGBoost experiment, opened at
2026-11-27 08:47:44 UTC and merged at 2026-11-28 14:14:22 UTC. The
reproduction post-dated the original pre-PR timing requirement. On
2026-12-03, the maintainer accepted it as substantive cross-member evidence
and waived only that timing condition. PR #33 merged as
`6b3ecaec4b239e29a60f8720bea086e7e9ed3179`, and Issue #13 was closed with
the exception documented. The reproduction is not represented as having
occurred before PR #30.
