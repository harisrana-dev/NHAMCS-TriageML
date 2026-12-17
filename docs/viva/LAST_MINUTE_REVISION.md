# Last-Minute Revision Sheet — NHAMCS-TriageML

## Numbers to know

| Item | Value |
|---|---|
| Raw dataset | 16,025 rows × 913 columns |
| Raw file | `ed2022-stata.dta`, 37,720,094 bytes |
| SHA-256 | `0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2` |
| Modelling cohort | 10,207 visits (63.68%) |
| Hospitals | 147 (`HOSPCODE`) |
| Excluded rows | 5,818 (codes 0, 7, -8, -9) |
| Target | `IMMEDR`, five classes 1–5 |
| Class counts | 1: 139 (1.36%); 2: 1,595 (15.63%); 3: 5,340 (52.32%); 4: 2,826 (27.69%); 5: 307 (3.01%) |
| Majority accuracy floor | 0.5232 |
| Majority Macro-F1 floor | 0.1374 |
| Features | 18 raw → 20 engineered (full); 15 (no-RFV) |
| Exclusions | 794 post-triage, 5 derived, 7 target-imputed demographics |
| Imputation leakage exposure | 22.84% of modelling population |
| Validation | 5 outer × 3 inner `StratifiedGroupKFold`, `HOSPCODE`, seed 42 |
| Outer fold 0 | 8,167 train visits / 116 hospitals; 2,040 held-out / 31 hospitals |

## Best model (Part 3, full condition)

| Model | Mean outer-fold Macro-F1 | SD | Pooled OOF |
|---|---:|---:|---:|
| Elastic Net logistic | **0.348945** | 0.018491 | **0.349476** |
| Lasso logistic | 0.348666 | 0.018398 | 0.349179 |
| Ridge logistic | 0.348532 | 0.018312 | 0.349065 |
| Random Forest | 0.333522 | 0.011481 | 0.338361 |
| XGBoost | 0.325958 | 0.013313 | 0.326150 |
| Decision Tree (Gini) | 0.279900 | 0.019800 | 0.280000 |
| AdaBoost | 0.239003 | 0.012432 | 0.247600 |
| GaussianNB | 0.158500 | 0.006900 | 0.158500 |
| Dummy | 0.137400 | 0.000800 | 0.137400 |

Elastic Net is the **descriptive leader**, not a statistically proven winner.
Top three differ by under 0.0005.

Random Forest no-RFV: **0.277818 ± 0.0130** (pooled 0.2795), the only Part 3
no-RFV run.

## MLP (CPU, 256/128, ReLU, dropout 0.30, AdamW)

| Seed | Mean outer-fold Macro-F1 ± SD | Pooled OOF |
|---|---:|---:|
| 42 | 0.304151 ± 0.008891 | 0.305640 |
| 43 | 0.305666 ± 0.005558 | 0.306855 |
| 44 | 0.316808 ± 0.007299 | 0.317470 |

Lower than Elastic Net on all 15 paired folds. Pooled recall = 0 for classes 1
and 5 on every seed.

## PCA / K-means (7 numeric measurements)

- Primary: k = 2, silhouette **0.364289**; held-out **0.363891**.
- Complete-case: 6,975 rows, k = 4, silhouette **0.180977**.
- Complete-case k = 2: silhouette 0.168383, ARI vs primary **−0.018703**.
- PC1 25.5%, PC2 21.8% (47.3% cumulative); five components to pass 85%.
- Imputed BP drives the primary split: 59.2% of imputed-BP visits in cluster 1
  vs 9.4% observed.
- Clusters are not clinical categories and make no triage claim.

## Leakage controls

- Post-triage variables (794) and derived (5) excluded.
- Demographics `AGE`, `SEX`, `RACER`, `RACERETH`, `RACEUN`, `ETHIM`, `ETHUN`
  excluded: NCHS imputed them using triage level.
- `HOSPCODE` used only for grouping, never a feature.
- Preprocessing fitted inside training folds only.
- RFV retained under a disclosed assumption (retrospective assignment, 2.4%
  recoding error).

## Interpretability

- `RFV13D` highest grouped permutation importance in all six models.
- Values: Elastic Net 0.1076, Lasso 0.1074, Ridge 0.1071, XGBoost 0.0755,
  Random Forest 0.0630, AdaBoost 0.0586.
- Feature importance ≠ causation. RFV timing assumption unresolved.
- No MLP interpretability artifacts.

## Key definitions

- **Macro-F1:** unweighted mean of per-class F1 over labels 1–5.
- **Pooled OOF Macro-F1:** metric over all 10,207 out-of-fold predictions
  combined.
- **Mean outer-fold Macro-F1:** average of the five fold scores.
- **StratifiedGroupKFold:** keeps hospitals together while preserving class
  proportions.
- **Nested CV:** outer folds evaluate; inner folds tune.
- **Silhouette:** cluster cohesion versus separation (higher is better).
- **ARI:** agreement between two partitions (1 = identical, 0 = chance,
  negative = worse than chance).

## 15 most likely viva questions

1. **Why Macro-F1, not accuracy?** Imbalance: class 3 is 52.32%, accuracy hides
   rare-class failure. Majority accuracy 0.5232 but Macro-F1 only 0.1374.
2. **Why grouped CV?** Hospital identity relates to target (Cramer's V 0.303);
   random splits leak hospital patterns.
3. **Why is preprocessing inside the pipeline?** Test rows must not influence
   imputation, encoding or scaling.
4. **What is nested CV?** Outer 5 folds evaluate; inner 3 folds tune on
   outer-training data only.
5. **Why can pooled OOF differ from fold mean?** Fold averaging weights folds
   equally; pooled metrics combine all predictions first.
6. **Why did Elastic Net win?** Stable regularised linear fit on a modest-width
   representation; tied with Ridge/Lasso; descriptive only.
7. **Why did the MLP lose?** Lower on all 15 paired folds; zero recall on
   classes 1 and 5; less suited to this structured, modest-width data.
8. **What does zero recall mean?** The model never correctly identifies any
   visit in that class.
9. **Why is the negative ARI important?** Complete-case and primary partitions
   agree less than chance; primary clustering is not robust.
10. **Why is the primary clustering an imputation artifact?** Imputed BP forms a
    line in PC space; 59.2% of imputed-BP visits land in cluster 1.
11. **What is the biggest limitation?** Weak rare-class recall, documentation
    target, single year, no clinical validation.
12. **Can this be deployed?** No. No clinical validation, fairness audit,
    calibration, or safe rare-class performance.
13. **Why exclude demographics?** Target-imputed by NCHS using triage level;
    also blocks a demographic fairness audit.
14. **What is the RFV assumption?** RFV codes were assigned retrospectively with
    2.4% recoding error; retained under disclosed assumption.
15. **What would you do next?** More survey years, external hospitals,
    calibration, fairness audit, MLP tuning/interpretability, missing no-RFV
    runs, prospective silent-mode evaluation.
