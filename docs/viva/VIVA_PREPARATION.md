# Viva Preparation Guide — NHAMCS-TriageML

Course: CS-13410 Introduction to Machine Learning, Fall 2026, BSCS
Project: NHAMCS Emergency Department Triage ML Project
Repository: <https://github.com/harisrana-dev/NHAMCS-TriageML>

This guide is written for the project viva. Every fact below is taken from the
committed notebook, report, code or artifacts. Where a point cannot be verified
from the repository, this guide says so.

---

## Section A — Project overview

### Problem statement

Emergency departments must decide quickly how urgently a patient should be
seen. In the 2022 NHAMCS Emergency Department public-use dataset, that decision
is recorded as `IMMEDR` (immediacy with which the patient should be seen), with
urgency levels 1–5. The project studies how well this five-class target can be
predicted from information available at arrival.

### Motivation

A triage model could only be useful if it generalises beyond the hospitals it
was trained on. Triage practice differs between hospitals, and hospital identity
is associated with the recorded triage level. A normal random row split can
therefore look better than the model really is. The project makes
hospital-grouped validation the central evaluation question.

### Research question

> How accurately can five-class ED triage acuity (`IMMEDR` 1–5) be predicted at
> arrival from timing, vital signs, and documented reason-for-visit information
> in the 2022 NHAMCS ED dataset, and how much of that performance survives when
> evaluation holds out whole hospitals?

### Objectives

1. Build a verified, leakage-free dataset and preprocessing pipeline.
2. Compare baseline models on shared hospital-grouped folds.
3. Compare advanced models with nested grouped validation and tuning.
4. Run a three-seed PyTorch MLP benchmark and compare it with the best Part 3
   model.
5. Perform exploratory PCA/K-means on the numeric measurements.
6. Assess interpretability and responsible use.
7. Integrate everything into one notebook, report and viva package.

### Scope

- Single survey year: 2022 NHAMCS ED public-use file.
- Supervised task: five-class `IMMEDR` classification (labels 1–5).
- Primary metric: macro-averaged F1.
- Grouped validation on `HOSPCODE`.
- Interpretability for six completed supervised models; the MLP has no
  dedicated interpretability artifacts.
- Exploratory unsupervised analysis of the seven numeric measurements.

### Expected contribution

An honest, reproducible benchmark of what arrival-time and documented
reason-for-visit information can predict about recorded triage acuity, with
explicit leakage controls, grouped validation, and clearly stated limitations.
It is not a clinical tool.

### Why ED triage is a challenging ML problem

- The target is ordinal but is evaluated as five classes.
- Class imbalance is severe (class 3 is 52.32%; class 1 is 1.36%).
- Many variables are recorded after triage or are derived from it.
- Some demographic variables were imputed by NCHS using triage level.
- Triage practice varies across the 147 hospitals.
- The recorded label is a documentation decision, not a clinical ground truth.

---

## Section B — Dataset

### What NHAMCS is

NHAMCS is the National Hospital Ambulatory Medical Care Survey, published by
CDC/NCHS. It collects national data on hospital emergency department visits.

### What the 2022 ED public-use file contains

The file `ed2022-stata.dta` has 16,025 rows and 913 columns, is 37,720,094
bytes, and has SHA-256
`0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`.

### What a visit represents

One row is one sampled emergency department visit. The target is the recorded
urgency level for that visit.

### Dimensions and cohort

| Item | Value |
|---|---:|
| Raw records | 16,025 |
| Raw columns | 913 |
| Modelling cohort | 10,207 visits (63.68%) |
| Hospitals | 147 (`HOSPCODE`) |
| Excluded rows | 5,818 |

Excluded `IMMEDR` states include `-8` unknown (3,788), `7` ESA does not conduct
nursing triage (1,079), `0` no triage recorded (587), and `-9` blank (364).

### Target classes

| Code | Level | n | % |
|---|---|---:|---:|
| 1 | Immediate | 139 | 1.36 |
| 2 | Emergent | 1,595 | 15.63 |
| 3 | Urgent | 5,340 | 52.32 |
| 4 | Semi-urgent | 2,826 | 27.69 |
| 5 | Non-urgent | 307 | 3.01 |

### Why codes 0 and 7 were excluded

They are documentation states, not urgency levels. Code 0 means no triage was
recorded. Code 7 means the facility does not conduct nursing triage. Treating
them as classes would ask the model to predict a recording state rather than
patient urgency.

### Why class imbalance matters

A model that always predicts class 3 gets 52.32% accuracy but only 0.1374
Macro-F1. Accuracy hides poor performance on rare classes. Macro-F1 weights
each of the five classes equally, so failure on classes 1 and 5 lowers the score
directly.

### Hospital grouping

`HOSPCODE` identifies 147 hospitals. Hospital identity is associated with the
target (Cramer's V = 0.303). `HOSPCODE` is used only for grouped splitting and is
never a predictive feature.

---

## Section C — Data preprocessing

### Feature register

18 raw NHAMCS source variables map to 20 engineered columns, selected by
collection timing, not by correlation with the target:

- 7 numeric measurements: `ARRTIME`, `TEMPF`, `PULSE`, `RESPR`, `BPSYS`,
  `BPDIAS`, `POPCT`.
- 2 binary measurement-provenance flags (Doppler/palpation for pulse and
  diastolic blood pressure).
- 6 low-cardinality categorical variables: visit month, day of week, residence,
  ambulance arrival, interfacility transfer, seen within 72 hours.
- 5 four-digit reason-for-visit codes: `RFV13D`–`RFV53D`.

The full table is in `docs/feature_register.md`.

### Missing values

Missing numeric values are median-imputed with an explicit missingness
indicator. Categorical values receive a constant category and are one-hot
encoded. Missingness is not silently converted to zero.

### Sentinel codes

Sentinels are resolved per variable, not by a global rule:

- `998` is a Doppler/palpation method code in `PULSE` and `BPDIAS`, but a real
  99.8 °F reading in `TEMPF`.
- `AMBTRANSFER = -7` is structural absence (not applicable), not missingness.
- `RFV*D = 0` means no complaint recorded.
- Nothing is clipped, winsorised or deleted by an IQR or z-score rule.

### Categorical encoding

One-hot encoding. The RFV block uses `min_frequency=10` and
`handle_unknown="infrequent_if_exist"`. The binary flags are passed through
unscaled so rare provenance flags do not become outliers after scaling.

### Numeric scaling

Numeric measurements are standardised after median imputation and the
missingness indicator.

### Feature selection and leakage

- 794 post-triage variables excluded.
- 5 variables derived from post-triage variables excluded.
- Demographic fields (`AGE`, `SEX`, `RACER`, `RACERETH`, `RACEUN`, `ETHIM`,
  `ETHUN`) excluded because NCHS imputed them using a model whose inputs
  included triage level. 22.84% of the modelling population carries at least one
  such value.
- Two health-history flags (`DIABFLAG`, `HLTHYR`) excluded as leakage-suspect.
- Survey administration fields excluded as structural.
- `HOSPCODE` is never a feature; a leakage check enforces its absence.

### RFV assumption

The reason-for-visit codes are the strongest signal in the file (Cramer's V
0.41–0.51). They were assigned retrospectively by the data contractor with a
documented 2.4% recoding error rate. They are retained under a disclosed
assumption, and a `no_rfv` condition (15 columns) tests dependence on them.

### Training-fold-only fitting

The preprocessing is one scikit-learn `Pipeline` around a four-block
`ColumnTransformer`. Every imputation median, category vocabulary, rare-category
threshold and scaling moment is learned inside `Pipeline.fit` on training rows
only. The pipeline is refitted inside each training fold. The validation/test
fold never influences preprocessing.

### Why test data must not influence preprocessing

If the full dataset is used to fit imputation or scaling, information from the
held-out rows leaks into training. This makes validation performance optimistic
and not a fair estimate of performance on unseen data.

---

## Section D — Validation methodology

### Train/validation/test concepts

Training data fits model parameters. Validation data selects hyperparameters or
early-stopping epochs. Test data estimates performance once. In nested cross-
validation, the outer fold acts as the test partition and the inner folds act as
validation partitions.

### Cross-validation

Split the data into folds; train on some folds and evaluate on the held-out
fold; repeat and summarise. It gives a more stable estimate than one split.

### StratifiedKFold

Keeps class proportions similar in each fold. It splits rows independently.

### GroupKFold

Keeps all rows from a group (here a hospital) in the same fold, so no hospital
appears in both training and validation.

### StratifiedGroupKFold

Combines both ideas: keeps groups together and tries to preserve class
proportions across folds. This project uses it because both class imbalance and
hospital grouping matter.

### Nested cross-validation

An outer loop estimates generalisation. An inner loop, built only from each
outer-training partition, selects hyperparameters or early-stopping epochs. The
outer test fold is never used for selection.

### Folds in this project

- Outer: 5 folds, `StratifiedGroupKFold`, grouped by `HOSPCODE`, seed 42.
- Inner: 3 folds, same splitter and grouping, drawn from each outer-training
  partition.
- Outer fold 0 training partition: 8,167 visits, 116 hospitals.
- Outer fold 0 held-out partition: 2,040 visits, 31 hospitals.

### Why grouping by hospital matters

Hospitals differ in triage policy. If a hospital appears in both training and
validation, the model can learn hospital-specific patterns and appear better
than it will be on a new hospital. Grouped validation tests transfer to unseen
hospitals.

### Why a random row split is misleading

A random row split mixes hospitals across both sides. Hospital identity alone
has Cramer's V 0.303 with the target, so a random split can measure
memorisation of hospital patterns rather than generalisation.

### Why seed 42

It is a fixed, declared seed (`src/config.py`, `RANDOM_STATE = 42`) so splits
are reproducible. It is not a special statistical choice.

### Interpreting fold variability

Fold SD is the sample SD across five outer folds from one partition. It
describes variation between folds. It is not a confidence interval and not a
multi-seed uncertainty estimate.

---

## Section E — Model explanations

Only models actually implemented are listed.

### Dummy classifier

- **Idea:** predicts the majority class (class 3).
- **Assumptions:** none about the data.
- **Strength:** gives the floor any model must beat.
- **Weakness:** learns nothing.
- **Why included:** a required baseline.
- **Hyperparameters:** `strategy="most_frequent"`.
- **On this dataset:** Macro-F1 0.1374, accuracy 0.5232.
- **Likely question:** "Why is its Macro-F1 low while its accuracy is high?"
  Because macro-F1 averages five classes; four classes have zero F1.

### Gaussian Naive Bayes

- **Idea:** models each feature conditionally independently per class using
  Gaussian distributions for numeric features.
- **Assumptions:** conditional independence and Gaussianity.
- **Strengths:** fast, simple, few parameters.
- **Weaknesses:** independence assumption is violated by correlated vitals and
  one-hot features.
- **Why included:** Part 2 baseline.
- **Hyperparameters:** none tuned in Part 2.
- **On this dataset:** Macro-F1 0.1585 full; collapses to 0.0987 without RFV.
- **Likely question:** "Why does it fail?" Strong feature dependence and weak
  numeric signal.

### Decision Tree (Gini)

- **Idea:** recursive splits chosen by Gini impurity.
- **Assumptions:** none strong; piecewise-constant decision boundaries.
- **Strengths:** interpretable, handles non-linearity, no scaling needed.
- **Weaknesses:** high variance, overfits, unstable across folds.
- **Why included:** Part 2 baseline; hand-worked Gini split in Part 2.
- **Hyperparameters:** untuned in Part 2 (`random_state=42`).
- **On this dataset:** Macro-F1 0.2799, accuracy 0.4627; no-RFV 0.2456.
- **Likely question:** "Why is its accuracy below the majority-class floor?"
  It makes many errors on class 3 and spreads predictions across classes.

### Random Forest

- **Idea:** bagged ensemble of decision trees with random feature subsets.
- **Assumptions:** none strong; benefits from feature interactions.
- **Strengths:** strong non-linear baseline, lower variance than one tree.
- **Weaknesses:** slower, harder to interpret directly, can still overfit.
- **Why included:** Part 3 ensemble.
- **Important hyperparameters:** `n_estimators` (100 in selected folds),
  `max_depth` (partial/None), `max_features="sqrt"`,
  `min_samples_leaf`, `class_weight="balanced"`.
- **On this dataset:** full Macro-F1 0.333522 ± 0.011481; no-RFV 0.277818
  ± 0.0130 (the only Part 3 no-RFV run).
- **Likely question:** "What does the RFV drop show?" Random Forest loses about
  0.0557 Macro-F1 when RFV is removed, showing strong dependence on RFV.

### AdaBoost

- **Idea:** sequential ensemble that reweights misclassified examples.
- **Assumptions:** weak learners combine to form a strong learner.
- **Strengths:** simple boosting baseline.
- **Weaknesses:** sensitive to noisy labels and class imbalance; this project
  uses inverse-frequency sample weights.
- **Why included:** Part 3 ensemble.
- **Hyperparameters:** base estimator depth, `n_estimators=100`,
  `learning_rate` 0.5 or 1.0 selected per fold.
- **On this dataset:** Macro-F1 0.239003 ± 0.012432; weaker than the single
  decision tree.
- **Likely question:** "Why is AdaBoost weaker than a single tree?"
  Multi-class boosting with imbalanced data and noisy labels can be unstable;
  inverse-frequency weighting and shallow base learners limit it.

### XGBoost

- **Idea:** gradient-boosted trees with regularisation.
- **Assumptions:** additive tree model fits residuals.
- **Strengths:** strong tabular performance with regularisation.
- **Weaknesses:** many hyperparameters; sensitive to tuning; different runtime
  environment here (Python 3.14.2 versus 3.13.5 for baselines).
- **Why included:** Part 3 advanced model.
- **Hyperparameters:** depth and learning rate selected per outer fold.
- **On this dataset:** Macro-F1 0.325958 ± 0.013313; no-RFV run was not done.
- **Likely question:** "Did XGBoost win?" No. It was below Random Forest and the
  regularised linear models.

### Ridge logistic regression

- **Idea:** logistic regression with L2 penalty.
- **Assumptions:** linear decision boundary in the transformed feature space.
- **Strengths:** stable, fast, shrinks correlated coefficients smoothly.
- **Weaknesses:** cannot model complex interactions automatically.
- **Why included:** regularised linear comparison.
- **Hyperparameters:** regularisation strength selected inside inner folds.
- **On this dataset:** Macro-F1 0.348532 ± 0.018312, effectively tied with
  Lasso and Elastic Net.
- **Likely question:** "Why do one-vs-rest logistic models behave like this?"
  scikit-learn fits one binary classifier per class and picks the largest
  decision value.

### Lasso logistic regression

- **Idea:** logistic regression with L1 penalty for sparse selection.
- **Assumptions:** same linear family.
- **Strengths:** selects features, may simplify the model.
- **Weaknesses:** unstable selection with correlated features.
- **Why included:** regularised linear comparison.
- **On this dataset:** Macro-F1 0.348666 ± 0.018398.
- **Likely question:** "How is it different from Ridge?" L1 can shrink
  coefficients to exactly zero; L2 shrinks smoothly toward zero.

### Elastic Net logistic regression

- **Idea:** logistic regression with combined L1 and L2 penalties.
- **Assumptions:** linear decision boundary.
- **Strengths:** handles correlated features (L2) and performs modest selection
  (L1); works well on a modest-width representation with one-hot blocks.
- **Weaknesses:** still linear; not a causal model.
- **Why included:** Part 3 regularised linear model.
- **Hyperparameters:** alpha and l1_ratio selected inside inner folds.
- **On this dataset:** descriptive leader, Macro-F1 0.348945 ± 0.018491,
  pooled OOF 0.349476. Per-class pooled recall: class 1 0.0719, class 2 0.2646,
  class 3 0.7532, class 4 0.5067, class 5 0.0521.
- **Likely question:** "Is it significantly better than Ridge/Lasso?" No. The
  gap is under 0.0005; no significance test is claimed.

### PyTorch MLP

- **Idea:** feed-forward neural network with two hidden layers.
- **Architecture:** CPU, hidden layers 256 and 128, ReLU, dropout 0.30,
  five output logits.
- **Training:** cross-entropy, AdamW (lr 0.001, weight decay 0.0001), batch
  size 256, at most 100 epochs, early-stopping patience 12.
- **Protocol:** seeds 42, 43, 44; same five outer folds; early stopping uses
  three inner grouped folds only; median best epoch is used for the outer fit.
- **Strengths:** can model non-linear interactions.
- **Weaknesses:** black box; needs tuning; no interpretability artifacts here.
- **On this dataset:** seed 42 0.304151 ± 0.008891; seed 43 0.305666 ±
  0.005558; seed 44 0.316808 ± 0.007299. Zero recall for classes 1 and 5 on all
  seeds. Lower than Elastic Net on all 15 paired fold comparisons.
- **Likely question:** "Why did it lose to a linear model?" The data have a
  structured, modest-width representation with a high-cardinality one-hot RFV
  block and weak numeric structure; regularisation and stable linear fitting
  suit this better than an untuned MLP.

---

## Section F — Evaluation metrics

- **Accuracy:** fraction of correct predictions. Misleading here because the
  majority class is 52.32%.
- **Precision:** TP / (TP + FP) for one class. Of predicted positives, how many
  are correct.
- **Recall:** TP / (TP + FN) for one class. Of true positives, how many are
  found.
- **F1-score:** harmonic mean of precision and recall.
- **Macro-F1:** unweighted mean of per-class F1 over fixed labels 1–5. Every
  class has equal weight. This is the primary metric.
- **Weighted-F1:** per-class F1 weighted by class support. Closer to accuracy
  and dominated by class 3.
- **Confusion matrix:** table of true versus predicted classes. Shows where
  errors concentrate.
- **Per-class recall:** recall for each class. Makes rare-class failure visible.
- **Out-of-fold (OOF) predictions:** predictions for each row when it was in the
  held-out outer fold. Every row gets exactly one prediction.
- **Pooled OOF Macro-F1:** Macro-F1 computed once on all 10,207 OOF predictions
  together.
- **Mean outer-fold Macro-F1:** average of the five fold-level Macro-F1 scores,
  with sample SD.

### Why mean outer-fold and pooled OOF can differ

Fold metric averages give each fold equal weight even when fold sizes or class
compositions differ. Pooled OOF combines all predictions first, so larger folds
and global class counts affect the result. They answer similar but not
identical questions; both are reported. For Elastic Net they are close:
0.348945 versus 0.349476.

### Numerical example

Suppose class 1 has 100 visits. A model finds 7, with 13 false alarms. Recall is
7/100 = 0.07. Precision is 7/20 = 0.35. F1 is about 0.117. That class still
contributes a low F1 to Macro-F1 even if overall accuracy is high.

---

## Section G — Results and interpretation

### Why Elastic Net was the descriptive winner

It has the highest mean outer-fold Macro-F1 (0.348945) and pooled OOF Macro-F1
(0.349476). The pre-declared selection rule uses mean outer-fold Macro-F1 with
pooled OOF as tie-breaker. No tie occurs at stored precision. Ridge and Lasso
are effectively tied with it.

### Why its score is still modest

The available pre-triage signal is weak. The six initial vital signs are
essentially unassociated with assigned triage level. The strongest signal is the
retrospective RFV code, which carries timing uncertainty. Recording differences
between hospitals add noise.

### Why the MLP did not outperform it

The MLP is lower on all 15 paired fold comparisons. The representation is
structured and modest in width with a high-cardinality one-hot block. Regularised
linear models are stable and competitive there. The MLP has no dedicated tuning
beyond the defined protocol and shows serious minority-class failure (zero
recall for classes 1 and 5).

### What zero recall for classes 1 and 5 means

The model never predicted class 1 or class 5 correctly in any seed's pooled OOF
predictions. All true Immediate and Non-urgent visits were missed or assigned
another class. Because macro-F1 weights these classes equally, this failure
lowers the score materially.

### Why accuracy alone is insufficient

The Dummy baseline gets 0.5232 accuracy with Macro-F1 0.1374. A model can look
acceptable on accuracy while failing almost completely on rare classes.

### Why this does not establish clinical usefulness

The target is a documentation label, not a clinical ground truth. There is no
calibration analysis, no prospective validation, no demographic fairness audit
and no test of patient outcomes. The study is descriptive and educational.

---

## Section H — PCA and K-means

- **PCA:** linear projection onto orthogonal directions of maximum variance.
- **Dimensionality reduction:** replace correlated features with a few
  components.
- **Explained variance:** share of total variance captured by a component. Here
  PC1 = 25.5%, PC2 = 21.8%, cumulative 47.3%; five components are needed to pass
  85%.
- **K-means:** partitions rows into k clusters by minimising within-cluster
  squared distance to centroids.
- **Centroids:** cluster means in standardised feature space.
- **Inertia:** sum of squared distances to the assigned centroid; lower is
  tighter but always decreases with k.
- **Silhouette score:** measures how similar a point is to its own cluster
  compared with the nearest other cluster; ranges roughly −1 to 1.
- **Adjusted Rand Index (ARI):** compares two partitions; 1 means identical,
  0 means chance-level agreement.
- **Choosing k:** pre-declared rule selects the highest mean silhouette on the
  training partition; ties at four decimals go to the smaller k. Inertia and
  Davies–Bouldin are diagnostics only.
- **Primary result:** k = 2, silhouette 0.364289 (held-out 0.363891).
- **Complete-case sensitivity:** 6,975 complete rows, rule selects k = 4,
  silhouette 0.180977; at k = 2 silhouette 0.168383 and ARI = −0.018703 against
  primary assignments.
- **Imputation sensitivity:** visits with imputed blood pressure share one
  standardised value and form a straight line in the PC1/PC2 plane (correlation
  0.98). 59.2% of training visits with imputed BP fall in cluster 1 versus 9.4%
  with observed BP. The primary k = 2 split is largely an imputation artifact.
- **Stability:** rule selects k = 2 in 3 of 5 training partitions and k = 4 in
  2; across 10 seeds, 9 reproduce the primary partition (ARI ≥ 0.91).
- **Why clustering is not triage prediction:** it is unsupervised, uses only
  seven numeric measurements, ignores RFV, and never uses `IMMEDR` in fitting.
  Both clusters contain every triage level in similar proportions. Clusters are
  not clinical categories.

---

## Section I — Interpretability and responsible use

- **Feature importance:** describes how much a fitted model relies on a
  variable. Here it is grouped permutation decrease in held-out Macro-F1, plus
  XGBoost TreeSHAP (grouped raw-margin contributions).
- **RFV13D:** the leading source group for all six completed models. Elastic Net
  0.1076 ± 0.0048, Lasso 0.1074 ± 0.0045, Ridge 0.1071 ± 0.0047, XGBoost
  0.0755 ± 0.0071, Random Forest 0.0630 ± 0.0079, AdaBoost 0.0586 ± 0.0142.
- **Correlation versus causation:** importance shows model reliance on a feature
  on this evaluation set. It does not show that changing the feature changes
  triage acuity, or that the feature is clinically valid.
- **Dataset bias:** the data are one survey year and one country; triage
  protocols vary by hospital; the target is a documentation label.
- **Missingness:** median imputation creates the BP line that drives primary
  clustering; missingness indicators are used in supervised preprocessing.
- **Demographic fairness limitations:** age, sex, race and ethnicity fields are
  excluded as target-imputed leakage. No demographic fairness claim can be made.
  Residence and arrival mode are not substitutes.
- **Distribution shift:** one year only; no temporal or external validation.
- **Clinical validation:** none performed. No calibration analysis.
- **Human oversight:** essential in any hypothetical future use.
- **Why not deploy:** no clinical validity, no fairness audit, no calibration,
  zero recall on the most urgent and least urgent MLP classes, weak rare-class
  recall even for the leader, and the RFV timing assumption is unresolved.

---

## Section J — Limitations and future work

### Actual limitations

1. The target is a documentation label, not a clinical outcome.
2. Weak minority-class recall; the MLP has zero recall for classes 1 and 5,
   and even Elastic Net reaches only 0.0719 and 0.0521.
3. Single survey year, single country, 147 hospitals.
4. One splitting seed and one 5-fold outer partition; fold SD is not a
   multi-seed uncertainty estimate.
5. Historical runtime environments differ across model families.
6. Part 2 fold metrics were recovered from notebook displays rounded to four
   decimals; no full-precision Part 2 fold CSV exists.
7. RFV timing is an unresolved assumption (2.4% recoding error, retrospective
   coding).
8. No no-RFV runs for AdaBoost, XGBoost, or the logistic models; only Random
   Forest has one.
9. No MLP interpretability artifacts.
10. No demographic fairness audit is possible because those fields are excluded.
11. No calibration analysis, no abstention policy, no prospective validation.
12. Comparison is descriptive; no significance claims.

### Speculative future work (not done)

- Additional survey years and external hospitals.
- Calibration and decision-curve analysis.
- Pre-declared subgroup fairness audit using properly collected attributes.
- Cost-sensitive or ordinal modelling.
- MLP tuning and integrated interpretability.
- Mixed-type clustering (k-prototypes/Gower).
- Prospective silent-mode evaluation with clinician oversight.

---

## Section K — Individual contribution

Based strictly on merged pull requests and Git history on `dev`:

| Member | Verified contributions from repository history |
|---|---|
| Haris Kamal Rana (`harisrana-dev`) | Maintainer. Shared hospital-grouped evaluation framework (PR #6), supervised results integration (#24), nested tuning harness (#25), environment standardisation (#26), XGBoost acceptance tests (#33), Part 3 consolidation (#34), canonical notebook (#35), corrected complete-case PCA/K-means (#38), corrected MLP protocol (#40), Issue #19 comparison (#42), final notebook/report integration (#43–#46). |
| Wahad Ahmed (`mwa902`) | Hand-worked Gini split calculation (#9), nested regularised logistic experiments (#31). |
| Romaisa Irfan (`romaisairfan`) | Gini Decision Tree experiment (#8), nested Random Forest and AdaBoost results (#29), Part 4 interpretability and responsible-use results (#36). |
| Fiza (`fizanoor0208`) | Gaussian Naive Bayes write-up (#10), nested XGBoost experiment (#30), CPU PyTorch MLP experiment (#39). |

**Pending confirmation:** the exact presentation speaking split and any
unnamed coursework contributions are not recorded in the repository. Confirm
them with the group before the viva. Do not invent additional attribution.
