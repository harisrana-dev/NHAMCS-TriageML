# Viva Questions and Answers — NHAMCS-TriageML

At least 80 questions, organised into 15 categories. All answers are specific to
this project and match the committed code, notebook and artifacts.

---

## 1. Project overview

**1. What is the research question?**
How accurately can five-class ED triage acuity (`IMMEDR` 1–5) be predicted at
arrival from timing, vital signs and documented reason-for-visit information in
the 2022 NHAMCS ED dataset, and how much of that performance survives when
evaluation holds out whole hospitals?

**2. Why is the second half of the question important?**
Because triage practice differs across the 147 hospitals and hospital identity
is associated with the target (Cramer's V 0.303). A random split can measure
hospital memorisation rather than transfer to new hospitals.

**3. Is this a clinical triage system?**
No. It is an academic ML research project. No clinical validity, safety,
fairness or deployment claim is made.

**4. What are the project's parts?**
Part 1: data audit, target, cohort, leakage and pipeline. Part 2: Dummy,
GaussianNB and Gini Decision Tree baselines. Part 3: RF, AdaBoost, XGBoost,
Ridge, Lasso and Elastic Net with nested grouped validation. Part 4: MLP,
PCA/K-means, interpretability and responsible use. Part 5: integration, report
and viva preparation.

**5. What is the main finding?**
Elastic Net logistic regression is the descriptive leader among evaluated
models (mean outer-fold Macro-F1 0.348945 ± 0.018491; pooled OOF 0.349476).
Ridge and Lasso are effectively tied. The MLP is lower on all 15 paired fold
comparisons.

**6. What is the main contribution?**
A reproducible, leakage-controlled, hospital-grouped benchmark with honest
reporting of weak signal, rare-class failure and limitations.

---

## 2. Dataset

**7. What dataset is used?**
The 2022 NHAMCS Emergency Department public-use file (CDC/NCHS).

**8. What are its raw dimensions and identity?**
16,025 rows × 913 columns; 37,720,094 bytes; SHA-256
`0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`.

**9. What is a row?**
One sampled emergency department visit.

**10. What is the modelling cohort?**
10,207 visits (63.68%) from 147 hospitals, where `IMMEDR` is 1–5.

**11. Why are 5,818 rows excluded?**
Their `IMMEDR` is not a 1–5 urgency level: `-8` unknown (3,788), `7` ESA does
not conduct nursing triage (1,079), `0` no triage recorded (587), `-9` blank
(364). Codes 0 and 7 are documentation states, not urgency levels.

**12. What is the target distribution?**
Class 1: 139 (1.36%); 2: 1,595 (15.63%); 3: 5,340 (52.32%); 4: 2,826 (27.69%);
5: 307 (3.01%).

---

## 3. Preprocessing

**13. How many features are used?**
18 raw source variables mapped to 20 engineered columns in the `full` condition;
15 columns in the `no_rfv` condition.

**14. What are the feature blocks?**
Seven numeric measurements, two binary measurement-provenance flags, six
low-cardinality categorical variables, and five four-digit RFV codes.

**15. How are missing numeric values handled?**
Median imputation plus an explicit missingness indicator, then standard scaling.
Parameters are learned only on training rows.

**16. How are categorical values encoded?**
One-hot encoding. Low-cardinality categoricals use a constant imputer; RFV uses
`min_frequency=10` and `handle_unknown="infrequent_if_exist"`.

**17. Why are sentinels handled per variable?**
The same number means different things. 998 is a Doppler/palpation method code
in `PULSE` and `BPDIAS`, but a real 99.8 °F reading in `TEMPF`. `AMBTRANSFER =
-7` is structural absence, not missingness. `RFV*D = 0` means no complaint
recorded.

**18. Why are binary flags not scaled?**
They are rare provenance flags; scaling would turn a rare 0/1 flag into an
extreme value and distort the numeric block.

---

## 4. Data leakage

**19. What is data leakage here?**
Using information that would not be available at the triage decision, or whose
creation used the target, to train or preprocess the model.

**20. How many post-triage variables were excluded?**
794 post-triage variables and 5 derived variables.

**21. Why are demographic variables excluded?**
`AGE`, `SEX`, `RACER`, `RACERETH`, `RACEUN`, `ETHIM`, `ETHUN` were imputed by
NCHS using a model whose inputs included triage level. 22.84% of the modelling
population carries at least one such value.

**22. What is the RFV timing issue?**
The four-digit reason-for-visit codes were assigned retrospectively from the
presenting complaint, with a documented 2.4% recoding error rate. They are
retained under a disclosed assumption.

**23. Why is `HOSPCODE` never a feature?**
It is the grouping identifier and is excluded from the feature matrix. A
built-in leakage check enforces its absence.

**24. How is preprocessing leakage prevented?**
The entire preprocessing is a scikit-learn `Pipeline` around a
`ColumnTransformer`, fitted inside each training fold only. Test rows never
influence imputation, encoding or scaling.

---

## 5. Validation

**25. What splitter is used?**
`StratifiedGroupKFold`, grouped by `HOSPCODE`, seed 42.

**26. What is the nesting structure?**
Outer loop: 5 folds for evaluation. Inner loop: 3 folds from each outer-training
partition for hyperparameter selection (and for MLP early stopping).

**27. Why use grouped CV?**
To prevent the same hospital appearing in both training and validation. This
tests transfer to unseen hospitals.

**28. What would happen with a random row split?**
Hospitals would be mixed across folds. The model could exploit hospital-specific
patterns and give an optimistic performance estimate.

**29. What are the fold sizes?**
Outer fold 0 training partition: 8,167 visits, 116 hospitals. Held-out: 2,040
visits, 31 hospitals. All 10,207 visits are covered exactly once by outer OOF
predictions.

**30. What does fold SD mean?**
Sample SD (ddof=1) of five outer-fold metrics from one partition. It is not a
confidence interval or a multi-seed uncertainty estimate.

---

## 6. ML theory

**31. What is the difference between bias and variance?**
Bias is systematic error from a too-simple model. Variance is sensitivity to the
training sample. A single decision tree has high variance; regularised linear
models and ensembles usually reduce it.

**32. What does regularisation do?**
It adds a penalty on coefficient size. L1 (Lasso) encourages sparsity; L2 (Ridge)
shrinks smoothly; Elastic Net combines both.

**33. Why can a linear model beat a neural network on tabular data?**
Tabular features are often structured and modest in width; regularisation and
stable optimisation can outperform an untuned network, especially with a
high-cardinality one-hot block and weak numeric signal.

**34. What is class imbalance?**
One or more classes have far fewer examples. Here class 3 is 52.32% and class 1
is 1.36%.

**35. What is cross-entropy loss?**
A loss that penalises the negative log-probability assigned to the true class.
The MLP trains with cross-entropy over five output logits.

**36. What is early stopping?**
Stop training when validation loss stops improving for a set number of epochs.
Here patience is 12 epochs on inner grouped folds only.

---

## 7. Model comparison

**37. Which models were evaluated?**
Dummy, GaussianNB, Gini Decision Tree, Random Forest, AdaBoost, XGBoost, Ridge,
Lasso, Elastic Net, and a three-seed PyTorch MLP.

**38. Which model won and by how much?**
Elastic Net: 0.348945 ± 0.018491 outer-fold Macro-F1, 0.349476 pooled OOF.
Lasso: 0.348666 / 0.349179. Ridge: 0.348532 / 0.349065. The gap is under
0.0005.

**39. Is Elastic Net statistically proven best?**
No. The comparison is descriptive. No significance test is performed, and the
top three are practically tied.

**40. How does Random Forest compare?**
0.333522 ± 0.011481 full condition; 0.277818 ± 0.0130 no-RFV. It is the only
Part 3 model with a no-RFV run.

**41. Why was AdaBoost so weak?**
Its full-condition Macro-F1 is 0.239003 ± 0.012432, below a single decision tree
(0.279900). Multi-class boosting with noisy labels and imbalance can be unstable
under this protocol.

**42. Why is there no no-RFV result for XGBoost or the logistic models?**
They were not run. The absences are recorded as `not_evaluated` / blank cells
rather than imputed. A pre-declared RF/AdaBoost family rule selected Random
Forest as the only no-RFV run.

---

## 8. Metrics

**43. Why Macro-F1 instead of accuracy?**
Class imbalance makes accuracy dominated by class 3. Macro-F1 gives all five
classes equal weight, so rare-class failure is visible.

**44. What is the accuracy floor and the Macro-F1 floor?**
Majority-class accuracy floor: 0.5232. Majority-class Macro-F1 floor: 0.1374.

**45. What is the difference between macro-F1 and weighted-F1?**
Macro-F1 weights every class equally. Weighted-F1 weights each class by its
support, so class 3 dominates.

**46. What is a pooled OOF metric?**
Compute predictions for every row once when it is held out, then compute the
metric over all 10,207 predictions together.

**47. Why can pooled OOF Macro-F1 differ from mean outer-fold Macro-F1?**
Fold means weight each fold equally; pooled metrics combine all predictions
first, so fold size and global class distribution affect them. Elastic Net:
0.348945 versus 0.349476.

**48. What does per-class recall show that accuracy does not?**
It shows whether rare classes are found. Elastic Net recall for classes 1 and 5
is only 0.0719 and 0.0521; the MLP has 0 for both.

---

## 9. MLP

**49. What is the MLP architecture?**
CPU-only, two hidden layers of 256 and 128 units, ReLU, dropout 0.30, five logit
outputs.

**50. What training settings are used?**
AdamW (lr 0.001, weight decay 0.0001), batch size 256, at most 100 epochs,
early-stopping patience 12, minimum validation improvement 0.0001.

**51. What were the three seed results?**
Seed 42: 0.304151 ± 0.008891, pooled 0.305640. Seed 43: 0.305666 ± 0.005558,
pooled 0.306855. Seed 44: 0.316808 ± 0.007299, pooled 0.317470.

**52. How did the MLP compare with Elastic Net?**
Lower on all 15 paired fold comparisons (5 folds × 3 seeds). Mean paired
differences: −0.044794 (seed 42), −0.043279 (seed 43), −0.032137 (seed 44).

**53. What is the zero-recall problem?**
Pooled recall for classes 1 and 5 is exactly zero for every seed: the MLP never
correctly predicts an Immediate or Non-urgent visit.

**54. Why is its ROC-AUC not enough to make it the winner?**
ROC-AUC measures ranking and was slightly higher (0.7519 versus Elastic Net's
0.7354), but Macro-F1 was the declared primary metric and measures argmax
performance at the chosen operating rule.

---

## 10. PCA and K-means

**55. What data does the unsupervised analysis use?**
Only the seven numeric measurements. Not method flags, categoricals, RFV,
`HOSPCODE` or `IMMEDR`.

**56. What is the primary clustering result?**
k = 2, silhouette 0.364289 on training; held-out silhouette 0.363891.

**57. Why is the k = 2 result considered an imputation artifact?**
Visits with imputed blood pressure share one standardised BP value, so they form
a line in the PC1/PC2 plane (correlation 0.98). 59.2% of visits with imputed BP
fall in cluster 1 versus 9.4% with observed BP.

**58. What does the complete-case sensitivity show?**
On 6,975 complete rows the rule selects k = 4, silhouette 0.180977. At k = 2 the
silhouette is 0.168383 and ARI against primary assignments is −0.018703.

**59. Why is a negative ARI important?**
An ARI near 0 means the two partitions agree at chance level; a small negative
value means they agree even less than chance. So the primary and complete-case
k = 2 partitions are effectively unrelated.

**60. Are the clusters clinical categories?**
No. Both clusters contain every triage level in proportions close to the
cohort distribution. Clustering is unsupervised and makes no triage prediction.

---

## 11. Interpretability

**61. What interpretability methods were used?**
Grouped permutation importance (decrease in held-out Macro-F1 after permuting one
raw source variable) across six models, and XGBoost TreeSHAP grouped to raw
sources.

**62. Which feature is most important?**
`RFV13D` has the largest mean grouped permutation importance for all six
completed models.

**63. What are the RFV13D values?**
Elastic Net 0.1076 ± 0.0048, Lasso 0.1074 ± 0.0045, Ridge 0.1071 ± 0.0047,
XGBoost 0.0755 ± 0.0071, Random Forest 0.0630 ± 0.0079, AdaBoost 0.0586 ±
0.0142.

**64. Does RFV13D importance prove it causes triage urgency?**
No. It shows the model relies on it on this evaluation set. It does not resolve
whether the retrospective RFV code was available at triage.

**65. Does the MLP have interpretability results?**
No. The MLP has no completed interpretability artifacts; that is a scoped
deliverable, not evidence that it is interpretable.

**66. What does the descriptive subgroup analysis show?**
For Elastic Net, pooled OOF Macro-F1 ranges roughly 0.30–0.43 across residence
categories and 0.30–0.49 across arrival-mode categories. No significance tests
or fairness metrics are claimed.

---

## 12. Responsible AI

**67. Can this model be used in a real emergency department?**
No. It has no clinical validation, no calibration analysis, weak rare-class
recall, no demographic fairness audit and an unresolved RFV timing assumption.

**68. Why can no demographic fairness claim be made?**
Age, sex, race and ethnicity were excluded because NCHS imputed them using
triage level. A valid fairness audit needs properly collected, non-target-imputed
attributes.

**69. What bias risks exist?**
Hospital practice differences, documentation differences, missingness,
single-year data, and the target being a triage record rather than patient
need.

**70. Why is human oversight necessary in any future use?**
Predictions would be advisory only. Because minority classes perform worst,
urgent and borderline cases would need review. The project includes no
abstention policy.

**71. What does the RFV assumption mean for responsible use?**
Using a retrospectively assigned code as an arrival-time predictor could be
invalid in deployment. The assumption is disclosed and tested with the no-RFV
condition, but remains unresolved.

**72. What would distribution shift look like?**
Changes in arrival patterns, measurement practice, RFV coding or triage
protocols over time or across hospitals. Only one survey year is available, so
drift monitoring is conceptual, not implemented.

---

## 13. Limitations

**73. What is the biggest limitation?**
Weak minority-class recall combined with a documentation-based target and no
clinical validation. Even the leader reaches only about 0.07 and 0.05 recall on
classes 1 and 5.

**74. How many seeds and partitions are used?**
One splitting seed and one five-fold outer partition. The MLP has three training
seeds, but the split partition is still one.

**75. Why do historical environments matter?**
Part 2 notebook: Python 3.13.5; RF/AdaBoost: Windows Python 3.12.10; XGBoost:
Python 3.14.2; logistic: Linux Python 3.12.3. All Part 3 metadata record
scikit-learn 1.9.1, but the environments are not identical.

**76. What Part 2 precision limitation exists?**
Part 2 fold metrics were recovered from notebook displays rounded to four
decimals. No full-precision Part 2 fold-metric CSV is committed.

**77. What experiments were not run?**
No-RFV for AdaBoost, XGBoost and the three logistic models; MLP interpretability;
calibration; later survey years; prospective validation.

**78. Is the model comparison inferential?**
No. It is descriptive; no significance tests or confidence intervals are claimed.

---

## 14. Code and implementation

**79. Where is the shared evaluation framework?**
`src/evaluation/` — including `runner.py`, `nested.py`, `splits.py`,
`metrics.py`, `data.py`.

**80. How is the dataset integrity enforced?**
`src/data/dataset.py` verifies file size and SHA-256 and confirms shape before
loading. `resolve_dataset_path()` uses an explicit argument,
`NHAMCS_DATA_PATH`, `data/local/ed2022-stata.dta`, or an optional sibling audit
workspace.

**81. Where is preprocessing defined?**
`src/preprocessing/` defines sentinels, the feature register and the
`ColumnTransformer` pipeline. `leakage_checks()` enforces that `HOSPCODE` and
the target are absent.

**82. Where is the report generated?**
`scripts/make_report.py` with content from `scripts/report_content.py`. It
verifies metrics against committed artifacts, writes DOCX, converts to PDF via
Microsoft Word, and derives the Markdown source.

**83. How is the notebook kept traceable?**
`notebooks/nhamcs_ed_triage_ml_project.ipynb` is the canonical executed
notebook. It was last changed in commit
`722338ddb8b9fbc246245c5f1dd6c0ec368342db`.

**84. What does the notebook do for Part 3?**
It loads the committed Part 3 result artifacts and runs only the consolidation.
It does not refit those models.

---

## 15. Critical examiner questions

**85. What is the biggest methodological weakness of the project?**
The target is a documentation label with weak genuine arrival-time signal, and
rare-class recall is very poor. Grouped validation is sound, but it cannot
create signal that is not present.

**86. What would you change with another semester?**
Add more survey years and external hospitals, perform calibration and a
pre-declared fairness audit, tune and interpret the MLP, run the missing no-RFV
conditions, and evaluate prospectively in silent mode.

**87. How would you detect distribution shift?**
Monitor input feature distributions and prediction distributions against the
training year, and track per-class recall and calibration at hospital level.

**88. How would you validate the model prospectively?**
Silent-mode evaluation in a small set of hospitals with clinician review,
pre-declared metrics (including per-class recall and calibration), and
governance/privacy approval.

**89. How would you test fairness?**
Collect non-target-imputed demographic attributes under proper governance,
pre-declare subgroup metrics, and test calibration and error rates across
groups.

**90. How would you explain a prediction to a clinician?**
Show the model's decision inputs and their grouped permutation or SHAP
contributions, state that they describe model reliance rather than clinical
causation, and flag known uncertainty such as the RFV timing assumption and
weak rare-class performance.
