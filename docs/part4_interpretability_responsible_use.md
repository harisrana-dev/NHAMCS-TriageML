# Part 4 — Interpretability and responsible-use limitations

## Scope and reproducibility

The interpretation artifacts use the verified NHAMCS 2022 ED dataset
(SHA-256 `0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`),
the 10,207-visit eligible cohort, `IMMEDR` classes 1–5, and five
`StratifiedGroupKFold` outer folds grouped by `HOSPCODE` (seed 42). Each model
is refit on the corresponding outer-training partition with the per-fold
hyperparameters and weight policy already recorded by the Part 3 evaluation.
The script refuses to write results unless the refitted outer-fold predictions
match the saved OOF predictions and fold assignments exactly.

The completed comparable full-condition models included here are Random Forest,
AdaBoost, XGBoost, and Ridge, Lasso, and Elastic Net logistic regression (the
Part 3 full-condition leader). These have completed result artifacts. **The
PyTorch MLP from Issue #16 has no completed result artifacts yet** and therefore
is not included; its fold-specific importance analysis remains pending that
dependency. This is a scoped deliverable, not a claim that Issue #18's dependency
set is complete.

Reproduce the artifacts from the repository root, with the core and optional
XGBoost dependencies installed and the verified dataset available:

```powershell
python -m scripts.run_interpretability
```

Outputs are written to `reports/interpretability/`:

| Artifact | Contents |
|---|---|
| `permutation_importance_by_fold.csv` | Per-model, per-fold grouped permutation results and fold baseline macro-F1 |
| `permutation_importance_summary.csv` | Mean importance and sample SD across the five outer folds |
| `permutation_importance.png` | Top ten raw-source groups per completed model |
| `xgboost_treeshap_by_fold.csv` | Per-fold XGBoost TreeSHAP contributions grouped to raw sources |
| `xgboost_treeshap_summary.csv` | Mean absolute grouped contribution and sample SD across folds |
| `xgboost_treeshap.png` | Top grouped TreeSHAP contributions |
| `subgroup_error_descriptive.csv` | OOF macro-F1 and accuracy by available non-protected proxy |
| `feature_legend.csv` | Engineered-to-raw NHAMCS feature mapping |
| `metadata.json` | Dataset identity, protocol, repeat count, and scope |

### Importance interpretation and traceability

Permutation importance is the decrease in fixed-label macro-F1 on the held-out
outer fold after permuting one raw NHAMCS source variable. Five repeat
permutations are run within each fold. All engineered columns derived from a
single source are shuffled together (for example, both `pulse_bpm` and
`pulse_measured_by_doppler` for `PULSE`) so source-variable relationships are
preserved. Fold-local preprocessing and model fitting are unchanged; the outer
test fold is used only for scoring.

The `raw_source` column in each importance table maps through
`feature_legend.csv` to the engineered input feature names and, in turn, the raw
NHAMCS source identifiers in
[`feature_register.md`](feature_register.md). Importance is a model- and
evaluation-set-specific predictive association, **not** a causal effect,
clinical rationale, or evidence that the variable should guide care. Correlated
features can share or mask permutation importance; values may be negative and
may vary across held-out hospitals. The reported fold SD describes only this
single five-fold partition, not multi-seed or population uncertainty.

Across all six completed models, `RFV13D` has the largest mean grouped
permutation decrease. The table gives its mean decrease in macro-F1 and sample
SD across the five outer folds:

| Model | Mean decrease | SD across folds |
|---|---:|---:|
| Random Forest | 0.0630 | 0.0079 |
| AdaBoost | 0.0586 | 0.0142 |
| XGBoost | 0.0755 | 0.0071 |
| Ridge logistic | 0.1071 | 0.0047 |
| Lasso logistic | 0.1074 | 0.0045 |
| Elastic Net logistic | 0.1076 | 0.0048 |

These are descriptive fold summaries, not tests of differences between models.
The large `RFV13D` importance does not establish that the retrospective reason
code was available at triage or resolve the disclosed RFV timing assumption.

### XGBoost TreeSHAP decision

TreeSHAP is included using XGBoost's native `Booster.predict(...,
pred_contribs=True)` implementation, grouped from transformed one-hot/model
columns back to the raw NHAMCS sources. This avoids adding `shap` or LIME as a
project dependency; it uses the already-approved optional
`requirements-xgboost.txt` dependency. These are grouped **raw-margin**
contributions, not probability contributions. They are model explanations, not
causal attributions or clinical evidence, and should not be compared numerically
with macro-F1 permutation importance.

## Descriptive subgroup error analysis

`subgroup_error_descriptive.csv` reports pooled out-of-fold macro-F1 and
accuracy for `patient_residence` (raw `RESIDNCE`) and `arrival_by_ambulance`
(raw `ARREMS`), for the same completed models. Categories with fewer than 30
observations are omitted; the number of omitted categories is recorded. These
are operational/context proxies available in the approved feature register,
not protected demographic attributes. No significance tests, confidence
intervals, causal explanations, or fairness metrics are reported. Group sizes,
class mix, and hospital composition can differ, so observed error differences
are descriptive and do not identify their cause. The source category codes are
retained as recorded; consult the NHAMCS codebook rather than infer meanings
from the numeric labels.

## Fairness-audit limitation

The demographic fields `AGE`, `SEX`, `RACER`, `RACERETH`, `ETHIM`, `ETHUN`, and
`RACEUN` are excluded from model inputs because NCHS imputed them with a model
that used triage level as an input; including them would introduce target-linked
leakage. Those same exclusions mean this project **cannot audit performance or
fairness across demographic groups**. It makes **no demographic fairness,
equity, or absence-of-bias claim**. Residence and arrival mode are not substitutes
for age, sex, race, or ethnicity, and descriptive proxy results cannot establish
demographic fairness. A future valid demographic audit requires appropriately
collected, non-target-imputed demographic attributes, justified governance and
privacy review, and a predeclared analysis.

## Responsible use and prohibited claims

- `IMMEDR` is a documentation label reflecting triage protocols and practice
  across 147 hospitals; it is not a clinical outcome or ground truth for patient
  need. No clinical validity, diagnostic accuracy, patient benefit, safety,
  operational readiness, or fitness-for-triage claim is made.
- Model confidence or predicted class probabilities are **not** evidence of
  calibration. No calibration analysis is performed here; do not describe the
  outputs as calibrated risks or interpret a confidence value as a probability
  of clinical correctness.
- The target is imbalanced, the most urgent classes are rare, there is one survey
  year and one seed, and only five hospital-grouped folds are available. Results
  are exploratory and conditional on these data and protocol choices.
- RFV codes were assigned retrospectively and carry the disclosed timing and
  recoding uncertainty in [`feature_register.md`](feature_register.md). Strong
  importance for RFV does not resolve that uncertainty.
- The analyses are educational research artifacts only. They are not a triage
  tool and must not be used to prioritize, delay, or deny real-world care.
