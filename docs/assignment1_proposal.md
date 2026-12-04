# Assignment 1, Part 1 — Project Proposal

- **Course:** CS-13410 Introduction to Machine Learning
- **Project:** NHAMCS Emergency Department triage acuity
- **Status:** Part 1 pipeline implemented; no clinical-use claim

## Problem and dataset

This project studies whether the nurse-recorded triage acuity of an emergency
department visit can be predicted at arrival from timing, vital signs, and
documented reason-for-visit information. The data are the 2022 National
Hospital Ambulatory Medical Care Survey (NHAMCS) Emergency Department Public
Use File: 16,025 visits, 913 variables, 37,720,094 bytes, SHA-256
`0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`.
The verified modelling cohort contains 10,207 visits from 147 hospitals.

The task is **five-class classification** of `IMMEDR` (levels 1–5). Classes
are imbalanced: class 3 is 52.32% of the cohort, while class 1 is 1.36%.
Macro-F1 is therefore the primary success metric; accuracy alone would
overweight the majority class. Evaluation in later parts groups by hospital
(`HOSPCODE`) to test performance on unseen facilities.

## Proposed approach and limitations

The selected input is 18 raw variables represented by 20 engineered columns.
Post-triage and target-leaking variables are excluded. Numeric missing values
are imputed and scaled, categorical values are encoded, and the complete
`Pipeline`/`ColumnTransformer` is fitted within each training fold to prevent
preprocessing leakage. Part 1 includes EDA visualisations and documents the
data-quality decisions; model comparisons belong to the later notebook parts.

`AMBTRANSFER = -7` is a structural “not applicable” category, not ordinary
missingness: it occurs in 8,226 of 10,207 eligible visits (80.6%), calculated
from the pinned dataset. Reason-for-visit codes were assigned retrospectively
from the presenting complaint and have a documented 2.4% recoding error rate;
their use is disclosed as an assumption and later checked with a no-RFV
condition. The data are de-identified public survey records and the model is
an academic analysis, **not a clinical decision-support tool**.

The raw dataset is not committed. Its verified identity and the project
decisions are documented in [`data/README.md`](../data/README.md),
[`feature_register.md`](feature_register.md), and
[`methodology.md`](methodology.md). Instructor approval of the dataset remains
an outstanding prerequisite.
