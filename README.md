# NHAMCS-TriageML

Machine-learning study of emergency-department (ED) triage urgency using the
2022 NHAMCS Emergency Department public-use dataset.

**Course:** CS-13410 Introduction to Machine Learning, Fall 2026, BSCS
**Institution:** University of Lahore, Faculty of Information Technology,
Department of Computer Science & IT
**Repository:** <https://github.com/harisrana-dev/NHAMCS-TriageML>

> **Scope:** This is an academic machine-learning research project, not a
> clinically validated triage system. It makes no clinical, safety, fairness or
> deployment claim.

## Project overview

Emergency departments must assign an urgency level quickly from information
available at arrival. This project asks how accurately the five-class triage
label `IMMEDR` (the immediacy with which a patient should be seen) can be
predicted from arrival-time, vital-sign and reason-for-visit information in the
2022 NHAMCS ED file, and how much of that performance survives when evaluation
holds out whole hospitals.

**Research question:**

> How accurately can five-class ED triage acuity (`IMMEDR` 1–5) be predicted at
> arrival from timing, vital signs, and documented reason-for-visit information
> in the 2022 NHAMCS ED dataset, and how much of that performance survives when
> evaluation holds out whole hospitals?

### Dataset

NHAMCS is the National Hospital Ambulatory Medical Care Survey, published by
CDC/NCHS. The 2022 Emergency Department public-use file describes sampled ED
visits in the United States. Each record is one visit.

| Property | Value |
|---|---|
| File | `ed2022-stata.dta` |
| Size | 37,720,094 bytes |
| SHA-256 | `0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2` |
| Raw shape | 16,025 rows × 913 columns |
| Target column | `IMMEDR` |
| Modelling cohort | 10,207 visits (63.68%) across 147 hospitals |
| Grouping variable | `HOSPCODE` (hospital identifier, never a feature) |

The raw file is **not redistributed here**. Obtain it separately from the
official CDC/NCHS source; see [`data/README.md`](data/README.md). The loader
verifies both file size and SHA-256 and refuses to proceed on a mismatch.

### Target and classes

`IMMEDR` is modelled as a five-class ordinal problem with fixed labels 1–5.
Primary metric: **macro-averaged F1**.

| Code | Level | n | % |
|---|---|---|---|
| 1 | Immediate | 139 | 1.36 |
| 2 | Emergent | 1,595 | 15.63 |
| 3 | Urgent | 5,340 | 52.32 |
| 4 | Semi-urgent | 2,826 | 27.69 |
| 5 | Non-urgent | 307 | 3.01 |

The 5,818 excluded rows include `IMMEDR` codes `0` and `7`. These are
documentation states ("no triage recorded" and "ESA does not conduct nursing
triage"), not additional urgency levels, so they are excluded rather than
imputed. The majority-class accuracy floor is 0.5232; the majority-class
Macro-F1 floor is 0.1374.

### Key methodological decisions

- **Leakage controls.** Of 913 variables, 794 are recorded after triage and 5
  derive from them. Demographic fields (`AGE`, `SEX`, `RACER`, `RACERETH`,
  `RACEUN`, `ETHIM`, `ETHUN`) are excluded because NCHS imputed them using a
  model whose inputs included triage level; 22.84% of the modelling population
  carries at least one such value.
- **Feature register.** 18 raw source variables map to 20 engineered columns,
  selected by collection timing. See [`docs/feature_register.md`](docs/feature_register.md).
- **RFV assumption.** The four-digit reason-for-visit codes are retained under
  a disclosed assumption. They were assigned retrospectively with a
  documented 2.4% recoding error rate. This is the most consequential judgement
  in the project.
- **Grouped validation.** Hospital identity is associated with the target
  (Cramer's V 0.303). Validation uses `StratifiedGroupKFold` on `HOSPCODE` so
  that no hospital appears in both training and validation partitions.
- **Training-fold-only preprocessing.** All imputation, encoding and scaling
  parameters are fitted inside the training folds only.

## Current completion status

| Area | Status |
|---|---|
| Project implementation (Parts 1–4) | **Complete.** Leakage-free pipeline, shared evaluation framework, Part 2 baselines, Part 3 ensembles and regularised logistic models, Part 4 MLP, PCA/K-means, interpretability and responsible-use analysis. |
| Experiments | **Complete.** Committed artifacts cover Dummy, Gaussian Naive Bayes, Gini Decision Tree, Random Forest, AdaBoost, XGBoost, Ridge, Lasso, Elastic Net, and a three-seed CPU PyTorch MLP. |
| Canonical notebook | **Complete.** `notebooks/nhamcs_ed_triage_ml_project.ipynb` covers Parts 1–4 and the Part 5 integration, with saved outputs. |
| Final report | **Complete.** `reports/final_report.md`, `.docx` and `.pdf`; 14 pages (1 title, 12 body, 1 references); figures are embedded images and tables are native Word tables. |
| Viva preparation documents | **Created.** See [`docs/viva/`](docs/viva/). |
| Presentation slide deck and timed rehearsal | **Pending.** Issue #22 remains open. |
| Instructor dataset approval | **Pending confirmation.** No written approval record is committed (course brief precondition). |
| Dataset redistribution permission | **Not claimed.** NCHS/CDC terms do not confirm re-hosting; the raw file is excluded from Git. |

## Project workflow

## Research console

The repository includes a responsive, dependency-free research dashboard in
[`web/`](web/). It reads the committed model-comparison and confusion-matrix
CSV artifacts directly and presents the dataset, evaluation results, feature
register, methodology and limitations. It is a results viewer; the repository
does not include a fitted deployable model or prediction API, so the case form
validates input ranges without generating predictions.

Start it from the repository root with:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000/web/>. The raw NHAMCS dataset is not needed to
view the committed aggregate artifacts.

- **Part 1 — Data preparation:** dataset identity and audit, `IMMEDR` target and
  cohort construction, leakage investigation, feature register, sentinel rules,
  and a leakage-free preprocessing pipeline.
- **Part 2 — Baseline models:** Dummy classifier, Gaussian Naive Bayes, and a
  Gini Decision Tree on five shared hospital-grouped folds, in `full` and
  `no_rfv` feature conditions.
- **Part 3 — Advanced models:** nested grouped validation with Random Forest,
  AdaBoost, XGBoost, Ridge, Lasso, and Elastic Net logistic regression, plus a
  consolidated comparison and provenance records.
- **Part 4 — Unsupervised, MLP and interpretability:** PCA and K-means on the
  seven numeric measurements, three-seed CPU PyTorch MLP benchmark, permutation
  importance and XGBoost TreeSHAP, and responsible-use discussion.
- **Part 5 — Integration:** final notebook execution, final report, and viva
  preparation documents.

## Results overview

All numbers below are verified against the committed artifacts under
`reports/` and the canonical notebook.

### Part 3 full-condition ranking (outer-fold Macro-F1)

| Model | Mean outer-fold Macro-F1 | SD | Pooled OOF Macro-F1 |
|---|---:|---:|---:|
| Elastic Net logistic | **0.348945** | 0.018491 | **0.349476** |
| Lasso logistic | 0.348666 | 0.018398 | 0.349179 |
| Ridge logistic | 0.348532 | 0.018312 | 0.349065 |
| Random Forest | 0.333522 | 0.011481 | 0.338361 |
| XGBoost | 0.325958 | 0.013313 | 0.326150 |
| Decision Tree (Gini) | 0.279900 | 0.019800 | 0.280000 |
| AdaBoost | 0.239003 | 0.012432 | 0.247600 |
| Gaussian Naive Bayes | 0.158500 | 0.006900 | 0.158500 |
| Dummy (most frequent) | 0.137400 | 0.000800 | 0.137400 |

Elastic Net is the **descriptive winner** among the evaluated models. Its lead
over Ridge and Lasso is less than 0.0005, and no statistical significance claim
is made. The selection convention is mean outer-fold Macro-F1 with pooled OOF
Macro-F1 as the pre-declared tie-breaker.

### MLP benchmark (three seeds, CPU, 256/128 hidden units)

| Seed | Mean outer-fold Macro-F1 ± SD | Pooled OOF Macro-F1 |
|---|---:|---:|
| 42 | 0.304151 ± 0.008891 | 0.305640 |
| 43 | 0.305666 ± 0.005558 | 0.306855 |
| 44 | 0.316808 ± 0.007299 | 0.317470 |

The MLP is lower than Elastic Net on all 15 paired fold comparisons. Its pooled
recall is zero for classes 1 and 5 across all three seeds.

### PCA and K-means (seven numeric measurements only)

| Analysis | Result |
|---|---|
| Primary imputed analysis | k = 2, silhouette **0.364289** (held-out 0.363891) |
| Complete-case sensitivity | 6,975 rows, k = 4, silhouette **0.180977** |
| Complete-case k = 2 ARI vs primary | **−0.018703** |

The primary k = 2 solution is largely an imputation artifact; the complete-case
refit shows the cluster structure is not robust. Clusters are not clinical
categories.

### Interpretability

`RFV13D` has the largest mean grouped permutation importance across all six
completed full-condition models. Feature importance does not establish
causation, and the RFV timing assumption remains unresolved.

## Repository structure

```
NHAMCS-TriageML/
├── README.md                         # authoritative project landing page
├── requirements.txt                  # core dependencies
├── requirements-xgboost.txt          # optional XGBoost dependencies
├── requirements-torch-cpu.txt        # optional PyTorch CPU dependencies
├── audit/
│   └── README.md                     # forensic audit summary and provenance
├── data/
│   └── README.md                     # acquisition, verification, permissions
├── docs/
│   ├── assignment1_proposal.md
│   ├── environment.md
│   ├── feature_register.md
│   ├── methodology.md
│   ├── nested_tuning_protocol.md
│   ├── model_experiment_guide.md       # Part 3/4 experiment entry point and final ownership
│   ├── gaussian_nb_experiment.md
│   ├── decision_tree_results.md
│   ├── gini_hand_calculation.md
│   ├── random_forest_adaboost_experiment.md
│   ├── xgboost_experiment.md
│   ├── regularized_logistic_experiment.md
│   ├── torch_mlp_experiment.md
│   ├── pca_kmeans_analysis.md
│   ├── part4_interpretability_responsible_use.md
│   └── viva/
│       ├── VIVA_PREPARATION.md
│       ├── VIVA_QUESTIONS_AND_ANSWERS.md
│       ├── LAST_MINUTE_REVISION.md
│       └── DEMONSTRATION_CHECKLIST.md
├── notebooks/
│   └── nhamcs_ed_triage_ml_project.ipynb   # canonical notebook (Parts 1–4 + Part 5 integration)
├── scripts/
│   ├── make_report.py                # builds DOCX/PDF/Markdown report
│   ├── report_content.py             # report content
│   ├── part3_consolidation.py
│   ├── run_decision_tree.py
│   ├── run_ensemble_nested.py
│   ├── run_xgboost.py
│   ├── run_logistic_nested.py
│   ├── run_torch_mlp.py
│   ├── run_issue19_comparison.py
│   ├── run_interpretability.py
│   ├── run_pca_kmeans.py
│   └── ...                           # helper scripts
├── src/
│   ├── config.py
│   ├── data/                         # dataset verification and target definition
│   ├── preprocessing/                # sentinels, feature register, pipeline
│   └── evaluation/                   # shared hospital-grouped evaluation framework
├── tests/                            # unit and integration tests
└── reports/
    ├── final_report.md
    ├── final_report.docx
    ├── final_report.pdf
    ├── figures/                      # Part 1/2 figures
    ├── final_report_figures/         # report-scale figures
    ├── decision_tree_gini.md
    ├── ensemble_nested/              # Random Forest / AdaBoost artifacts
    ├── xgboost_full/                 # XGBoost artifacts
    ├── logistic_nested/              # Ridge / Lasso / Elastic Net artifacts
    ├── torch_mlp_full/               # three-seed MLP artifacts
    ├── issue19_comparison/           # MLP vs Part 3 leader comparison
    ├── interpretability/             # permutation importance and TreeSHAP
    ├── pca_kmeans/                   # PCA/K-means outputs and README
    └── part3_consolidation/          # consolidated comparison tables and report
```

## Reproducibility

The authoritative environment specification is
[`docs/environment.md`](docs/environment.md). Core dependencies are pinned in
`requirements.txt` (Python 3.13, scikit-learn 1.9.1).

1. **Install dependencies.**

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   Add `requirements-xgboost.txt` and/or `requirements-torch-cpu.txt` when
   running those experiments.

2. **Obtain the dataset.** Download `ed2022-stata.dta` from the official
   CDC/NCHS source in [`data/README.md`](data/README.md). The repository cannot
   reproduce the analysis without this file.

3. **Place the file.** Put it at the git-ignored location
   `data/local/ed2022-stata.dta`, or set `NHAMCS_DATA_PATH`, or pass an
   explicit path argument. No absolute path is hard-coded.

4. **Run the canonical notebook.** Execute
   `notebooks/nhamcs_ed_triage_ml_project.ipynb` top to bottom. Part 1 and the
   Part 2 evaluation require the raw dataset. Part 3 and Part 4 analysis
   sections load the committed artifacts under `reports/` and do not rerun the
   expensive model fits.

5. **Regenerate the report** (optional, requires Microsoft Word for PDF):

   ```bash
   python scripts/make_report.py
   ```

   This verifies all reported metrics against the committed artifacts, writes
   `reports/final_report.docx`, converts it to `reports/final_report.pdf` with
   Word, and derives `reports/final_report.md`.

6. **Rebuild the Part 3 consolidation** (no model fits):

   ```bash
   python scripts/part3_consolidation.py
   ```

**Already committed:** all tables, figures, metadata and the final report
under `reports/`, plus the executed notebook with saved outputs. A reviewer can
inspect all results without the raw dataset. Re-running the Part 1/Part 2
analysis does require the raw dataset.

## Branch and Git policy

- `dev` is the **default and authoritative submission branch**. All reviewed
  work is merged into `dev` through pull requests.
- `main` exists, but it is 73 commits behind `dev` and is **not** the latest
  implementation. Do not treat `main` as the submission branch.
- Work is done on feature/docs branches and merged into `dev` through PRs.
- The raw dataset is excluded by `.gitignore` on every branch and is never
  committed.

### Merged PR milestones on `dev`

| PR | Contribution |
|---|---|
| #6 | Shared hospital-grouped evaluation framework |
| #8, #10 | Part 2 Decision Tree and Gaussian Naive Bayes experiments |
| #9 | Hand-worked Gini split calculation |
| #24, #25 | Supervised results integration and nested tuning harness |
| #26 | Environment standardisation |
| #29, #30, #31 | Random Forest/AdaBoost, XGBoost, and regularised logistic experiments |
| #33, #34 | XGBoost acceptance coverage and Part 3 consolidation |
| #35 | Canonical evolving project notebook |
| #36, #38 | Part 4 interpretability/responsible-use and corrected complete-case PCA/K-means |
| #39, #40 | CPU PyTorch MLP and corrected MLP evaluation protocol |
| #42 | MLP vs Part 3 leader comparison (Issue #19) |
| #43 | Final Parts 1–4 notebook integration and Part 5 report |
| #44 | Project status update and extended AI disclosure |
| #45 | Part 4 comparison cell fix and clean notebook execution |
| #46 | Report layout remediation: legible figures and native Word tables |

## Academic integrity and AI use

The notebook contains an AI Use Disclosure that describes assistance with code
review, debugging, methodological discussion, documentation refinement,
reproducibility checks, and section drafting/assembly. The team reviewed and
validated all work and is responsible for its conclusions. The final report
contains a matching disclosure in Section 9.

## Viva and presentation status

- Viva preparation documents are in [`docs/viva/`](docs/viva/).
- The 10–12 minute presentation slide deck and timed rehearsal are **pending**.
- Issue #22 tracks presentation and viva readiness and remains open until the
  deck and rehearsal record exist.
