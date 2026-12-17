# Demonstration Checklist — NHAMCS-TriageML

Use this checklist before the viva demonstration. A checked box means the item
was actually verified for that session. This file is a checklist; it does not
claim that a rehearsal has happened.

## 1. Repository access

- [ ] GitHub repository opens:
      <https://github.com/harisrana-dev/NHAMCS-TriageML>.
- [ ] The default branch is `dev`.
- [ ] `README.md` renders correctly and links work.
- [ ] A fresh clone contains the notebook, docs, scripts, tests and committed
      report artifacts.
- [ ] No raw `ed2022-stata.dta` file is tracked in Git.
- [ ] No `.env`, credentials, tokens or local absolute paths are present.

## 2. Environment and dependencies

- [ ] Python 3.13 is available.
- [ ] `python -m pip install -r requirements.txt` completes.
- [ ] Optional packages are installed only if demonstrating them:
      `requirements-xgboost.txt`, `requirements-torch-cpu.txt`.
- [ ] `python -m pip check` reports no broken requirements.
- [ ] Confirm the README commands work from the repository root.

## 3. Dataset path

- [ ] Raw dataset is obtained separately from the official CDC/NCHS source.
- [ ] File size is 37,720,094 bytes.
- [ ] SHA-256 matches
      `0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2`.
- [ ] File is placed at `data/local/ed2022-stata.dta` or `NHAMCS_DATA_PATH` is
      set.
- [ ] `dataset.verify_dataset()` passes.

## 4. Notebook demonstration

- [ ] `notebooks/nhamcs_ed_triage_ml_project.ipynb` opens in Jupyter.
- [ ] Notebook JSON is valid and saved outputs are present.
- [ ] Part 1 cells can be shown (target, cohort, leakage checks, pipeline).
- [ ] Part 2 result cells show the baseline comparison.
- [ ] Part 3 consolidation cells load committed artifacts without refitting.
- [ ] Part 4 cells show MLP results, PCA/K-means, interpretability and
      responsible-use discussion.
- [ ] AI Use Disclosure cell is visible.
- [ ] If the dataset is unavailable, explain that Parts 1–2 execution needs it,
      while Part 3/4 artifact cells can be shown from committed outputs.

## 5. Final report

- [ ] `reports/final_report.pdf` opens and has 14 pages
      (1 title, 12 body, 1 references).
- [ ] `reports/final_report.docx` opens in Word.
- [ ] `reports/final_report.md` matches the DOCX/PDF content.
- [ ] Title page, abstract, sections 1–10 and references render in order.
- [ ] Five tables are native Word tables, with no empty cells.
- [ ] All figures render legibly.
- [ ] AI Use Disclosure appears in Section 9.
- [ ] Provenance shows branch `dev` and notebook commit
      `722338ddb8b9fbc246245c5f1dd6c0ec368342db`.

## 6. Key result cells and artifacts

- [ ] `reports/part3_consolidation/model_comparison.csv` shows Elastic Net
      0.348945 ± 0.018491 and pooled 0.349476.
- [ ] `reports/torch_mlp_full/summary.csv` shows the three seed results.
- [ ] `reports/pca_kmeans/kmeans_k_selection.csv` shows k = 2 silhouette
      0.364289.
- [ ] `reports/pca_kmeans/kmeans_complete_case_sensitivity.csv` shows complete-
      case k = 4 silhouette 0.180977 and ARI −0.018703.
- [ ] `reports/interpretability/permutation_importance_summary.csv` shows RFV13D
      leading.

## 7. Security and hygiene

- [ ] `git status` is clean before the demonstration.
- [ ] Raw dataset and local environment folders are ignored by `.gitignore`.
- [ ] No secrets or credentials are displayed on screen.
- [ ] Temporary files are not committed.

## 8. Team roles and delivery

- [ ] Each member knows which sections they will explain.
- [ ] Each member can explain hospital-grouped validation, leakage decisions,
      macro-F1, Elastic Net vs MLP, and PCA/K-means limitations without reading
      slides.
- [ ] Presentation fits the 10–12 minute limit (timed dry run).
- [ ] Slide deck and dry-run record exist before claiming presentation
      completion. Until then issue #22 stays open.

**Rehearsal status: not yet recorded.** Do not mark the rehearsal checkbox done
until a timed dry run has actually happened.
