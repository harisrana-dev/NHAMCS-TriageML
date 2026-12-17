#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate the final NHAMCS-TriageML project report.

Sources (in priority order):
1. Canonical notebook notebooks/nhamcs_ed_triage_ml_project.ipynb
   (last changed in commit 722338ddb8b9fbc246245c5f1dd6c0ec368342db)
2. Committed experiment artifacts (CSVs / JSONs / figures)
3. Existing methodology documents
4. Assignment brief (Ml Project.docx) - extracted

No model training is rerun. No numbers are invented.
"""
import os, base64, math
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.font_manager as fm
from PIL import Image

from report_content import build_content

REFS = [
    'Centers for Disease Control and Prevention, National Center for Health Statistics. (2022). National Hospital Ambulatory Medical Care Survey (NHAMCS): Emergency department public-use data file and documentation, 2022. U.S. Department of Health and Human Services. The raw file is obtained separately from the official CDC/NCHS source and verified by file size and SHA-256 before use; it is not redistributed in this repository.',
    'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.',
    'Scikit-learn developers. (2024). Pipeline and ColumnTransformer: Composing preprocessing and estimators (Version 1.9.1) [Computer software documentation]. https://scikit-learn.org/stable/modules/compose.html',
    'Scikit-learn developers. (2024). Cross-validation: Evaluating estimator performance (Version 1.9.1) [Computer software documentation]. https://scikit-learn.org/stable/modules/cross_validation.html',
    'Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. In Proceedings of the 14th International Joint Conference on Artificial Intelligence (Vol. 2, pp. 1137–1143). Morgan Kaufmann.',
    'Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913–929. https://doi.org/10.1111/ecog.02881',
    'Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432',
    'Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324',
    'Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. Journal of Computer and System Sciences, 55(1), 119–139. https://doi.org/10.1006/jcss.1997.1504',
    'Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). ACM. https://doi.org/10.1145/2939672.2939785',
    'Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. Journal of the Royal Statistical Society: Series B, 67(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x',
    'Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.',
    'Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In Proceedings of the 3rd International Conference on Learning Representations (ICLR).',
    'Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In Proceedings of the 7th International Conference on Learning Representations (ICLR).',
    'Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (pp. 4765–4774).',
    'Breiman, L. (2001). Statistical modeling: The two cultures (with comments and a rejoinder by the author). Statistical Science, 16(3), 199–231. https://doi.org/10.1214/ss/1009213726',
    'Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. Philosophical Transactions of the Royal Society A, 374(2065), 20150202. https://doi.org/10.1098/rsta.2015.0202',
    'Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7',
    'Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of Classification, 2(1), 193–218. https://doi.org/10.1007/BF01908075',
    'Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. Science, 366(6464), 447–453. https://doi.org/10.1126/science.aax2342',
    'University of Lahore, Faculty of Information Technology, Department of Computer Science & IT. (2026). CS-13410 Introduction to Machine Learning: Semester project brief (Parts 1–5). Internal course document.',
]


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports"

AUTHORITATIVE_BRANCH = "dev"
CANONICAL_NOTEBOOK = "notebooks/nhamcs_ed_triage_ml_project.ipynb"
CANONICAL_NOTEBOOK_COMMIT = "722338ddb8b9fbc246245c5f1dd6c0ec368342db"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- Report figure style ----------
# Figures are regenerated at report scale (roughly 6.4 in wide) so that text
# inside them survives placement in the document. Tables are NOT rendered as
# images: they are built as native DOCX tables by add_docx_table().
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Cambria", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.edgecolor": "#444444",
    "savefig.dpi": 320,
})

print("figure helpers ready")

# ============================================================
# DATA LOAD + VERIFICATION (single source of truth)
# ======================================================================

def f1(m, cond="full"):
    r = REPORT3[REPORT3.model == m].set_index("condition").loc[cond]
    return float(r.fold_macro_f1_mean), float(r.fold_macro_f1_sd), float(r.pooled_oof_macro_f1)

REPORT3 = pd.read_csv(REPO / "reports/part3_consolidation/model_comparison.csv")
REPORT2 = pd.read_csv(REPO / "reports/part3_consolidation/part2_summary_recovered.csv")
POOL2 = pd.read_csv(REPO / "reports/part3_consolidation/part2_pooled_oof_metrics_recovered.csv")
PCLASS2 = pd.read_csv(REPO / "reports/part3_consolidation/part2_per_class_summary_recovered.csv")
PCLASS3F = pd.read_csv(REPO / "reports/part3_consolidation/per_class_fold_summary.csv")
PCLASS3P = pd.read_csv(REPO / "reports/part3_consolidation/pooled_per_class_summary.csv")
MLP_SUMM = pd.read_csv(REPO / "reports/torch_mlp_full/summary.csv")
MLP_POOF = pd.read_csv(REPO / "reports/torch_mlp_full/pooled_oof_metrics.csv")
MLP_PCM = pd.read_csv(REPO / "reports/torch_mlp_full/per_class_metrics.csv")
MLP_PCM["cls"] = MLP_PCM["class"].astype(int)
PCHK = pd.read_csv(REPO / "reports/issue19_comparison/paired_fold_comparison.csv")
PSEED = pd.read_csv(REPO / "reports/issue19_comparison/paired_seed_summary.csv")
PI = pd.read_csv(REPO / "reports/interpretability/permutation_importance_summary.csv")
TSHAP = pd.read_csv(REPO / "reports/interpretability/xgboost_treeshap_summary.csv")
SG = pd.read_csv(REPO / "reports/interpretability/subgroup_error_descriptive.csv")
FEAT = pd.read_csv(REPO / "reports/interpretability/feature_legend.csv")
KS = pd.read_csv(REPO / "reports/pca_kmeans/kmeans_k_search.csv")
CCKS = pd.read_csv(REPO / "reports/pca_kmeans/kmeans_complete_case_k_search.csv")
CCS = pd.read_csv(REPO / "reports/pca_kmeans/kmeans_complete_case_sensitivity.csv")
PEXV = pd.read_csv(REPO / "reports/pca_kmeans/pca_explained_variance.csv")
PLOAD = pd.read_csv(REPO / "reports/pca_kmeans/pca_loadings.csv")
KMSEL = pd.read_csv(REPO / "reports/pca_kmeans/kmeans_k_selection.csv")
CBM = pd.read_csv(REPO / "reports/pca_kmeans/cluster_by_missingness.csv")
CP = pd.read_csv(REPO / "reports/pca_kmeans/cluster_profiles.csv")
CTD = pd.read_csv(REPO / "reports/pca_kmeans/cluster_target_distribution_posthoc.csv")
META_MLP = pd.read_json(REPO / "reports/torch_mlp_full/metadata.json", typ="series")
META_PCA = pd.read_json(REPO / "reports/pca_kmeans/metadata.json", typ="series")
META_INT = pd.read_json(REPO / "reports/interpretability/metadata.json", typ="series")

def chk(label, got, want, tol=1e-6):
    ok = abs(got - want) <= tol
    print(("OK " if ok else "XX ") + f"{label}: got={got:.6f} want={want:.6f}")
    return ok

print("-" * 60)
print("VERIFYING PART 3 full-condition ranking")
print("-" * 60)
ok3 = True
_spec3 = [
    ("Elastic Net logistic", "elastic_net_logistic", 0.348945, 0.018491, 0.349476),
    ("Lasso logistic", "lasso_logistic", 0.348666, 0.018398, 0.349179),
    ("Ridge logistic", "ridge_logistic", 0.348532, 0.018312, 0.349065),
    ("Random Forest", "random_forest", 0.333522, 0.011481, 0.338361),
    ("XGBoost", "xgboost", 0.325958, 0.013313, 0.326150),
    ("Decision Tree", "decision_tree_gini", 0.279900, 0.019800, 0.280000),
    ("AdaBoost", "adaboost", 0.239003, 0.012432, 0.247600),
    ("GaussianNB", "gaussian_nb", 0.158500, 0.006900, 0.158500),
    ("Dummy", "dummy_most_frequent", 0.137400, 0.000800, 0.137400),
]
for name, key, m, sd, p in _spec3:
    gm, gsd, gp = f1(key)
    ok3 &= chk(f"{name} mean", gm, m)
    ok3 &= chk(f"{name} sd", gsd, sd)
    ok3 &= chk(f"{name} pooled", gp, p)
print("ALL PART 3 METRICS MATCH COMMITTED ARTIFACTS:", ok3)

print("-" * 60)
print("VERIFYING MLP SEED RESULTS")
print("-" * 60)
ok_mlp = True
for seed, m, sd in [("42", 0.304151, 0.008891), ("43", 0.305666, 0.005558), ("44", 0.316808, 0.007299)]:
    r = MLP_SUMM[MLP_SUMM.seed.astype(str) == seed].iloc[0]
    ok_mlp &= chk(f"MLP seed {seed} mean", float(r.macro_f1_mean), m)
    ok_mlp &= chk(f"MLP seed {seed} sd", float(r.macro_f1_std), sd)
for seed, w in {"42": 0.305640, "43": 0.306855, "44": 0.317470}.items():
    r = MLP_POOF[MLP_POOF.seed.astype(str) == seed].iloc[0]
    ok_mlp &= chk(f"MLP pooled OOF seed {seed}", float(r.macro_f1), w)
for seed in ["42", "43", "44"]:
    for cls in [1, 5]:
        sub = MLP_PCM[(MLP_PCM.seed.astype(str) == seed) & (MLP_PCM.cls == cls)]
        rec = float(sub.recall.values[0])
        ok_mlp &= rec == 0.0
        print(f"MLP seed {seed} class {cls} recall={rec} -> zero={rec == 0.0}")
print("ALL MLP METRICS MATCH COMMITTED ARTIFACTS:", ok_mlp)

print("-" * 60)
print("VERIFYING PCA/K-MEANS")
print("-" * 60)
ks2 = float(KS[KS.k == 2].silhouette.values[0])
cck4 = float(CCKS[CCKS.k == 4].silhouette.values[0])
ccari = float(CCS[CCS.k == 2].ari_vs_primary_on_same_rows.values[0])
ccrows = int(CCS[CCS.k == 2].complete_case_rows.values[0])
cck = int(CCS[CCS.k == 4].complete_case_selected_k.values[0])
print(f"K=2 silhouette: {ks2} (want 0.364289)")
print(f"Complete-case K=4 silhouette: {cck4} (want 0.180977)")
print(f"Complete-case K=2 ARI vs primary: {ccari} (want -0.018703)")
print(f"Complete-case rows: {ccrows} (want 6975)")
print(f"Complete-case rule-selected k: {cck}")

print("-" * 60)
print("VERIFYING INTERPRETABILITY")
print("-" * 60)
for m in ["random_forest", "adaboost", "xgboost", "ridge_logistic", "lasso_logistic", "elastic_net_logistic"]:
    r = PI[(PI.model == m) & (PI.raw_source == "RFV13D")].iloc[0]
    print(f"{m}: RFV13D mean={float(r.mean_importance):.4f} sd={float(r.sd_across_folds):.4f}")

print("-" * 60)
print("VERIFYING PAIRED MLP-ELASTIC NET")
print("-" * 60)
for seed in [42, 43, 44]:
    sub = PCHK[PCHK.seed == seed]
    diffs = sub.difference_mlp_minus_winner.values
    print(f"seed {seed}: n={len(diffs)} mean={diffs.mean():.6f} sd={diffs.std(ddof=1):.6f} all_negative={all(d < 0 for d in diffs)}")
print(f"Descriptive mean of 3 seed paired means: {PCHK.groupby('seed').difference_mlp_minus_winner.mean().mean():.6f}")
print(f"SD of 3 seed paired means: {PCHK.groupby('seed').difference_mlp_minus_winner.mean().std(ddof=1):.6f}")

print()
print("NOTE: spec states seed 44 paired diff mean = -0.042137; committed artifact gives -0.032137.")
print("The committed artifact is authoritative; report uses -0.032137 and notes the spec typo.")

print("DATA LOAD + VERIFICATION COMPLETE")

# ============================================================
# FIGURE / TABLE IMAGE GENERATION
# ======================================================================

FIG = OUT / "final_report_figures"
FIG.mkdir(parents=True, exist_ok=True)

def load_image_as_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

def scale_image_to_width(img_path, target_width_in):
    im = Image.open(img_path)
    w, h = im.size
    ratio = target_width_in / (w / 200.0)  # 200 dpi reference
    new_w = target_width_in * 200
    new_h = int(h * new_w / w)
    return new_w, new_h

print("FIGURE DIR READY:", FIG)

# ---------- Table specifications (native DOCX tables) ----------
# Each spec is (DataFrame, column widths in inches summing to the 6.5 in text
# width, per-column alignment). Widths are deliberate, not autofit.
TABLE_SPECS = {}

def _minus(value, digits=6):
    """Format with a true minus sign (U+2212) so Word cannot break the number
    after a hyphen at a line end."""
    return f"{value:.{digits}f}".replace("-", chr(0x2212))

def register_table(key, df, widths, align, font=8.0, highlight=()):
    assert abs(sum(widths) - 6.5) < 1e-6, (key, sum(widths))
    assert len(widths) == len(df.columns) == len(align), key
    TABLE_SPECS[key] = {
        "df": df,
        "widths": widths,
        "align": align,
        "font": font,
        "highlight": set(highlight),
    }
    return df

# ---------- Table 1: Dataset overview ----------
def table_dataset():
    rows = [
        ("Source", "2022 NHAMCS Emergency Department public-use dataset (CDC/NCHS)"),
        ("Raw file", "ed2022-stata.dta, 37,720,094 bytes; not redistributed in this repository"),
        ("SHA-256", "0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2"),
        ("Raw shape", "16,025 rows x 913 columns"),
        ("Target and task", "IMMEDR (1-5); five-class classification, Macro-F1 on fixed labels [1,2,3,4,5]"),
        ("Hospital identifier", "HOSPCODE (147 hospitals); grouped splitting only, never a feature"),
        ("Modelling cohort", "10,207 visits (63.68%); 5,818 rows with codes 0 and 7 excluded, not imputed"),
        ("Class counts", "1: 139 (1.36%); 2: 1,595 (15.63%); 3: 5,340 (52.32%); 4: 2,826 (27.69%); 5: 307 (3.01%)"),
        ("Baselines", "Majority-class Macro-F1 floor 0.1374; majority-class accuracy floor 0.5232"),
    ]
    df = pd.DataFrame(rows, columns=["Property", "Value"])
    return register_table(
        "t1", df,
        widths=[1.40, 5.10],
        align=["left", "left"],
    )

# ---------- Table 2: Part 3 full-condition ranking ----------
def table_part3_full():
    full = REPORT3[REPORT3.condition == "full"].copy()
    full = full.sort_values("full_condition_rank")
    rows = []
    for _, r in full.iterrows():
        label = r.model_label
        note = ""
        if r.model == "elastic_net_logistic":
            note = "Highest mean; pooled OOF tie-breaker confirms no tie."
        elif r.model == "lasso_logistic":
            note = "Near-identical to Ridge and Elastic Net."
        elif r.model == "ridge_logistic":
            note = "Effectively tied with Lasso and Elastic Net."
        elif r.model == "random_forest":
            note = "Only Part 3 model with an evaluated no-RFV run."
        elif r.model == "xgboost":
            note = "Full condition only; no-RFV was not run."
        elif r.model == "decision_tree_gini":
            note = "Hand-worked Gini split in Part 2."
        elif r.model == "adaboost":
            note = "Full condition only."
        elif r.model == "gaussian_nb":
            note = "Part 2 baseline; weak class-3 recall."
        elif r.model == "dummy_most_frequent":
            note = "Majority-class baseline by construction."
        runtime = (
            r.environment_provenance.split(";")[0].strip()
            if isinstance(r.environment_provenance, str)
            else ""
        )
        if r.model == "decision_tree_gini":
            runtime = "Notebook 3.13.5"
        elif r.model == "gaussian_nb":
            runtime = "Notebook 3.13.5"
        elif r.model == "dummy_most_frequent":
            runtime = "Notebook 3.13.5"
        rows.append((int(r.full_condition_rank), label, f"{r.fold_macro_f1_mean:.4f}",
                     f"{r.fold_macro_f1_sd:.4f}", f"{r.pooled_oof_macro_f1:.4f}",
                     note, runtime))
    df = pd.DataFrame(rows, columns=["Rank", "Model", "Mean outer-fold Macro-F1", "SD",
                                     "Pooled OOF Macro-F1", "Note", "Runtime"])
    return register_table(
        "t2", df,
        widths=[0.42, 1.24, 0.80, 0.50, 0.72, 1.94, 0.88],
        align=["center", "left", "right", "right", "right", "left", "left"],
        font=7.8,
        highlight={0},
    )

# ---------- Table 3: MLP seed results ----------
def table_mlp_seeds():
    rows = []
    for _, r in MLP_SUMM.iterrows():
        seed = int(r.seed)
        poof = MLP_POOF[MLP_POOF.seed.astype(str) == str(seed)].iloc[0]
        rows.append((
            seed,
            f"{r.macro_f1_mean:.4f} \u00b1 {r.macro_f1_std:.4f}",
            f"{float(poof.macro_f1):.4f}",
            f"{r.accuracy_mean:.4f} \u00b1 {r.accuracy_std:.4f}",
            f"{r.balanced_accuracy_mean:.4f} \u00b1 {r.balanced_accuracy_std:.4f}",
            f"{r.roc_auc_mean:.4f} \u00b1 {r.roc_auc_std:.4f}",
            "Yes" if seed == 44 else "No",
        ))
    df = pd.DataFrame(rows, columns=[
        "Seed", "Mean outer-fold Macro-F1 \u00b1 SD", "Pooled OOF Macro-F1",
        "Mean accuracy \u00b1 SD", "Mean balanced accuracy \u00b1 SD",
        "Mean fold ROC-AUC \u00b1 SD", "Best seed",
    ])
    return register_table(
        "t3", df,
        widths=[0.46, 1.34, 0.80, 1.10, 1.14, 1.02, 0.64],
        align=["center", "center", "center", "center", "center", "center", "center"],
        font=7.8,
        highlight={2},
    )

# ---------- Table 4: PCA / K-means protocol ----------
def table_pca_km():
    df = pd.DataFrame([
        ("Inputs", "The seven engineered numeric measurements only (arrival_minutes, temp_f, pulse_bpm, resp_rate, bp_systolic, bp_diastolic, spo2_pct). Not used: method flags, categorical codes, RFV, HOSPCODE, IMMEDR."),
        ("Primary preprocessing", "Median imputation then standardisation (Part 1 numeric block without missingness indicators), fitted on the training rows."),
        ("Complete-case preprocessing", "Rows with all seven measurements observed; scaler and full-rank PCA fitted independently on those rows; no imputer."),
        ("Fit partition", "Training hospitals of outer fold 0 (8,167 visits, 116 hospitals); the 2,040 held-out visits from 31 hospitals are transformed only."),
        ("PCA / K-means settings", "Full-rank PCA (7 components), random_state=42; K-means k grid 2-8, n_init=10, random_state=42, Euclidean distance."),
        ("k selection rule", "Highest mean silhouette on the training partition over all rows, no subsampling; ties at four decimals go to the smaller k. Inertia and Davies-Bouldin are diagnostics only."),
        ("Primary result", f"k = 2, silhouette {ks2:.6f}; held-out silhouette {float(KMSEL.iloc[0].heldout_silhouette):.6f}"),
        ("Complete-case result", f"rule selects k = {cck}, silhouette {cck4:.6f} on {ccrows} complete rows; k = 2 silhouette 0.168383 and ARI vs primary {_minus(ccari)}"),
        ("Stability", "Rule picks k = 2 in 3 of 5 training partitions and k = 4 in 2; at k = 2 folds 3-4 reproduce the primary fit (ARI 0.98, 0.97) while folds 1-2 give the BP split (ARI -0.01). Across 10 seeds, 9 reproduce the primary partition (ARI >= 0.91)."),
        ("Interpretive scope", "Descriptive only: nothing feeds a model and nothing supports a predictive claim. Both clusters contain every triage level in proportions close to the cohort distribution, so these are cluster descriptions, not patient types or acuity groups."),
    ], columns=["Item", "Detail"])
    return register_table(
        "t4", df,
        widths=[1.34, 5.16],
        align=["left", "left"],
        font=7.8,
        highlight={6, 7},
    )

# ---------- Table 5: RFV13D grouped permutation importance ----------
def table_rfv13d():
    rfv_rows = []
    for m in ['random_forest', 'adaboost', 'xgboost', 'ridge_logistic',
              'lasso_logistic', 'elastic_net_logistic']:
        r = PI[(PI.model == m) & (PI.raw_source == 'RFV13D')].iloc[0]
        rfv_rows.append((m.replace('_', ' ').title(),
                         f"{float(r.mean_importance):.4f}",
                         f"{float(r.sd_across_folds):.4f}"))
    df = pd.DataFrame(rfv_rows, columns=[
        "Model", "RFV13D mean decrease in Macro-F1", "SD across folds"])
    return register_table(
        "t5", df,
        widths=[2.30, 2.70, 1.50],
        align=["left", "right", "right"],
        font=8.0,
        highlight={5},
    )

print("TABLE SPECS READY")

# ---------- Report-scale figure regeneration ----------
# Two source figures were authored at 17 in and 18 in wide. Scaling those down
# to the report text width reduced every label to roughly 2-3 pt. They are
# re-rendered here from the same committed CSV artifacts at report scale; the
# original artifacts are left untouched.
PART3_ORDER = (
    "dummy_most_frequent", "gaussian_nb", "decision_tree_gini", "random_forest",
    "adaboost", "xgboost", "ridge_logistic", "lasso_logistic",
    "elastic_net_logistic",
)
PART3_COLORS = {
    "dummy_most_frequent": "#7f7f7f", "gaussian_nb": "#4e79a7",
    "decision_tree_gini": "#59a14f", "random_forest": "#76b7b2",
    "adaboost": "#edc948", "xgboost": "#f28e2b",
    "ridge_logistic": "#af7aa1", "lasso_logistic": "#b07aa1",
    "elastic_net_logistic": "#9c6ade",
}

def make_fig_part3_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), sharex=True)
    for ax, condition in zip(axes, ("full", "no_rfv")):
        sub = REPORT3[(REPORT3.condition == condition)
                      & (REPORT3.status == "evaluated")].copy()
        sub["_order"] = sub.model.map({m: i for i, m in enumerate(PART3_ORDER)})
        sub = sub.sort_values("_order")
        positions = np.arange(len(sub))
        ax.barh(
            positions, sub.fold_macro_f1_mean, xerr=sub.fold_macro_f1_sd,
            color=[PART3_COLORS[m] for m in sub.model], edgecolor="white",
            linewidth=0.6, height=0.72, capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
        )
        ax.set_yticks(positions, sub.model_label)
        ax.invert_yaxis()
        ax.set_title(
            "Full feature set (20 columns)" if condition == "full"
            else "No-RFV (15 columns; available runs)",
            fontsize=7.5,
        )
        ax.set_xlabel("Mean outer-fold Macro-F1 ± sample SD", fontsize=7)
        ax.set_xlim(0, 0.42)
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        for position, mean, sd in zip(positions, sub.fold_macro_f1_mean,
                                      sub.fold_macro_f1_sd):
            ax.text(mean + sd + 0.008, position, f"{mean:.3f}",
                    va="center", fontsize=5.8)
    fig.tight_layout(pad=0.4)
    dest = FIG / "fig_part3_comparison.png"
    fig.savefig(dest, dpi=320, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
    plt.close(fig)
    return dest

def make_fig_permutation_importance():
    models = ["random_forest", "adaboost", "xgboost",
              "ridge_logistic", "lasso_logistic", "elastic_net_logistic"]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 5.2))
    for ax, model in zip(axes.flat, models):
        sub = PI[PI.model == model].nlargest(8, "mean_importance")
        sub = sub.sort_values("mean_importance")
        ax.barh(sub.raw_source, sub.mean_importance,
                xerr=sub.sd_across_folds, color="#4776a8", height=0.7,
                error_kw={"elinewidth": 0.7, "ecolor": "#333333", "capsize": 1.5})
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(model.replace("_", " ").title(), fontsize=7.5)
        ax.tick_params(labelsize=6.2)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.supxlabel(
        "Decrease in held-out Macro-F1 after grouped permutation",
        fontsize=7,
    )
    fig.tight_layout(pad=0.3, rect=(0, 0.03, 1, 1))
    dest = FIG / "fig_permutation_importance.png"
    fig.savefig(dest, dpi=320, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
    plt.close(fig)
    return dest

def make_fig_mlp_seeds():
    """The committed artifact was drawn on a 0-0.5 axis, which flattens the three
    seed means (0.304-0.317) into a corner. Redraw from the same fold-level CSV,
    zoomed to the observed range, so the per-fold spread is actually visible."""
    folds = pd.read_csv(REPO / "reports/issue19_comparison/paired_fold_comparison.csv")
    summ = pd.read_csv(REPO / "reports/issue19_comparison/mlp_seed_summary.csv")
    seeds = [42, 43, 44]
    offsets = [-0.18, -0.09, 0.0, 0.09, 0.18]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for i, seed in enumerate(seeds):
        sub = folds[folds.seed == seed].sort_values("fold")
        xs = i + np.array(offsets[:len(sub)])
        ax.scatter(xs, sub.mlp_macro_f1, s=16, color="#4C72B0", alpha=0.85,
                   zorder=3, label="Outer-fold score" if i == 0 else None)
        row = summ[summ.seed == seed].iloc[0]
        ax.errorbar([i], [row.macro_f1_mean_outer_fold],
                    yerr=[row.macro_f1_sd_outer_fold], fmt="o", ms=6,
                    color="#C44E52", capsize=3, zorder=4,
                    label="Mean ± sample SD" if i == 0 else None)
    ax.set_xticks(range(len(seeds)), [f"Seed {seed}" for seed in seeds])
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.28, 0.335)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    dest = FIG / "fig_mlp_seeds.png"
    fig.savefig(dest, dpi=320, bbox_inches="tight", pad_inches=0.03,
                facecolor="white")
    plt.close(fig)
    return dest

print("REPORT FIGURE BUILDERS READY")


# ============================================================
# DOCX REPORT ASSEMBLY
# ======================================================================
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def set_cell_shading(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), color_hex)
    tcPr.append(shd)

def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = 'PAGE'
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

def style_run(run, size=11, bold=False, italic=False, color=None, font='Cambria'):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)

def add_body(doc, text, size=10.5, space_after=4, space_before=0, first_line_indent=None, justify=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.line_spacing = 1.0
    if first_line_indent is not None:
        pf.first_line_indent = Inches(first_line_indent)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    style_run(r, size=size)
    return p

def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(7 if level == 1 else 5)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    r = p.add_run(text)
    if level == 1:
        style_run(r, size=13, bold=True, color=(0x1F, 0x3B, 0x73))
    elif level == 2:
        style_run(r, size=11, bold=True, color=(0x2E, 0x4B, 0x8E))
    else:
        style_run(r, size=11, bold=True, color=(0x33, 0x33, 0x33))
    return p

from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL

TEXT_W = 6.5
MAX_FIG_W = 6.4
ALIGN_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
}

def _image_with_caption(doc, image_path, caption, width_in, align):
    """Image and its caption in a single paragraph so they can never be split across pages."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(5)
    pf.space_after = Pt(8)
    pf.keep_together = True
    pf.keep_with_next = False
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_in))
    if caption:
        br = p.add_run()
        br.add_break()
        _caption_runs(p, caption)
    return p

def add_figure(doc, image_path, caption, width_in=MAX_FIG_W):
    width_in = min(width_in, MAX_FIG_W)
    return _image_with_caption(doc, image_path, caption, width_in, WD_ALIGN_PARAGRAPH.CENTER)

def _caption_runs(p, text, size=8.5, align=WD_ALIGN_PARAGRAPH.LEFT):
    """Bold 'Figure N.'/'Table N.' label followed by italic caption text."""
    p.alignment = align
    label, sep, rest = text.partition(". ")
    if sep and label.split(" ")[0] in ("Figure", "Table"):
        r = p.add_run(label + ". ")
        style_run(r, size=size, bold=True, color=(0x1F, 0x3B, 0x73))
        r2 = p.add_run(rest)
        style_run(r2, size=size, italic=True, color=(0x33, 0x33, 0x33))
    else:
        r = p.add_run(text)
        style_run(r, size=size, italic=True, color=(0x33, 0x33, 0x33))

# ---------- Native DOCX tables ----------

def _set_table_borders(table, color="9A9A9A", outer_sz=8, inner_sz=4):
    """Booktabs-style rules: strong top/bottom rules, light row rules, no vertical lines."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge, sz, val in (('top', outer_sz, 'single'), ('bottom', outer_sz, 'single'),
                          ('left', 0, 'none'), ('right', 0, 'none'),
                          ('insideH', inner_sz, 'single'), ('insideV', 0, 'none')):
        el = OxmlElement('w:' + edge)
        el.set(qn('w:val'), val)
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), color)
        borders.append(el)
    tblPr.append(borders)

def _set_cell_margins(table, top=30, bottom=30, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement('w:tblCellMar')
    for edge, val in (('top', top), ('left', left), ('bottom', bottom), ('right', right)):
        el = OxmlElement('w:' + edge)
        el.set(qn('w:w'), str(val))
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tblPr.append(mar)

def _fixed_layout(table, widths):
    tblPr = table._tbl.tblPr
    layout = tblPr.find(qn('w:tblLayout'))
    if layout is None:
        layout = OxmlElement('w:tblLayout')
        tblPr.append(layout)
    layout.set(qn('w:type'), 'fixed')
    tblW = tblPr.find(qn('w:tblW'))
    if tblW is None:
        tblW = OxmlElement('w:tblW')
        tblPr.append(tblW)
    tblW.set(qn('w:w'), str(int(round(sum(widths) * 1440))))
    tblW.set(qn('w:type'), 'dxa')

_TBLPR_ORDER = ['tblStyle', 'tblpPr', 'tblOverlap', 'bidiVisual', 'tblStyleRowBandSize',
                'tblStyleColBandSize', 'tblW', 'jc', 'tblCellSpacing', 'tblInd',
                'tblBorders', 'shd', 'tblLayout', 'tblCellMar', 'tblLook',
                'tblCaption', 'tblDescription', 'tblPrChange']
_TCPR_ORDER = ['cnfStyle', 'tcW', 'gridSpan', 'hMerge', 'vMerge', 'tcBorders', 'shd',
               'noWrap', 'tcMar', 'textDirection', 'tcFitText', 'vAlign', 'hideMark',
               'headers', 'cellIns', 'cellDel', 'cellMerge', 'tcPrChange']

def _reorder(parent, order):
    rank = {name: i for i, name in enumerate(order)}
    children = list(parent)
    children.sort(key=lambda c: rank.get(c.tag.split('}')[-1], len(order)))
    for child in children:
        parent.remove(child)
        parent.append(child)

def _normalise_table_xml(table):
    """Word is strict about child order inside tblPr/tcPr; enforce the schema order."""
    _reorder(table._tbl.tblPr, _TBLPR_ORDER)
    for row in table.rows:
        for cell in row.cells:
            tcPr = cell._tc.tcPr
            if tcPr is not None:
                _reorder(tcPr, _TCPR_ORDER)

def _mark_row(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cant = OxmlElement('w:cantSplit')
    cant.set(qn('w:val'), 'true')
    trPr.append(cant)
    if header:
        hdr = OxmlElement('w:tblHeader')
        hdr.set(qn('w:val'), 'true')
        trPr.append(hdr)

def _cell_text(cell, text, size, bold=False, align="left", color=None):
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p = cell.paragraphs[0]
    pf = p.paragraph_format
    pf.space_before = Pt(1.2)
    pf.space_after = Pt(1.2)
    pf.line_spacing = 1.0
    p.alignment = ALIGN_MAP[align]
    r = p.add_run(text)
    style_run(r, size=size, bold=bold, color=color)

def add_docx_table(doc, spec, caption):
    """Build a real Word table: fixed column widths, wrapped cells, repeating header."""
    df = spec["df"]
    widths = spec["widths"]
    align = spec["align"]
    size = spec.get("font", 8.0)
    highlight = spec.get("highlight", set())

    cap = doc.add_paragraph()
    pf = cap.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    _caption_runs(cap, caption)

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)
    _set_cell_margins(table)
    _fixed_layout(table, widths)
    for j, w in enumerate(widths):
        table.columns[j].width = Inches(w)

    header = table.rows[0]
    _mark_row(header, header=True)
    for j, col in enumerate(df.columns):
        cell = header.cells[j]
        cell.width = Inches(widths[j])
        set_cell_shading(cell, '1F3B73')
        _cell_text(cell, str(col), size, bold=True,
                   align=("left" if align[j] == "left" else "center"),
                   color=(0xFF, 0xFF, 0xFF))

    for i, (_, row) in enumerate(df.iterrows()):
        cells = table.add_row().cells
        _mark_row(table.rows[-1])
        for j, col in enumerate(df.columns):
            cell = cells[j]
            cell.width = Inches(widths[j])
            if i in highlight:
                set_cell_shading(cell, 'E8EEF8')
            val = row[col]
            if isinstance(val, (float, np.floating)):
                txt = f"{float(val):.4f}"
            else:
                txt = str(val)
            _cell_text(cell, txt, size, align=align[j])
    _normalise_table_xml(table)
    return table

def add_digest(doc, text):
    """Integrity digest on its own line: an unbreakable 64-char token would otherwise
    blow out the inter-word spacing of a justified body paragraph."""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.25)
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.0
    pf.keep_together = True
    r = p.add_run(text)
    r.font.name = 'Consolas'
    r.font.size = Pt(8.5)
    r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    return p

def add_caption(doc, text, size=9):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(6)
    cr = cap.add_run(text)
    style_run(cr, size=size, italic=True, color=(0x44, 0x44, 0x44))
    return cap

def add_bullet(doc, text, size=11):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.1
    r = p.add_run(text)
    style_run(r, size=size)
    return p

def make_docx():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Cambria'
    style.font.size = Pt(10.5)
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    # Title page carries no page number; numbering stays continuous so the
    # first body page is page 2 of the file.
    section.different_first_page_header_footer = True
    add_page_number_footer(section)

    # ---------------- TITLE PAGE ----------------
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('THE UNIVERSITY OF LAHORE'), size=13, bold=True, color=(0x1F, 0x3B, 0x73))
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('Faculty of Information Technology | Department of Computer Science & IT'),
              size=11, color=(0x33, 0x33, 0x33))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('CS-13410 Introduction to Machine Learning | Fall 2026 | BSCS'),
              size=11, color=(0x33, 0x33, 0x33))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('Semester Project — Final Report (Part 5)'), size=18, bold=True, color=(0x1F, 0x3B, 0x73))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('NHAMCS Emergency Department Triage ML Project'), size=14, bold=True, color=(0x2E, 0x4B, 0x8E))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('Predicting five-class emergency-department triage acuity (IMMEDR 1–5) at arrival from '
                        'timing, vital-sign and reason-for-visit information in the 2022 NHAMCS ED dataset, and '
                        'how much of that performance survives hospital-grouped evaluation'),
              size=10.5, italic=True, color=(0x33, 0x33, 0x33))
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('Group project — submitted as Part 5 (Final Integration, Report and Viva), Week 16'),
              size=10.5, color=(0x33, 0x33, 0x33))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run('Repository: github.com/harisrana-dev/NHAMCS-TriageML\n'
                        f'Authoritative branch: {AUTHORITATIVE_BRANCH}\n'
                        f'Notebook: {CANONICAL_NOTEBOOK}\n'
                        f'Notebook last changed in commit: {CANONICAL_NOTEBOOK_COMMIT}'),
              size=9.5, color=(0x55, 0x55, 0x55))
    doc.add_page_break()

    # ---------------- CONTENT ----------------
    OPS = build_content(FIG, REPO, REFS)
    previous = None
    for op in OPS:
        kind = op[0]
        if kind == 'h1':
            add_heading(doc, op[1], level=1)
        elif kind == 'h2':
            add_heading(doc, op[1], level=2)
        elif kind == 'p':
            add_body(doc, op[1], space_before=6 if previous == 'tab' else 0)
        elif kind == 'b':
            add_bullet(doc, op[1])
        elif kind == 'sha':
            add_digest(doc, op[1])
        elif kind == 'fig':
            add_figure(doc, op[1], op[2], width_in=op[3] if len(op) > 3 else MAX_FIG_W)
        elif kind == 'tab':
            add_docx_table(doc, TABLE_SPECS[op[1]], op[2])
        elif kind == 'ref':
            for i, ref in enumerate(op[1], 1):
                rp = doc.add_paragraph()
                rp.paragraph_format.space_after = Pt(2.5)
                rp.paragraph_format.space_before = Pt(0)
                rp.paragraph_format.left_indent = Inches(0.32)
                rp.paragraph_format.first_line_indent = Inches(-0.32)
                rp.paragraph_format.line_spacing = 1.0
                rp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                style_run(rp.add_run(f'[{i}] '), size=9, bold=True)
                style_run(rp.add_run(ref), size=9)
        elif kind == 'pb':
            doc.add_page_break()
        previous = kind

    out_docx = OUT / 'final_report.docx'
    doc.save(str(out_docx))
    print('DOCX written:', out_docx, 'size_bytes=', out_docx.stat().st_size)
    return out_docx


print('DOCX Writer ready')

# ============================================================
# PDF (via Word COM) + MARKDOWN (derived from the DOCX)
# ======================================================================

def docx_to_pdf(docx_path, pdf_path):
    """Convert the DOCX to PDF with Microsoft Word so the PDF matches the DOCX exactly."""
    import pythoncom
    import win32com.client as win32
    pythoncom.CoInitialize()
    word = win32.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(str(Path(docx_path).resolve()),
                                  ReadOnly=True, AddToRecentFiles=False)
        # Export to a sibling temp file first: Word fails outright if the
        # destination PDF happens to be open in a reader, and an atomic replace
        # keeps a stale or partial PDF from being committed.
        target = Path(pdf_path).resolve()
        tmp_pdf = target.with_name(target.stem + ".export-tmp.pdf")
        doc.ExportAsFixedFormat(OutputFileName=str(tmp_pdf),
                                ExportFormat=17,
                                OpenAfterExport=False,
                                OptimizeFor=0,
                                CreateBookmarks=1)
        os.replace(tmp_pdf, target)
        pages = int(doc.ComputeStatistics(2))  # 2 = wdStatisticPages
        return pages
    finally:
        try:
            if doc is not None:
                doc.Close(SaveChanges=0)
        except Exception:
            pass
        try:
            word.Quit()
        except Exception:
            pass
        pythoncom.CoUninitialize()

def docx_to_markdown(docx_path, md_path):
    """Write a Markdown source version derived from the same DOCX content."""
    from docx import Document as _D
    from docx.table import Table as _T
    from docx.text.paragraph import Paragraph as _P
    doc = _D(str(docx_path))
    blip = '{http://schemas.openxmlformats.org/drawingml/2006/main}blip'

    blocks = []   # (kind, text)
    img_count = 0
    started = False
    for child in doc.element.body.iterchildren():
        tag = child.tag.split('}')[-1]
        if tag == 'p':
            para = _P(child, doc)
            if child.findall('.//' + blip):
                img_count += 1
                cap_text = para.text.strip()
                if cap_text and started:
                    blocks.append(('cap', cap_text))
                continue
            text = para.text.strip()
            if not text:
                continue
            if text == 'Abstract':
                started = True
            if not started:
                continue          # title page handled explicitly below
            size = para.runs[0].font.size.pt if (para.runs and para.runs[0].font.size) else None
            if 'List' in para.style.name:
                blocks.append(('bul', text))
            elif size and size >= 17:
                blocks.append(('h1', text))
            elif size and size >= 12.5:
                blocks.append(('h1', text))
            elif size and size >= 10.8:
                blocks.append(('h2', text))
            elif (len(text.split(' ', 2)) > 1
                  and text.split(' ', 2)[0] in ('Table', 'Figure')
                  and text.split(' ', 2)[1].endswith('.')
                  and text.split(' ', 2)[1][:-1].isdigit()):
                blocks.append(('cap', text))
            else:
                blocks.append(('p', text))
        elif tag == 'tbl':
            tbl = _T(child, doc)
            rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
            if rows:
                md = ['| ' + ' | '.join(rows[0]) + ' |',
                      '|' + '|'.join(['---'] * len(rows[0])) + '|']
                md += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
                blocks.append(('table', '\n'.join(md)))

    lines = [
        '<!-- Generated by scripts/make_report.py from the committed experiment artifacts. -->',
        f'<!-- Source notebook: {CANONICAL_NOTEBOOK} (last changed in commit {CANONICAL_NOTEBOOK_COMMIT}) -->',
        '<!-- Figures are embedded images; tables are native Word tables in the DOCX and PDF and pipe tables in this Markdown source. -->',
        '',
        '---',
        '',
        '# NHAMCS Emergency Department Triage ML Project',
        '',
        '**Semester Project — Final Report (Part 5)**  ',
        'CS-13410 Introduction to Machine Learning, Fall 2026, BSCS  ',
        'Faculty of Information Technology, Department of Computer Science & IT  ',
        'The University of Lahore',
        '',
        'Predicting five-class emergency-department triage acuity (IMMEDR 1–5) at arrival from timing, '
        'vital-sign and reason-for-visit information in the 2022 NHAMCS ED dataset, and how much of that '
        'performance survives hospital-grouped evaluation.',
        '',
        'Repository: `github.com/harisrana-dev/NHAMCS-TriageML`  ',
        f'Authoritative branch: `{AUTHORITATIVE_BRANCH}`  ',
        f'Notebook: `{CANONICAL_NOTEBOOK}`  ',
        f'Notebook last changed in commit: `{CANONICAL_NOTEBOOK_COMMIT}`',
        '',
        '---',
        '',
    ]
    for kind, text in blocks:
        if kind == 'h1':
            lines += ['', '## ' + text, '']
        elif kind == 'h2':
            lines += ['', '### ' + text, '']
        elif kind == 'cap':
            lines += ['', '*' + text + '*', '']
        elif kind == 'bul':
            lines += ['- ' + text, '']
        elif kind == 'table':
            lines += ['', text, '']
        else:
            lines += [text, '']
    Path(md_path).write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8', newline='\n')
    return img_count

print('DOCX->PDF and DOCX->MD helpers ready')

# ============================================================
# MAIN
# ======================================================================
if __name__ == '__main__':
    print('Registering report tables...')
    for fn in (table_dataset, table_part3_full, table_mlp_seeds,
               table_pca_km, table_rfv13d):
        fn()
    print('Table specs ready:', sorted(TABLE_SPECS))

    print('Regenerating report-scale figures...')
    for fn in (make_fig_part3_comparison, make_fig_mlp_seeds,
               make_fig_permutation_importance):
        print('  ->', fn())

    print('Writing DOCX...')
    docx_path = make_docx()
    print('  ->', docx_path)

    print('Writing Markdown source...')
    md_path = OUT / 'final_report.md'
    nimg = docx_to_markdown(docx_path, md_path)
    print('  ->', md_path, 'embedded images skipped:', nimg)

    print('Converting DOCX to PDF with Microsoft Word...')
    pdf_path = OUT / 'final_report.pdf'
    pages = docx_to_pdf(docx_path, pdf_path)
    print('  ->', pdf_path, 'pages =', pages)

    print('DONE')
