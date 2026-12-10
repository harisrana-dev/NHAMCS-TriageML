#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate the final NHAMCS-TriageML project report.

Sources (in priority order):
1. Canonical notebook commit 728619df2e3d1e07860e7628899d7226002d598c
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


REPO = Path(r"C:\Projects\NHAMCS-TriageML")
OUT = REPO / "reports"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- LaTeX-style table image generator ----------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Cambria", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.edgecolor": "#444444",
    "figure.dpi": 200,
})
LABEL_FONT = 8
CELL_FONT = 8

def _font(name):
    for cand in [name, name.replace(" ", ""), "DejaVu Serif"]:
        try:
            return fm.FontProperties(fname=fm.findfont(fm.FontProperties(family=cand, style="normal")))
        except Exception:
            continue
    return fm.FontProperties(family="serif")

def save_table_image(df, caption, dest, col_widths=None, highlight_rows=None,
                     highlight_color="#e8f0fe", header_color="#1f3b73",
                     highlight_cols=None):
    """Render a DataFrame as a clean academic table image. highlight_rows: set of row indices."""
    ncol = len(df.columns)
    nrow = len(df)
    # Estimate row heights
    fig_w = 6.5
    has_cap = bool(caption)
    fig_h = max(1.4, 0.30 * (nrow + 1) + (0.55 if has_cap else 0.12))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    header_color = header_color
    highlight_color = highlight_color

    col_w_total = fig_w
    if col_widths is None:
        col_w = col_w_total / ncol
    else:
        col_w = [w / sum(col_widths) * col_w_total for w in col_widths]

    x = 0.0
    row_h = 0.30

    def draw_cell(text, x, y, w, h, is_header=False, hl=False, align="left", fontsize=CELL_FONT, weight="normal"):
        txt = str(text)
        color = "#111111"
        fc = header_color if is_header else ("#ffffff" if not hl else highlight_color)
        ec = "#444444"
        # background
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=0.6, zorder=1)
        ax.add_patch(rect)
        # text color
        if is_header:
            color = "#ffffff"
        tx = x + 0.02
        if align == "center":
            tx = x + w / 2
        elif align == "right":
            tx = x + w - 0.03
        ax.text(tx, y + h / 2, txt, ha=align, va="center",
                fontsize=fontsize, color=color, zorder=2,
                fontproperties=_font("Cambria"), weight=weight)

    # header
    for j, col in enumerate(df.columns):
        draw_cell(col, x, fig_h - row_h, col_w[j], row_h, is_header=True, align=("left" if j == 0 else "center"), fontsize=LABEL_FONT, weight="bold")
        x += col_w[j]
    # rows
    for i, (_, row) in enumerate(df.iterrows()):
        y = fig_h - (i + 2) * row_h + 0.03
        hl = highlight_rows is not None and i in highlight_rows
        x = 0.0
        for j, col in enumerate(df.columns):
            val = row[col]
            txt = f"{val:,.4f}" if isinstance(val, float) else str(val)
            align = "left" if j == 0 else "center"
            if isinstance(val, float):
                txt = f"{val:.4f}"
            draw_cell(txt, x, y, col_w[j], row_h - 0.02, hl=hl, align=align, fontsize=CELL_FONT)
            x += col_w[j]
    # caption (only when supplied; the DOCX/PDF adds its own caption)
    if has_cap:
        ax.text(0.0, 0.12, caption, ha="left", va="center", fontsize=7.5, style="italic",
                color="#333333", fontproperties=_font("Cambria"))
    plt.tight_layout(pad=0.3)
    fig.savefig(dest, dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    return dest

print("image helpers ready")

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

# ---------- Table 1: Dataset overview ----------
def make_table_dataset():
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
    return save_table_image(
        df,
        "",
        FIG / "t1_dataset.png",
        col_widths=[1.35, 5.15],
    )

# ---------- Table 2: Feature register ----------
def make_table_features():
    blocks = [
        ("Numeric measurements (7)", "arrival_minutes, temp_f, pulse_bpm, resp_rate, bp_systolic, bp_diastolic, spo2_pct",
         "ARRTIME, TEMPF, PULSE, RESPR, BPSYS, BPDIAS, POPCT"),
        ("Binary method flags (2)", "pulse_measured_by_doppler, bp_diastolic_palpated_or_doppler",
         "PULSE (Doppler/palpation provenance), BPDIAS (Doppler/palpation provenance)"),
        ("Low-cardinality categoricals (6)", "visit_month, visit_day_of_week, patient_residence, arrival_by_ambulance, interfacility_transfer, seen_in_this_ed_within_72h",
         "VMONTH, VDAYR, RESIDNCE, ARREMS, AMBTRANSFER, SEEN72"),
        ("Reason-for-visit, 4-digit (5)", "rfv1_broad_category, rfv2_broad_category, rfv3_broad_category, rfv4_broad_category, rfv5_broad_category",
         "RFV13D, RFV23D, RFV33D, RFV43D, RFV53D"),
    ]
    df = pd.DataFrame(blocks, columns=["Block", "Engineered columns (20 total)", "Raw source variables (18)"])
    return save_table_image(
        df,
        "",
        FIG / "t2_features.png",
        col_widths=[1.7, 2.5, 2.3],
    )

# ---------- Table 3: Preprocessing pipeline ----------
def make_table_pipeline():
    blocks = [
        ("Numeric (7)", "median imputer, missingness indicator -> standard scaler", "Fitted on training fold only; unknown values are not treated as zero. Imputation carries a flagged structure effect (see Discussion).", "Imputed BP visits share one standardised BP value; this partly drives the k=2 cluster (PCA/K-means).",
         "NotFittedError before fit; train-only fit produces different scaler means and category counts than a full-data fit; holdout matrix is finite and was never fitted on."),
        ("Binary flags (2)", "passthrough, unscaled", "Method provenance for pulse and diastolic BP; kept unscaled so the binary flag does not become an outlier after scaling.", "Doppler flag is rare (0.37% positive); rare positives can become outliers after scaling.", "Passthrough preserves the flag without leaking scaling moments."),
        ("Low-cardinality categorical (6)", "constant imputer -> one-hot encoding", "Constant imputer for structurally absent codes (e.g. AMBTRANSFER=-7 is structural, not missing).", "Constant imputer is category-neutral; no value is imputed as a surrogate for an unknown observation.", "Vocabulary fitted inside each training fold only."),
        ("RFV categorical (5)", "constant imputer -> one-hot, min_frequency=10, handle_unknown='infrequent_if_exist'", "4-digit reason-for-visit codes retained under a disclosed assumption; rare categories folded into 'infrequent'.", "RFV reaches Cramer's V 0.41-0.51, the strongest signal in the file; the audit flags a 2.4% recoding error rate and retrospective assignment.",
         "Rare-category threshold and unknown handling are fitted inside each training fold; the register documents the assumption and counter-evidence explicitly."),
    ]
    df = pd.DataFrame(blocks, columns=["Block", "Steps", "Fitting rule", "Known limitation / honest note", "Leakage-proof evidence"])
    return save_table_image(
        df,
        "",
        FIG / "t3_pipeline.png",
        col_widths=[1.15, 1.6, 1.25, 1.45, 1.05],
    )

print("TABLE 1-3 GENERATORS READY")

# ---------- Table 4: Part 2 baseline results ----------
def make_table_part2():
    df = pd.DataFrame([
        ("Dummy (most frequent)", "full", 0.1374, 0.0008, 0.5232, 0.0045, "Majority-class floor by construction; ROC-AUC not applicable under the protocol.",
         "1374", "0.1374", "5"),
        ("GaussianNB", "full", 0.1585, 0.0069, 0.1626, 0.0074, "Class-3 recall 0.0502; strongly RFV-sensitive; no-RFV collapses to 0.0987.",
         "1585", "0.1585", "5"),
        ("Decision Tree (Gini)", "full", 0.2799, 0.0198, 0.4627, 0.0075, "Accuracy below the 0.5232 majority-class floor; hand-worked Gini split documented in Part 2.",
         "2800", "0.2800", "5"),
        ("Decision Tree (Gini)", "no-rfv", 0.2456, 0.0151, 0.4013, 0.0095, "Removing RFV lowers tree Macro-F1; RFV is the strongest signal in the file.",
         "2450", "0.2450", "5"),
        ("GaussianNB", "no-rfv", 0.0987, 0.0507, 0.1151, 0.0731, "Highly unstable without RFV; not a robust baseline.",
         "1106", "0.1106", "5"),
        ("Dummy (most frequent)", "no-rfv", 0.1374, 0.0008, 0.5232, 0.0045, "Unchanged: majority-class baseline does not depend on features.",
         "1374", "0.1374", "5"),
    ], columns=["Model", "Condition", "Mean Macro-F1", "SD", "Mean accuracy", "Acc. SD",
                "Note", "Pooled OOF Macro-F1", "Pooled OOF accuracy", "n folds"])
    return save_table_image(
        df,
        "",
        FIG / "t4_part2.png",
        col_widths=[1.25, 0.6, 0.7, 0.5, 0.7, 0.55, 1.85, 0.7, 0.7, 0.45],
        highlight_rows={0, 2},
    )

# ---------- Table 5: Part 3 full-condition ranking ----------
def make_table_part3_full():
    full = REPORT3[REPORT3.condition == "full"].copy()
    full = full.sort_values("full_condition_rank")
    rows = []
    for _, r in full.iterrows():
        label = r.model_label
        note = ""
        if r.model == "elastic_net_logistic":
            note = "Highest full-condition mean outer-fold Macro-F1; pooled OOF tie-breaker confirms no tie at stored precision. Descriptive leader, not a significance claim."
        elif r.model == "lasso_logistic":
            note = "L1 regularisation; near-Indentical mean to Ridge and Elastic Net on this dataset."
        elif r.model == "ridge_logistic":
            note = "L2 regularisation; effectively tied with Lasso and Elastic Net."
        elif r.model == "random_forest":
            note = "Only Part 3 model with an evaluated no-RFV run; won the pre-declared RF/AdaBoost family selection by mean best inner-CV Macro-F1."
        elif r.model == "xgboost":
            note = "Full condition only; no-RFV was not run."
        elif r.model == "decision_tree_gini":
            note = "Hand-worked Gini split documented in Part 2; no hyperparameter tuning."
        elif r.model == "adaboost":
            note = "Full condition only; no-RFV was not run (Random Forest won the family selection)."
        elif r.model == "gaussian_nb":
            note = "Part 2 baseline; class-3 recall weak (0.0502); no-RFV even weaker."
        elif r.model == "dummy_most_frequent":
            note = "Majority-class baseline by construction."
        rows.append((int(r.full_condition_rank), label, f"{r.fold_macro_f1_mean:.4f}",
                     f"{r.fold_macro_f1_sd:.4f}", f"{r.pooled_oof_macro_f1:.4f}",
                     note, r.environment_provenance.split(";")[0].strip() if isinstance(r.environment_provenance, str) else ""))
    df = pd.DataFrame(rows, columns=["Rank", "Model", "Mean outer-fold Macro-F1", "SD across folds",
                                      "Pooled OOF Macro-F1", "Note", "Historical environment"])
    return save_table_image(
        df,
        "",
        FIG / "t5_part3_full.png",
        col_widths=[0.45, 1.6, 1.0, 0.65, 0.85, 1.6, 0.95],
        highlight_rows={0},
    )

# ---------- Table 6: Part 3 no-RFV availability ----------
def make_table_part3_norfv():
    full = REPORT3[REPORT3.condition == "full"].copy()
    nr = REPORT3[REPORT3.condition == "no_rfv"].copy()
    rows = []
    for _, r in full.iterrows():
        label = r.model_label
        nr_row = nr[nr.model == r.model]
        if len(nr_row) == 0 or nr_row.iloc[0].status == "not_evaluated":
            status = "Not evaluated"
            mean = "-"
            sd = "-"
            note = "No no-RFV run was made for this model."
        else:
            status = "Evaluated"
            mean = f"{float(nr_row.iloc[0].fold_macro_f1_mean):.4f}"
            sd = f"{float(nr_row.iloc[0].fold_macro_f1_sd):.4f}"
            note = "Evaluated in both conditions; only available no-RFV Part 3 result for the ensemble family."
        rows.append((label, status, mean, sd, note))
    df = pd.DataFrame(rows, columns=["Model", "No-RFV status", "Mean Macro-F1 (no-RFV)", "SD (no-RFV)", "Note"])
    return save_table_image(
        df,
        "",
        FIG / "t6_part3_norfv.png",
        col_widths=[1.8, 1.0, 1.1, 0.7, 1.9],
        highlight_rows={2},
    )

# ---------- Table 7: MLP seed results ----------
def make_table_mlp_seeds():
    rows = []
    for _, r in MLP_SUMM.iterrows():
        seed = int(r.seed)
        poof = MLP_POOF[MLP_POOF.seed.astype(str) == str(seed)].iloc[0]
        rows.append((
            seed,
            f"{r.macro_f1_mean:.4f} +/- {r.macro_f1_std:.4f}",
            f"{float(poof.macro_f1):.4f}",
            f"{r.accuracy_mean:.4f} +/- {r.accuracy_std:.4f}",
            f"{r.balanced_accuracy_mean:.4f} +/- {r.balanced_accuracy_std:.4f}",
            f"{r.roc_auc_mean:.4f} +/- {r.roc_auc_std:.4f}",
            "Yes" if seed == 44 else "No",
        ))
    df = pd.DataFrame(rows, columns=["Seed", "Mean outer-fold Macro-F1 +/- SD", "Pooled OOF Macro-F1",
                                      "Mean accuracy +/- SD", "Mean balanced accuracy +/- SD",
                                      "Mean fold ROC-AUC +/- SD", "Best MLP seed?"])
    return save_table_image(
        df,
        "",
        FIG / "t7_mlp_seeds.png",
        col_widths=[0.5, 1.3, 1.1, 1.3, 1.4, 1.4, 0.7],
        highlight_rows={2},
    )

# ---------- Table 8: Paired MLP vs Elastic Net ----------
def make_table_paired():
    df = pd.DataFrame([
        (42, "-0.044794 +/- 0.017931", "0 / 5", "5 / 5"),
        (43, "-0.043279 +/- 0.013382", "0 / 5", "5 / 5"),
        (44, "-0.032137 +/- 0.016165", "0 / 5", "5 / 5"),
    ], columns=["MLP seed", "Mean paired difference (MLP - Elastic Net) +/- SD",
                "Folds where MLP higher", "Folds where Elastic Net higher"])
    return save_table_image(
        df,
        "",
        FIG / "t8_paired.png",
        col_widths=[0.6, 2.4, 1.2, 1.2],
        highlight_rows={0, 1, 2},
    )

# ---------- Table 9: PCA / K-means ----------
def make_table_pca_km():
    df = pd.DataFrame([
        ("Inputs", "The seven engineered numeric measurements only (arrival_minutes, temp_f, pulse_bpm, resp_rate, bp_systolic, bp_diastolic, spo2_pct). Not used: method flags, categorical codes, RFV, HOSPCODE, IMMEDR."),
        ("Primary preprocessing", "Median imputation then standardisation (Part 1 numeric block without missingness indicators), fitted on the training rows."),
        ("Complete-case preprocessing", "Rows with all seven measurements observed; scaler and full-rank PCA fitted independently on those rows; no imputer."),
        ("Fit partition", "Training hospitals of outer fold 0 (8,167 visits, 116 hospitals); the 2,040 held-out visits from 31 hospitals are transformed only."),
        ("PCA / K-means settings", "Full-rank PCA (7 components), random_state=42; K-means k grid 2-8, n_init=10, random_state=42, Euclidean distance."),
        ("k selection rule", "Highest mean silhouette on the training partition over all rows, no subsampling; ties at four decimals go to the smaller k. Inertia and Davies-Bouldin are diagnostics only."),
        ("Primary result", f"k = 2, silhouette {ks2:.6f}; held-out silhouette {float(KMSEL.iloc[0].heldout_silhouette):.6f}"),
        ("Complete-case result", f"rule selects k = {cck}, silhouette {cck4:.6f} on {ccrows} complete rows; k = 2 silhouette 0.168383 and ARI vs primary {ccari:.6f}"),
        ("Stability", "Rule picks k = 2 in 3 of 5 training partitions and k = 4 in 2; at k = 2 folds 3-4 reproduce the primary fit (ARI 0.98, 0.97) while folds 1-2 give the BP split (ARI -0.01). Across 10 seeds, 9 reproduce the primary partition (ARI >= 0.91)."),
        ("Interpretive scope", "Descriptive only: nothing feeds a model and nothing supports a predictive claim. Both clusters contain every triage level in proportions close to the cohort distribution, so these are cluster descriptions, not patient types or acuity groups."),
    ], columns=["Item", "Detail"])
    return save_table_image(
        df,
        "",
        FIG / "t9_pca_km.png",
        col_widths=[1.35, 5.15],
        highlight_rows={6, 7},
    )

print("TABLES 4-9 GENERATORS READY")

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

def add_body(doc, text, size=10.5, space_after=5, first_line_indent=None, justify=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.05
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
    pf.space_before = Pt(9 if level == 1 else 6)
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

MAX_FIG_W = 4.25
MAX_TAB_W = 5.35

def _image_with_caption(doc, image_path, caption, width_in, align):
    """Image and its caption in a single paragraph so they can never be split across pages."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    pf.keep_together = True
    pf.keep_with_next = False
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_in))
    if caption:
        br = p.add_run()
        br.add_break()
        cap_run = p.add_run(caption)
        style_run(cap_run, size=8.5, italic=True, color=(0x44, 0x44, 0x44))
    return p

def add_figure(doc, image_path, caption, width_in=6.0):
    width_in = min(width_in, MAX_FIG_W)
    return _image_with_caption(doc, image_path, caption, width_in, WD_ALIGN_PARAGRAPH.CENTER)

def add_table_image(doc, image_path, caption=None, width_in=6.2):
    width_in = min(width_in, MAX_TAB_W)
    return _image_with_caption(doc, image_path, caption, width_in, WD_ALIGN_PARAGRAPH.CENTER)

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
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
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
                        'Branch: assignment4-final-integration\n'
                        'Notebook commit: 728619df2e3d1e07860e7628899d7226002d598c'),
              size=9.5, color=(0x55, 0x55, 0x55))
    doc.add_page_break()

    # ---------------- CONTENT ----------------
    OPS = build_content(FIG, REPO, REFS)
    for op in OPS:
        kind = op[0]
        if kind == 'h1':
            add_heading(doc, op[1], level=1)
        elif kind == 'h2':
            add_heading(doc, op[1], level=2)
        elif kind == 'p':
            add_body(doc, op[1])
        elif kind == 'b':
            add_bullet(doc, op[1])
        elif kind == 'fig':
            add_figure(doc, op[1], op[2], width_in=op[3] if len(op) > 3 else 4.25)
        elif kind == 'tab':
            add_table_image(doc, op[1], op[2], width_in=op[3] if len(op) > 3 else 5.35)
        elif kind == 'ref':
            for i, ref in enumerate(op[1], 1):
                rp = doc.add_paragraph()
                rp.paragraph_format.space_after = Pt(3)
                rp.paragraph_format.left_indent = Inches(0.3)
                rp.paragraph_format.first_line_indent = Inches(-0.3)
                rp.paragraph_format.line_spacing = 1.0
                rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                style_run(rp.add_run(f'[{i}] '), size=9, bold=True)
                style_run(rp.add_run(ref), size=9)
        elif kind == 'pb':
            doc.add_page_break()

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
        doc.ExportAsFixedFormat(OutputFileName=str(Path(pdf_path).resolve()),
                                ExportFormat=17,
                                OpenAfterExport=False,
                                OptimizeFor=0,
                                CreateBookmarks=1)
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
            elif text.startswith('Table ') or text.startswith('Figure '):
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
        '<!-- Source of truth: canonical notebook commit 728619df2e3d1e07860e7628899d7226002d598c -->',
        '<!-- Figures and tables are embedded images in the DOCX and PDF; this file is the editable source text. -->',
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
        'Branch: `assignment4-final-integration`  ',
        'Notebook commit: `728619df2e3d1e07860e7628899d7226002d598c`',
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
    print('Building report table images...')
    for fn in (make_table_dataset, make_table_features, make_table_pipeline,
               make_table_part2, make_table_part3_full, make_table_part3_norfv,
               make_table_mlp_seeds, make_table_paired, make_table_pca_km):
        fn()
    # Table 10: RFV13D grouped permutation importance per completed model
    rfv_rows = []
    for m in ['random_forest', 'adaboost', 'xgboost', 'ridge_logistic', 'lasso_logistic', 'elastic_net_logistic']:
        r = PI[(PI.model == m) & (PI.raw_source == 'RFV13D')].iloc[0]
        rfv_rows.append((m.replace('_', ' ').title(),
                         f"{float(r.mean_importance):.4f}",
                         f"{float(r.sd_across_folds):.4f}"))
    df_rfv = pd.DataFrame(rfv_rows, columns=['Model', 'RFV13D mean decrease in Macro-F1', 'SD across folds'])
    save_table_image(df_rfv,
        'Table 10. RFV13D mean grouped permutation decrease in Macro-F1 (and sample SD across the five outer folds) for each completed model. These are descriptive summaries, not tests of differences between models.',
        FIG / 't10_rfv13d.png', col_widths=[2.4, 2.1, 1.4], highlight_rows={5})
    print('All table images generated.')

    print('Writing DOCX...')
    docx_path = make_docx()
    print('  ->', docx_path)

    print('Converting DOCX to PDF with Microsoft Word...')
    pdf_path = OUT / 'final_report.pdf'
    pages = docx_to_pdf(docx_path, pdf_path)
    print('  ->', pdf_path, 'pages =', pages)

    print('Writing Markdown source...')
    md_path = OUT / 'final_report.md'
    nimg = docx_to_markdown(docx_path, md_path)
    print('  ->', md_path, 'embedded images skipped:', nimg)

    print('DONE')
