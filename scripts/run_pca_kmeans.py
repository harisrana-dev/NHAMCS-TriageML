"""Part 4 unsupervised analysis: numeric-only PCA and K-means (Issue: PCA/K-means).

Reproduce with::

    python -m scripts.run_pca_kmeans

Protocol
--------
* Cohort: the 10,207-visit modelling population, 147 hospitals.
* Inputs: the seven engineered numeric measurements only. ``IMMEDR`` is never
  passed to a fit; it is used afterwards for descriptive crosstabs only.
* Primary partition: outer fold 0 of the shared ``StratifiedGroupKFold``
  hospital split (seed 42), i.e. the same split the Part 2/3 models use.
  Imputer, scaler, PCA and K-means are fitted on the training hospitals of that
  fold; held-out hospitals are only transformed.
* Stability: the PCA fit and the k search are repeated on the training
  partition of each of the five outer folds.
* K selection: :data:`src.unsupervised.K_SELECTION_RULE`.

Writes CSV tables, figures, ``metadata.json`` and nothing else to
``reports/pca_kmeans/``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import textwrap
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from src import config  # noqa: E402
from src import unsupervised as us  # noqa: E402
from src.data import dataset, target  # noqa: E402
from src.evaluation import prepare_modelling_inputs  # noqa: E402
from src.evaluation.splits import make_grouped_folds  # noqa: E402

OUTPUT_DIR = config.REPO_ROOT / "reports" / "pca_kmeans"
REPRODUCTION_COMMAND = "python -m scripts.run_pca_kmeans"
PRIMARY_FOLD = 0
#: Seeds for the K-means seed-sensitivity table (the primary fit uses config.RANDOM_STATE).
SEED_SENSITIVITY_SEEDS: tuple[int, ...] = tuple(range(10))
PIPELINE_ARTIFACTS = {
    "primary_imputed_data": [
        "pca_scree.png",
        "pca_two_component_clusters.png",
        "pca_two_component_bp_imputation.png",
        "pca_two_component_immedr_posthoc.png",
        "kmeans_k_selection.png",
        "kmeans_centroid_heatmap.png",
        "pca_explained_variance.csv",
        "pca_loadings.csv",
        "kmeans_k_search.csv",
        "kmeans_k_search_all_folds.csv",
        "kmeans_k_selection.csv",
        "stability_across_folds.csv",
        "kmeans_seed_sensitivity.csv",
        "cluster_by_missingness.csv",
        "kmeans_centroids_z.csv",
        "cluster_profiles.csv",
        "cluster_target_distribution_posthoc.csv",
    ],
    "complete_case_sensitivity": [
        "pca_complete_case_sensitivity.csv",
        "kmeans_complete_case_k_search.csv",
        "kmeans_complete_case_k_search.png",
        "kmeans_complete_case_sensitivity.csv",
    ],
}

_PROVENANCE_FIELDS = (
    "generation_context",
    "source_commit",
    "dataset_sha256",
    "random_state",
    "kmeans_n_init",
    "platform",
    "versions",
    "source_worktree_dirty",
)

# Reference palette (dataviz skill, light mode); validated for 2 series.
BLUE = "#257de0"
ORANGE = "#f47230"
CONTEXT_GREY = "#d0d0d0"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42f30"]
)

POST_HOC_NOTE = "Post-hoc descriptive overlay: IMMEDR was not used to fit PCA or K-means."


# --- Analysis -----------------------------------------------------------------


def run_analysis(inputs, random_state: int = config.RANDOM_STATE) -> dict:
    """Run the full analysis and return every table and array the outputs need."""
    folds = make_grouped_folds(inputs.y, inputs.groups, random_state=random_state)
    X, y = inputs.X, inputs.y

    # Stability across all five training partitions.
    stability_rows, search_rows = [], []
    for fold in folds:
        X_tr = X.iloc[fold.train_positions]
        fit = us.fit_pca(X_tr, random_state=random_state)
        search = us.k_search(fit.standardised(X_tr), random_state=random_state)
        chosen = us.select_k(search)
        search_rows.append(search.assign(fold=fold.fold_id))
        ratio = fit.pca.explained_variance_ratio_
        stability_rows.append(
            {
                "fold": fold.fold_id,
                "train_rows": len(fold.train_positions),
                "train_hospitals": len(fold.train_hospitals),
                "pc1_ratio": ratio[0],
                "pc2_ratio": ratio[1],
                "pc1_pc2_cumulative": ratio[:2].sum(),
                "selected_k": chosen,
                "selected_k_silhouette": float(
                    search.loc[search["k"] == chosen, "silhouette"].iloc[0]
                ),
            }
        )
    stability = pd.DataFrame(stability_rows)
    k_search_all = pd.concat(search_rows, ignore_index=True)[
        ["fold", "k", "silhouette", "inertia", "davies_bouldin",
         "smallest_cluster_n", "smallest_cluster_share"]
    ]

    # Primary partition.
    primary = folds[PRIMARY_FOLD]
    X_tr, y_tr = X.iloc[primary.train_positions], y.iloc[primary.train_positions]
    X_ho, y_ho = X.iloc[primary.test_positions], y.iloc[primary.test_positions]

    pca_fit = us.fit_pca(X_tr, random_state=random_state)
    Z_tr, Z_ho = pca_fit.standardised(X_tr), pca_fit.standardised(X_ho)
    scores_tr = pca_fit.pca.transform(Z_tr)
    complete_case_fit = us.fit_complete_case_pca(X_tr, random_state=random_state)

    explained = us.explained_variance_table(pca_fit.pca).merge(
        us.heldout_explained_variance(pca_fit, X_ho), on="component"
    )
    loadings = us.loadings_table(pca_fit.pca)
    sensitivity = us.complete_case_sensitivity(pca_fit, complete_case_fit)

    k_search = k_search_all.loc[k_search_all["fold"] == PRIMARY_FOLD].drop(
        columns="fold"
    ).reset_index(drop=True)
    chosen_k = us.select_k(k_search)
    cluster_fit = us.fit_clusters(Z_tr, chosen_k, random_state)
    clusters_tr = cluster_fit.predict(Z_tr)
    clusters_ho = cluster_fit.predict(Z_ho)
    centroids = us.centroid_table(cluster_fit)

    profiles = pd.concat(
        [
            us.cluster_profiles(X_tr, clusters_tr, centroids).assign(partition="train"),
            us.cluster_profiles(X_ho, clusters_ho, centroids).assign(partition="heldout"),
        ],
        ignore_index=True,
    )
    profiles.insert(0, "partition", profiles.pop("partition"))

    target_crosstab = pd.concat(
        [
            us.target_by_cluster(clusters_tr, y_tr).assign(partition="train"),
            us.target_by_cluster(clusters_ho, y_ho).assign(partition="heldout"),
        ],
        ignore_index=True,
    )
    target_crosstab.insert(0, "partition", target_crosstab.pop("partition"))
    target_crosstab.insert(1, "analysis_type", "post_hoc_descriptive")

    # Partition stability at the chosen k: refit on each fold's training
    # hospitals, assign the whole cohort, and compare with the primary fit.
    primary_full = cluster_fit.predict(pca_fit.standardised(X))
    agreement = []
    for fold in folds:
        X_f = X.iloc[fold.train_positions]
        fit_f = us.fit_pca(X_f, random_state=random_state)
        clusters_f = us.fit_clusters(fit_f.standardised(X_f), chosen_k, random_state)
        full_f = clusters_f.predict(fit_f.standardised(X))
        agreement.append(
            {
                "fold": fold.fold_id,
                "k": chosen_k,
                "smallest_cluster_share_train": float(
                    np.bincount(clusters_f.model.labels_).min() / len(X_f)
                ),
                "ari_vs_primary_full_cohort": float(
                    adjusted_rand_score(primary_full, full_f)
                ),
            }
        )
    stability = stability.merge(pd.DataFrame(agreement), on="fold")

    # Seed sensitivity at the chosen k on the primary training partition.
    seed_rows = []
    for seed in SEED_SENSITIVITY_SEEDS:
        model = us.make_kmeans(chosen_k, seed).fit(Z_tr)
        seed_rows.append(
            {
                "seed": seed,
                "k": chosen_k,
                "inertia": float(model.inertia_),
                "inertia_vs_primary_pct": float(
                    100 * (model.inertia_ / cluster_fit.model.inertia_ - 1)
                ),
                "smallest_cluster_share": float(
                    np.bincount(model.labels_).min() / len(Z_tr)
                ),
                "silhouette": us.mean_silhouette(Z_tr, model.labels_),
                "ari_vs_primary_train": float(
                    adjusted_rand_score(clusters_tr, model.labels_)
                ),
            }
        )
    seed_sensitivity = pd.DataFrame(seed_rows)

    # Imputation sensitivity: where do rows with imputed measurements land, and
    # does the clustering survive on complete-case training rows?
    numeric_tr = us.numeric_matrix(X_tr)
    any_missing = numeric_tr.isna().any(axis=1).to_numpy()
    bp_missing = numeric_tr[["bp_systolic", "bp_diastolic"]].isna().any(axis=1).to_numpy()
    missingness_rows = []
    for label, mask in (
        ("all training rows", np.ones(len(numeric_tr), dtype=bool)),
        ("no numeric value imputed", ~any_missing),
        ("any numeric value imputed", any_missing),
        ("blood pressure observed", ~bp_missing),
        ("blood pressure imputed", bp_missing),
    ):
        shares = np.bincount(clusters_tr[mask], minlength=chosen_k) / mask.sum()
        missingness_rows.append(
            {"row_group": label, "n": int(mask.sum()),
             **{f"cluster_{c}_share": float(shares[c]) for c in range(chosen_k)}}
        )
    cluster_by_missingness = pd.DataFrame(missingness_rows)

    complete_case_indices = complete_case_fit.row_indices
    X_cc = numeric_tr.loc[complete_case_indices]
    Z_cc = complete_case_fit.standardised(X_cc)
    cc_search = us.k_search(Z_cc, random_state=random_state)
    cc_k = us.select_k(cc_search)
    cc_selected_silhouette = float(
        cc_search.loc[cc_search["k"] == cc_k, "silhouette"].iloc[0]
    )
    primary_cc_labels = pd.Series(clusters_tr, index=X_tr.index).loc[
        complete_case_indices
    ].to_numpy()
    cc_rows = []
    for k_value, role in ((chosen_k, "same k as primary"), (cc_k, "rule-selected on complete cases")):
        cc_cluster_fit = us.fit_clusters(Z_cc, k_value, random_state)
        cc_labels = cc_cluster_fit.predict(Z_cc)
        cc_centroids = us.centroid_table(cc_cluster_fit)
        sizes = np.bincount(cc_labels, minlength=k_value) / len(cc_labels)
        cc_rows.append(
            {
                "role": role,
                "k": k_value,
                "complete_case_rows": len(Z_cc),
                "complete_case_selected_k": cc_k,
                "complete_case_selected_silhouette": cc_selected_silhouette,
                "silhouette": us.mean_silhouette(Z_cc, cc_labels),
                "ari_vs_primary_on_same_rows": float(
                    adjusted_rand_score(primary_cc_labels, cc_labels)
                ),
                "cluster_shares": " / ".join(f"{s:.3f}" for s in sizes),
                "cluster_descriptors": " | ".join(
                    f"cluster {c}: {us.describe_centroid(cc_centroids.loc[c])}"
                    for c in range(k_value)
                ),
            }
        )
    complete_case_clusters = pd.DataFrame(cc_rows)

    selection = pd.DataFrame(
        [
            {
                "k_grid": " ".join(str(k) for k in us.K_GRID),
                "metric": "mean silhouette (Euclidean, standardised numeric)",
                "rule": us.K_SELECTION_RULE,
                "primary_fold": PRIMARY_FOLD,
                "chosen_k": chosen_k,
                "train_silhouette": float(
                    k_search.loc[k_search["k"] == chosen_k, "silhouette"].iloc[0]
                ),
                "heldout_silhouette": us.mean_silhouette(Z_ho, clusters_ho),
                "folds_selecting_same_k": int((stability["selected_k"] == chosen_k).sum()),
                "n_folds": len(folds),
            }
        ]
    )

    return {
        "folds": folds,
        "primary": primary,
        "explained": explained,
        "loadings": loadings,
        "sensitivity": sensitivity,
        "complete_case_fit": complete_case_fit,
        "complete_case_indices": complete_case_indices,
        "complete_case_k": cc_k,
        "complete_case_selected_silhouette": cc_selected_silhouette,
        "k_search": k_search,
        "k_search_all": k_search_all,
        "stability": stability,
        "seed_sensitivity": seed_sensitivity,
        "cluster_by_missingness": cluster_by_missingness,
        "complete_case_search": cc_search,
        "complete_case_clusters": complete_case_clusters,
        "bp_missing_tr": bp_missing,
        "selection": selection,
        "chosen_k": chosen_k,
        "centroids": centroids,
        "profiles": profiles,
        "target_crosstab": target_crosstab,
        "scores_tr": scores_tr,
        "clusters_tr": clusters_tr,
        "centroid_scores": pca_fit.pca.transform(centroids.to_numpy()),
        "y_tr": y_tr.to_numpy(),
        "n_train": len(X_tr),
        "n_heldout": len(X_ho),
    }


# --- Figures ------------------------------------------------------------------


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scree(explained: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(explained))
    ratio = explained["explained_variance_ratio"].to_numpy()
    cumulative = explained["cumulative_ratio"].to_numpy()
    ax.bar(x, ratio, width=0.6, color=BLUE, label="Per component (training hospitals)")
    ax.plot(x, cumulative, color=ORANGE, linewidth=2, marker="o", markersize=7,
            label="Cumulative (training hospitals)")
    ax.plot(x, explained["heldout_explained_variance_ratio"], linestyle="none",
            marker="D", markersize=7, markerfacecolor="white", markeredgecolor=INK,
            label="Per component (held-out hospitals, train axes)")
    for xi, value in zip(x, ratio):
        # Inside the bar foot, clear of the line and held-out markers.
        ax.text(xi, 0.012, f"{value:.1%}", ha="center", va="bottom", fontsize=8,
                color="white")
    ax.annotate(f"{cumulative[1]:.1%} by PC2", (1, cumulative[1]),
                textcoords="offset points", xytext=(8, -14), fontsize=8, color=INK)
    ax.axhline(1 / len(x), color=INK_SECONDARY, linewidth=0.8, linestyle=":")
    ax.annotate("1/7 = equal share", (len(x) - 0.55, 1 / len(x)),
                textcoords="offset points", xytext=(0, 3), ha="right",
                fontsize=8, color=INK_SECONDARY)
    ax.set_xticks(x, explained["component"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of variance", color=INK)
    ax.set_title("PCA scree: seven standardised numeric measurements",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_k_selection(k_search: pd.DataFrame, k_search_all: pd.DataFrame,
                     chosen_k: int, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for fold_id, part in k_search_all.groupby("fold"):
        if fold_id == PRIMARY_FOLD:
            continue
        ax.plot(part["k"], part["silhouette"], color=CONTEXT_GREY, linewidth=1.2)
    ax.plot(k_search["k"], k_search["silhouette"], color=BLUE, linewidth=2,
            marker="o", markersize=7)
    best = k_search.loc[k_search["k"] == chosen_k, "silhouette"].iloc[0]
    ax.annotate(f"chosen k = {chosen_k}\nsilhouette {best:.3f}", (chosen_k, best),
                textcoords="offset points", xytext=(10, 4), fontsize=8, color=INK)
    ax.text(0.98, 0.04, "grey: other four training partitions", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK_SECONDARY)
    ax.set_title("Mean silhouette (selection metric)", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("k", color=INK)
    ax.set_xticks(list(us.K_GRID))
    _style(ax)

    ax = axes[1]
    ax.plot(k_search["k"], k_search["inertia"], color=BLUE, linewidth=2,
            marker="o", markersize=7)
    ax.set_title("Inertia (diagnostic only)", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("k", color=INK)
    ax.set_xticks(list(us.K_GRID))
    _style(ax)
    fig.suptitle(f"K-means k search, primary training partition (fold {PRIMARY_FOLD})",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _highlight_grid(scores, groups, order, titles, suptitle, path,
                    centroid_scores=None, footnote=None) -> None:
    n = len(order)
    ncols = min(n, 4) if n != 5 else 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    lo = np.percentile(scores[:, :2], 0.5, axis=0)
    hi = np.percentile(scores[:, :2], 99.5, axis=0)
    pad = (hi - lo) * 0.05
    for ax, value, title in zip(axes.flat, order, titles):
        mask = groups == value
        ax.scatter(scores[~mask, 0], scores[~mask, 1], s=2, color=CONTEXT_GREY,
                   linewidths=0, rasterized=True)
        ax.scatter(scores[mask, 0], scores[mask, 1], s=3, color=BLUE, alpha=0.6,
                   linewidths=0, rasterized=True)
        if centroid_scores is not None:
            c = centroid_scores[value]
            ax.scatter([c[0]], [c[1]], s=70, marker="X", color=INK,
                       edgecolors="white", linewidths=1.5, zorder=5)
        ax.set_title(f"{title}\n(n = {int(mask.sum()):,})", fontsize=9, color=INK)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        _style(ax)
        ax.grid(False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("PC1", color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("PC2", color=INK)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, color=INK)
    if footnote:
        wrapped = textwrap.fill(footnote, width=int(30 * ncols))
        fig.text(0.01, 0.005, wrapped, fontsize=8, color=INK_SECONDARY, va="bottom")
    fig.tight_layout(rect=(0, 0.09 if footnote else 0, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_complete_case_k_search(search: pd.DataFrame, chosen_k: int, path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(search["k"], search["silhouette"], color=BLUE, linewidth=2,
            marker="o", markersize=7)
    chosen = search.loc[search["k"] == chosen_k, "silhouette"].iloc[0]
    ax.scatter([chosen_k], [chosen], color=ORANGE, s=90, zorder=3,
               label=f"selected k = {chosen_k} ({chosen:.3f})")
    ax.set_xticks(list(us.K_GRID))
    ax.set_xlabel("k", color=INK)
    ax.set_ylabel("Silhouette coefficient", color=INK)
    ax.set_title("Complete-case K-means search (training partition only)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_two_component_by_cluster(result: dict, path) -> None:
    k = result["chosen_k"]
    _highlight_grid(
        result["scores_tr"], result["clusters_tr"], list(range(k)),
        [f"Cluster {c}" for c in range(k)],
        "First two principal components, training hospitals, coloured by K-means cluster",
        path, centroid_scores=result["centroid_scores"],
        footnote="Axes clipped to the 0.5–99.5th percentile. X = cluster centroid "
                 "projected onto PC1/PC2. Clusters were fitted in all 7 dimensions.",
    )


def plot_two_component_by_bp_imputation(result: dict, path) -> None:
    _highlight_grid(
        result["scores_tr"], result["bp_missing_tr"], [False, True],
        ["Blood pressure observed", "Blood pressure imputed (training median)"],
        "First two principal components, training hospitals, by BP imputation",
        path,
        footnote="Rows whose blood pressure was imputed share one BP value, so they "
                 "fall on a line in PC space. This line is what cluster 1 largely "
                 "captures; see cluster_by_missingness.csv.",
    )


def plot_two_component_by_target(result: dict, path) -> None:
    labels = {1: "Immediate", 2: "Emergent", 3: "Urgent", 4: "Semi-urgent",
              5: "Non-urgent"}
    _highlight_grid(
        result["scores_tr"], result["y_tr"], list(labels),
        [f"IMMEDR {code}: {name}" for code, name in labels.items()],
        "First two principal components, training hospitals, by IMMEDR",
        path, footnote=POST_HOC_NOTE + " Axes clipped to the 0.5–99.5th percentile.",
    )


def plot_centroid_heatmap(centroids: pd.DataFrame, profiles: pd.DataFrame, path) -> None:
    train = profiles.loc[profiles["partition"] == "train"].set_index("cluster")
    values = centroids.to_numpy()
    limit = max(1.0, float(np.ceil(np.abs(values).max())))
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(centroids) + 1.8))
    image = ax.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        shown = round(float(value), 1) + 0.0  # avoid printing "-0.0"
        ax.text(j, i, f"{shown:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.65 * limit else INK)
    ax.set_xticks(range(values.shape[1]), centroids.columns, rotation=30, ha="right",
                  fontsize=8)
    ax.set_yticks(
        range(len(centroids)),
        [f"Cluster {c} ({train.loc[c, 'share']:.0%})" for c in centroids.index],
        fontsize=8,
    )
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("Centroid, SD from training mean", fontsize=8)
    bar.ax.tick_params(labelsize=8)
    ax.set_title("K-means centroids on standardised numeric features (training hospitals)",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Outputs ------------------------------------------------------------------


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_pipeline_artifact_provenance(
    previous: dict,
    artifact_names: list[str],
    hashes_before: dict[str, str],
    hashes_after: dict[str, str],
    generation: dict,
    generated_at: str,
) -> dict:
    """Keep per-artifact lineage while recording every output-writing run."""
    baseline = previous.get("baseline_provenance")
    if baseline is None:
        baseline = {
            key: previous[key] for key in _PROVENANCE_FIELDS if key in previous
        }
    if not baseline:
        baseline = dict(generation)

    previous_records = previous.get("artifact_records", {})
    records = {}
    changed = []
    unchanged = []
    for name in artifact_names:
        digest = hashes_after[name]
        old_record = previous_records.get(name)
        if old_record and old_record.get("sha256") == digest:
            artifact_generation = old_record["provenance"]
        elif hashes_before.get(name) == digest and baseline:
            artifact_generation = baseline
        else:
            artifact_generation = generation

        if hashes_before.get(name) == digest:
            unchanged.append(name)
        else:
            changed.append(name)
        records[name] = {
            "sha256": digest,
            "provenance": artifact_generation,
        }

    event = {
        "generated_at": generated_at,
        "source_commit": generation["source_commit"],
        "source_worktree_dirty": generation.get("source_worktree_dirty"),
        "dataset_sha256": generation["dataset_sha256"],
        "environment": {
            "platform": generation["platform"],
            "versions": generation["versions"],
        },
        "artifacts_written": list(artifact_names),
        "content_changed_artifacts": changed,
        "content_unchanged_artifacts": unchanged,
    }
    return {
        "artifacts": list(artifact_names),
        "baseline_provenance": baseline,
        "artifact_records": records,
        "generation_events": [*previous.get("generation_events", []), event],
    }


def write_outputs(result: dict, inputs, integrity: dict, raw_shape) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, text=True
    ).strip()
    source_worktree_dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=config.REPO_ROOT,
            text=True,
        ).strip()
    )
    metadata_path = OUTPUT_DIR / "metadata.json"
    previous_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    hashes_before = {
        name: _sha256_file(OUTPUT_DIR / name)
        for names in PIPELINE_ARTIFACTS.values()
        for name in names
        if (OUTPUT_DIR / name).is_file()
    }
    tables = {
        "pca_explained_variance.csv": result["explained"],
        "pca_loadings.csv": result["loadings"].reset_index(),
        "pca_complete_case_sensitivity.csv": result["sensitivity"],
        "kmeans_k_search.csv": result["k_search"],
        "kmeans_k_search_all_folds.csv": result["k_search_all"],
        "stability_across_folds.csv": result["stability"],
        "kmeans_seed_sensitivity.csv": result["seed_sensitivity"],
        "cluster_by_missingness.csv": result["cluster_by_missingness"],
        "kmeans_complete_case_k_search.csv": result["complete_case_search"],
        "kmeans_complete_case_sensitivity.csv": result["complete_case_clusters"],
        "kmeans_k_selection.csv": result["selection"],
        "kmeans_centroids_z.csv": result["centroids"].reset_index(),
        "cluster_profiles.csv": result["profiles"],
        "cluster_target_distribution_posthoc.csv": result["target_crosstab"],
    }
    for name, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / name, index=False, float_format="%.6f")

    plot_scree(result["explained"], OUTPUT_DIR / "pca_scree.png")
    plot_k_selection(result["k_search"], result["k_search_all"], result["chosen_k"],
                     OUTPUT_DIR / "kmeans_k_selection.png")
    plot_complete_case_k_search(
        result["complete_case_search"], result["complete_case_k"],
        OUTPUT_DIR / "kmeans_complete_case_k_search.png",
    )
    plot_two_component_by_cluster(result, OUTPUT_DIR / "pca_two_component_clusters.png")
    plot_two_component_by_target(result, OUTPUT_DIR / "pca_two_component_immedr_posthoc.png")
    plot_two_component_by_bp_imputation(
        result, OUTPUT_DIR / "pca_two_component_bp_imputation.png"
    )
    plot_centroid_heatmap(result["centroids"], result["profiles"],
                          OUTPUT_DIR / "kmeans_centroid_heatmap.png")

    primary = result["primary"]
    generation_environment = {
        "platform": platform.platform(),
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        },
    }
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "reproduction_command": REPRODUCTION_COMMAND,
        "analysis_type": "unsupervised; descriptive; no predictive-performance claim",
        "dataset": {
            "filename": integrity["filename"],
            "size_bytes": integrity["size_bytes"],
            "sha256": integrity["sha256"],
            "shape": list(raw_shape),
            "cohort_rows": inputs.n_rows,
            "cohort_hospitals": inputs.n_hospitals,
        },
        "features": list(us.NUMERIC_COLUMNS),
        "target_used_in_fit": False,
        "preprocessing": "SimpleImputer(median) -> StandardScaler, fitted on training hospitals",
        "partition": {
            "splitter": "StratifiedGroupKFold (shared Part 2/3 split)",
            "groups": "HOSPCODE",
            "seed": config.RANDOM_STATE,
            "primary_fold": PRIMARY_FOLD,
            "train_rows": result["n_train"],
            "train_hospitals": len(primary.train_hospitals),
            "heldout_rows": result["n_heldout"],
            "heldout_hospitals": len(primary.test_hospitals),
            "note": "StratifiedGroupKFold stratifies on IMMEDR to balance folds; "
                    "the target influences only which hospitals are held out, "
                    "never any fitted parameter.",
        },
        "kmeans": {
            "k_grid": list(us.K_GRID),
            "n_init": us.KMEANS_N_INIT,
            "random_state": config.RANDOM_STATE,
            "selection_rule": us.K_SELECTION_RULE,
            "chosen_k": result["chosen_k"],
        },
        "complete_case_sensitivity": {
            "row_selection": "drop rows with any missing numeric feature from primary outer-fold training rows before preprocessing",
            "training_rows": result["complete_case_fit"].n_training_rows,
            "complete_case_rows": len(result["complete_case_fit"].row_indices),
            "imputation": "not used; all selected complete-case rows have observed values",
            "scaler": "StandardScaler fitted on complete-case training rows only",
            "pca": "full-rank PCA fitted on scaled complete-case training rows only",
            "kmeans_k_grid": list(us.K_GRID),
            "kmeans_n_init": us.KMEANS_N_INIT,
            "kmeans_random_state": config.RANDOM_STATE,
            "selection_rule": us.K_SELECTION_RULE,
            "selected_k": result["complete_case_k"],
            "selected_silhouette": result["complete_case_selected_silhouette"],
            "fitting_partition": "primary outer-fold training hospitals only; no held-out rows or target values used",
        },
    }
    previous_provenance = previous_metadata.get("artifact_provenance", {})
    metadata["artifact_provenance"] = {}
    for pipeline, context in (
        (
            "primary_imputed_data",
            "Generated by scripts.run_pca_kmeans from the verified dataset.",
        ),
        (
            "complete_case_sensitivity",
            "Generated by scripts.run_pca_kmeans using independently fitted "
            "complete-case scaling, PCA, and K-means.",
        ),
    ):
        generation = {
            "generation_context": context,
            "source_commit": source_commit,
            "dataset_sha256": integrity["sha256"],
            "random_state": config.RANDOM_STATE,
            "kmeans_n_init": us.KMEANS_N_INIT,
            "source_worktree_dirty": source_worktree_dirty,
            **generation_environment,
        }
        hashes_after = {
            name: _sha256_file(OUTPUT_DIR / name)
            for name in PIPELINE_ARTIFACTS[pipeline]
        }
        metadata["artifact_provenance"][pipeline] = (
            update_pipeline_artifact_provenance(
                previous_provenance.get(pipeline, {}),
                PIPELINE_ARTIFACTS[pipeline],
                hashes_before,
                hashes_after,
                generation,
                generated_at,
            )
        )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    data_path = config.resolve_dataset_path()
    raw = dataset.load_raw_dataset(path=data_path, verify=True, expect_shape=True)
    integrity = dataset.verify_dataset(data_path)
    inputs = prepare_modelling_inputs(target.select_modelling_population(raw))
    result = run_analysis(inputs)
    write_outputs(result, inputs, integrity, raw.shape)
    print(result["explained"].round(4).to_string(index=False))
    print(result["k_search"].round(4).to_string(index=False))
    print(result["stability"].round(4).to_string(index=False))
    print(result["seed_sensitivity"].round(4).to_string(index=False))
    print(result["cluster_by_missingness"].round(4).to_string(index=False))
    print(result["complete_case_clusters"].round(4).T.to_string())
    print(result["selection"].drop(columns=["rule"]).T.to_string())
    print(f"Wrote outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
