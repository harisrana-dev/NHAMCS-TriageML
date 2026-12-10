"""Part 4 unsupervised analysis: numeric-only PCA and K-means.

Design contract
---------------
* **Inputs are the seven engineered numeric measurements only**
  (:data:`src.preprocessing.features.NUMERIC`). Binary method flags,
  categorical codes and reason-for-visit are not used: Euclidean distance on
  one-hot or 0/1 columns is not a meaningful dissimilarity, and mixing them with
  standardised measurements is the mixed-type problem documented in
  ``docs/pca_kmeans_analysis.md``.
* **The target never enters a fit.** Every fitting function here accepts ``X``
  only and has no ``y`` parameter. :func:`numeric_matrix` refuses any column
  outside the numeric register, so ``IMMEDR`` cannot be passed in by mistake.
  The target appears only in :func:`target_by_cluster`, which is a post-hoc
  descriptive crosstab computed *after* clusters are fixed.
* **Fitted on training hospitals only.** Imputation medians, scaling moments,
  principal axes and centroids are learned on the training partition of a
  hospital-grouped split, then applied unchanged to held-out hospitals.
* **K is chosen by a pre-declared rule** (:data:`K_GRID`,
  :func:`select_k`): maximise mean silhouette on the training partition, ties
  to the smaller k.

Nothing in this module produces or supports a predictive-performance claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import features as ft

#: The only columns this analysis may see.
NUMERIC_COLUMNS: tuple[str, ...] = tuple(ft.NUMERIC)

#: Pre-declared K-means search grid. Declared before any clustering was run.
K_GRID: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)

#: K-means restarts per k. Fixed so the result is reproducible with the seed.
KMEANS_N_INIT = 10

#: Selection rule, stated in words for the artifacts and the notebook.
K_SELECTION_RULE = (
    "Choose the k in {2,...,8} with the highest mean silhouette coefficient "
    "(Euclidean, standardised numeric features, full training partition, no "
    "subsampling). Ties at 4 decimal places go to the smaller k. Inertia and "
    "Davies-Bouldin are reported as secondary diagnostics and are not used "
    "for selection."
)


def numeric_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Return the seven numeric measurements, refusing anything else.

    Raises if any numeric column is absent. Extra columns in ``X`` are dropped,
    but the target and hospital identifiers are rejected outright so that a
    caller cannot hand the full population frame to a fitting function.
    """
    forbidden = sorted(
        set(X.columns) & ({ft.TARGET} | set(ft.HOSPITAL_IDENTIFIERS))
    )
    if forbidden:
        raise ValueError(
            f"Target/identifier columns must not reach the unsupervised fit: "
            f"{forbidden}"
        )
    missing = [column for column in NUMERIC_COLUMNS if column not in X.columns]
    if missing:
        raise KeyError(f"Numeric columns missing from X: {missing}")
    return X.loc[:, list(NUMERIC_COLUMNS)].astype(float)


def build_preprocessor() -> Pipeline:
    """Median imputation then standardisation, mirroring the Part 1 numeric block.

    The Part 1 block also appends missingness indicators. They are omitted here
    on purpose: they are binary, and this analysis is numeric-only.
    """
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )


@dataclass(frozen=True)
class PCAFit:
    preprocessor: Pipeline
    pca: PCA

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.preprocessor.transform(numeric_matrix(X)))

    def standardised(self, X: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(numeric_matrix(X))


@dataclass(frozen=True)
class CompleteCasePCAFit:
    row_indices: pd.Index
    n_training_rows: int
    scaler: StandardScaler
    pca: PCA

    def standardised(self, X: pd.DataFrame) -> np.ndarray:
        numeric = numeric_matrix(X)
        if numeric.isna().any().any():
            raise ValueError("Complete-case transforms cannot contain missing values.")
        return self.scaler.transform(numeric)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.standardised(X))


def fit_pca(X_train: pd.DataFrame, random_state: int) -> PCAFit:
    """Fit imputer, scaler and a full-rank PCA on the training rows only."""
    numeric = numeric_matrix(X_train)
    preprocessor = build_preprocessor().fit(numeric)
    pca = PCA(n_components=len(NUMERIC_COLUMNS), random_state=random_state)
    pca.fit(preprocessor.transform(numeric))
    return PCAFit(preprocessor=preprocessor, pca=pca)


def fit_complete_case_pca(
    X_train: pd.DataFrame, random_state: int
) -> CompleteCasePCAFit:
    """Fit scaler and PCA independently on complete training rows only.

    Complete cases have no missing measurements, so no imputer is needed. Row
    selection happens before fitting either transformation.
    """
    numeric = numeric_matrix(X_train)
    complete = numeric.dropna(axis=0, how="any")
    if len(complete) < len(NUMERIC_COLUMNS):
        raise ValueError("Too few complete training rows to fit full-rank PCA.")
    scaler = StandardScaler().fit(complete)
    standardised = scaler.transform(complete)
    pca = PCA(n_components=len(NUMERIC_COLUMNS), random_state=random_state)
    pca.fit(standardised)
    return CompleteCasePCAFit(
        row_indices=complete.index,
        n_training_rows=len(numeric),
        scaler=scaler,
        pca=pca,
    )


def explained_variance_table(pca: PCA) -> pd.DataFrame:
    ratio = pca.explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(ratio))],
            "eigenvalue": pca.explained_variance_,
            "explained_variance_ratio": ratio,
            "cumulative_ratio": np.cumsum(ratio),
        }
    )


def loadings_table(pca: PCA) -> pd.DataFrame:
    """Component weights on each standardised feature (rows = features)."""
    return pd.DataFrame(
        pca.components_.T,
        index=pd.Index(NUMERIC_COLUMNS, name="feature"),
        columns=[f"PC{i + 1}" for i in range(pca.n_components_)],
    )


def heldout_explained_variance(fit: PCAFit, X_heldout: pd.DataFrame) -> pd.DataFrame:
    """Share of held-out (train-standardised) variance captured by train PCs.

    The held-out rows are imputed and scaled with *training* statistics, so
    their total variance need not equal the number of features. Each ratio is
    the variance of the held-out scores on that component divided by the total
    held-out variance.
    """
    Z = fit.standardised(X_heldout)
    scores = fit.pca.transform(Z)
    total = Z.var(axis=0, ddof=1).sum()
    ratio = scores.var(axis=0, ddof=1) / total
    return pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(ratio))],
            "heldout_explained_variance_ratio": ratio,
            "heldout_cumulative_ratio": np.cumsum(ratio),
        }
    )


def complete_case_sensitivity(
    reference: PCAFit, complete_case_fit: CompleteCasePCAFit
) -> pd.DataFrame:
    """Compare primary PCA axes with an independent complete-case refit."""
    rows = []
    for i in range(len(NUMERIC_COLUMNS)):
        cosine = float(
            abs(
                np.dot(
                    reference.pca.components_[i],
                    complete_case_fit.pca.components_[i],
                )
            )
        )
        rows.append(
            {
                "component": f"PC{i + 1}",
                "imputed_ratio": reference.pca.explained_variance_ratio_[i],
                "complete_case_ratio": complete_case_fit.pca.explained_variance_ratio_[i],
                "abs_cosine_between_axes": cosine,
                "complete_case_rows": len(complete_case_fit.row_indices),
                "imputed_rows": complete_case_fit.n_training_rows,
            }
        )
    return pd.DataFrame(rows)


# --- K-means ------------------------------------------------------------------


def make_kmeans(k: int, random_state: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=random_state)


def k_search(Z_train: np.ndarray, random_state: int) -> pd.DataFrame:
    """Fit K-means for every k in :data:`K_GRID` and record diagnostics.

    ``Z_train`` is the standardised training matrix. Clustering it directly is
    identical to clustering all seven principal-component scores, because a
    full-rank PCA is a rotation and preserves Euclidean distance.
    """
    rows = []
    for k in K_GRID:
        model = make_kmeans(k, random_state).fit(Z_train)
        labels = model.labels_
        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(Z_train, labels)),
                "inertia": float(model.inertia_),
                "davies_bouldin": float(davies_bouldin_score(Z_train, labels)),
                "smallest_cluster_n": int(sizes.min()),
                "smallest_cluster_share": float(sizes.min() / sizes.sum()),
            }
        )
    return pd.DataFrame(rows)


def select_k(search: pd.DataFrame) -> int:
    """Apply :data:`K_SELECTION_RULE` to a :func:`k_search` table."""
    rounded = search["silhouette"].round(4)
    best = rounded.max()
    return int(search.loc[rounded == best, "k"].min())


@dataclass(frozen=True)
class ClusterFit:
    k: int
    model: KMeans
    #: Maps raw K-means label -> stable cluster id ordered by training size.
    relabel: dict[int, int]

    def predict(self, Z: np.ndarray) -> np.ndarray:
        raw = self.model.predict(Z)
        return np.array([self.relabel[int(label)] for label in raw], dtype=int)


def fit_clusters(Z_train: np.ndarray, k: int, random_state: int) -> ClusterFit:
    """Fit the final K-means and relabel clusters 0..k-1 by descending size.

    Relabelling makes cluster ids stable to read: cluster 0 is always the
    largest training cluster. Ties in size break by raw label.
    """
    model = make_kmeans(k, random_state).fit(Z_train)
    sizes = np.bincount(model.labels_, minlength=k)
    order = sorted(range(k), key=lambda label: (-sizes[label], label))
    relabel = {raw: new for new, raw in enumerate(order)}
    return ClusterFit(k=k, model=model, relabel=relabel)


def centroid_table(fit: ClusterFit) -> pd.DataFrame:
    """Centroids in standardised (z) units, rows ordered by stable cluster id."""
    inverse = {new: raw for raw, new in fit.relabel.items()}
    centres = np.vstack([fit.model.cluster_centers_[inverse[c]] for c in range(fit.k)])
    return pd.DataFrame(
        centres,
        index=pd.Index(range(fit.k), name="cluster"),
        columns=list(NUMERIC_COLUMNS),
    )


def describe_centroid(row: pd.Series, threshold: float = 0.5, top: int = 3) -> str:
    """Mechanical feature-based descriptor, e.g. ``"pulse_bpm +1.3 SD"``.

    Lists up to ``top`` features whose centroid is at least ``threshold``
    standard deviations from the training mean. Deliberately names features,
    never clinical states.
    """
    notable = row[row.abs() >= threshold]
    if notable.empty:
        return f"all features within ±{threshold} SD of training mean"
    notable = notable.reindex(notable.abs().sort_values(ascending=False).index)
    parts = [f"{name} {value:+.1f} SD" for name, value in notable.head(top).items()]
    return "; ".join(parts)


def cluster_profiles(
    X: pd.DataFrame, clusters: np.ndarray, centroids: pd.DataFrame
) -> pd.DataFrame:
    """Per-cluster profile on the engineered numeric features, in original units.

    Medians and quartiles use **observed values only** (imputed cells are
    excluded), and the per-feature missing share is reported alongside, so the
    profile is not dominated by the imputed median.
    """
    numeric = numeric_matrix(X)
    rows = []
    n_total = len(numeric)
    for cluster in sorted(np.unique(clusters)):
        mask = clusters == cluster
        part = numeric.loc[mask]
        row: dict[str, object] = {
            "cluster": int(cluster),
            "n": int(mask.sum()),
            "share": float(mask.sum() / n_total),
            "descriptor": describe_centroid(centroids.loc[cluster]),
        }
        for column in NUMERIC_COLUMNS:
            observed = part[column].dropna()
            row[f"{column}_median"] = float(observed.median()) if len(observed) else np.nan
            row[f"{column}_q1"] = float(observed.quantile(0.25)) if len(observed) else np.nan
            row[f"{column}_q3"] = float(observed.quantile(0.75)) if len(observed) else np.nan
            row[f"{column}_missing_share"] = float(part[column].isna().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def target_by_cluster(clusters: np.ndarray, y: pd.Series) -> pd.DataFrame:
    """POST-HOC DESCRIPTIVE ONLY: IMMEDR distribution within each cluster.

    Called after clusters are fixed. Nothing computed here feeds back into any
    fit, selection or model. Returns long-form counts and within-cluster shares.
    """
    frame = pd.DataFrame({"cluster": np.asarray(clusters), ft.TARGET: np.asarray(y)})
    counts = (
        frame.groupby(["cluster", ft.TARGET]).size().rename("n").reset_index()
    )
    counts["share_within_cluster"] = counts["n"] / counts.groupby("cluster")[
        "n"
    ].transform("sum")
    return counts


def mean_silhouette(Z: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette on any partition; NaN when fewer than two clusters appear."""
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(silhouette_score(Z, labels))
