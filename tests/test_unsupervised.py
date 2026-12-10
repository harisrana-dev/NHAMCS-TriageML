"""Tests for the Part 4 PCA / K-means analysis (src/unsupervised.py).

Unit tests run on the synthetic schema in ``conftest.py``. The artifact tests
check the committed ``reports/pca_kmeans`` outputs for internal consistency;
they need no raw data.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import unsupervised as us
from src.preprocessing import features as ft
from scripts.run_pca_kmeans import update_pipeline_artifact_provenance

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "pca_kmeans"
SEED = 42


@pytest.fixture()
def split(synthetic_inputs):
    X = synthetic_inputs.X
    train = X.index[: int(len(X) * 0.75)]
    heldout = X.index[int(len(X) * 0.75):]
    return X.loc[train], X.loc[heldout], synthetic_inputs.y


# --- Leakage guards -----------------------------------------------------------


def test_numeric_matrix_keeps_only_the_seven_measurements(synthetic_inputs):
    numeric = us.numeric_matrix(synthetic_inputs.X)
    assert tuple(numeric.columns) == tuple(ft.NUMERIC)
    assert len(numeric.columns) == 7


@pytest.mark.parametrize("forbidden", ["IMMEDR", "HOSPCODE"])
def test_numeric_matrix_rejects_target_and_hospital_identifiers(
    synthetic_inputs, forbidden
):
    frame = synthetic_inputs.X.copy()
    frame[forbidden] = 1
    with pytest.raises(ValueError, match="must not reach"):
        us.numeric_matrix(frame)


def test_numeric_matrix_requires_every_numeric_column(synthetic_inputs):
    with pytest.raises(KeyError):
        us.numeric_matrix(synthetic_inputs.X.drop(columns=["pulse_bpm"]))


@pytest.mark.parametrize(
    "function",
    [
        us.fit_pca,
        us.fit_complete_case_pca,
        us.k_search,
        us.fit_clusters,
        us.complete_case_sensitivity,
        us.select_k,
    ],
)
def test_fitting_functions_cannot_receive_a_target(function):
    parameters = set(inspect.signature(function).parameters)
    assert not parameters & {"y", "target", "labels", ft.TARGET}


# --- PCA ----------------------------------------------------------------------


def test_pca_statistics_come_from_training_rows_only(split):
    X_train, X_heldout, _ = split
    fit = us.fit_pca(X_train, random_state=SEED)
    train_numeric = us.numeric_matrix(X_train)
    imputer = fit.preprocessor.named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_, train_numeric.median().to_numpy())

    # Perturbing held-out rows must not change any fitted parameter.
    perturbed = X_heldout.copy()
    perturbed["pulse_bpm"] = 999.0
    refit = us.fit_pca(X_train, random_state=SEED)
    np.testing.assert_allclose(refit.pca.components_, fit.pca.components_)
    assert np.isfinite(fit.transform(perturbed)).all()


def test_explained_variance_tables_are_complete(split):
    X_train, X_heldout, _ = split
    fit = us.fit_pca(X_train, random_state=SEED)
    table = us.explained_variance_table(fit.pca)
    assert len(table) == 7
    assert table["cumulative_ratio"].iloc[-1] == pytest.approx(1.0)
    assert table["explained_variance_ratio"].is_monotonic_decreasing
    heldout = us.heldout_explained_variance(fit, X_heldout)
    assert heldout["heldout_cumulative_ratio"].iloc[-1] == pytest.approx(1.0)
    loadings = us.loadings_table(fit.pca)
    assert list(loadings.index) == list(ft.NUMERIC)
    np.testing.assert_allclose(np.linalg.norm(loadings.to_numpy(), axis=0), 1.0)


def test_complete_case_sensitivity_drops_rows_with_any_missing_value(split):
    X_train, _, _ = split
    X_train = X_train.copy()
    X_train.iloc[:5, X_train.columns.get_loc("bp_systolic")] = np.nan
    fit = us.fit_pca(X_train, random_state=SEED)
    complete_fit = us.fit_complete_case_pca(X_train, random_state=SEED)
    table = us.complete_case_sensitivity(fit, complete_fit)
    assert (table["complete_case_rows"] == len(X_train) - 5).all()
    assert table["abs_cosine_between_axes"].between(0, 1 + 1e-9).all()


def test_complete_case_rows_are_selected_before_independent_preprocessing(split):
    X_train, _, _ = split
    X_train = X_train.copy()
    X_train.iloc[0, X_train.columns.get_loc("pulse_bpm")] = np.nan
    X_train.iloc[1, X_train.columns.get_loc("bp_systolic")] = np.nan

    raw_numeric = us.numeric_matrix(X_train)
    expected_complete = raw_numeric.dropna(axis=0, how="any")
    complete_fit = us.fit_complete_case_pca(X_train, random_state=SEED)

    pd.testing.assert_index_equal(complete_fit.row_indices, expected_complete.index)
    assert complete_fit.n_training_rows == len(X_train)
    assert not expected_complete.isna().any().any()
    np.testing.assert_allclose(complete_fit.scaler.mean_, expected_complete.mean())
    np.testing.assert_allclose(
        complete_fit.scaler.scale_, expected_complete.std(ddof=0), rtol=1e-10
    )
    np.testing.assert_allclose(
        complete_fit.pca.components_,
        us.PCA(n_components=len(us.NUMERIC_COLUMNS), random_state=SEED)
        .fit(complete_fit.scaler.transform(expected_complete))
        .components_,
    )


def test_complete_case_transform_does_not_reuse_primary_fit(split):
    X_train, _, _ = split
    X_train = X_train.copy()
    X_train.iloc[0, X_train.columns.get_loc("pulse_bpm")] = np.nan
    X_train.iloc[1, X_train.columns.get_loc("bp_systolic")] = np.nan
    primary_fit = us.fit_pca(X_train, random_state=SEED)
    complete_fit = us.fit_complete_case_pca(X_train, random_state=SEED)
    complete = us.numeric_matrix(X_train).loc[complete_fit.row_indices]

    assert not hasattr(complete_fit, "preprocessor")
    assert not np.allclose(
        primary_fit.preprocessor.named_steps["scale"].mean_, complete_fit.scaler.mean_
    )
    primary_scaled = primary_fit.standardised(complete)
    complete_scaled = complete_fit.standardised(complete)
    assert not np.allclose(primary_scaled, complete_scaled)
    assert not np.allclose(primary_fit.pca.components_, complete_fit.pca.components_)
    assert np.isfinite(complete_fit.transform(complete)).all()
    with pytest.raises(ValueError, match="cannot contain missing"):
        complete_fit.standardised(X_train)


def test_complete_case_fit_is_limited_to_primary_training_partition(
    synthetic_inputs, monkeypatch
):
    from scripts import run_pca_kmeans
    from src.evaluation.splits import make_grouped_folds

    first_fold = make_grouped_folds(
        synthetic_inputs.y, synthetic_inputs.groups, random_state=SEED
    )[0]
    synthetic_inputs.X.loc[synthetic_inputs.X.index[::5], "pulse_bpm"] = np.nan
    synthetic_inputs.X.loc[synthetic_inputs.X.index[::7], "bp_systolic"] = np.nan
    expected_train = synthetic_inputs.X.index[first_fold.train_positions]
    heldout = synthetic_inputs.X.index[first_fold.test_positions]
    original_fit = us.fit_complete_case_pca
    observed = []

    def capture_training_rows(X_train, random_state):
        pd.testing.assert_index_equal(X_train.index, expected_train)
        assert X_train.index.intersection(heldout).empty
        observed.append(X_train.index.copy())
        return original_fit(X_train, random_state)

    monkeypatch.setattr(us, "fit_complete_case_pca", capture_training_rows)
    result = run_pca_kmeans.run_analysis(synthetic_inputs, random_state=SEED)

    assert len(observed) == 1
    assert set(result["complete_case_indices"]).issubset(set(expected_train))
    assert set(result["complete_case_indices"]).isdisjoint(set(heldout))


# --- K-means ------------------------------------------------------------------


def test_select_k_takes_highest_silhouette_and_breaks_ties_to_smaller_k():
    search = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.2, 0.31, 0.30]})
    assert us.select_k(search) == 3
    tied = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.25, 0.31, 0.31000001]})
    assert us.select_k(tied) == 3


def test_k_grid_is_the_pre_declared_range():
    assert us.K_GRID == (2, 3, 4, 5, 6, 7, 8)
    assert "silhouette" in us.K_SELECTION_RULE


def test_k_search_covers_the_grid_and_is_deterministic(split):
    X_train, _, _ = split
    Z = us.fit_pca(X_train, random_state=SEED).standardised(X_train)
    first = us.k_search(Z, random_state=SEED)
    second = us.k_search(Z, random_state=SEED)
    assert first["k"].tolist() == list(us.K_GRID)
    pd.testing.assert_frame_equal(first, second)


def test_clusters_are_relabelled_by_descending_training_size(split):
    X_train, _, _ = split
    Z = us.fit_pca(X_train, random_state=SEED).standardised(X_train)
    fit = us.fit_clusters(Z, 3, random_state=SEED)
    sizes = np.bincount(fit.predict(Z), minlength=3)
    assert list(sizes) == sorted(sizes, reverse=True)
    centroids = us.centroid_table(fit)
    assert list(centroids.index) == [0, 1, 2]
    assert list(centroids.columns) == list(ft.NUMERIC)


def test_descriptor_names_features_not_clinical_states():
    row = pd.Series({"pulse_bpm": 1.6, "resp_rate": -0.7, "temp_f": 0.1})
    assert us.describe_centroid(row) == "pulse_bpm +1.6 SD; resp_rate -0.7 SD"
    quiet = pd.Series({"pulse_bpm": 0.1, "resp_rate": -0.2})
    assert "within" in us.describe_centroid(quiet)


def test_profiles_use_observed_values_and_report_missing_share():
    X = pd.DataFrame({column: [1.0, 2.0, 3.0, np.nan] for column in ft.NUMERIC})
    clusters = np.array([0, 0, 0, 0])
    centroids = pd.DataFrame(0.0, index=[0], columns=list(ft.NUMERIC))
    profile = us.cluster_profiles(X, clusters, centroids).iloc[0]
    assert profile["pulse_bpm_median"] == 2.0  # not pulled toward an imputed value
    assert profile["pulse_bpm_missing_share"] == 0.25
    assert profile["share"] == 1.0


def test_target_by_cluster_is_descriptive_shares(split):
    X_train, _, y = split
    Z = us.fit_pca(X_train, random_state=SEED).standardised(X_train)
    clusters = us.fit_clusters(Z, 2, random_state=SEED).predict(Z)
    table = us.target_by_cluster(clusters, y.loc[X_train.index])
    sums = table.groupby("cluster")["share_within_cluster"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0)
    assert table["n"].sum() == len(X_train)


def test_target_permutation_cannot_change_the_clustering(split):
    """IMMEDR enters only after fitting, so permuting it changes nothing upstream."""
    X_train, _, y = split
    Z = us.fit_pca(X_train, random_state=SEED).standardised(X_train)
    clusters = us.fit_clusters(Z, 2, random_state=SEED).predict(Z)
    permuted = y.loc[X_train.index].sample(frac=1, random_state=0)
    Z_again = us.fit_pca(X_train, random_state=SEED).standardised(X_train)
    np.testing.assert_array_equal(
        clusters, us.fit_clusters(Z_again, 2, random_state=SEED).predict(Z_again)
    )
    assert len(us.target_by_cluster(clusters, permuted)) > 0


# --- Committed artifacts ------------------------------------------------------


@pytest.fixture(scope="module")
def report():
    if not (REPORT_DIR / "metadata.json").exists():
        pytest.skip("reports/pca_kmeans has not been generated")
    return REPORT_DIR


def test_committed_figures_exist(report):
    for name in (
        "pca_scree.png",
        "pca_two_component_clusters.png",
        "pca_two_component_immedr_posthoc.png",
        "pca_two_component_bp_imputation.png",
        "kmeans_k_selection.png",
        "kmeans_complete_case_k_search.png",
        "kmeans_centroid_heatmap.png",
    ):
        assert (report / name).stat().st_size > 0, name


def test_committed_k_choice_follows_the_declared_rule(report):
    search = pd.read_csv(report / "kmeans_k_search.csv")
    selection = pd.read_csv(report / "kmeans_k_selection.csv").iloc[0]
    assert search["k"].tolist() == list(us.K_GRID)
    assert int(selection["chosen_k"]) == us.select_k(search)
    metadata = json.loads((report / "metadata.json").read_text())
    assert metadata["target_used_in_fit"] is False
    assert metadata["kmeans"]["chosen_k"] == int(selection["chosen_k"])
    assert metadata["features"] == list(ft.NUMERIC)


def test_committed_complete_case_artifacts_match_independent_selection(report):
    search = pd.read_csv(report / "kmeans_complete_case_k_search.csv")
    sensitivity = pd.read_csv(report / "kmeans_complete_case_sensitivity.csv")
    pca_sensitivity = pd.read_csv(report / "pca_complete_case_sensitivity.csv")
    metadata = json.loads((report / "metadata.json").read_text())
    config = metadata["complete_case_sensitivity"]
    selected = sensitivity.loc[
        sensitivity["role"] == "rule-selected on complete cases"
    ].iloc[0]
    search_row = search.loc[search["k"] == us.select_k(search)].iloc[0]

    assert len(search) == len(us.K_GRID)
    assert int(config["selected_k"]) == us.select_k(search)
    assert int(selected["k"]) == int(config["selected_k"])
    assert int(selected["complete_case_selected_k"]) == int(config["selected_k"])
    assert selected["complete_case_selected_silhouette"] == pytest.approx(
        search_row["silhouette"], abs=1e-6
    )
    assert int(config["complete_case_rows"]) == int(selected["complete_case_rows"])
    assert config["imputation"].startswith("not used")
    assert "complete-case training rows only" in config["scaler"]
    assert "complete-case training rows only" in config["pca"]
    assert len(pca_sensitivity) == len(us.NUMERIC_COLUMNS)
    assert (pca_sensitivity["complete_case_rows"] == config["complete_case_rows"]).all()


def test_artifact_provenance_is_separated_by_pipeline(report):
    metadata = json.loads((report / "metadata.json").read_text())
    provenance = metadata["artifact_provenance"]
    primary = provenance["primary_imputed_data"]
    complete_case = provenance["complete_case_sensitivity"]

    for pipeline in (primary, complete_case):
        assert pipeline["baseline_provenance"]["dataset_sha256"] == metadata[
            "dataset"
        ]["sha256"]
        assert pipeline["baseline_provenance"]["random_state"] == metadata[
            "partition"
        ]["seed"]
        assert pipeline["baseline_provenance"]["kmeans_n_init"] == metadata[
            "kmeans"
        ]["n_init"]
        assert all(
            pipeline["artifact_records"][name]["sha256"]
            == hashlib.sha256((report / name).read_bytes()).hexdigest()
            for name in pipeline["artifacts"]
        )
        assert all(
            pipeline["artifact_records"][name]["provenance"]["dataset_sha256"]
            == metadata["dataset"]["sha256"]
            for name in pipeline["artifacts"]
        )
        assert isinstance(pipeline["generation_events"], list)
    assert set(primary["artifacts"]).isdisjoint(complete_case["artifacts"])
    assert complete_case["baseline_provenance"]["random_state"] == metadata[
        "complete_case_sensitivity"
    ]["kmeans_random_state"]


def test_unchanged_artifact_keeps_historical_provenance():
    historical = {
        "generation_context": "recorded historical generation",
        "source_commit": "historical-sha",
        "dataset_sha256": "dataset-hash",
        "random_state": 42,
        "kmeans_n_init": 10,
        "platform": "historical-platform",
        "versions": {"python": "historical-version"},
    }
    current = {
        "generation_context": "current rerun",
        "source_commit": "current-sha",
        "dataset_sha256": "dataset-hash",
        "random_state": 42,
        "kmeans_n_init": 10,
        "platform": "current-platform",
        "versions": {"python": "current-version"},
    }

    updated = update_pipeline_artifact_provenance(
        previous=historical,
        artifact_names=["primary.csv"],
        hashes_before={"primary.csv": "same-hash"},
        hashes_after={"primary.csv": "same-hash"},
        generation=current,
        generated_at="2026-12-07T00:00:00Z",
    )

    assert updated["baseline_provenance"] == historical
    assert updated["artifact_records"]["primary.csv"] == {
        "sha256": "same-hash",
        "provenance": historical,
    }
    event = updated["generation_events"][-1]
    assert event["generation"]["platform"] == "current-platform"
    assert event["generation"]["source_commit"] == "current-sha"
    assert event["content_unchanged_artifacts"] == ["primary.csv"]
    assert event["content_changed_artifacts"] == []


def test_changed_artifact_gets_new_generation_without_rewriting_history():
    historical = {
        "generation_context": "recorded historical generation",
        "source_commit": "historical-sha",
        "dataset_sha256": "dataset-hash",
        "random_state": 42,
        "kmeans_n_init": 10,
        "platform": "historical-platform",
        "versions": {"python": "historical-version"},
    }
    current = {
        "generation_context": "current regeneration",
        "source_commit": "current-sha",
        "dataset_sha256": "dataset-hash",
        "random_state": 42,
        "kmeans_n_init": 10,
        "platform": "current-platform",
        "versions": {"python": "current-version"},
    }
    previous = {
        "baseline_provenance": historical,
        "artifact_records": {
            "primary.csv": {
                "sha256": "old-hash",
                "provenance": historical,
            }
        },
        "generation_events": [],
    }

    updated = update_pipeline_artifact_provenance(
        previous=previous,
        artifact_names=["primary.csv"],
        hashes_before={"primary.csv": "old-hash"},
        hashes_after={"primary.csv": "new-hash"},
        generation=current,
        generated_at="2026-12-07T00:00:00Z",
    )

    assert updated["baseline_provenance"] == historical
    assert updated["artifact_records"]["primary.csv"] == {
        "sha256": "new-hash",
        "provenance": current,
    }
    event = updated["generation_events"][-1]
    assert event["content_changed_artifacts"] == ["primary.csv"]
    assert event["content_unchanged_artifacts"] == []


def test_committed_target_table_is_labelled_post_hoc(report):
    table = pd.read_csv(report / "cluster_target_distribution_posthoc.csv")
    assert (table["analysis_type"] == "post_hoc_descriptive").all()
    sums = table.groupby(["partition", "cluster"])["share_within_cluster"].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-5)


def test_committed_profiles_partition_the_cohort(report):
    profiles = pd.read_csv(report / "cluster_profiles.csv")
    metadata = json.loads((report / "metadata.json").read_text())
    by_partition = profiles.groupby("partition")["n"].sum()
    assert by_partition["train"] == metadata["partition"]["train_rows"]
    assert by_partition["heldout"] == metadata["partition"]["heldout_rows"]
    assert by_partition.sum() == metadata["dataset"]["cohort_rows"]
