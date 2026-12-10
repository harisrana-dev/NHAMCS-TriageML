"""Tests for the reproducible Issue #19 comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.issue19_comparison import (
    _assert_close,
    build_paired_fold_comparison,
    generate_issue19_outputs,
)


def test_metric_validation_allows_matching_unavailable_values():
    _assert_close(float("nan"), float("nan"), "unavailable ROC-AUC")
    with pytest.raises(ValueError, match="differs between source artifacts"):
        _assert_close(0.5, float("nan"), "unavailable ROC-AUC")


def test_paired_fold_comparison_uses_common_folds_and_sample_sd():
    winner = pd.DataFrame(
        {
            "fold": [0, 1, 2, 3, 4],
            "macro_f1": [0.30, 0.31, 0.32, 0.33, 0.34],
        }
    )
    mlp = pd.DataFrame(
        {
            "seed": [42] * 5 + [43] * 5 + [44] * 5,
            "fold": [0, 1, 2, 3, 4] * 3,
            "macro_f1": [
                0.20, 0.22, 0.24, 0.26, 0.28,
                0.21, 0.23, 0.25, 0.27, 0.29,
                0.22, 0.24, 0.26, 0.28, 0.30,
            ],
        }
    )

    paired, summary, across_seed = build_paired_fold_comparison(
        winner,
        mlp,
        winner_model="elastic_net_logistic",
    )

    assert len(paired) == 15
    assert paired.groupby("seed")["fold"].nunique().eq(5).all()
    seed_42 = summary.loc[summary["seed"].eq(42)].iloc[0]
    expected = mlp.loc[mlp["seed"].eq(42), "macro_f1"].to_numpy() - winner[
        "macro_f1"
    ].to_numpy()
    assert seed_42["mean_paired_difference"] == pytest.approx(expected.mean())
    assert seed_42["sample_sd_paired_difference_folds"] == pytest.approx(
        expected.std(ddof=1)
    )
    assert across_seed.iloc[0]["n_training_seeds"] == 3
    assert across_seed.iloc[0]["n_outer_folds_per_seed"] == 5


def test_paired_fold_comparison_rejects_missing_fold():
    winner = pd.DataFrame(
        {"fold": [0, 1, 2, 3, 4], "macro_f1": [0.2] * 5}
    )
    mlp = pd.DataFrame(
        {"seed": [42] * 4, "fold": [0, 1, 2, 3], "macro_f1": [0.1] * 4}
    )
    with pytest.raises(ValueError, match="five outer folds"):
        build_paired_fold_comparison(
            winner,
            mlp,
            winner_model="elastic_net_logistic",
        )


def test_committed_artifacts_generate_complete_comparison(tmp_path):
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    results = generate_issue19_outputs(reports_dir, tmp_path)

    assert results["winner"] == "elastic_net_logistic"
    assert len(results["paired"]) == 15
    assert results["master"]["is_part3_winner"].sum() == 1
    assert results["paired"]["difference_mlp_minus_winner"].lt(0).all()
    assert len(results["figures"]) == 5
    assert results["class_metrics"].groupby("model")["class"].nunique().eq(5).all()

    expected_files = {
        "master_comparison.csv",
        "paired_fold_comparison.csv",
        "paired_fold_summary.csv",
        "paired_seed_summary.csv",
        "mlp_seed_summary.csv",
        "mlp_across_seed_summary.csv",
        "class_metrics_comparison.csv",
    }
    assert expected_files.issubset(
        {path.name for path in tmp_path.iterdir() if path.is_file()}
    )
    assert all(path.is_file() and path.stat().st_size > 0 for path in results["figures"])
