"""Focused tests for the raw-source interpretation helpers."""

import numpy as np
import pandas as pd
import pytest

from scripts.run_interpretability import (
    SOURCE_FEATURE_GROUPS,
    permute_source_group,
    validate_feature_groups,
)
from src.preprocessing import features as ft


def test_source_feature_groups_cover_register_once():
    validate_feature_groups()
    flattened = [
        feature
        for features in SOURCE_FEATURE_GROUPS.values()
        for feature in features
    ]
    assert len(flattened) == len(set(flattened)) == len(ft.FEATURES)
    assert SOURCE_FEATURE_GROUPS["PULSE"] == (
        "pulse_bpm",
        "pulse_measured_by_doppler",
    )
    assert SOURCE_FEATURE_GROUPS["BPDIAS"] == (
        "bp_diastolic",
        "bp_diastolic_palpated_or_doppler",
    )


def test_group_permutation_keeps_linked_engineered_features_together():
    frame = pd.DataFrame(
        {
            "pulse_bpm": [61, 82, np.nan],
            "pulse_measured_by_doppler": [0, 0, 1],
            "unrelated": ["a", "b", "c"],
        }
    )
    result = permute_source_group(
        frame,
        SOURCE_FEATURE_GROUPS["PULSE"],
        np.array([2, 0, 1]),
    )
    assert pd.isna(result.loc[0, "pulse_bpm"])
    assert result.loc[1, "pulse_bpm"] == 61
    assert result["pulse_measured_by_doppler"].tolist() == [1, 0, 0]
    assert result["unrelated"].tolist() == ["a", "b", "c"]
    assert frame["pulse_measured_by_doppler"].tolist() == [0, 0, 1]


@pytest.mark.parametrize(
    "permutation",
    [
        np.array([0, 0, 2]),
        np.array([0, 1]),
    ],
)
def test_group_permutation_rejects_invalid_row_indices(permutation):
    frame = pd.DataFrame({"pulse_bpm": [1, 2, 3]})
    with pytest.raises(ValueError):
        permute_source_group(frame, ("pulse_bpm",), permutation)
