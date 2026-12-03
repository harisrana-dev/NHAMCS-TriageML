import numpy as np
import pytest

from scripts.part3_consolidation import build_consolidation_tables


@pytest.fixture(scope="module")
def tables():
    return build_consolidation_tables()


def test_comparison_keeps_fold_means_separate_from_pooled_oof(tables):
    comparison = tables.comparison
    evaluated = comparison.loc[comparison["status"] == "evaluated"]
    assert len(comparison) == 18
    assert len(evaluated) == 13
    assert len(tables.pooled_per_class) == 65
    assert not (
        (tables.pooled_per_class["model"] == "xgboost")
        & (tables.pooled_per_class["condition"] == "no_rfv")
    ).any()

    gaussian_no_rfv = comparison.loc[
        (comparison["model"] == "gaussian_nb")
        & (comparison["condition"] == "no_rfv")
    ].iloc[0]
    assert gaussian_no_rfv["fold_macro_f1_mean"] == pytest.approx(0.0987)
    assert gaussian_no_rfv["pooled_oof_macro_f1"] == pytest.approx(0.1106)
    assert gaussian_no_rfv["fold_accuracy_mean"] == pytest.approx(0.1151)
    assert gaussian_no_rfv["pooled_oof_accuracy"] == pytest.approx(0.1153)


def test_part3_summary_uses_sample_sd_and_marks_unrun_xgboost_condition(tables):
    comparison = tables.comparison
    forest_full = comparison.loc[
        (comparison["model"] == "random_forest")
        & (comparison["condition"] == "full")
    ].iloc[0]
    assert forest_full["fold_macro_f1_mean"] == pytest.approx(0.3335221646)
    assert forest_full["fold_macro_f1_sd"] == pytest.approx(0.01148110369)

    xgboost_no_rfv = comparison.loc[
        (comparison["model"] == "xgboost")
        & (comparison["condition"] == "no_rfv")
    ].iloc[0]
    assert xgboost_no_rfv["status"] == "not_evaluated"
    assert np.isnan(xgboost_no_rfv["fold_macro_f1_mean"])
    assert np.isnan(xgboost_no_rfv["pooled_oof_macro_f1"])
    assert "no no-RFV run" in xgboost_no_rfv["availability_note"]

    elastic_net_full = comparison.loc[
        (comparison["model"] == "elastic_net_logistic")
        & (comparison["condition"] == "full")
    ].iloc[0]
    assert elastic_net_full["full_condition_rank"] == 1
