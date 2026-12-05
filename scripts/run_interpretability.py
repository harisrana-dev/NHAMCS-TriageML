"""Reproduce fold-local interpretation artifacts for completed full-condition models."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src import config
from src.data import dataset, target
from src.evaluation.data import LABELS, ModellingInputs, prepare_modelling_inputs
from src.evaluation.logistic_models import make_logistic_spec
from src.evaluation.nested import inverse_frequency_weights
from src.evaluation.splits import make_grouped_folds
from src.preprocessing import features as ft
from src.preprocessing import sentinels as sn

OUTPUT_DIR = config.REPO_ROOT / "reports" / "interpretability"
N_REPEATS = 5
MIN_SUBGROUP_SIZE = 30

MODEL_SOURCES = {
    "random_forest": {
        "best_params": Path("reports/ensemble_nested/best_params.csv"),
        "oof_predictions": Path("reports/ensemble_nested/oof_predictions.csv"),
    },
    "adaboost": {
        "best_params": Path("reports/ensemble_nested/best_params.csv"),
        "oof_predictions": Path("reports/ensemble_nested/oof_predictions.csv"),
    },
    "xgboost": {
        "best_params": Path("reports/xgboost_full/best_params.csv"),
        "oof_predictions": Path("reports/xgboost_full/oof_predictions.csv"),
    },
    "elastic_net_logistic": {
        "best_params": Path("reports/logistic_nested/best_params.csv"),
        "oof_predictions": Path("reports/logistic_nested/oof_predictions.csv"),
    },
    "ridge_logistic": {
        "best_params": Path("reports/logistic_nested/best_params.csv"),
        "oof_predictions": Path("reports/logistic_nested/oof_predictions.csv"),
    },
    "lasso_logistic": {
        "best_params": Path("reports/logistic_nested/best_params.csv"),
        "oof_predictions": Path("reports/logistic_nested/oof_predictions.csv"),
    },
}

SOURCE_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "ARRTIME": (sn.ARRIVAL_MINUTES,),
    "TEMPF": (sn.TEMP_F,),
    "PULSE": (sn.PULSE_BPM, sn.PULSE_METHOD),
    "RESPR": (sn.RESP_RATE,),
    "BPSYS": (sn.BP_SYSTOLIC,),
    "BPDIAS": (sn.BP_DIASTOLIC, sn.BP_DIASTOLIC_METHOD),
    "POPCT": (sn.SPO2_PCT,),
    "VMONTH": (sn.VISIT_MONTH,),
    "VDAYR": (sn.VISIT_DOW,),
    "RESIDNCE": (sn.PATIENT_RESIDENCE,),
    "ARREMS": (sn.ARRIVAL_BY_AMBULANCE,),
    "AMBTRANSFER": (sn.INTERFACILITY_TRANSFER,),
    "SEEN72": (sn.SEEN_WITHIN_72H,),
    "RFV13D": (sn.RFV_FEATURES[0],),
    "RFV23D": (sn.RFV_FEATURES[1],),
    "RFV33D": (sn.RFV_FEATURES[2],),
    "RFV43D": (sn.RFV_FEATURES[3],),
    "RFV53D": (sn.RFV_FEATURES[4],),
}

SUBGROUP_PROXIES = {
    "residence_category": sn.PATIENT_RESIDENCE,
    "arrival_mode": sn.ARRIVAL_BY_AMBULANCE,
}


def validate_feature_groups(
    groups: dict[str, tuple[str, ...]] = SOURCE_FEATURE_GROUPS,
) -> None:
    """Require a one-to-one mapping from every model input to a raw source."""
    flattened = [feature for features in groups.values() for feature in features]
    if len(flattened) != len(set(flattened)):
        raise ValueError("An engineered feature is mapped to multiple raw sources.")
    if set(flattened) != set(ft.FEATURES):
        raise ValueError(
            "Raw-source feature mapping does not cover the engineered register; "
            f"missing={sorted(set(ft.FEATURES) - set(flattened))}, "
            f"unexpected={sorted(set(flattened) - set(ft.FEATURES))}."
        )
    if set(groups) != set(ft.RAW_SOURCE_VARIABLES):
        raise ValueError("Raw-source mapping must cover the declared 18 variables.")


def permute_source_group(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    permutation: np.ndarray,
) -> pd.DataFrame:
    """Jointly permute engineered columns from one raw source variable."""
    if not feature_columns or not set(feature_columns).issubset(frame.columns):
        raise ValueError("Permutation group must name existing feature columns.")
    if permutation.ndim != 1 or len(permutation) != len(frame):
        raise ValueError("Permutation must contain one row position per input row.")
    if not np.array_equal(np.sort(permutation), np.arange(len(frame))):
        raise ValueError("Permutation must be a rearrangement of row positions.")
    permuted = frame.copy()
    permuted.loc[:, list(feature_columns)] = frame.iloc[permutation][
        list(feature_columns)
    ].to_numpy()
    return permuted


def macro_f1(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=list(LABELS),
            average="macro",
            zero_division=0,
        )
    )


def _read_model_outputs(model_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = MODEL_SOURCES[model_id]
    best = pd.read_csv(config.REPO_ROOT / sources["best_params"])
    best = best.loc[(best["model"] == model_id) & (best["condition"] == "full")]
    oof = pd.read_csv(config.REPO_ROOT / sources["oof_predictions"])
    oof = oof.loc[(oof["model"] == model_id) & (oof["condition"] == "full")]
    if best["fold"].duplicated().any() or set(best["fold"]) != set(range(5)):
        raise ValueError(f"{model_id} must have one selected parameter row per fold.")
    if oof["row_index"].duplicated().any() or len(oof) != 10_207:
        raise ValueError(f"{model_id} must have complete, exact-once OOF predictions.")
    return best.sort_values("fold"), oof.set_index("row_index")


def _estimator_factory(model_id: str) -> Callable[[], object]:
    if model_id == "random_forest":
        from src.evaluation.ensemble_models import make_ensemble_estimator

        return lambda: make_ensemble_estimator("random_forest")
    if model_id == "adaboost":
        from src.evaluation.ensemble_models import make_ensemble_estimator

        return lambda: make_ensemble_estimator("adaboost")
    if model_id == "xgboost":
        from scripts.run_xgboost import XGBoostUrgencyClassifier

        return lambda: XGBoostUrgencyClassifier(random_state=config.RANDOM_STATE)
    if model_id in {"elastic_net_logistic", "ridge_logistic", "lasso_logistic"}:
        return make_logistic_spec(model_id).estimator_factory
    raise KeyError(f"No estimator factory registered for {model_id!r}.")


def _fit_selected_model(
    inputs: ModellingInputs,
    model_id: str,
    fold_id: int,
    train_positions: np.ndarray,
    selected_row: pd.Series,
) -> Pipeline:
    estimator = _estimator_factory(model_id)()
    pipeline = ft.build_pipeline(estimator=estimator)
    params = json.loads(selected_row["best_params"])
    pipeline.set_params(**params)

    y_train = inputs.y.iloc[train_positions]
    fit_params = {}
    if selected_row["weight_policy"] == "inverse_frequency":
        fit_params["estimator__sample_weight"] = inverse_frequency_weights(y_train)
    elif selected_row["weight_policy"] != "none":
        raise ValueError(
            f"Unsupported weight policy for {model_id}, fold {fold_id}: "
            f"{selected_row['weight_policy']!r}."
        )
    pipeline.fit(inputs.X.iloc[train_positions], y_train, **fit_params)
    return pipeline


def _verify_oof_folds_and_predictions(
    inputs: ModellingInputs,
    fold_assignments: np.ndarray,
    predictions: np.ndarray,
    expected: pd.DataFrame,
    model_id: str,
) -> None:
    aligned = expected.loc[inputs.X.index]
    if not np.array_equal(aligned["fold"].to_numpy(), fold_assignments):
        raise ValueError(f"Saved outer-fold assignment differs for {model_id}.")
    if not np.array_equal(aligned["y_true"].to_numpy(), inputs.y.to_numpy()):
        raise ValueError(f"Saved OOF targets differ from the loaded cohort for {model_id}.")
    if not np.array_equal(aligned["y_pred"].to_numpy(), predictions):
        mismatch_count = int((aligned["y_pred"].to_numpy() != predictions).sum())
        raise RuntimeError(
            f"Refitted {model_id} predictions differ from saved OOF results on "
            f"{mismatch_count} of {len(predictions)} rows. Refusing to report "
            "importance for a non-reproduced model."
        )


def _permutation_rows(
    model_id: str,
    fold_id: int,
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_row: pd.Series,
) -> tuple[np.ndarray, list[dict]]:
    baseline_prediction = estimator.predict(X_test)
    baseline = macro_f1(y_test, baseline_prediction)
    rows = []
    fold_predictions = baseline_prediction
    for source_index, (raw_source, engineered) in enumerate(SOURCE_FEATURE_GROUPS.items()):
        scores = []
        rng = np.random.default_rng(
            config.RANDOM_STATE + fold_id * 10_000 + source_index
        )
        for _ in range(N_REPEATS):
            permutation = rng.permutation(len(X_test))
            permuted = permute_source_group(X_test, engineered, permutation)
            scores.append(baseline - macro_f1(y_test, estimator.predict(permuted)))
        rows.append(
            {
                "model": model_id,
                "condition": "full",
                "fold": fold_id,
                "selected_params": selected_row["best_params"],
                "weight_policy": selected_row["weight_policy"],
                "raw_source": raw_source,
                "engineered_features": ";".join(engineered),
                "baseline_macro_f1": baseline,
                "importance_mean": float(np.mean(scores)),
                "importance_std_repeats": float(np.std(scores, ddof=1)),
                "n_test": len(X_test),
                "n_repeats": N_REPEATS,
            }
        )
    return fold_predictions, rows


def _encoded_feature_sources(
    feature_names: np.ndarray,
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {source: [] for source in SOURCE_FEATURE_GROUPS}
    for index, name_value in enumerate(feature_names):
        name = str(name_value)
        matches = [
            source
            for source, engineered_features in SOURCE_FEATURE_GROUPS.items()
            if any(
                feature in name
                for feature in engineered_features
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Could not map transformed feature {name!r} to exactly one raw source."
            )
        groups[matches[0]].append(index)
    if any(not indices for indices in groups.values()):
        missing = [source for source, indices in groups.items() if not indices]
        raise ValueError(f"Transformed matrix has no columns for raw sources: {missing}.")
    return groups


def _tree_shap_rows(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    fold_id: int,
    selected_row: pd.Series,
) -> list[dict]:
    import xgboost

    preprocess = estimator.named_steps["preprocess"]
    model = estimator.named_steps["estimator"].model_
    transformed = preprocess.transform(X_test)
    feature_names = preprocess.get_feature_names_out()
    source_indices = _encoded_feature_sources(feature_names)
    contributions = model.get_booster().predict(
        xgboost.DMatrix(transformed),
        pred_contribs=True,
    )
    contributions = np.asarray(contributions)
    if contributions.ndim == 2:
        feature_contributions = contributions[:, :-1]
    elif contributions.ndim == 3:
        feature_contributions = contributions[:, :, :-1]
    else:
        raise ValueError(
            f"Unexpected XGBoost TreeSHAP output shape {contributions.shape}."
        )
    margins = np.asarray(model.predict(transformed, output_margin=True))
    if not np.allclose(
        contributions.sum(axis=-1),
        margins,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise RuntimeError("XGBoost TreeSHAP contributions fail the margin additivity check.")

    rows = []
    for raw_source, indices in source_indices.items():
        grouped = feature_contributions[..., indices].sum(axis=-1)
        rows.append(
            {
                "model": "xgboost",
                "condition": "full",
                "fold": fold_id,
                "selected_params": selected_row["best_params"],
                "weight_policy": selected_row["weight_policy"],
                "raw_source": raw_source,
                "engineered_features": ";".join(SOURCE_FEATURE_GROUPS[raw_source]),
                "mean_absolute_grouped_margin_contribution": float(
                    np.mean(np.abs(grouped))
                ),
                "n_test": len(X_test),
                "output_space": "raw_margin",
            }
        )
    return rows


def _subgroup_error_rows(
    inputs: ModellingInputs,
    oof_by_model: dict[str, pd.DataFrame],
) -> list[dict]:
    rows = []
    for model_id, oof in oof_by_model.items():
        aligned = oof.loc[inputs.X.index]
        y_true = aligned["y_true"].to_numpy()
        y_pred = aligned["y_pred"].to_numpy()
        for proxy, feature in SUBGROUP_PROXIES.items():
            groups = inputs.X[feature]
            counts = groups.value_counts(dropna=False)
            suppressed = int((counts < MIN_SUBGROUP_SIZE).sum())
            for category, count in counts.items():
                if count < MIN_SUBGROUP_SIZE:
                    continue
                mask = groups.to_numpy() == category
                rows.append(
                    {
                        "model": model_id,
                        "condition": "full",
                        "proxy": proxy,
                        "category": str(category),
                        "n": int(mask.sum()),
                        "macro_f1": macro_f1(y_true[mask], y_pred[mask]),
                        "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
                        "min_group_size": MIN_SUBGROUP_SIZE,
                        "suppressed_category_count": suppressed,
                    }
                )
    return rows


def _summary_frame(
    frame: pd.DataFrame,
    value_column: str,
    output_mean: str,
    output_sd: str,
) -> pd.DataFrame:
    summary = (
        frame.groupby(["model", "raw_source"])[value_column]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    return summary.rename(
        columns={
            "mean": output_mean,
            "std": output_sd,
            "count": "n_folds",
        }
    )


def _write_feature_legend() -> None:
    rows = [
        {
            "raw_source": source,
            "engineered_features": ";".join(engineered),
        }
        for source, engineered in SOURCE_FEATURE_GROUPS.items()
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "feature_legend.csv", index=False)


def run() -> None:
    validate_feature_groups()
    dataset_path = config.resolve_dataset_path()
    integrity = dataset.verify_dataset(dataset_path)
    if not integrity["verified"]:
        raise ValueError(f"Dataset integrity check failed for {dataset_path}.")
    raw = dataset.load_raw_dataset(path=dataset_path, verify=True, expect_shape=True)
    inputs = prepare_modelling_inputs(target.select_modelling_population(raw))
    folds = make_grouped_folds(
        inputs.y,
        inputs.groups,
        n_splits=5,
        random_state=config.RANDOM_STATE,
    )
    assignments = np.full(inputs.n_rows, -1, dtype=int)
    for fold in folds:
        assignments[fold.test_positions] = fold.fold_id
    if np.any(assignments < 0):
        raise RuntimeError("Outer folds do not assign every cohort row.")

    permutation_rows = []
    shap_rows = []
    oof_by_model = {}
    for model_id in MODEL_SOURCES:
        print(f"Refitting and permuting {model_id}...", flush=True)
        best_params, saved_oof = _read_model_outputs(model_id)
        oof_predictions = np.full(inputs.n_rows, -1, dtype=int)
        for fold in folds:
            print(f"  outer_fold={fold.fold_id}", flush=True)
            selected = best_params.loc[best_params["fold"] == fold.fold_id].iloc[0]
            estimator = _fit_selected_model(
                inputs,
                model_id,
                fold.fold_id,
                fold.train_positions,
                selected,
            )
            X_test = inputs.X.iloc[fold.test_positions]
            y_test = inputs.y.iloc[fold.test_positions]
            predictions, rows = _permutation_rows(
                model_id, fold.fold_id, estimator, X_test, y_test, selected
            )
            oof_predictions[fold.test_positions] = predictions
            permutation_rows.extend(rows)
            if model_id == "xgboost":
                shap_rows.extend(
                    _tree_shap_rows(estimator, X_test, fold.fold_id, selected)
                )

        if np.any(oof_predictions < 0):
            raise RuntimeError(f"Incomplete refitted predictions for {model_id}.")
        _verify_oof_folds_and_predictions(
            inputs, assignments, oof_predictions, saved_oof, model_id
        )
        oof_by_model[model_id] = saved_oof

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    permutation = pd.DataFrame(permutation_rows)
    permutation.to_csv(
        OUTPUT_DIR / "permutation_importance_by_fold.csv",
        index=False,
        float_format="%.10g",
    )
    _summary_frame(
        permutation,
        "importance_mean",
        "mean_importance",
        "sd_across_folds",
    ).to_csv(
        OUTPUT_DIR / "permutation_importance_summary.csv",
        index=False,
        float_format="%.10g",
    )
    shap = pd.DataFrame(shap_rows)
    shap.to_csv(
        OUTPUT_DIR / "xgboost_treeshap_by_fold.csv",
        index=False,
        float_format="%.10g",
    )
    _summary_frame(
        shap,
        "mean_absolute_grouped_margin_contribution",
        "mean_absolute_contribution",
        "sd_across_folds",
    ).to_csv(
        OUTPUT_DIR / "xgboost_treeshap_summary.csv",
        index=False,
        float_format="%.10g",
    )
    pd.DataFrame(_subgroup_error_rows(inputs, oof_by_model)).to_csv(
        OUTPUT_DIR / "subgroup_error_descriptive.csv",
        index=False,
        float_format="%.10g",
    )
    _write_feature_legend()
    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "dataset_sha256": integrity["sha256"],
                "n_rows": inputs.n_rows,
                "n_hospitals": inputs.n_hospitals,
                "random_state": config.RANDOM_STATE,
                "outer_splitter": "StratifiedGroupKFold",
                "outer_splits": 5,
                "group_column": "HOSPCODE",
                "condition": "full",
                "metric": "fixed-label macro-F1, labels 1-5, zero_division=0",
                "permutation_repeats": N_REPEATS,
                "permutation_unit": "raw NHAMCS source variable; linked engineered columns shuffled together",
                "subgroup_minimum_n": MIN_SUBGROUP_SIZE,
                "treeshap": "XGBoost native pred_contribs; class margins; grouped to raw source",
                "models": list(MODEL_SOURCES),
                "mlp": "not available; Issue #16 has no completed result artifacts",
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "scikit_learn_version": sklearn.__version__,
                "xgboost_version": version("xgboost"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_figures()
    print(f"Interpretability artifacts written to {OUTPUT_DIR}")


def _write_figures() -> None:
    import matplotlib.pyplot as plt

    model_order = list(MODEL_SOURCES)
    summary = pd.read_csv(OUTPUT_DIR / "permutation_importance_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    for axis, model_id in zip(axes.flat, model_order):
        subset = summary.loc[summary["model"] == model_id].nlargest(
            10, "mean_importance"
        )
        subset = subset.sort_values("mean_importance")
        axis.barh(
            subset["raw_source"],
            subset["mean_importance"],
            xerr=subset["sd_across_folds"],
            color="#4776a8",
            alpha=0.9,
        )
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(model_id.replace("_", " "))
        axis.set_xlabel("Decrease in held-out macro-F1 after grouped permutation")
    fig.suptitle(
        "Grouped permutation importance across the five hospital-held-out folds"
    )
    fig.savefig(OUTPUT_DIR / "permutation_importance.png", dpi=180)
    plt.close(fig)

    shap_summary = pd.read_csv(OUTPUT_DIR / "xgboost_treeshap_summary.csv")
    top = shap_summary.nlargest(12, "mean_absolute_contribution").sort_values(
        "mean_absolute_contribution"
    )
    fig, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    axis.barh(
        top["raw_source"],
        top["mean_absolute_contribution"],
        xerr=top["sd_across_folds"],
        color="#9b6aa5",
        alpha=0.9,
    )
    axis.set_xlabel("Mean absolute grouped TreeSHAP value (raw-margin units)")
    axis.set_title("XGBoost native TreeSHAP, averaged over outer folds")
    fig.savefig(OUTPUT_DIR / "xgboost_treeshap.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run()
