"""Build Part 3 comparison tables and figure from committed result artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = Path("notebooks/01_assignment1_part1_eda_and_pipeline.ipynb")
OUTPUT_DIR = Path("reports/part3_consolidation")
PART2_TABLES = {
    "fold_metrics": "fold_table.round(4)",
    "summary": "summary_table.round(4)",
    "pooled": "pooled_table.round(4)",
    "per_class": "per_class_summary = (",
}
PART3_SOURCES = (
    ("ensemble_nested", Path("reports/ensemble_nested")),
    ("xgboost_full", Path("reports/xgboost_full")),
    ("logistic_nested", Path("reports/logistic_nested")),
)
PART3_SOURCE_BY_MODEL = {
    "random_forest": Path("reports/ensemble_nested"),
    "adaboost": Path("reports/ensemble_nested"),
    "xgboost": Path("reports/xgboost_full"),
    "ridge_logistic": Path("reports/logistic_nested"),
    "lasso_logistic": Path("reports/logistic_nested"),
    "elastic_net_logistic": Path("reports/logistic_nested"),
}
MODEL_ORDER = (
    "dummy_most_frequent",
    "gaussian_nb",
    "decision_tree_gini",
    "random_forest",
    "adaboost",
    "xgboost",
    "ridge_logistic",
    "lasso_logistic",
    "elastic_net_logistic",
)
MODEL_LABELS = {
    "dummy_most_frequent": "Dummy (most frequent)",
    "gaussian_nb": "GaussianNB",
    "decision_tree_gini": "Decision Tree (Gini)",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "xgboost": "XGBoost",
    "ridge_logistic": "Ridge logistic (L2)",
    "lasso_logistic": "Lasso logistic (L1)",
    "elastic_net_logistic": "Elastic Net logistic",
}
METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc")
PART2_EXPECTED_PAIRS = {
    (model, condition)
    for model in MODEL_ORDER[:3]
    for condition in ("full", "no_rfv")
}
PART3_EXPECTED_PAIRS = {
    ("random_forest", "full"),
    ("adaboost", "full"),
    ("random_forest", "no_rfv"),
    ("xgboost", "full"),
    ("ridge_logistic", "full"),
    ("lasso_logistic", "full"),
    ("elastic_net_logistic", "full"),
}
PART3_NOT_EVALUATED = {
    ("adaboost", "no_rfv"): (
        "Random Forest won the pre-declared inner-CV ensemble-family selection; "
        "AdaBoost no-RFV was not run."
    ),
    ("xgboost", "no_rfv"): (
        "The XGBoost report contains only the full condition; no no-RFV run was made."
    ),
    ("ridge_logistic", "no_rfv"): (
        "The regularized-logistic report contains only the full condition."
    ),
    ("lasso_logistic", "no_rfv"): (
        "The regularized-logistic report contains only the full condition."
    ),
    ("elastic_net_logistic", "no_rfv"): (
        "The regularized-logistic report contains only the full condition."
    ),
}


@dataclass(frozen=True)
class ConsolidationTables:
    part2_fold_metrics: pd.DataFrame
    part2_summary: pd.DataFrame
    part2_pooled: pd.DataFrame
    part2_per_class: pd.DataFrame
    part2_pooled_per_class: pd.DataFrame
    comparison: pd.DataFrame
    per_class: pd.DataFrame
    pooled_per_class: pd.DataFrame


@dataclass(frozen=True)
class ConsolidationOutputs:
    tables: ConsolidationTables
    output_dir: Path
    figure_path: Path


def _notebook_display_table(repo_root: Path, expression: str) -> pd.DataFrame:
    notebook = json.loads(
        (repo_root / NOTEBOOK_PATH).read_text(encoding="utf-8")
    )
    cells = [
        cell
        for cell in notebook["cells"]
        if expression in "".join(cell.get("source", []))
    ]
    if len(cells) != 1:
        raise ValueError(
            f"Expected one notebook cell containing {expression!r}; "
            f"found {len(cells)}."
        )

    for output in cells[0].get("outputs", []):
        display_text = output.get("data", {}).get("text/plain")
        if display_text is not None:
            text = (
                "".join(display_text)
                if isinstance(display_text, list)
                else str(display_text)
            )
            return pd.read_fwf(StringIO(text))
    raise ValueError(f"No saved text table found for {expression!r}.")


def _drop_display_index(frame: pd.DataFrame) -> pd.DataFrame:
    index_columns = [
        column
        for column in frame.columns
        if str(column).startswith("Unnamed:")
    ]
    return frame.drop(columns=index_columns)


def _recover_part2_tables(repo_root: Path) -> tuple[pd.DataFrame, ...]:
    fold_metrics = _drop_display_index(
        _notebook_display_table(repo_root, PART2_TABLES["fold_metrics"])
    )
    summary = _drop_display_index(
        _notebook_display_table(repo_root, PART2_TABLES["summary"])
    )
    pooled = _drop_display_index(
        _notebook_display_table(repo_root, PART2_TABLES["pooled"])
    )

    per_class = _notebook_display_table(
        repo_root, PART2_TABLES["per_class"]
    )
    index_columns = [
        column
        for column in per_class.columns
        if str(column).startswith("Unnamed:")
    ]
    if len(index_columns) != 3:
        raise ValueError(
            "Expected the saved Part 2 per-class table to have a "
            "three-level row index."
        )
    per_class = per_class.rename(
        columns=dict(
            zip(index_columns, ("model", "condition", "class"), strict=True)
        )
    )
    per_class = per_class.loc[per_class["precision_mean"].notna()].copy()
    per_class["model"] = per_class["model"].ffill()
    per_class["condition"] = per_class["condition"].ffill()

    fold_metrics["fold"] = pd.to_numeric(fold_metrics["fold"])
    fold_metrics["n_test"] = pd.to_numeric(fold_metrics["n_test"])
    per_class["class"] = pd.to_numeric(per_class["class"])

    pairs = set(zip(fold_metrics["model"], fold_metrics["condition"]))
    if len(fold_metrics) != 30 or pairs != PART2_EXPECTED_PAIRS:
        raise ValueError(
            "Saved Part 2 fold table must contain the 30 rows for all "
            "baseline/condition/fold combinations."
        )
    if not (fold_metrics.groupby(["model", "condition"]).size() == 5).all():
        raise ValueError("Each Part 2 baseline must have five saved folds.")
    if not (
        fold_metrics.groupby(["model", "condition"])["n_test"].sum()
        == 10_207
    ).all():
        raise ValueError("Part 2 fold test counts must total 10,207 per run.")
    if len(summary) != 6 or len(pooled) != 6 or len(per_class) != 30:
        raise ValueError("Saved Part 2 summary tables have unexpected row counts.")
    for _, row in summary.iterrows():
        key = (row["model"], row["condition"])
        folds = fold_metrics.loc[
            (fold_metrics["model"] == key[0])
            & (fold_metrics["condition"] == key[1])
        ]
        for metric in METRICS:
            mean = folds[metric].mean()
            std = folds[metric].std(ddof=1)
            for statistic, value in (("mean", mean), ("std", std)):
                expected = row[f"{metric}_{statistic}"]
                if pd.isna(expected):
                    if not pd.isna(value):
                        raise ValueError(
                            f"Part 2 {key} {metric} {statistic} should be missing."
                        )
                elif abs(value - float(expected)) > 0.0001:
                    raise ValueError(
                        f"Part 2 {key} {metric} {statistic} does not match "
                        "its saved four-decimal summary within display precision."
                    )
    return fold_metrics, summary, pooled, per_class


def _pooled_metrics_from_class_table(per_class: pd.DataFrame) -> dict[str, float]:
    support_total = per_class["support"].sum()
    if support_total != 10_207:
        raise ValueError("Pooled per-class support must total 10,207.")
    return {
        "macro_f1": float(per_class["f1"].mean()),
        "accuracy": float(
            (per_class["recall"] * per_class["support"]).sum() / support_total
        ),
        "balanced_accuracy": float(per_class["recall"].mean()),
    }


def _per_class_from_confusion_matrix(
    model: str,
    condition: str,
    matrix: np.ndarray,
    source: str,
) -> pd.DataFrame:
    if matrix.shape != (5, 5) or matrix.sum() != 10_207:
        raise ValueError(f"{model}/{condition} pooled confusion matrix is invalid.")
    true_positive = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(5, dtype=float),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(5, dtype=float),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(5, dtype=float),
        where=(precision + recall) != 0,
    )
    return pd.DataFrame(
        {
            "model": model,
            "condition": condition,
            "class": np.arange(1, 6),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "source": source,
        }
    )


def _recover_part2_pooled_per_class(repo_root: Path) -> pd.DataFrame:
    notebook = json.loads(
        (repo_root / NOTEBOOK_PATH).read_text(encoding="utf-8")
    )
    cells = [
        cell
        for cell in notebook["cells"]
        if "result.confusion_matrices.items()" in "".join(cell.get("source", []))
    ]
    if len(cells) != 1:
        raise ValueError("Expected one saved Part 2 pooled confusion-matrix cell.")

    matrices: dict[tuple[str, str], np.ndarray] = {}
    current_pair: tuple[str, str] | None = None
    for output in cells[0].get("outputs", []):
        if output.get("output_type") == "stream":
            text = "".join(output.get("text", []))
            match = re.search(
                r"--- ([a-z0-9_]+) / (full|no_rfv) "
                r"\(pooled OOF, n = 10,207\) ---",
                text,
            )
            if match:
                current_pair = (match.group(1), match.group(2))
        elif output.get("output_type") == "display_data":
            if current_pair is None:
                raise ValueError(
                    "A saved Part 2 confusion matrix has no model/condition label."
                )
            display = output.get("data", {}).get("text/plain")
            if display is None:
                raise ValueError("A saved Part 2 confusion matrix has no text table.")
            text = "".join(display) if isinstance(display, list) else str(display)
            table = pd.read_fwf(StringIO(text))
            if table.shape != (6, 6) or list(table.columns[1:]) != [
                "1",
                "2",
                "3",
                "4",
                "5",
            ]:
                raise ValueError("A saved Part 2 confusion matrix has an unexpected shape.")
            matrices[current_pair] = table.iloc[1:, 1:].to_numpy(dtype=int)
            current_pair = None

    if set(matrices) != PART2_EXPECTED_PAIRS:
        raise ValueError(
            "Saved Part 2 confusion matrices do not cover all six model conditions."
        )
    source = f"{NOTEBOOK_PATH.as_posix()} output: P2.9 pooled confusion matrices"
    return pd.concat(
        [
            _per_class_from_confusion_matrix(model, condition, matrix, source)
            for (model, condition), matrix in matrices.items()
        ],
        ignore_index=True,
    )


def _validate_part3_source(
    repo_root: Path, relative_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_metrics = pd.read_csv(repo_root / relative_dir / "fold_metrics.csv")
    summary = pd.read_csv(repo_root / relative_dir / "summary.csv")
    pooled = pd.read_csv(
        repo_root / relative_dir / "pooled_oof_metrics.csv"
    )
    per_class = pd.read_csv(
        repo_root / relative_dir / "per_class_metrics.csv"
    )

    expected_pairs = set(zip(summary["model"], summary["condition"]))
    if expected_pairs != set(zip(fold_metrics["model"], fold_metrics["condition"])):
        raise ValueError(f"Fold and summary rows disagree in {relative_dir}.")
    if expected_pairs != set(zip(pooled["model"], pooled["condition"])):
        raise ValueError(f"Summary and pooled rows disagree in {relative_dir}.")
    for _, row in summary.iterrows():
        key = (row["model"], row["condition"])
        folds = fold_metrics.loc[
            (fold_metrics["model"] == key[0])
            & (fold_metrics["condition"] == key[1])
        ]
        if len(folds) != 5 or int(row["n_folds"]) != 5:
            raise ValueError(f"{key} must have five outer folds.")
        if int(folds["n_test"].sum()) != 10_207:
            raise ValueError(f"{key} fold test counts do not total 10,207.")
        for metric in METRICS:
            mean = folds[metric].mean()
            std = folds[metric].std(ddof=1)
            if not np.isclose(
                mean, row[f"{metric}_mean"], rtol=0, atol=1e-9, equal_nan=True
            ):
                raise ValueError(f"{key} {metric} mean differs from its export.")
            if not np.isclose(
                std, row[f"{metric}_std"], rtol=0, atol=1e-9, equal_nan=True
            ):
                raise ValueError(f"{key} {metric} SD differs from its export.")
    if not (pooled["n_oof"] == 10_207).all():
        raise ValueError(f"Pooled OOF counts do not total 10,207 in {relative_dir}.")
    if not (
        per_class.groupby(["model", "condition", "class"]).size() == 5
    ).all():
        raise ValueError(f"Per-class exports lack five folds in {relative_dir}.")

    if relative_dir.name == "xgboost_full":
        confusion_path = relative_dir / "confusion_matrix.csv"
        matrix = pd.read_csv(repo_root / confusion_path).to_numpy(dtype=int)
        pooled_confusions = {
            ("xgboost", "full"): matrix
        }
    else:
        confusion_path = relative_dir / "confusion_matrices.csv"
        confusion_rows = pd.read_csv(repo_root / confusion_path)
        confusion_rows = confusion_rows.loc[
            confusion_rows["scope"] == "pooled_oof"
        ]
        pooled_confusions = {}
        for key, group in confusion_rows.groupby(["model", "condition"]):
            matrix = (
                group.pivot(index="true", columns="predicted", values="count")
                .reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
                .to_numpy(dtype=int)
            )
            pooled_confusions[key] = matrix
        if set(pooled_confusions) != expected_pairs:
            raise ValueError(f"Pooled confusion matrices disagree in {relative_dir}.")

    pooled_per_class = pd.concat(
        [
            _per_class_from_confusion_matrix(
                model,
                condition,
                matrix,
                (relative_dir / confusion_path.name).as_posix(),
            )
            for (model, condition), matrix in pooled_confusions.items()
        ],
        ignore_index=True,
    )
    for key, class_metrics in pooled_per_class.groupby(["model", "condition"]):
        pooled_row = pooled.loc[
            (pooled["model"] == key[0]) & (pooled["condition"] == key[1])
        ].iloc[0]
        for metric, value in _pooled_metrics_from_class_table(class_metrics).items():
            if not np.isclose(value, pooled_row[metric], rtol=0, atol=1e-9):
                raise ValueError(
                    f"Pooled {metric} differs from the confusion matrix in "
                    f"{relative_dir} for {key}."
                )
    source_pooled_per_class = relative_dir / "pooled_per_class_metrics.csv"
    if (repo_root / source_pooled_per_class).exists():
        exported = pd.read_csv(repo_root / source_pooled_per_class)
        checked = pooled_per_class.merge(
            exported,
            on=["model", "condition", "class"],
            suffixes=("_derived", "_exported"),
        )
        for metric in ("precision", "recall", "f1"):
            if not np.allclose(
                checked[f"{metric}_derived"],
                checked[f"{metric}_exported"],
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError(
                    f"Pooled {metric} differs from its export in {relative_dir}."
                )
    return fold_metrics, summary, pooled, per_class, pooled_per_class


def _part2_environment(repo_root: Path) -> str:
    notebook = json.loads(
        (repo_root / NOTEBOOK_PATH).read_text(encoding="utf-8")
    )
    python_version = notebook["metadata"]["language_info"]["version"]
    requirements = (repo_root / "requirements.txt").read_text(encoding="utf-8")
    sklearn_pin = next(
        (
            line.split("==", 1)[1]
            for line in requirements.splitlines()
            if line.startswith("scikit-learn==")
        ),
        None,
    )
    if sklearn_pin is None:
        raise ValueError("The exact scikit-learn pin is missing from requirements.")
    return (
        f"Notebook kernel Python {python_version}; "
        f"scikit-learn {sklearn_pin} is pinned. "
        "The saved notebook does not record all package versions."
    )


def _part3_environment(
    repo_root: Path, model: str, condition: str
) -> str:
    source_dir = PART3_SOURCE_BY_MODEL[model]
    metadata = json.loads(
        (repo_root / source_dir / "metadata.json").read_text(encoding="utf-8")
    )
    run = metadata.get("runs", {}).get(f"{model}/{condition}", metadata)
    version_fields = (
        ("Python", "python_version"),
        ("NumPy", "numpy_version"),
        ("pandas", "pandas_version"),
        ("scikit-learn", "scikit_learn_version"),
        ("XGBoost", "xgboost_version"),
    )
    details = [
        f"{label} {run[field]}"
        for label, field in version_fields
        if run.get(field) is not None
    ]
    platform = metadata.get("platform")
    details.append(
        f"platform {platform}" if platform else "platform not recorded"
    )
    return "; ".join(details) + "."


def _comparison_row(
    model: str,
    condition: str,
    summary: pd.Series,
    pooled: pd.Series,
    *,
    source_fold: str,
    source_pooled: str,
    environment: str,
    precision_note: str,
    availability_note: str,
) -> dict[str, object]:
    return {
        "model": model,
        "model_label": MODEL_LABELS[model],
        "condition": condition,
        "status": "evaluated",
        "feature_count": 20 if condition == "full" else 15,
        "n_outer_folds": int(summary["n_folds"]),
        "n_oof": int(pooled["n_oof"]),
        "fold_macro_f1_mean": summary["macro_f1_mean"],
        "fold_macro_f1_sd": summary["macro_f1_std"],
        "fold_accuracy_mean": summary["accuracy_mean"],
        "fold_accuracy_sd": summary["accuracy_std"],
        "fold_balanced_accuracy_mean": summary["balanced_accuracy_mean"],
        "fold_balanced_accuracy_sd": summary["balanced_accuracy_std"],
        "fold_macro_roc_auc_mean": summary["roc_auc_mean"],
        "fold_macro_roc_auc_sd": summary["roc_auc_std"],
        "pooled_oof_macro_f1": pooled["macro_f1"],
        "pooled_oof_accuracy": pooled["accuracy"],
        "pooled_oof_balanced_accuracy": pooled["balanced_accuracy"],
        "fold_source": source_fold,
        "pooled_source": source_pooled,
        "environment_provenance": environment,
        "source_precision": precision_note,
        "availability_note": availability_note,
    }


def _part3_class_summary(per_class: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_class.groupby(["model", "condition", "class"], as_index=False)
        .agg(
            precision_mean=("precision", "mean"),
            precision_sd=("precision", lambda values: values.std(ddof=1)),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", lambda values: values.std(ddof=1)),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", lambda values: values.std(ddof=1)),
        )
    )
    return summary


def build_consolidation_tables(repo_root: Path = REPO_ROOT) -> ConsolidationTables:
    repo_root = Path(repo_root)
    part2_fold, part2_summary, part2_pooled, part2_per_class = (
        _recover_part2_tables(repo_root)
    )
    part2_pooled_per_class = _recover_part2_pooled_per_class(repo_root)
    for _, row in part2_pooled.iterrows():
        class_metrics = part2_pooled_per_class.loc[
            (part2_pooled_per_class["model"] == row["model"])
            & (part2_pooled_per_class["condition"] == row["condition"])
        ]
        for metric, value in _pooled_metrics_from_class_table(
            class_metrics
        ).items():
            if round(value, 4) != float(row[metric]):
                raise ValueError(
                    f"Part 2 pooled {metric} does not match the saved "
                    "four-decimal metrics."
                )
    rows: list[dict[str, object]] = []
    for _, summary in part2_summary.iterrows():
        model, condition = summary["model"], summary["condition"]
        pooled = part2_pooled.loc[
            (part2_pooled["model"] == model)
            & (part2_pooled["condition"] == condition)
        ].iloc[0]
        rows.append(
            _comparison_row(
                model,
                condition,
                summary,
                pooled,
                source_fold=(
                    f"{NOTEBOOK_PATH.as_posix()} output: P2.6 "
                    "(summary_table.round(4))"
                ),
                source_pooled=(
                    f"{NOTEBOOK_PATH.as_posix()} output: P2.7 "
                    "(pooled_table.round(4))"
                ),
                environment=_part2_environment(repo_root),
                precision_note="Saved notebook display rounded to 4 decimals.",
                availability_note="Part 2 baseline condition.",
            )
        )

    part2_per_class = part2_per_class.rename(
        columns={
            "precision_std": "precision_sd",
            "recall_std": "recall_sd",
            "f1_std": "f1_sd",
        }
    )
    class_frames = [
        part2_per_class.assign(
            source_precision="Saved notebook display rounded to 4 decimals."
        )
    ]
    pooled_class_frames = [
        part2_pooled_per_class.assign(
            source_precision="Derived from saved pooled OOF confusion matrices."
        )
    ]

    for name, relative_dir in PART3_SOURCES:
        (
            folds,
            summaries,
            pooled_metrics,
            per_class,
            pooled_per_class,
        ) = _validate_part3_source(repo_root, relative_dir)
        for _, summary in summaries.iterrows():
            model, condition = summary["model"], summary["condition"]
            pooled = pooled_metrics.loc[
                (pooled_metrics["model"] == model)
                & (pooled_metrics["condition"] == condition)
            ].iloc[0]
            note = (
                "Only no-RFV result: Random Forest won the pre-declared "
                "Random Forest/AdaBoost family selection."
                if model == "random_forest" and condition == "no_rfv"
                else "Full feature condition."
            )
            rows.append(
                _comparison_row(
                    model,
                    condition,
                    summary,
                    pooled,
                    source_fold=(relative_dir / "fold_metrics.csv").as_posix(),
                    source_pooled=(
                        relative_dir / "pooled_oof_metrics.csv"
                    ).as_posix(),
                    environment=_part3_environment(repo_root, model, condition),
                    precision_note="Committed CSV export precision.",
                    availability_note=note,
                )
            )
        class_frames.append(
            _part3_class_summary(per_class).assign(
                source_precision=(
                    relative_dir / "per_class_metrics.csv"
                ).as_posix()
            )
        )
        pooled_class_frames.append(
            pooled_per_class.assign(
                source_precision="Derived from committed pooled confusion matrix."
            )
        )

    actual_part3_pairs = {
        (row["model"], row["condition"])
        for row in rows
        if row["model"] not in MODEL_ORDER[:3]
    }
    if actual_part3_pairs != PART3_EXPECTED_PAIRS:
        raise ValueError(
            "Part 3 evaluated model/condition pairs differ from the expected "
            "artifact inventory."
        )

    for (model, condition), note in PART3_NOT_EVALUATED.items():
        rows.append(
            {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "condition": condition,
                "status": "not_evaluated",
                "feature_count": 15,
                "n_outer_folds": np.nan,
                "n_oof": np.nan,
                **{
                    f"{prefix}_{metric}": np.nan
                    for prefix, metrics in (
                        (
                            "fold",
                            (
                                "macro_f1_mean",
                                "macro_f1_sd",
                                "accuracy_mean",
                                "accuracy_sd",
                                "balanced_accuracy_mean",
                                "balanced_accuracy_sd",
                                "macro_roc_auc_mean",
                                "macro_roc_auc_sd",
                            ),
                        ),
                        (
                            "pooled_oof",
                            (
                                "macro_f1",
                                "accuracy",
                                "balanced_accuracy",
                            ),
                        ),
                    )
                    for metric in metrics
                },
                "fold_source": "",
                "pooled_source": "",
                "environment_provenance": _part3_environment(
                    repo_root, model, condition
                ),
                "source_precision": "",
                "availability_note": note,
            }
        )

    model_rank = {model: rank for rank, model in enumerate(MODEL_ORDER)}
    comparison = pd.DataFrame(rows)
    comparison["_model_rank"] = comparison["model"].map(model_rank)
    comparison["_condition_rank"] = comparison["condition"].map(
        {"full": 0, "no_rfv": 1}
    )
    comparison = (
        comparison.sort_values(["_model_rank", "_condition_rank"])
        .drop(columns=["_model_rank", "_condition_rank"])
        .reset_index(drop=True)
    )
    comparison["full_condition_rank"] = np.nan
    full_condition = comparison.loc[
        (comparison["condition"] == "full")
        & (comparison["status"] == "evaluated")
    ].sort_values(
        ["fold_macro_f1_mean", "pooled_oof_macro_f1"],
        ascending=False,
        kind="mergesort",
    )
    comparison.loc[full_condition.index, "full_condition_rank"] = np.arange(
        1, len(full_condition) + 1
    )

    per_class = pd.concat(class_frames, ignore_index=True)
    per_class["model_label"] = per_class["model"].map(MODEL_LABELS)
    per_class["feature_count"] = np.where(
        per_class["condition"] == "full", 20, 15
    )
    per_class["_model_rank"] = per_class["model"].map(model_rank)
    per_class = (
        per_class.sort_values(
            ["_model_rank", "condition", "class"],
            key=lambda values: values.map(
                {"full": 0, "no_rfv": 1}
            )
            if values.name == "condition"
            else values,
        )
        .drop(columns="_model_rank")
        .reset_index(drop=True)
    )
    pooled_per_class = pd.concat(pooled_class_frames, ignore_index=True)
    pooled_per_class["model_label"] = pooled_per_class["model"].map(MODEL_LABELS)
    pooled_per_class["feature_count"] = np.where(
        pooled_per_class["condition"] == "full", 20, 15
    )
    pooled_per_class["_model_rank"] = pooled_per_class["model"].map(model_rank)
    pooled_per_class = (
        pooled_per_class.sort_values(
            ["_model_rank", "condition", "class"],
            key=lambda values: values.map(
                {"full": 0, "no_rfv": 1}
            )
            if values.name == "condition"
            else values,
        )
        .drop(columns="_model_rank")
        .reset_index(drop=True)
    )
    return ConsolidationTables(
        part2_fold_metrics=part2_fold,
        part2_summary=part2_summary,
        part2_pooled=part2_pooled,
        part2_per_class=part2_per_class,
        part2_pooled_per_class=part2_pooled_per_class,
        comparison=comparison,
        per_class=per_class,
        pooled_per_class=pooled_per_class,
    )


def _save_figure(comparison: pd.DataFrame, figure_path: Path) -> None:
    import matplotlib.pyplot as plt

    palette = {
        "dummy_most_frequent": "#7f7f7f",
        "gaussian_nb": "#4e79a7",
        "decision_tree_gini": "#59a14f",
        "random_forest": "#76b7b2",
        "adaboost": "#edc948",
        "xgboost": "#f28e2b",
        "ridge_logistic": "#af7aa1",
        "lasso_logistic": "#b07aa1",
        "elastic_net_logistic": "#9c6ade",
    }
    figure, axes = plt.subplots(1, 2, figsize=(17, 8), sharex=True)
    for ax, condition in zip(axes, ("full", "no_rfv"), strict=True):
        subset = comparison.loc[
            (comparison["condition"] == condition)
            & (comparison["status"] == "evaluated")
        ].copy()
        subset["_rank"] = subset["model"].map(
            {model: index for index, model in enumerate(MODEL_ORDER)}
        )
        subset = subset.sort_values("_rank")
        positions = np.arange(len(subset))
        ax.barh(
            positions,
            subset["fold_macro_f1_mean"],
            xerr=subset["fold_macro_f1_sd"],
            color=[palette[model] for model in subset["model"]],
            edgecolor="white",
            linewidth=0.8,
            capsize=3,
            error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
        )
        ax.set_yticks(positions, subset["model_label"])
        ax.invert_yaxis()
        ax.set_title(
            "Full feature set (20 columns)"
            if condition == "full"
            else "No-RFV (15 columns; available runs only)"
        )
        ax.set_xlabel("Mean outer-fold Macro-F1 ± sample SD (ddof=1)")
        ax.set_xlim(0, 0.42)
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.7)
        ax.set_axisbelow(True)
        for position, mean, standard_deviation in zip(
            positions,
            subset["fold_macro_f1_mean"],
            subset["fold_macro_f1_sd"],
            strict=True,
        ):
            ax.text(
                mean + standard_deviation + 0.006,
                position,
                f"{mean:.3f}",
                va="center",
                fontsize=8,
            )
    figure.suptitle(
        "Part 2 baseline and Part 3 model comparison — five hospital-grouped folds, seed 42",
        fontsize=14,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.015,
        "Part 2 baseline fold summaries were recovered from notebook outputs "
        "rounded to four decimals; no missing feature-condition runs are imputed.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def build_consolidation_outputs(
    repo_root: Path = REPO_ROOT,
) -> ConsolidationOutputs:
    repo_root = Path(repo_root)
    tables = build_consolidation_tables(repo_root)
    output_dir = repo_root / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    tables.part2_fold_metrics.to_csv(
        output_dir / "part2_fold_metrics_recovered.csv", index=False
    )
    tables.part2_summary.to_csv(
        output_dir / "part2_summary_recovered.csv", index=False
    )
    tables.part2_pooled.to_csv(
        output_dir / "part2_pooled_oof_metrics_recovered.csv", index=False
    )
    tables.part2_per_class.to_csv(
        output_dir / "part2_per_class_summary_recovered.csv", index=False
    )
    tables.part2_pooled_per_class.to_csv(
        output_dir / "part2_pooled_per_class_recovered.csv", index=False
    )
    tables.comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    tables.per_class.to_csv(output_dir / "per_class_fold_summary.csv", index=False)
    tables.pooled_per_class.to_csv(
        output_dir / "pooled_per_class_summary.csv", index=False
    )
    figure_path = output_dir / "part3_macro_f1_comparison.png"
    _save_figure(tables.comparison, figure_path)
    return ConsolidationOutputs(tables, output_dir, figure_path)


def main() -> None:
    outputs = build_consolidation_outputs()
    print(f"Consolidated {len(outputs.tables.comparison)} model/condition rows.")
    print(f"Saved tables and figure under {outputs.output_dir}.")


if __name__ == "__main__":
    main()
