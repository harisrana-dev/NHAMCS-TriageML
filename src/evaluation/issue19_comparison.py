"""Reproducible Part 3 versus Phase 4 model comparison for Issue #19."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.evaluation.data import LABELS
from src.evaluation.metrics import compute_fold_metrics, pooled_metrics_frame

METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc")
PART3_SOURCES = (
    "logistic_nested",
    "ensemble_nested",
    "xgboost_full",
)
PART2_MODELS = {
    "dummy_most_frequent",
    "gaussian_nb",
    "decision_tree_gini",
}


def _assert_close(actual: float, expected: float, description: str) -> None:
    if np.isnan(actual) and np.isnan(expected):
        return
    if not np.isclose(actual, expected, rtol=1e-8, atol=1e-10):
        raise ValueError(
            f"{description} differs between source artifacts: "
            f"{actual:.12g} vs {expected:.12g}."
        )


def _select_oof_group(
    predictions: pd.DataFrame,
    *,
    model: str,
    condition: str,
    seed: int | None = None,
) -> pd.DataFrame:
    selected = predictions.loc[
        predictions["model"].eq(model)
        & predictions["condition"].eq(condition)
    ].copy()
    if seed is not None:
        if "seed" not in selected.columns:
            raise ValueError(f"{model} OOF predictions have no seed column.")
        selected = selected.loc[selected["seed"].eq(seed)].copy()
    elif "seed" in selected.columns and model == "torch_mlp":
        raise ValueError("MLP OOF selection requires an explicit training seed.")

    if selected.empty:
        raise ValueError(
            f"No OOF predictions for model={model!r}, "
            f"condition={condition!r}, seed={seed!r}."
        )
    if selected["row_index"].duplicated().any():
        raise ValueError(
            f"Duplicate OOF row_index for model={model!r}, "
            f"condition={condition!r}, seed={seed!r}."
        )
    return selected.sort_values("row_index").reset_index(drop=True)


def validate_oof_alignment(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    description: str,
) -> None:
    """Require the same rows, target labels, and outer-fold assignment."""
    columns = ["row_index", "fold", "y_true"]
    reference = reference.loc[:, columns].sort_values("row_index").reset_index(drop=True)
    candidate = candidate.loc[:, columns].sort_values("row_index").reset_index(drop=True)
    if not reference["row_index"].equals(candidate["row_index"]):
        raise ValueError(f"{description}: OOF row indexes differ.")
    if not reference["y_true"].equals(candidate["y_true"]):
        raise ValueError(f"{description}: OOF target labels differ.")
    if not reference["fold"].equals(candidate["fold"]):
        raise ValueError(f"{description}: OOF fold assignments differ.")


def _validate_group_artifacts(
    *,
    model: str,
    condition: str,
    seed: int | None,
    folds: pd.DataFrame,
    summary: pd.DataFrame,
    pooled: pd.DataFrame,
    oof_all: pd.DataFrame,
) -> pd.DataFrame:
    fold_rows = folds.loc[
        folds["model"].eq(model) & folds["condition"].eq(condition)
    ].copy()
    summary_rows = summary.loc[
        summary["model"].eq(model) & summary["condition"].eq(condition)
    ].copy()
    pooled_rows = pooled.loc[
        pooled["model"].eq(model) & pooled["condition"].eq(condition)
    ].copy()
    if seed is not None:
        for frame_name, frame in (
            ("fold metrics", fold_rows),
            ("summary", summary_rows),
            ("pooled metrics", pooled_rows),
        ):
            if "seed" not in frame.columns:
                raise ValueError(f"{model} {frame_name} have no seed column.")
        fold_rows = fold_rows.loc[fold_rows["seed"].eq(seed)]
        summary_rows = summary_rows.loc[summary_rows["seed"].eq(seed)]
        pooled_rows = pooled_rows.loc[pooled_rows["seed"].eq(seed)]

    fold_rows = fold_rows.sort_values("fold").reset_index(drop=True)
    if len(fold_rows) != 5 or fold_rows["fold"].tolist() != [0, 1, 2, 3, 4]:
        raise ValueError(
            f"{model}/{condition}/seed={seed}: expected five outer-fold "
            "metric rows numbered 0–4."
        )
    if len(summary_rows) != 1 or len(pooled_rows) != 1:
        raise ValueError(
            f"{model}/{condition}/seed={seed}: summary and pooled metrics "
            "must each have exactly one matching row."
        )

    oof = _select_oof_group(
        oof_all,
        model=model,
        condition=condition,
        seed=seed,
    )
    if set(oof["y_true"].dropna().unique()) != set(LABELS):
        raise ValueError(
            f"{model}/{condition}/seed={seed}: OOF labels do not contain "
            f"the fixed label set {LABELS}."
        )
    if sorted(oof["fold"].unique().tolist()) != [0, 1, 2, 3, 4]:
        raise ValueError(f"{model}/{condition}/seed={seed}: OOF fold IDs differ.")

    n_per_fold = oof.groupby("fold").size().sort_index()
    recorded_n = fold_rows.set_index("fold")["n_test"].sort_index()
    if not n_per_fold.equals(recorded_n.astype(n_per_fold.dtype)):
        raise ValueError(
            f"{model}/{condition}/seed={seed}: OOF fold counts differ from "
            "fold_metrics.csv."
        )

    for fold_id, fold_oof in oof.groupby("fold", sort=True):
        probabilities = None
        probability_columns = [f"proba_{label}" for label in LABELS]
        if set(probability_columns).issubset(fold_oof.columns):
            probabilities = fold_oof[probability_columns].to_numpy(dtype=float)
        calculated = compute_fold_metrics(
            fold_oof["y_true"].to_numpy(),
            fold_oof["y_pred"].to_numpy(),
            model_id=model,
            proba_aligned=probabilities,
        )
        recorded = fold_rows.loc[fold_rows["fold"].eq(fold_id)].iloc[0]
        for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
            _assert_close(
                calculated[metric],
                float(recorded[metric]),
                f"{model}/{condition}/seed={seed}/fold={fold_id}/{metric}",
            )
        if probabilities is not None and calculated["roc_auc_available"]:
            _assert_close(
                calculated["roc_auc"],
                float(recorded["roc_auc"]),
                f"{model}/{condition}/seed={seed}/fold={fold_id}/roc_auc",
            )

    calculated_pooled = pooled_metrics_frame(
        oof["y_true"].to_numpy(),
        oof["y_pred"].to_numpy(),
        model=model,
        condition=condition,
    )
    pooled_row = pooled_rows.iloc[0]
    for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
        _assert_close(
            calculated_pooled[metric],
            float(pooled_row[metric]),
            f"{model}/{condition}/seed={seed}/pooled/{metric}",
        )

    summary_row = summary_rows.iloc[0]
    for metric in METRICS:
        values = fold_rows[metric].to_numpy(dtype=float)
        valid = values[np.isfinite(values)]
        mean = float(valid.mean()) if valid.size else float("nan")
        sd = float(valid.std(ddof=1)) if valid.size > 1 else float("nan")
        n_valid = int(valid.size)
        _assert_close(
            mean,
            float(summary_row[f"{metric}_mean"]),
            f"{model}/{condition}/seed={seed}/summary/{metric}_mean",
        )
        if n_valid > 1:
            _assert_close(
                sd,
                float(summary_row[f"{metric}_std"]),
                f"{model}/{condition}/seed={seed}/summary/{metric}_std",
            )
        if f"{metric}_n_valid" in summary_row.index:
            if n_valid != int(summary_row[f"{metric}_n_valid"]):
                raise ValueError(
                    f"{model}/{condition}/seed={seed}: {metric} valid-fold "
                    "count differs from summary.csv."
                )
    return oof


def _metric_row(
    *,
    part: str,
    model: str,
    model_label: str,
    condition: str,
    seed: int | None,
    status: str,
    feature_count: float | int,
    n_outer_folds: float | int,
    n_oof: float | int,
    fold_metrics: pd.DataFrame | None = None,
    pooled_metrics: pd.Series | None = None,
    runtime_seconds: float = float("nan"),
    source_artifacts: str = "",
    metric_precision: str = "",
    evaluation_protocol: str = "",
    note: str = "",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "part": part,
        "model": model,
        "model_label": model_label,
        "condition": condition,
        "seed": seed,
        "status": status,
        "feature_count": feature_count,
        "n_outer_folds": n_outer_folds,
        "n_oof": n_oof,
        "macro_f1_mean_outer_fold": np.nan,
        "macro_f1_sd_outer_fold": np.nan,
        "macro_f1_pooled_oof": np.nan,
        "accuracy_mean_outer_fold": np.nan,
        "accuracy_sd_outer_fold": np.nan,
        "accuracy_pooled_oof": np.nan,
        "balanced_accuracy_mean_outer_fold": np.nan,
        "balanced_accuracy_sd_outer_fold": np.nan,
        "balanced_accuracy_pooled_oof": np.nan,
        "roc_auc_mean_outer_fold": np.nan,
        "roc_auc_sd_outer_fold": np.nan,
        "runtime_seconds": runtime_seconds,
        "source_artifacts": source_artifacts,
        "metric_precision": metric_precision,
        "evaluation_protocol": evaluation_protocol,
        "note": note,
    }
    if fold_metrics is not None:
        for metric in METRICS:
            values = fold_metrics[metric].to_numpy(dtype=float)
            valid = values[np.isfinite(values)]
            mean = float(valid.mean()) if valid.size else np.nan
            sd = float(valid.std(ddof=1)) if valid.size > 1 else np.nan
            row[f"{metric}_mean_outer_fold"] = mean
            if metric != "roc_auc":
                row[f"{metric}_sd_outer_fold"] = sd
            else:
                row["roc_auc_sd_outer_fold"] = sd
    if pooled_metrics is not None:
        for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
            row[f"{metric}_pooled_oof"] = float(pooled_metrics[metric])
    return row


def _display_rows(
    master: pd.DataFrame,
    *,
    part: str,
    condition: str,
) -> pd.DataFrame:
    return master.loc[
        master["part"].eq(part)
        & master["condition"].eq(condition)
        & master["status"].eq("evaluated")
    ].copy()


def _rank_rows(master: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    master = master.copy()
    master["rank_part3_full_macro_f1"] = np.nan
    master["rank_primary_full_macro_f1"] = np.nan
    master["is_part3_winner"] = False

    part3_full = _display_rows(master, part="Part 3", condition="full")
    part3_sorted = part3_full.sort_values(
        ["macro_f1_mean_outer_fold", "macro_f1_pooled_oof"],
        ascending=[False, False],
        kind="mergesort",
    )
    if part3_sorted.empty:
        raise ValueError("No evaluated full-condition Part 3 models were found.")
    winner = str(part3_sorted.iloc[0]["model"])
    for rank, index in enumerate(part3_sorted.index, start=1):
        master.loc[index, "rank_part3_full_macro_f1"] = rank
    winner_index = part3_sorted.index[0]
    master.loc[winner_index, "is_part3_winner"] = True

    primary = master.loc[
        master["part"].isin(["Part 3", "Phase 4"])
        & master["condition"].eq("full")
        & master["status"].eq("evaluated")
    ]
    primary_sorted = primary.sort_values(
        ["macro_f1_mean_outer_fold", "macro_f1_pooled_oof"],
        ascending=[False, False],
        kind="mergesort",
    )
    for rank, index in enumerate(primary_sorted.index, start=1):
        master.loc[index, "rank_primary_full_macro_f1"] = rank

    master["rank_part3_full_macro_f1"] = master[
        "rank_part3_full_macro_f1"
    ].astype("Int64")
    master["rank_primary_full_macro_f1"] = master[
        "rank_primary_full_macro_f1"
    ].astype("Int64")
    return master, winner


def _build_part3_rows(reports_dir: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    legacy = pd.read_csv(reports_dir / "part3_consolidation" / "model_comparison.csv")
    labels = legacy.drop_duplicates(["model", "condition"]).set_index(
        ["model", "condition"]
    )
    rows: list[dict[str, Any]] = []
    reference_oof: pd.DataFrame | None = None

    for report_name in PART3_SOURCES:
        folder = reports_dir / report_name
        folds = pd.read_csv(folder / "fold_metrics.csv")
        summary = pd.read_csv(folder / "summary.csv")
        pooled = pd.read_csv(folder / "pooled_oof_metrics.csv")
        oof_all = pd.read_csv(folder / "oof_predictions.csv")
        groups = folds.groupby(["model", "condition"], sort=True)
        for (model, condition), fold_group in groups:
            summary_group = summary.loc[
                summary["model"].eq(model)
                & summary["condition"].eq(condition)
            ]
            pooled_group = pooled.loc[
                pooled["model"].eq(model)
                & pooled["condition"].eq(condition)
            ]
            oof = _validate_group_artifacts(
                model=model,
                condition=condition,
                seed=None,
                folds=folds,
                summary=summary,
                pooled=pooled,
                oof_all=oof_all,
            )
            if reference_oof is None:
                reference_oof = oof
            else:
                validate_oof_alignment(
                    reference_oof,
                    oof,
                    description=f"{report_name}/{model}/{condition}",
                )
            legacy_row = labels.loc[(model, condition)]
            runtime = float("nan")
            protocol = (
                "Part 3 nested evaluation: five outer and three inner "
                "HOSPCODE-grouped StratifiedGroupKFold folds; seed 42."
            )
            rows.append(
                _metric_row(
                    part="Part 3",
                    model=model,
                    model_label=str(legacy_row["model_label"]),
                    condition=condition,
                    seed=None,
                    status="evaluated",
                    feature_count=int(legacy_row["feature_count"]),
                    n_outer_folds=len(fold_group),
                    n_oof=len(oof),
                    fold_metrics=fold_group,
                    pooled_metrics=pooled_group.iloc[0],
                    runtime_seconds=runtime,
                    source_artifacts=(
                        f"{report_name}/fold_metrics.csv;"
                        f"{report_name}/pooled_oof_metrics.csv;"
                        f"{report_name}/oof_predictions.csv"
                    ),
                    metric_precision="Committed full-precision CSV metrics.",
                    evaluation_protocol=protocol,
                    note=(
                        "Runtime not recorded in the source experiment metadata."
                    ),
                )
            )
    if reference_oof is None:
        raise ValueError("No Part 3 OOF predictions were found.")
    return rows, reference_oof


def _build_mlp_rows(
    reports_dir: Path,
    reference_oof: pd.DataFrame,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    folder = reports_dir / "torch_mlp_full"
    folds = pd.read_csv(folder / "fold_metrics.csv")
    summary = pd.read_csv(folder / "summary.csv")
    pooled = pd.read_csv(folder / "pooled_oof_metrics.csv")
    oof_all = pd.read_csv(folder / "oof_predictions.csv")
    expected_seeds = sorted(folds["seed"].unique().tolist())
    if len(expected_seeds) != 3:
        raise ValueError(
            f"Expected three MLP training seeds, found {expected_seeds}."
        )
    rows = []
    oof_by_seed: list[pd.DataFrame] = []
    for seed in expected_seeds:
        fold_group = folds.loc[folds["seed"].eq(seed)]
        pooled_group = pooled.loc[pooled["seed"].eq(seed)]
        oof = _validate_group_artifacts(
            model="torch_mlp",
            condition="full",
            seed=int(seed),
            folds=folds,
            summary=summary,
            pooled=pooled,
            oof_all=oof_all,
        )
        validate_oof_alignment(
            reference_oof,
            oof,
            description=f"torch_mlp seed={seed}",
        )
        oof_by_seed.append(oof.assign(seed=int(seed)))
        runtime = float(fold_group["fold_runtime_seconds"].sum())
        rows.append(
            _metric_row(
                part="Phase 4",
                model="torch_mlp",
                model_label="PyTorch MLP",
                condition="full",
                seed=int(seed),
                status="evaluated",
                feature_count=20,
                n_outer_folds=len(fold_group),
                n_oof=len(oof),
                fold_metrics=fold_group,
                pooled_metrics=pooled_group.iloc[0],
                runtime_seconds=runtime,
                source_artifacts=(
                    "torch_mlp_full/fold_metrics.csv;"
                    "torch_mlp_full/pooled_oof_metrics.csv;"
                    "torch_mlp_full/oof_predictions.csv"
                ),
                metric_precision="Committed full-precision CSV metrics.",
                evaluation_protocol=(
                    "Five shared HOSPCODE-grouped outer folds; three "
                    "training seeds; three grouped inner folds for early "
                    "stopping and median-epoch refit."
                ),
                note=(
                    "Runtime is the sum of five fold evaluation times; "
                    "Part 3 runtimes were not recorded and are not comparable."
                ),
            )
        )
    return rows, folds, pd.concat(oof_by_seed, ignore_index=True)


def _build_part2_context_rows(
    reports_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    legacy = pd.read_csv(reports_dir / "part3_consolidation" / "model_comparison.csv")
    rows: list[dict[str, Any]] = []
    not_evaluated: list[dict[str, Any]] = []
    for record in legacy.to_dict("records"):
        model = str(record["model"])
        if model in PART2_MODELS and record["status"] == "evaluated":
            rows.append(
                _metric_row(
                    part="Part 2 baseline",
                    model=model,
                    model_label=str(record["model_label"]),
                    condition=str(record["condition"]),
                    seed=None,
                    status="evaluated",
                    feature_count=int(record["feature_count"]),
                    n_outer_folds=int(record["n_outer_folds"]),
                    n_oof=int(record["n_oof"]),
                    metric_precision=(
                        "Saved notebook metrics rounded to four decimal places."
                    ),
                    evaluation_protocol=(
                        "Part 2 five-fold hospital-grouped evaluation; "
                        "not the nested Part 3 model-selection protocol."
                    ),
                    source_artifacts=str(record["fold_source"])
                    + "; "
                    + str(record["pooled_source"]),
                    note=(
                        "Context baseline only; not included in the primary "
                        "Part 3-versus-MLP ranking."
                    ),
                )
            )
            row = rows[-1]
            for new, old in (
                ("macro_f1_mean_outer_fold", "fold_macro_f1_mean"),
                ("macro_f1_sd_outer_fold", "fold_macro_f1_sd"),
                ("macro_f1_pooled_oof", "pooled_oof_macro_f1"),
                ("accuracy_mean_outer_fold", "fold_accuracy_mean"),
                ("accuracy_sd_outer_fold", "fold_accuracy_sd"),
                ("accuracy_pooled_oof", "pooled_oof_accuracy"),
                ("balanced_accuracy_mean_outer_fold", "fold_balanced_accuracy_mean"),
                ("balanced_accuracy_sd_outer_fold", "fold_balanced_accuracy_sd"),
                ("balanced_accuracy_pooled_oof", "pooled_oof_balanced_accuracy"),
                ("roc_auc_mean_outer_fold", "fold_macro_roc_auc_mean"),
                ("roc_auc_sd_outer_fold", "fold_macro_roc_auc_sd"),
            ):
                row[new] = record[old]
        elif record["status"] == "not_evaluated":
            not_evaluated.append(
                _metric_row(
                    part="Part 3",
                    model=model,
                    model_label=str(record["model_label"]),
                    condition=str(record["condition"]),
                    seed=None,
                    status="not_evaluated",
                    feature_count=int(record["feature_count"]),
                    n_outer_folds=0,
                    n_oof=0,
                    metric_precision="No source metrics; intentionally blank.",
                    evaluation_protocol=(
                        "Not run; do not infer or impute metrics."
                    ),
                    source_artifacts=str(record["availability_note"]),
                    note=str(record["availability_note"]),
                )
            )
    return rows, not_evaluated


def build_master_comparison(
    reports_dir: Path,
) -> tuple[
    pd.DataFrame,
    str,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load, cross-check, and rank committed Part 3, MLP, and baseline metrics."""
    part3_rows, reference_oof = _build_part3_rows(reports_dir)
    mlp_rows, mlp_folds, mlp_oof = _build_mlp_rows(
        reports_dir,
        reference_oof,
    )
    part2_rows, missing_rows = _build_part2_context_rows(reports_dir)

    master = pd.DataFrame(part2_rows + part3_rows + missing_rows + mlp_rows)
    master, winner = _rank_rows(master)

    winner_source = str(
        master.loc[
            master["model"].eq(winner)
            & master["condition"].eq("full")
            & master["part"].eq("Part 3"),
            "source_artifacts",
        ].iloc[0]
    ).split("/", 1)[0]
    winner_oof = _select_oof_group(
        pd.read_csv(reports_dir / winner_source / "oof_predictions.csv"),
        model=winner,
        condition="full",
    )
    mlp_oof = mlp_oof.reset_index(drop=True)
    winner_label = str(
        master.loc[
            master["model"].eq(winner)
            & master["condition"].eq("full")
            & master["part"].eq("Part 3"),
            "model_label",
        ].iloc[0]
    )
    class_frames = []
    for model, seed, group in [
        (winner, None, winner_oof),
        *[
            ("torch_mlp", int(seed), group.drop(columns="seed"))
            for seed, group in mlp_oof.groupby("seed", sort=True)
        ],
    ]:
        precision, recall, f1, support = precision_recall_fscore_support(
            group["y_true"].to_numpy(),
            group["y_pred"].to_numpy(),
            labels=list(LABELS),
            zero_division=0,
        )
        label = winner_label if model == winner else "PyTorch MLP"
        class_frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "model_label": label,
                    "seed": seed,
                    "class": list(LABELS),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": support,
                }
            )
        )
    class_comparison = pd.concat(class_frames, ignore_index=True)

    paired, paired_summary, paired_seed_summary = build_paired_fold_comparison(
        pd.read_csv(reports_dir / winner_source / "fold_metrics.csv").query(
            "model == @winner and condition == 'full'"
        ),
        mlp_folds,
        winner_model=winner,
    )
    return master, winner, paired, paired_summary, paired_seed_summary, class_comparison


def build_paired_fold_comparison(
    winner_folds: pd.DataFrame,
    mlp_folds: pd.DataFrame,
    *,
    winner_model: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join MLP and winner scores by the shared outer fold, then summarize."""
    winner = winner_folds.loc[:, ["fold", "macro_f1"]].copy()
    if winner["fold"].duplicated().any() or set(winner["fold"]) != set(range(5)):
        raise ValueError("Winner metrics must contain exactly one row per outer fold.")
    if not {"fold", "macro_f1", "seed"}.issubset(mlp_folds.columns):
        raise ValueError("MLP fold metrics require fold, macro_f1, and seed.")

    paired_frames = []
    for seed, mlp_seed in mlp_folds.groupby("seed", sort=True):
        if mlp_seed["fold"].duplicated().any() or set(mlp_seed["fold"]) != set(
            winner["fold"]
        ):
            raise ValueError(
                f"MLP seed {seed} does not contain the winner's five outer folds."
            )
        joined = mlp_seed.loc[:, ["seed", "fold", "macro_f1"]].merge(
            winner.rename(columns={"macro_f1": "winner_macro_f1"}),
            on="fold",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise ValueError(
                f"MLP seed {seed} and winner outer folds do not align."
            )
        joined = joined.drop(columns="_merge").rename(
            columns={"macro_f1": "mlp_macro_f1"}
        )
        joined["winner_model"] = winner_model
        joined["difference_mlp_minus_winner"] = (
            joined["mlp_macro_f1"] - joined["winner_macro_f1"]
        )
        paired_frames.append(joined)
    paired = pd.concat(paired_frames, ignore_index=True).sort_values(
        ["seed", "fold"]
    )

    summary = (
        paired.groupby("seed")["difference_mlp_minus_winner"]
        .agg(["mean", "std", "count", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_paired_difference",
                "std": "sample_sd_paired_difference_folds",
                "count": "n_outer_folds",
                "min": "min_paired_difference",
                "max": "max_paired_difference",
            }
        )
    )
    summary["mlp_higher_folds"] = paired.groupby("seed")[
        "difference_mlp_minus_winner"
    ].apply(lambda values: int((values > 0).sum())).to_numpy()
    summary["winner_higher_folds"] = paired.groupby("seed")[
        "difference_mlp_minus_winner"
    ].apply(lambda values: int((values < 0).sum())).to_numpy()
    summary["tied_folds"] = paired.groupby("seed")[
        "difference_mlp_minus_winner"
    ].apply(lambda values: int((values == 0).sum())).to_numpy()

    seed_means = summary["mean_paired_difference"].to_numpy(dtype=float)
    across_seed = pd.DataFrame(
        [
            {
                "winner_model": winner_model,
                "n_training_seeds": len(seed_means),
                "n_outer_folds_per_seed": 5,
                "mean_paired_difference_across_seeds": float(seed_means.mean()),
                "sample_sd_across_seed_mean_differences": float(
                    seed_means.std(ddof=1)
                ),
                "minimum_seed_mean_difference": float(seed_means.min()),
                "maximum_seed_mean_difference": float(seed_means.max()),
                "interpretation": (
                    "Descriptive aggregation of three seed-specific five-fold "
                    "means; the 15 seed-fold rows are not treated as independent."
                ),
            }
        ]
    )
    return paired.reset_index(drop=True), summary, across_seed


def _mlp_seed_summary(master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mlp = master.loc[
        master["part"].eq("Phase 4")
        & master["condition"].eq("full")
        & master["status"].eq("evaluated")
    ].sort_values("seed")
    per_seed = mlp.loc[
        :,
        [
            "seed",
            "macro_f1_mean_outer_fold",
            "macro_f1_sd_outer_fold",
            "macro_f1_pooled_oof",
            "accuracy_mean_outer_fold",
            "accuracy_sd_outer_fold",
            "accuracy_pooled_oof",
            "balanced_accuracy_mean_outer_fold",
            "balanced_accuracy_sd_outer_fold",
            "balanced_accuracy_pooled_oof",
            "roc_auc_mean_outer_fold",
            "roc_auc_sd_outer_fold",
            "runtime_seconds",
        ],
    ].copy()
    summary_rows = []
    for metric in METRICS:
        fold_values = mlp[f"{metric}_mean_outer_fold"].to_numpy(dtype=float)
        pooled_column = f"{metric}_pooled_oof"
        pooled_values = (
            mlp[pooled_column].to_numpy(dtype=float)
            if pooled_column in mlp.columns
            else np.full(len(mlp), np.nan)
        )
        summary_rows.append(
            {
                "metric": metric,
                "mean_across_seed_fold_means": float(fold_values.mean()),
                "sample_sd_across_seed_fold_means": float(
                    fold_values.std(ddof=1)
                ),
                "mean_across_seed_pooled_oof": float(pooled_values.mean())
                if np.isfinite(pooled_values).all()
                else np.nan,
                "sample_sd_across_seed_pooled_oof": float(
                    pooled_values.std(ddof=1)
                )
                if np.isfinite(pooled_values).all()
                else np.nan,
                "n_training_seeds": len(mlp),
            }
        )
    return per_seed, pd.DataFrame(summary_rows)


def _figure_label(row: pd.Series) -> str:
    text = str(row["model_label"])
    if pd.notna(row["seed"]):
        text += f" (seed {int(row['seed'])})"
    return text


def create_comparison_figures(
    master: pd.DataFrame,
    paired: pd.DataFrame,
    figure_dir: Path,
) -> list[Path]:
    """Generate the five requested comparison figures from the master table."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "Part 2 baseline": "#8c8c8c",
        "Part 3": "#2878B5",
        "Phase 4": "#E07A24",
    }
    files: list[Path] = []

    evaluated = master.loc[master["status"].eq("evaluated")].copy()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(17, 10),
        gridspec_kw={"width_ratios": [3.4, 1.4]},
    )
    for axis, condition, title in (
        (axes[0], "full", "Full feature condition"),
        (axes[1], "no_rfv", "No-RFV condition"),
    ):
        data = evaluated.loc[evaluated["condition"].eq(condition)].copy()
        data = data.sort_values(
            ["macro_f1_mean_outer_fold", "part", "model_label"],
            ascending=[True, True, True],
        )
        y = np.arange(len(data))
        axis.barh(
            y,
            data["macro_f1_mean_outer_fold"],
            xerr=data["macro_f1_sd_outer_fold"],
            color=[colors[part] for part in data["part"]],
            capsize=3,
            alpha=0.9,
        )
        axis.set_yticks(y, [_figure_label(row) for _, row in data.iterrows()])
        axis.set_xlim(0, 0.6)
        axis.set_xlabel("Mean outer-fold Macro-F1 (sample SD error bars)")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
    fig.legend(
        handles=[
            Patch(facecolor=color, label=part)
            for part, color in colors.items()
        ],
        loc="lower center",
        ncol=3,
    )
    fig.suptitle("Macro-F1 comparison by feature condition")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = figure_dir / "fig01_model_macro_f1.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    mlp = master.loc[
        master["part"].eq("Phase 4")
        & master["condition"].eq("full")
        & master["status"].eq("evaluated")
    ].sort_values("seed")
    fig, axis = plt.subplots(figsize=(8, 6))
    for position, (_, row) in enumerate(mlp.iterrows()):
        seed = int(row["seed"])
        seed_folds = paired.loc[paired["seed"].eq(seed)].sort_values("fold")
        values = seed_folds["mlp_macro_f1"].to_numpy(dtype=float)
        offsets = np.linspace(-0.16, 0.16, len(values))
        color = colors["Phase 4"]
        axis.scatter(
            position + offsets,
            values,
            color=color,
            alpha=0.65,
            label="Outer-fold score" if position == 0 else None,
            zorder=3,
        )
        axis.errorbar(
            position,
            row["macro_f1_mean_outer_fold"],
            yerr=row["macro_f1_sd_outer_fold"],
            fmt="D",
            color="#8c3f00",
            capsize=5,
            label="Mean ± sample SD across five folds" if position == 0 else None,
            zorder=4,
        )
    axis.set_xticks(
        np.arange(len(mlp)),
        [f"Seed {int(seed)}" for seed in mlp["seed"]],
    )
    axis.set_ylim(0, 0.5)
    axis.set_ylabel("Macro-F1")
    axis.set_title("MLP seed sensitivity on the common outer folds")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = figure_dir / "fig02_mlp_seed_macro_f1.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    fig, axis = plt.subplots(figsize=(9, 6))
    for seed, group in paired.groupby("seed", sort=True):
        axis.plot(
            group["fold"] + 1,
            group["difference_mlp_minus_winner"],
            marker="o",
            linewidth=1.8,
            label=f"MLP seed {int(seed)}",
        )
    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set_xticks(range(1, 6), [f"Fold {n}" for n in range(1, 6)])
    winner_label = str(
        master.loc[
            master["model"].eq(paired["winner_model"].iloc[0])
            & master["part"].eq("Part 3")
            & master["condition"].eq("full"),
            "model_label",
        ].iloc[0]
    )
    axis.set_ylabel(f"MLP Macro-F1 − {winner_label} Macro-F1")
    axis.set_title("Paired outer-fold Macro-F1 differences")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = figure_dir / "fig03_paired_elastic_net_mlp_macro_f1.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    full = evaluated.loc[evaluated["condition"].eq("full")].copy()
    full = full.sort_values(
        ["macro_f1_mean_outer_fold", "part", "model_label"],
        ascending=[True, True, True],
    )
    labels = [_figure_label(row) for _, row in full.iterrows()]
    positions = np.arange(len(full))
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
    for axis, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "balanced_accuracy", "Balanced accuracy"),
    ):
        axis.barh(
            positions,
            full[f"{metric}_mean_outer_fold"],
            xerr=full[f"{metric}_sd_outer_fold"],
            color=[colors[part] for part in full["part"]],
            capsize=3,
            alpha=0.9,
        )
        axis.set_xlim(0, 1)
        axis.set_xlabel(f"Mean outer-fold {title.lower()} (sample SD)")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(positions, labels)
    fig.suptitle("Accuracy metrics — full feature condition")
    fig.tight_layout()
    path = figure_dir / "fig04_accuracy_balanced_accuracy.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    auc = full.loc[full["roc_auc_mean_outer_fold"].notna()].sort_values(
        ["roc_auc_mean_outer_fold", "part", "model_label"],
        ascending=[True, True, True],
    )
    fig, axis = plt.subplots(figsize=(12, 8))
    y = np.arange(len(auc))
    axis.barh(
        y,
        auc["roc_auc_mean_outer_fold"],
        xerr=auc["roc_auc_sd_outer_fold"],
        color=[colors[part] for part in auc["part"]],
        capsize=3,
        alpha=0.9,
    )
    axis.set_yticks(y, [_figure_label(row) for _, row in auc.iterrows()])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Mean fold macro one-vs-rest ROC-AUC (sample SD)")
    axis.set_title("ROC-AUC — full feature condition; valid fold estimates only")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path = figure_dir / "fig05_roc_auc.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    files.append(path)
    return files


def generate_issue19_outputs(
    reports_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Write all Issue #19 tables and figures from committed report artifacts."""
    master, winner, paired, paired_summary, paired_seed_summary, class_metrics = (
        build_master_comparison(reports_dir)
    )
    mlp_seed_summary, mlp_across_seed_summary = _mlp_seed_summary(master)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "master_comparison.csv": master,
        "paired_fold_comparison.csv": paired,
        "paired_fold_summary.csv": paired_summary,
        "paired_seed_summary.csv": paired_seed_summary,
        "mlp_seed_summary.csv": mlp_seed_summary,
        "mlp_across_seed_summary.csv": mlp_across_seed_summary,
        "class_metrics_comparison.csv": class_metrics,
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)
    figures = create_comparison_figures(
        master,
        paired,
        output_dir / "figures",
    )
    return {
        "master": master,
        "winner": winner,
        "paired": paired,
        "paired_summary": paired_summary,
        "paired_seed_summary": paired_seed_summary,
        "mlp_seed_summary": mlp_seed_summary,
        "mlp_across_seed_summary": mlp_across_seed_summary,
        "class_metrics": class_metrics,
        "figures": figures,
    }
