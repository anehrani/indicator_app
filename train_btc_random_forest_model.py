"""Train a calibrated random forest for BTC local-extrema probabilities.

This model uses the same prepared features, chronological split, purge gap,
label order, and probability calibration as ``train_btc_probabilistic_model``.
That makes its holdout results directly comparable with the periodic softmax
model rather than benefiting from a different evaluation protocol.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from btc_probabilistic_features import (
    DEFAULT_FOURIER_HARMONICS,
    DEFAULT_FOURIER_PERIODS,
    DEFAULT_OUTPUT as DEFAULT_DATASET,
    FEATURE_GROUPS,
    RAW_FEATURE_COLUMNS,
    parse_periods,
)
from train_btc_probabilistic_model import (
    LABELS,
    TrainingConfig,
    apply_probability_calibration,
    feature_columns,
    fit_probability_calibration,
    multiclass_log_loss,
    ordered_probabilities,
    probability_metrics,
    read_training_table,
)


DEFAULT_MODEL_OUTPUT = Path("btc_random_forest_model.joblib")
DEFAULT_SCORES_OUTPUT = Path("btc_random_forest_scores.csv")
DEFAULT_REPORT_OUTPUT = Path("btc_random_forest_report.json")
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class RandomForestSpec:
    name: str
    max_depth: int | None
    min_samples_leaf: int
    max_features: str | float


@dataclass(frozen=True)
class RandomForestTrainingConfig:
    holdout_days: int = 730
    purge_gap_days: int = 7
    cv_splits: int = 5
    selection_trees: int = 250
    final_trees: int = 600
    n_jobs: int = 1
    random_seed: int = 42


DEFAULT_CANDIDATES = (
    RandomForestSpec("depth4_leaf20_sqrt", 4, 20, "sqrt"),
    RandomForestSpec("depth6_leaf12_sqrt", 6, 12, "sqrt"),
    RandomForestSpec("depth8_leaf8_sqrt", 8, 8, "sqrt"),
    RandomForestSpec("depth6_leaf12_half", 6, 12, 0.5),
    RandomForestSpec("depth10_leaf5_half", 10, 5, 0.5),
)


def _fit_forest(
    x: np.ndarray,
    y: np.ndarray,
    spec: RandomForestSpec,
    trees: int,
    n_jobs: int,
    seed: int,
) -> object:
    if trees < 10:
        raise ValueError("Random forest requires at least 10 trees")
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise RuntimeError(
            "Training requires scikit-learn. Install requirements.txt first."
        ) from exc
    model = RandomForestClassifier(
        n_estimators=trees,
        max_depth=spec.max_depth,
        min_samples_leaf=spec.min_samples_leaf,
        max_features=spec.max_features,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=seed,
    )
    model.fit(x, y)
    return model


def forest_oof_probabilities(
    x: np.ndarray,
    y: np.ndarray,
    spec: RandomForestSpec,
    config: RandomForestTrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Create expanding-window out-of-fold probabilities for one forest."""

    try:
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as exc:
        raise RuntimeError(
            "Training requires scikit-learn. Install requirements.txt first."
        ) from exc
    splitter = TimeSeriesSplit(
        n_splits=config.cv_splits,
        gap=config.purge_gap_days,
    )
    probabilities = np.full((len(y), len(LABELS)), np.nan, dtype=float)
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(x)):
        if set(y[train_indices]) != set(LABELS):
            raise RuntimeError(
                "A chronological forest fold lacks one or more target classes"
            )
        model = _fit_forest(
            x[train_indices],
            y[train_indices],
            spec,
            config.selection_trees,
            config.n_jobs,
            config.random_seed + fold,
        )
        probabilities[validation_indices] = ordered_probabilities(
            model, x[validation_indices]
        )
    mask = np.isfinite(probabilities).all(axis=1)
    if not mask.any():
        raise RuntimeError("Forest cross-validation produced no predictions")
    return probabilities, mask


def select_forest_spec(
    x: np.ndarray,
    y: np.ndarray,
    config: RandomForestTrainingConfig,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[
    RandomForestSpec,
    list[dict[str, object]],
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
]:
    """Select forest complexity using only pre-holdout OOF probabilities."""

    if not candidates:
        raise ValueError("At least one random-forest candidate is required")
    results: list[dict[str, object]] = []
    cached: dict[str, tuple[np.ndarray, np.ndarray, float, np.ndarray]] = {}
    for spec in candidates:
        oof, mask = forest_oof_probabilities(x, y, spec, config)
        log_temperature, class_bias, calibrated_loss = fit_probability_calibration(
            oof[mask], y[mask]
        )
        results.append(
            {
                "spec": asdict(spec),
                "oof_raw_log_loss": multiclass_log_loss(y[mask], oof[mask]),
                "oof_calibrated_log_loss": calibrated_loss,
                "oof_rows": int(mask.sum()),
            }
        )
        cached[spec.name] = (oof, mask, log_temperature, class_bias)
    selected_row = min(results, key=lambda row: row["oof_calibrated_log_loss"])
    selected_name = str(selected_row["spec"]["name"])
    selected = next(spec for spec in candidates if spec.name == selected_name)
    oof, mask, log_temperature, class_bias = cached[selected.name]
    return selected, results, oof, mask, log_temperature, class_bias


def evaluate_forest_design(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    config: RandomForestTrainingConfig,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[dict[str, object], RandomForestSpec]:
    selected, candidates_report, _, _, log_temperature, class_bias = (
        select_forest_spec(x_train, y_train, config, candidates)
    )
    model = _fit_forest(
        x_train,
        y_train,
        selected,
        config.final_trees,
        config.n_jobs,
        config.random_seed,
    )
    raw = ordered_probabilities(model, x_holdout)
    calibrated = apply_probability_calibration(raw, log_temperature, class_bias)
    report = {
        "selected_spec": asdict(selected),
        "candidate_selection": candidates_report,
        "calibration": {
            "temperature": float(np.exp(log_temperature)),
            "log_temperature": log_temperature,
            "class_bias": {
                label: float(class_bias[index]) for index, label in enumerate(LABELS)
            },
        },
        "holdout_raw": probability_metrics(y_holdout, raw),
        "holdout_calibrated": probability_metrics(y_holdout, calibrated),
    }
    return report, selected


def train_and_score_random_forest(
    table: pd.DataFrame,
    config: RandomForestTrainingConfig,
    fourier_periods: tuple[float, ...],
    fourier_harmonics: int,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[dict[str, object], dict[str, object], pd.DataFrame]:
    """Evaluate periodic/baseline forests and fit the deployment forest."""

    if config.holdout_days < 30:
        raise ValueError("holdout_days must be at least 30")
    if config.cv_splits < 2:
        raise ValueError("cv_splits must be at least 2")
    if config.purge_gap_days < 0:
        raise ValueError("purge_gap_days cannot be negative")
    confirmed = table.loc[
        table["label_confirmed"].astype(bool) & table["label"].isin(LABELS)
    ].copy()
    if len(confirmed) <= config.holdout_days + 100:
        raise RuntimeError("Not enough confirmed rows for the requested holdout")
    holdout_start = confirmed.index[-config.holdout_days]
    train_cutoff = holdout_start - pd.Timedelta(days=config.purge_gap_days)
    train = confirmed.loc[confirmed.index < train_cutoff]
    holdout = confirmed.loc[confirmed.index >= holdout_start]
    if set(train["label"]) != set(LABELS) or set(holdout["label"]) != set(LABELS):
        raise RuntimeError("Chronological train and holdout must contain all labels")

    periodic_columns = feature_columns(table, include_fourier=True)
    baseline_columns = feature_columns(table, include_fourier=False)
    y_train = train["label"].to_numpy(dtype=object)
    y_holdout = holdout["label"].to_numpy(dtype=object)
    periodic_report, periodic_spec = evaluate_forest_design(
        train[periodic_columns].to_numpy(dtype=float),
        y_train,
        holdout[periodic_columns].to_numpy(dtype=float),
        y_holdout,
        config,
        candidates,
    )
    baseline_report, _ = evaluate_forest_design(
        train[baseline_columns].to_numpy(dtype=float),
        y_train,
        holdout[baseline_columns].to_numpy(dtype=float),
        y_holdout,
        config,
        candidates,
    )

    # Re-estimate calibration on full-history OOF predictions, then fit the
    # deployment forest on every confirmed label.
    x_all = confirmed[periodic_columns].to_numpy(dtype=float)
    y_all = confirmed["label"].to_numpy(dtype=object)
    full_oof, full_mask = forest_oof_probabilities(
        x_all, y_all, periodic_spec, config
    )
    final_log_temperature, final_bias, final_calibration_loss = (
        fit_probability_calibration(full_oof[full_mask], y_all[full_mask])
    )
    final_model = _fit_forest(
        x_all,
        y_all,
        periodic_spec,
        config.final_trees,
        config.n_jobs,
        config.random_seed,
    )
    all_probabilities = apply_probability_calibration(
        ordered_probabilities(
            final_model, table[periodic_columns].to_numpy(dtype=float)
        ),
        final_log_temperature,
        final_bias,
    )

    scores = table[
        ["PriceUSD", *RAW_FEATURE_COLUMNS, "label", "label_confirmed"]
    ].copy()
    for index, label in enumerate(LABELS):
        scores[f"probability_{label}"] = all_probabilities[:, index]
    scores["predicted_label"] = np.asarray(LABELS, dtype=object)[
        np.argmax(all_probabilities, axis=1)
    ]
    scores["prediction_confidence"] = all_probabilities.max(axis=1)
    scores["evaluation_split"] = "train"
    scores.loc[
        (scores.index >= train_cutoff) & (scores.index < holdout_start),
        "evaluation_split",
    ] = "purge_gap"
    scores.loc[scores.index >= holdout_start, "evaluation_split"] = "holdout"
    scores.loc[~scores["label_confirmed"], "evaluation_split"] = "unconfirmed"

    periodic_loss = periodic_report["holdout_calibrated"]["log_loss"]
    baseline_loss = baseline_report["holdout_calibrated"]["log_loss"]
    importances = sorted(
        zip(periodic_columns, final_model.feature_importances_),
        key=lambda pair: pair[1],
        reverse=True,
    )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_family": "calibrated_random_forest_classifier",
        "probability_classes": list(LABELS),
        "model_feature_columns": periodic_columns,
        "feature_groups": {
            name: list(columns) for name, columns in FEATURE_GROUPS.items()
        },
        "fourier_periods_days": list(fourier_periods),
        "fourier_harmonics": fourier_harmonics,
        "chronological_split": {
            "train_start": train.index.min().date().isoformat(),
            "train_end": train.index.max().date().isoformat(),
            "purge_gap_days": config.purge_gap_days,
            "holdout_start": holdout.index.min().date().isoformat(),
            "holdout_end": holdout.index.max().date().isoformat(),
        },
        "training_parameters": {
            "selection_trees": config.selection_trees,
            "final_trees": config.final_trees,
            "cv_splits": config.cv_splits,
            "random_seed": config.random_seed,
        },
        "periodic_model": periodic_report,
        "no_fourier_baseline": baseline_report,
        "holdout_periodic_minus_baseline_log_loss": float(
            periodic_loss - baseline_loss
        ),
        "periodic_improved_holdout_log_loss": bool(periodic_loss < baseline_loss),
        "deployment_fit": {
            "trained_through": confirmed.index.max().date().isoformat(),
            "confirmed_rows": int(len(confirmed)),
            "selected_spec": asdict(periodic_spec),
            "oof_rows_used_for_calibration": int(full_mask.sum()),
            "oof_calibration_log_loss": final_calibration_loss,
            "temperature": float(np.exp(final_log_temperature)),
            "class_bias": {
                label: float(final_bias[index]) for index, label in enumerate(LABELS)
            },
        },
        "feature_importances": {
            column: float(value) for column, value in importances
        },
    }
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_family": "calibrated_random_forest_classifier",
        "model": final_model,
        "class_order": LABELS,
        "feature_columns": periodic_columns,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "fourier_periods_days": fourier_periods,
        "fourier_harmonics": fourier_harmonics,
        "random_forest_spec": asdict(periodic_spec),
        "log_temperature": final_log_temperature,
        "class_bias": final_bias,
        "trained_through": confirmed.index.max().date().isoformat(),
    }
    return report, artifact, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--fourier-periods", type=parse_periods, default=DEFAULT_FOURIER_PERIODS
    )
    parser.add_argument(
        "--fourier-harmonics", type=int, default=DEFAULT_FOURIER_HARMONICS
    )
    parser.add_argument("--holdout-days", type=int, default=730)
    parser.add_argument("--purge-gap-days", type=int, default=7)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--selection-trees", type=int, default=250)
    parser.add_argument("--final-trees", type=int, default=600)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--scores-output", type=Path, default=DEFAULT_SCORES_OUTPUT)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_OUTPUT)
    args = parser.parse_args()

    table = read_training_table(args.dataset)
    config = RandomForestTrainingConfig(
        holdout_days=args.holdout_days,
        purge_gap_days=args.purge_gap_days,
        cv_splits=args.cv_splits,
        selection_trees=args.selection_trees,
        final_trees=args.final_trees,
        n_jobs=args.n_jobs,
        random_seed=args.seed,
    )
    report, artifact, scores = train_and_score_random_forest(
        table,
        config,
        args.fourier_periods,
        args.fourier_harmonics,
    )
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Saving the forest requires joblib") from exc
    for path in (args.model_output, args.scores_output, args.report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_output)
    scores.to_csv(args.scores_output, date_format="%Y-%m-%d", float_format="%.10g")
    with args.report_output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    periodic = report["periodic_model"]["holdout_calibrated"]
    baseline = report["no_fourier_baseline"]["holdout_calibrated"]
    print(f"Saved random forest to {args.model_output}")
    print(f"Saved daily probabilities to {args.scores_output}")
    print(f"Saved validation report to {args.report_output}")
    print(
        "Holdout log loss: "
        f"periodic={periodic['log_loss']:.6f}, "
        f"no-Fourier={baseline['log_loss']:.6f}"
    )
    print(
        "Holdout average precision: "
        f"top={periodic['average_precision_by_class']['top']:.4f}, "
        f"bottom={periodic['average_precision_by_class']['bottom']:.4f}"
    )


if __name__ == "__main__":
    main()
