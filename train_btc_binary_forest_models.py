"""Train separate calibrated random forests for BTC tops and bottoms.

Each side is an independent binary problem: top versus not-top and bottom
versus not-bottom. Hyperparameters and probability calibration are selected
separately because the two event types need not depend on the same features or
forest complexity. The evaluation split is identical to the multiclass models.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
    feature_columns,
    probability_metrics,
    read_training_table,
)
from train_btc_random_forest_model import (
    DEFAULT_CANDIDATES,
    RandomForestSpec,
    RandomForestTrainingConfig,
    _fit_forest,
)


DEFAULT_TOP_MODEL_OUTPUT = Path("btc_top_random_forest_model.joblib")
DEFAULT_BOTTOM_MODEL_OUTPUT = Path("btc_bottom_random_forest_model.joblib")
DEFAULT_SCORES_OUTPUT = Path("btc_top_bottom_binary_scores.csv")
DEFAULT_REPORT_OUTPUT = Path("btc_top_bottom_binary_report.json")
SCHEMA_VERSION = 2


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def binary_log_loss(target: np.ndarray, probability: np.ndarray) -> float:
    target = np.asarray(target, dtype=float)
    probability = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0 - 1e-12)
    if target.shape != probability.shape:
        raise ValueError("Binary target and probability shapes must match")
    return float(
        -np.mean(target * np.log(probability) + (1.0 - target) * np.log1p(-probability))
    )


def apply_binary_calibration(
    probability: np.ndarray, log_temperature: float, intercept: float
) -> np.ndarray:
    """Apply binary temperature scaling plus a class-prior intercept."""

    probability = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0 - 1e-12)
    temperature = float(np.exp(np.clip(log_temperature, -5.0, 5.0)))
    logit = np.log(probability) - np.log1p(-probability)
    return _sigmoid(logit / temperature + float(intercept))


def fit_binary_calibration(
    probability: np.ndarray, target: np.ndarray
) -> tuple[float, float, float]:
    """Fit temperature/intercept calibration by binary log loss."""

    probability = np.asarray(probability, dtype=float)
    target = np.asarray(target, dtype=float)
    if set(np.unique(target)) != {0.0, 1.0}:
        raise ValueError("Binary calibration requires both target classes")

    def objective(vector: np.ndarray) -> float:
        calibrated = apply_binary_calibration(probability, vector[0], vector[1])
        return binary_log_loss(target, calibrated) + 1e-7 * float(vector[1] ** 2)

    result = minimize(
        objective,
        x0=np.zeros(2, dtype=float),
        method="L-BFGS-B",
        bounds=[(-5.0, 5.0), (-10.0, 10.0)],
    )
    if not result.success:
        raise RuntimeError(f"Binary calibration failed: {result.message}")
    return float(result.x[0]), float(result.x[1]), float(result.fun)


def positive_probabilities(
    model: object, x: np.ndarray, positive_label: str
) -> np.ndarray:
    classes = list(model.classes_)
    if positive_label not in classes or len(classes) != 2:
        raise ValueError(
            f"Binary model classes are {classes}; missing positive label {positive_label}"
        )
    return np.asarray(model.predict_proba(x), dtype=float)[:, classes.index(positive_label)]


def binary_probability_metrics(
    target: np.ndarray, probability: np.ndarray
) -> dict[str, object]:
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as exc:
        raise RuntimeError("Metrics require scikit-learn") from exc
    target = np.asarray(target, dtype=int)
    probability = np.asarray(probability, dtype=float)
    predicted = probability >= 0.5
    true_positive = int(np.sum(predicted & (target == 1)))
    false_positive = int(np.sum(predicted & (target == 0)))
    false_negative = int(np.sum(~predicted & (target == 1)))
    true_negative = int(np.sum(~predicted & (target == 0)))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    return {
        "rows": int(len(target)),
        "positive_rows": int(target.sum()),
        "prevalence": float(target.mean()),
        "log_loss": binary_log_loss(target, probability),
        "brier": float(np.mean((probability - target) ** 2)),
        "average_precision": float(average_precision_score(target, probability)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "threshold_0_5": {
            "precision": precision,
            "recall": recall,
            "confusion_matrix": [
                [true_negative, false_positive],
                [false_negative, true_positive],
            ],
        },
    }


def combine_binary_probabilities(
    top_probability: np.ndarray, bottom_probability: np.ndarray
) -> np.ndarray:
    """Convert two one-vs-rest probabilities into one three-class distribution.

    Each binary probability is first converted to odds against its negative
    class. The none class receives baseline odds one, after which all three
    values are normalized. Independent probabilities remain available in the
    score output because this combination is an explicit modeling assumption.
    """

    top = np.clip(np.asarray(top_probability, dtype=float), 1e-12, 1.0 - 1e-12)
    bottom = np.clip(
        np.asarray(bottom_probability, dtype=float), 1e-12, 1.0 - 1e-12
    )
    if top.shape != bottom.shape:
        raise ValueError("Top and bottom probabilities must have the same shape")
    top_odds = top / (1.0 - top)
    bottom_odds = bottom / (1.0 - bottom)
    denominator = 1.0 + top_odds + bottom_odds
    return np.column_stack(
        [1.0 / denominator, top_odds / denominator, bottom_odds / denominator]
    )


def binary_oof_probabilities(
    x: np.ndarray,
    target: np.ndarray,
    positive_label: str,
    spec: RandomForestSpec,
    config: RandomForestTrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as exc:
        raise RuntimeError("Training requires scikit-learn") from exc
    splitter = TimeSeriesSplit(
        n_splits=config.cv_splits,
        gap=config.purge_gap_days,
    )
    probability = np.full(len(target), np.nan, dtype=float)
    labels = np.where(target == 1, positive_label, "other")
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(x)):
        if len(np.unique(labels[train_indices])) != 2:
            raise RuntimeError(
                f"A chronological {positive_label} fold lacks a target class"
            )
        model = _fit_forest(
            x[train_indices],
            labels[train_indices],
            spec,
            config.selection_trees,
            config.n_jobs,
            config.random_seed + fold,
        )
        probability[validation_indices] = positive_probabilities(
            model, x[validation_indices], positive_label
        )
    mask = np.isfinite(probability)
    if not mask.any():
        raise RuntimeError("Binary time-series CV produced no probabilities")
    return probability, mask


def select_binary_spec(
    x: np.ndarray,
    target: np.ndarray,
    positive_label: str,
    config: RandomForestTrainingConfig,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[
    RandomForestSpec,
    list[dict[str, object]],
    float,
    float,
]:
    if not candidates:
        raise ValueError("At least one forest candidate is required")
    results: list[dict[str, object]] = []
    calibrations: dict[str, tuple[float, float]] = {}
    for spec in candidates:
        oof, mask = binary_oof_probabilities(
            x, target, positive_label, spec, config
        )
        log_temperature, intercept, calibrated_loss = fit_binary_calibration(
            oof[mask], target[mask]
        )
        results.append(
            {
                "spec": asdict(spec),
                "oof_raw_log_loss": binary_log_loss(target[mask], oof[mask]),
                "oof_calibrated_log_loss": calibrated_loss,
                "oof_rows": int(mask.sum()),
            }
        )
        calibrations[spec.name] = (log_temperature, intercept)
    selected_row = min(results, key=lambda row: row["oof_calibrated_log_loss"])
    selected_name = str(selected_row["spec"]["name"])
    selected = next(spec for spec in candidates if spec.name == selected_name)
    log_temperature, intercept = calibrations[selected.name]
    return selected, results, log_temperature, intercept


def evaluate_binary_side(
    x_train: np.ndarray,
    target_train: np.ndarray,
    x_holdout: np.ndarray,
    target_holdout: np.ndarray,
    positive_label: str,
    config: RandomForestTrainingConfig,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[dict[str, object], np.ndarray, RandomForestSpec]:
    selected, candidate_report, log_temperature, intercept = select_binary_spec(
        x_train,
        target_train,
        positive_label,
        config,
        candidates,
    )
    train_labels = np.where(target_train == 1, positive_label, "other")
    model = _fit_forest(
        x_train,
        train_labels,
        selected,
        config.final_trees,
        config.n_jobs,
        config.random_seed,
    )
    raw = positive_probabilities(model, x_holdout, positive_label)
    calibrated = apply_binary_calibration(raw, log_temperature, intercept)
    report = {
        "selected_spec": asdict(selected),
        "candidate_selection": candidate_report,
        "calibration": {
            "temperature": float(np.exp(log_temperature)),
            "log_temperature": log_temperature,
            "intercept": intercept,
        },
        "holdout_raw": binary_probability_metrics(target_holdout, raw),
        "holdout_calibrated": binary_probability_metrics(
            target_holdout, calibrated
        ),
    }
    return report, calibrated, selected


def fit_deployment_binary_model(
    x: np.ndarray,
    target: np.ndarray,
    positive_label: str,
    spec: RandomForestSpec,
    config: RandomForestTrainingConfig,
) -> tuple[dict[str, object], np.ndarray]:
    oof, mask = binary_oof_probabilities(x, target, positive_label, spec, config)
    log_temperature, intercept, calibration_loss = fit_binary_calibration(
        oof[mask], target[mask]
    )
    labels = np.where(target == 1, positive_label, "other")
    model = _fit_forest(
        x,
        labels,
        spec,
        config.final_trees,
        config.n_jobs,
        config.random_seed,
    )
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_family": "calibrated_binary_random_forest",
        "positive_label": positive_label,
        "model": model,
        "feature_columns": None,
        "random_forest_spec": asdict(spec),
        "log_temperature": log_temperature,
        "calibration_intercept": intercept,
        "oof_rows_used_for_calibration": int(mask.sum()),
        "oof_calibration_log_loss": calibration_loss,
    }
    return artifact, model.feature_importances_


def score_binary_artifact(
    table: pd.DataFrame, artifact: dict[str, object]
) -> np.ndarray:
    columns = list(artifact["feature_columns"])
    missing = sorted(set(columns).difference(table.columns))
    if missing:
        raise ValueError("Prepared data is missing: " + ", ".join(missing))
    x = table[columns].to_numpy(dtype=float)
    raw = positive_probabilities(
        artifact["model"], x, str(artifact["positive_label"])
    )
    return apply_binary_calibration(
        raw,
        float(artifact["log_temperature"]),
        float(artifact["calibration_intercept"]),
    )


def train_and_score_binary_models(
    table: pd.DataFrame,
    config: RandomForestTrainingConfig,
    fourier_periods: tuple[float, ...],
    fourier_harmonics: int,
    candidates: tuple[RandomForestSpec, ...] = DEFAULT_CANDIDATES,
) -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    pd.DataFrame,
]:
    confirmed = table.loc[
        table["label_confirmed"].astype(bool) & table["label"].isin(LABELS)
    ].copy()
    if len(confirmed) <= config.holdout_days + 100:
        raise RuntimeError("Not enough confirmed rows for the requested holdout")
    holdout_start = confirmed.index[-config.holdout_days]
    train_cutoff = holdout_start - pd.Timedelta(days=config.purge_gap_days)
    train = confirmed.loc[confirmed.index < train_cutoff]
    holdout = confirmed.loc[confirmed.index >= holdout_start]
    columns = feature_columns(table, include_fourier=True)
    x_train = train[columns].to_numpy(dtype=float)
    x_holdout = holdout[columns].to_numpy(dtype=float)

    evaluation: dict[str, dict[str, object]] = {}
    holdout_side_probability: dict[str, np.ndarray] = {}
    selected_specs: dict[str, RandomForestSpec] = {}
    for side in ("top", "bottom"):
        target_train = train["label"].eq(side).to_numpy(dtype=int)
        target_holdout = holdout["label"].eq(side).to_numpy(dtype=int)
        side_report, calibrated, selected = evaluate_binary_side(
            x_train,
            target_train,
            x_holdout,
            target_holdout,
            side,
            config,
            candidates,
        )
        evaluation[side] = side_report
        holdout_side_probability[side] = calibrated
        selected_specs[side] = selected

    combined_holdout = combine_binary_probabilities(
        holdout_side_probability["top"], holdout_side_probability["bottom"]
    )
    x_all = confirmed[columns].to_numpy(dtype=float)
    artifacts: dict[str, dict[str, object]] = {}
    feature_importances: dict[str, dict[str, float]] = {}
    for side in ("top", "bottom"):
        target_all = confirmed["label"].eq(side).to_numpy(dtype=int)
        artifact, importance = fit_deployment_binary_model(
            x_all,
            target_all,
            side,
            selected_specs[side],
            config,
        )
        artifact["feature_columns"] = columns
        artifact["fourier_periods_days"] = fourier_periods
        artifact["fourier_harmonics"] = fourier_harmonics
        artifact["trained_through"] = confirmed.index.max().date().isoformat()
        artifacts[side] = artifact
        ordered = sorted(
            zip(columns, importance), key=lambda pair: pair[1], reverse=True
        )
        feature_importances[side] = {
            column: float(value) for column, value in ordered
        }

    independent_top = score_binary_artifact(table, artifacts["top"])
    independent_bottom = score_binary_artifact(table, artifacts["bottom"])
    combined = combine_binary_probabilities(independent_top, independent_bottom)
    scores = table[
        ["PriceUSD", *RAW_FEATURE_COLUMNS, "label", "label_confirmed"]
    ].copy()
    scores["independent_probability_top"] = independent_top
    scores["independent_probability_bottom"] = independent_bottom
    for index, label in enumerate(LABELS):
        scores[f"probability_{label}"] = combined[:, index]
    scores["predicted_label"] = np.asarray(LABELS, dtype=object)[
        np.argmax(combined, axis=1)
    ]
    scores["prediction_confidence"] = combined.max(axis=1)
    scores["evaluation_split"] = "train"
    scores.loc[
        (scores.index >= train_cutoff) & (scores.index < holdout_start),
        "evaluation_split",
    ] = "purge_gap"
    scores.loc[scores.index >= holdout_start, "evaluation_split"] = "holdout"
    scores.loc[~scores["label_confirmed"], "evaluation_split"] = "unconfirmed"

    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_family": "separate_calibrated_binary_random_forests",
        "probability_classes": list(LABELS),
        "model_feature_columns": columns,
        "feature_groups": {
            name: list(feature_columns)
            for name, feature_columns in FEATURE_GROUPS.items()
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
        "top_model": evaluation["top"],
        "bottom_model": evaluation["bottom"],
        "combined_holdout": probability_metrics(
            holdout["label"].to_numpy(dtype=object), combined_holdout
        ),
        "combination_rule": (
            "normalize [1, top_odds, bottom_odds] to obtain "
            "[P(none), P(top), P(bottom)]"
        ),
        "deployment_fit": {
            "trained_through": confirmed.index.max().date().isoformat(),
            "confirmed_rows": int(len(confirmed)),
            "top_selected_spec": asdict(selected_specs["top"]),
            "bottom_selected_spec": asdict(selected_specs["bottom"]),
        },
        "feature_importances": feature_importances,
    }
    return report, artifacts["top"], artifacts["bottom"], scores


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
    parser.add_argument("--top-model-output", type=Path, default=DEFAULT_TOP_MODEL_OUTPUT)
    parser.add_argument(
        "--bottom-model-output", type=Path, default=DEFAULT_BOTTOM_MODEL_OUTPUT
    )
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
    report, top_artifact, bottom_artifact, scores = train_and_score_binary_models(
        table,
        config,
        args.fourier_periods,
        args.fourier_harmonics,
    )
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Saving the binary forests requires joblib") from exc
    for path in (
        args.top_model_output,
        args.bottom_model_output,
        args.scores_output,
        args.report_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(top_artifact, args.top_model_output)
    joblib.dump(bottom_artifact, args.bottom_model_output)
    scores.to_csv(args.scores_output, date_format="%Y-%m-%d", float_format="%.10g")
    with args.report_output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    top = report["top_model"]["holdout_calibrated"]
    bottom = report["bottom_model"]["holdout_calibrated"]
    combined = report["combined_holdout"]
    print(f"Saved top model to {args.top_model_output}")
    print(f"Saved bottom model to {args.bottom_model_output}")
    print(f"Saved daily probabilities to {args.scores_output}")
    print(f"Saved validation report to {args.report_output}")
    print(
        f"Top holdout: log_loss={top['log_loss']:.6f}, "
        f"AP={top['average_precision']:.4f}, ROC-AUC={top['roc_auc']:.4f}"
    )
    print(
        f"Bottom holdout: log_loss={bottom['log_loss']:.6f}, "
        f"AP={bottom['average_precision']:.4f}, ROC-AUC={bottom['roc_auc']:.4f}"
    )
    print(f"Combined three-class holdout log loss={combined['log_loss']:.6f}")


if __name__ == "__main__":
    main()
