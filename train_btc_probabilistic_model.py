"""Train a calibrated periodic probability model for BTC local extrema.

The classifier is a regularized multinomial logistic (softmax) model from
scikit-learn.  It returns one coherent probability distribution over
``none``, ``top`` and ``bottom``. Market/on-chain inputs are log transformed
and standardized; calendar time enters through fixed Fourier sin/cos terms.

Validation is chronological. A purge gap equal to the extrema look-ahead is
kept before the holdout so the centered target definition cannot leak across
the split. A no-Fourier model is reported as an ablation rather than assuming
that periodic terms improve unseen-data probability quality.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from btc_probabilistic_features import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_FOURIER_HARMONICS,
    DEFAULT_FOURIER_PERIODS,
    DEFAULT_OUTPUT as DEFAULT_DATASET,
    DEFAULT_RAW_START,
    FEATURE_CHANGE_LAGS,
    FEATURE_GROUPS,
    MODEL_MARKET_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    fetch_raw_model_data,
    parse_periods,
    prepare_training_table,
    read_local_annotations,
)


LABELS = ("none", "top", "bottom")
DEFAULT_MODEL_OUTPUT = Path("btc_probabilistic_model.joblib")
DEFAULT_SCORES_OUTPUT = Path("btc_probabilistic_scores.csv")
DEFAULT_REPORT_OUTPUT = Path("btc_probabilistic_report.json")
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class TrainingConfig:
    holdout_days: int = 730
    purge_gap_days: int = 7
    cv_splits: int = 5
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)


def _sklearn_imports() -> dict[str, object]:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            roc_auc_score,
        )
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "Training requires scikit-learn. Install project dependencies with "
            "'python3 -m pip install -r requirements.txt'."
        ) from exc
    return {
        "LogisticRegression": LogisticRegression,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "confusion_matrix": confusion_matrix,
        "roc_auc_score": roc_auc_score,
        "TimeSeriesSplit": TimeSeriesSplit,
        "Pipeline": Pipeline,
        "StandardScaler": StandardScaler,
    }


def read_training_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" not in frame:
        raise ValueError("Training data must contain a date column")
    dates = pd.to_datetime(frame.pop("date"), utc=True, errors="coerce")
    if dates.isna().any():
        raise ValueError("Training data contains invalid dates")
    frame.index = dates.dt.tz_convert(None).dt.normalize()
    frame.index.name = "date"
    frame = frame.sort_index()
    if frame.index.duplicated().any():
        raise ValueError("Training data contains duplicate dates")
    return frame


def feature_columns(table: pd.DataFrame, include_fourier: bool = True) -> list[str]:
    missing = sorted(set(MODEL_MARKET_FEATURE_COLUMNS).difference(table.columns))
    if missing:
        raise ValueError("Training data is missing model features: " + ", ".join(missing))
    columns = list(MODEL_MARKET_FEATURE_COLUMNS)
    if include_fourier:
        fourier = sorted(column for column in table if column.startswith("FourierP"))
        if not fourier:
            raise ValueError("Training data contains no Fourier date features")
        columns.extend(fourier)
    return columns


def _fit_softmax(x: np.ndarray, y: np.ndarray, c_value: float) -> object:
    if c_value <= 0:
        raise ValueError("Logistic regularization C must be positive")
    sk = _sklearn_imports()
    pipeline = sk["Pipeline"](
        [
            ("scale", sk["StandardScaler"]()),
            (
                "softmax",
                sk["LogisticRegression"](
                    C=c_value,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(x, y)
    return pipeline


def ordered_probabilities(model: object, x: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(x), dtype=float)
    classes = list(model.classes_)
    if set(classes) != set(LABELS):
        raise ValueError(f"Model classes are {classes}; expected {list(LABELS)}")
    return raw[:, [classes.index(label) for label in LABELS]]


def temporal_oof_probabilities(
    x: np.ndarray,
    y: np.ndarray,
    c_value: float,
    splits: int,
    gap: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return expanding-window out-of-fold probabilities and their row mask."""

    if splits < 2:
        raise ValueError("cv_splits must be at least 2")
    if gap < 0:
        raise ValueError("purge gap cannot be negative")
    sk = _sklearn_imports()
    splitter = sk["TimeSeriesSplit"](n_splits=splits, gap=gap)
    probabilities = np.full((len(y), len(LABELS)), np.nan, dtype=float)
    for train_indices, validation_indices in splitter.split(x):
        present = set(y[train_indices])
        if present != set(LABELS):
            raise RuntimeError(
                "A chronological training fold lacks one or more labels; "
                "use fewer CV splits or more history"
            )
        model = _fit_softmax(x[train_indices], y[train_indices], c_value)
        probabilities[validation_indices] = ordered_probabilities(
            model, x[validation_indices]
        )
    mask = np.isfinite(probabilities).all(axis=1)
    if not mask.any():
        raise RuntimeError("Time-series cross-validation produced no predictions")
    return probabilities, mask


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(np.clip(shifted, -700.0, 0.0))
    return exponent / exponent.sum(axis=1, keepdims=True)


def multiclass_log_loss(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Return log loss using this module's explicit probability-column order."""

    y = np.asarray(y)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(y), len(LABELS)):
        raise ValueError("probability shape does not match labels")
    label_index = {label: index for index, label in enumerate(LABELS)}
    try:
        target_indices = np.asarray([label_index[label] for label in y], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unknown target label: {exc.args[0]}") from exc
    selected = np.clip(
        probabilities[np.arange(len(target_indices)), target_indices], 1e-12, 1.0
    )
    return float(-np.mean(np.log(selected)))


def apply_probability_calibration(
    probabilities: np.ndarray,
    log_temperature: float,
    class_bias: Iterable[float],
) -> np.ndarray:
    """Apply multiclass temperature and intercept calibration."""

    probabilities = np.asarray(probabilities, dtype=float)
    bias = np.asarray(tuple(class_bias), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(LABELS):
        raise ValueError("probabilities must have one column per label")
    if bias.shape != (len(LABELS),):
        raise ValueError("class_bias must have one value per label")
    temperature = float(np.exp(np.clip(log_temperature, -5.0, 5.0)))
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    return _softmax(logits + bias)


def fit_probability_calibration(
    probabilities: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Fit a temperature plus two free class intercepts by log loss."""

    probabilities = np.asarray(probabilities, dtype=float)
    y = np.asarray(y)
    label_index = {label: index for index, label in enumerate(LABELS)}
    targets = np.asarray([label_index[label] for label in y], dtype=int)

    def objective(vector: np.ndarray) -> float:
        # Keep the none-class bias fixed at zero for identifiability.
        bias = np.r_[0.0, vector[1:]]
        calibrated = apply_probability_calibration(probabilities, vector[0], bias)
        selected = np.clip(calibrated[np.arange(len(targets)), targets], 1e-12, 1.0)
        return float(-np.mean(np.log(selected)) + 1e-7 * np.sum(vector[1:] ** 2))

    result = minimize(
        objective,
        x0=np.zeros(len(LABELS), dtype=float),
        method="L-BFGS-B",
        bounds=[(-5.0, 5.0)] + [(-10.0, 10.0)] * (len(LABELS) - 1),
    )
    if not result.success:
        raise RuntimeError(f"Probability calibration failed: {result.message}")
    bias = np.r_[0.0, result.x[1:]]
    return float(result.x[0]), bias, float(result.fun)


def probability_metrics(y: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    """Calculate proper probability scores and imbalance-aware diagnostics."""

    sk = _sklearn_imports()
    y = np.asarray(y)
    probabilities = np.asarray(probabilities, dtype=float)
    one_hot = np.column_stack([y == label for label in LABELS]).astype(float)
    predicted = np.asarray(LABELS, dtype=object)[np.argmax(probabilities, axis=1)]
    metrics: dict[str, object] = {
        "rows": int(len(y)),
        "class_counts": {label: int(np.sum(y == label)) for label in LABELS},
        "log_loss": multiclass_log_loss(y, probabilities),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "balanced_accuracy_argmax": float(sk["balanced_accuracy_score"](y, predicted)),
        "confusion_matrix": sk["confusion_matrix"](
            y, predicted, labels=list(LABELS)
        ).astype(int).tolist(),
        "confusion_matrix_labels": list(LABELS),
    }
    average_precision: dict[str, float | None] = {}
    roc_auc: dict[str, float | None] = {}
    brier_by_class: dict[str, float] = {}
    for index, label in enumerate(LABELS):
        binary = one_hot[:, index]
        brier_by_class[label] = float(np.mean((probabilities[:, index] - binary) ** 2))
        if binary.min() == binary.max():
            average_precision[label] = None
            roc_auc[label] = None
        else:
            average_precision[label] = float(
                sk["average_precision_score"](binary, probabilities[:, index])
            )
            roc_auc[label] = float(
                sk["roc_auc_score"](binary, probabilities[:, index])
            )
    metrics["brier_by_class"] = brier_by_class
    metrics["average_precision_by_class"] = average_precision
    metrics["roc_auc_by_class"] = roc_auc
    return metrics


def select_regularization(
    x: np.ndarray, y: np.ndarray, config: TrainingConfig
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
    """Select C by chronological out-of-fold multiclass log loss."""

    losses: dict[str, float] = {}
    predictions: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for c_value in config.c_grid:
        oof, mask = temporal_oof_probabilities(
            x, y, c_value, config.cv_splits, config.purge_gap_days
        )
        loss = multiclass_log_loss(y[mask], oof[mask])
        losses[str(c_value)] = loss
        predictions[c_value] = (oof, mask)
    selected = min(config.c_grid, key=lambda value: losses[str(value)])
    oof, mask = predictions[selected]
    return selected, losses, oof, mask


def evaluate_design(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    config: TrainingConfig,
) -> tuple[dict[str, object], object, float, np.ndarray]:
    selected_c, cv_losses, oof, oof_mask = select_regularization(
        x_train, y_train, config
    )
    log_temperature, class_bias, calibration_loss = fit_probability_calibration(
        oof[oof_mask], y_train[oof_mask]
    )
    model = _fit_softmax(x_train, y_train, selected_c)
    raw_holdout = ordered_probabilities(model, x_holdout)
    calibrated_holdout = apply_probability_calibration(
        raw_holdout, log_temperature, class_bias
    )
    report = {
        "selected_c": selected_c,
        "cv_raw_log_loss_by_c": cv_losses,
        "oof_rows_used_for_calibration": int(oof_mask.sum()),
        "oof_calibration_log_loss": calibration_loss,
        "calibration": {
            "temperature": float(np.exp(log_temperature)),
            "log_temperature": log_temperature,
            "class_bias": {
                label: float(class_bias[index]) for index, label in enumerate(LABELS)
            },
        },
        "holdout_raw": probability_metrics(y_holdout, raw_holdout),
        "holdout_calibrated": probability_metrics(y_holdout, calibrated_holdout),
    }
    return report, model, log_temperature, class_bias


def _model_coefficients(model: object, columns: list[str]) -> dict[str, object]:
    softmax = model.named_steps["softmax"]
    result: dict[str, object] = {}
    for row, label in enumerate(softmax.classes_):
        result[str(label)] = {
            "intercept": float(softmax.intercept_[row]),
            "standardized_feature_coefficients": {
                column: float(softmax.coef_[row, index])
                for index, column in enumerate(columns)
            },
        }
    return result


def train_and_score(
    table: pd.DataFrame,
    config: TrainingConfig,
    fourier_periods: tuple[float, ...],
    fourier_harmonics: int,
) -> tuple[dict[str, object], dict[str, object], pd.DataFrame]:
    """Evaluate periodic/baseline designs and fit the final periodic model."""

    if config.holdout_days < 30:
        raise ValueError("holdout_days must be at least 30")
    if not config.c_grid or any(value <= 0 for value in config.c_grid):
        raise ValueError("c_grid values must be positive")
    confirmed = table.loc[
        table["label_confirmed"].astype(bool) & table["label"].isin(LABELS)
    ].copy()
    if len(confirmed) <= config.holdout_days + 100:
        raise RuntimeError("Not enough confirmed rows for the requested holdout")
    if set(confirmed["label"]) != set(LABELS):
        raise RuntimeError("Confirmed data must contain none, top, and bottom labels")

    holdout_start = confirmed.index[-config.holdout_days]
    train_cutoff = holdout_start - pd.Timedelta(days=config.purge_gap_days)
    train = confirmed.loc[confirmed.index < train_cutoff]
    holdout = confirmed.loc[confirmed.index >= holdout_start]
    if set(train["label"]) != set(LABELS) or set(holdout["label"]) != set(LABELS):
        raise RuntimeError("Chronological train and holdout must each contain all labels")

    periodic_columns = feature_columns(table, include_fourier=True)
    baseline_columns = feature_columns(table, include_fourier=False)
    y_train = train["label"].to_numpy(dtype=object)
    y_holdout = holdout["label"].to_numpy(dtype=object)

    periodic_report, _, _, _ = evaluate_design(
        train[periodic_columns].to_numpy(dtype=float),
        y_train,
        holdout[periodic_columns].to_numpy(dtype=float),
        y_holdout,
        config,
    )
    baseline_report, _, _, _ = evaluate_design(
        train[baseline_columns].to_numpy(dtype=float),
        y_train,
        holdout[baseline_columns].to_numpy(dtype=float),
        y_holdout,
        config,
    )

    # Fit the deployment artifact on every confirmed label. Calibration uses
    # expanding-window out-of-fold probabilities, then the base softmax is
    # refit on all labels. This is separate from the frozen holdout evaluation.
    x_all = confirmed[periodic_columns].to_numpy(dtype=float)
    y_all = confirmed["label"].to_numpy(dtype=object)
    selected_c = float(periodic_report["selected_c"])
    full_oof, full_oof_mask = temporal_oof_probabilities(
        x_all,
        y_all,
        selected_c,
        config.cv_splits,
        config.purge_gap_days,
    )
    final_log_temperature, final_bias, final_calibration_loss = (
        fit_probability_calibration(full_oof[full_oof_mask], y_all[full_oof_mask])
    )
    final_model = _fit_softmax(x_all, y_all, selected_c)
    all_probabilities = apply_probability_calibration(
        ordered_probabilities(
            final_model, table[periodic_columns].to_numpy(dtype=float)
        ),
        final_log_temperature,
        final_bias,
    )

    scores = table[
        [
            "PriceUSD",
            *RAW_FEATURE_COLUMNS,
            "label",
            "label_confirmed",
        ]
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

    period_loss = periodic_report["holdout_calibrated"]["log_loss"]
    baseline_loss = baseline_report["holdout_calibrated"]["log_loss"]
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_family": "calibrated_multinomial_logistic_regression",
        "probability_classes": list(LABELS),
        "feature_definitions": {
            "TxCountMomentum": "30-day mean transaction count / 365-day mean",
            "ActiveAddressMomentum": "30-day mean active addresses / 365-day mean",
            "NVT90": "market capitalization / 90-day mean on-chain transfer volume",
            "MVRV": "market value / realized value, daily average",
            "PuellMultiple": "daily issuance USD / 365-day mean issuance USD",
            "BTCTradingVolumeUSD": "reported daily BTC spot volume in USD",
            "date": "fixed-origin Fourier sin/cos terms",
            "price_momentum_and_trend": (
                "causal returns, moving-average distance, rolling-range distance, "
                "drawdown, RSI, MACD, and trend acceleration"
            ),
            "ohlc_and_volatility": (
                "daily candle geometry, true range, ATR, realized/downside/upside "
                "volatility, and return skew"
            ),
            "volume_dynamics": (
                "rolling volume ratios and z-scores, price-volume correlation, "
                "signed volume, and up-day volume share"
            ),
            "onchain_and_regime_context": (
                "rolling z-scores/percentiles/accelerations for MVRV, NVT, and "
                "Puell, plus volatility ratios and halving-cycle phase"
            ),
            "feature_dynamics": (
                "each positive market/on-chain feature enters as its log level "
                f"and causal log changes over {list(FEATURE_CHANGE_LAGS)} days"
            ),
        },
        "feature_groups": {
            name: list(columns) for name, columns in FEATURE_GROUPS.items()
        },
        "model_feature_columns": periodic_columns,
        "fourier_periods_days": list(fourier_periods),
        "fourier_harmonics": fourier_harmonics,
        "label_definition": {
            "top": "strict price maximum versus seven days on both sides",
            "bottom": "strict price minimum versus seven days on both sides",
            "none": "confirmed day that is neither",
        },
        "chronological_split": {
            "train_start": train.index.min().date().isoformat(),
            "train_end": train.index.max().date().isoformat(),
            "purge_gap_days": config.purge_gap_days,
            "holdout_start": holdout.index.min().date().isoformat(),
            "holdout_end": holdout.index.max().date().isoformat(),
        },
        "periodic_model": periodic_report,
        "no_fourier_baseline": baseline_report,
        "holdout_periodic_minus_baseline_log_loss": float(period_loss - baseline_loss),
        "periodic_improved_holdout_log_loss": bool(period_loss < baseline_loss),
        "deployment_fit": {
            "trained_through": confirmed.index.max().date().isoformat(),
            "confirmed_rows": int(len(confirmed)),
            "selected_c": selected_c,
            "oof_rows_used_for_calibration": int(full_oof_mask.sum()),
            "oof_calibration_log_loss": final_calibration_loss,
            "temperature": float(np.exp(final_log_temperature)),
            "class_bias": {
                label: float(final_bias[index]) for index, label in enumerate(LABELS)
            },
        },
        "coefficients": _model_coefficients(final_model, periodic_columns),
        "data_sources": {
            "blockchain_com": [
                "price",
                "market capitalization",
                "estimated on-chain transfer volume",
                "transaction count",
                "unique addresses",
                "MVRV",
            ],
            "coin_metrics_community": ["issuance USD", "reported BTC spot volume USD"],
            "yahoo_finance": ["daily BTC-USD open, high, low, and close"],
        },
    }
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model": final_model,
        "class_order": LABELS,
        "feature_columns": periodic_columns,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "fourier_periods_days": fourier_periods,
        "fourier_harmonics": fourier_harmonics,
        "log_temperature": final_log_temperature,
        "class_bias": final_bias,
        "trained_through": confirmed.index.max().date().isoformat(),
    }
    return report, artifact, scores


def parse_c_grid(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("C grid must contain comma-separated numbers") from exc
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("C grid values must be positive")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--raw-start", default=DEFAULT_RAW_START)
    parser.add_argument(
        "--fourier-periods", type=parse_periods, default=DEFAULT_FOURIER_PERIODS
    )
    parser.add_argument(
        "--fourier-harmonics", type=int, default=DEFAULT_FOURIER_HARMONICS
    )
    parser.add_argument("--holdout-days", type=int, default=730)
    parser.add_argument("--purge-gap-days", type=int, default=7)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--c-grid", type=parse_c_grid, default=(0.01, 0.1, 1.0, 10.0))
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--scores-output", type=Path, default=DEFAULT_SCORES_OUTPUT)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_OUTPUT)
    args = parser.parse_args()

    if args.refresh_data or not args.dataset.exists():
        annotations = read_local_annotations(args.annotations)
        raw = fetch_raw_model_data(args.raw_start)
        table = prepare_training_table(
            raw,
            annotations,
            periods=args.fourier_periods,
            harmonics=args.fourier_harmonics,
        )
        args.dataset.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.dataset, date_format="%Y-%m-%d", float_format="%.10g")
        print(f"Wrote {len(table):,} prepared rows to {args.dataset}")
    else:
        table = read_training_table(args.dataset)

    config = TrainingConfig(
        holdout_days=args.holdout_days,
        purge_gap_days=args.purge_gap_days,
        cv_splits=args.cv_splits,
        c_grid=args.c_grid,
    )
    report, artifact, scores = train_and_score(
        table,
        config,
        args.fourier_periods,
        args.fourier_harmonics,
    )

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Saving the model requires joblib") from exc

    for path in (args.model_output, args.scores_output, args.report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_output)
    scores.to_csv(args.scores_output, date_format="%Y-%m-%d", float_format="%.10g")
    with args.report_output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    periodic = report["periodic_model"]["holdout_calibrated"]
    baseline = report["no_fourier_baseline"]["holdout_calibrated"]
    print(f"Saved model to {args.model_output}")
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
