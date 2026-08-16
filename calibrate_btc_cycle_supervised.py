"""Supervised calibration of the BTC cycle indicator.

This module is deliberately separate from ``calibrate_btc_cycle.py``.  The
older calibrator searches a small rule grid against retrospective labels.  This
one learns a continuous top/bottom model from dates that a human has reviewed
and approved in an annotation CSV.

The four indicator inputs are kept unchanged: ``NVTS``, ``Puell``, ``AddrMom``
and ``TxMom``.  Their causal rolling robust z-scores are the only market/on-
chain inputs.  A small Fourier basis of calendar time is added because it was
explicitly requested; it is not a replacement for any input feature.

The fitted outputs are probabilities of a top and a bottom.  The objective is
an event-weighted squared difference from the reviewed targets, with a small
regularization/exclusivity penalty.  It is not a USD-price forecaster: price is
reported for annotation checking, while the target is the reviewed cycle event
at a specific date.

Example workflow:

    python3 annotate_btc_cycles.py --input-csv btc_calibrated_backtest.csv \
        --output btc_cycle_annotations.csv
    # edit the CSV: keep exact dates, use label=top/bottom, approved=1
    python3 calibrate_btc_cycle_supervised.py \
        --input-csv btc_calibrated_backtest.csv \
        --annotations btc_cycle_annotations.csv \
        --optimizer both \
        --config-output btc_supervised_config.json \
        --csv-output btc_supervised_scores.csv

Both optimizers use only the pre-holdout rows.  The holdout is untouched until
the selected parameter vector is evaluated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from backtest_btc_cycle import (
    _read_local_csv,
    event_metrics,
)
from btc_cycle_indicator import (
    build_indicators,
    fetch_onchain_data,
    robust_rolling_z,
)


FEATURES = ("NVTS", "Puell", "AddrMom", "TxMom")
DEFAULT_FOURIER_PERIODS = (365.25, 1461.0, 2922.0)
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SupervisedConfig:
    normalization_window: int = 1095
    label_width_days: float = 7.0
    event_weight: float = 20.0
    l2_penalty: float = 0.002
    exclusivity_penalty: float = 0.02
    threshold: float = 0.5
    match_window_days: int = 120
    min_event_separation_days: int = 30
    holdout_days: int = 1825
    fourier_periods: tuple[float, ...] = DEFAULT_FOURIER_PERIODS


@dataclass(frozen=True)
class Dataset:
    dates: pd.DatetimeIndex
    prices: pd.Series
    factor_matrix: np.ndarray
    fourier_matrix: np.ndarray
    target_top: np.ndarray
    target_bottom: np.ndarray
    approved_top: pd.DatetimeIndex
    approved_bottom: pd.DatetimeIndex


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def read_annotations(path: Path, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Read and strictly validate the human-reviewed annotation CSV."""

    if not path.exists():
        raise FileNotFoundError(f"annotation file does not exist: {path}")
    frame = pd.read_csv(path)
    required = {"date", "label", "approved"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            "annotation CSV is missing required columns: " + ", ".join(missing)
        )

    parsed = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    if parsed.isna().any():
        bad = frame.loc[parsed.isna(), "date"].tolist()
        raise ValueError(f"annotation dates are invalid: {bad[:3]}")
    frame = frame.copy()
    frame["date"] = parsed.dt.tz_convert(None).dt.normalize()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    invalid_labels = sorted(set(frame["label"]) - {"top", "bottom"})
    if invalid_labels:
        raise ValueError("label must be top or bottom; found " + repr(invalid_labels))
    frame["approved"] = frame["approved"].map(_truthy)
    frame = frame.loc[frame["approved"]].copy()
    if frame.empty:
        raise ValueError("no approved annotations found; set approved=1 after review")
    if frame["date"].duplicated().any():
        duplicate_dates = frame.loc[frame["date"].duplicated(keep=False), "date"]
        raise ValueError(
            "each approved date may have only one label; duplicates include "
            + repr(sorted(set(duplicate_dates.dt.date)))
        )
    available = set(pd.DatetimeIndex(dates))
    outside = sorted(set(frame["date"]) - available)
    if outside:
        raise ValueError(
            "approved annotation dates are absent from the input data: "
            + ", ".join(str(day.date()) for day in outside[:5])
        )
    return frame.sort_values("date").reset_index(drop=True)


def fourier_time_features(
    dates: pd.DatetimeIndex, periods: Iterable[float]
) -> np.ndarray:
    """Return causal sin/cos calendar-time features, without a raw time trend."""

    periods = tuple(float(period) for period in periods)
    if not periods or any(period <= 0 for period in periods):
        raise ValueError("Fourier periods must be positive and non-empty")
    day_number = (dates - dates[0]).days.to_numpy(dtype=float)
    columns: list[np.ndarray] = []
    for period in periods:
        angle = 2.0 * np.pi * day_number / period
        columns.extend((np.sin(angle), np.cos(angle)))
    return np.column_stack(columns).astype(float)


def _event_target(
    dates: pd.DatetimeIndex,
    event_dates: pd.DatetimeIndex,
    width_days: float,
) -> np.ndarray:
    target = np.zeros(len(dates), dtype=float)
    if len(event_dates) == 0:
        return target
    distance = np.abs(
        dates.to_numpy()[:, None] - event_dates.to_numpy()[None, :]
    ) / np.timedelta64(1, "D")
    nearest = distance.min(axis=1)
    if width_days <= 0:
        target[nearest == 0] = 1.0
    else:
        target = np.exp(-0.5 * (nearest / float(width_days)) ** 2)
        target[nearest > 4.0 * width_days] = 0.0
    return target


def prepare_dataset(
    raw: pd.DataFrame,
    annotations: pd.DataFrame,
    config: SupervisedConfig,
) -> Dataset:
    """Build the four unchanged factor inputs and reviewed targets."""

    indicators = build_indicators(raw)
    factor_series = []
    for feature in FEATURES:
        if feature not in indicators:
            raise ValueError(f"input feature {feature} was not constructed")
        factor_series.append(robust_rolling_z(indicators[feature], config.normalization_window))
    factors = pd.concat(factor_series, axis=1)
    factors.columns = list(FEATURES)
    prices = indicators["PriceUSD"].where(indicators["PriceUSD"] > 0)
    valid = factors.notna().all(axis=1) & prices.notna()
    if int(valid.sum()) < 30:
        raise RuntimeError(
            "not enough rows after feature warm-up; use more history or a smaller "
            "normalization window"
        )

    dates = pd.DatetimeIndex(indicators.index[valid]).normalize()
    factor_matrix = factors.loc[valid].to_numpy(dtype=float)
    price_series = prices.loc[valid].astype(float)
    fourier = fourier_time_features(dates, config.fourier_periods)
    top_dates = pd.DatetimeIndex(annotations.loc[annotations.label == "top", "date"])
    bottom_dates = pd.DatetimeIndex(
        annotations.loc[annotations.label == "bottom", "date"]
    )
    available = set(dates)
    missing_top = sorted(set(top_dates) - available)
    missing_bottom = sorted(set(bottom_dates) - available)
    if missing_top or missing_bottom:
        raise ValueError(
            "approved annotations fall in indicator warm-up/missing rows: "
            + ", ".join(str(day.date()) for day in (missing_top + missing_bottom)[:5])
        )
    return Dataset(
        dates=dates,
        prices=price_series,
        factor_matrix=factor_matrix,
        fourier_matrix=fourier,
        target_top=_event_target(dates, top_dates, config.label_width_days),
        target_bottom=_event_target(dates, bottom_dates, config.label_width_days),
        approved_top=top_dates,
        approved_bottom=bottom_dates,
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def parameter_layout(fourier_columns: int) -> tuple[slice, slice, slice, slice, int]:
    n_factors = len(FEATURES)
    n_fourier = fourier_columns
    offset = 0
    top_weights = slice(offset, offset + n_factors)
    offset += n_factors
    bottom_weights = slice(offset, offset + n_factors)
    offset += n_factors
    top_fourier = slice(offset, offset + n_fourier)
    offset += n_fourier
    bottom_fourier = slice(offset, offset + n_fourier)
    offset += n_fourier
    # bias_top, bias_bottom, logit_scale_top, logit_scale_bottom
    return top_weights, bottom_weights, top_fourier, bottom_fourier, offset


def predict(dataset: Dataset, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top_w, bottom_w, top_f, bottom_f, offset = parameter_layout(
        dataset.fourier_matrix.shape[1]
    )
    bias_top, bias_bottom, log_scale_top, log_scale_bottom = vector[offset : offset + 4]
    top_logit = bias_top + dataset.factor_matrix @ vector[top_w]
    top_logit += dataset.fourier_matrix @ vector[top_f]
    bottom_logit = bias_bottom + dataset.factor_matrix @ vector[bottom_w]
    bottom_logit += dataset.fourier_matrix @ vector[bottom_f]
    return (
        _sigmoid(np.exp(np.clip(log_scale_top, -2.0, 2.0)) * top_logit),
        _sigmoid(np.exp(np.clip(log_scale_bottom, -2.0, 2.0)) * bottom_logit),
    )


def objective(
    vector: np.ndarray,
    dataset: Dataset,
    train_mask: np.ndarray,
    config: SupervisedConfig,
) -> float:
    top_probability, bottom_probability = predict(dataset, vector)
    active = train_mask & np.isfinite(top_probability) & np.isfinite(bottom_probability)
    if not active.any():
        return 1e6
    target_weight = 1.0 + config.event_weight * (
        dataset.target_top + dataset.target_bottom
    )
    errors = (top_probability - dataset.target_top) ** 2 + (
        bottom_probability - dataset.target_bottom
    ) ** 2
    weighted_mse = float(np.average(errors[active], weights=target_weight[active]))
    exclusive = float(np.mean((top_probability[active] * bottom_probability[active]) ** 2))
    l2 = float(np.mean(np.square(vector)))
    return weighted_mse + config.exclusivity_penalty * exclusive + config.l2_penalty * l2


def objective_batch(
    vectors: np.ndarray,
    dataset: Dataset,
    train_mask: np.ndarray,
    config: SupervisedConfig,
) -> np.ndarray:
    """Evaluate a population of candidates at once for fast DE calibration.

    SciPy's vectorized differential-evolution convention is
    ``(parameter_count, population_count)``.  Keeping this batch path
    separate from the scalar objective makes the EA implementation easier to
    read and provides an independent scalar reference for debugging.
    """

    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    top_w, bottom_w, top_f, bottom_f, offset = parameter_layout(
        dataset.fourier_matrix.shape[1]
    )
    factors = dataset.factor_matrix[train_mask]
    fourier = dataset.fourier_matrix[train_mask]
    target_top = dataset.target_top[train_mask]
    target_bottom = dataset.target_bottom[train_mask]
    weights = 1.0 + config.event_weight * (target_top + target_bottom)
    top_logits = factors @ vectors[:, top_w].T + fourier @ vectors[:, top_f].T
    bottom_logits = factors @ vectors[:, bottom_w].T + fourier @ vectors[:, bottom_f].T
    top_scale = np.exp(np.clip(vectors[:, offset + 2], -2.0, 2.0))[None, :]
    bottom_scale = np.exp(np.clip(vectors[:, offset + 3], -2.0, 2.0))[None, :]
    top_probability = _sigmoid(
        (top_logits + vectors[:, offset][None, :]) * top_scale
    )
    bottom_probability = _sigmoid(
        (bottom_logits + vectors[:, offset + 1][None, :]) * bottom_scale
    )
    errors = (top_probability - target_top[:, None]) ** 2 + (
        bottom_probability - target_bottom[:, None]
    ) ** 2
    weighted_mse = np.sum(errors * weights[:, None], axis=0) / np.sum(weights)
    exclusive = np.mean((top_probability * bottom_probability) ** 2, axis=0)
    l2 = np.mean(vectors * vectors, axis=1)
    return weighted_mse + config.exclusivity_penalty * exclusive + config.l2_penalty * l2


def bounds_for(dataset: Dataset) -> list[tuple[float, float]]:
    """Conservative bounds that prevent Fourier terms from memorizing noise."""

    top_w, bottom_w, top_f, bottom_f, offset = parameter_layout(
        dataset.fourier_matrix.shape[1]
    )
    bounds = [(-4.0, 4.0)] * offset + [(-6.0, 6.0), (-6.0, 6.0), (-2.0, 2.0), (-2.0, 2.0)]
    assert len(bounds) == offset + 4
    return bounds


def evolutionary_search(
    dataset: Dataset,
    train_mask: np.ndarray,
    config: SupervisedConfig,
    bounds: list[tuple[float, float]],
    seed: int,
    population_size: int,
    generations: int,
) -> tuple[np.ndarray, float]:
    """Small real-valued evolutionary algorithm with elitism and crossover."""

    if population_size < 4 or generations < 1:
        raise ValueError("EA requires population_size >= 4 and generations >= 1")
    rng = np.random.default_rng(seed)
    lower = np.asarray([item[0] for item in bounds])
    upper = np.asarray([item[1] for item in bounds])
    population = rng.uniform(lower, upper, size=(population_size, len(bounds)))

    def score(candidate: np.ndarray) -> float:
        return objective(candidate, dataset, train_mask, config)

    scores = np.asarray([score(candidate) for candidate in population])
    elite_count = max(2, population_size // 5)
    for _ in range(generations):
        order = np.argsort(scores)
        population, scores = population[order], scores[order]
        next_population = [population[index].copy() for index in range(elite_count)]
        while len(next_population) < population_size:
            first, second = rng.integers(0, max(elite_count * 3, 2), size=2)
            alpha = rng.random(len(bounds))
            child = alpha * population[first] + (1.0 - alpha) * population[second]
            mutation_scale = 0.08 * (upper - lower) * (1.0 - _ / max(generations, 1))
            child += rng.normal(0.0, mutation_scale)
            next_population.append(np.clip(child, lower, upper))
        population = np.asarray(next_population)
        scores = np.asarray([score(candidate) for candidate in population])
    best = int(np.argmin(scores))
    return population[best], float(scores[best])


def optimize(
    dataset: Dataset,
    train_mask: np.ndarray,
    config: SupervisedConfig,
    optimizer_name: str,
    seed: int,
    maxiter: int,
    popsize: int,
    generations: int,
) -> tuple[np.ndarray, float, str]:
    bounds = bounds_for(dataset)
    if optimizer_name == "de":
        result = differential_evolution(
            lambda population: objective_batch(
                population.T, dataset, train_mask, config
            ),
            bounds=bounds,
            seed=seed,
            maxiter=maxiter,
            popsize=popsize,
            polish=False,
            vectorized=True,
            updating="deferred",
            workers=1,
        )
        return np.asarray(result.x), float(result.fun), "differential_evolution"
    if optimizer_name == "ea":
        vector, loss = evolutionary_search(
            dataset,
            train_mask,
            config,
            bounds,
            seed,
            population_size=max(8, popsize * 4),
            generations=generations,
        )
        return vector, loss, "evolutionary_algorithm"
    raise ValueError(f"unknown optimizer: {optimizer_name}")


def _episodes(
    dates: pd.DatetimeIndex,
    probability: np.ndarray,
    threshold: float,
    min_separation_days: int,
) -> pd.DatetimeIndex:
    active = probability >= threshold
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    if len(starts) == 0:
        return pd.DatetimeIndex([], name=dates.name)
    selected: list[int] = []
    for index in starts:
        if selected and (dates[index] - dates[selected[-1]]).days < min_separation_days:
            if probability[index] > probability[selected[-1]]:
                selected[-1] = int(index)
        else:
            selected.append(int(index))
    return pd.DatetimeIndex(dates[selected], name=dates.name)


def _side_metrics(
    dataset: Dataset,
    probability: np.ndarray,
    mask: np.ndarray,
    side: str,
    config: SupervisedConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    target_dates = dataset.approved_top if side == "top" else dataset.approved_bottom
    events = target_dates[target_dates.isin(dataset.dates[mask])]
    episodes = _episodes(
        dataset.dates[mask],
        probability[mask],
        config.threshold,
        config.min_event_separation_days,
    )
    return event_metrics(events, episodes, config.match_window_days)


def _vector_payload(vector: np.ndarray, fourier_columns: int) -> dict[str, object]:
    top_w, bottom_w, top_f, bottom_f, offset = parameter_layout(fourier_columns)
    return {
        "weights_top": vector[top_w].tolist(),
        "weights_bottom": vector[bottom_w].tolist(),
        "fourier_top": vector[top_f].tolist(),
        "fourier_bottom": vector[bottom_f].tolist(),
        "bias_top": float(vector[offset]),
        "bias_bottom": float(vector[offset + 1]),
        "logit_scale_top": float(vector[offset + 2]),
        "logit_scale_bottom": float(vector[offset + 3]),
    }


def run_calibration(
    raw: pd.DataFrame,
    annotation_path: Path,
    config: SupervisedConfig,
    optimizer_names: tuple[str, ...],
    seed: int,
    maxiter: int,
    popsize: int,
    generations: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    # Validate annotations against the unmodified raw date index before the
    # warm-up check gives a more useful error for misspelled dates.
    annotations = read_annotations(annotation_path, pd.DatetimeIndex(raw.index))
    dataset = prepare_dataset(raw, annotations, config)
    if config.holdout_days < 1:
        raise ValueError("holdout_days must be positive")
    holdout_start = dataset.dates[-1] - pd.Timedelta(days=config.holdout_days - 1)
    train_mask = dataset.dates < holdout_start
    test_mask = ~train_mask
    if train_mask.sum() < 30 or test_mask.sum() < 1:
        raise RuntimeError("train/holdout split leaves too little usable history")
    if not np.any(dataset.target_top[train_mask] > 0) and not np.any(
        dataset.target_bottom[train_mask] > 0
    ):
        raise RuntimeError("no approved events occur before the holdout start")

    candidates: list[dict[str, object]] = []
    for position, name in enumerate(optimizer_names):
        vector, loss, display_name = optimize(
            dataset,
            train_mask,
            config,
            name,
            seed + position,
            maxiter,
            popsize,
            generations,
        )
        candidates.append(
            {
                "optimizer": display_name,
                "short_name": name,
                "vector": vector,
                "train_loss": loss,
            }
        )
    selected = min(candidates, key=lambda item: float(item["train_loss"]))
    vector = np.asarray(selected["vector"])
    top_probability, bottom_probability = predict(dataset, vector)
    scored = pd.DataFrame(
        {
            "PriceUSD": dataset.prices.to_numpy(),
            **{feature: dataset.factor_matrix[:, index] for index, feature in enumerate(FEATURES)},
            **{
                f"Fourier_{index + 1}_{kind}": dataset.fourier_matrix[:, column]
                for index in range(len(config.fourier_periods))
                for kind, column in (("sin", 2 * index), ("cos", 2 * index + 1))
            },
            "TargetTop": dataset.target_top,
            "TargetBottom": dataset.target_bottom,
            "ModelTopProbability": top_probability,
            "ModelBottomProbability": bottom_probability,
            "ModelSignal": top_probability - bottom_probability,
            "Split": np.where(train_mask, "train", "holdout"),
        },
        index=dataset.dates,
    )
    top_train, _ = _side_metrics(dataset, top_probability, train_mask, "top", config)
    bottom_train, _ = _side_metrics(dataset, bottom_probability, train_mask, "bottom", config)
    top_test, _ = _side_metrics(dataset, top_probability, test_mask, "top", config)
    bottom_test, _ = _side_metrics(dataset, bottom_probability, test_mask, "bottom", config)
    output = {
        "schema_version": SCHEMA_VERSION,
        "input_features": list(FEATURES),
        "fourier_periods_days": list(config.fourier_periods),
        "annotation_file": str(annotation_path),
        "learned_parameters": {
            "normalization_window": config.normalization_window,
            "label_width_days": config.label_width_days,
            **_vector_payload(vector, dataset.fourier_matrix.shape[1]),
        },
        "objective_parameters": {
            "event_weight": config.event_weight,
            "l2_penalty": config.l2_penalty,
            "exclusivity_penalty": config.exclusivity_penalty,
            "threshold": config.threshold,
            "match_window_days": config.match_window_days,
            "min_event_separation_days": config.min_event_separation_days,
        },
        "optimizer": {
            "selected": selected["optimizer"],
            "selected_train_loss": float(selected["train_loss"]),
            "candidates": [
                {"optimizer": row["optimizer"], "train_loss": row["train_loss"]}
                for row in candidates
            ],
            "seed": seed,
            "maxiter": maxiter,
            "popsize": popsize,
            "generations": generations,
        },
        "train_start": dataset.dates[0].date().isoformat(),
        "train_end": (holdout_start - pd.Timedelta(days=1)).date().isoformat(),
        "holdout_start": holdout_start.date().isoformat(),
        "holdout_end": dataset.dates[-1].date().isoformat(),
        "train_event_metrics": {
            "top": top_train.to_dict(),
            "bottom": bottom_train.to_dict(),
        },
        "holdout_event_metrics": {
            "top": top_test.to_dict(),
            "bottom": bottom_test.to_dict(),
        },
    }
    return output, scored


def _parse_periods(value: str) -> tuple[float, ...]:
    try:
        periods = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Fourier periods must be comma-separated numbers") from exc
    if not periods or any(period <= 0 for period in periods):
        raise argparse.ArgumentTypeError("Fourier periods must be positive")
    return periods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, default=Path("btc_supervised_config.json"))
    parser.add_argument("--csv-output", type=Path, default=Path("btc_supervised_scores.csv"))
    parser.add_argument(
        "--optimizer",
        choices=("de", "ea", "eva", "both"),
        default="both",
        help="differential evolution, evolutionary algorithm (EA/EVA), or both",
    )
    parser.add_argument("--normalization-window", type=int, default=1095)
    parser.add_argument("--label-width-days", type=float, default=7.0)
    parser.add_argument("--event-weight", type=float, default=20.0)
    parser.add_argument("--holdout-days", type=int, default=1825)
    parser.add_argument("--fourier-periods", type=_parse_periods, default=DEFAULT_FOURIER_PERIODS)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maxiter", type=int, default=80, help="DE iterations")
    parser.add_argument("--popsize", type=int, default=12, help="DE population multiplier; EA uses 4x")
    parser.add_argument("--generations", type=int, default=100, help="EA generations")
    args = parser.parse_args()

    raw = _read_local_csv(args.input_csv) if args.input_csv else fetch_onchain_data()
    config = SupervisedConfig(
        normalization_window=args.normalization_window,
        label_width_days=args.label_width_days,
        event_weight=args.event_weight,
        holdout_days=args.holdout_days,
        fourier_periods=args.fourier_periods,
        threshold=args.threshold,
    )
    optimizer_names = ("de", "ea") if args.optimizer == "both" else (
        "ea" if args.optimizer == "eva" else args.optimizer,
    )
    payload, scored = run_calibration(
        raw,
        args.annotations,
        config,
        optimizer_names,
        args.seed,
        args.maxiter,
        args.popsize,
        args.generations,
    )
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.csv_output, index_label="date")
    print("=== supervised BTC cycle calibration ===")
    print(f"Input features (unchanged): {', '.join(FEATURES)}")
    print(f"Fourier periods (days): {', '.join(f'{p:g}' for p in config.fourier_periods)}")
    print(f"Selected optimizer: {payload['optimizer']['selected']}")
    print(f"Train loss: {payload['optimizer']['selected_train_loss']:.6f}")
    if len(payload["optimizer"]["candidates"]) > 1:
        print("Optimizer candidates:")
        for candidate in payload["optimizer"]["candidates"]:
            print(f"  {candidate['optimizer']}: train_loss={candidate['train_loss']:.6f}")
    for split_name in ("train_event_metrics", "holdout_event_metrics"):
        print(f"{split_name.replace('_', ' ').title()}:")
        for side in ("top", "bottom"):
            metrics = payload[split_name][side]
            print(
                f"  {side}: precision={metrics['precision']}, "
                f"recall={metrics['recall']}, f1={metrics['f1']}"
            )
    print(f"Saved model configuration to {args.config_output}")
    print(f"Saved daily supervised scores to {args.csv_output}")


if __name__ == "__main__":
    main()
