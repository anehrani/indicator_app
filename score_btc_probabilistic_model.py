"""Apply a saved BTC probabilistic model to a prepared feature CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from btc_probabilistic_features import DEFAULT_OUTPUT as DEFAULT_DATASET
from train_btc_probabilistic_model import (
    DEFAULT_MODEL_OUTPUT,
    LABELS,
    apply_probability_calibration,
    ordered_probabilities,
    read_training_table,
)


DEFAULT_OUTPUT = Path("btc_probabilistic_predictions.csv")


def score_with_artifact(
    table: pd.DataFrame, artifact: dict[str, object]
) -> pd.DataFrame:
    """Return one calibrated none/top/bottom distribution for every row."""

    required = {
        "model",
        "class_order",
        "feature_columns",
        "log_temperature",
        "class_bias",
    }
    missing_keys = sorted(required.difference(artifact))
    if missing_keys:
        raise ValueError("Model artifact is missing: " + ", ".join(missing_keys))
    if tuple(artifact["class_order"]) != LABELS:
        raise ValueError("Model artifact has an incompatible class order")
    columns = list(artifact["feature_columns"])
    missing_columns = sorted(set(columns).difference(table.columns))
    if missing_columns:
        raise ValueError(
            "Prepared data is missing model columns: " + ", ".join(missing_columns)
        )
    x = table[columns].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Prepared model features must all be finite")
    raw = ordered_probabilities(artifact["model"], x)
    probabilities = apply_probability_calibration(
        raw,
        float(artifact["log_temperature"]),
        np.asarray(artifact["class_bias"], dtype=float),
    )
    result = pd.DataFrame(index=table.index)
    for index, label in enumerate(LABELS):
        result[f"probability_{label}"] = probabilities[:, index]
    result["predicted_label"] = np.asarray(LABELS, dtype=object)[
        np.argmax(probabilities, axis=1)
    ]
    result["prediction_confidence"] = probabilities.max(axis=1)
    result.index.name = "date"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError(
            "Scoring requires joblib. Install dependencies from requirements.txt."
        ) from exc

    artifact = joblib.load(args.model)
    if not isinstance(artifact, dict):
        raise ValueError("Expected a dictionary model artifact")
    table = read_training_table(args.dataset)
    scored = score_with_artifact(table, artifact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, date_format="%Y-%m-%d", float_format="%.10g")
    latest = scored.iloc[-1]
    print(f"Wrote {len(scored):,} predictions to {args.output}")
    print(
        f"Latest ({scored.index[-1].date()}): "
        + ", ".join(
            f"P({label})={latest[f'probability_{label}']:.4f}" for label in LABELS
        )
    )


if __name__ == "__main__":
    main()
