"""Score prepared BTC features with separate top and bottom forests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from btc_probabilistic_features import DEFAULT_OUTPUT as DEFAULT_DATASET
from train_btc_binary_forest_models import (
    DEFAULT_BOTTOM_MODEL_OUTPUT,
    DEFAULT_TOP_MODEL_OUTPUT,
    combine_binary_probabilities,
    score_binary_artifact,
)
from train_btc_probabilistic_model import LABELS, read_training_table


DEFAULT_OUTPUT = Path("btc_top_bottom_binary_predictions.csv")


def score_binary_models(
    table: pd.DataFrame,
    top_artifact: dict[str, object],
    bottom_artifact: dict[str, object],
) -> pd.DataFrame:
    if top_artifact.get("positive_label") != "top":
        raise ValueError("The top artifact is not a top model")
    if bottom_artifact.get("positive_label") != "bottom":
        raise ValueError("The bottom artifact is not a bottom model")
    independent_top = score_binary_artifact(table, top_artifact)
    independent_bottom = score_binary_artifact(table, bottom_artifact)
    combined = combine_binary_probabilities(independent_top, independent_bottom)
    result = pd.DataFrame(index=table.index)
    result["independent_probability_top"] = independent_top
    result["independent_probability_bottom"] = independent_bottom
    for index, label in enumerate(LABELS):
        result[f"probability_{label}"] = combined[:, index]
    result["predicted_label"] = np.asarray(LABELS, dtype=object)[
        np.argmax(combined, axis=1)
    ]
    result["prediction_confidence"] = combined.max(axis=1)
    result.index.name = "date"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-model", type=Path, default=DEFAULT_TOP_MODEL_OUTPUT)
    parser.add_argument(
        "--bottom-model", type=Path, default=DEFAULT_BOTTOM_MODEL_OUTPUT
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Scoring requires joblib") from exc
    table = read_training_table(args.dataset)
    top_artifact = joblib.load(args.top_model)
    bottom_artifact = joblib.load(args.bottom_model)
    scored = score_binary_models(table, top_artifact, bottom_artifact)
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
