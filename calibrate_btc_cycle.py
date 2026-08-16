"""Leakage-aware calibration for the BTC cycle indicator.

This script calibrates the existing causal indicator on an earlier historical
period, then evaluates the selected configuration on a final untouched
holdout.  It also tests average transfer-size momentum, which can be derived
from the free daily aggregate data:

    average transfer size = estimated transaction volume / transaction count

The free Blockchain.com Charts API does *not* expose individual transaction
sizes or exchange-address labels.  Consequently this script does not pretend
that every large transfer is an exchange transfer.  If a local input file
contains ``TxLargeVolumeUSD`` (constructed from a labelled transaction source),
the indicator can additionally use ``LargeTxShare``.

Examples:

    python3 calibrate_btc_cycle.py --no-plot
    python3 calibrate_btc_cycle.py --input-csv btc_backtest_improved.csv \
        --csv-output btc_calibrated_backtest.csv

The calibrated JSON is written to ``btc_calibrated_config.json`` by default.
The holdout metrics, rather than the calibration metrics, are the relevant
estimate of future performance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_btc_cycle import (
    EvaluationConfig,
    event_metrics,
    hindsight_cycle_events,
    signal_episode_dates,
)
from btc_cycle_indicator import (
    IndicatorConfig,
    apply_signal_rules,
    backtest,
    build_composite,
    build_indicators,
    fetch_onchain_data,
    indicator_config_to_payload,
    split_indicator_config,
)


@dataclass(frozen=True)
class CalibrationOptions:
    """Search space and holdout definition."""

    holdout_days: int = 365
    normalization_windows: tuple[int, ...] = (730, 1095)
    # Keep the default search compact enough for a laptop.  The selected
    # values are then validated on the untouched holdout; expanding this
    # grid is easy but increases runtime and overfitting risk.
    smoothing_days: tuple[int, ...] = (3, 7)
    confirmation_days: tuple[int, ...] = (3, 7)
    top_zones: tuple[float, ...] = (0.75, 1.0, 1.5)
    bottom_zones: tuple[float, ...] = (-0.75, -1.0, -1.5)
    include_tx_size_options: tuple[bool, ...] = (False, True)


def _read_input(path: Path | None) -> pd.DataFrame:
    """Read a local historical CSV or fetch the free daily source."""

    if path is None:
        return fetch_onchain_data()

    frame = pd.read_csv(path)
    time_column = next(
        (column for column in ("time", "x", "Date", "date") if column in frame),
        None,
    )
    if time_column is None:
        # A CSV exported with ``DataFrame.to_csv`` often stores the index under
        # an unnamed first column.  Use it only if it parses as dates.
        time_column = frame.columns[0]
    index = pd.to_datetime(frame.pop(time_column), utc=True, errors="coerce")
    frame.index = index.dt.tz_convert(None)
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.asfreq("D")


def _smoothed_scores(frame: pd.DataFrame, smoothing_days: int) -> pd.DataFrame:
    """Recompute smoothed score columns without recomputing z-scores."""

    if smoothing_days < 1:
        raise ValueError("smoothing_days must be positive")
    out = frame.copy()
    out["CycleScore_S"] = out["CycleScore"].rolling(
        smoothing_days, min_periods=smoothing_days
    ).mean()
    out["TopScore_S"] = out["TopScore"].rolling(
        smoothing_days, min_periods=smoothing_days
    ).mean()
    out["BottomScore_S"] = out["BottomScore"].rolling(
        smoothing_days, min_periods=smoothing_days
    ).mean()
    return out


def _eligible_events(
    price: pd.Series,
    evaluation: EvaluationConfig,
    end: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return labels whose full future horizon is before ``end``."""

    tops, bottoms = hindsight_cycle_events(price, evaluation)
    top_end = end - pd.Timedelta(days=evaluation.top_horizon_days)
    bottom_end = end - pd.Timedelta(days=evaluation.bottom_horizon_days)
    return tops[tops <= top_end], bottoms[bottoms <= bottom_end]


def _score_candidate(
    scored: pd.DataFrame,
    config: IndicatorConfig,
    price: pd.Series,
    evaluation: EvaluationConfig,
    end: pd.Timestamp,
    scores_prepared: bool = False,
) -> dict[str, float]:
    """Score one candidate using labels entirely before the calibration end."""

    candidate = (
        scored if scores_prepared else _smoothed_scores(scored, config.smoothing_days)
    )
    candidate = apply_signal_rules(candidate, config)
    candidate = candidate.loc[:end]
    tops, bottoms = _eligible_events(price, evaluation, end)
    top_metrics, _ = event_metrics(
        tops,
        signal_episode_dates(candidate, -1),
        evaluation.match_window_days,
    )
    bottom_metrics, _ = event_metrics(
        bottoms,
        signal_episode_dates(candidate, 1),
        evaluation.match_window_days,
    )

    def finite_f1(metrics: pd.Series) -> float:
        value = metrics["f1"]
        return float(value) if pd.notna(value) else 0.0

    top_f1 = finite_f1(top_metrics)
    bottom_f1 = finite_f1(bottom_metrics)
    predicted = int(top_metrics["predicted_episodes"] + bottom_metrics["predicted_episodes"])
    # A no-signal candidate can otherwise look deceptively stable when a
    # training window contains no labelled event.  Require some evidence of
    # activity while keeping the penalty small and transparent.
    activity_penalty = 0.10 if predicted == 0 else 0.0
    return {
        "top_f1": top_f1,
        "bottom_f1": bottom_f1,
        "balanced_f1": 0.5 * (top_f1 + bottom_f1) - activity_penalty,
        "top_precision": float(top_metrics["precision"])
        if pd.notna(top_metrics["precision"])
        else np.nan,
        "bottom_precision": float(bottom_metrics["precision"])
        if pd.notna(bottom_metrics["precision"])
        else np.nan,
        "top_predicted": float(top_metrics["predicted_episodes"]),
        "bottom_predicted": float(bottom_metrics["predicted_episodes"]),
    }


def _candidate_config(
    normalization_window: int,
    smoothing_days: int,
    confirmation_days: int,
    top_zone: float,
    bottom_zone: float,
    include_tx_size_factor: bool,
    include_large_tx_factor: bool,
) -> IndicatorConfig:
    return IndicatorConfig(
        signal_mode="evidence",
        normalization_window=normalization_window,
        smoothing_days=smoothing_days,
        confirmation_days=confirmation_days,
        top_zone=top_zone,
        bottom_zone=bottom_zone,
        include_tx_size_factor=include_tx_size_factor,
        include_large_tx_factor=include_large_tx_factor,
        # Keep the causal regime rules fixed while calibrating the score.
        use_price_filter=True,
        alternating_signals=True,
    )


def calibrate(
    raw: pd.DataFrame,
    options: CalibrationOptions,
    evaluation: EvaluationConfig,
) -> tuple[IndicatorConfig, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Select parameters using the pre-holdout history only."""

    indicators = build_indicators(raw)
    last_date = indicators.index.max()
    holdout_start = last_date - pd.Timedelta(days=options.holdout_days - 1)
    calibration_end = holdout_start - pd.Timedelta(days=1)
    if calibration_end <= indicators.index.min():
        raise ValueError("holdout leaves no calibration history")

    rows: list[dict[str, object]] = []
    for normalization_window in options.normalization_windows:
        for include_tx_size in options.include_tx_size_options:
            large_options = (
                (False, True)
                if "LargeTxShare" in indicators.columns
                and indicators["LargeTxShare"].notna().any()
                else (False,)
            )
            for include_large_tx in large_options:
                base_config = _candidate_config(
                    normalization_window=normalization_window,
                    smoothing_days=1,
                    confirmation_days=3,
                    top_zone=1.0,
                    bottom_zone=-1.0,
                    include_tx_size_factor=include_tx_size,
                    include_large_tx_factor=include_large_tx,
                )
                # Rolling z-scores are the expensive part.  Reuse them for all
                # threshold, smoothing, and confirmation candidates in this block.
                base = build_composite(indicators, base_config)
                for smoothing_days in options.smoothing_days:
                    smoothed_base = _smoothed_scores(base, smoothing_days)
                    for confirmation_days in options.confirmation_days:
                        for top_zone in options.top_zones:
                            for bottom_zone in options.bottom_zones:
                                config = replace(
                                    base_config,
                                    smoothing_days=smoothing_days,
                                    confirmation_days=confirmation_days,
                                    top_zone=top_zone,
                                    bottom_zone=bottom_zone,
                                )
                                metrics = _score_candidate(
                                    smoothed_base,
                                    config,
                                    raw["PriceUSD"],
                                    evaluation,
                                    calibration_end,
                                    scores_prepared=True,
                                )
                                rows.append(
                                    {
                                        "normalization_window": normalization_window,
                                        "include_tx_size_factor": include_tx_size,
                                        "include_large_tx_factor": include_large_tx,
                                        "smoothing_days": smoothing_days,
                                        "confirmation_days": confirmation_days,
                                        "top_zone": top_zone,
                                        "bottom_zone": bottom_zone,
                                        **metrics,
                                    }
                                )

    results = pd.DataFrame(rows).sort_values(
        ["balanced_f1", "top_f1", "bottom_f1"], ascending=False
    )
    if results.empty:
        raise RuntimeError("The calibration grid produced no candidates")
    best = results.iloc[0]
    selected = _candidate_config(
        normalization_window=int(best["normalization_window"]),
        smoothing_days=int(best["smoothing_days"]),
        confirmation_days=int(best["confirmation_days"]),
        top_zone=float(best["top_zone"]),
        bottom_zone=float(best["bottom_zone"]),
        include_tx_size_factor=bool(best["include_tx_size_factor"]),
        include_large_tx_factor=bool(best["include_large_tx_factor"]),
    )
    return selected, results, holdout_start, calibration_end


def _holdout_report(
    scored: pd.DataFrame,
    price: pd.Series,
    evaluation: EvaluationConfig,
    holdout_start: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate only events and signals in the untouched holdout period."""

    tops, bottoms = hindsight_cycle_events(price, evaluation)
    tops = tops[tops >= holdout_start]
    bottoms = bottoms[bottoms >= holdout_start]
    holdout = scored.loc[holdout_start:]
    top_metrics, top_matches = event_metrics(
        tops,
        signal_episode_dates(holdout, -1),
        evaluation.match_window_days,
    )
    bottom_metrics, bottom_matches = event_metrics(
        bottoms,
        signal_episode_dates(holdout, 1),
        evaluation.match_window_days,
    )
    return pd.DataFrame({"Top": top_metrics, "Bottom": bottom_metrics}), top_matches, bottom_matches


def _print_results(
    selected: IndicatorConfig,
    calibration_results: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    holdout_start: pd.Timestamp,
    calibration_end: pd.Timestamp,
    performance: pd.DataFrame,
) -> None:
    print("\n=== BTC cycle indicator calibration ===")
    print(f"Calibration period ends: {calibration_end.date()}")
    print(f"Untouched holdout starts: {holdout_start.date()}")
    print("Learned parameters:")
    print(pd.Series(split_indicator_config(selected)["learned_parameters"]).to_string())
    print("\nInput parameters (fixed during this calibration):")
    print(pd.Series(split_indicator_config(selected)["input_parameters"]).to_string())
    print("\nPortfolio parameters (not used to select the indicator):")
    print(pd.Series(split_indicator_config(selected)["portfolio_parameters"]).to_string())
    print("\nBest calibration candidates:")
    columns = [
        "normalization_window",
        "include_tx_size_factor",
        "include_large_tx_factor",
        "smoothing_days",
        "confirmation_days",
        "top_zone",
        "bottom_zone",
        "balanced_f1",
        "top_f1",
        "bottom_f1",
    ]
    print(calibration_results[columns].head(10).round(4).to_string(index=False))
    print("\nHoldout event metrics:")
    print(holdout_summary.round(4).to_string())
    print("\nHoldout portfolio performance:")
    print(performance.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate BTC transaction-volume and cycle-indicator features"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="local daily raw-data CSV; otherwise fetch Blockchain.com data",
    )
    parser.add_argument("--holdout-days", type=int, default=365)
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("btc_calibrated_config.json"),
    )
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.holdout_days < 90:
        raise ValueError("holdout-days must be at least 90")

    raw = _read_input(args.input_csv)
    evaluation = EvaluationConfig(plot=False, walk_forward=False)
    options = CalibrationOptions(holdout_days=args.holdout_days)
    selected, calibration_results, holdout_start, calibration_end = calibrate(
        raw, options, evaluation
    )

    indicators = build_indicators(raw)
    scored = build_composite(indicators, selected)
    scored = scored.loc[scored["PriceUSD"].notna()].copy()
    usable = scored.dropna(subset=["CycleScore_S"]).copy()
    holdout_summary, top_matches, bottom_matches = _holdout_report(
        usable, raw["PriceUSD"], evaluation, holdout_start
    )
    holdout_frame = usable.loc[holdout_start:].copy()
    _, _, performance = backtest(holdout_frame, selected)
    buy_hold_full, strategy_full, full_performance = backtest(usable, selected)
    _print_results(
        selected,
        calibration_results,
        holdout_summary,
        holdout_start,
        calibration_end,
        performance,
    )
    print("\nFull-history performance using the calibrated configuration:")
    print(full_performance.round(4).to_string())
    holdout_event_counts = holdout_summary.loc["actual_events"]
    missing_sides = [
        side for side in ("Top", "Bottom") if holdout_event_counts[side] == 0
    ]
    if missing_sides:
        print(
            "\nWarning: the holdout contains no complete hindsight-labelled "
            + ", ".join(missing_sides)
            + " event(s). Increase --holdout-days before interpreting those F1 values."
        )

    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(
        json.dumps(
            {
                **indicator_config_to_payload(selected),
                "calibration_end": calibration_end.date().isoformat(),
                "holdout_start": holdout_start.date().isoformat(),
                "source_note": (
                    "TxSizeMom is average transfer-size momentum. "
                    "It is not a true large-transaction filter without labelled "
                    "transaction-level data."
                ),
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved calibrated configuration to {args.config_output}")

    if args.csv_output is not None:
        # Preserve the complete raw coverage, including indicator warm-up
        # rows.  Exporting only ``usable`` would silently change the benchmark
        # if this CSV were later reused for a backtest.
        export = scored.copy()
        export["BuyHold"] = buy_hold_full.reindex(export.index)
        export["Strategy"] = strategy_full.reindex(export.index)
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        export.to_csv(args.csv_output)
        print(f"Saved calibrated daily data to {args.csv_output}")

    if not args.no_plot:
        try:
            from backtest_btc_cycle import plot_backtest

            buy_hold, strategy, _ = backtest(usable, selected)
            plot_backtest(
                usable,
                top_matches,
                bottom_matches,
                buy_hold,
                strategy,
                selected,
            )
        except ImportError as exc:
            raise RuntimeError("Plotting requires Matplotlib") from exc


if __name__ == "__main__":
    main()
