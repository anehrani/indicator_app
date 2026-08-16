"""
Historical event backtest for btc_cycle_indicator.py.

The default data source is Blockchain.com's public Charts API; no Coin Metrics
account or API key is required. The documented free JSON endpoints do not
provide raw realized capitalization, so the default composite uses four
available factors and reports its component count.

The indicator itself is causal: every rolling feature uses data available on
or before the signal date, and the trading simulation executes on the next
day.  The historical top/bottom labels in this file intentionally use future
prices only to score the signal after the fact.  They are evaluation labels,
not inputs to the indicator.

Run from this directory:

    python3 -m pip install -r requirements.txt
    python3 backtest_btc_cycle.py

The event thresholds and matching window are configurable below.  They are
research choices, not universal definitions of a Bitcoin cycle top or bottom.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from btc_cycle_indicator import (
    IndicatorConfig,
    apply_signal_rules,
    backtest,
    build_composite,
    build_indicators,
    fetch_onchain_data,
    indicator_config_from_payload,
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Definitions used only to evaluate historical event timing."""

    # A top is a local high followed by at least this drawdown in the next
    # horizon.  A bottom is a local low followed by at least this rally.
    top_drawdown: float = 0.40
    bottom_return: float = 1.00
    top_horizon_days: int = 365
    bottom_horizon_days: int = 365

    # Local extrema are evaluated in a centered window.  This is acceptable
    # for retrospective labels because the labels are never fed to a signal.
    extrema_radius_days: int = 60

    # A signal is considered timely if its episode starts within this many
    # days before or after the hindsight event date.
    match_window_days: int = 120
    min_event_separation_days: int = 180

    csv_output: Path | None = None
    input_csv: Path | None = None
    plot: bool = True
    walk_forward: bool = True
    ablation: bool = False


def _future_rolling(
    series: pd.Series, horizon: int, operation: str
) -> pd.Series:
    """Apply a rolling min/max to dates t+1 through t+horizon."""

    if horizon < 1:
        raise ValueError("future horizon must be positive")
    if operation not in {"min", "max"}:
        raise ValueError("operation must be 'min' or 'max'")

    shifted = series.shift(-1)
    rolling = shifted.iloc[::-1].rolling(horizon, min_periods=horizon)
    result = getattr(rolling, operation)().iloc[::-1]
    return result.reindex(series.index)


def _read_local_csv(path: Path) -> pd.DataFrame:
    """Read a daily raw-data CSV without changing its historical coverage."""

    frame = pd.read_csv(path)
    time_column = next(
        (column for column in ("time", "x", "Date", "date") if column in frame),
        None,
    )
    if time_column is None:
        time_column = frame.columns[0]
    index = pd.to_datetime(frame.pop(time_column), utc=True, errors="coerce")
    frame.index = index.dt.tz_convert(None)
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.asfreq("D")


def _collapse_event_candidates(
    candidates: pd.Series,
    price: pd.Series,
    mode: str,
    min_separation_days: int,
) -> pd.DatetimeIndex:
    """Collapse nearby candidate dates into one event at the strongest price."""

    if mode not in {"top", "bottom"}:
        raise ValueError("mode must be 'top' or 'bottom'")

    dates = list(candidates[candidates].index)
    if not dates:
        return pd.DatetimeIndex([], name=price.index.name)

    groups: list[list[pd.Timestamp]] = []
    current = [dates[0]]
    for date in dates[1:]:
        if (date - current[-1]).days <= min_separation_days:
            current.append(date)
        else:
            groups.append(current)
            current = [date]
    groups.append(current)

    selected: list[pd.Timestamp] = []
    for group in groups:
        values = price.loc[group]
        selected.append(values.idxmax() if mode == "top" else values.idxmin())
    return pd.DatetimeIndex(sorted(selected), name=price.index.name)


def hindsight_cycle_events(
    price: pd.Series, config: EvaluationConfig | None = None
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return retrospective top and bottom event dates.

    A top must be a centered local maximum and experience the configured
    future drawdown.  A bottom must be a centered local minimum and experience
    the configured future rally.  The future windows make these labels
    hindsight-only evaluation targets.
    """

    config = config or EvaluationConfig()
    clean_price = price.where(price > 0).astype(float)
    radius = config.extrema_radius_days
    if radius < 1:
        raise ValueError("extrema_radius_days must be positive")

    extrema_window = 2 * radius + 1
    local_max = clean_price.eq(
        clean_price.rolling(extrema_window, center=True, min_periods=extrema_window).max()
    )
    local_min = clean_price.eq(
        clean_price.rolling(extrema_window, center=True, min_periods=extrema_window).min()
    )

    future_min = _future_rolling(
        clean_price, config.top_horizon_days, operation="min"
    )
    future_max = _future_rolling(
        clean_price, config.bottom_horizon_days, operation="max"
    )

    top_drawdown = 1 - future_min / clean_price
    bottom_rally = future_max / clean_price - 1
    top_candidates = local_max & (top_drawdown >= config.top_drawdown)
    bottom_candidates = local_min & (bottom_rally >= config.bottom_return)

    tops = _collapse_event_candidates(
        top_candidates,
        clean_price,
        mode="top",
        min_separation_days=config.min_event_separation_days,
    )
    bottoms = _collapse_event_candidates(
        bottom_candidates,
        clean_price,
        mode="bottom",
        min_separation_days=config.min_event_separation_days,
    )
    return tops, bottoms


def signal_episode_dates(frame: pd.DataFrame, zone: int) -> pd.DatetimeIndex:
    """Return the first date of each contiguous signal episode."""

    active = frame["Zone"].eq(zone).fillna(False)
    starts = active & ~active.shift(1, fill_value=False)
    return pd.DatetimeIndex(frame.index[starts], name=frame.index.name)


def match_events(
    actual: pd.DatetimeIndex,
    predicted: pd.DatetimeIndex,
    window_days: int,
) -> pd.DataFrame:
    """Greedily make one-to-one nearest matches between events."""

    if window_days < 0:
        raise ValueError("match_window_days cannot be negative")

    actual = pd.DatetimeIndex(sorted(actual))
    predicted = pd.DatetimeIndex(sorted(predicted))
    unused = set(predicted)
    rows: list[dict[str, object]] = []
    window = pd.Timedelta(days=window_days)

    for event_date in actual:
        choices = [candidate for candidate in unused if abs(candidate - event_date) <= window]
        if not choices:
            rows.append(
                {
                    "event_date": event_date,
                    "signal_date": pd.NaT,
                    "offset_days": np.nan,
                    "matched": False,
                }
            )
            continue

        signal_date = min(choices, key=lambda candidate: abs(candidate - event_date))
        unused.remove(signal_date)
        rows.append(
            {
                "event_date": event_date,
                "signal_date": signal_date,
                "offset_days": (signal_date - event_date).days,
                "matched": True,
            }
        )

    return pd.DataFrame(rows, columns=["event_date", "signal_date", "offset_days", "matched"])


def event_metrics(
    actual: pd.DatetimeIndex,
    predicted: pd.DatetimeIndex,
    window_days: int,
) -> tuple[pd.Series, pd.DataFrame]:
    """Calculate event precision, recall, F1, and timing statistics."""

    matches = match_events(actual, predicted, window_days)
    matched_count = int(matches["matched"].sum())
    actual_count = len(actual)
    predicted_count = len(predicted)
    precision = matched_count / predicted_count if predicted_count else np.nan
    recall = matched_count / actual_count if actual_count else np.nan
    if pd.notna(precision) and pd.notna(recall):
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else (0.0 if actual_count or predicted_count else np.nan)
        )
    else:
        f1 = np.nan
    offsets = matches.loc[matches["matched"], "offset_days"]

    metrics = pd.Series(
        {
            "actual_events": actual_count,
            "predicted_episodes": predicted_count,
            "matched_events": matched_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "median_offset_days": offsets.median() if not offsets.empty else np.nan,
            "median_abs_offset_days": offsets.abs().median() if not offsets.empty else np.nan,
        }
    )
    return metrics, matches


def _score_threshold_candidates(
    train: pd.DataFrame,
    indicator_config: IndicatorConfig,
    evaluation: EvaluationConfig,
) -> tuple[IndicatorConfig, pd.DataFrame]:
    """Select thresholds using only an earlier training window."""

    top_candidates = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    bottom_candidates = (-0.75, -1.0, -1.25, -1.5, -1.75, -2.0)
    confirmation_candidates = (3, 7, 14)
    actual_tops, actual_bottoms = hindsight_cycle_events(
        train["PriceUSD"], evaluation
    )
    rows: list[dict[str, object]] = []

    for top_zone in top_candidates:
        for bottom_zone in bottom_candidates:
            for confirmation_days in confirmation_candidates:
                candidate_config = replace(
                    indicator_config,
                    top_zone=top_zone,
                    bottom_zone=bottom_zone,
                    confirmation_days=confirmation_days,
                )
                candidate = apply_signal_rules(train.copy(), candidate_config)
                top_metrics, _ = event_metrics(
                    actual_tops,
                    signal_episode_dates(candidate, -1),
                    evaluation.match_window_days,
                )
                bottom_metrics, _ = event_metrics(
                    actual_bottoms,
                    signal_episode_dates(candidate, 1),
                    evaluation.match_window_days,
                )
                top_f1 = float(top_metrics["f1"]) if pd.notna(top_metrics["f1"]) else 0.0
                bottom_f1 = (
                    float(bottom_metrics["f1"])
                    if pd.notna(bottom_metrics["f1"])
                    else 0.0
                )
                rows.append(
                    {
                        "top_zone": top_zone,
                        "bottom_zone": bottom_zone,
                        "confirmation_days": confirmation_days,
                        "top_f1": top_f1,
                        "bottom_f1": bottom_f1,
                        "objective": top_f1 + bottom_f1,
                    }
                )

    candidates = pd.DataFrame(rows).sort_values(
        ["objective", "top_f1", "bottom_f1"], ascending=False
    )
    if candidates.empty:
        return indicator_config, candidates
    best = candidates.iloc[0]
    selected = replace(
        indicator_config,
        top_zone=float(best["top_zone"]),
        bottom_zone=float(best["bottom_zone"]),
        confirmation_days=int(best["confirmation_days"]),
    )
    return selected, candidates


def walk_forward_report(
    scored: pd.DataFrame,
    indicator_config: IndicatorConfig,
    evaluation: EvaluationConfig,
    train_days: int = 1460,
    test_days: int = 365,
) -> pd.DataFrame:
    """Tune thresholds on expanding history and score the next year.

    This is deliberately a small, transparent grid search.  It never uses
    test-period event labels to choose thresholds.  With only a few Bitcoin
    cycles, the result is still statistical evidence rather than proof.
    """

    if train_days < 365 or test_days < 90:
        raise ValueError("walk-forward windows are too short")

    first = scored.index.min() + pd.Timedelta(days=train_days)
    last = scored.index.max()
    all_tops, all_bottoms = hindsight_cycle_events(scored["PriceUSD"], evaluation)
    rows: list[dict[str, object]] = []
    split = first
    while split < last:
        train_end = split - pd.Timedelta(days=1)
        test_end = min(split + pd.Timedelta(days=test_days - 1), last)
        train = scored.loc[:train_end]
        test = scored.loc[split:test_end]
        if len(train) < train_days or len(test) < 90:
            split += pd.Timedelta(days=test_days)
            continue

        selected, _ = _score_threshold_candidates(train, indicator_config, evaluation)
        # Preserve the confirmation rolling window and alternating-signal
        # state across the train/test boundary.  Applying rules to the test
        # slice alone would restart both at day one and create an artificial
        # blind spot at the beginning of every out-of-sample window.
        history_with_zones = apply_signal_rules(
            scored.loc[:test_end].copy(), selected
        )
        test_with_zones = history_with_zones.loc[split:test_end]
        test_tops = all_tops[(all_tops >= split) & (all_tops <= test_end)]
        test_bottoms = all_bottoms[(all_bottoms >= split) & (all_bottoms <= test_end)]
        top_metrics, _ = event_metrics(
            test_tops,
            signal_episode_dates(test_with_zones, -1),
            evaluation.match_window_days,
        )
        bottom_metrics, _ = event_metrics(
            test_bottoms,
            signal_episode_dates(test_with_zones, 1),
            evaluation.match_window_days,
        )
        rows.append(
            {
                "train_end": train_end,
                "test_start": split,
                "test_end": test_end,
                "top_zone": selected.top_zone,
                "bottom_zone": selected.bottom_zone,
                "confirmation_days": selected.confirmation_days,
                "top_f1": top_metrics["f1"],
                "bottom_f1": bottom_metrics["f1"],
                "top_matches": top_metrics["matched_events"],
                "bottom_matches": bottom_metrics["matched_events"],
                "top_predicted": top_metrics["predicted_episodes"],
                "bottom_predicted": bottom_metrics["predicted_episodes"],
                "top_events": top_metrics["actual_events"],
                "bottom_events": bottom_metrics["actual_events"],
            }
        )
        split += pd.Timedelta(days=test_days)
    return pd.DataFrame(rows)


def evaluate_indicator(
    scored: pd.DataFrame,
    config: EvaluationConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate top and bottom episode timing against hindsight events."""

    config = config or EvaluationConfig()
    price = scored["PriceUSD"]
    tops, bottoms = hindsight_cycle_events(price, config)
    top_signals = signal_episode_dates(scored, zone=-1)
    bottom_signals = signal_episode_dates(scored, zone=1)

    top_summary, top_matches = event_metrics(
        tops, top_signals, config.match_window_days
    )
    bottom_summary, bottom_matches = event_metrics(
        bottoms, bottom_signals, config.match_window_days
    )
    summary = pd.DataFrame({"Top": top_summary, "Bottom": bottom_summary})
    return summary, top_matches, bottom_matches


def _aggregate_walk_forward(report: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """Aggregate one-to-one walk-forward counts into precision/recall/F1."""

    aggregate: dict[str, tuple[float, float, float]] = {}
    for side in ("top", "bottom"):
        if report.empty or f"{side}_matches" not in report.columns:
            aggregate[side] = (np.nan, np.nan, np.nan)
            continue
        matched = report[f"{side}_matches"].sum()
        predicted = report[f"{side}_predicted"].sum()
        events = report[f"{side}_events"].sum()
        precision = matched / predicted if predicted else np.nan
        recall = matched / events if events else np.nan
        if pd.notna(precision) and pd.notna(recall):
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else (0.0 if events or predicted else np.nan)
            )
        else:
            f1 = np.nan
        aggregate[side] = (precision, recall, f1)
    return aggregate


def factor_ablation_report(
    indicators: pd.DataFrame,
    indicator_config: IndicatorConfig,
    evaluation: EvaluationConfig,
) -> pd.DataFrame:
    """Measure the effect of removing each factor.

    This is a diagnostic, not another tuning pass: each factor is removed
    before z-scoring and the remaining factors are reweighted equally.  The
    walk-forward columns are the useful comparison because their thresholds
    are selected inside each training window, never from the test labels.
    """

    factor_columns: dict[str, tuple[str, ...]] = {
        "NVTS": ("NVTS",),
        "Puell": ("Puell",),
        "AddrMom": ("AddrMom",),
        "TxMom": ("TxMom",),
        "MVRV": ("MVRV", "MVRV_Z"),
    }
    rows: list[dict[str, object]] = []
    for factor, columns in factor_columns.items():
        if not any(
            column in indicators.columns and indicators[column].notna().any()
            for column in columns
        ):
            continue

        ablated = indicators.copy()
        for column in columns:
            if column in ablated.columns:
                ablated[column] = np.nan
        candidate = build_composite(ablated, indicator_config)
        candidate = candidate.loc[candidate["PriceUSD"].notna()].copy()
        candidate = candidate.dropna(subset=["CycleScore_S"])
        if candidate.empty:
            continue

        summary, _, _ = evaluate_indicator(candidate, evaluation)
        row: dict[str, object] = {
            "dropped_factor": factor,
            "factors_used": int(candidate["ComponentCount"].max()),
            "full_top_f1": summary.loc["f1", "Top"],
            "full_bottom_f1": summary.loc["f1", "Bottom"],
        }
        if evaluation.walk_forward:
            walk_forward = walk_forward_report(
                candidate, indicator_config, evaluation
            )
            aggregate = _aggregate_walk_forward(walk_forward)
            for side in ("top", "bottom"):
                precision, recall, f1 = aggregate[side]
                row[f"oos_{side}_precision"] = precision
                row[f"oos_{side}_recall"] = recall
                row[f"oos_{side}_f1"] = f1
        rows.append(row)

    return pd.DataFrame(rows)


def _print_report(
    scored: pd.DataFrame,
    summary: pd.DataFrame,
    top_matches: pd.DataFrame,
    bottom_matches: pd.DataFrame,
    performance: pd.DataFrame,
    evaluation: EvaluationConfig,
    indicator_config: IndicatorConfig,
) -> None:
    """Print a compact, explicit report."""

    print("\n=== BTC cycle indicator backtest ===")
    print(
        f"Evaluated range (after indicator warm-up): "
        f"{scored.index.min().date()} to {scored.index.max().date()}"
    )
    print(f"Rows evaluated: {len(scored):,}")
    source = (
        f"local CSV ({evaluation.input_csv})"
        if evaluation.input_csv is not None
        else "Blockchain.com public Charts API"
    )
    print(f"Data source: {source}")
    factor_counts = scored["ComponentCount"].dropna()
    if not factor_counts.empty:
        print(f"Factors used: {int(factor_counts.max())}")
    print(
        f"Signal mode: {indicator_config.signal_mode}; "
        f"price filter: {'on' if indicator_config.use_price_filter else 'off'}"
    )
    print(
        "Portfolio exposure: "
        f"initial={indicator_config.initial_position:.0%}, "
        f"top={indicator_config.top_position:.0%}, "
        f"bottom={indicator_config.bottom_position:.0%}; "
        f"trend re-entry={'on' if indicator_config.trend_reentry else 'off'}"
    )
    print(
        "Turning-point confirmation: "
        f"{'on' if indicator_config.turning_point_confirmation else 'off'}"
    )
    if indicator_config.top_factors is not None:
        print("Top factors: " + ", ".join(indicator_config.top_factors))
    if indicator_config.bottom_factors is not None:
        print("Bottom factors: " + ", ".join(indicator_config.bottom_factors))
    print(
        "Hindsight labels: "
        f"top drawdown >= {evaluation.top_drawdown:.0%} in "
        f"{evaluation.top_horizon_days}d; "
        f"bottom rally >= {evaluation.bottom_return:.0%} in "
        f"{evaluation.bottom_horizon_days}d"
    )
    print(f"Event match window: +/- {evaluation.match_window_days} days")

    print("\nEvent detection metrics:")
    print(summary.round(4).to_string())

    print("\nMatched top events (signal offset: positive = late):")
    print(top_matches.to_string(index=False))
    print("\nMatched bottom events (signal offset: positive = late):")
    print(bottom_matches.to_string(index=False))

    print("\nPortfolio performance:")
    print(performance.round(4).to_string())


def _print_walk_forward(report: pd.DataFrame) -> None:
    """Print expanding-window out-of-sample results."""

    print("\nWalk-forward out-of-sample threshold evaluation:")
    if report.empty:
        print("No complete train/test windows were available.")
        return
    display = report.copy()
    for column in ("train_end", "test_start", "test_end"):
        display[column] = pd.to_datetime(display[column]).dt.strftime("%Y-%m-%d")
    print(display.round(4).to_string(index=False))
    aggregate = _aggregate_walk_forward(report)
    print(
        "Aggregate test precision/recall/F1: "
        f"top={aggregate['top'][0]:.4f}/{aggregate['top'][1]:.4f}/{aggregate['top'][2]:.4f}, "
        f"bottom={aggregate['bottom'][0]:.4f}/{aggregate['bottom'][1]:.4f}/{aggregate['bottom'][2]:.4f}"
    )


def _print_ablation(report: pd.DataFrame) -> None:
    """Print leave-one-factor-out results without implying optimization."""

    print("\nLeave-one-factor-out diagnostic:")
    if report.empty:
        print("No factor ablation results were available.")
        return
    columns = [
        "dropped_factor",
        "factors_used",
        "full_top_f1",
        "full_bottom_f1",
        "oos_top_precision",
        "oos_top_recall",
        "oos_top_f1",
        "oos_bottom_precision",
        "oos_bottom_recall",
        "oos_bottom_f1",
    ]
    columns = [column for column in columns if column in report.columns]
    print(report[columns].round(4).to_string(index=False))


def plot_backtest(
    scored: pd.DataFrame,
    top_matches: pd.DataFrame,
    bottom_matches: pd.DataFrame,
    buy_hold: pd.Series,
    strategy: pd.Series,
    indicator_config: IndicatorConfig,
) -> None:
    """Plot price, hindsight events, signals, score, and equity curves."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires Matplotlib. Install it with "
            "'python3 -m pip install matplotlib'."
        ) from exc

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1.4]},
    )

    price_ax = axes[0]
    price_ax.plot(scored.index, scored["PriceUSD"], color="black", lw=1.0, label="BTC price")
    price_ax.set_yscale("log")
    price_ax.scatter(
        top_matches["event_date"],
        scored["PriceUSD"].reindex(top_matches["event_date"]),
        color="darkorange",
        marker="x",
        s=45,
        label="Hindsight top event",
    )
    price_ax.scatter(
        bottom_matches["event_date"],
        scored["PriceUSD"].reindex(bottom_matches["event_date"]),
        color="green",
        marker="x",
        s=45,
        label="Hindsight bottom event",
    )
    top_signal_dates = scored.index[scored["Zone"].eq(-1)]
    bottom_signal_dates = scored.index[scored["Zone"].eq(1)]
    price_ax.scatter(
        top_signal_dates,
        scored["PriceUSD"].reindex(top_signal_dates),
        color="red",
        s=8,
        label="Top-zone signal",
    )
    price_ax.scatter(
        bottom_signal_dates,
        scored["PriceUSD"].reindex(bottom_signal_dates),
        color="limegreen",
        s=8,
        label="Bottom-zone signal",
    )
    price_ax.set_ylabel("USD (log)")
    price_ax.legend(loc="upper left", ncol=2)
    price_ax.set_title("BTC cycle indicator: retrospective event validation")

    score_ax = axes[1]
    if indicator_config.signal_mode == "evidence":
        score_ax.plot(
            scored.index,
            scored["TopScore_S"],
            color="red",
            lw=1.0,
            label="Top evidence",
        )
        score_ax.plot(
            scored.index,
            scored["BottomScore_S"],
            color="green",
            lw=1.0,
            label="Bottom evidence",
        )
        score_ax.axhline(indicator_config.top_zone, color="red", ls="--", lw=1)
        score_ax.axhline(
            abs(indicator_config.bottom_zone), color="green", ls="--", lw=1
        )
        score_ax.legend(loc="upper left")
    else:
        score_ax.plot(scored.index, scored["CycleScore_S"], color="purple", lw=1.0)
        score_ax.axhline(indicator_config.top_zone, color="red", ls="--", lw=1)
        score_ax.axhline(indicator_config.bottom_zone, color="green", ls="--", lw=1)
    score_ax.axhline(0, color="grey", lw=0.5)
    score_ax.set_ylabel("Smoothed score")

    equity_ax = axes[2]
    equity_ax.plot(buy_hold.index, buy_hold, color="grey", label="Buy & hold")
    equity_ax.plot(strategy.index, strategy, color="blue", label="Cycle strategy")
    equity_ax.set_yscale("log")
    equity_ax.set_ylabel("Growth of $1 (log)")
    equity_ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def run_backtest(
    indicator_config: IndicatorConfig | None = None,
    evaluation_config: EvaluationConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download data, construct the indicator, and run the full evaluation."""

    indicator_config = indicator_config or IndicatorConfig()
    evaluation_config = evaluation_config or EvaluationConfig()

    raw = (
        _read_local_csv(evaluation_config.input_csv)
        if evaluation_config.input_csv is not None
        else fetch_onchain_data()
    )
    indicators = build_indicators(raw)
    scored = build_composite(indicators, indicator_config)
    # Price is required for labels and returns.  Do not forward-fill it.
    scored = scored.loc[scored["PriceUSD"].notna()].copy()
    usable = scored.dropna(subset=["CycleScore_S"]).copy()
    if usable.empty:
        coverage = scored[
            [column for column in scored.columns if column in {
                "PriceUSD",
                "CapMrktCurUSD",
                "TxTfrValAdjUSD",
                "TxCnt",
                "AdrActCnt",
                "IssTotUSD",
            }]
        ].notna().sum()
        coverage_text = ", ".join(
            f"{column}={int(count)}" for column, count in coverage.items()
        )
        raise RuntimeError(
            "Not enough complete history for the configured indicator. "
            "Daily non-null observations: " + coverage_text + ". "
            "Check the downloaded chart coverage or use a shorter "
            "--normalization-window."
        )

    summary, top_matches, bottom_matches = evaluate_indicator(
        usable, evaluation_config
    )
    buy_hold, strategy, performance = backtest(usable, indicator_config)
    walk_forward = (
        walk_forward_report(usable, indicator_config, evaluation_config)
        if evaluation_config.walk_forward
        else pd.DataFrame()
    )
    ablation = (
        factor_ablation_report(
            indicators, indicator_config, evaluation_config
        )
        if evaluation_config.ablation
        else pd.DataFrame()
    )
    _print_report(
        usable,
        summary,
        top_matches,
        bottom_matches,
        performance,
        evaluation_config,
        indicator_config,
    )
    _print_walk_forward(walk_forward)
    if evaluation_config.ablation:
        _print_ablation(ablation)

    if evaluation_config.csv_output is not None:
        output = evaluation_config.csv_output
        output.parent.mkdir(parents=True, exist_ok=True)
        export = usable.copy()
        export["BuyHold"] = buy_hold
        export["Strategy"] = strategy
        export.to_csv(output)
        print(f"\nSaved daily backtest data to {output}")

    if evaluation_config.plot:
        plot_backtest(
            usable,
            top_matches,
            bottom_matches,
            buy_hold,
            strategy,
            indicator_config,
        )
    return summary, performance


def parse_args() -> tuple[IndicatorConfig, EvaluationConfig]:
    """Build configurable command-line parameters without changing the code."""

    def parse_factor_list(value: str | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        factors = tuple(
            factor.strip().lower() for factor in value.split(",") if factor.strip()
        )
        if not factors:
            raise argparse.ArgumentTypeError("factor list cannot be empty")
        allowed = {"nvts", "puell", "addr", "tx", "mvrv"}
        unknown = sorted(set(factors).difference(allowed))
        if unknown:
            raise argparse.ArgumentTypeError(
                "unknown factor(s): " + ", ".join(unknown)
            )
        if len(set(factors)) != len(factors):
            raise argparse.ArgumentTypeError("factor list cannot contain duplicates")
        return factors

    parser = argparse.ArgumentParser(
        description="Backtest BTC cycle-zone timing against historical events"
    )
    parser.add_argument(
        "--signal-mode",
        choices=("evidence", "legacy"),
        default="evidence",
        help="evidence uses separate top/bottom scores; legacy reproduces the old rule",
    )
    parser.add_argument("--top-zone", type=float, default=1.0)
    parser.add_argument("--bottom-zone", type=float, default=-1.0)
    parser.add_argument("--normalization-window", type=int, default=1095)
    parser.add_argument("--smoothing-days", type=int, default=7)
    parser.add_argument("--confirmation-days", type=int, default=3)
    parser.add_argument("--trading-cost", type=float, default=0.001)
    parser.add_argument("--extreme-component-z", type=float, default=0.75)
    parser.add_argument("--min-extreme-components", type=int, default=2)
    parser.add_argument("--price-high-window", type=int, default=730)
    parser.add_argument("--top-price-high-ratio", type=float, default=0.85)
    parser.add_argument("--bottom-price-high-ratio", type=float, default=0.80)
    parser.add_argument(
        "--initial-position",
        type=float,
        default=0.0,
        help="initial BTC exposure as a fraction from 0 to 1 (default: 0)",
    )
    parser.add_argument(
        "--top-position",
        type=float,
        default=0.0,
        help="BTC exposure after a top signal (default: 0)",
    )
    parser.add_argument(
        "--bottom-position",
        type=float,
        default=1.0,
        help="BTC exposure after a bottom signal (default: 1)",
    )
    parser.add_argument(
        "--trend-reentry",
        action="store_true",
        help="re-enter after a confirmed recovery above the long-term moving average",
    )
    parser.add_argument("--reentry-sma-days", type=int, default=200)
    parser.add_argument("--reentry-confirmation-days", type=int, default=7)
    parser.add_argument(
        "--include-tx-size-factor",
        action="store_true",
        help="include average transfer-size momentum as an additional factor",
    )
    parser.add_argument(
        "--include-large-tx-factor",
        action="store_true",
        help="include labelled large-transfer share (requires TxLargeVolumeUSD)",
    )
    parser.add_argument(
        "--turning-point-confirmation",
        action="store_true",
        help="require a causal price pullback/bounce and falling evidence score",
    )
    parser.add_argument("--turning-point-window-days", type=int, default=14)
    parser.add_argument("--top-reversal-return", type=float, default=0.02)
    parser.add_argument("--bottom-reversal-return", type=float, default=0.02)
    parser.add_argument("--score-reversal-days", type=int, default=7)
    parser.add_argument(
        "--top-factors",
        type=parse_factor_list,
        default=None,
        help="comma-separated top factors (default: all available factors)",
    )
    parser.add_argument(
        "--bottom-factors",
        type=parse_factor_list,
        default=None,
        help="comma-separated bottom factors (default: all available factors)",
    )
    parser.add_argument(
        "--no-price-filter",
        action="store_true",
        help="disable the causal recent-high regime filter",
    )
    parser.add_argument(
        "--no-alternating-signals",
        action="store_true",
        help="allow repeated same-direction signal episodes",
    )
    parser.add_argument("--top-drawdown", type=float, default=0.40)
    parser.add_argument("--bottom-return", type=float, default=1.00)
    parser.add_argument("--top-horizon-days", type=int, default=365)
    parser.add_argument("--bottom-horizon-days", type=int, default=365)
    parser.add_argument("--extrema-radius-days", type=int, default=60)
    parser.add_argument("--match-window-days", type=int, default=120)
    parser.add_argument("--min-event-separation-days", type=int, default=180)
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=None,
        help="optional path for daily scores, zones, and equity curves",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="use this local daily data CSV instead of fetching the API",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="load indicator parameters from calibrate_btc_cycle.py output",
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="skip the Matplotlib chart"
    )
    parser.add_argument(
        "--no-walk-forward",
        action="store_true",
        help="skip expanding-window threshold evaluation",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="run leave-one-factor-out diagnostics (slower, but useful for model review)",
    )
    args = parser.parse_args()

    if args.config_json is not None:
        payload = json.loads(args.config_json.read_text(encoding="utf-8"))
        indicator_config = indicator_config_from_payload(payload)
    else:
        indicator_config = IndicatorConfig(
            signal_mode=args.signal_mode,
            top_zone=args.top_zone,
            bottom_zone=args.bottom_zone,
            normalization_window=args.normalization_window,
            smoothing_days=args.smoothing_days,
            confirmation_days=args.confirmation_days,
            trading_cost=args.trading_cost,
            extreme_component_z=args.extreme_component_z,
            min_extreme_components=args.min_extreme_components,
            use_price_filter=not args.no_price_filter,
            price_high_window=args.price_high_window,
            top_price_high_ratio=args.top_price_high_ratio,
            bottom_price_high_ratio=args.bottom_price_high_ratio,
            alternating_signals=not args.no_alternating_signals,
            top_factors=args.top_factors,
            bottom_factors=args.bottom_factors,
            initial_position=args.initial_position,
            top_position=args.top_position,
            bottom_position=args.bottom_position,
            trend_reentry=args.trend_reentry,
            reentry_sma_days=args.reentry_sma_days,
            reentry_confirmation_days=args.reentry_confirmation_days,
            include_tx_size_factor=args.include_tx_size_factor,
            include_large_tx_factor=args.include_large_tx_factor,
            turning_point_confirmation=args.turning_point_confirmation,
            turning_point_window_days=args.turning_point_window_days,
            top_reversal_return=args.top_reversal_return,
            bottom_reversal_return=args.bottom_reversal_return,
            score_reversal_days=args.score_reversal_days,
        )
    evaluation_config = EvaluationConfig(
        top_drawdown=args.top_drawdown,
        bottom_return=args.bottom_return,
        top_horizon_days=args.top_horizon_days,
        bottom_horizon_days=args.bottom_horizon_days,
        extrema_radius_days=args.extrema_radius_days,
        match_window_days=args.match_window_days,
        min_event_separation_days=args.min_event_separation_days,
        csv_output=args.csv_output,
        input_csv=args.input_csv,
        plot=not args.no_plot,
        walk_forward=not args.no_walk_forward,
        ablation=args.ablation,
    )
    return indicator_config, evaluation_config


if __name__ == "__main__":
    indicator_parameters, evaluation_parameters = parse_args()
    run_backtest(indicator_parameters, evaluation_parameters)
