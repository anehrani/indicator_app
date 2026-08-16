"""Visualize BTC price and cycle-indicator evidence without trading logic.

This script deliberately does not calculate positions, returns, or
transaction costs.  It overlays the causal indicator with retrospective
cycle-event labels so the timing can be inspected visually.

Examples:

    python3 plot_btc_cycle_indicator.py --output btc_indicator.png
    python3 plot_btc_cycle_indicator.py \
        --input-csv btc_calibrated_backtest.csv \
        --config-json btc_calibrated_config.json \
        --output btc_indicator_calibrated.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_btc_cycle import (
    EvaluationConfig,
    _read_local_csv,
    hindsight_cycle_events,
    signal_episode_dates,
)
from btc_cycle_indicator import (
    IndicatorConfig,
    build_composite,
    build_indicators,
    fetch_onchain_data,
    indicator_config_from_payload,
    robust_rolling_z,
)


def _load_config(path: Path | None) -> IndicatorConfig:
    if path is None:
        return IndicatorConfig()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return indicator_config_from_payload(payload)


def _factor_zscores(
    indicators: pd.DataFrame, config: IndicatorConfig
) -> pd.DataFrame:
    """Recreate the factor z-scores for the diagnostic lower panel."""

    factor_columns = {
        "NVTS": "NVTS",
        "Puell": "Puell",
        "AddrMom": "AddrMom",
        "TxMom": "TxMom",
    }
    if config.include_tx_size_factor:
        factor_columns["TxSizeMom"] = "TxSizeMom"
    if config.include_large_tx_factor:
        factor_columns["LargeTxShare"] = "LargeTxShare"
    if "MVRV_Z" in indicators.columns and indicators["MVRV_Z"].notna().any():
        factor_columns["MVRV"] = "MVRV_Z"
    elif "MVRV" in indicators.columns and indicators["MVRV"].notna().any():
        factor_columns["MVRV"] = "MVRV"

    result: dict[str, pd.Series] = {}
    for label, column in factor_columns.items():
        if column in indicators.columns and indicators[column].notna().any():
            result[label] = robust_rolling_z(
                indicators[column], config.normalization_window
            )
    return pd.DataFrame(result, index=indicators.index)


def _parse_date(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot BTC price and cycle-indicator values without trading"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="local daily data CSV; otherwise fetch the free Blockchain.com data",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="optional calibrated configuration JSON",
    )
    parser.add_argument("--start", default=None, help="first date to display")
    parser.add_argument("--end", default=None, help="last date to display")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional PNG/PDF path; otherwise display the figure",
    )
    parser.add_argument(
        "--no-events",
        action="store_true",
        help="hide retrospective hindsight top/bottom labels",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="save without opening an interactive window",
    )
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires Matplotlib. Install it with "
            "'python3 -m pip install matplotlib'."
        ) from exc

    config = _load_config(args.config_json)
    raw = (
        _read_local_csv(args.input_csv)
        if args.input_csv is not None
        else fetch_onchain_data()
    )
    indicators = build_indicators(raw)
    scored = build_composite(indicators, config)
    scored = scored.loc[scored["PriceUSD"].notna()].copy()
    usable = scored.dropna(subset=["CycleScore_S"]).copy()
    if usable.empty:
        raise RuntimeError("No complete indicator history is available to plot")

    start = _parse_date(args.start) or raw.index.min()
    end = _parse_date(args.end) or raw.index.max()
    if start > end:
        raise ValueError("--start must be on or before --end")
    plot_price = raw["PriceUSD"].loc[start:end].where(lambda values: values > 0)
    plot_scored = usable.loc[start:end]
    plot_z = _factor_zscores(indicators, config).loc[start:end]

    evaluation = EvaluationConfig()
    tops, bottoms = hindsight_cycle_events(raw["PriceUSD"], evaluation)
    tops = tops[(tops >= start) & (tops <= end)]
    bottoms = bottoms[(bottoms >= start) & (bottoms <= end)]
    top_signals = signal_episode_dates(usable, -1)
    bottom_signals = signal_episode_dates(usable, 1)
    top_signals = top_signals[(top_signals >= start) & (top_signals <= end)]
    bottom_signals = bottom_signals[
        (bottom_signals >= start) & (bottom_signals <= end)
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(16, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 2.0, 2.4]},
    )

    price_ax, score_ax, factor_ax = axes
    price_ax.plot(plot_price.index, plot_price, color="black", lw=1.0, label="BTC price")
    price_ax.set_yscale("log")
    price_ax.set_ylabel("BTC price (USD, log)")
    price_ax.set_title("BTC cycle indicator versus price")

    if not args.no_events:
        price_ax.scatter(
            tops,
            plot_price.reindex(tops),
            marker="x",
            s=65,
            color="darkorange",
            label="Hindsight cycle top",
            zorder=5,
        )
        price_ax.scatter(
            bottoms,
            plot_price.reindex(bottoms),
            marker="x",
            s=65,
            color="green",
            label="Hindsight cycle bottom",
            zorder=5,
        )
    price_ax.scatter(
        top_signals,
        plot_price.reindex(top_signals),
        marker="v",
        s=42,
        color="red",
        label="Indicator top signal",
        zorder=6,
    )
    price_ax.scatter(
        bottom_signals,
        plot_price.reindex(bottom_signals),
        marker="^",
        s=42,
        color="limegreen",
        label="Indicator bottom signal",
        zorder=6,
    )
    price_ax.legend(loc="upper left", ncol=2)

    if config.signal_mode == "evidence":
        score_ax.plot(
            plot_scored.index,
            plot_scored["TopScore_S"],
            color="red",
            lw=1.1,
            label="Top evidence",
        )
        score_ax.plot(
            plot_scored.index,
            plot_scored["BottomScore_S"],
            color="green",
            lw=1.1,
            label="Bottom evidence",
        )
        score_ax.axhline(config.top_zone, color="red", ls="--", lw=0.9)
        score_ax.axhline(abs(config.bottom_zone), color="green", ls="--", lw=0.9)
        score_ax.set_ylabel("Evidence score")
    else:
        score_ax.plot(
            plot_scored.index,
            plot_scored["CycleScore_S"],
            color="purple",
            lw=1.1,
            label="Cycle score",
        )
        score_ax.axhline(config.top_zone, color="red", ls="--", lw=0.9)
        score_ax.axhline(config.bottom_zone, color="green", ls="--", lw=0.9)
        score_ax.set_ylabel("Cycle score")
    score_ax.axhline(0, color="grey", lw=0.7)
    score_ax.legend(loc="upper left")

    for column in plot_z.columns:
        factor_ax.plot(plot_z.index, plot_z[column], lw=0.9, label=column)
    factor_ax.axhline(0, color="grey", lw=0.7)
    factor_ax.axhline(config.extreme_component_z, color="grey", ls=":", lw=0.7)
    factor_ax.axhline(-config.extreme_component_z, color="grey", ls=":", lw=0.7)
    factor_ax.set_ylabel("Factor robust z-score")
    factor_ax.set_xlabel("Date")
    factor_ax.legend(loc="upper left", ncol=3)

    source = "local CSV" if args.input_csv is not None else "Blockchain.com public Charts API"
    fig.text(
        0.01,
        0.01,
        f"Source: {source} | Config: {config.signal_mode} | "
        "Orange/green x markers are hindsight labels, not causal inputs",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160, bbox_inches="tight")
        print(f"Saved figure to {args.output}")
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
