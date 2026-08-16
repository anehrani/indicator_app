"""Create a human-reviewable BTC cycle annotation template.

The generated suggestions come from the existing retrospective labels, but
they are *not* treated as truth.  Review the dates, change ``label`` when
needed, set ``approved`` to 1 only for dates you want the supervised
calibrator to learn, and save the CSV.

Example:

    python3 annotate_btc_cycles.py \
        --input-csv btc_calibrated_backtest.csv \
        --output btc_cycle_annotations.csv

Expected reviewed columns:

    date,label,price_usd,approved,notes

where ``label`` is ``top`` or ``bottom`` and ``approved`` is 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest_btc_cycle import EvaluationConfig, _read_local_csv, hindsight_cycle_events
from btc_cycle_indicator import build_indicators, fetch_onchain_data, robust_rolling_z


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a reviewed BTC top/bottom annotation CSV"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="local daily data CSV; otherwise fetch the free daily source",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("btc_cycle_annotations.csv"),
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="write only the header instead of retrospective suggestions",
    )
    parser.add_argument(
        "--normalization-window",
        type=int,
        default=1095,
        help=(
            "exclude suggestions before this many days of history, because "
            "the supervised model cannot construct its rolling factors there"
        ),
    )
    args = parser.parse_args()

    raw = (
        _read_local_csv(args.input_csv)
        if args.input_csv is not None
        else fetch_onchain_data()
    )
    price = raw["PriceUSD"].where(raw["PriceUSD"] > 0)
    rows: list[dict[str, object]] = []

    if not args.empty:
        tops, bottoms = hindsight_cycle_events(price, EvaluationConfig())
        # Calculate the actual first date at which all four unchanged model
        # inputs have a valid robust z-score.  A fixed calendar offset is not
        # sufficient when the source contains early missing observations.
        indicators = build_indicators(raw)
        valid_factors = pd.concat(
            [robust_rolling_z(indicators[name], args.normalization_window) for name in
             ("NVTS", "Puell", "AddrMom", "TxMom")],
            axis=1,
        ).notna().all(axis=1)
        usable_dates = set(pd.DatetimeIndex(indicators.index[valid_factors]))
        for label, dates in (("top", tops), ("bottom", bottoms)):
            for date in dates:
                if date not in usable_dates:
                    continue
                rows.append(
                    {
                        "date": date.date().isoformat(),
                        "label": label,
                        "price_usd": float(price.loc[date]),
                        "approved": 0,
                        "notes": "review suggested date; do not accept automatically",
                    }
                )

    annotations = pd.DataFrame(
        rows,
        columns=["date", "label", "price_usd", "approved", "notes"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotations.to_csv(args.output, index=False)
    print(f"Wrote annotation template to {args.output}")
    print(
        "Review the dates and set approved=1 only for exact cycle tops/bottoms "
        "before running supervised calibration."
    )


if __name__ == "__main__":
    main()
