"""Download daily BTC/USD prices and annotate retrospective local extrema.

The default definition uses a centered 15-day window: a local top must be
strictly higher than each of the seven preceding and seven following daily
prices; a local bottom must be strictly lower.  Because future prices are
required, these labels are suitable for historical analysis or supervised
targets, not for a live trading signal.

Examples:

    python3 annotate_btc_local_extrema.py
    python3 annotate_btc_local_extrema.py --window-days 14 --events-only
    python3 annotate_btc_local_extrema.py --input-csv my_btc_prices.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


API_URL = "https://api.blockchain.info/charts/market-price"
DEFAULT_START = "2018-01-01"
DEFAULT_OUTPUT = Path("btc_daily_local_extrema.csv")

DATE_COLUMN_CANDIDATES = ("date", "Date", "time", "Time", "timestamp", "x")
PRICE_COLUMN_CANDIDATES = (
    "price_usd",
    "PriceUSD",
    "close",
    "Close",
    "price",
    "Price",
)


def _coerce_daily_prices(dates: pd.Series, values: pd.Series) -> pd.Series:
    """Return a sorted, positive, UTC-normalized daily price series."""

    parsed_dates = pd.to_datetime(dates, utc=True, errors="coerce")
    parsed_values = pd.to_numeric(values, errors="coerce")
    frame = pd.DataFrame(
        {
            "date": parsed_dates,
            "price_usd": parsed_values.to_numpy(),
        }
    ).dropna(subset=["date"])
    frame["date"] = frame["date"].dt.normalize().dt.tz_localize(None)
    frame.loc[frame["price_usd"] <= 0, "price_usd"] = np.nan
    frame = frame.drop_duplicates(subset="date", keep="last").set_index("date")
    frame = frame.sort_index().asfreq("D")
    prices = frame["price_usd"].astype(float)
    prices.index.name = "date"
    return prices


def fetch_btc_daily_prices() -> pd.Series:
    """Fetch the complete unsampled Blockchain.com BTC/USD daily series."""

    query = urlencode(
        {"timespan": "all", "format": "json", "sampled": "false"}
    )
    request = Request(
        f"{API_URL}?{query}",
        headers={
            "Accept": "application/json",
            "User-Agent": "btc-local-extrema-annotator/1.0 (research use)",
        },
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    points = pd.DataFrame(payload.get("values", []))
    if points.empty or not {"x", "y"}.issubset(points.columns):
        raise RuntimeError("Blockchain.com returned no usable market-price data")

    dates = pd.to_datetime(points["x"], unit="s", utc=True, errors="coerce")
    return _coerce_daily_prices(dates, points["y"])


def read_btc_daily_prices(path: Path) -> pd.Series:
    """Read dates and BTC prices from a local CSV using common column names."""

    frame = pd.read_csv(path)
    date_column = next(
        (column for column in DATE_COLUMN_CANDIDATES if column in frame.columns),
        None,
    )
    price_column = next(
        (column for column in PRICE_COLUMN_CANDIDATES if column in frame.columns),
        None,
    )
    if date_column is None:
        raise ValueError(
            "Could not find a date column. Expected one of: "
            + ", ".join(DATE_COLUMN_CANDIDATES)
        )
    if price_column is None:
        raise ValueError(
            "Could not find a price column. Expected one of: "
            + ", ".join(PRICE_COLUMN_CANDIDATES)
        )
    return _coerce_daily_prices(frame[date_column], frame[price_column])


def annotate_local_extrema(prices: pd.Series, window_days: int = 7) -> pd.DataFrame:
    """Annotate strict centered-window local tops and bottoms.

    ``window_days`` observations are required on both sides of a date.  A
    missing price anywhere in that centered window makes the label
    unconfirmed. Equal-price plateaus are deliberately not extrema.
    """

    if window_days < 1:
        raise ValueError("window_days must be at least 1")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must use a DatetimeIndex")
    if prices.index.has_duplicates:
        raise ValueError("prices must have unique dates")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices must be sorted by date")

    prices = prices.astype(float)
    full_window = 2 * window_days + 1
    confirmed = prices.rolling(
        full_window,
        center=True,
        min_periods=full_window,
    ).count().eq(full_window)

    is_top = confirmed.copy()
    is_bottom = confirmed.copy()
    for offset in range(1, window_days + 1):
        is_top &= prices.gt(prices.shift(offset)) & prices.gt(prices.shift(-offset))
        is_bottom &= prices.lt(prices.shift(offset)) & prices.lt(prices.shift(-offset))

    labels = pd.Series("none", index=prices.index, dtype="string")
    labels.loc[~confirmed] = "unconfirmed"
    labels.loc[is_top] = "top"
    labels.loc[is_bottom] = "bottom"

    label_code = pd.Series(0, index=prices.index, dtype="Int8")
    label_code.loc[~confirmed] = pd.NA
    label_code.loc[is_top] = 1
    label_code.loc[is_bottom] = -1

    result = pd.DataFrame(
        {
            "price_usd": prices,
            "label": labels,
            "label_code": label_code,
            "is_local_top": is_top,
            "is_local_bottom": is_bottom,
            "label_confirmed": confirmed,
        }
    )
    result.index.name = "date"
    return result


def _parse_date(value: str, option: str) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option} must be a date such as 2018-01-01") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed.normalize()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect BTC daily prices and label strict local tops/bottoms"
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"first output date, inclusive (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="last output date, inclusive (default: latest available date)",
    )
    parser.add_argument(
        "--window-days",
        type=int,
        default=7,
        help="days required on each side of a strict local extremum (default: 7)",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="use a local CSV instead of downloading Blockchain.com data",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--events-only",
        action="store_true",
        help="write only confirmed top/bottom rows instead of every daily row",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.window_days < 1:
        raise SystemExit("--window-days must be at least 1")

    start = _parse_date(args.start, "--start")
    end = _parse_date(args.end, "--end") if args.end else None
    if end is not None and end < start:
        raise SystemExit("--end must be on or after --start")

    prices = (
        read_btc_daily_prices(args.input_csv)
        if args.input_csv is not None
        else fetch_btc_daily_prices()
    )
    annotated = annotate_local_extrema(prices, args.window_days).loc[start:end]
    if annotated.empty:
        raise SystemExit("No observations fall within the requested date range")

    if args.events_only:
        annotated = annotated.loc[annotated["label"].isin(["top", "bottom"])]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(args.output, date_format="%Y-%m-%d", float_format="%.8f")

    counts = annotated["label"].value_counts()
    print(f"Wrote {len(annotated):,} rows to {args.output}")
    print(
        "Labels: "
        f"{int(counts.get('top', 0))} tops, "
        f"{int(counts.get('bottom', 0))} bottoms, "
        f"{int(counts.get('unconfirmed', 0))} unconfirmed"
    )
    print(
        f"Rule: strict high/low versus {args.window_days} daily prices on each side"
    )


if __name__ == "__main__":
    main()
