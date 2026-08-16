"""Collect and construct features for the BTC local-extrema classifier.

The feature definitions are causal: every rolling value at date ``t`` uses
only observations from dates at or before ``t``.  The local-extrema labels are
retrospective and are joined only after the features have been constructed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


BLOCKCHAIN_CHART_URL = "https://api.blockchain.info/charts"
COINMETRICS_URL = (
    "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
)
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD"
# Several engineered features normalize an already-smoothed metric over 365
# days. Start three years before the annotated sample to preserve 2018 labels.
DEFAULT_RAW_START = "2015-01-01"
DEFAULT_ANNOTATIONS = Path("btc_daily_local_extrema.csv")
DEFAULT_OUTPUT = Path("btc_probabilistic_training_data.csv")
DEFAULT_FOURIER_PERIODS = (365.25, 1461.0)
DEFAULT_FOURIER_HARMONICS = 3
FOURIER_ORIGIN = pd.Timestamp("2009-01-03")
FEATURE_CHANGE_LAGS = (1, 7, 30)

BLOCKCHAIN_CHARTS = {
    "PriceUSD": "market-price",
    "MarketCapUSD": "market-cap",
    "TransferVolumeUSD": "estimated-transaction-volume-usd",
    "TransactionCount": "n-transactions",
    "ActiveAddressCount": "n-unique-addresses",
}
COINMETRICS_METRICS = {
    "IssuanceUSD": "IssTotUSD",
    "BTCTradingVolumeUSD": "volume_reported_spot_usd_1d",
}
RAW_FEATURE_COLUMNS = (
    "TxCountMomentum",
    "ActiveAddressMomentum",
    "NVT90",
    "MVRV",
    "PuellMultiple",
    "BTCTradingVolumeUSD",
)
LOG_FEATURE_COLUMNS = tuple(f"Log{column}" for column in RAW_FEATURE_COLUMNS)
CHANGE_FEATURE_COLUMNS = tuple(
    f"{column}Change{lag}D"
    for column in LOG_FEATURE_COLUMNS
    for lag in FEATURE_CHANGE_LAGS
)
PRICE_FEATURE_COLUMNS = (
    *(f"LogReturn{lag}D" for lag in (1, 3, 7, 14, 30, 60, 90)),
    *(f"PriceVsEMA{window}" for window in (20, 50, 200)),
    *(f"PriceVsSMA{window}" for window in (20, 50, 200)),
    *(f"DistanceFromHigh{window}" for window in (30, 90, 365)),
    *(f"DistanceFromLow{window}" for window in (30, 90, 365)),
    "DrawdownFromATH",
    "RSI14",
    "MACDNormalized",
    "MACDSignalGap",
    "ReturnAcceleration7_30",
    "Trend50_200",
)
VOLATILITY_FEATURE_COLUMNS = (
    "IntradayRange",
    "CandleBody",
    "CloseLocation",
    "GapReturn",
    "TrueRangePct",
    "ATR14Pct",
    *(f"RealizedVol{window}" for window in (7, 14, 30, 90)),
    "DownsideVol30",
    "UpsideVol30",
    "ReturnSkew30",
)
VOLUME_DERIVED_FEATURE_COLUMNS = (
    "VolumeRatio7_30",
    "VolumeRatio30_90",
    "VolumeZ30",
    "VolumeZ90",
    "PriceVolumeCorrelation30",
    "SignedVolumeMomentum30",
    "UpDayVolumeShare30",
)
ONCHAIN_DERIVED_FEATURE_COLUMNS = (
    *(
        f"{metric}Z{window}"
        for metric in ("MVRV", "NVT90", "PuellMultiple")
        for window in (90, 365)
    ),
    *(f"{metric}Percentile365" for metric in ("MVRV", "NVT90", "PuellMultiple")),
    *(f"{metric}Acceleration7_30" for metric in ("MVRV", "NVT90", "PuellMultiple")),
)
REGIME_FEATURE_COLUMNS = (
    "VolatilityRatio7_30",
    "VolatilityRatio30_90",
    "HalvingCycleProgress",
    "HalvingPhaseSin",
    "HalvingPhaseCos",
)
INTERACTION_FEATURE_COLUMNS = (
    "MVRVZ365XReturn30D",
    "NVT90Z365XReturn30D",
    "PuellZ365XReturn30D",
    "VolumeZ30XReturn7D",
)
MODEL_MARKET_FEATURE_COLUMNS = (
    LOG_FEATURE_COLUMNS
    + CHANGE_FEATURE_COLUMNS
    + PRICE_FEATURE_COLUMNS
    + VOLATILITY_FEATURE_COLUMNS
    + VOLUME_DERIVED_FEATURE_COLUMNS
    + ONCHAIN_DERIVED_FEATURE_COLUMNS
    + REGIME_FEATURE_COLUMNS
    + INTERACTION_FEATURE_COLUMNS
)
FEATURE_GROUPS = {
    "requested_onchain_log_dynamics": LOG_FEATURE_COLUMNS + CHANGE_FEATURE_COLUMNS,
    "price_momentum_and_trend": PRICE_FEATURE_COLUMNS,
    "ohlc_and_volatility": VOLATILITY_FEATURE_COLUMNS,
    "trading_volume_dynamics": VOLUME_DERIVED_FEATURE_COLUMNS,
    "onchain_normalization": ONCHAIN_DERIVED_FEATURE_COLUMNS,
    "market_and_halving_regime": REGIME_FEATURE_COLUMNS,
    "cross_feature_interactions": INTERACTION_FEATURE_COLUMNS,
}

OHLC_COLUMNS = (
    "MarketOpenUSD",
    "MarketHighUSD",
    "MarketLowUSD",
    "MarketCloseUSD",
)
HALVING_DATES = pd.DatetimeIndex(
    ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"]
)
HALVING_CYCLE_DAYS = 1461.0


def _request_json(url: str, timeout: int = 90) -> dict[str, object]:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "btc-periodic-probability-model/1.0 (research use)",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object from {url}")
    return payload


def _daily_series_from_points(
    points: list[dict[str, object]], name: str, aggregation: str = "last"
) -> pd.Series:
    frame = pd.DataFrame(points)
    if frame.empty or not {"x", "y"}.issubset(frame.columns):
        raise RuntimeError(f"No usable observations were returned for {name}")
    frame["date"] = (
        pd.to_datetime(frame["x"], unit="s", utc=True, errors="coerce")
        .dt.normalize()
        .dt.tz_localize(None)
    )
    frame["value"] = pd.to_numeric(frame["y"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"])
    if aggregation == "mean":
        result = frame.groupby("date", sort=True)["value"].mean()
    elif aggregation == "last":
        result = frame.groupby("date", sort=True)["value"].last()
    else:
        raise ValueError("aggregation must be 'mean' or 'last'")
    result.name = name
    return result.astype(float)


def fetch_blockchain_chart(
    chart_name: str,
    output_name: str,
    start: str = DEFAULT_RAW_START,
    intraday: bool = False,
) -> pd.Series:
    """Fetch a Blockchain.com chart and reduce it to one UTC value per day."""

    params: dict[str, str] = {
        "start": start,
        "timespan": "all",
        "format": "json",
        "sampled": "false",
    }
    # Blockchain.com's MVRV page uses these additional query parameters. Its
    # unsampled values are intraday, so we reproduce the page's 1D-average
    # setting by taking the arithmetic mean for each UTC calendar day.
    if intraday:
        params.update(
            {
                "metadata": "false",
                "daysAverageString": "1d",
                "cors": "true",
            }
        )
    url = f"{BLOCKCHAIN_CHART_URL}/{chart_name}?{urlencode(params)}"
    payload = _request_json(url)
    values = payload.get("values", [])
    if not isinstance(values, list):
        raise RuntimeError(f"Unexpected values payload for chart {chart_name}")
    return _daily_series_from_points(
        values,
        output_name,
        aggregation="mean" if intraday else "last",
    )


def fetch_coinmetrics_features(start: str = DEFAULT_RAW_START) -> pd.DataFrame:
    """Fetch free daily issuance and reported BTC spot-volume metrics."""

    params = {
        "assets": "btc",
        "metrics": ",".join(COINMETRICS_METRICS.values()),
        "frequency": "1d",
        "start_time": start,
        "page_size": 10000,
        "paging_from": "start",
    }
    rows: list[dict[str, object]] = []
    url = f"{COINMETRICS_URL}?{urlencode(params)}"
    for _ in range(10):
        payload = _request_json(url)
        page = payload.get("data", [])
        if not isinstance(page, list):
            raise RuntimeError("Unexpected Coin Metrics data payload")
        rows.extend(page)
        next_url = payload.get("next_page_url")
        if not next_url:
            break
        url = str(next_url)
    else:
        raise RuntimeError("Coin Metrics pagination exceeded 10 pages")
    if not rows:
        raise RuntimeError("Coin Metrics returned no feature observations")

    frame = pd.DataFrame(rows)
    frame["date"] = (
        pd.to_datetime(frame["time"], utc=True, errors="coerce")
        .dt.normalize()
        .dt.tz_localize(None)
    )
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    result = pd.DataFrame(index=frame.index)
    for output_name, metric_name in COINMETRICS_METRICS.items():
        if metric_name not in frame:
            raise RuntimeError(f"Coin Metrics did not return {metric_name}")
        result[output_name] = pd.to_numeric(frame[metric_name], errors="coerce")
    return result


def fetch_yahoo_daily_candles(start: str = DEFAULT_RAW_START) -> pd.DataFrame:
    """Fetch daily BTC-USD OHLC candles used for causal volatility features."""

    start_timestamp = int(
        pd.Timestamp(start, tz="UTC").timestamp()
    )
    # Yahoo treats period2 as exclusive. Request two extra days so the latest
    # completed UTC candle is present despite timezone and publication delays.
    end_timestamp = int((datetime.now(timezone.utc) + timedelta(days=2)).timestamp())
    params = {
        "period1": start_timestamp,
        "period2": end_timestamp,
        "interval": "1d",
        "events": "history",
        "includeAdjustedClose": "true",
    }
    payload = _request_json(f"{YAHOO_CHART_URL}?{urlencode(params)}")
    chart = payload.get("chart", {})
    if not isinstance(chart, dict) or chart.get("error"):
        raise RuntimeError(f"Yahoo Finance candle error: {chart.get('error')}")
    results = chart.get("result", [])
    if not isinstance(results, list) or not results:
        raise RuntimeError("Yahoo Finance returned no BTC-USD candles")
    result = results[0]
    timestamps = result.get("timestamp", [])
    indicators = result.get("indicators", {})
    quotes = indicators.get("quote", []) if isinstance(indicators, dict) else []
    if not isinstance(timestamps, list) or not isinstance(quotes, list) or not quotes:
        raise RuntimeError("Yahoo Finance returned an unexpected candle payload")
    quote = quotes[0]
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s", utc=True, errors="coerce"),
            "MarketOpenUSD": quote.get("open", []),
            "MarketHighUSD": quote.get("high", []),
            "MarketLowUSD": quote.get("low", []),
            "MarketCloseUSD": quote.get("close", []),
        }
    )
    frame["date"] = frame["date"].dt.normalize().dt.tz_localize(None)
    frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for column in OHLC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[list(OHLC_COLUMNS)]


def fetch_raw_model_data(start: str = DEFAULT_RAW_START) -> pd.DataFrame:
    """Fetch all raw inputs, using parallel requests for independent charts."""

    jobs = {
        (chart_name, output_name, False): output_name
        for output_name, chart_name in BLOCKCHAIN_CHARTS.items()
    }
    jobs[("mvrv", "MVRV", True)] = "MVRV"
    series: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(
                fetch_blockchain_chart,
                chart_name,
                output_name,
                start,
                intraday,
            ): output_name
            for chart_name, output_name, intraday in jobs
        }
        futures[pool.submit(fetch_coinmetrics_features, start)] = "coinmetrics"
        futures[pool.submit(fetch_yahoo_daily_candles, start)] = "yahoo_candles"
        for future in as_completed(futures):
            name = futures[future]
            value = future.result()
            if isinstance(value, pd.DataFrame):
                for column in value:
                    series[column] = value[column]
            else:
                series[name] = value

    raw = pd.concat(series, axis=1).sort_index().asfreq("D")
    expected = (
        set(BLOCKCHAIN_CHARTS)
        | {"MVRV"}
        | set(COINMETRICS_METRICS)
        | set(OHLC_COLUMNS)
    )
    missing = sorted(expected.difference(raw.columns))
    if missing:
        raise RuntimeError("Missing downloaded columns: " + ", ".join(missing))
    # Repair only short source gaps from past observations. Longer gaps remain
    # missing and prevent a training row from being constructed. Time-based
    # interpolation is deliberately avoided because it can use a future value.
    non_ohlc_columns = [column for column in raw if column not in OHLC_COLUMNS]
    raw[non_ohlc_columns] = raw[non_ohlc_columns].ffill(limit=7)
    # A missing candle is represented by the previous close, matching the
    # standard no-trade candle convention. Limit this repair to short gaps.
    missing_candle = raw[list(OHLC_COLUMNS)].isna().any(axis=1)
    previous_close = raw["MarketCloseUSD"].ffill(limit=3)
    for column in OHLC_COLUMNS:
        raw.loc[missing_candle, column] = raw.loc[missing_candle, column].fillna(
            previous_close.loc[missing_candle]
        )
    return raw


def fourier_time_features(
    dates: pd.DatetimeIndex,
    periods: tuple[float, ...] = DEFAULT_FOURIER_PERIODS,
    harmonics: int = DEFAULT_FOURIER_HARMONICS,
) -> pd.DataFrame:
    """Create deterministic Fourier sin/cos terms from a fixed date origin."""

    if not periods or any(float(period) <= 0 for period in periods):
        raise ValueError("Fourier periods must be positive and non-empty")
    if harmonics < 1:
        raise ValueError("Fourier harmonics must be at least 1")
    dates = pd.DatetimeIndex(dates).tz_localize(None).normalize()
    day_number = (dates - FOURIER_ORIGIN).days.to_numpy(dtype=float)
    values: dict[str, np.ndarray] = {}
    for period in periods:
        period = float(period)
        period_name = str(period).replace(".", "p")
        for harmonic in range(1, harmonics + 1):
            angle = 2.0 * np.pi * harmonic * day_number / period
            prefix = f"FourierP{period_name}H{harmonic}"
            values[f"{prefix}Sin"] = np.sin(angle)
            values[f"{prefix}Cos"] = np.cos(angle)
    return pd.DataFrame(values, index=dates)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    standard_deviation = series.rolling(window, min_periods=window).std(ddof=0)
    return (series - mean) / standard_deviation.replace(0.0, np.nan)


def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).apply(
        lambda values: float(np.mean(values <= values[-1])), raw=True
    )


def build_causal_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Construct causal on-chain, trend, volatility, and regime features."""

    required = {
        "PriceUSD",
        "MarketCapUSD",
        "TransferVolumeUSD",
        "TransactionCount",
        "ActiveAddressCount",
        "IssuanceUSD",
        "BTCTradingVolumeUSD",
        "MVRV",
        *OHLC_COLUMNS,
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError("Raw data is missing columns: " + ", ".join(missing))
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise TypeError("Raw data must use a DatetimeIndex")

    clean = raw.sort_index().copy()
    for column in required:
        clean[column] = pd.to_numeric(clean[column], errors="coerce").where(
            lambda values: values > 0
        )

    transaction_30 = clean["TransactionCount"].rolling(30, min_periods=30).mean()
    transaction_365 = clean["TransactionCount"].rolling(
        365, min_periods=365
    ).mean()
    address_30 = clean["ActiveAddressCount"].rolling(30, min_periods=30).mean()
    address_365 = clean["ActiveAddressCount"].rolling(365, min_periods=365).mean()
    transfer_90 = clean["TransferVolumeUSD"].rolling(90, min_periods=90).mean()
    issuance_365 = clean["IssuanceUSD"].rolling(365, min_periods=365).mean()

    features = pd.DataFrame(index=clean.index)
    features["PriceUSD"] = clean["PriceUSD"]
    features["TxCountMomentum"] = transaction_30 / transaction_365
    features["ActiveAddressMomentum"] = address_30 / address_365
    features["NVT90"] = clean["MarketCapUSD"] / transfer_90
    features["MVRV"] = clean["MVRV"]
    features["PuellMultiple"] = clean["IssuanceUSD"] / issuance_365
    features["BTCTradingVolumeUSD"] = clean["BTCTradingVolumeUSD"]
    features = features.replace([np.inf, -np.inf], np.nan)
    for raw_column, log_column in zip(RAW_FEATURE_COLUMNS, LOG_FEATURE_COLUMNS):
        features[log_column] = np.log(features[raw_column].where(features[raw_column] > 0))
    # Local extrema are short-horizon targets. Causal changes let the model
    # distinguish a high level that is still rising from one that has begun to
    # reverse, without introducing price itself or any future information.
    for column in LOG_FEATURE_COLUMNS:
        for lag in FEATURE_CHANGE_LAGS:
            features[f"{column}Change{lag}D"] = features[column].diff(lag)

    # Direct price-state features capture overextension, momentum exhaustion,
    # and trend regimes. Every rolling/EMA value includes only dates <= t.
    log_price = np.log(clean["PriceUSD"])
    returns = log_price.diff()
    for lag in (1, 3, 7, 14, 30, 60, 90):
        features[f"LogReturn{lag}D"] = log_price.diff(lag)
    exponential_averages = {
        window: clean["PriceUSD"].ewm(span=window, adjust=False).mean()
        for window in (12, 20, 26, 50, 200)
    }
    simple_averages = {
        window: clean["PriceUSD"].rolling(window, min_periods=window).mean()
        for window in (20, 50, 200)
    }
    for window in (20, 50, 200):
        features[f"PriceVsEMA{window}"] = (
            clean["PriceUSD"] / exponential_averages[window] - 1.0
        )
        features[f"PriceVsSMA{window}"] = (
            clean["PriceUSD"] / simple_averages[window] - 1.0
        )
    for window in (30, 90, 365):
        rolling_high = clean["PriceUSD"].rolling(window, min_periods=window).max()
        rolling_low = clean["PriceUSD"].rolling(window, min_periods=window).min()
        features[f"DistanceFromHigh{window}"] = clean["PriceUSD"] / rolling_high - 1.0
        features[f"DistanceFromLow{window}"] = clean["PriceUSD"] / rolling_low - 1.0
    features["DrawdownFromATH"] = (
        clean["PriceUSD"] / clean["PriceUSD"].expanding(min_periods=1).max() - 1.0
    )
    gains = returns.clip(lower=0.0)
    losses = -returns.clip(upper=0.0)
    average_gain = gains.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    average_loss = losses.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 1.0 - 1.0 / (1.0 + relative_strength)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain > 0.0), 1.0)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain == 0.0), 0.5)
    features["RSI14"] = rsi
    macd = exponential_averages[12] - exponential_averages[26]
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    features["MACDNormalized"] = macd / clean["PriceUSD"]
    features["MACDSignalGap"] = (macd - macd_signal) / clean["PriceUSD"]
    features["ReturnAcceleration7_30"] = (
        features["LogReturn7D"] / 7.0 - features["LogReturn30D"] / 30.0
    )
    features["Trend50_200"] = simple_averages[50] / simple_averages[200] - 1.0

    # Candle geometry and realized volatility distinguish orderly trends from
    # high-volatility rejection/reversal days.
    open_price = clean["MarketOpenUSD"]
    high_price = clean["MarketHighUSD"]
    low_price = clean["MarketLowUSD"]
    close_price = clean["MarketCloseUSD"]
    previous_close = close_price.shift(1)
    candle_range = (high_price - low_price).clip(lower=0.0)
    features["IntradayRange"] = candle_range / close_price
    features["CandleBody"] = (close_price - open_price) / open_price
    features["CloseLocation"] = (
        (close_price - low_price) / candle_range.replace(0.0, np.nan) - 0.5
    ).fillna(0.0)
    features["GapReturn"] = open_price / previous_close - 1.0
    true_range = pd.concat(
        [
            candle_range,
            (high_price - previous_close).abs(),
            (low_price - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    features["TrueRangePct"] = true_range / previous_close
    features["ATR14Pct"] = (
        true_range.rolling(14, min_periods=14).mean() / close_price
    )
    for window in (7, 14, 30, 90):
        features[f"RealizedVol{window}"] = (
            returns.rolling(window, min_periods=window).std(ddof=0) * np.sqrt(365.0)
        )
    features["DownsideVol30"] = (
        returns.clip(upper=0.0).pow(2).rolling(30, min_periods=30).mean().pow(0.5)
        * np.sqrt(365.0)
    )
    features["UpsideVol30"] = (
        returns.clip(lower=0.0).pow(2).rolling(30, min_periods=30).mean().pow(0.5)
        * np.sqrt(365.0)
    )
    features["ReturnSkew30"] = returns.rolling(30, min_periods=30).skew()

    # Volume surprise and signed flow describe participation behind a move.
    volume = clean["BTCTradingVolumeUSD"]
    log_volume_change = np.log(volume).diff()
    volume_mean = {
        window: volume.rolling(window, min_periods=window).mean()
        for window in (7, 30, 90)
    }
    features["VolumeRatio7_30"] = volume_mean[7] / volume_mean[30] - 1.0
    features["VolumeRatio30_90"] = volume_mean[30] / volume_mean[90] - 1.0
    features["VolumeZ30"] = _rolling_zscore(np.log(volume), 30)
    features["VolumeZ90"] = _rolling_zscore(np.log(volume), 90)
    features["PriceVolumeCorrelation30"] = returns.rolling(
        30, min_periods=30
    ).corr(log_volume_change)
    signed_volume = np.sign(returns).fillna(0.0) * volume
    rolling_volume_30 = volume.rolling(30, min_periods=30).sum()
    features["SignedVolumeMomentum30"] = (
        signed_volume.rolling(30, min_periods=30).sum() / rolling_volume_30
    )
    features["UpDayVolumeShare30"] = (
        volume.where(returns > 0.0, 0.0).rolling(30, min_periods=30).sum()
        / rolling_volume_30
    )

    # Normalize valuation metrics within their own histories, which is more
    # stable across BTC's large changes in price, activity, and issuance.
    normalized_metrics = {
        "MVRV": features["MVRV"],
        "NVT90": features["NVT90"],
        "PuellMultiple": features["PuellMultiple"],
    }
    log_metric_names = {
        "MVRV": "LogMVRV",
        "NVT90": "LogNVT90",
        "PuellMultiple": "LogPuellMultiple",
    }
    for metric, values in normalized_metrics.items():
        for window in (90, 365):
            features[f"{metric}Z{window}"] = _rolling_zscore(values, window)
        features[f"{metric}Percentile365"] = _rolling_percentile(values, 365)
        log_column = log_metric_names[metric]
        features[f"{metric}Acceleration7_30"] = (
            features[f"{log_column}Change7D"] / 7.0
            - features[f"{log_column}Change30D"] / 30.0
        )

    features["VolatilityRatio7_30"] = (
        features["RealizedVol7"] / features["RealizedVol30"] - 1.0
    )
    features["VolatilityRatio30_90"] = (
        features["RealizedVol30"] / features["RealizedVol90"] - 1.0
    )
    dates = clean.index.values.astype("datetime64[D]")
    halving_values = HALVING_DATES.values.astype("datetime64[D]")
    halving_indices = np.searchsorted(halving_values, dates, side="right") - 1
    if np.any(halving_indices < 0):
        raise ValueError("Raw dates precede the first configured BTC halving")
    days_since_halving = (
        dates - halving_values[halving_indices]
    ).astype("timedelta64[D]").astype(float)
    halving_progress = days_since_halving / HALVING_CYCLE_DAYS
    halving_angle = 2.0 * np.pi * halving_progress
    features["HalvingCycleProgress"] = halving_progress
    features["HalvingPhaseSin"] = np.sin(halving_angle)
    features["HalvingPhaseCos"] = np.cos(halving_angle)

    features["MVRVZ365XReturn30D"] = (
        features["MVRVZ365"] * features["LogReturn30D"]
    )
    features["NVT90Z365XReturn30D"] = (
        features["NVT90Z365"] * features["LogReturn30D"]
    )
    features["PuellZ365XReturn30D"] = (
        features["PuellMultipleZ365"] * features["LogReturn30D"]
    )
    features["VolumeZ30XReturn7D"] = (
        features["VolumeZ30"] * features["LogReturn7D"]
    )
    features = features.replace([np.inf, -np.inf], np.nan)
    return features


def read_local_annotations(path: Path) -> pd.DataFrame:
    """Read the daily none/top/bottom annotation file."""

    frame = pd.read_csv(path)
    required = {"date", "label", "label_confirmed"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError("Annotation file is missing: " + ", ".join(missing))
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Annotation file contains invalid dates")
    frame["date"] = frame["date"].dt.tz_convert(None).dt.normalize()
    frame["label"] = frame["label"].astype("string").str.lower().str.strip()
    allowed = {"none", "top", "bottom", "unconfirmed"}
    invalid = sorted(set(frame["label"].dropna()) - allowed)
    if invalid:
        raise ValueError(f"Invalid annotation labels: {invalid}")
    frame["label_confirmed"] = (
        frame["label_confirmed"].astype(str).str.lower().isin({"1", "true", "yes"})
    )
    if frame["date"].duplicated().any():
        raise ValueError("Annotation file contains duplicate dates")
    return frame.set_index("date").sort_index()[["label", "label_confirmed"]]


def prepare_training_table(
    raw: pd.DataFrame,
    annotations: pd.DataFrame,
    periods: tuple[float, ...] = DEFAULT_FOURIER_PERIODS,
    harmonics: int = DEFAULT_FOURIER_HARMONICS,
) -> pd.DataFrame:
    """Join causal features, Fourier date terms, and retrospective labels."""

    features = build_causal_features(raw)
    fourier = fourier_time_features(features.index, periods, harmonics)
    table = pd.concat([features, fourier], axis=1).join(annotations, how="left")
    first_annotation = annotations.index.min()
    # The annotation file defines the completed daily range. Do not score an
    # in-progress source candle beyond its last date.
    table = table.loc[first_annotation : annotations.index.max()]
    required_features = list(MODEL_MARKET_FEATURE_COLUMNS) + list(fourier.columns)
    table = table.loc[table[required_features].notna().all(axis=1)].copy()
    table["label_confirmed"] = table["label_confirmed"].eq(True)
    table.loc[~table["label_confirmed"], "label"] = "unconfirmed"
    table.index.name = "date"
    return table


def parse_periods(value: str) -> tuple[float, ...]:
    try:
        periods = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Fourier periods must be comma-separated numbers"
        ) from exc
    if not periods or any(period <= 0 for period in periods):
        raise argparse.ArgumentTypeError("Fourier periods must be positive")
    return periods


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect causal BTC features and join daily extrema labels"
    )
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-start", default=DEFAULT_RAW_START)
    parser.add_argument(
        "--fourier-periods", type=parse_periods, default=DEFAULT_FOURIER_PERIODS
    )
    parser.add_argument(
        "--fourier-harmonics", type=int, default=DEFAULT_FOURIER_HARMONICS
    )
    args = parser.parse_args()

    annotations = read_local_annotations(args.annotations)
    raw = fetch_raw_model_data(args.raw_start)
    table = prepare_training_table(
        raw,
        annotations,
        periods=args.fourier_periods,
        harmonics=args.fourier_harmonics,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, date_format="%Y-%m-%d", float_format="%.10g")
    counts = table.loc[table["label_confirmed"], "label"].value_counts()
    print(f"Wrote {len(table):,} feature rows to {args.output}")
    print(
        "Confirmed labels: "
        + ", ".join(f"{label}={int(counts.get(label, 0))}" for label in ("none", "top", "bottom"))
    )


if __name__ == "__main__":
    main()
