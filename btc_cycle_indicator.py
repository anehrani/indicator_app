"""
Bitcoin cycle top/bottom indicator based on on-chain and market data.

This is a research tool, not a trading recommendation.  The indicator does
not attempt to call an exact market top or bottom.  It identifies persistent
periods in which several historically unusual conditions agree.

Default data source: Blockchain.com Charts API (public JSON endpoints).
An optional Coin Metrics loader is retained for users who have access to it.

Install:
    python -m pip install requests pandas numpy matplotlib

Run:
    python btc_cycle_indicator.py
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration

ASSET = "btc"
BLOCKCHAIN_CHART_API = "https://api.blockchain.info/charts"
COMMUNITY_API_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
AUTHENTICATED_API_URL = "https://api.coinmetrics.io/v4/timeseries/asset-metrics"
# Backward-compatible alias for callers that imported API_URL.
API_URL = COMMUNITY_API_URL

# The score is a robust rolling z-score.  These thresholds are deliberately
# configuration values: they must be validated with walk-forward testing.
TOP_ZONE = 2.0
BOTTOM_ZONE = -1.0
NORMALIZATION_WINDOW = 1095  # approximately three years of daily data
SMOOTHING_DAYS = 7
CONFIRMATION_DAYS = 3

# Approximate one-way fee plus slippage.  Set to zero only for diagnostics.
TRADING_COST = 0.001  # 10 basis points per position change

REQUIRED_COLUMNS = {
    "PriceUSD",
    "CapMrktCurUSD",
    "TxTfrValAdjUSD",
    "TxCnt",
    "AdrActCnt",
    "IssTotUSD",
}
OPTIONAL_COLUMNS = {"CapRealUSD"}


@dataclass(frozen=True)
class IndicatorConfig:
    """Parameters that affect signal construction and backtesting."""

    top_zone: float = 1.0
    bottom_zone: float = BOTTOM_ZONE
    normalization_window: int = NORMALIZATION_WINDOW
    smoothing_days: int = SMOOTHING_DAYS
    confirmation_days: int = CONFIRMATION_DAYS
    trading_cost: float = TRADING_COST
    signal_mode: str = "evidence"
    extreme_component_z: float = 0.75
    min_extreme_components: int = 2
    use_price_filter: bool = True
    price_high_window: int = 730
    top_price_high_ratio: float = 0.85
    bottom_price_high_ratio: float = 0.80
    alternating_signals: bool = True
    # By default both sides use every available component.  These optional
    # subsets allow a research comparison of top-specific and bottom-specific
    # factor sets without silently changing the baseline model.
    top_factors: tuple[str, ...] | None = None
    bottom_factors: tuple[str, ...] | None = None
    # Optional causal turning-point confirmation.  It waits for a pullback
    # after overheated evidence (or a bounce after depressed evidence), which
    # improves timing at the cost of potentially missing fast reversals.
    turning_point_confirmation: bool = False
    turning_point_window_days: int = 14
    top_reversal_return: float = 0.02
    bottom_reversal_return: float = 0.02
    score_reversal_days: int = 7
    # Portfolio controls are separate from signal construction.  The default
    # preserves the original binary strategy; optional trend re-entry can
    # restore exposure after a bear trend has actually recovered.
    initial_position: float = 0.0
    top_position: float = 0.0
    bottom_position: float = 1.0
    trend_reentry: bool = False
    reentry_sma_days: int = 200
    reentry_confirmation_days: int = 7
    include_tx_size_factor: bool = False
    include_large_tx_factor: bool = False


@dataclass(frozen=True)
class LearnedParameters:
    """Values selected by historical calibration, not manually chosen rules."""

    top_zone: float
    bottom_zone: float
    normalization_window: int
    smoothing_days: int
    confirmation_days: int
    include_tx_size_factor: bool
    include_large_tx_factor: bool


@dataclass(frozen=True)
class InputParameters:
    """Indicator design inputs and fixed signal rules."""

    signal_mode: str
    extreme_component_z: float
    min_extreme_components: int
    use_price_filter: bool
    price_high_window: int
    top_price_high_ratio: float
    bottom_price_high_ratio: float
    alternating_signals: bool
    top_factors: tuple[str, ...] | None
    bottom_factors: tuple[str, ...] | None
    turning_point_confirmation: bool
    turning_point_window_days: int
    top_reversal_return: float
    bottom_reversal_return: float
    score_reversal_days: int


@dataclass(frozen=True)
class PortfolioParameters:
    """Backtest-only execution and exposure inputs."""

    trading_cost: float
    initial_position: float
    top_position: float
    bottom_position: float
    trend_reentry: bool
    reentry_sma_days: int
    reentry_confirmation_days: int


_CONFIG_SECTIONS = {
    "learned_parameters": LearnedParameters,
    "input_parameters": InputParameters,
    "portfolio_parameters": PortfolioParameters,
}


def split_indicator_config(config: IndicatorConfig) -> dict[str, dict[str, object]]:
    """Return an explicit learned/input/portfolio configuration structure."""

    values = asdict(config)
    return {
        section: {
            field: values[field]
            for field in section_type.__dataclass_fields__
        }
        for section, section_type in _CONFIG_SECTIONS.items()
    }


def indicator_config_to_payload(config: IndicatorConfig) -> dict[str, object]:
    """Serialize a config with a versioned, separated schema."""

    return {"schema_version": 2, **split_indicator_config(config)}


def indicator_config_from_payload(payload: dict[str, object]) -> IndicatorConfig:
    """Load both the new separated schema and older flat JSON configs."""

    # Older calibration files wrapped the flat config under this key.
    source = payload.get("indicator_config", payload)
    if not isinstance(source, dict):
        raise ValueError("indicator configuration must be a JSON object")

    if any(section in source for section in _CONFIG_SECTIONS):
        values: dict[str, object] = {}
        for section, section_type in _CONFIG_SECTIONS.items():
            section_values = source.get(section, {})
            if not isinstance(section_values, dict):
                raise ValueError(f"{section} must be a JSON object")
            values.update(
                {
                    field: section_values[field]
                    for field in section_type.__dataclass_fields__
                    if field in section_values
                }
            )
    else:
        values = dict(source)

    for key in ("top_factors", "bottom_factors"):
        if isinstance(values.get(key), list):
            values[key] = tuple(values[key])
    allowed = set(IndicatorConfig.__dataclass_fields__)
    return IndicatorConfig(
        **{key: value for key, value in values.items() if key in allowed}
    )


# ---------------------------------------------------------------------------
# Data acquisition and cleaning

def fetch_coinmetrics_data(asset: str = ASSET) -> pd.DataFrame:
    """Fetch daily CoinMetrics metrics for callers with API access."""

    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "Downloading data requires Requests. Install it with "
            "'python -m pip install requests'."
        ) from exc

    api_key = os.getenv("COINMETRICS_API_KEY", "").strip()
    endpoint = AUTHENTICATED_API_URL if api_key else COMMUNITY_API_URL
    metrics = ",".join(
        [
            "PriceUSD",
            "CapMrktCurUSD",
            "CapRealUSD",
            "TxTfrValAdjUSD",
            "TxCnt",
            "AdrActCnt",
            "IssTotUSD",
        ]
    )
    params = {
        "assets": asset,
        "metrics": metrics,
        "frequency": "1d",
        "page_size": 10000,
        # If a metric is unavailable to a credential, ask CoinMetrics to
        # return the other metrics so the validation error can name exactly
        # what is missing.  A complete indicator still requires every metric.
        "ignore_forbidden_errors": "true",
    }
    rows: list[dict] = []
    request_url = endpoint
    request_params: dict[str, str | int] | None = params
    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "btc-cycle-indicator/1.0 (research use)",
            }
        )
        if api_key:
            # Keep the secret out of query strings and pagination URLs.
            session.headers["Authorization"] = f"Bearer {api_key}"
        for _ in range(50):
            response = session.get(request_url, params=request_params, timeout=30)
            if response.status_code in {401, 403}:
                detail = response.text.strip().replace("\n", " ")[:500]
                if api_key:
                    guidance = (
                        "The supplied COINMETRICS_API_KEY was rejected or does "
                        "not include one of the requested metrics."
                    )
                else:
                    guidance = (
                        "The Community endpoint normally supports keyless data, "
                        "but this request is not available anonymously in the "
                        "current entitlement. Set COINMETRICS_API_KEY to a valid "
                        "Coin Metrics API key and rerun, or remove any restricted "
                        "metric from the request."
                    )
                raise RuntimeError(
                    f"CoinMetrics returned HTTP {response.status_code}. "
                    f"{guidance} Response: {detail or 'no response body'}"
                )
            response.raise_for_status()
            payload = response.json()
            rows.extend(payload.get("data", []))

            # CoinMetrics recommends following next_page_url rather than
            # constructing a URL from next_page_token ourselves.
            next_url = payload.get("next_page_url")
            if next_url:
                request_url = next_url
                request_params = None
                continue

            token = payload.get("next_page_token")
            if not token:
                break
            params["next_page_token"] = token
            request_url = endpoint
            request_params = params
        else:
            raise RuntimeError("CoinMetrics pagination exceeded 50 pages")

    if not rows:
        raise RuntimeError("CoinMetrics returned no data")

    frame = pd.DataFrame(rows)
    if "time" not in frame.columns:
        raise ValueError("CoinMetrics response does not contain a time column")

    # utc=True handles both timezone-aware and timezone-naive API responses.
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["time"])
    frame["time"] = frame["time"].dt.tz_convert(None)
    frame = frame.set_index("time").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    # Keep rolling windows in calendar days.  Missing observations remain NaN
    # and are never silently forward-filled into a fabricated signal.
    frame = frame.asfreq("D")

    for column in frame.columns:
        if column != "asset":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame.drop(columns=["asset"], errors="ignore")


FREE_CHARTS = {
    # Blockchain.com chart names and the canonical column names expected by
    # build_indicators().  These charts are public JSON endpoints; no API key
    # is sent or required. The MVRV chart is visible in Blockchain.com's web
    # explorer, but it is not exposed by the documented Charts JSON API, so it
    # is intentionally not requested here.
    "PriceUSD": "market-price",
    "CapMrktCurUSD": "market-cap",
    "TxTfrValAdjUSD": "estimated-transaction-volume-usd",
    "TxCnt": "n-transactions",  # confirmed transactions per day
    # Compatibility name: this is "unique addresses used", not the exact
    # CoinMetrics active-address definition.
    "AdrActCnt": "n-unique-addresses",
    # Compatibility name: this is miner revenue (subsidy plus fees), not
    # issuance-only revenue.
    "IssTotUSD": "miners-revenue",
}


def _fetch_blockchain_chart(
    chart_name: str, session: object, timespan: str = "all"
) -> pd.Series:
    """Fetch one Blockchain.com chart as a daily numeric Series."""

    # ``requests`` is imported lazily so indicator calculations on local data
    # do not require the network client to be importable.
    response = session.get(
        f"{BLOCKCHAIN_CHART_API}/{chart_name}",
        params={
            "timespan": timespan,
            "format": "json",
            "sampled": "false",
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    values = payload.get("values", [])
    if not values:
        raise RuntimeError(f"Blockchain.com returned no values for '{chart_name}'")

    points = pd.DataFrame(values)
    if not {"x", "y"}.issubset(points.columns):
        raise ValueError(
            f"Unexpected response for '{chart_name}'; expected x/y values"
        )
    # Chart timestamps can differ slightly across series.  Normalize to the
    # UTC calendar day before joining, otherwise ``asfreq('D')`` can create a
    # mostly-NaN frame even though every chart has daily observations.
    dates = (
        pd.to_datetime(points["x"], unit="s", utc=True)
        .dt.normalize()
        .dt.tz_localize(None)
    )
    series = pd.Series(
        pd.to_numeric(points["y"], errors="coerce").to_numpy(),
        index=dates,
        name=chart_name,
    )
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def fetch_blockchain_data(timespan: str = "all") -> pd.DataFrame:
    """Fetch the free Blockchain.com chart series used by this indicator.

    The documented free JSON endpoints do not expose raw realized
    capitalization or the web explorer's MVRV chart. The resulting composite
    therefore uses four available factors and reports its component count.
    """

    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "Downloading free Blockchain.com data requires Requests. Install "
            "it with 'python3 -m pip install requests'."
        ) from exc

    with requests.Session() as session:
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "btc-cycle-indicator/1.0 (research use)",
            }
        )
        series = {
            column: _fetch_blockchain_chart(chart, session, timespan=timespan)
            for column, chart in FREE_CHARTS.items()
        }

    frame = pd.concat(series, axis=1).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")].asfreq("D")
    # Repair only short internal outages. Longer outages remain NaN and are
    # excluded by the rolling calculations rather than being fabricated.
    frame = frame.interpolate(method="time", limit=7, limit_area="inside")
    return frame


# The backtester imports this name.  It now selects the genuinely free data
# path; CoinMetrics remains available explicitly as fetch_coinmetrics_data().
fetch_onchain_data = fetch_blockchain_data


def validate_input(frame: pd.DataFrame) -> None:
    """Raise a useful error when required metrics are missing."""

    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required metrics: {', '.join(missing)}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Input data must have a DatetimeIndex")


# ---------------------------------------------------------------------------
# Indicator construction

def robust_rolling_z(series: pd.Series, window: int) -> pd.Series:
    """Return a rolling median/MAD z-score, less sensitive to outliers.

    The 1.4826 factor makes MAD comparable to standard deviation under a
    normal distribution. Values with a zero MAD are undefined rather than
    being assigned an arbitrary extreme score. Up to 10% missing observations
    in a window are tolerated; the current observation itself must still be
    present, so long data outages cannot create a signal.
    """

    if window < 2:
        raise ValueError("normalization window must be at least 2")

    min_periods = max(30, int(window * 0.90))
    rolling = series.rolling(window, min_periods=min_periods)
    median = rolling.median()
    # Compute MAD around the median of the same rolling window.  Computing a
    # second rolling median of pointwise deviations would introduce an
    # unintended extra warm-up period and would not be the true rolling MAD.
    mad = rolling.apply(
        lambda values: float(
            np.nanmedian(np.abs(values - np.nanmedian(values)))
        ),
        raw=True,
    )
    scale = 1.4826 * mad
    return ((series - median) / scale.replace(0, np.nan)).clip(-8, 8)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide while converting zero and non-finite denominators to NaN."""

    denominator = denominator.where(denominator > 0)
    result = numerator / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def build_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Build valuation, miner, and network-activity features."""

    validate_input(frame)
    out = frame.copy().sort_index()

    market_cap = out["CapMrktCurUSD"].where(out["CapMrktCurUSD"] > 0)

    # CoinMetrics input can provide raw realized capitalization. The free
    # Blockchain.com input instead provides a direct MVRV series, which is
    # retained as-is and normalized later by build_composite().
    if "CapRealUSD" in out.columns:
        realized_cap = out["CapRealUSD"].where(out["CapRealUSD"] > 0)
        # The expanding standard deviation uses only information available by
        # each date, avoiding a full-sample future-data calculation.
        out["MVRV"] = _safe_ratio(market_cap, realized_cap)
        market_cap_std = market_cap.expanding(min_periods=365).std()
        out["MVRV_Z"] = (market_cap - realized_cap) / market_cap_std.replace(
            0, np.nan
        )
    elif "MVRV" not in out.columns:
        out["MVRV"] = np.nan
        out["MVRV_Z"] = np.nan
    else:
        out["MVRV"] = out["MVRV"].where(out["MVRV"] > 0)
        out["MVRV_Z"] = np.nan

    transfer_ma = out["TxTfrValAdjUSD"].where(out["TxTfrValAdjUSD"] > 0).rolling(
        90, min_periods=60
    ).mean()
    out["NVTS"] = _safe_ratio(market_cap, transfer_ma)

    issuance = out["IssTotUSD"].where(out["IssTotUSD"] > 0)
    issuance_ma = issuance.rolling(365, min_periods=240).mean()
    out["Puell"] = _safe_ratio(issuance, issuance_ma)

    active_30 = out["AdrActCnt"].where(out["AdrActCnt"] > 0).rolling(
        30, min_periods=30
    ).mean()
    active_365 = out["AdrActCnt"].where(out["AdrActCnt"] > 0).rolling(
        365, min_periods=365
    ).mean()
    out["AddrMom"] = _safe_ratio(active_30, active_365)

    tx_30 = out["TxCnt"].where(out["TxCnt"] > 0).rolling(30, min_periods=30).mean()
    tx_365 = out["TxCnt"].where(out["TxCnt"] > 0).rolling(365, min_periods=365).mean()
    out["TxMom"] = _safe_ratio(tx_30, tx_365)

    # Aggregate data cannot identify the tail of the transaction-size
    # distribution, but it can provide the causal average transfer size.
    # Calibration code can optionally include this factor.  If a caller adds
    # labelled large-transfer volume, ``LargeTxShare`` is derived below and
    # can be enabled separately.
    tx_volume = out["TxTfrValAdjUSD"].where(out["TxTfrValAdjUSD"] > 0)
    tx_count = out["TxCnt"].where(out["TxCnt"] > 0)
    out["TxSizeUSD"] = _safe_ratio(tx_volume, tx_count)
    tx_size_30 = out["TxSizeUSD"].rolling(30, min_periods=30).mean()
    tx_size_365 = out["TxSizeUSD"].rolling(365, min_periods=365).mean()
    out["TxSizeMom"] = _safe_ratio(tx_size_30, tx_size_365)

    if {"TxLargeVolumeUSD", "TxTfrValAdjUSD"}.issubset(out.columns):
        large_volume = out["TxLargeVolumeUSD"].where(
            out["TxLargeVolumeUSD"] >= 0
        )
        out["LargeTxShare"] = _safe_ratio(large_volume, tx_volume).clip(0, 1)

    return out


def build_composite(
    frame: pd.DataFrame, config: IndicatorConfig | None = None
) -> pd.DataFrame:
    """Create a strict, robust, smoothed score and confirmed zones.

    Every available component must be present on a score date.  This prevents
    the series from receiving a different implicit weighting because pandas'
    default mean skips missing values.  The free Blockchain.com variant uses
    four activity/valuation proxies; an optional MVRV or realized-cap factor
    is included only when the input actually provides it.
    """

    config = config or IndicatorConfig()
    out = frame.copy().sort_index()

    # Build the component set from available columns.  This lets callers run
    # an honest leave-one-factor-out diagnostic by setting one derived column
    # to NaN, while still keeping every remaining factor equally weighted.
    factor_columns = {
        "nvts": "NVTS",
        "puell": "Puell",
        "addr": "AddrMom",
        "tx": "TxMom",
    }
    if config.include_tx_size_factor:
        factor_columns["txsize"] = "TxSizeMom"
    if config.include_large_tx_factor:
        factor_columns["large_tx"] = "LargeTxShare"
        if "LargeTxShare" not in out.columns or not out["LargeTxShare"].notna().any():
            raise ValueError(
                "include_large_tx_factor requires TxLargeVolumeUSD in the input"
            )
    components = {
        name: robust_rolling_z(out[column], config.normalization_window)
        for name, column in factor_columns.items()
        if column in out.columns and out[column].notna().any()
    }
    if "MVRV_Z" in out.columns and out["MVRV_Z"].notna().any():
        components["mvrv"] = robust_rolling_z(
            out["MVRV_Z"], config.normalization_window
        )
    elif "MVRV" in out.columns and out["MVRV"].notna().any():
        components["mvrv"] = robust_rolling_z(
            out["MVRV"], config.normalization_window
        )
    if not components:
        raise ValueError("No usable on-chain components are available")
    component_z = pd.DataFrame(components, index=out.index)

    def resolve_factors(
        requested: tuple[str, ...] | None, side: str
    ) -> list[str]:
        selected = list(component_z.columns) if requested is None else list(requested)
        if not selected:
            raise ValueError(f"{side}_factors cannot be empty")
        unknown = sorted(set(selected).difference(component_z.columns))
        if unknown:
            available = ", ".join(component_z.columns)
            raise ValueError(
                f"Unknown {side}_factors: {', '.join(unknown)}. "
                f"Available factors: {available}"
            )
        if len(set(selected)) != len(selected):
            raise ValueError(f"{side}_factors cannot contain duplicates")
        return selected

    top_factors = resolve_factors(config.top_factors, "top")
    bottom_factors = resolve_factors(config.bottom_factors, "bottom")
    if config.min_extreme_components > len(top_factors):
        raise ValueError(
            "min_extreme_components exceeds the number of selected top factors"
        )
    if config.min_extreme_components > len(bottom_factors):
        raise ValueError(
            "min_extreme_components exceeds the number of selected bottom factors"
        )
    top_components = component_z[top_factors]
    bottom_components = component_z[bottom_factors]

    # skipna=False is intentional: every score has the same factor definition
    # throughout the usable sample.  The definition can deliberately change
    # only when a caller explicitly removes a factor for ablation testing.
    out["CycleScore"] = component_z.mean(axis=1, skipna=False)
    out["ComponentCount"] = component_z.notna().sum(axis=1)
    out["CycleScore_S"] = out["CycleScore"].rolling(
        config.smoothing_days, min_periods=config.smoothing_days
    ).mean()
    out["TopFactorCount"] = top_components.notna().sum(axis=1)
    out["BottomFactorCount"] = bottom_components.notna().sum(axis=1)

    # Causal price-regime context.  A top signal should be near a recent
    # multi-year high; a bottom signal should be materially below that high.
    # This suppresses repeated valuation/volume signals during a long bear or
    # recovery market without using any future prices.
    price = out["PriceUSD"].where(out["PriceUSD"] > 0)
    high_window = max(30, config.price_high_window)
    rolling_high = price.rolling(
        high_window, min_periods=max(30, high_window // 2)
    ).max()
    out["PriceFromHigh"] = _safe_ratio(price, rolling_high)

    top_evidence = top_components.clip(lower=0).mean(axis=1, skipna=False)
    bottom_evidence = (-bottom_components.clip(upper=0)).mean(
        axis=1, skipna=False
    )
    out["TopScore"] = top_evidence
    out["BottomScore"] = bottom_evidence
    out["TopScore_S"] = top_evidence.rolling(
        config.smoothing_days, min_periods=config.smoothing_days
    ).mean()
    out["BottomScore_S"] = bottom_evidence.rolling(
        config.smoothing_days, min_periods=config.smoothing_days
    ).mean()
    out["TopBreadth"] = (top_components >= config.extreme_component_z).sum(axis=1)
    out["BottomBreadth"] = (
        bottom_components <= -config.extreme_component_z
    ).sum(axis=1)

    reversal_window = max(7, config.turning_point_window_days)
    out["PriceReturnTurn"] = price.pct_change(reversal_window)

    apply_signal_rules(out, config)
    return out


def apply_signal_rules(frame: pd.DataFrame, config: IndicatorConfig) -> pd.DataFrame:
    """Apply legacy or evidence-based causal signal rules in place.

    ``legacy`` reproduces the original signed composite threshold.  The
    default ``evidence`` mode requires at least two independently extreme
    components, separates top and bottom evidence, and applies the causal
    price-regime filter.
    """

    if config.signal_mode not in {"legacy", "evidence"}:
        raise ValueError("signal_mode must be 'legacy' or 'evidence'")
    if config.min_extreme_components < 1:
        raise ValueError("min_extreme_components must be positive")
    if config.turning_point_window_days < 1:
        raise ValueError("turning_point_window_days must be positive")
    if config.score_reversal_days < 1:
        raise ValueError("score_reversal_days must be positive")
    if config.top_reversal_return < 0 or config.bottom_reversal_return < 0:
        raise ValueError("reversal returns must be non-negative")

    if config.signal_mode == "legacy":
        top_raw = frame["CycleScore_S"] >= config.top_zone
        bottom_raw = frame["CycleScore_S"] <= config.bottom_zone
    else:
        top_raw = (
            (frame["TopScore_S"] >= config.top_zone)
            & (frame["TopBreadth"] >= config.min_extreme_components)
        )
        bottom_raw = (
            (frame["BottomScore_S"] >= abs(config.bottom_zone))
            & (frame["BottomBreadth"] >= config.min_extreme_components)
        )
        if config.use_price_filter:
            top_raw &= frame["PriceFromHigh"] >= config.top_price_high_ratio
            bottom_raw &= frame["PriceFromHigh"] <= config.bottom_price_high_ratio
        if config.turning_point_confirmation:
            # These comparisons use only values at t and earlier.  The signal
            # therefore waits for a confirmed reversal instead of anticipating
            # the eventual hindsight-labelled extremum.
            price_return = frame["PriceReturnTurn"]
            top_raw &= price_return <= -config.top_reversal_return
            bottom_raw &= price_return >= config.bottom_reversal_return
            top_raw &= frame["TopScore_S"] < frame["TopScore_S"].shift(
                config.score_reversal_days
            )
            bottom_raw &= frame["BottomScore_S"] < frame["BottomScore_S"].shift(
                config.score_reversal_days
            )

    # Require persistence to reduce one-day threshold crossings.
    top_confirmed = (
        top_raw.rolling(config.confirmation_days, min_periods=config.confirmation_days)
        .sum()
        .eq(config.confirmation_days)
    )
    bottom_confirmed = (
        bottom_raw.rolling(config.confirmation_days, min_periods=config.confirmation_days)
        .sum()
        .eq(config.confirmation_days)
    )

    if config.alternating_signals:
        top_emit = pd.Series(False, index=frame.index)
        bottom_emit = pd.Series(False, index=frame.index)
        last_signal = 0
        for date in frame.index:
            if bool(top_confirmed.loc[date]) and last_signal != -1:
                top_emit.loc[date] = True
                last_signal = -1
            elif bool(bottom_confirmed.loc[date]) and last_signal != 1:
                bottom_emit.loc[date] = True
                last_signal = 1
    else:
        top_emit = top_confirmed
        bottom_emit = bottom_confirmed

    frame["Zone"] = 0
    frame.loc[top_emit, "Zone"] = -1  # risk-off / possible top
    frame.loc[bottom_emit, "Zone"] = 1  # accumulation / possible bottom
    return frame


# ---------------------------------------------------------------------------
# Position logic and evaluation

def trade_positions(
    frame: pd.DataFrame, config: IndicatorConfig | None = None
) -> pd.Series:
    """Build a causal target exposure series from confirmed zones.

    The default is the original binary rule: start in cash, move to full BTC
    after a bottom signal, and move to cash after a top signal.  With
    ``trend_reentry`` enabled, a top exit is not permanently dependent on the
    next bottom signal: exposure is restored only after price has spent time
    below its long moving average and then confirms a recovery above it.
    """

    config = config or IndicatorConfig()
    for name, value in (
        ("initial_position", config.initial_position),
        ("top_position", config.top_position),
        ("bottom_position", config.bottom_position),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if config.reentry_sma_days < 2:
        raise ValueError("reentry_sma_days must be at least 2")
    if config.reentry_confirmation_days < 1:
        raise ValueError("reentry_confirmation_days must be positive")

    trend_confirmed = pd.Series(False, index=frame.index)
    trend_below = pd.Series(False, index=frame.index)
    if config.trend_reentry:
        price = frame["PriceUSD"].where(frame["PriceUSD"] > 0)
        sma = price.rolling(
            config.reentry_sma_days, min_periods=config.reentry_sma_days
        ).mean()
        trend_raw = price > sma
        trend_confirmed = (
            trend_raw.rolling(
                config.reentry_confirmation_days,
                min_periods=config.reentry_confirmation_days,
            )
            .sum()
            .eq(config.reentry_confirmation_days)
        )
        trend_below = ~trend_raw.fillna(False)

    position: list[float] = []
    state = float(config.initial_position)
    below_seen_since_exit = False
    for date, zone in zip(frame.index, frame["Zone"].fillna(0).astype(int)):
        if zone == 1:
            state = float(config.bottom_position)
            below_seen_since_exit = False
        elif zone == -1:
            state = float(config.top_position)
            below_seen_since_exit = False
        elif (
            config.trend_reentry
            and state < config.bottom_position
            and bool(trend_below.loc[date])
        ):
            # Require a genuine below-trend phase after the top exit.  This
            # prevents a top signal from being immediately undone while price
            # remains above its long-term average.
            below_seen_since_exit = True
        elif (
            config.trend_reentry
            and state < config.bottom_position
            and below_seen_since_exit
            and bool(trend_confirmed.loc[date])
        ):
            state = float(config.bottom_position)
            below_seen_since_exit = False
        position.append(state)
    return pd.Series(position, index=frame.index, dtype=float)


def backtest(
    frame: pd.DataFrame, config: IndicatorConfig | None = None
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Backtest with next-day execution and transaction costs.

    The signal observed at the close of day t is applied to day t+1.  Costs
    are charged when that next-day position changes.
    """

    config = config or IndicatorConfig()
    price_return = (
        frame["PriceUSD"]
        .pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    position = trade_positions(frame, config)
    held_next_day = position.shift(1).fillna(0)
    position_change_next_day = position.diff().abs().shift(1).fillna(0)

    strategy_return = (
        held_next_day * price_return
        - position_change_next_day * config.trading_cost
    )
    buy_hold = (1 + price_return).cumprod()
    strategy = (1 + strategy_return).cumprod()

    stats = pd.DataFrame(
        {
            "BuyHold": performance_stats(
                buy_hold, price_return, trade_count=0
            ),
            "Strategy": performance_stats(
                strategy,
                strategy_return,
                trade_count=int((position.diff().abs() > 0).sum()),
            ),
        }
    )
    return buy_hold, strategy, stats


def performance_stats(
    equity: pd.Series, returns: pd.Series, trade_count: int | None = None
) -> pd.Series:
    """Return basic performance statistics for an equity curve."""

    if equity.empty:
        return pd.Series(dtype=float)

    elapsed_years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    total_return = float(equity.iloc[-1] - 1)
    cagr = float(equity.iloc[-1] ** (1 / elapsed_years) - 1)
    drawdown = equity / equity.cummax() - 1
    volatility = returns.std()
    sharpe = np.nan if volatility == 0 else np.sqrt(365.25) * returns.mean() / volatility

    return pd.Series(
        {
            "TotalReturn": total_return,
            "CAGR": cagr,
            "MaxDrawdown": float(drawdown.min()),
            "Sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
            "Trades": float(
                trade_count if trade_count is not None else (returns != 0).sum()
            ),
        }
    )


# ---------------------------------------------------------------------------
# Plotting and command-line entry point

def plot_results(
    frame: pd.DataFrame,
    buy_hold: pd.Series,
    strategy: pd.Series,
    config: IndicatorConfig | None = None,
) -> None:
    """Plot price, signal score, and equity curves."""

    config = config or IndicatorConfig()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires Matplotlib. Install it with "
            "'python -m pip install matplotlib'."
        ) from exc

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1.4]},
    )

    price_ax = axes[0]
    price_ax.plot(frame.index, frame["PriceUSD"], color="black", lw=1.2, label="BTC price")
    price_ax.set_yscale("log")
    top = frame[frame["Zone"] == -1]
    bottom = frame[frame["Zone"] == 1]
    price_ax.scatter(top.index, top["PriceUSD"], color="red", s=10, label="Confirmed top zone")
    price_ax.scatter(
        bottom.index,
        bottom["PriceUSD"],
        color="limegreen",
        s=10,
        label="Confirmed bottom zone",
    )
    price_ax.set_ylabel("USD (log)")
    price_ax.set_title("BTC cycle indicator from on-chain activity")
    price_ax.legend(loc="upper left")

    score_ax = axes[1]
    if config.signal_mode == "evidence":
        score_ax.plot(
            frame.index,
            frame["TopScore_S"],
            color="red",
            lw=1.2,
            label="Top evidence",
        )
        score_ax.plot(
            frame.index,
            frame["BottomScore_S"],
            color="green",
            lw=1.2,
            label="Bottom evidence",
        )
        score_ax.axhline(config.top_zone, color="red", ls="--", lw=1)
        score_ax.axhline(abs(config.bottom_zone), color="green", ls="--", lw=1)
        score_ax.legend(loc="upper left")
    else:
        score_ax.plot(frame.index, frame["CycleScore_S"], color="purple", lw=1.2)
        score_ax.axhline(config.top_zone, color="red", ls="--", lw=1)
        score_ax.axhline(config.bottom_zone, color="green", ls="--", lw=1)
    score_ax.axhline(0, color="grey", lw=0.5)
    score_ax.set_ylabel("Cycle score")

    equity_ax = axes[2]
    equity_ax.plot(buy_hold.index, buy_hold, label="Buy & hold", color="grey")
    equity_ax.plot(strategy.index, strategy, label="Cycle strategy", color="blue")
    equity_ax.set_yscale("log")
    equity_ax.set_ylabel("Growth of $1 (log)")
    equity_ax.legend(loc="upper left")

    plt.tight_layout()
    plt.show()


def main() -> None:
    config = IndicatorConfig()
    raw = fetch_onchain_data()
    data = build_indicators(raw)
    data = build_composite(data, config).dropna(subset=["CycleScore_S"])
    if data.empty:
        raise RuntimeError(
            "Not enough complete daily history to build the composite score"
        )

    buy_hold, strategy, stats = backtest(data, config)
    latest = data.iloc[-1]

    print(f"\n=== {data.index[-1].date()} ===")
    report_columns = [
        "PriceUSD",
        "NVTS",
        "Puell",
        "CycleScore_S",
        "ComponentCount",
        "Zone",
    ]
    if data["MVRV"].notna().any():
        report_columns[1:1] = ["MVRV"]
    if data["MVRV_Z"].notna().any():
        report_columns[2:2] = ["MVRV_Z"]
    print(
        data[report_columns]
        .tail(1)
        .round(4)
        .to_string()
    )
    if latest["Zone"] == -1:
        print(">> CONFIRMED TOP ZONE: historically overheated conditions")
    elif latest["Zone"] == 1:
        print(">> CONFIRMED BOTTOM ZONE: historically depressed conditions")
    else:
        print(">> Neutral zone")

    print("\nPerformance summary (before taxes):")
    print(stats.round(4).to_string())
    plot_results(data, buy_hold, strategy, config)


if __name__ == "__main__":
    main()
