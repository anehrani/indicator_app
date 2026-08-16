# BTC daily local-extrema annotations

Create a daily BTC/USD dataset beginning on 2018-01-01 and label retrospective
local tops and bottoms:

```bash
python3 -m pip install -r requirements.txt
python3 annotate_btc_local_extrema.py
```

The default output is `btc_daily_local_extrema.csv`. The downloader uses the
public Blockchain.com `market-price` chart (daily average USD price across
major exchanges). Pass `--input-csv PATH` to use local prices instead.

## Label definition

With the default `--window-days 7`, a `top` is strictly higher than all seven
prices before it and all seven after it. A `bottom` is strictly lower. Change
the scale with, for example, `--window-days 30`.

This is a hindsight annotation: each label needs future prices. Rows lacking a
complete centered window, including the newest seven days, are `unconfirmed`.
Equal-price plateaus are `none`, not extrema.

The output has one row per calendar day:

- `label`: `top`, `bottom`, `none`, or `unconfirmed`
- `label_code`: `1` for top, `-1` for bottom, `0` for none, blank if unconfirmed
- boolean top, bottom, and confirmation columns

Use `--events-only` for a compact CSV containing just confirmed extrema.

```bash
python3 annotate_btc_local_extrema.py --window-days 14 --events-only \
  --output btc_14d_extrema.csv
```

Run the deterministic annotation tests with:

```bash
python3 -m unittest discover -s tests -v
```

## Three-class probabilistic model

Train a calibrated multinomial model that returns probabilities for `none`,
`top`, and `bottom`:

```bash
python3 train_btc_probabilistic_model.py --refresh-data
```

This creates:

- `btc_probabilistic_training_data.csv`: causal market/on-chain features joined
  to the retrospective daily labels
- `btc_probabilistic_model.joblib`: fitted preprocessing, softmax classifier,
  and multiclass probability calibration
- `btc_probabilistic_scores.csv`: a daily probability for every class
- `btc_probabilistic_report.json`: chronological holdout metrics and a
  no-Fourier ablation

Apply the saved artifact to a prepared feature table without retraining:

```bash
python3 score_btc_probabilistic_model.py
```

### Random-forest comparison

Train a nonlinear random forest under the same chronological evaluation:

```bash
python3 train_btc_random_forest_model.py
```

This writes `btc_random_forest_model.joblib`,
`btc_random_forest_scores.csv`, and `btc_random_forest_report.json`. Five
depth/leaf settings are selected using only expanding-window pre-holdout
predictions. The chosen forest is calibrated and then refit on all confirmed
labels. Use the shared scorer with `--model btc_random_forest_model.joblib` to
apply it to another prepared feature table.

### Separate top and bottom models

Train independently tuned binary forests for `top` versus `not-top` and
`bottom` versus `not-bottom`:

```bash
python3 train_btc_binary_forest_models.py
```

The command writes separate `btc_top_random_forest_model.joblib` and
`btc_bottom_random_forest_model.joblib` artifacts, plus
`btc_top_bottom_binary_scores.csv` and `btc_top_bottom_binary_report.json`.
The score CSV preserves both independent binary probabilities. It also creates
a coherent three-class distribution by normalizing the none/top/bottom odds.
Use `score_btc_binary_forest_models.py` to apply both saved models without
retraining.

The feature table keeps the six requested market/on-chain inputs:
transaction-count momentum, active-address momentum, 90-day NVT, MVRV, Puell
Multiple, and reported BTC spot trading volume. Positive inputs enter as log
levels plus causal 1-, 7-, and 30-day log changes. It also adds:

- price momentum and trend: 1- to 90-day returns, SMA/EMA distance, rolling
  high/low distance, all-time drawdown, RSI, MACD, and trend acceleration
- OHLC and volatility: candle body/range/location, gaps, true range, ATR,
  realized/downside/upside volatility, and return skew
- volume participation: rolling ratios/z-scores, price-volume correlation,
  signed volume momentum, and up-day volume share
- stronger on-chain context: rolling z-scores, percentiles, and acceleration
  for MVRV, NVT, and Puell Multiple
- regime and interactions: volatility regimes, known-halving-cycle phase, and
  valuation/momentum and volume/momentum interactions

All rolling features at date `t` use only data at or before `t`; a regression
test verifies that removing future rows cannot change them. Date remains
encoded with three Fourier harmonics at annual and approximate four-year
periods. The prepared model has 90 market features and 12 Fourier terms.

The model is a regularized multinomial logistic distribution, so the three
scores always sum to one. Class weighting helps it learn the rare extrema;
expanding-window out-of-fold calibration maps the result back to observed
class probabilities.

Validation is chronological, with the final 730 confirmed days held out and a
seven-day purge gap before them. That gap is required because each target uses
seven future prices. The report compares the requested periodic model against
the same model without Fourier features; periodicity is treated as a testable
hypothesis, not assumed to improve future data. After those metrics are frozen,
the deployable artifact is refit on all confirmed labels through the latest
confirmable date.

Data provenance is explicit:

- Blockchain.com: price, market capitalization, estimated on-chain transfer
  volume, transaction count, unique addresses, and its published MVRV ratio
- Coin Metrics Community API: issuance USD and reported BTC spot-volume USD
- Yahoo Finance BTC-USD: daily open, high, low, and close for candle and
  volatility features

MVRV is obtained as the published ratio because raw realized capitalization is
not available from the free Coin Metrics endpoint. The score is available only
after the daily inputs are complete and is a research output, not a live
intraday signal.
