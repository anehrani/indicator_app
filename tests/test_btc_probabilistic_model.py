import importlib.util
import unittest

import numpy as np
import pandas as pd

from btc_probabilistic_features import (
    FEATURE_CHANGE_LAGS,
    LOG_FEATURE_COLUMNS,
    MODEL_MARKET_FEATURE_COLUMNS,
    OHLC_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_causal_features,
    fourier_time_features,
)
from train_btc_probabilistic_model import (
    LABELS,
    TrainingConfig,
    apply_probability_calibration,
    fit_probability_calibration,
    multiclass_log_loss,
    train_and_score,
)
from score_btc_probabilistic_model import score_with_artifact
from train_btc_random_forest_model import (
    RandomForestSpec,
    RandomForestTrainingConfig,
    train_and_score_random_forest,
)
from train_btc_binary_forest_models import (
    apply_binary_calibration,
    binary_log_loss,
    fit_binary_calibration,
    train_and_score_binary_models,
)
from score_btc_binary_forest_models import score_binary_models


class ProbabilisticFeatureTests(unittest.TestCase):
    def test_fourier_features_repeat_at_exact_period(self) -> None:
        dates = pd.DatetimeIndex(["2020-01-01", "2021-01-01"])
        result = fourier_time_features(dates, periods=(366.0,), harmonics=2)
        np.testing.assert_allclose(result.iloc[0], result.iloc[1], atol=1e-12)

    def test_constant_raw_inputs_have_expected_ratios(self) -> None:
        index = pd.date_range("2020-01-01", periods=400, freq="D")
        raw = pd.DataFrame(
            {
                "PriceUSD": 10.0,
                "MarketCapUSD": 200.0,
                "TransferVolumeUSD": 100.0,
                "TransactionCount": 50.0,
                "ActiveAddressCount": 25.0,
                "IssuanceUSD": 5.0,
                "BTCTradingVolumeUSD": 1_000.0,
                "MVRV": 2.0,
                "MarketOpenUSD": 10.0,
                "MarketHighUSD": 10.0,
                "MarketLowUSD": 10.0,
                "MarketCloseUSD": 10.0,
            },
            index=index,
        )

        result = build_causal_features(raw).iloc[-1]

        self.assertAlmostEqual(result["TxCountMomentum"], 1.0)
        self.assertAlmostEqual(result["ActiveAddressMomentum"], 1.0)
        self.assertAlmostEqual(result["NVT90"], 2.0)
        self.assertAlmostEqual(result["MVRV"], 2.0)
        self.assertAlmostEqual(result["PuellMultiple"], 1.0)
        self.assertAlmostEqual(result["BTCTradingVolumeUSD"], 1_000.0)
        for log_column in LOG_FEATURE_COLUMNS:
            for lag in FEATURE_CHANGE_LAGS:
                self.assertAlmostEqual(result[f"{log_column}Change{lag}D"], 0.0)

    def test_features_do_not_change_when_future_rows_are_removed(self) -> None:
        rng = np.random.default_rng(11)
        index = pd.date_range("2017-01-01", periods=700, freq="D")
        price = 1_000.0 * np.exp(np.cumsum(rng.normal(0.001, 0.025, len(index))))
        open_price = price * np.exp(rng.normal(0.0, 0.004, len(index)))
        high_price = np.maximum(open_price, price) * (1.0 + rng.uniform(0.001, 0.02, len(index)))
        low_price = np.minimum(open_price, price) * (1.0 - rng.uniform(0.001, 0.02, len(index)))
        raw = pd.DataFrame(
            {
                "PriceUSD": price,
                "MarketCapUSD": price * 19_000_000.0,
                "TransferVolumeUSD": price * rng.lognormal(12.0, 0.2, len(index)),
                "TransactionCount": rng.lognormal(12.0, 0.1, len(index)),
                "ActiveAddressCount": rng.lognormal(13.0, 0.1, len(index)),
                "IssuanceUSD": price * rng.lognormal(7.0, 0.05, len(index)),
                "BTCTradingVolumeUSD": rng.lognormal(22.0, 0.3, len(index)),
                "MVRV": np.exp(rng.normal(0.7, 0.15, len(index))),
                "MarketOpenUSD": open_price,
                "MarketHighUSD": high_price,
                "MarketLowUSD": low_price,
                "MarketCloseUSD": price,
            },
            index=index,
        )
        cutoff = 620
        full = build_causal_features(raw).iloc[cutoff]
        prefix = build_causal_features(raw.iloc[: cutoff + 1]).iloc[-1]

        np.testing.assert_allclose(
            full[list(MODEL_MARKET_FEATURE_COLUMNS)].to_numpy(dtype=float),
            prefix[list(MODEL_MARKET_FEATURE_COLUMNS)].to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertTrue(set(OHLC_COLUMNS).issubset(raw.columns))


class ProbabilityCalibrationTests(unittest.TestCase):
    def test_calibrated_probabilities_form_distribution_and_improve_loss(self) -> None:
        y = np.asarray(["none"] * 80 + ["top"] * 10 + ["bottom"] * 10)
        raw = np.full((len(y), 3), 1.0 / 3.0)

        log_temperature, bias, _ = fit_probability_calibration(raw, y)
        calibrated = apply_probability_calibration(raw, log_temperature, bias)

        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-12)
        self.assertLess(multiclass_log_loss(y, calibrated), multiclass_log_loss(y, raw))
        self.assertGreater(calibrated[0, LABELS.index("none")], 0.7)

    def test_log_loss_uses_explicit_none_top_bottom_order(self) -> None:
        y = np.asarray(["none", "top", "bottom"])
        probabilities = np.asarray(
            [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
        )
        self.assertAlmostEqual(multiclass_log_loss(y, probabilities), -np.log(0.8))

    def test_binary_calibration_learns_rare_event_prior(self) -> None:
        target = np.asarray([0] * 90 + [1] * 10)
        raw = np.full(len(target), 0.5)

        log_temperature, intercept, _ = fit_binary_calibration(raw, target)
        calibrated = apply_binary_calibration(raw, log_temperature, intercept)

        self.assertLess(binary_log_loss(target, calibrated), binary_log_loss(target, raw))
        self.assertAlmostEqual(float(calibrated.mean()), 0.1, places=4)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn is not installed")
class EndToEndTrainingTests(unittest.TestCase):
    @staticmethod
    def synthetic_table() -> pd.DataFrame:
        rng = np.random.default_rng(7)
        index = pd.date_range("2020-01-01", periods=900, freq="D")
        table = pd.DataFrame(index=index)
        table["PriceUSD"] = np.exp(8.0 + rng.normal(0, 0.1, len(index)))
        for offset, (raw_column, log_column) in enumerate(
            zip(RAW_FEATURE_COLUMNS, LOG_FEATURE_COLUMNS), start=1
        ):
            values = np.exp(rng.normal(0.01 * offset, 0.2, len(index)))
            table[raw_column] = values
            table[log_column] = np.log(values)
            for lag in FEATURE_CHANGE_LAGS:
                table[f"{log_column}Change{lag}D"] = (
                    table[log_column] - table[log_column].shift(lag)
                ).fillna(0.0)
        for column in MODEL_MARKET_FEATURE_COLUMNS:
            if column not in table:
                table[column] = rng.normal(0.0, 1.0, len(index))
        fourier = fourier_time_features(index, periods=(90.0,), harmonics=1)
        table = table.join(fourier)
        labels = np.full(len(index), "none", dtype=object)
        labels[20::30] = "top"
        labels[10::30] = "bottom"
        table["label"] = labels
        table["label_confirmed"] = True
        return table

    def test_training_outputs_three_probabilities(self) -> None:
        table = self.synthetic_table()

        report, artifact, scores = train_and_score(
            table,
            TrainingConfig(
                holdout_days=180,
                purge_gap_days=7,
                cv_splits=3,
                c_grid=(0.1, 1.0),
            ),
            fourier_periods=(90.0,),
            fourier_harmonics=1,
        )

        probability_columns = [f"probability_{label}" for label in LABELS]
        np.testing.assert_allclose(
            scores[probability_columns].sum(axis=1), 1.0, atol=1e-9
        )
        self.assertEqual(tuple(artifact["class_order"]), LABELS)
        self.assertEqual(report["periodic_model"]["holdout_calibrated"]["rows"], 180)
        rescored = score_with_artifact(table, artifact)
        np.testing.assert_allclose(
            rescored[[f"probability_{label}" for label in LABELS]],
            scores[[f"probability_{label}" for label in LABELS]],
            atol=1e-12,
        )

    def test_random_forest_outputs_reusable_probabilities(self) -> None:
        table = self.synthetic_table()
        report, artifact, scores = train_and_score_random_forest(
            table,
            RandomForestTrainingConfig(
                holdout_days=180,
                purge_gap_days=7,
                cv_splits=2,
                selection_trees=20,
                final_trees=30,
                n_jobs=1,
            ),
            fourier_periods=(90.0,),
            fourier_harmonics=1,
            candidates=(RandomForestSpec("test_forest", 4, 10, "sqrt"),),
        )

        probability_columns = [f"probability_{label}" for label in LABELS]
        np.testing.assert_allclose(
            scores[probability_columns].sum(axis=1), 1.0, atol=1e-9
        )
        self.assertEqual(artifact["model_family"], "calibrated_random_forest_classifier")
        self.assertEqual(report["periodic_model"]["holdout_calibrated"]["rows"], 180)
        rescored = score_with_artifact(table, artifact)
        np.testing.assert_allclose(
            rescored[probability_columns], scores[probability_columns], atol=1e-12
        )

    def test_separate_top_bottom_models_are_reusable(self) -> None:
        table = self.synthetic_table()
        report, top_artifact, bottom_artifact, scores = (
            train_and_score_binary_models(
                table,
                RandomForestTrainingConfig(
                    holdout_days=180,
                    purge_gap_days=7,
                    cv_splits=2,
                    selection_trees=20,
                    final_trees=30,
                    n_jobs=1,
                ),
                fourier_periods=(90.0,),
                fourier_harmonics=1,
                candidates=(RandomForestSpec("test_forest", 4, 10, "sqrt"),),
            )
        )

        probability_columns = [f"probability_{label}" for label in LABELS]
        np.testing.assert_allclose(
            scores[probability_columns].sum(axis=1), 1.0, atol=1e-9
        )
        self.assertEqual(top_artifact["positive_label"], "top")
        self.assertEqual(bottom_artifact["positive_label"], "bottom")
        self.assertEqual(report["top_model"]["holdout_calibrated"]["rows"], 180)
        rescored = score_binary_models(table, top_artifact, bottom_artifact)
        np.testing.assert_allclose(
            rescored[probability_columns], scores[probability_columns], atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
