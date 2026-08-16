import unittest

import numpy as np
import pandas as pd

from annotate_btc_local_extrema import annotate_local_extrema


class AnnotateLocalExtremaTests(unittest.TestCase):
    def test_labels_strict_one_day_extrema_and_edges(self) -> None:
        index = pd.date_range("2024-01-01", periods=7, freq="D")
        prices = pd.Series([3, 1, 2, 4, 2, 5, 1], index=index, dtype=float)

        result = annotate_local_extrema(prices, window_days=1)

        self.assertEqual(
            result["label"].tolist(),
            ["unconfirmed", "bottom", "none", "top", "bottom", "top", "unconfirmed"],
        )
        self.assertEqual(result.loc[index[3], "label_code"], 1)
        self.assertEqual(result.loc[index[4], "label_code"], -1)
        self.assertTrue(pd.isna(result.loc[index[0], "label_code"]))

    def test_plateaus_are_not_strict_extrema(self) -> None:
        index = pd.date_range("2024-01-01", periods=5, freq="D")
        prices = pd.Series([1, 3, 3, 2, 1], index=index, dtype=float)

        result = annotate_local_extrema(prices, window_days=1)

        self.assertFalse(result["is_local_top"].any())

    def test_missing_price_invalidates_the_centered_window(self) -> None:
        index = pd.date_range("2024-01-01", periods=7, freq="D")
        prices = pd.Series([1, 2, np.nan, 4, 3, 2, 1], index=index, dtype=float)

        result = annotate_local_extrema(prices, window_days=1)

        self.assertEqual(result.loc[index[1], "label"], "unconfirmed")
        self.assertEqual(result.loc[index[2], "label"], "unconfirmed")
        self.assertEqual(result.loc[index[3], "label"], "unconfirmed")
        self.assertEqual(result.loc[index[4], "label"], "none")

    def test_rejects_nonpositive_window(self) -> None:
        prices = pd.Series(
            [1.0, 2.0, 1.0], index=pd.date_range("2024-01-01", periods=3)
        )
        with self.assertRaisesRegex(ValueError, "at least 1"):
            annotate_local_extrema(prices, window_days=0)


if __name__ == "__main__":
    unittest.main()
