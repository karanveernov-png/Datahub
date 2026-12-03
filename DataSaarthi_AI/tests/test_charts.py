"""Tests for automatic chart recommendations and chart data preparation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.charts import ChartSpec, prepare_chart_data, recommend_charts
from src.profiler import profile_dataframe
from src.sample_data import load_sample_dataset


class TestCharts(unittest.TestCase):
    def test_recommends_all_five_chart_types_for_rich_dataset(self) -> None:
        df, _ = load_sample_dataset("business_sales")
        prof = profile_dataframe(df)
        recs = recommend_charts(df, prof)
        rec_types = {r.chart_type for r in recs}

        self.assertIn("line", rec_types)
        self.assertIn("bar", rec_types)
        self.assertIn("histogram", rec_types)
        self.assertIn("box", rec_types)
        self.assertIn("scatter", rec_types)

    def test_categorical_only_dataset_recommends_count_bar(self) -> None:
        df = pd.DataFrame({"dept": ["CS", "EE", "CS", "ME", "CS"], "status": ["Open", "Closed", "Open", "Open", "Closed"]})
        prof = profile_dataframe(df)
        recs = recommend_charts(df, prof)
        self.assertTrue(len(recs) >= 1)
        self.assertEqual(recs[0].chart_type, "bar")
        self.assertEqual(recs[0].agg, "count")

    def test_prepare_chart_data_excludes_missing_values_without_zero_fill(self) -> None:
        df = pd.DataFrame(
            {
                "product": ["A", "A", "B"],
                "revenue": [100.0, np.nan, 200.0],
            }
        )
        spec = ChartSpec(chart_type="bar", x="product", y="revenue", agg="mean")
        out = prepare_chart_data(df, spec)
        a_val = float(out.loc[out["product"] == "A", "revenue"].iloc[0])
        # Mean of [100.0, NaN] must be 100.0, NOT 50.0
        self.assertAlmostEqual(a_val, 100.0, places=4)


if __name__ == "__main__":
    unittest.main()
