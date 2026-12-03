"""Tests for deterministic insights, period-over-period changes, correlations, and filters."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.filters import FilterSpec, apply_filters
from src.insights import compute_period_comparison, generate_insights
from src.profiler import profile_dataframe
from src.sample_data import DATASET_METADATA, load_sample_dataset


class TestInsightsAndPeriodOverPeriod(unittest.TestCase):
    def test_period_over_period_exact_math(self) -> None:
        df = pd.DataFrame(
            {
                "order_date": ["2025-01-05", "2025-01-20", "2025-02-10", "2025-02-22", "2025-03-14"],
                "revenue": [100.0, 100.0, 250.0, np.nan, 300.0],
            }
        )
        comp = compute_period_comparison(df, "order_date", "revenue", agg="sum")
        self.assertIsNotNone(comp)
        assert comp is not None
        self.assertEqual(comp.previous_period, "2025-02")
        self.assertEqual(comp.latest_period, "2025-03")
        self.assertAlmostEqual(comp.previous_value, 250.0, places=4)
        self.assertAlmostEqual(comp.latest_value, 300.0, places=4)
        self.assertAlmostEqual(comp.abs_change, 50.0, places=4)
        self.assertAlmostEqual(comp.pct_change or 0.0, 20.0, places=4)
        self.assertEqual(comp.peak_period, "2025-03")
        self.assertEqual(comp.trough_period, "2025-01")

    def test_business_sales_ground_truth_leader_and_q4_growth(self) -> None:
        df, _ = load_sample_dataset("business_sales")
        prof = profile_dataframe(df)
        bundle = generate_insights(df, prof)
        gt = DATASET_METADATA["business_sales"]["ground_truth"]

        self.assertEqual(bundle.primary_metric, "revenue")
        self.assertEqual(bundle.category_summary_df.iloc[0]["product"], gt["top_product_by_revenue"])
        self.assertIsNotNone(bundle.period_comparison)
        assert bundle.period_comparison is not None
        # Dec should exceed Jan substantially due to Q4 growth
        jan_val = float(bundle.period_comparison.monthly_df.iloc[0]["value"])
        dec_val = float(bundle.period_comparison.monthly_df.iloc[-1]["value"])
        self.assertGreater(dec_val, jan_val)

    def test_club_attendance_ground_truth_leader(self) -> None:
        df, _ = load_sample_dataset("college_club_attendance")
        prof = profile_dataframe(df)
        bundle = generate_insights(df, prof)
        gt = DATASET_METADATA["college_club_attendance"]["ground_truth"]

        self.assertEqual(bundle.primary_metric, "attendees")
        self.assertEqual(bundle.category_summary_df.iloc[0]["club_name"], gt["top_club_by_attendance"])

    def test_filters_update_insights_consistently(self) -> None:
        df, _ = load_sample_dataset("business_sales")
        filtered = apply_filters(df, FilterSpec(categorical_filters={"region": ["North"]}))
        self.assertTrue((filtered["region"] == "North").all())
        prof = profile_dataframe(filtered)
        bundle = generate_insights(filtered, prof)

        expected_sum = float(filtered["revenue"].dropna().sum())
        self.assertAlmostEqual(bundle.kpis["metric_total"], expected_sum, places=4)
        self.assertEqual(bundle.kpis["rows"], len(filtered))


if __name__ == "__main__":
    unittest.main()
