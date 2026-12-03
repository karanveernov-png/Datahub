"""Tests for natural-language question parsing mapped to validated pandas operations."""

from __future__ import annotations

import unittest

from src.nl_query import answer_question
from src.profiler import profile_dataframe
from src.sample_data import load_sample_dataset


class TestNLQuery(unittest.TestCase):
    def setUp(self) -> None:
        self.sales_df, _ = load_sample_dataset("business_sales")
        self.sales_prof = profile_dataframe(self.sales_df)

    def test_top_five_products_by_revenue(self) -> None:
        res = answer_question("top five products by revenue", self.sales_df, self.sales_prof)
        self.assertTrue(res.supported)
        self.assertEqual(res.intent, "top_bottom")
        self.assertIsNotNone(res.result_df)
        assert res.result_df is not None
        self.assertEqual(len(res.result_df), 5)
        self.assertEqual(res.result_df.iloc[0]["product"], "CloudSuite Pro")

    def test_average_sales_excludes_missing(self) -> None:
        res = answer_question("what is the average sales?", self.sales_df, self.sales_prof)
        self.assertTrue(res.supported)
        self.assertEqual(res.intent, "aggregate_metric")
        expected_avg = float(self.sales_df["revenue"].dropna().mean())
        assert res.result_df is not None
        self.assertAlmostEqual(float(res.result_df.iloc[0]["value"]), round(expected_avg, 2), places=2)

    def test_monthly_change_query(self) -> None:
        res = answer_question("show monthly change in revenue", self.sales_df, self.sales_prof)
        self.assertTrue(res.supported)
        self.assertEqual(res.intent, "monthly_change")
        assert res.result_df is not None
        self.assertEqual(len(res.result_df), 12)

    def test_missing_values_query(self) -> None:
        res = answer_question("which columns have missing values?", self.sales_df, self.sales_prof)
        self.assertTrue(res.supported)
        self.assertEqual(res.intent, "missing_values")
        self.assertIn("revenue", res.answer)
        self.assertIn("region", res.answer)

    def test_category_comparison_query(self) -> None:
        res = answer_question("compare revenue by region", self.sales_df, self.sales_prof)
        self.assertTrue(res.supported)
        self.assertEqual(res.intent, "category_comparison")
        assert res.result_df is not None
        self.assertEqual(len(res.result_df), 4)

    def test_unsupported_question_refuses_gracefully(self) -> None:
        res = answer_question("why did the CEO change pricing strategy in Q3?", self.sales_df, self.sales_prof)
        self.assertFalse(res.supported)
        self.assertEqual(res.intent, "unsupported")
        self.assertIsNone(res.result_df)
        self.assertTrue(len(res.suggestions) >= 3)


if __name__ == "__main__":
    unittest.main()
