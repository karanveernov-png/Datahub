"""Tests for data profiling: column types, duplicates, constant cols, suspicious values, outliers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.profiler import profile_dataframe
from src.sample_data import DATASET_METADATA, load_sample_dataset


class TestProfiler(unittest.TestCase):
    def test_semantic_type_detection_and_quality_flags(self) -> None:
        df = pd.DataFrame(
            {
                "event_date": [f"2025-01-{d:02d}" for d in range(1, 13)],
                "category": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "TBD", "A"],
                "is_active": ["yes", "no", "yes", "yes", "no", "yes", "no", "yes", "yes", "no", "yes", "no"],
                "revenue": [100, 110, 105, 115, 108, 112, 109, 111, 107, -50, 950, np.nan],
                "const_col": ["FIXED"] * 12,
                "notes": [f"Long freeform customer comment number {i} with extra descriptive text." for i in range(12)],
            }
        )
        # Add 1 exact duplicate row
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

        prof = profile_dataframe(df)
        self.assertIn("event_date", prof.date_cols)
        self.assertIn("category", prof.categorical_cols)
        self.assertIn("is_active", prof.boolean_cols)
        self.assertIn("revenue", prof.numeric_cols)
        self.assertIn("notes", prof.text_cols)
        self.assertIn("const_col", prof.constant_cols)
        self.assertEqual(prof.duplicate_rows, 1)

        rev_prof = next(c for c in prof.columns if c.name == "revenue")
        self.assertEqual(rev_prof.missing_count, 1)
        self.assertGreaterEqual(rev_prof.outlier_count, 1)
        self.assertTrue(any("negative" in note for note in rev_prof.suspicious_notes))

        cat_prof = next(c for c in prof.columns if c.name == "category")
        self.assertTrue(any("placeholder" in note for note in cat_prof.suspicious_notes))

    def test_synthetic_datasets_match_ground_truth(self) -> None:
        for key in ("business_sales", "college_club_attendance"):
            df, meta = load_sample_dataset(key)
            gt = DATASET_METADATA[key]["ground_truth"]
            prof = profile_dataframe(df)

            self.assertEqual(prof.row_count, gt["expected_rows"])
            self.assertEqual(prof.col_count, gt["expected_columns"])
            self.assertEqual(prof.duplicate_rows, gt["expected_duplicate_rows"])
            for const_c in gt["expected_constant_columns"]:
                self.assertIn(const_c, prof.constant_cols)
            for miss_c in gt["expected_missing_columns"]:
                col_p = next(c for c in prof.columns if c.name == miss_c)
                self.assertGreater(col_p.missing_count, 0)


if __name__ == "__main__":
    unittest.main()
