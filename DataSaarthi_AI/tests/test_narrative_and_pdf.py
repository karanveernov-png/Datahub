"""Tests for evidence-backed narrative generation and one-page ReportLab PDF export."""

from __future__ import annotations

import io
import unittest

from src.insights import generate_insights
from src.narrative import build_narrative
from src.pdf_report import generate_one_page_pdf
from src.profiler import profile_dataframe
from src.sample_data import load_sample_dataset


class TestNarrativeAndPDF(unittest.TestCase):
    def test_narrative_grounds_numbers_and_states_limitations(self) -> None:
        df, meta = load_sample_dataset("business_sales")
        prof = profile_dataframe(df)
        ins = generate_insights(df, prof)
        nar = build_narrative(
            dataset_name=meta["name"],
            filtered_df=df,
            total_unfiltered_rows=len(df),
            profile=prof,
            insights=ins,
            is_synthetic=True,
        )
        md = nar.to_markdown()
        expected_total = f"{ins.kpis['metric_total']:,.2f}"
        self.assertIn(expected_total, md)
        self.assertIn("2025-12 vs. 2025-11", md)
        self.assertTrue(any("synthetic" in lim.lower() for lim in nar.limitations))
        self.assertTrue(any("causal" in lim.lower() for lim in nar.limitations))

    def test_one_page_pdf_generation_both_datasets(self) -> None:
        for key in ("business_sales", "college_club_attendance"):
            df, meta = load_sample_dataset(key)
            prof = profile_dataframe(df)
            ins = generate_insights(df, prof)
            nar = build_narrative(
                dataset_name=meta["name"],
                filtered_df=df,
                total_unfiltered_rows=len(df),
                profile=prof,
                insights=ins,
                is_synthetic=True,
            )
            pdf_bytes = generate_one_page_pdf(
                dataset_name=meta["name"],
                filtered_df=df,
                total_unfiltered_rows=len(df),
                profile=prof,
                insights=ins,
                narrative=nar,
                is_synthetic=True,
            )
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_bytes), 2000)

            # Verify strictly 1 page if pypdf is available
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(pdf_bytes))
                self.assertEqual(len(reader.pages), 1, f"PDF for {key} exceeded 1 page!")
            except ImportError:
                pass


if __name__ == "__main__":
    unittest.main()
