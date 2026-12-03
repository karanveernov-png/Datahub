"""Tests for the optional Groq-powered AI search assistant.

No real network calls are made: the Groq SDK client is mocked so these tests
stay fast, deterministic, and runnable offline like the rest of the suite.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import groq as groq_sdk

from src.groq_search import ask_groq, build_dataset_context
from src.insights import generate_insights
from src.profiler import profile_dataframe
from src.sample_data import load_sample_dataset


class TestBuildDatasetContext(unittest.TestCase):
    def setUp(self) -> None:
        self.df, _ = load_sample_dataset("business_sales")
        self.profile = profile_dataframe(self.df)
        self.insights = generate_insights(self.df, self.profile, primary_metric="revenue")

    def test_context_includes_schema_and_kpis(self) -> None:
        ctx = build_dataset_context("Business Sales", self.df, self.profile, self.insights)
        self.assertIn("revenue", ctx)
        self.assertIn("Column schema", ctx)
        self.assertIn("Primary metric", ctx)
        # Grounding numbers should be present, not invented later by the model.
        total = self.insights.kpis["metric_total"]
        self.assertIn(f"{total:,.2f}", ctx)

    def test_context_mentions_active_filters_when_present(self) -> None:
        ctx = build_dataset_context(
            "Business Sales",
            self.df,
            self.profile,
            self.insights,
            active_filters=["region in [North, South]"],
        )
        self.assertIn("Active filters", ctx)
        self.assertIn("North", ctx)

    def test_context_is_bounded_in_size(self) -> None:
        ctx = build_dataset_context("Business Sales", self.df, self.profile, self.insights)
        self.assertLess(len(ctx), 6200)


class TestAskGroq(unittest.TestCase):
    def test_empty_question_is_rejected_without_network_call(self) -> None:
        res = ask_groq("   ", context="irrelevant", api_key="fake-key")
        self.assertFalse(res.ok)
        self.assertIn("Enter a question", res.error or "")

    def test_missing_api_key_is_rejected_without_network_call(self) -> None:
        res = ask_groq("What is the top product?", context="some context", api_key="")
        self.assertFalse(res.ok)
        self.assertIn("No Groq API key", res.error or "")

    @patch("groq.Groq")
    def test_successful_response_is_parsed(self, mock_groq_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="CloudSuite Pro leads revenue."))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_cls.return_value = mock_client

        res = ask_groq("What is the top product?", context="ctx", api_key="fake-key")
        self.assertTrue(res.ok)
        self.assertEqual(res.answer, "CloudSuite Pro leads revenue.")
        self.assertIsNotNone(res.latency_ms)

    @patch("groq.Groq")
    def test_authentication_error_is_translated_to_friendly_message(self, mock_groq_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = groq_sdk.AuthenticationError(
            message="invalid api key",
            response=MagicMock(status_code=401, headers={}),
            body=None,
        )
        mock_groq_cls.return_value = mock_client

        res = ask_groq("What is the top product?", context="ctx", api_key="bad-key")
        self.assertFalse(res.ok)
        self.assertIn("rejected the API key", res.error or "")

    @patch("groq.Groq")
    def test_empty_model_answer_is_reported_as_error_not_crash(self, mock_groq_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="   "))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_cls.return_value = mock_client

        res = ask_groq("What is the top product?", context="ctx", api_key="fake-key")
        self.assertFalse(res.ok)
        self.assertIn("empty answer", res.error or "")


if __name__ == "__main__":
    unittest.main()
