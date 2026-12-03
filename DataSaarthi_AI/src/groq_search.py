"""Groq-powered natural-language search assistant for DataSaarthi AI.

This module is intentionally kept separate from `nl_query.py`: the existing
rule-based engine stays the zero-hallucination, deterministic default. This
module adds an *optional*, clearly-labeled generative layer that uses Groq's
LLM API to answer free-form questions about the currently filtered dataset
when the user supplies their own Groq API key.

Design choices:
- Pure functions (`build_dataset_context`, `_extract_error_message`) have no
  Streamlit or network dependency, so they are fast to unit test.
- The network call (`ask_groq`) fails soft: every expected error condition
  (missing key, bad key, rate limit, timeout, connection problem, unexpected
  API shape) is caught and turned into a `GroqSearchResult` with
  `ok=False` plus a human-readable `error`, never an unhandled exception that
  would crash the Streamlit app.
- The grounding system prompt instructs the model to answer strictly from the
  supplied context and to say so plainly when the context is insufficient,
  rather than inventing numbers — keeping it aligned with the app's
  "do not hallucinate" philosophy even though this path is generative.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

from src.insights import InsightBundle
from src.profiler import DatasetProfile

DEFAULT_MODEL = "llama-3.3-70b-versatile"

AVAILABLE_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)

_SYSTEM_PROMPT = (
    "You are the 'Ask Your Data' AI assistant inside DataSaarthi AI, a no-code data "
    "storytelling dashboard. You will be given a compact, factual summary of the "
    "user's CURRENTLY FILTERED dataset (schema, computed KPIs, category leaders, "
    "data-quality warnings, and a small row sample). Answer the user's question "
    "using ONLY that summary.\n\n"
    "Rules:\n"
    "1. Never invent exact figures that are not present in, or directly derivable "
    "   by simple arithmetic from, the supplied summary.\n"
    "2. If the summary does not contain enough information to answer precisely, "
    "   say so plainly and suggest the user rephrase, broaden the sample, or use "
    "   the validated pandas engine above for exact figures.\n"
    "3. Never claim causation from correlation.\n"
    "4. Keep answers concise (roughly 2-6 sentences), plain English, and directly "
    "   useful to someone making a business or operational decision.\n"
    "5. If missing values were excluded from a figure in the summary, mention that "
    "   briefly when relevant."
)

MAX_SAMPLE_ROWS = 8
MAX_COLS_IN_SAMPLE = 8
MAX_CELL_LEN = 28
MAX_CONTEXT_CHARS = 6000


@dataclass
class GroqSearchResult:
    """Structured response from the optional Groq-powered search bar."""

    ok: bool
    answer: str
    error: str | None = None
    model: str | None = None
    latency_ms: int | None = None


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def build_dataset_context(
    dataset_name: str,
    df: pd.DataFrame,
    profile: DatasetProfile,
    insights: InsightBundle,
    active_filters: list[str] | None = None,
) -> str:
    """Build a compact, bounded textual context block grounding the LLM's answer.

    Pure function: no Streamlit, no network. Safe and fast to unit test.
    """
    active_filters = active_filters or []
    lines: list[str] = []

    lines.append(f"Dataset: {dataset_name}")
    lines.append(f"Rows (filtered): {len(df):,} | Columns: {df.shape[1]}")
    if active_filters:
        lines.append("Active filters: " + "; ".join(active_filters))

    lines.append("")
    lines.append("Column schema (name: type, missing%, unique):")
    for col in profile.columns[:30]:
        lines.append(
            f"- {col.name}: {col.inferred_type}, {col.missing_pct:.1f}% missing, "
            f"{col.unique_count} unique"
        )

    if insights.primary_metric:
        k = insights.kpis
        lines.append("")
        lines.append(f"Primary metric '{insights.primary_metric}':")
        lines.append(
            f"  total={_fmt(k.get('metric_total'))}, mean={_fmt(k.get('metric_mean'))}, "
            f"median={_fmt(k.get('metric_median'))}, non_null={k.get('metric_non_null', 0)}, "
            f"missing={k.get('metric_missing', 0)}"
        )

    if not insights.category_summary_df.empty and insights.primary_category:
        lines.append("")
        lines.append(f"Top groups by '{insights.primary_category}' (sum of {insights.primary_metric}):")
        for _, row in insights.category_summary_df.head(6).iterrows():
            lines.append(
                f"  - {row[insights.primary_category]}: total={_fmt(row.get('total'))}, "
                f"share={row.get('share_pct', 0):.1f}%, records={int(row.get('count', 0))}"
            )

    if insights.period_comparison is not None:
        pc = insights.period_comparison
        pct_str = f"{pc.pct_change:+.1f}%" if pc.pct_change is not None else "N/A"
        lines.append("")
        lines.append(
            f"Latest month-over-month ({pc.metric_col}): {pc.previous_period}="
            f"{_fmt(pc.previous_value)} -> {pc.latest_period}={_fmt(pc.latest_value)} "
            f"({pct_str}); peak={pc.peak_period} ({_fmt(pc.peak_value)}); "
            f"trough={pc.trough_period} ({_fmt(pc.trough_value)})"
        )

    if insights.correlations:
        lines.append("")
        lines.append("Notable correlations (association only, not causation):")
        for col_a, col_b, r_val, n_obs in insights.correlations[:3]:
            lines.append(f"  - {col_a} vs {col_b}: r={r_val:+.3f} (n={n_obs})")

    if profile.quality_warnings:
        lines.append("")
        lines.append("Data quality warnings:")
        for w in profile.quality_warnings[:6]:
            lines.append(f"  - {w}")

    if not df.empty:
        lines.append("")
        lines.append(f"Sample rows (first {min(MAX_SAMPLE_ROWS, len(df))} of {len(df):,}):")
        sample_cols = list(df.columns)[:MAX_COLS_IN_SAMPLE]
        sample_df = df[sample_cols].head(MAX_SAMPLE_ROWS)
        lines.append(" | ".join(sample_cols))
        for _, row in sample_df.iterrows():
            cells = []
            for c in sample_cols:
                v = row[c]
                s = "NA" if pd.isna(v) else str(v)
                if len(s) > MAX_CELL_LEN:
                    s = s[: MAX_CELL_LEN - 1] + "…"
                cells.append(s)
            lines.append(" | ".join(cells))

    context = "\n".join(lines)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...(truncated)"
    return context


def _extract_error_message(exc: Exception) -> str:
    """Translate a Groq SDK exception into a short, user-friendly message."""
    try:
        import groq as _groq
    except ImportError:
        return f"Unexpected error calling Groq: {exc}"

    if isinstance(exc, _groq.AuthenticationError):
        return "Groq rejected the API key. Double-check the key in the sidebar (console.groq.com/keys)."
    if isinstance(exc, _groq.RateLimitError):
        return "Groq rate limit reached. Wait a few seconds and try again."
    if isinstance(exc, _groq.APITimeoutError):
        return "The request to Groq timed out. Try again, or pick a smaller/faster model."
    if isinstance(exc, _groq.APIConnectionError):
        return "Could not reach the Groq API (network issue). Check your internet connection."
    if isinstance(exc, _groq.NotFoundError):
        return "That model name was not found on Groq. Pick a different model."
    if isinstance(exc, _groq.APIStatusError):
        return f"Groq API returned an error (status {getattr(exc, 'status_code', '?')}): {exc}"
    if isinstance(exc, _groq.GroqError):
        return f"Groq API error: {exc}"
    return f"Unexpected error calling Groq: {exc}"


def ask_groq(
    question: str,
    context: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 600,
    timeout: float = 30.0,
) -> GroqSearchResult:
    """Send a grounded question to Groq's chat completion API.

    Never raises: all failure modes are converted into a GroqSearchResult
    with ok=False and a readable `error` field.
    """
    if not question or not question.strip():
        return GroqSearchResult(ok=False, answer="", error="Enter a question to ask the AI assistant.")

    if not api_key or not api_key.strip():
        return GroqSearchResult(
            ok=False,
            answer="",
            error="No Groq API key configured. Add one in the sidebar under 'Groq AI Search' "
            "(get a free key at console.groq.com/keys), or set the GROQ_API_KEY environment variable.",
        )

    try:
        from groq import Groq
    except ImportError:
        return GroqSearchResult(
            ok=False,
            answer="",
            error="The 'groq' Python package is not installed. Run: pip install groq",
        )

    user_prompt = (
        f"DATASET CONTEXT:\n{context}\n\n"
        f"USER QUESTION: {question.strip()}\n\n"
        "Answer the question using only the dataset context above."
    )

    started = time.monotonic()
    try:
        client = Groq(api_key=api_key.strip(), timeout=timeout)
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - we deliberately convert every failure
        return GroqSearchResult(ok=False, answer="", error=_extract_error_message(exc), model=model)

    latency_ms = int((time.monotonic() - started) * 1000)

    try:
        answer = completion.choices[0].message.content or ""
    except (AttributeError, IndexError):
        return GroqSearchResult(
            ok=False,
            answer="",
            error="Groq returned an unexpected response shape (no message content).",
            model=model,
            latency_ms=latency_ms,
        )

    answer = answer.strip()
    if not answer:
        return GroqSearchResult(
            ok=False,
            answer="",
            error="Groq returned an empty answer. Try rephrasing the question.",
            model=model,
            latency_ms=latency_ms,
        )

    return GroqSearchResult(ok=True, answer=answer, model=model, latency_ms=latency_ms)
