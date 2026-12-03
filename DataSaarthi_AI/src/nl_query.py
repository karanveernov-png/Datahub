"""Rule-based natural-language question parser mapped to validated pandas operations.

Supports common analytical queries (top/bottom N, averages, totals, medians,
monthly/period-over-period changes, missing values, category comparisons, row counts)
and clearly refuses unsupported questions instead of inventing results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.charts import pick_primary_category, pick_primary_date, pick_primary_metric
from src.insights import compute_period_comparison
from src.profiler import DatasetProfile

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "fifteen": 15, "twenty": 20,
}

COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("sales", "income", "earnings", "turnover", "revenue"),
    "sales": ("revenue", "sales", "turnover"),
    "attendees": ("attendance", "attendees", "participants", "turnout", "students"),
    "club_name": ("club", "clubs", "society", "organization"),
    "product": ("product", "products", "item", "items", "sku"),
    "region": ("region", "regions", "area", "territory"),
    "channel": ("channel", "channels"),
    "units_sold": ("units", "quantity", "volume", "units sold"),
    "feedback_score": ("feedback", "rating", "score"),
    "discount_pct": ("discount", "discounts"),
}


@dataclass
class NLQueryResult:
    """Structured response from a validated pandas NL query."""

    supported: bool
    intent: str
    answer: str
    operation_description: str
    result_df: pd.DataFrame | None = None
    suggestions: list[str] = field(default_factory=list)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def _extract_limit(query_norm: str, default: int = 5) -> int:
    """Extract top/bottom N integer from digits or English number words."""
    match = re.search(r"\b(?:top|bottom|first|last|best|worst)\s+(\d+)\b", query_norm)
    if match:
        return max(1, min(50, int(match.group(1))))
    for word, val in NUMBER_WORDS.items():
        if re.search(rf"\b(?:top|bottom|first|last|best|worst)\s+{word}\b", query_norm):
            return val
    return default


def _match_column(query_norm: str, candidates: list[str]) -> str | None:
    """Match a column name from the user query using exact, token, and synonym matching."""
    if not candidates:
        return None

    # 1. Exact column name or space-normalized column name
    for col in sorted(candidates, key=len, reverse=True):
        col_spaced = col.lower().replace("_", " ")
        if re.search(rf"\b{re.escape(col_spaced)}\b", query_norm) or re.search(
            rf"\b{re.escape(col.lower())}\b", query_norm
        ):
            return col

    # 2. Singular/plural stem match
    for col in sorted(candidates, key=len, reverse=True):
        col_spaced = col.lower().replace("_", " ")
        stem = col_spaced.rstrip("s")
        if len(stem) >= 3 and re.search(rf"\b{re.escape(stem)}s?\b", query_norm):
            return col

    # 3. Domain synonyms
    for col in candidates:
        col_lower = col.lower()
        for key, syns in COLUMN_SYNONYMS.items():
            if key in col_lower or col_lower in syns:
                for syn in syns:
                    if re.search(rf"\b{re.escape(syn)}\b", query_norm):
                        return col

    return None


def example_questions(profile: DatasetProfile) -> list[str]:
    """Generate dataset-specific example questions the parser reliably supports."""
    metric = pick_primary_metric(profile) or "value"
    cat = pick_primary_category(profile) or "category"
    metric_label = metric.replace("_", " ")
    cat_label = cat.replace("_", " ")
    examples = [
        f"Top 5 {cat_label} by {metric_label}",
        f"Average {metric_label}",
        f"Compare {metric_label} by {cat_label}",
        "Which columns have missing values?",
    ]
    if profile.date_cols:
        examples.insert(2, f"Monthly change in {metric_label}")
    return examples


def answer_question(
    question: str,
    df: pd.DataFrame,
    profile: DatasetProfile,
) -> NLQueryResult:
    """Parse a natural-language question and execute a validated pandas operation."""
    suggestions = example_questions(profile)
    if not question or not question.strip():
        return NLQueryResult(
            supported=False,
            intent="empty",
            answer="Enter a question above to query the currently filtered dataset.",
            operation_description="No operation executed.",
            suggestions=suggestions,
        )

    if df.empty:
        return NLQueryResult(
            supported=False,
            intent="empty_data",
            answer="The currently filtered dataset has 0 rows. Reset filters to run questions.",
            operation_description="No operation executed on empty DataFrame.",
            suggestions=suggestions,
        )

    q_norm = _normalize(question)
    metric_col = _match_column(q_norm, profile.numeric_cols) or pick_primary_metric(profile)
    cat_candidates = profile.categorical_cols + profile.boolean_cols
    cat_col = _match_column(q_norm, cat_candidates) or pick_primary_category(profile)
    date_col = _match_column(q_norm, profile.date_cols) or pick_primary_date(profile)

    # Intent 1: Missing values / data quality
    if any(k in q_norm for k in ("missing", "null", "nan", "empty", "blank", "duplicate", "quality")):
        missing_rows = []
        for c in profile.columns:
            if c.missing_count > 0:
                missing_rows.append(
                    {
                        "column": c.name,
                        "missing_count": c.missing_count,
                        "missing_pct": round(c.missing_pct, 1),
                    }
                )
        res_df = pd.DataFrame(missing_rows) if missing_rows else pd.DataFrame(
            [{"column": "None", "missing_count": 0, "missing_pct": 0.0}]
        )
        if missing_rows:
            summary_parts = [
                f"{r['column']} ({r['missing_count']} / {r['missing_pct']}%)" for r in missing_rows
            ]
            ans = (
                f"Found {profile.total_missing_cells} missing cell(s) across {len(missing_rows)} column(s): "
                f"{', '.join(summary_parts)}. Exact duplicate rows: {profile.duplicate_rows}."
            )
        else:
            ans = (
                f"There are no missing values in the current filtered view ({profile.row_count:,} rows). "
                f"Exact duplicate rows: {profile.duplicate_rows}."
            )
        return NLQueryResult(
            supported=True,
            intent="missing_values",
            answer=ans,
            operation_description="df.isna().sum() and df.duplicated().sum() on filtered dataset.",
            result_df=res_df,
            suggestions=suggestions,
        )

    # Intent 2: Monthly / Period-over-period change
    if any(k in q_norm for k in ("monthly", "month over month", "mom", "period over period", "by month", "over time")):
        if not date_col or not metric_col:
            return NLQueryResult(
                supported=False,
                intent="monthly_change",
                answer="A valid date column and numeric metric are required to calculate monthly changes.",
                operation_description="Checked profile for date + numeric columns.",
                suggestions=suggestions,
            )
        agg = "mean" if any(w in q_norm for w in ("average", "avg", "mean")) else "sum"
        comp = compute_period_comparison(df, date_col, metric_col, agg=agg)
        if comp is None:
            return NLQueryResult(
                supported=False,
                intent="monthly_change",
                answer=f"At least 2 distinct months in '{date_col}' are needed to compute period-over-period change.",
                operation_description=f"Monthly grouping on '{date_col}' produced fewer than 2 periods.",
                suggestions=suggestions,
            )
        pct_str = f"{comp.pct_change:+.1f}%" if comp.pct_change is not None else "N/A"
        ans = (
            f"Monthly {agg} of '{metric_col}' changed by {comp.abs_change:+,.2f} ({pct_str}) "
            f"from {comp.previous_period} ({comp.previous_value:,.2f}) to {comp.latest_period} ({comp.latest_value:,.2f}). "
            f"Highest month: {comp.peak_period} ({comp.peak_value:,.2f}); lowest: {comp.trough_period} ({comp.trough_value:,.2f})."
        )
        display_df = comp.monthly_df[["period", "value", "abs_change", "pct_change"]].copy()
        display_df.columns = ["Month", f"{metric_col} ({agg})", "Change", "Change %"]
        return NLQueryResult(
            supported=True,
            intent="monthly_change",
            answer=ans,
            operation_description=f"Grouped '{metric_col}' by month of '{date_col}' using {agg}, then computed MoM diff & pct_change.",
            result_df=display_df,
            suggestions=suggestions,
        )

    # Intent 3: Top N / Bottom N
    if re.search(r"\b(top|bottom|best|worst|highest|lowest)\b", q_norm):
        if not cat_col or not metric_col:
            return NLQueryResult(
                supported=False,
                intent="top_bottom",
                answer="Top/bottom ranking requires both a categorical column and a numeric metric.",
                operation_description="Checked profile for categorical + numeric columns.",
                suggestions=suggestions,
            )
        is_bottom = bool(re.search(r"\b(bottom|worst|lowest)\b", q_norm))
        limit = _extract_limit(q_norm, default=5)
        agg = "mean" if any(w in q_norm for w in ("average", "avg", "mean")) else "sum"
        valid = df[[cat_col, metric_col]].dropna(subset=[cat_col, metric_col])
        if valid.empty:
            return NLQueryResult(
                supported=False,
                intent="top_bottom",
                answer=f"No non-null rows exist for '{cat_col}' and '{metric_col}'.",
                operation_description="Filtered non-null rows returned empty.",
                suggestions=suggestions,
            )
        grouped = (
            valid.groupby(cat_col, as_index=False)[metric_col]
            .agg(value=agg, records="count")
            .sort_values("value", ascending=is_bottom)
            .head(limit)
            .reset_index(drop=True)
        )
        direction_word = "Bottom" if is_bottom else "Top"
        top_items = ", ".join(
            f"{row[cat_col]} ({row['value']:,.2f})" for _, row in grouped.iterrows()
        )
        ans = f"{direction_word} {len(grouped)} {cat_col} by {agg} of {metric_col}: {top_items}."
        grouped.columns = [cat_col, f"{metric_col} ({agg})", "records"]
        return NLQueryResult(
            supported=True,
            intent="top_bottom",
            answer=ans,
            operation_description=f"df.dropna(subset=['{cat_col}', '{metric_col}']).groupby('{cat_col}')['{metric_col}'].{agg}().sort_values(ascending={is_bottom}).head({limit})",
            result_df=grouped,
            suggestions=suggestions,
        )

    # Intent 4: Category comparisons (including "X vs Y" or "compare ... by ...")
    if any(k in q_norm for k in ("compare", "comparison", " vs ", "versus", "breakdown", "across", "by ")):
        if cat_col and metric_col:
            valid = df[[cat_col, metric_col]].dropna(subset=[cat_col, metric_col])
            grouped = (
                valid.groupby(cat_col, as_index=False)[metric_col]
                .agg(total="sum", average="mean", median="median", records="count")
                .sort_values("total", ascending=False)
                .reset_index(drop=True)
            )
            # Check if specific category values were mentioned (e.g., "North vs South")
            mentioned_vals = [
                val for val in grouped[cat_col].astype(str).tolist()
                if val.lower() in q_norm
            ]
            if len(mentioned_vals) >= 2:
                grouped = grouped[grouped[cat_col].astype(str).isin(mentioned_vals)].reset_index(drop=True)

            if not grouped.empty:
                leader = grouped.iloc[0]
                trailer = grouped.iloc[-1]
                ans = (
                    f"Across {len(grouped)} {cat_col} group(s), '{leader[cat_col]}' has the highest total "
                    f"{metric_col} ({leader['total']:,.2f}, avg {leader['average']:,.2f}), while "
                    f"'{trailer[cat_col]}' is lowest ({trailer['total']:,.2f}, avg {trailer['average']:,.2f})."
                )
                return NLQueryResult(
                    supported=True,
                    intent="category_comparison",
                    answer=ans,
                    operation_description=f"df.dropna(subset=['{cat_col}', '{metric_col}']).groupby('{cat_col}')['{metric_col}'].agg(['sum', 'mean', 'median', 'count'])",
                    result_df=grouped,
                    suggestions=suggestions,
                )

    # Intent 5: Aggregate statistics (average, mean, total, sum, median, min, max)
    agg_map = {
        "average": "mean", "avg": "mean", "mean": "mean",
        "total": "sum", "sum": "sum",
        "median": "median",
        "minimum": "min", "min": "min",
        "maximum": "max", "max": "max",
    }
    matched_agg_word = next((w for w in agg_map if re.search(rf"\b{w}\b", q_norm)), None)
    if matched_agg_word and metric_col and metric_col in df.columns:
        agg_func = agg_map[matched_agg_word]
        s = df[metric_col]
        clean = s.dropna()
        missing_n = int(s.isna().sum())
        if clean.empty:
            return NLQueryResult(
                supported=False,
                intent="aggregate_metric",
                answer=f"Column '{metric_col}' has no non-null values in the filtered dataset.",
                operation_description=f"df['{metric_col}'].dropna() is empty.",
                suggestions=suggestions,
            )
        val = float(getattr(clean, agg_func)())
        miss_note = f" ({missing_n} missing value(s) excluded)" if missing_n else ""
        ans = f"The {matched_agg_word} of '{metric_col}' is {val:,.2f} across {len(clean):,} non-null rows{miss_note}."
        res_df = pd.DataFrame(
            [
                {
                    "metric": metric_col,
                    "operation": agg_func,
                    "value": round(val, 2),
                    "non_null_rows": len(clean),
                    "missing_excluded": missing_n,
                }
            ]
        )
        return NLQueryResult(
            supported=True,
            intent="aggregate_metric",
            answer=ans,
            operation_description=f"df['{metric_col}'].dropna().{agg_func}()",
            result_df=res_df,
            suggestions=suggestions,
        )

    # Intent 6: Row / record counts
    if any(k in q_norm for k in ("how many rows", "how many records", "row count", "total rows", "how many orders", "how many events")):
        ans = f"The current filtered view contains {len(df):,} rows and {df.shape[1]} columns."
        return NLQueryResult(
            supported=True,
            intent="row_count",
            answer=ans,
            operation_description="len(df) and df.shape[1] on filtered dataset.",
            result_df=pd.DataFrame([{"rows": len(df), "columns": df.shape[1]}]),
            suggestions=suggestions,
        )

    # Unsupported question — honest refusal with helpful guidance
    return NLQueryResult(
        supported=False,
        intent="unsupported",
        answer=(
            "I couldn't map that question to a validated pandas operation on this dataset. "
            "DataSaarthi AI only answers questions backed by deterministic calculations and will not guess or invent results. "
            "Try asking about top/bottom categories, totals or averages, monthly changes, missing values, or category comparisons."
        ),
        operation_description="No operation executed (unsupported query pattern).",
        result_df=None,
        suggestions=suggestions,
    )
