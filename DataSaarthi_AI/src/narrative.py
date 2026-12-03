"""Evidence-backed written narrative generator for DataSaarthi AI.

Every numeric claim is computed directly from the active filtered DataFrame,
with explicit filter scope, comparison periods, and data limitations.
Never invents causation or unsupported claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.insights import InsightBundle
from src.profiler import DatasetProfile


@dataclass
class NarrativeReport:
    """Structured evidence-backed data story."""

    headline: str
    scope_note: str
    executive_bullets: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the narrative as clean Markdown."""
        lines = [f"### {self.headline}", "", f"**Scope:** {self.scope_note}", "", "**Key Findings**"]
        for bullet in self.executive_bullets:
            lines.append(f"- {bullet}")
        lines.append("")
        lines.append("**Data Limitations & Caveats**")
        for lim in self.limitations:
            lines.append(f"- {lim}")
        return "\n".join(lines)


def build_narrative(
    dataset_name: str,
    filtered_df: pd.DataFrame,
    total_unfiltered_rows: int,
    profile: DatasetProfile,
    insights: InsightBundle,
    active_filters: list[str] | None = None,
    is_synthetic: bool = False,
) -> NarrativeReport:
    """Construct an evidence-backed written summary strictly from calculated values."""
    active_filters = active_filters or []
    filtered_rows = len(filtered_df)

    if active_filters:
        scope_note = (
            f"Analyzing {filtered_rows:,} of {total_unfiltered_rows:,} total rows "
            f"({filtered_rows / max(total_unfiltered_rows, 1) * 100:.1f}%) after filters: "
            + "; ".join(active_filters)
            + "."
        )
    else:
        scope_note = (
            f"Analyzing all {filtered_rows:,} rows across {profile.col_count} columns (no active filters)."
        )

    if filtered_rows == 0:
        return NarrativeReport(
            headline=f"{dataset_name}: No Matching Records",
            scope_note=scope_note,
            executive_bullets=["No records match the current filter combination."],
            limitations=["Reset or broaden sidebar filters to generate findings."],
        )

    metric = insights.primary_metric
    cat = insights.primary_category
    bullets: list[str] = []

    # Headline
    if metric and insights.kpis.get("metric_total") is not None:
        total_v = insights.kpis["metric_total"]
        headline = f"{dataset_name}: {metric.replace('_', ' ').title()} Totals {total_v:,.2f} Across {filtered_rows:,} Rows"
    else:
        headline = f"{dataset_name}: Profile of {filtered_rows:,} Records Across {profile.col_count} Columns"

    # Bullet 1: Core metric summary
    if metric and insights.kpis.get("metric_total") is not None:
        non_null_n = insights.kpis["metric_non_null"]
        miss_n = insights.kpis["metric_missing"]
        bullets.append(
            f"**Primary Metric ({metric}):** Sum is {insights.kpis['metric_total']:,.2f} across {non_null_n:,} "
            f"non-null records (mean {insights.kpis['metric_mean']:,.2f}, median {insights.kpis['metric_median']:,.2f}; "
            f"{miss_n} missing value(s) excluded)."
        )

    # Bullet 2: Category leaders
    if not insights.category_summary_df.empty and cat and metric:
        top_r = insights.category_summary_df.iloc[0]
        bot_r = insights.category_summary_df.iloc[-1]
        if len(insights.category_summary_df) >= 2:
            bullets.append(
                f"**Category Performance ({cat}):** '{top_r[cat]}' leads with {top_r['total']:,.2f} "
                f"({top_r['share_pct']:.1f}% of non-null total), while '{bot_r[cat]}' is lowest at "
                f"{bot_r['total']:,.2f} ({bot_r['share_pct']:.1f}% share)."
            )
        else:
            bullets.append(
                f"**Category Performance ({cat}):** Only '{top_r[cat]}' is present in the filtered view "
                f"with {top_r['total']:,.2f} across {int(top_r['count'])} records."
            )

    # Bullet 3: Period-over-period trend
    if insights.period_comparison is not None:
        pc = insights.period_comparison
        pct_str = f"{pc.pct_change:+.1f}%" if pc.pct_change is not None else "N/A"
        bullets.append(
            f"**Period-over-Period Trend ({pc.latest_period} vs. {pc.previous_period}):** "
            f"Monthly {pc.metric_col} moved from {pc.previous_value:,.2f} to {pc.latest_value:,.2f} "
            f"({pc.abs_change:+,.2f} / {pct_str}). Peak month was {pc.peak_period} ({pc.peak_value:,.2f}) "
            f"and lowest month was {pc.trough_period} ({pc.trough_value:,.2f})."
        )

    # Bullet 4: Correlation if valid
    if insights.correlations:
        col_a, col_b, r_val, n_obs = insights.correlations[0]
        bullets.append(
            f"**Observed Association:** '{col_a}' and '{col_b}' show a Pearson correlation of "
            f"r = {r_val:+.3f} across {n_obs:,} overlapping non-null rows (association only, not causation)."
        )

    # Limitations & Data Caveats
    limitations: list[str] = []
    if is_synthetic:
        limitations.append(
            "This is a built-in synthetic demo dataset created for reproducible testing and demonstration, not live organizational data."
        )
    if profile.total_missing_cells > 0:
        limitations.append(
            f"{profile.total_missing_cells} missing cell(s) ({profile.total_missing_pct:.1f}% of cells) are preserved as missing and excluded from averages/totals rather than replaced with zero."
        )
    if profile.duplicate_rows > 0:
        limitations.append(
            f"{profile.duplicate_rows} exact duplicate row(s) exist in the current view and are included in totals unless deduplicated upstream."
        )
    outlier_cols = [f"{c.name} ({c.outlier_count})" for c in profile.columns if c.outlier_count > 0]
    if outlier_cols:
        limitations.append(
            f"Potential IQR outliers detected in: {', '.join(outlier_cols)}. Extreme values can pull averages above or below medians."
        )
    susp_notes = [
        f"{c.name}: {', '.join(c.suspicious_notes)}"
        for c in profile.columns
        if c.suspicious_notes
    ]
    if susp_notes:
        limitations.append("Flagged anomalies: " + "; ".join(susp_notes[:3]) + ".")
    limitations.append(
        "All findings are purely descriptive statistics from the uploaded table; no causal relationships are inferred."
    )

    return NarrativeReport(
        headline=headline,
        scope_note=scope_note,
        executive_bullets=bullets,
        limitations=limitations,
    )
