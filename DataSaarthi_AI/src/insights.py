"""Deterministic insight generation for DataSaarthi AI.

Every insight is computed directly from the active filtered DataFrame:
totals, averages, medians, top/bottom categories, distributions, time trends,
period-over-period changes, outliers, and valid numeric correlations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.charts import pick_primary_category, pick_primary_date, pick_primary_metric
from src.profiler import DatasetProfile, parse_date_column


@dataclass
class InsightItem:
    """Single deterministic, evidence-backed insight."""

    category: str  # Overview | Leaders | Trend | Distribution | Outliers | Correlation
    title: str
    detail: str
    evidence: str = ""


@dataclass
class PeriodComparison:
    """Latest period vs. previous period comparison."""

    date_col: str
    metric_col: str
    latest_period: str
    previous_period: str
    latest_value: float
    previous_value: float
    abs_change: float
    pct_change: float | None
    peak_period: str
    peak_value: float
    trough_period: str
    trough_value: float
    monthly_df: pd.DataFrame


@dataclass
class InsightBundle:
    """Complete bundle of computed KPIs, insights, and supporting tables."""

    primary_metric: str | None
    primary_category: str | None
    primary_date: str | None
    kpis: dict[str, Any]
    insights: list[InsightItem] = field(default_factory=list)
    period_comparison: PeriodComparison | None = None
    category_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    correlations: list[tuple[str, str, float, int]] = field(default_factory=list)


def compute_period_comparison(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    agg: str = "sum",
) -> PeriodComparison | None:
    """Compute monthly totals/averages and latest period-over-period change."""
    if df.empty or date_col not in df.columns or metric_col not in df.columns:
        return None

    parsed = parse_date_column(df, date_col)
    valid = df.assign(_dt=parsed).dropna(subset=["_dt", metric_col])
    if valid.empty:
        return None

    valid["_period"] = valid["_dt"].dt.to_period("M").astype(str)
    agg_func = agg if agg in ("sum", "mean", "median") else "sum"
    monthly = (
        valid.groupby("_period", as_index=False)[metric_col]
        .agg(agg_func)
        .rename(columns={"_period": "period", metric_col: "value"})
        .sort_values("period")
        .reset_index(drop=True)
    )
    if len(monthly) < 2:
        return None

    monthly["prev_value"] = monthly["value"].shift(1)
    monthly["abs_change"] = monthly["value"] - monthly["prev_value"]
    monthly["pct_change"] = np.where(
        monthly["prev_value"].abs() > 1e-9,
        (monthly["abs_change"] / monthly["prev_value"].abs()) * 100.0,
        np.nan,
    )

    latest = monthly.iloc[-1]
    prev = monthly.iloc[-2]
    peak_row = monthly.loc[monthly["value"].idxmax()]
    trough_row = monthly.loc[monthly["value"].idxmin()]

    latest_val = float(latest["value"])
    prev_val = float(prev["value"])
    abs_chg = latest_val - prev_val
    pct_chg = (abs_chg / abs(prev_val) * 100.0) if abs(prev_val) > 1e-9 else None

    return PeriodComparison(
        date_col=date_col,
        metric_col=metric_col,
        latest_period=str(latest["period"]),
        previous_period=str(prev["period"]),
        latest_value=latest_val,
        previous_value=prev_val,
        abs_change=abs_chg,
        pct_change=pct_chg,
        peak_period=str(peak_row["period"]),
        peak_value=float(peak_row["value"]),
        trough_period=str(trough_row["period"]),
        trough_value=float(trough_row["value"]),
        monthly_df=monthly,
    )


def compute_valid_correlations(
    df: pd.DataFrame,
    numeric_cols: list[str],
    min_overlap: int = 10,
    min_abs_r: float = 0.45,
) -> list[tuple[str, str, float, int]]:
    """Return strong numeric pairs (col_a, col_b, pearson_r, n_overlap)."""
    results: list[tuple[str, str, float, int]] = []
    cols = [c for c in numeric_cols if c in df.columns]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            pair = df[[a, b]].dropna()
            if len(pair) < min_overlap:
                continue
            if pair[a].std(ddof=1) == 0 or pair[b].std(ddof=1) == 0:
                continue
            r = float(pair[a].corr(pair[b]))
            if pd.notna(r) and abs(r) >= min_abs_r:
                results.append((a, b, round(r, 3), int(len(pair))))
    results.sort(key=lambda item: abs(item[2]), reverse=True)
    return results


def generate_insights(
    df: pd.DataFrame,
    profile: DatasetProfile,
    primary_metric: str | None = None,
    primary_category: str | None = None,
) -> InsightBundle:
    """Generate deterministic KPIs and insights from the active DataFrame."""
    metric = primary_metric if (primary_metric and primary_metric in df.columns) else pick_primary_metric(profile)
    category = (
        primary_category
        if (primary_category and primary_category in df.columns)
        else pick_primary_category(profile)
    )
    date_col = pick_primary_date(profile)

    kpis: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_pct": round(profile.total_missing_pct, 1),
        "duplicates": int(profile.duplicate_rows),
        "primary_metric": metric,
        "metric_total": None,
        "metric_mean": None,
        "metric_median": None,
        "metric_non_null": 0,
        "metric_missing": 0,
    }
    insights: list[InsightItem] = []
    category_summary_df = pd.DataFrame()
    period_comp: PeriodComparison | None = None

    if df.empty:
        return InsightBundle(
            primary_metric=metric,
            primary_category=category,
            primary_date=date_col,
            kpis=kpis,
            insights=[
                InsightItem(
                    category="Overview",
                    title="No rows match current filters",
                    detail="Adjust or reset sidebar filters to inspect data and generate insights.",
                )
            ],
        )

    # 1. Metric totals, averages, and distribution
    if metric and pd.api.types.is_numeric_dtype(df[metric]):
        s = df[metric]
        clean = s.dropna()
        missing_n = int(s.isna().sum())
        non_null_n = int(len(clean))
        kpis["metric_non_null"] = non_null_n
        kpis["metric_missing"] = missing_n

        if non_null_n > 0:
            total_val = float(clean.sum())
            mean_val = float(clean.mean())
            median_val = float(clean.median())
            min_val = float(clean.min())
            max_val = float(clean.max())
            kpis["metric_total"] = total_val
            kpis["metric_mean"] = mean_val
            kpis["metric_median"] = median_val

            insights.append(
                InsightItem(
                    category="Overview",
                    title=f"{metric.replace('_', ' ').title()} Totals & Central Tendency",
                    detail=(
                        f"Total {metric} is {total_val:,.2f} across {non_null_n:,} non-null records "
                        f"(mean {mean_val:,.2f}, median {median_val:,.2f}, range {min_val:,.2f} to {max_val:,.2f})."
                    ),
                    evidence=f"{missing_n} missing value(s) excluded from calculation." if missing_n else "No missing values in this column.",
                )
            )

            # Distribution skewness check
            if non_null_n >= 10 and clean.std(ddof=1) > 0:
                skew = float(clean.skew())
                if abs(skew) >= 1.0:
                    direction = "right-skewed (high-end tail)" if skew > 0 else "left-skewed (low-end tail)"
                    insights.append(
                        InsightItem(
                            category="Distribution",
                            title=f"{metric.replace('_', ' ').title()} Distribution Is Skewed",
                            detail=(
                                f"Values in '{metric}' are {direction} (skewness {skew:.2f}); "
                                f"median ({median_val:,.2f}) may better represent a typical record than mean ({mean_val:,.2f})."
                            ),
                            evidence=f"Computed on {non_null_n:,} non-null rows.",
                        )
                    )

    # 2. Top and bottom categories
    if category and metric and pd.api.types.is_numeric_dtype(df[metric]):
        valid_cat = df[[category, metric]].dropna(subset=[category, metric])
        if not valid_cat.empty:
            grouped = (
                valid_cat.groupby(category, as_index=False)[metric]
                .agg(total="sum", average="mean", count="count")
                .sort_values("total", ascending=False)
                .reset_index(drop=True)
            )
            grand_total = float(grouped["total"].sum())
            grouped["share_pct"] = (
                (grouped["total"] / grand_total * 100.0).round(1) if abs(grand_total) > 1e-9 else 0.0
            )
            category_summary_df = grouped

            top_row = grouped.iloc[0]
            bottom_row = grouped.iloc[-1]
            insights.append(
                InsightItem(
                    category="Leaders",
                    title=f"Top {category.replace('_', ' ').title()}: {top_row[category]}",
                    detail=(
                        f"'{top_row[category]}' leads {metric} with a total of {top_row['total']:,.2f} "
                        f"({top_row['share_pct']:.1f}% share across {int(top_row['count'])} records; "
                        f"avg {top_row['average']:,.2f})."
                    ),
                    evidence=f"Ranked by sum of non-null '{metric}'.",
                )
            )
            if len(grouped) >= 2:
                insights.append(
                    InsightItem(
                        category="Leaders",
                        title=f"Lowest {category.replace('_', ' ').title()}: {bottom_row[category]}",
                        detail=(
                            f"'{bottom_row[category]}' ranks lowest with {bottom_row['total']:,.2f} "
                            f"({bottom_row['share_pct']:.1f}% share across {int(bottom_row['count'])} records; "
                            f"avg {bottom_row['average']:,.2f})."
                        ),
                        evidence=f"Gap vs. top category: {top_row['total'] - bottom_row['total']:,.2f}.",
                    )
                )

    # 3. Time trend & period-over-period change
    if date_col and metric and pd.api.types.is_numeric_dtype(df[metric]):
        period_comp = compute_period_comparison(df, date_col, metric, agg="sum")
        if period_comp is not None:
            pct_str = f"{period_comp.pct_change:+.1f}%" if period_comp.pct_change is not None else "N/A"
            direction = "increased" if period_comp.abs_change >= 0 else "decreased"
            insights.append(
                InsightItem(
                    category="Trend",
                    title=f"Latest Month-over-Month Change ({period_comp.latest_period} vs. {period_comp.previous_period})",
                    detail=(
                        f"Total {metric} {direction} by {abs(period_comp.abs_change):,.2f} ({pct_str}), "
                        f"from {period_comp.previous_value:,.2f} in {period_comp.previous_period} "
                        f"to {period_comp.latest_value:,.2f} in {period_comp.latest_period}. "
                        f"Peak month: {period_comp.peak_period} ({period_comp.peak_value:,.2f}); "
                        f"lowest month: {period_comp.trough_period} ({period_comp.trough_value:,.2f})."
                    ),
                    evidence=f"Aggregated monthly across {len(period_comp.monthly_df)} period(s) using '{date_col}'.",
                )
            )

    # 4. Outliers from profile
    outlier_cols = [c for c in profile.columns if c.outlier_count > 0]
    for col_prof in outlier_cols[:2]:
        col_vals = df[col_prof.name].dropna()
        low_b, high_b = col_prof.outlier_bounds or (0.0, 0.0)
        extremes = col_vals[(col_vals < low_b) | (col_vals > high_b)]
        sample_ext = ", ".join(f"{float(v):,.2f}" for v in extremes.head(3).tolist())
        insights.append(
            InsightItem(
                category="Outliers",
                title=f"Possible Outliers in '{col_prof.name}'",
                detail=(
                    f"Detected {col_prof.outlier_count} value(s) outside the IQR range "
                    f"[{low_b:,.2f}, {high_b:,.2f}] (e.g., {sample_ext})."
                ),
                evidence="IQR rule (Q1 - 1.5*IQR to Q3 + 1.5*IQR) on non-null values.",
            )
        )

    # 5. Valid numeric correlations
    non_const_nums = [c for c in profile.numeric_cols if c not in profile.constant_cols]
    correlations = compute_valid_correlations(df, non_const_nums)
    for col_a, col_b, r_val, n_obs in correlations[:2]:
        strength = "strong" if abs(r_val) >= 0.7 else "moderate"
        sign_word = "positive" if r_val > 0 else "negative"
        insights.append(
            InsightItem(
                category="Correlation",
                title=f"{strength.title()} {sign_word.title()} Correlation: {col_a} & {col_b}",
                detail=(
                    f"Pearson r = {r_val:+.3f} across {n_obs:,} overlapping non-null rows. "
                    f"Note: correlation indicates statistical association, not causation."
                ),
                evidence="Computed only on pairs with >= 10 non-null observations.",
            )
        )

    return InsightBundle(
        primary_metric=metric,
        primary_category=category,
        primary_date=date_col,
        kpis=kpis,
        insights=insights,
        period_comparison=period_comp,
        category_summary_df=category_summary_df,
        correlations=correlations,
    )
