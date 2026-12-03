"""Automatic chart recommendations and Plotly figure builders for DataSaarthi AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.profiler import DatasetProfile, parse_date_column

METRIC_PRIORITY_HINTS = (
    "revenue", "sales", "amount", "profit", "attendees", "attendance",
    "income", "value", "total", "units", "count", "score", "price",
)
CATEGORY_PRIORITY_HINTS = (
    "product", "club", "category", "region", "channel", "segment",
    "department", "event_type", "venue", "type", "status",
)
PALETTE = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#14B8A6"]


@dataclass
class ChartSpec:
    """Specification for a recommended or user-configured chart."""

    chart_type: str  # bar | line | histogram | scatter | box
    x: str | None
    y: str | None
    color: str | None = None
    agg: str = "sum"  # sum | mean | median | count | none
    title: str = ""
    reason: str = ""


def pick_primary_metric(profile: DatasetProfile) -> str | None:
    """Select the most informative non-constant numeric column."""
    candidates = [
        c.name for c in profile.columns
        if c.inferred_type == "numeric" and not c.is_constant and c.non_null_count > 0
    ]
    if not candidates:
        return None
    for hint in METRIC_PRIORITY_HINTS:
        for col in candidates:
            if hint in col.lower():
                return col
    return candidates[0]


def pick_primary_category(profile: DatasetProfile, max_cardinality: int = 20) -> str | None:
    """Select the most informative non-constant categorical column."""
    candidates = [
        c.name for c in profile.columns
        if c.inferred_type == "categorical"
        and not c.is_constant
        and 2 <= c.unique_count <= max_cardinality
    ]
    if not candidates:
        return None
    for hint in CATEGORY_PRIORITY_HINTS:
        for col in candidates:
            if hint in col.lower():
                return col
    return candidates[0]


def pick_primary_date(profile: DatasetProfile) -> str | None:
    """Select the first valid date column."""
    return profile.date_cols[0] if profile.date_cols else None


def recommend_charts(df: pd.DataFrame, profile: DatasetProfile) -> list[ChartSpec]:
    """Recommend appropriate charts based on column types, cardinality, and available data."""
    if df.empty or profile.row_count == 0:
        return []

    recs: list[ChartSpec] = []
    metric = pick_primary_metric(profile)
    category = pick_primary_category(profile, max_cardinality=20)
    date_col = pick_primary_date(profile)

    secondary_cats = [
        c.name for c in profile.columns
        if c.inferred_type == "categorical"
        and not c.is_constant
        and c.name != category
        and 2 <= c.unique_count <= 8
    ]
    secondary_cat = secondary_cats[0] if secondary_cats else None

    numeric_non_const = [
        c.name for c in profile.columns
        if c.inferred_type == "numeric" and not c.is_constant and c.non_null_count > 0
    ]

    # 1. Time trend line chart if date + numeric
    if date_col and metric:
        recs.append(
            ChartSpec(
                chart_type="line",
                x=date_col,
                y=metric,
                color=None,
                agg="sum",
                title=f"Monthly {metric.replace('_', ' ').title()} Trend",
                reason=f"Recommended because '{date_col}' is a date column and '{metric}' is a numeric metric.",
            )
        )

    # 2. Category comparison bar chart
    if category and metric:
        recs.append(
            ChartSpec(
                chart_type="bar",
                x=category,
                y=metric,
                color=secondary_cat,
                agg="sum",
                title=f"{metric.replace('_', ' ').title()} by {category.replace('_', ' ').title()}",
                reason=f"Recommended for comparing '{metric}' across low-cardinality category '{category}'.",
            )
        )
    elif category:
        recs.append(
            ChartSpec(
                chart_type="bar",
                x=category,
                y=None,
                color=None,
                agg="count",
                title=f"Record Count by {category.replace('_', ' ').title()}",
                reason=f"Recommended because '{category}' is categorical and no numeric metric is available.",
            )
        )

    # 3. Numeric distribution histogram
    if metric:
        recs.append(
            ChartSpec(
                chart_type="histogram",
                x=metric,
                y=None,
                color=None,
                agg="none",
                title=f"Distribution of {metric.replace('_', ' ').title()}",
                reason=f"Shows spread, skewness, and potential outliers in '{metric}'.",
            )
        )

    # 4. Box plot for category spread & outliers
    if category and metric:
        cat_profile = next((c for c in profile.columns if c.name == category), None)
        if cat_profile and cat_profile.unique_count <= 12:
            recs.append(
                ChartSpec(
                    chart_type="box",
                    x=category,
                    y=metric,
                    color=None,
                    agg="none",
                    title=f"{metric.replace('_', ' ').title()} Spread by {category.replace('_', ' ').title()}",
                    reason=f"Highlights medians, quartiles, and anomalies across '{category}'.",
                )
            )

    # 5. Scatter plot if >= 2 numeric columns
    if len(numeric_non_const) >= 2:
        other_num = next((c for c in numeric_non_const if c != metric), numeric_non_const[1])
        recs.append(
            ChartSpec(
                chart_type="scatter",
                x=other_num,
                y=metric,
                color=category if category else None,
                agg="none",
                title=f"{metric.replace('_', ' ').title()} vs. {other_num.replace('_', ' ').title()}",
                reason=f"Explores relationship between numeric columns '{other_num}' and '{metric}'.",
            )
        )

    return recs


def prepare_chart_data(
    df: pd.DataFrame,
    spec: ChartSpec,
    date_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Prepare a validated, aggregated DataFrame for plotting without zero-filling NaNs."""
    if df.empty:
        return pd.DataFrame()

    date_cols = date_cols or []
    work = df.copy()

    if spec.chart_type == "histogram":
        if not spec.x or spec.x not in work.columns:
            return pd.DataFrame()
        cols = [spec.x] + ([spec.color] if spec.color and spec.color in work.columns and spec.color != spec.x else [])
        return work[cols].dropna(subset=[spec.x])

    if spec.chart_type in ("scatter", "box"):
        needed = [c for c in (spec.x, spec.y) if c and c in work.columns]
        if not needed:
            return pd.DataFrame()
        cols = list(dict.fromkeys(needed + ([spec.color] if spec.color and spec.color in work.columns else [])))
        return work[cols].dropna(subset=needed)

    if spec.chart_type == "line":
        if not spec.x or spec.x not in work.columns:
            return pd.DataFrame()
        x_col = spec.x
        if x_col in date_cols:
            parsed = parse_date_column(work, x_col)
            work = work.assign(_period=parsed.dt.to_period("M").astype(str))
            work = work.loc[parsed.notna()]
            x_key = "_period"
        else:
            work = work.dropna(subset=[x_col])
            x_key = x_col

        group_cols = [x_key]
        if spec.color and spec.color in work.columns and spec.color != x_col:
            group_cols.append(spec.color)

        if spec.agg == "count" or not spec.y or spec.y not in work.columns:
            agg_df = work.groupby(group_cols, dropna=True).size().reset_index(name="count")
            return agg_df.sort_values(x_key)

        work = work.dropna(subset=[spec.y])
        if work.empty:
            return pd.DataFrame()
        agg_func = spec.agg if spec.agg in ("sum", "mean", "median", "count") else "sum"
        agg_df = work.groupby(group_cols, dropna=True)[spec.y].agg(agg_func).reset_index()
        return agg_df.sort_values(x_key)

    # Bar chart
    if spec.chart_type == "bar":
        if not spec.x or spec.x not in work.columns:
            return pd.DataFrame()
        group_cols = [spec.x]
        if spec.color and spec.color in work.columns and spec.color != spec.x:
            group_cols.append(spec.color)

        if spec.agg == "count" or not spec.y or spec.y not in work.columns:
            agg_df = work.groupby(group_cols, dropna=True).size().reset_index(name="count")
            return agg_df.sort_values("count", ascending=False)

        work = work.dropna(subset=[spec.y])
        if work.empty:
            return pd.DataFrame()
        agg_func = spec.agg if spec.agg in ("sum", "mean", "median", "count") else "sum"
        agg_df = work.groupby(group_cols, dropna=True)[spec.y].agg(agg_func).reset_index()
        # Sort x categories by total descending
        order = agg_df.groupby(spec.x)[spec.y].sum().sort_values(ascending=False).index.tolist()
        agg_df[spec.x] = pd.Categorical(agg_df[spec.x], categories=order, ordered=True)
        return agg_df.sort_values(spec.x)

    return pd.DataFrame()


def build_plotly_figure(
    df: pd.DataFrame,
    spec: ChartSpec,
    date_cols: list[str] | None = None,
) -> Any:
    """Build a polished light-theme Plotly figure from a ChartSpec."""
    import plotly.express as px

    plot_df = prepare_chart_data(df, spec, date_cols=date_cols)
    if plot_df.empty:
        return None

    color_arg = spec.color if (spec.color and spec.color in plot_df.columns) else None
    title = spec.title or f"{spec.chart_type.title()} Chart"

    if spec.chart_type == "line":
        x_col = "_period" if "_period" in plot_df.columns else spec.x
        y_col = "count" if ("count" in plot_df.columns and (spec.agg == "count" or not spec.y)) else spec.y
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_arg,
            markers=True,
            title=title,
            color_discrete_sequence=PALETTE,
            labels={"_period": "Month"},
        )
    elif spec.chart_type == "bar":
        y_col = "count" if ("count" in plot_df.columns and (spec.agg == "count" or not spec.y)) else spec.y
        fig = px.bar(
            plot_df,
            x=spec.x,
            y=y_col,
            color=color_arg,
            barmode="group" if color_arg else "relative",
            title=title,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "histogram":
        fig = px.histogram(
            plot_df,
            x=spec.x,
            color=color_arg,
            nbins=24,
            title=title,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "box":
        fig = px.box(
            plot_df,
            x=spec.x,
            y=spec.y,
            color=color_arg,
            points="outliers",
            title=title,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=spec.x,
            y=spec.y,
            color=color_arg,
            title=title,
            color_discrete_sequence=PALETTE,
            opacity=0.82,
        )
    else:
        return None

    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1E293B"),
        title=dict(font=dict(size=15, color="#0F172A"), x=0.0, xanchor="left"),
        margin=dict(l=24, r=20, t=48, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified" if spec.chart_type == "line" else "closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig
