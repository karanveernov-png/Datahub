"""Unified filtering helpers so charts, KPIs, insights, NLQ, narrative, and PDF stay in sync."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from src.profiler import DatasetProfile, parse_date_column


@dataclass
class FilterSpec:
    """Active user filter selections."""

    date_col: str | None = None
    date_range: tuple[date, date] | None = None
    categorical_filters: dict[str, list[str]] = field(default_factory=dict)
    numeric_col: str | None = None
    numeric_range: tuple[float, float] | None = None
    exclude_missing_numeric: bool = False

    def describe(self) -> list[str]:
        """Return human-readable descriptions of active filters."""
        parts: list[str] = []
        if self.date_col and self.date_range:
            parts.append(f"{self.date_col}: {self.date_range[0]} to {self.date_range[1]}")
        for col, values in self.categorical_filters.items():
            if values:
                preview = ", ".join(values[:4]) + ("..." if len(values) > 4 else "")
                parts.append(f"{col} in [{preview}]")
        if self.numeric_col and self.numeric_range:
            parts.append(
                f"{self.numeric_col}: {self.numeric_range[0]:,.2f} to {self.numeric_range[1]:,.2f}"
            )
        if self.exclude_missing_numeric and self.numeric_col:
            parts.append(f"exclude missing {self.numeric_col}")
        return parts


def apply_filters(df: pd.DataFrame, spec: FilterSpec) -> pd.DataFrame:
    """Apply FilterSpec to a DataFrame without mutating the original."""
    filtered = df.copy()

    if spec.date_col and spec.date_range and spec.date_col in filtered.columns:
        parsed = parse_date_column(filtered, spec.date_col)
        start_ts = pd.Timestamp(spec.date_range[0])
        end_ts = pd.Timestamp(spec.date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        mask = parsed.isna() | ((parsed >= start_ts) & (parsed <= end_ts))
        filtered = filtered.loc[mask]

    for col, allowed in spec.categorical_filters.items():
        if col in filtered.columns and allowed:
            # Keep rows matching selected values; preserve NaN only if "(Missing)" was selected
            include_na = "(Missing)" in allowed
            clean_allowed = [v for v in allowed if v != "(Missing)"]
            mask = filtered[col].astype(str).isin(clean_allowed) & filtered[col].notna()
            if include_na:
                mask = mask | filtered[col].isna()
            filtered = filtered.loc[mask]

    if spec.numeric_col and spec.numeric_range and spec.numeric_col in filtered.columns:
        low, high = spec.numeric_range
        s = pd.to_numeric(filtered[spec.numeric_col], errors="coerce")
        in_range = (s >= low) & (s <= high)
        if spec.exclude_missing_numeric:
            filtered = filtered.loc[in_range]
        else:
            filtered = filtered.loc[in_range | s.isna()]

    return filtered.reset_index(drop=True)


def get_filterable_categoricals(profile: DatasetProfile, max_cols: int = 3) -> list[str]:
    """Return up to max_cols useful non-constant categorical columns for sidebar filters."""
    candidates = [
        c.name
        for c in profile.columns
        if c.inferred_type == "categorical" and not c.is_constant and 2 <= c.unique_count <= 25
    ]
    return candidates[:max_cols]
