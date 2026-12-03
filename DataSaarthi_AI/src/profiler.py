"""Data profiling engine for DataSaarthi AI.

Detects column semantic types (numeric, categorical, date, boolean, text),
missing values, exact duplicate rows, constant columns, suspicious values,
and IQR-based outliers without silently filling missing values with zero.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

NON_NEGATIVE_HINTS = (
    "revenue", "sales", "price", "cost", "amount", "units", "qty", "quantity",
    "attendees", "attendance", "count", "age", "score", "rating", "duration",
)
SUSPICIOUS_STRINGS = {"tbd", "?", "??", "unknown", "n.a.", "missing", "error", "-999", "999999"}


@dataclass
class ColumnProfile:
    """Profile statistics for a single column."""

    name: str
    inferred_type: str  # numeric | categorical | date | boolean | text
    raw_dtype: str
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    is_constant: bool
    outlier_count: int = 0
    outlier_bounds: tuple[float, float] | None = None
    suspicious_notes: list[str] = field(default_factory=list)
    sample_values: list[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    """Complete dataset profile."""

    row_count: int
    col_count: int
    duplicate_rows: int
    duplicate_pct: float
    total_missing_cells: int
    total_missing_pct: float
    columns: list[ColumnProfile]
    numeric_cols: list[str]
    categorical_cols: list[str]
    date_cols: list[str]
    boolean_cols: list[str]
    text_cols: list[str]
    constant_cols: list[str]
    quality_warnings: list[str]

    def to_summary_dataframe(self) -> pd.DataFrame:
        """Convert column profiles into a clean display DataFrame."""
        rows = []
        for col in self.columns:
            rows.append(
                {
                    "Column": col.name,
                    "Type": col.inferred_type.title(),
                    "Non-Null": col.non_null_count,
                    "Missing": col.missing_count,
                    "Missing %": round(col.missing_pct, 1),
                    "Unique": col.unique_count,
                    "Outliers (IQR)": col.outlier_count,
                    "Flags": "; ".join(
                        (["Constant"] if col.is_constant else []) + col.suspicious_notes
                    )
                    or "OK",
                }
            )
        return pd.DataFrame(rows)


def _is_boolean_series(series: pd.Series) -> bool:
    """Return True if non-null values look boolean."""
    if pd.api.types.is_bool_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    lowered = {str(v).strip().lower() for v in non_null.unique()}
    valid_bool_sets = [
        {"true", "false"},
        {"yes", "no"},
        {"y", "n"},
        {"0", "1"},
        {"true"},
        {"false"},
        {"yes"},
        {"no"},
    ]
    return any(lowered.issubset(s) for s in valid_bool_sets) and len(lowered) <= 2


def _try_parse_dates(series: pd.Series, col_name: str) -> pd.Series | None:
    """Attempt to parse a series as dates if >= 80% of non-null values parse cleanly."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None

    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return None

    # Quick heuristic: avoid parsing arbitrary short words or IDs as dates
    name_hint = any(k in col_name.lower() for k in ("date", "time", "month", "day", "timestamp"))
    sample = non_null.head(100)
    has_date_sep = sample.str.contains(r"[-/]", regex=True).mean() >= 0.6
    if not name_hint and not has_date_sep:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(series, errors="coerce")

    valid_ratio = parsed.notna().sum() / max(len(non_null), 1)
    if valid_ratio >= 0.8:
        return parsed
    return None


def _is_identifier_like(series: pd.Series, col_name: str) -> bool:
    """Detect ID-like string columns (e.g., ORD-1001, EVT-201)."""
    name_lower = col_name.lower()
    if name_lower == "id" or name_lower.endswith("_id") or name_lower.endswith("id"):
        non_null = series.dropna()
        if len(non_null) > 0 and non_null.nunique() / len(non_null) >= 0.85:
            return True
    return False


def _detect_iqr_outliers(numeric_series: pd.Series) -> tuple[int, tuple[float, float] | None]:
    """Compute IQR outlier count on non-null numeric values."""
    clean = numeric_series.dropna()
    if len(clean) < 8:
        return 0, None
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return 0, None
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((clean < lower) | (clean > upper)).sum())
    return count, (round(lower, 2), round(upper, 2))


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    """Profile a DataFrame and return structured column & dataset diagnostics."""
    row_count = int(len(df))
    col_count = int(df.shape[1])
    duplicate_rows = int(df.duplicated().sum()) if row_count > 0 else 0
    duplicate_pct = (duplicate_rows / row_count * 100.0) if row_count > 0 else 0.0

    total_cells = row_count * col_count
    total_missing_cells = int(df.isna().sum().sum()) if total_cells > 0 else 0
    total_missing_pct = (total_missing_cells / total_cells * 100.0) if total_cells > 0 else 0.0

    profiles: list[ColumnProfile] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    date_cols: list[str] = []
    boolean_cols: list[str] = []
    text_cols: list[str] = []
    constant_cols: list[str] = []
    quality_warnings: list[str] = []

    if duplicate_rows > 0:
        quality_warnings.append(
            f"Found {duplicate_rows} exact duplicate row(s) ({duplicate_pct:.1f}% of dataset)."
        )

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null_count = row_count - missing_count
        missing_pct = (missing_count / row_count * 100.0) if row_count > 0 else 0.0
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        is_constant = unique_count <= 1 and non_null_count > 0
        suspicious_notes: list[str] = []
        outlier_count = 0
        outlier_bounds: tuple[float, float] | None = None

        if is_constant:
            constant_cols.append(col)
            quality_warnings.append(
                f"Column '{col}' is constant (only {unique_count} unique non-null value)."
            )

        if missing_count > 0:
            quality_warnings.append(
                f"Column '{col}' has {missing_count} missing value(s) ({missing_pct:.1f}%); excluded from numeric calculations rather than filled with 0."
            )

        # Semantic type inference
        inferred_type = "text"
        parsed_date = _try_parse_dates(series, col)
        if parsed_date is not None:
            inferred_type = "date"
            date_cols.append(col)
        elif _is_boolean_series(series):
            inferred_type = "boolean"
            boolean_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            inferred_type = "numeric"
            numeric_cols.append(col)
            outlier_count, outlier_bounds = _detect_iqr_outliers(series)
            if outlier_count > 0 and outlier_bounds is not None:
                suspicious_notes.append(
                    f"{outlier_count} possible outlier(s) outside [{outlier_bounds[0]:,.2f}, {outlier_bounds[1]:,.2f}]"
                )
                quality_warnings.append(
                    f"Column '{col}' has {outlier_count} potential IQR outlier(s)."
                )
            # Check for negative values in columns that are typically non-negative
            if any(hint in col.lower() for hint in NON_NEGATIVE_HINTS):
                neg_count = int((non_null < 0).sum())
                if neg_count > 0:
                    suspicious_notes.append(f"{neg_count} negative value(s)")
                    quality_warnings.append(
                        f"Column '{col}' contains {neg_count} negative value(s) (possible refund or entry error)."
                    )
            sentinel_count = int(non_null.isin([-999, -9999, 999999]).sum())
            if sentinel_count > 0:
                suspicious_notes.append(f"{sentinel_count} sentinel value(s) like -999/999999")
                quality_warnings.append(
                    f"Column '{col}' contains {sentinel_count} sentinel placeholder number(s)."
                )
        else:
            # String/object column: classify as categorical vs text
            avg_len = float(non_null.astype(str).str.len().mean()) if non_null_count > 0 else 0.0
            unique_ratio = unique_count / max(non_null_count, 1)

            # Check suspicious placeholder strings
            lowered_str = non_null.astype(str).str.strip().str.lower()
            susp_mask = lowered_str.isin(SUSPICIOUS_STRINGS)
            susp_count = int(susp_mask.sum())
            if susp_count > 0:
                suspicious_notes.append(f"{susp_count} placeholder string(s)")
                quality_warnings.append(
                    f"Column '{col}' has {susp_count} suspicious placeholder string(s) (e.g., TBD/unknown/?)."
                )

            if _is_identifier_like(series, col) or (avg_len > 40) or (unique_count > 30 and unique_ratio > 0.5):
                inferred_type = "text"
                text_cols.append(col)
            else:
                inferred_type = "categorical"
                categorical_cols.append(col)

        samples = [str(v) for v in non_null.head(3).tolist()]
        profiles.append(
            ColumnProfile(
                name=col,
                inferred_type=inferred_type,
                raw_dtype=str(series.dtype),
                non_null_count=non_null_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                is_constant=is_constant,
                outlier_count=outlier_count,
                outlier_bounds=outlier_bounds,
                suspicious_notes=suspicious_notes,
                sample_values=samples,
            )
        )

    return DatasetProfile(
        row_count=row_count,
        col_count=col_count,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        total_missing_cells=total_missing_cells,
        total_missing_pct=total_missing_pct,
        columns=profiles,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        date_cols=date_cols,
        boolean_cols=boolean_cols,
        text_cols=text_cols,
        constant_cols=constant_cols,
        quality_warnings=quality_warnings,
    )


def parse_date_column(df: pd.DataFrame, col: str) -> pd.Series:
    """Safely parse a date column to datetime64 without mutating caller DataFrame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(df[col], errors="coerce")
