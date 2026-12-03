"""CSV loading, encoding & delimiter detection, and validation for DataSaarthi AI."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
MAX_RECOMMENDED_MB = 25


class DataLoadError(ValueError):
    """Raised when an uploaded or local CSV file cannot be safely loaded."""


@dataclass
class LoadResult:
    """Validated dataset plus loading metadata."""

    df: pd.DataFrame
    source_name: str
    encoding: str
    delimiter: str
    row_count: int
    col_count: int
    warnings: list[str] = field(default_factory=list)


def _decode_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Try common encodings in order and return (decoded_text, encoding_used)."""
    if not raw_bytes or not raw_bytes.strip():
        raise DataLoadError("The uploaded file is empty. Please upload a CSV file with headers and data rows.")

    for enc in SUPPORTED_ENCODINGS:
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue

    raise DataLoadError(
        "Could not decode the file using UTF-8, Windows-1252, or Latin-1. "
        "Please re-save the file as UTF-8 CSV and try again."
    )


def _detect_delimiter(sample_text: str) -> str:
    """Detect the most likely CSV delimiter from the first few lines."""
    lines = [ln for ln in sample_text.splitlines()[:15] if ln.strip()]
    if not lines:
        return ","

    sample = "\n".join(lines)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_DELIMITERS))
        if dialect.delimiter in CANDIDATE_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass

    # Fallback: count delimiter consistency across lines
    header = lines[0]
    best_delim = ","
    best_score = 0
    for delim in CANDIDATE_DELIMITERS:
        count = header.count(delim)
        if count > best_score:
            best_score = count
            best_delim = delim
    return best_delim


def _clean_column_names(columns: list[str]) -> tuple[list[str], list[str]]:
    """Strip whitespace from column headers and deduplicate repeated names."""
    warnings: list[str] = []
    cleaned: list[str] = []
    seen: dict[str, int] = {}

    for idx, col in enumerate(columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{idx + 1}"
            warnings.append(f"Blank header at position {idx + 1} was renamed to '{name}'.")
        if name in seen:
            seen[name] += 1
            new_name = f"{name}_{seen[name]}"
            warnings.append(f"Duplicate column header '{name}' was renamed to '{new_name}'.")
            cleaned.append(new_name)
        else:
            seen[name] = 1
            cleaned.append(name)

    return cleaned, warnings


def load_csv_bytes(raw_bytes: bytes, source_name: str = "uploaded.csv") -> LoadResult:
    """Parse raw CSV bytes with encoding/delimiter detection and validation.

    Preserves missing values as NaN/None and never silently converts them to zero.
    """
    warnings: list[str] = []
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > MAX_RECOMMENDED_MB:
        warnings.append(
            f"File size is {size_mb:.1f} MB (above {MAX_RECOMMENDED_MB} MB); interactive charts may feel slower."
        )

    text, encoding = _decode_bytes(raw_bytes)
    delimiter = _detect_delimiter(text)

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            keep_default_na=True,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"],
        )
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The CSV file has no readable columns or rows.") from exc
    except pd.errors.ParserError:
        # Retry with python engine for irregular quoting/lines
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=delimiter,
                engine="python",
                on_bad_lines="skip",
                keep_default_na=True,
                na_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"],
            )
            warnings.append("Some malformed CSV rows were skipped during parsing.")
        except Exception as exc:
            raise DataLoadError(
                f"Could not parse '{source_name}' as a valid delimited table: {exc}"
            ) from exc
    except Exception as exc:
        raise DataLoadError(f"Unexpected error while reading '{source_name}': {exc}") from exc

    if df.shape[1] == 0:
        raise DataLoadError("No columns were detected in the uploaded CSV.")
    if df.shape[0] == 0:
        raise DataLoadError("The CSV contains headers but zero data rows.")

    cleaned_cols, col_warnings = _clean_column_names(list(df.columns))
    df.columns = cleaned_cols
    warnings.extend(col_warnings)

    if df.shape[1] == 1:
        warnings.append(
            "Only 1 column was detected. If your file uses a custom delimiter, verify it is comma, semicolon, tab, or pipe."
        )

    return LoadResult(
        df=df,
        source_name=source_name,
        encoding=encoding,
        delimiter=delimiter,
        row_count=int(df.shape[0]),
        col_count=int(df.shape[1]),
        warnings=warnings,
    )


def load_csv_file(file_obj: Path | str | BinaryIO, source_name: str | None = None) -> LoadResult:
    """Load CSV from a file path or binary stream (e.g., Streamlit UploadedFile)."""
    if isinstance(file_obj, (str, Path)):
        path = Path(file_obj)
        if not path.exists():
            raise DataLoadError(f"File not found: {path}")
        return load_csv_bytes(path.read_bytes(), source_name=source_name or path.name)

    raw = file_obj.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    name = source_name or getattr(file_obj, "name", "uploaded.csv")
    return load_csv_bytes(raw, source_name=name)
