"""Dataset loading, encoding detection, validation, and smart column mapping."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd


COLUMN_ALIASES = {
    "ticket_text": [
        "ticket text",
        "description",
        "issue",
        "complaint",
        "message",
        "problem",
        "ticket description",
        "issue description",
        "subject",
        "text",
    ],
    "category": ["category", "ticket category", "issue type", "type", "class", "label"],
    "priority": ["priority", "ticket priority", "severity", "urgency", "risk level"],
    "ticket_id": ["ticket id", "id", "case id", "request id", "incident id"],
    "department": ["department", "team", "assigned team", "support group", "division"],
    "date": ["date", "created date", "created at", "timestamp", "ticket date", "opened at"],
}


@dataclass
class DatasetProfile:
    """Validation and quality metadata for a loaded dataset."""

    encoding: str
    mapping: dict[str, str]
    missing_values: pd.DataFrame
    duplicate_count: int
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).strip().lower()).strip()


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect common CSV encodings with a deterministic fallback strategy."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"

    try:
        raw_bytes.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass

    try:
        from charset_normalizer import from_bytes

        match = from_bytes(raw_bytes).best()
        if match and match.encoding:
            return match.encoding
    except (ImportError, LookupError):
        pass

    for encoding in ("cp1252", "latin1", "iso-8859-1"):
        try:
            raw_bytes.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin1"


def load_csv(source: str | Path | bytes | BinaryIO) -> tuple[pd.DataFrame, str]:
    """Load a CSV from a path, bytes, or Streamlit uploaded file."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        source.seek(0)
        raw_bytes = source.read()
        source.seek(0)

    encoding = detect_encoding(raw_bytes)
    attempts = list(dict.fromkeys([encoding, "utf-8", "latin1", "iso-8859-1"]))
    last_error: Exception | None = None

    for candidate in attempts:
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=candidate), candidate
        except (UnicodeDecodeError, LookupError, pd.errors.ParserError) as exc:
            last_error = exc

    raise ValueError(f"Unable to read the CSV file: {last_error}")


def detect_column_mapping(columns: list[str] | pd.Index) -> dict[str, str]:
    """Map varied business column names to the application's canonical schema."""
    normalized = {str(column): _normalize_column_name(column) for column in columns}
    mapping: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        normalized_aliases = [_normalize_column_name(alias) for alias in aliases]
        exact = next(
            (original for original, value in normalized.items() if value in normalized_aliases),
            None,
        )
        if exact:
            mapping[canonical] = exact
            continue

        partial = next(
            (
                original
                for original, value in normalized.items()
                if any(alias in value or value in alias for alias in normalized_aliases)
            ),
            None,
        )
        if partial:
            mapping[canonical] = partial

    return mapping


def standardize_columns(dataframe: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Return a copy with recognized columns renamed to canonical names."""
    reverse_mapping = {original: canonical for canonical, original in mapping.items()}
    return dataframe.rename(columns=reverse_mapping).copy()


def validate_dataset(dataframe: pd.DataFrame, encoding: str = "unknown") -> DatasetProfile:
    """Validate required fields and summarize common data quality issues."""
    mapping = detect_column_mapping(dataframe.columns)
    errors: list[str] = []
    warnings: list[str] = []

    for required in ("ticket_text", "category"):
        if required not in mapping:
            errors.append(
                f"Required field '{required.replace('_', ' ').title()}' was not detected."
            )

    if dataframe.empty:
        errors.append("The uploaded dataset contains no records.")
    if len(dataframe) < 20:
        warnings.append("Fewer than 20 records may produce unreliable model estimates.")
    if "priority" not in mapping:
        warnings.append("Priority is absent; rule-based priorities will be generated.")

    missing = (
        dataframe.isna()
        .sum()
        .rename("Missing Values")
        .to_frame()
        .assign(Percentage=lambda frame: (frame["Missing Values"] / max(len(dataframe), 1) * 100).round(2))
        .reset_index(names="Column")
    )

    return DatasetProfile(
        encoding=encoding,
        mapping=mapping,
        missing_values=missing,
        duplicate_count=int(dataframe.duplicated().sum()),
        errors=errors,
        warnings=warnings,
    )


def prepare_dataset(dataframe: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Standardize, clean required values, and enrich optional fields."""
    prepared = standardize_columns(dataframe, mapping)
    prepared = prepared.dropna(subset=["ticket_text", "category"]).copy()
    prepared["ticket_text"] = prepared["ticket_text"].astype(str).str.strip()
    prepared["category"] = prepared["category"].astype(str).str.strip().str.title()
    prepared = prepared[prepared["ticket_text"].str.len() > 0]
    prepared = prepared.drop_duplicates().reset_index(drop=True)

    if "ticket_id" not in prepared:
        prepared["ticket_id"] = [f"TKT-{index:05d}" for index in range(1, len(prepared) + 1)]
    if "department" not in prepared:
        prepared["department"] = prepared["category"].map(suggest_department)
    if "date" in prepared:
        prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")

    return prepared


def suggest_department(category: str) -> str:
    """Map model categories to a practical support department."""
    category_lower = str(category).lower()
    department_map = {
        "billing": "Finance & Billing",
        "refund": "Refund Operations",
        "technical": "Technical Support",
        "product": "Product Support",
        "account": "Account Services",
        "complaint": "Customer Experience",
        "delivery": "Logistics Support",
    }
    return next(
        (department for key, department in department_map.items() if key in category_lower),
        "General Support",
    )
