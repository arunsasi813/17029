"""The common intake contract (specification section 13).

Shared behaviour for every parser:

* stream the file and hash it, so an identical re-upload is recognisable;
* detect the canonical header *after* any preamble, rather than blindly
  promoting the first record, and keep the preamble as metadata;
* read every cell as text, so identifiers keep their leading zeros and never
  become floats;
* count declared, observed, accepted and rejected rows separately;
* attach a reason code to every rejected row and never coerce a bad value to
  zero or drop it silently.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from ..money import AmountError, NumberFormat, parse_decimal, to_scaled

READ_CHUNK = 1 << 20


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass
class ParseResult:
    """What one parse produced."""

    source_type: str
    frame: pd.DataFrame
    rejects: list[dict[str, Any]] = field(default_factory=list)
    preamble: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    observed_row_count: int = 0
    #: Rows deliberately left out of the append by a documented rule, rather
    #: than rejected: section 3 excludes two JV sources from the M692 append.
    #: They are counted so that a manifest reconciles - observed equals
    #: accepted plus rejected plus excluded - instead of rows vanishing.
    excluded_row_count: int = 0
    declared_row_count: int | None = None
    observed_coverage_start: date | None = None
    observed_coverage_end: date | None = None
    coverage_month: str | None = None
    #: Extra frames a parser produces, e.g. receivables candidate tickets.
    side_frames: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Rejects are raised by several passes over the file, so order them by
        # the row they came from: a reviewer reads a reject list against the
        # source file, not against the order the engine happened to check in.
        self.rejects.sort(key=lambda r: (r.get("source_row", -1), r.get("reason_code", "")))

    @property
    def accepted_row_count(self) -> int:
        return len(self.frame)

    @property
    def rejected_row_count(self) -> int:
        """How many source ROWS were rejected, not how many reasons were raised.

        One row can fail several checks - an unparseable figure in both the
        accounted and the entered column raises two reasons - and counting the
        reasons would break the control that accepted plus rejected equals
        observed.  A reviewer reconciling a file against its manifest counts
        rows, so this counts rows; the reasons are counted separately.
        """
        return len({r.get("source_row") for r in self.rejects})

    @property
    def reject_record_count(self) -> int:
        """How many reasons were raised across those rows."""
        return len(self.rejects)


class RejectCollector:
    """Collects rejected rows with their reason codes."""

    def __init__(self, source_type: str) -> None:
        self.source_type = source_type
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        row_index: int,
        code: str,
        message: str,
        *,
        field_name: str | None = None,
        raw_value: Any = None,
        raw_record: Any = None,
    ) -> None:
        self.rows.append(
            {
                "source_type": self.source_type,
                "source_row": int(row_index),
                "reason_code": code,
                "message": message,
                "field": field_name,
                "raw_value": None if raw_value is None else str(raw_value),
                "raw_record": None if raw_record is None else _render_record(raw_record),
            }
        )

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.rows)


def _render_record(record: Any) -> str:
    if isinstance(record, pd.Series):
        return "; ".join(f"{k}={v}" for k, v in record.items())
    if isinstance(record, dict):
        return "; ".join(f"{k}={v}" for k, v in record.items())
    return str(record)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    """Stream a file and return its SHA-256, without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(READ_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Header detection
# --------------------------------------------------------------------------


class SchemaError(ValueError):
    """The file does not present the required canonical headers."""


def detect_header(
    lines: Sequence[str],
    sep: str,
    required: Sequence[str],
    *,
    max_scan: int = 40,
    min_hits: int | None = None,
) -> tuple[int, list[str]]:
    """Find the canonical header row and return ``(index, preamble)``.

    A report may carry blank lines and a preamble that names the account and
    coverage.  The header is the first row within ``max_scan`` that contains
    enough of the required field names; everything above it is preamble, kept
    as metadata rather than discarded.
    """
    wanted = [_norm(token) for token in required]
    threshold = min_hits if min_hits is not None else max(1, len(wanted) * 2 // 3)
    preamble: list[str] = []

    for index, raw in enumerate(lines[:max_scan]):
        cells = [_norm(c) for c in _split(raw, sep)]
        if not any(cells):
            preamble.append(raw.rstrip("\n"))
            continue
        hits = sum(1 for token in wanted if token in cells)
        if hits >= threshold:
            return index, preamble
        preamble.append(raw.rstrip("\n"))

    raise SchemaError(
        f"no header row found in the first {max_scan} lines; expected at least "
        f"{threshold} of {list(required)}"
    )


def _split(line: str, sep: str) -> list[str]:
    if sep == ",":
        return next(csv.reader(io.StringIO(line)), [])
    return line.rstrip("\n").split(sep)


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_delimited(
    path: str | Path,
    sep: str,
    required: Sequence[str],
    *,
    encoding: str = "utf-8-sig",
    max_scan: int = 40,
    min_hits: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read a delimited extract as text, after locating its header.

    Every cell comes back as ``str``: section 13 requires identifiers such as
    carrier, account suffix, reconciliation code and financial reference to
    stay text rather than become floats, and blanks to stay blank rather than
    turn into ``NaN``.
    """
    path = Path(path)
    with open(path, "r", encoding=encoding, errors="replace", newline="") as fh:
        head = [next(fh, "") for _ in range(max_scan)]
    header_index, preamble = detect_header(head, sep, required, max_scan=max_scan, min_hits=min_hits)

    frame = pd.read_csv(
        path,
        sep=sep,
        dtype=str,
        header=header_index,
        skip_blank_lines=False,
        keep_default_na=False,
        na_filter=False,
        encoding=encoding,
        engine="python" if len(sep) > 1 else "c",
    )
    frame.columns = [str(c).strip() for c in frame.columns]
    duplicates = [c for c in frame.columns if list(frame.columns).count(c) > 1]
    if duplicates:
        raise SchemaError(
            f"duplicate canonical header(s) {sorted(set(duplicates))}; the file cannot be read "
            "unambiguously"
        )
    missing = _missing_columns(frame.columns, required)
    if missing:
        raise SchemaError(
            f"missing required column(s) {missing}; found {sorted(frame.columns)}"
        )
    # Drop rows that are entirely blank, which trailers and page breaks leave.
    blank = frame.apply(lambda r: all(str(v).strip() == "" for v in r), axis=1)
    return frame.loc[~blank].reset_index(drop=True), preamble


def read_excel(
    path: str | Path,
    required: Sequence[str],
    *,
    sheet: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read an Excel extract as text from a named sheet.

    Section 13: the legacy M692 sheet name differs from the sample workbook's,
    so the sheet is configured or validated, never chosen by position.
    """
    path = Path(path)
    book = pd.ExcelFile(path)
    if sheet is None:
        candidates = [s for s in book.sheet_names]
        if len(candidates) != 1:
            raise SchemaError(
                f"{path.name} has sheets {candidates}; configure which one to read "
                "rather than taking the first"
            )
        sheet = candidates[0]
    elif sheet not in book.sheet_names:
        raise SchemaError(f"{path.name} has no sheet {sheet!r}; it has {book.sheet_names}")

    # read_excel rather than ExcelFile.parse, which pandas 4 removes.  The open
    # workbook is passed so the file is read once, and the sheet names above
    # are checked against that same handle.
    frame = pd.read_excel(
        book, sheet_name=sheet, dtype=str, keep_default_na=False, na_filter=False
    )
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = _missing_columns(frame.columns, required)
    if missing:
        raise SchemaError(
            f"sheet {sheet!r} is missing required column(s) {missing}; "
            f"found {sorted(frame.columns)}"
        )
    blank = frame.apply(lambda r: all(str(v).strip() == "" for v in r), axis=1)
    return frame.loc[~blank].reset_index(drop=True), [f"sheet={sheet}"]


def _missing_columns(present: Iterable[str], required: Sequence[str]) -> list[str]:
    have = {_norm(c) for c in present}
    return [r for r in required if _norm(r) not in have]


def column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Fetch a column case- and whitespace-insensitively."""
    target = _norm(name)
    for actual in frame.columns:
        if _norm(actual) == target:
            return frame[actual]
    return pd.Series([""] * len(frame), index=frame.index, dtype=object)


def text(frame: pd.DataFrame, name: str) -> list[str | None]:
    """A column as stripped text, with blanks as ``None``."""
    values = column(frame, name)
    return [None if str(v).strip() == "" else str(v).strip() for v in values]


# --------------------------------------------------------------------------
# Typed cell helpers
# --------------------------------------------------------------------------


DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%d/%b/%Y",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%Y%m%d",
    "%d.%m.%Y",
)


def first_text(
    frame: pd.DataFrame, names: Sequence[str]
) -> tuple[list[str | None], str | None]:
    """Read the first of several accepted spellings that carries any value.

    Extracts of the same OF field are not consistently titled between the
    legacy dump and the live report.  Accepting a short, declared list of
    spellings is honest; guessing by pattern is not.  Returns the values and
    the column name they came from, so the choice can be recorded.
    """
    for name in names:
        values = text(frame, name)
        if any(v is not None for v in values):
            return values, name
    return [None] * len(frame), None


#: A trailing clock time on an otherwise date-only field, with an optional
#: timezone. Only this is removed; nothing else about the token is altered.
_TIME_SUFFIX = re.compile(
    r"[T ]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})?$",
    re.IGNORECASE,
)


def parse_date(value: Any, formats: Sequence[str] = DATE_FORMATS) -> date | None:
    """Parse a date-only field under explicit format rules, never by guessing."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    token = str(value).strip()
    if token == "" or token.upper() in {"NULL", "N/A", "NA", "-"}:
        return None
    # Strip a time component only where there demonstrably is one. Splitting
    # on a bare "T" or space would cut "15-OCT-2026" down to "15-OC", which
    # silently rejects every October date written DD-MON-YYYY.
    token = _TIME_SUFFIX.sub("", token).strip()
    for fmt in formats:
        try:
            return datetime.strptime(token, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {value!r}; expected one of {list(formats)}")


def parse_amounts(
    frame: pd.DataFrame,
    name: str,
    rejects: RejectCollector,
    *,
    scale: int,
    fmt: NumberFormat = NumberFormat(),
    required: bool = False,
) -> list[int | None]:
    """Parse a monetary column, rejecting rows whose value is malformed."""
    values = column(frame, name)
    out: list[int | None] = []
    for index, raw in enumerate(values):
        try:
            parsed = parse_decimal(raw, fmt, field=name)
        except AmountError as exc:
            out.append(None)
            rejects.add(
                index,
                "INVALID_AMOUNT",
                f"{name}: {exc.reason}",
                field_name=name,
                raw_value=raw,
                raw_record=frame.iloc[index],
            )
            continue
        if parsed is None and required:
            out.append(None)
            rejects.add(
                index,
                "INVALID_AMOUNT",
                f"{name} is required but blank; a missing amount is not zero",
                field_name=name,
                raw_value=raw,
                raw_record=frame.iloc[index],
            )
            continue
        out.append(to_scaled(parsed, scale))
    return out


def money_column(values: Sequence[int | None]) -> pd.arrays.IntegerArray:
    """Build a money column as **nullable int64**, never float.

    A plain list holding ``None`` becomes a float column in pandas, and a float
    money column is refused downstream (section 9).  Keeping the column
    ``Int64`` means a missing amount stays missing instead of becoming a float
    NaN that later rounds to zero.
    """
    return pd.array([None if v is None else int(v) for v in values], dtype="Int64")


def parse_dates(
    frame: pd.DataFrame,
    name: str,
    rejects: RejectCollector,
    *,
    formats: Sequence[str] = DATE_FORMATS,
    required: bool = False,
) -> list[date | None]:
    values = column(frame, name)
    out: list[date | None] = []
    for index, raw in enumerate(values):
        try:
            parsed = parse_date(raw, formats)
        except ValueError as exc:
            out.append(None)
            rejects.add(
                index,
                "INVALID_SCHEMA",
                str(exc),
                field_name=name,
                raw_value=raw,
                raw_record=frame.iloc[index],
            )
            continue
        if parsed is None and required:
            out.append(None)
            rejects.add(
                index,
                "INVALID_SCHEMA",
                f"{name} is required but blank",
                field_name=name,
                raw_value=raw,
                raw_record=frame.iloc[index],
            )
            continue
        out.append(parsed)
    return out


def month_of(value: date | None) -> str | None:
    return None if value is None else f"{value.year:04d}-{value.month:02d}"


def coverage_from(dates: Iterable[date | None]) -> tuple[date | None, date | None]:
    present = [d for d in dates if d is not None]
    return (min(present), max(present)) if present else (None, None)


def dominant_period(periods: Iterable[str | None]) -> str | None:
    """The financial period most rows state, as the file's own coverage.

    The same count-and-pick as :func:`dominant_month`, over periods a file
    states outright rather than months inferred from dates.
    """
    stated = [str(p) for p in periods if p]
    if not stated:
        return None
    counts: dict[str, int] = {}
    for period in stated:
        counts[period] = counts.get(period, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def dominant_month(dates: Iterable[date | None]) -> str | None:
    """The month most rows fall in, used as a file's primary coverage month."""
    months = [month_of(d) for d in dates if d is not None]
    if not months:
        return None
    counts: dict[str, int] = {}
    for month in months:
        counts[month] = counts.get(month, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


# --------------------------------------------------------------------------
# Financial periods
# --------------------------------------------------------------------------

MONTH_NAMES = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def resolve_coverage(
    observed: str | None, declared: str | None
) -> tuple[str | None, str, str | None]:
    """Decide which month a file is filed under.

    Content wins over the declaration: section 13 says not to decide from the
    filename, and a declaration is no better evidence than a filename.  The
    declaration is used only where the content states no coverage at all, and
    a disagreement between the two is returned so it can be reported rather
    than resolved silently.

    Returns ``(coverage_month, provenance, disagreement)`` where provenance is
    ``observed``, ``declared`` or ``unknown``.
    """
    if observed is not None:
        return observed, "observed", declared if declared and declared != observed else None
    if declared is not None:
        return declared, "declared", None
    return None, "unknown", None


def parse_period(period_raw: Any, year_raw: Any = None) -> str | None:
    """Normalise an OF financial period to ``YYYY-MM``.

    Accepts the spellings these extracts actually use - ``AUG-26``,
    ``AUG-2026``, ``2026-08``, ``08`` with a separate year, ``8`` - and
    refuses anything else rather than guessing.  Section 13: generation is
    validated on the posting period, not the invoice date.
    """
    token = "" if period_raw is None else str(period_raw).strip().upper()
    year_token = "" if year_raw is None else str(year_raw).strip()
    if not token:
        return None

    match = re.fullmatch(r"(\d{4})[-/](\d{1,2})", token)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        return _period(year, month)

    match = re.fullmatch(r"([A-Z]{3,4})[-/ ]?(\d{2}|\d{4})", token)
    if match and match.group(1) in MONTH_NAMES:
        month = MONTH_NAMES[match.group(1)]
        return _period(_full_year(match.group(2)), month)

    if token in MONTH_NAMES and year_token:
        return _period(_full_year(year_token), MONTH_NAMES[token])

    match = re.fullmatch(r"(\d{1,2})", token)
    if match and year_token:
        month = int(match.group(1))
        return _period(_full_year(year_token), month)

    match = re.fullmatch(r"(\d{1,2})[-/](\d{4})", token)
    if match:
        return _period(int(match.group(2)), int(match.group(1)))

    raise ValueError(
        f"unrecognised financial period {period_raw!r}"
        + (f" with year {year_raw!r}" if year_raw is not None else "")
    )


def _full_year(token: str) -> int:
    value = int(token)
    return value if value >= 1000 else 2000 + value


def _period(year: int, month: int) -> str:
    if not 1 <= month <= 12:
        raise ValueError(f"month {month} is out of range")
    return f"{year:04d}-{month:02d}"


def shift_month(period: str, offset: int) -> str:
    """Move a ``YYYY-MM`` period by ``offset`` calendar months."""
    year, month = (int(p) for p in period.split("-"))
    index = (year * 12 + month - 1) + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"
