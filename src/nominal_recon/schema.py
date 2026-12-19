"""Canonical schemas for the nominal 17029 reconciliation.

Every dataset the engine persists is a Parquet dataset with an explicit
Arrow schema.  Nothing is stored as CSV/Excel/SQL in the backend: raw inputs
are converted to Parquet on ingest and every downstream table is Parquet too.

Three families of tables exist:

``entries``        one row per ledger line item (the canonical grain).
``recon_*``        one row per entry / match / break, stamped with a run id.
``runs``           the run registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd
import pyarrow as pa

# --------------------------------------------------------------------------
# Column specification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """A single column in a canonical table."""

    name: str
    dtype: pa.DataType
    description: str = ""
    required: bool = False
    default: Any = None

    @property
    def field(self) -> pa.Field:
        return pa.field(self.name, self.dtype, nullable=not self.required)


@dataclass(frozen=True)
class Table:
    """A canonical Parquet table definition."""

    name: str
    columns: tuple[Column, ...]
    partition_by: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""

    @property
    def arrow_schema(self) -> pa.Schema:
        return pa.schema([c.field for c in self.columns])

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name} has no column {name!r}")


STR = pa.string()
F64 = pa.float64()
I64 = pa.int64()
I32 = pa.int32()
I16 = pa.int16()
BOOL = pa.bool_()
DATE = pa.date32()
TS = pa.timestamp("us")

# --------------------------------------------------------------------------
# entries - the canonical ledger line grain
# --------------------------------------------------------------------------

ENTRIES = Table(
    name="entries",
    description="Canonical ledger line items for the nominal under reconciliation.",
    # Partitioned on the two filters every run applies.  Both keys are strings
    # on purpose: an integer partition key comes back from a bare
    # pandas.read_parquet as a dictionary array that pandas cannot convert, and
    # these files are meant to be readable by anything.  `period` already
    # carries the year, so partitioning on fiscal_year as well buys nothing.
    partition_by=("period", "side"),
    columns=(
        Column("entry_id", STR, "Deterministic surrogate key for the line.", required=True),
        Column("side", STR, "Which side of the reconciliation: 'gl' or 'source'.", required=True),
        Column("source_name", STR, "Logical feed the row came from.", required=True),
        Column("source_system", STR, "System of record for the feed."),
        Column("nominal", STR, "Nominal / GL account code.", required=True),
        Column("subnominal", STR, "Subnominal (sub-account) code.", required=True),
        Column("subnominal_name", STR, "Human readable subnominal name."),
        Column("company_code", STR, "Legal entity / company code."),
        Column("document_number", STR, "Accounting document number.", required=True),
        Column("document_line", STR, "Line item within the document."),
        Column("document_type", STR, "Document type (JE, INV, PAY, ...)."),
        Column("document_date", DATE, "Date on the document."),
        Column("posting_date", DATE, "Date the entry hit the ledger.", required=True),
        Column("clearing_date", DATE, "Date the item was cleared, if cleared."),
        Column("fiscal_year", I16, "Fiscal year of the posting.", required=True),
        Column("period", STR, "Fiscal period, formatted YYYY-MM.", required=True),
        Column("currency", STR, "Document currency."),
        Column("amount", F64, "Signed amount in document currency (debit +, credit -).", required=True),
        Column("amount_base", F64, "Signed amount in reporting currency."),
        Column("amount_minor", I64, "amount_base in integer minor units, for exact matching.", required=True),
        Column("drcr", STR, "'D' or 'C', derived from the sign of amount_base."),
        Column("reference", STR, "Raw matching reference as supplied."),
        Column("match_ref", STR, "Normalised matching reference used by the engine."),
        Column("counterparty", STR, "Customer / supplier / counterparty id."),
        Column("description", STR, "Free text narrative."),
        Column("is_reversal", BOOL, "True when the line is flagged as a reversal."),
        Column("batch_id", STR, "Ingest batch that produced the row.", required=True),
        Column("ingested_at", TS, "UTC timestamp of ingest.", required=True),
        Column("source_file", STR, "File the row was read from."),
        Column("source_row", I64, "0-based row offset inside source_file."),
    ),
)

# --------------------------------------------------------------------------
# recon_documents - document level outcome, one row per entry
# --------------------------------------------------------------------------

RECON_DOCUMENTS = Table(
    name="recon_documents",
    description="Document level reconciliation outcome, one row per ledger line.",
    partition_by=("run_id",),
    columns=(
        Column("run_id", STR, "Reconciliation run identifier.", required=True),
        Column("entry_id", STR, "Entry reconciled.", required=True),
        Column("side", STR, "'gl' or 'source'.", required=True),
        Column("nominal", STR, required=True),
        Column("subnominal", STR, required=True),
        Column("period", STR, required=True),
        Column("document_number", STR),
        Column("document_line", STR),
        Column("posting_date", DATE),
        Column("match_ref", STR),
        Column("amount_base", F64, "Signed amount in reporting currency."),
        Column("amount_minor", I64),
        Column("match_status", STR, "MATCHED or UNMATCHED.", required=True),
        Column("match_id", STR, "Identifier of the match the line belongs to."),
        Column("match_stage", STR, "Matching rule that produced the match."),
        Column("match_cardinality", STR, "one_to_one / one_to_many / many_to_many."),
        Column("match_key", STR, "Key value the match was made on."),
        Column("counter_entry_ids", STR, "Pipe separated entry ids on the other side."),
        Column("counter_amount_base", F64, "Net amount of the other side of the match."),
        Column("amount_diff", F64, "Signed residual on the match (gl - source)."),
        Column("date_diff_days", I32, "Posting date gap across the match."),
        Column("period_diff", BOOL, "True when the match spans fiscal periods."),
        Column("break_type", STR, "Break classification when not fully matched."),
    ),
)

# --------------------------------------------------------------------------
# recon_matches - one row per match set
# --------------------------------------------------------------------------

RECON_MATCHES = Table(
    name="recon_matches",
    description="One row per matched set of documents.",
    partition_by=("run_id",),
    columns=(
        Column("run_id", STR, required=True),
        Column("match_id", STR, required=True),
        Column("match_stage", STR, required=True),
        Column("match_cardinality", STR, required=True),
        Column("match_key", STR),
        Column("nominal", STR),
        Column("subnominal", STR),
        Column("period", STR),
        Column("gl_entry_count", I32),
        Column("source_entry_count", I32),
        Column("gl_amount_base", F64),
        Column("source_amount_base", F64),
        Column("amount_diff", F64, "gl_amount_base - source_amount_base."),
        Column("within_tolerance", BOOL),
        Column("max_date_diff_days", I32),
        Column("gl_entry_ids", STR),
        Column("source_entry_ids", STR),
    ),
)

# --------------------------------------------------------------------------
# recon_subnominal - subnominal level outcome
# --------------------------------------------------------------------------

RECON_SUBNOMINAL = Table(
    name="recon_subnominal",
    description="Subnominal level reconciliation: balances, difference and proof.",
    partition_by=("run_id",),
    columns=(
        Column("run_id", STR, required=True),
        Column("nominal", STR, required=True),
        Column("subnominal", STR, required=True),
        Column("subnominal_name", STR),
        Column("owner", STR, "Accountable owner of the subnominal."),
        Column("period", STR, required=True),
        Column("gl_amount_base", F64, "GL side balance for the period."),
        Column("source_amount_base", F64, "Source side balance for the period."),
        Column("difference", F64, "gl_amount_base - source_amount_base."),
        Column("abs_difference", F64),
        Column("tolerance", F64, "Absolute tolerance applied."),
        Column("status", STR, "BALANCED / WITHIN_TOLERANCE / BREAK.", required=True),
        Column("gl_entry_count", I32),
        Column("source_entry_count", I32),
        Column("matched_gl_amount", F64),
        Column("matched_source_amount", F64),
        Column("matched_residual", F64, "Residual sitting inside matched sets."),
        Column("unmatched_gl_amount", F64),
        Column("unmatched_source_amount", F64),
        Column("unmatched_gl_count", I32),
        Column("unmatched_source_count", I32),
        Column("break_count", I32),
        Column("proof_difference", F64, "difference minus the explained components; must be ~0."),
        Column("proof_ok", BOOL),
    ),
)

# --------------------------------------------------------------------------
# recon_breaks - the actionable exception list
# --------------------------------------------------------------------------

RECON_BREAKS = Table(
    name="recon_breaks",
    description="Actionable reconciling items at document level.",
    partition_by=("run_id",),
    columns=(
        Column("run_id", STR, required=True),
        Column("break_id", STR, required=True),
        Column("break_type", STR, required=True),
        Column("break_level", STR, "DOCUMENT or SUBNOMINAL.", required=True),
        Column("severity", STR, "HIGH / MEDIUM / LOW."),
        Column("nominal", STR),
        Column("subnominal", STR),
        Column("subnominal_name", STR),
        Column("owner", STR),
        Column("period", STR),
        Column("side", STR, "Side the item sits on, where it is one sided."),
        Column("entry_ids", STR, "Pipe separated entry ids behind the break."),
        Column("document_number", STR),
        Column("document_line", STR),
        Column("match_ref", STR),
        Column("posting_date", DATE),
        Column("age_days", I32, "Age of the item at the reconciliation as-of date."),
        Column("age_bucket", STR, "0-30 / 31-60 / 61-90 / 91-180 / 180+."),
        Column("currency", STR),
        Column("gl_amount_base", F64),
        Column("source_amount_base", F64),
        Column("break_amount", F64, "Signed amount of the reconciling item."),
        Column("abs_break_amount", F64),
        Column("description", STR),
        Column("counterparty", STR),
        Column("explanation", STR, "Engine generated narrative for the break."),
    ),
)

# --------------------------------------------------------------------------
# runs - run registry
# --------------------------------------------------------------------------

RUNS = Table(
    name="runs",
    description="Registry of reconciliation runs.",
    columns=(
        Column("run_id", STR, required=True),
        Column("nominal", STR, required=True),
        Column("run_type", STR, "full / period."),
        Column("as_of_date", DATE, "Date breaks are aged against.", required=True),
        Column("period_from", STR),
        Column("period_to", STR),
        Column("started_at", TS, required=True),
        Column("finished_at", TS),
        Column("duration_seconds", F64),
        Column("config_fingerprint", STR, "Hash of the effective configuration."),
        Column("engine_version", STR),
        Column("gl_entry_count", I32),
        Column("source_entry_count", I32),
        Column("gl_amount_base", F64),
        Column("source_amount_base", F64),
        Column("difference", F64),
        Column("matched_entry_count", I32),
        Column("unmatched_entry_count", I32),
        Column("match_rate", F64, "Share of entries matched, 0-1."),
        Column("subnominal_count", I32),
        Column("subnominal_break_count", I32),
        Column("break_count", I32),
        Column("abs_break_amount", F64),
        Column("status", STR, "COMPLETED / FAILED."),
        Column("notes", STR),
    ),
)

ALL_TABLES: dict[str, Table] = {
    t.name: t
    for t in (ENTRIES, RECON_DOCUMENTS, RECON_MATCHES, RECON_SUBNOMINAL, RECON_BREAKS, RUNS)
}

# --------------------------------------------------------------------------
# Conforming helpers
# --------------------------------------------------------------------------

_DATE_TYPES = {DATE}
_TS_TYPES = {TS}

#: What a source extract may put in a flag column to mean "yes".
TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "1", "x", "j", "si"})
FALSE_TOKENS = frozenset({"false", "f", "no", "n", "0", "", "-"})


def _as_bool(value: Any) -> bool | None:
    """Interpret one cell of a flag column, or ``None`` when it is blank."""
    if value is None or isinstance(value, bool):
        return value
    if not isinstance(value, str) and pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value).strip().lower()
    if token in TRUE_TOKENS:
        return True
    if token in FALSE_TOKENS:
        return None if token in ("", "-") else False
    raise ValueError(f"cannot interpret {value!r} as a true/false flag")


def _coerce_series(s: pd.Series, dtype: pa.DataType) -> pd.Series:
    """Coerce a pandas Series towards the pandas equivalent of an Arrow type."""
    if dtype in _DATE_TYPES or dtype in _TS_TYPES:
        out = pd.to_datetime(s, errors="coerce", utc=False)
        if getattr(out.dtype, "tz", None) is not None:
            out = out.dt.tz_convert("UTC").dt.tz_localize(None)
        if dtype in _DATE_TYPES:
            out = out.dt.floor("D")
        return out
    if pa.types.is_boolean(dtype):
        if pd.api.types.is_bool_dtype(s.dtype):
            return s.astype("boolean")
        # Extracts carry flags as "Y"/"N", "true"/"false", "1"/"0" or "X".
        mapped = s.map(_as_bool)
        return mapped.astype("boolean")
    if pa.types.is_floating(dtype):
        return pd.to_numeric(s, errors="coerce").astype("float64")
    if pa.types.is_integer(dtype):
        numeric = pd.to_numeric(s, errors="coerce")
        bits = 64 if pa.types.is_int64(dtype) else 32 if pa.types.is_int32(dtype) else 16
        return numeric.round().astype(f"Int{bits}")
    # strings
    return s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))


def conform(df: pd.DataFrame, table: Table, *, strict: bool = True) -> pd.DataFrame:
    """Return ``df`` with exactly ``table``'s columns, in order, correctly typed.

    Missing optional columns are added as nulls.  Extra columns are dropped.
    With ``strict`` a missing required column raises instead.
    """
    out = pd.DataFrame(index=df.index)
    for col in table.columns:
        if col.name in df.columns:
            out[col.name] = _coerce_series(df[col.name], col.dtype)
        else:
            if col.required and strict and col.default is None:
                raise ValueError(
                    f"required column {col.name!r} missing from frame for table {table.name!r}"
                )
            value = col.default
            out[col.name] = _coerce_series(pd.Series([value] * len(df), index=df.index), col.dtype)
    if strict:
        for col in table.columns:
            if col.required and out[col.name].isna().any():
                bad = int(out[col.name].isna().sum())
                raise ValueError(
                    f"column {col.name!r} of table {table.name!r} is required but has "
                    f"{bad} null value(s)"
                )
    return out


def to_arrow(df: pd.DataFrame, table: Table, *, strict: bool = True) -> pa.Table:
    """Conform ``df`` and convert it to an Arrow table on ``table``'s schema."""
    conformed = conform(df, table, strict=strict)
    return pa.Table.from_pandas(
        conformed, schema=table.arrow_schema, preserve_index=False, safe=False
    )


def empty_frame(table: Table) -> pd.DataFrame:
    """An empty, correctly typed frame for ``table``."""
    return table.arrow_schema.empty_table().to_pandas()


def _build_glossary() -> dict[str, str]:
    """One description per column name, shared across the tables.

    Columns such as ``subnominal`` and ``period`` appear in several tables and
    mean the same thing in each, so they are described once.
    """
    glossary: dict[str, str] = {
        "run_id": "Reconciliation run the row belongs to.",
        "nominal": "Nominal / GL account code.",
        "subnominal": "Subnominal (sub-account) code.",
        "subnominal_name": "Human readable subnominal name.",
        "owner": "Accountable owner of the subnominal.",
        "period": "Fiscal period, formatted YYYY-MM.",
        "side": "Which side of the reconciliation: 'gl' or 'source'.",
        "document_number": "Accounting document number.",
        "document_line": "Line item within the document.",
        "posting_date": "Date the entry hit the ledger.",
        "match_ref": "Normalised matching reference used by the engine.",
        "amount_base": "Signed amount in reporting currency.",
        "amount_minor": "Amount in integer minor units, for exact matching.",
        "currency": "Document currency.",
        "description": "Free text narrative.",
        "counterparty": "Customer / supplier / counterparty id.",
        "match_id": "Identifier of the match the line belongs to.",
        "match_stage": "Matching rule that produced the match.",
        "match_cardinality": "one_to_one / one_to_many / many_to_many.",
        "match_key": "Key value the match was made on.",
        "amount_diff": "Signed residual: GL side minus source side.",
        "break_type": "Break classification.",
        "gl_amount_base": "GL side amount in reporting currency.",
        "source_amount_base": "Source side amount in reporting currency.",
        "gl_entry_count": "Number of GL side lines.",
        "source_entry_count": "Number of source side lines.",
        "difference": "gl_amount_base minus source_amount_base.",
        "abs_difference": "Absolute value of the difference.",
        "break_count": "Number of reconciling items.",
        "abs_break_amount": "Absolute value of the break amount.",
        "as_of_date": "Date reconciling items are aged against.",
        "period_from": "First fiscal period in scope.",
        "period_to": "Last fiscal period in scope.",
        "status": "Outcome classification for the row.",
        "match_rate": "Share of lines matched, 0-1.",
        "severity": "HIGH / MEDIUM / LOW.",
        "notes": "Free text recorded against the run.",
        "started_at": "UTC timestamp the run began.",
        "finished_at": "UTC timestamp the run completed.",
        "duration_seconds": "Wall clock duration of the run.",
        "engine_version": "Version of the reconciliation engine.",
        "run_type": "full / period.",
        "subnominal_count": "Distinct subnominals in scope.",
        "subnominal_break_count": "Subnominal positions outside tolerance.",
        "matched_entry_count": "Lines explained by a match.",
        "unmatched_entry_count": "Lines left unexplained.",
        "break_id": "Stable identifier for the reconciling item within the run.",
        "within_tolerance": "True when the residual on the match is inside tolerance.",
        "max_date_diff_days": "Widest posting date gap inside the match.",
        "gl_entry_ids": "Pipe separated GL side entry ids.",
        "source_entry_ids": "Pipe separated source side entry ids.",
        "matched_gl_amount": "GL side amount sitting inside matched sets.",
        "matched_source_amount": "Source side amount sitting inside matched sets.",
        "unmatched_gl_amount": "GL side amount with no counterpart.",
        "unmatched_source_amount": "Source side amount with no counterpart.",
        "unmatched_gl_count": "GL side lines with no counterpart.",
        "unmatched_source_count": "Source side lines with no counterpart.",
        "proof_ok": "True when the difference is fully explained by the breaks.",
    }
    # Anything spelled out on a table definition wins, with entries first so
    # the canonical grain sets the house description.
    for table in (ENTRIES, RECON_DOCUMENTS, RECON_MATCHES, RECON_SUBNOMINAL, RECON_BREAKS, RUNS):
        for column in table.columns:
            if column.description and column.name not in glossary:
                glossary[column.name] = column.description
    return glossary


COLUMN_GLOSSARY: dict[str, str] = _build_glossary()


def describe(tables: Iterable[Table] | None = None) -> pd.DataFrame:
    """A data dictionary across the canonical tables."""
    rows = []
    for t in tables if tables is not None else ALL_TABLES.values():
        for c in t.columns:
            rows.append(
                {
                    "table": t.name,
                    "column": c.name,
                    "arrow_type": str(c.dtype),
                    "required": c.required,
                    "partition_key": c.name in t.partition_by,
                    "description": c.description or COLUMN_GLOSSARY.get(c.name, ""),
                }
            )
    return pd.DataFrame(rows)
