"""Map raw feeds onto the canonical entry schema.

Normalisation is the only place that knows about the shape of a source
system.  Everything downstream works on the canonical columns defined in
:mod:`nominal_recon.schema`.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from . import schema as sch
from .config import MatchingConfig, ReconConfig, SourceConfig
from .storage import utc_now

UNASSIGNED = "UNASSIGNED"


# --------------------------------------------------------------------------
# Scalar helpers
# --------------------------------------------------------------------------


def to_minor(amounts: pd.Series, *, scale: int = 100) -> pd.Series:
    """Convert a float amount to integer minor units (pence/cents).

    Float money cannot be compared with ``==``; the engine therefore matches
    on these integers and only ever uses the float for presentation.
    """
    numeric = pd.to_numeric(amounts, errors="coerce").fillna(0.0).astype("float64")
    # np.rint is half-to-even; shift by a tiny epsilon in the direction of the
    # sign so that exact .005 cases round half away from zero as accountants
    # expect.
    shifted = numeric * scale
    nudged = shifted + np.where(shifted >= 0, 1e-9, -1e-9)
    return pd.Series(np.rint(nudged).astype("int64"), index=amounts.index)


def from_minor(minor: pd.Series, *, scale: int = 100) -> pd.Series:
    return pd.to_numeric(minor, errors="coerce").astype("float64") / scale


def normalize_reference(
    values: pd.Series,
    cfg: MatchingConfig | None = None,
) -> pd.Series:
    """Clean a matching reference so the two systems can meet in the middle.

    Removes punctuation and whitespace, optionally upper-cases and strips
    leading zeros, and blanks out anything shorter than the configured
    minimum so that stubs like ``"0"`` or ``"-"`` never match each other.
    """
    cfg = cfg or MatchingConfig()
    text = values.astype(object).map(lambda v: "" if v is None or pd.isna(v) else str(v))
    text = text.str.strip()
    if cfg.reference_uppercase:
        text = text.str.upper()
    if cfg.reference_strip_chars:
        pattern = "[" + re.escape(cfg.reference_strip_chars) + r"\s]"
        text = text.str.replace(pattern, "", regex=True)
    if cfg.reference_strip_leading_zeros:
        # Strip the zero padding in front of the numeric part, keeping any
        # alphabetic prefix, so "PAY-000123" and "PAY123" meet as "PAY123"
        # and "0001234" becomes "1234".
        stripped = text.str.replace(r"^([A-Za-z]*)0+(?=\d)", r"\1", regex=True)
        text = stripped.where(stripped.str.len() > 0, text)
    too_short = text.str.len() < max(cfg.reference_min_length, 1)
    return text.mask(too_short, None).replace({"": None})


def derive_period(dates: pd.Series) -> pd.Series:
    """Calendar-month fiscal period as ``YYYY-MM``."""
    parsed = pd.to_datetime(dates, errors="coerce")
    return parsed.dt.strftime("%Y-%m")


def period_to_year(periods: pd.Series) -> pd.Series:
    return pd.to_numeric(periods.astype(str).str.slice(0, 4), errors="coerce")


def _key_column(df: pd.DataFrame, name: str) -> pd.Series:
    """A string view of a column that may be absent or null."""
    if name not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype=object)
    return (
        df[name]
        .astype(object)
        .map(lambda v: "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v))
    )


def build_entry_ids(df: pd.DataFrame) -> pd.Series:
    """Deterministic, collision-safe surrogate key for a ledger line.

    Re-ingesting the same file yields the same ids, so a run is reproducible
    and entries can be de-duplicated on ``entry_id``.
    """
    parts = [
        _key_column(df, "side"),
        _key_column(df, "source_name"),
        _key_column(df, "company_code"),
        _key_column(df, "nominal"),
        _key_column(df, "subnominal"),
        _key_column(df, "document_number"),
        _key_column(df, "document_line"),
        pd.to_datetime(df["posting_date"], errors="coerce").dt.strftime("%Y%m%d").fillna(""),
        _key_column(df, "amount_minor"),
    ]
    base = parts[0].str.cat(parts[1:], sep="|")
    # Disambiguate genuine duplicate lines rather than letting ids collide.
    occurrence = base.groupby(base).cumcount().astype(str)
    keyed = base.str.cat(occurrence, sep="#")
    return keyed.map(lambda v: hashlib.sha1(v.encode("utf-8")).hexdigest()[:20])


# --------------------------------------------------------------------------
# Source normalisation
# --------------------------------------------------------------------------


def _mapped_frame(raw: pd.DataFrame, source: SourceConfig) -> pd.DataFrame:
    """Rename source columns to canonical names and apply constants."""
    out = pd.DataFrame(index=raw.index)
    missing: list[str] = []
    for canonical, source_col in source.column_map.items():
        if canonical not in {c.name for c in sch.ENTRIES.columns}:
            raise ValueError(
                f"source {source.name!r}: {canonical!r} is not a canonical entries column"
            )
        if source_col not in raw.columns:
            missing.append(source_col)
            continue
        out[canonical] = raw[source_col]
    if missing:
        raise ValueError(
            f"source {source.name!r}: column(s) {missing} not present in the input file; "
            f"available columns: {sorted(raw.columns)}"
        )
    for canonical, value in source.constants.items():
        out[canonical] = value
    return out


def _resolve_amount(raw: pd.DataFrame, out: pd.DataFrame, source: SourceConfig) -> pd.Series:
    """Build the signed document-currency amount."""
    if source.amount_from_debit_credit:
        spec = source.amount_from_debit_credit
        debit_col = spec.get("debit")
        credit_col = spec.get("credit")
        for col in (debit_col, credit_col):
            if col and col not in raw.columns:
                raise ValueError(
                    f"source {source.name!r}: debit/credit column {col!r} not in input"
                )
        debit = (
            pd.to_numeric(raw[debit_col], errors="coerce").fillna(0.0)
            if debit_col
            else pd.Series(0.0, index=raw.index)
        )
        credit = (
            pd.to_numeric(raw[credit_col], errors="coerce").fillna(0.0)
            if credit_col
            else pd.Series(0.0, index=raw.index)
        )
        amount = debit - credit
    elif "amount" in out.columns:
        amount = pd.to_numeric(out["amount"], errors="coerce")
    else:
        raise ValueError(
            f"source {source.name!r}: map 'amount' or set amount_from_debit_credit"
        )
    if source.sign == "invert":
        amount = -amount
    return amount.astype("float64")


def _resolve_subnominal(
    out: pd.DataFrame, source: SourceConfig, cfg: ReconConfig
) -> pd.Series:
    """Work out the subnominal for every row."""
    if "subnominal" in out.columns and out["subnominal"].notna().any():
        values = out["subnominal"]
    elif source.subnominal_from:
        column = source.subnominal_from
        if column not in out.columns:
            raise ValueError(
                f"source {source.name!r}: subnominal_from={column!r} is not a mapped column"
            )
        values = out[column]
        if source.subnominal_regex:
            extracted = (
                values.astype(str).str.extract(source.subnominal_regex, expand=False)
            )
            values = extracted
    else:
        values = pd.Series([None] * len(out), index=out.index)

    cleaned = (
        values.astype(object)
        .map(lambda v: None if v is None or pd.isna(v) else str(v).strip())
        .replace({"": None})
    )
    fallback = f"{cfg.nominal}.{UNASSIGNED}"
    return cleaned.fillna(fallback)


def _apply_filters(df: pd.DataFrame, source: SourceConfig) -> pd.DataFrame:
    """Apply the declarative row filters from the source configuration."""
    filters = source.filters or {}
    unknown = set(filters) - {
        "nominal_in",
        "subnominal_in",
        "subnominal_not_in",
        "equals",
        "period_from",
        "period_to",
        "exclude_zero_amounts",
        "exclude_reversals",
    }
    if unknown:
        raise ValueError(f"source {source.name!r}: unsupported filter(s) {sorted(unknown)}")

    mask = pd.Series(True, index=df.index)
    if "nominal_in" in filters:
        mask &= df["nominal"].isin([str(v) for v in filters["nominal_in"]])
    if "subnominal_in" in filters:
        mask &= df["subnominal"].isin([str(v) for v in filters["subnominal_in"]])
    if "subnominal_not_in" in filters:
        mask &= ~df["subnominal"].isin([str(v) for v in filters["subnominal_not_in"]])
    for column, value in (filters.get("equals") or {}).items():
        if column not in df.columns:
            raise ValueError(f"source {source.name!r}: filter column {column!r} not available")
        values = value if isinstance(value, list) else [value]
        mask &= df[column].astype(str).isin([str(v) for v in values])
    if filters.get("period_from"):
        mask &= df["period"] >= str(filters["period_from"])
    if filters.get("period_to"):
        mask &= df["period"] <= str(filters["period_to"])
    if filters.get("exclude_zero_amounts"):
        mask &= df["amount_minor"] != 0
    if filters.get("exclude_reversals"):
        mask &= ~df["is_reversal"].fillna(False).astype(bool)
    return df[mask].copy()


def normalize_source(
    raw: pd.DataFrame,
    source: SourceConfig,
    cfg: ReconConfig,
    *,
    batch_id: str,
    source_file: str | None = None,
) -> pd.DataFrame:
    """Turn one raw frame into canonical, schema-conformed entries."""
    raw = raw.reset_index(drop=True)
    out = _mapped_frame(raw, source)

    out["side"] = source.side
    out["source_name"] = source.name
    out["source_system"] = source.system or source.name
    if "nominal" not in out.columns:
        out["nominal"] = cfg.nominal
    out["nominal"] = out["nominal"].astype(object).map(
        lambda v: cfg.nominal if v is None or pd.isna(v) else str(v).strip()
    )

    out["subnominal"] = _resolve_subnominal(out, source, cfg)

    amount = _resolve_amount(raw, out, source)
    out["amount"] = amount
    if "amount_base" in out.columns:
        base = pd.to_numeric(out["amount_base"], errors="coerce")
        if source.sign == "invert":
            base = -base
        out["amount_base"] = base.fillna(amount)
    else:
        out["amount_base"] = amount
    out["amount_minor"] = to_minor(out["amount_base"])
    out["drcr"] = np.where(out["amount_base"] >= 0, "D", "C")

    if "posting_date" not in out.columns:
        raise ValueError(f"source {source.name!r}: 'posting_date' must be mapped")
    out["posting_date"] = pd.to_datetime(out["posting_date"], errors="coerce")
    if out["posting_date"].isna().any():
        bad = int(out["posting_date"].isna().sum())
        raise ValueError(
            f"source {source.name!r}: {bad} row(s) have an unparseable posting_date"
        )
    if "document_date" not in out.columns:
        out["document_date"] = out["posting_date"]

    if "period" not in out.columns or out["period"].isna().all():
        out["period"] = derive_period(out["posting_date"])
    else:
        out["period"] = out["period"].astype(str).str.strip()
    if "fiscal_year" not in out.columns or pd.isna(out["fiscal_year"]).all():
        out["fiscal_year"] = period_to_year(out["period"])

    if "document_number" not in out.columns:
        raise ValueError(f"source {source.name!r}: 'document_number' must be mapped")
    out["document_number"] = out["document_number"].astype(object).map(
        lambda v: "" if v is None or pd.isna(v) else str(v).strip()
    )

    reference = out["reference"] if "reference" in out.columns else pd.Series(
        [None] * len(out), index=out.index
    )
    for fallback in source.reference_fallbacks:
        if fallback in out.columns:
            reference = reference.astype(object).where(
                reference.notna() & (reference.astype(str).str.strip() != ""),
                out[fallback],
            )
    out["reference"] = reference
    out["match_ref"] = normalize_reference(reference, cfg.matching)
    missing_ref = out["match_ref"].isna()
    out.loc[missing_ref, "match_ref"] = normalize_reference(
        out.loc[missing_ref, "document_number"], cfg.matching
    )

    if "currency" not in out.columns:
        out["currency"] = cfg.base_currency
    if "is_reversal" not in out.columns:
        out["is_reversal"] = False

    names = cfg.subnominal_index
    out["subnominal_name"] = out["subnominal"].map(
        lambda code: names[code].name if code in names else None
    )

    out["batch_id"] = batch_id
    out["ingested_at"] = utc_now()
    out["source_file"] = source_file
    out["source_row"] = np.arange(len(out), dtype="int64")

    out["entry_id"] = build_entry_ids(out)

    out = _apply_filters(out, source)
    return sch.conform(out, sch.ENTRIES, strict=True)


def dedupe_entries(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows whose ``entry_id`` already appears; returns (frame, dropped)."""
    if df.empty:
        return df, 0
    before = len(df)
    deduped = df.drop_duplicates(subset=["entry_id"], keep="last").reset_index(drop=True)
    return deduped, before - len(deduped)


def summarise_entries(df: pd.DataFrame) -> pd.DataFrame:
    """Row counts and balances by side, period and subnominal."""
    if df.empty:
        return pd.DataFrame(
            columns=["side", "period", "subnominal", "entry_count", "amount_base"]
        )
    grouped = (
        df.groupby(["side", "period", "subnominal"], dropna=False)
        .agg(entry_count=("entry_id", "size"), amount_base=("amount_base", "sum"))
        .reset_index()
    )
    return grouped.sort_values(["period", "subnominal", "side"]).reset_index(drop=True)


def canonical_columns() -> list[str]:
    return sch.ENTRIES.column_names


def required_source_columns() -> list[str]:
    """Canonical columns a source must supply (directly or via constants)."""
    return ["document_number", "posting_date", "amount"]
