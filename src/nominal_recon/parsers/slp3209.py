"""SLP3209 audit-trail parser (specification sections 3 and 13).

Pipe-delimited, with a report header that identifies the account and
coverage.  Three business rules live here:

* the **middle segment** of ``Other Reference`` supplies the document number
  for legacy M692, with the carrier and the original reference preserved.  An
  absent or invalid middle segment yields a reason, never an invented ticket.
* for **PAX Level2**, a positive default-currency value is a Sale and a
  negative one a Refund; every other JV source is ``Others``.
* ``PGE Exchange Rate JV`` and ``PGE Invoice`` are excluded from the legacy
  append.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_AED, SCALE_SOURCE
from .base import (
    ParseResult,
    RejectCollector,
    coverage_from,
    dominant_month,
    money_column,
    parse_amounts,
    parse_dates,
    read_delimited,
    resolve_coverage,
    text,
)

SEP = "|"

REQUIRED = (
    "Reference No",
    "JV Source",
    "Other Reference",
    "Account Code",
    "Amount",
)

#: Section 3: excluded from the legacy M692 append.
EXCLUDED_JV_SOURCES = ("PGE Exchange Rate JV", "PGE Invoice")

#: Section 3: the JV source whose sign decides Sale against Refund.
PAX_LEVEL2 = "PAX Level2"

#: ``Other Reference`` is slash delimited: carrier / document / financial year.
#: Only the slash separates segments - a hyphen inside a segment, such as the
#: "26-27" financial year, must not split it.
_SEGMENT_SPLIT = re.compile(r"[/\\]")


def split_other_reference(value: Any) -> tuple[str | None, str | None, bool]:
    """Return ``(carrier, document, ok)`` from ``Other Reference``.

    The document is the middle segment.  ``ok`` is ``False`` when there is no
    usable middle segment, so the caller raises ``DOCUMENT_MISSING`` instead
    of fabricating one.
    """
    if value is None:
        return None, None, False
    token = str(value).strip()
    if not token:
        return None, None, False
    parts = [p.strip() for p in _SEGMENT_SPLIT.split(token) if p.strip()]
    if len(parts) < 3:
        return (parts[0] if parts else None), None, False
    carrier = parts[0]
    # The document is the middle segment: with the canonical
    # carrier/document/year shape that is the second of three.
    document = parts[len(parts) // 2]
    if not document or not re.fullmatch(r"[A-Za-z0-9]+", document):
        return carrier, None, False
    return carrier, document, True


def classify(jv_source: str | None, default_amount_scaled: int | None) -> str:
    """Sale / Refund / Others for one SLP row."""
    if (jv_source or "").strip().casefold() != PAX_LEVEL2.casefold():
        return "Others"
    if default_amount_scaled is None:
        return "Others"
    if default_amount_scaled > 0:
        return "Sale"
    if default_amount_scaled < 0:
        return "Refund"
    return "Others"


def parse(
    path: str | Path,
    *,
    cfg,
    source_file_id: str,
    generation: str = "Official",
    coverage_month: str | None = None,
    **_: Any,
) -> ParseResult:
    frame, preamble = read_delimited(path, SEP, REQUIRED)
    rejects = RejectCollector("SLP3209")
    rows = len(frame)

    jv_source = text(frame, "JV Source")
    other_ref = text(frame, "Other Reference")
    account_raw = text(frame, "Account Code")

    charged = parse_amounts(frame, "Amount", rejects, scale=SCALE_SOURCE)
    default_amount = parse_amounts(
        frame, "Amount in Default Currency", rejects, scale=SCALE_AED
    )
    ftn_dates = parse_dates(frame, "FTN Date", rejects)

    carriers: list[str | None] = []
    documents: list[str | None] = []
    parse_ok: list[bool] = []
    for index in range(rows):
        carrier, document, ok = split_other_reference(other_ref[index])
        carriers.append(carrier)
        documents.append(document)
        parse_ok.append(ok)

    subnominal_ids = [cfg.resolve_account(a) for a in account_raw]
    classes = [classify(jv_source[i], default_amount[i]) for i in range(rows)]

    out = pd.DataFrame(
        {
            "slp_line_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "coverage_month": coverage_month,
            "generation": generation,
            "jv_ref": text(frame, "Reference No"),
            "fiscal_year_raw": text(frame, "Fin. Year"),
            "jv_source_raw": jv_source,
            "other_ref_raw": other_ref,
            "carrier": carriers,
            "document": documents,
            "document_parse_ok": parse_ok,
            "account_raw": account_raw,
            "subnominal_id": subnominal_ids,
            "cost_centre": text(frame, "Cost Centre"),
            "rc": text(frame, "Reco. Code"),
            "transaction_currency": text(frame, "Currency Code"),
            "charged_amount": money_column(charged),
            "default_amount": money_column(default_amount),
            "sale_refund_raw": classes,
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    # The excluded JV sources are dropped from the append, not rejected: they
    # are valid rows that this rule profile does not consume.
    excluded = {s.casefold() for s in EXCLUDED_JV_SOURCES}
    is_excluded = out["jv_source_raw"].map(
        lambda v: (v or "").strip().casefold() in excluded
    )
    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[
        ~is_excluded & ~out["source_row"].isin(rejected_rows)
    ].reset_index(drop=True)

    coverage_month, provenance, declared_clash = resolve_coverage(
        dominant_month(ftn_dates), coverage_month
    )
    accepted = accepted.assign(coverage_month=coverage_month)

    start, end = coverage_from(ftn_dates)
    return ParseResult(
        source_type="SLP3209",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "coverage_provenance": provenance,
            "coverage_declared_month": declared_clash,
            "excluded_jv_source_rows": int(is_excluded.sum()),
            "jv_sources": sorted({s for s in jv_source if s}),
            "accounts": sorted({a for a in account_raw if a}),
        },
        observed_row_count=rows,
        excluded_row_count=int((is_excluded & ~out["source_row"].isin(rejected_rows)).sum()),
        observed_coverage_start=start,
        observed_coverage_end=end,
        coverage_month=coverage_month,
    )
