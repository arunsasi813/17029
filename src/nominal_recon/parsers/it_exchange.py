"""IT exchange details parser (specification sections 3 and 13).

An Excel workbook appended as a distinct source.  Legacy M692 negates
``EXCAMT`` for ``PROTYP = R``, leaves other signs unchanged, and labels S/R as
Sale/Refund.  Two legacy behaviours are deliberately **not** reproduced:

* the hard-coded January to September 2026 window is replaced by configured
  coverage;
* the substring account filter is replaced by an exact account mapping.

The legacy sheet is ``Select slpmoptrn`` while the sample workbook's differs,
so the sheet is configured or validated rather than taken by position.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_SOURCE
from .base import (
    ParseResult,
    RejectCollector,
    coverage_from,
    dominant_month,
    money_column,
    parse_amounts,
    parse_dates,
    read_excel,
    resolve_coverage,
    text,
)

REQUIRED = ("DOCNUM", "PROTYP", "EXCAMT", "ACCCOD")

REFUND_PROCEDURE = "R"


def apply_procedure_sign(amount_scaled: int | None, procedure_type: str | None) -> int | None:
    """Negate the exchange amount for a refund procedure type."""
    if amount_scaled is None:
        return None
    if (procedure_type or "").strip().upper() == REFUND_PROCEDURE:
        return -int(amount_scaled)
    return int(amount_scaled)


def label_for(procedure_type: str | None) -> str:
    return "Refund" if (procedure_type or "").strip().upper() == REFUND_PROCEDURE else "Sale"


def parse(
    path: str | Path,
    *,
    cfg,
    source_file_id: str,
    generation: str = "Official",
    coverage_month: str | None = None,
    sheet: str | None = None,
    **_: Any,
) -> ParseResult:
    frame, preamble = read_excel(path, REQUIRED, sheet=sheet)
    rejects = RejectCollector("IT_EXCHANGE")
    rows = len(frame)

    procedure = text(frame, "PROTYP")
    account_raw = text(frame, "ACCCOD")
    exchange_raw = parse_amounts(frame, "EXCAMT", rejects, scale=SCALE_SOURCE)
    ftn_dates = parse_dates(frame, "FTNDAT", rejects)

    subnominal_ids: list[str | None] = []
    for index in range(rows):
        resolved = cfg.resolve_account(account_raw[index])
        subnominal_ids.append(resolved)
        if resolved is None and account_raw[index] is not None:
            rejects.add(
                index,
                "SCOPE_UNKNOWN",
                f"ACCCOD {account_raw[index]!r} is not in the approved account mapping; "
                "the legacy substring filter is not used",
                field_name="ACCCOD",
                raw_value=account_raw[index],
                raw_record=frame.iloc[index],
            )

    exch_ref = [
        _join(a, b) for a, b in zip(text(frame, "EXCFTNNUM"), text(frame, "EXCFINYER"))
    ]
    origin_ref = [_join(a, b) for a, b in zip(text(frame, "FTNNUM"), text(frame, "FINYER"))]

    out = pd.DataFrame(
        {
            "it_line_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "coverage_month": coverage_month,
            "carrier": text(frame, "CARNUMCOD"),
            "document": text(frame, "DOCNUM"),
            "procedure_type": procedure,
            "exchange_raw": money_column(exchange_raw),
            "exchange_signed": money_column(
                [apply_procedure_sign(exchange_raw[i], procedure[i]) for i in range(rows)]
            ),
            "account_raw": account_raw,
            "subnominal_id": subnominal_ids,
            "ftn_date": ftn_dates,
            "exchange_ref": exch_ref,
            "origin_ref": origin_ref,
            "file_seq": text(frame, "FILSEQNUM"),
            "sale_refund_raw": [label_for(p) for p in procedure],
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    coverage_month, provenance, declared_clash = resolve_coverage(
        dominant_month(ftn_dates), coverage_month
    )
    accepted = accepted.assign(coverage_month=coverage_month)

    start, end = coverage_from(ftn_dates)
    return ParseResult(
        source_type="IT_EXCHANGE",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "coverage_provenance": provenance,
            "coverage_declared_month": declared_clash,
            "accounts": sorted({a for a in account_raw if a}),
        },
        observed_row_count=rows,
        observed_coverage_start=start,
        observed_coverage_end=end,
        coverage_month=coverage_month,
    )


def _join(left: str | None, right: str | None) -> str | None:
    parts = [p for p in (left, right) if p]
    return "/".join(parts) if parts else None
