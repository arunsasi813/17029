"""Receivables parser (specification sections 3 and 13).

Receivables is **not** referenced in the supplied M692 append.  It is parsed
and stored so the data is available, but it contributes nothing to generation
until ``receivables_enabled`` is turned on after scope, signs and allocation
have been validated.

A single amount may cover several tickets.  Section 3: *"A single amount
covering multiple tickets must not be repeated on every ticket."*  The money
therefore stays on one row and the candidate tickets go to a separate
relation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_SOURCE
from .base import (
    ParseResult,
    RejectCollector,
    money_column,
    parse_amounts,
    parse_period,
    read_excel,
    text,
)
from .ccd4009 import normalise_invoice_ref

REQUIRED = ("Invoice/Credit Note", "Document Number")

_TICKET_SPLIT = re.compile(r"[,;/\s]+")


def split_tickets(value: Any) -> list[str]:
    """Candidate tickets on a receivables row; may be none or many."""
    if value is None:
        return []
    token = str(value).strip()
    if not token:
        return []
    return [p for p in (p.strip() for p in _TICKET_SPLIT.split(token)) if p]


def parse(
    path: str | Path,
    *,
    cfg,
    source_file_id: str,
    generation: str = "Official",
    sheet: str | None = None,
    **_: Any,
) -> ParseResult:
    frame, preamble = read_excel(path, REQUIRED, sheet=sheet)
    rejects = RejectCollector("RECEIVABLES")
    rows = len(frame)

    invoice_raw = text(frame, "Invoice/Credit Note")
    month_raw = text(frame, "Invoice/Credit Note - Month")
    documents = text(frame, "Document Number")

    invoice_amount = parse_amounts(
        frame, "Invoice/Credit Note - Amount", rejects, scale=SCALE_SOURCE
    )
    billed_amount = parse_amounts(frame, "Billed Amount", rejects, scale=SCALE_SOURCE)

    months: list[str | None] = []
    for index in range(rows):
        try:
            months.append(parse_period(month_raw[index]))
        except ValueError as exc:
            months.append(None)
            rejects.add(
                index,
                "INVALID_SCHEMA",
                f"Invoice/Credit Note - Month: {exc}",
                field_name="Invoice/Credit Note - Month",
                raw_value=month_raw[index],
                raw_record=frame.iloc[index],
            )

    tickets = [split_tickets(d) for d in documents]
    normalised = [
        normalise_invoice_ref(v, cfg.ccd.invoice_ref_pattern, cfg.ccd.invoice_ref_suffix)[0]
        for v in invoice_raw
    ]

    reasons: list[str | None] = []
    for index in range(rows):
        if not tickets[index]:
            reasons.append("No ticket supplied; the amount is unallocated.")
        elif len(tickets[index]) > 1:
            reasons.append(
                f"{len(tickets[index])} tickets share this amount; allocation is not supplied."
            )
        else:
            reasons.append(None)

    out = pd.DataFrame(
        {
            "receivables_line_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "invoice_month": months,
            "invoice_ref": invoice_raw,
            "invoice_ref_of_format": normalised,
            "invoice_amount": money_column(invoice_amount),
            "billed_amount": money_column(billed_amount),
            "currency": text(frame, "Billing Currency"),
            "acquirer_account": text(frame, "Acquirer Account"),
            "ticket_count": [len(t) for t in tickets],
            "reason": reasons,
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    ticket_rows = [
        {
            "receivables_line_id": out.loc[index, "receivables_line_id"],
            "invoice_month": months[index],
            "document": ticket,
            "position": position,
        }
        for index in range(rows)
        if index not in rejected_rows
        for position, ticket in enumerate(tickets[index], start=1)
    ]

    return ParseResult(
        source_type="RECEIVABLES",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "rows_without_ticket": int(sum(1 for t in tickets if not t)),
            "rows_with_many_tickets": int(sum(1 for t in tickets if len(t) > 1)),
            "enabled_for_generation": cfg.receivables_enabled,
        },
        observed_row_count=rows,
        side_frames={"receivables_ticket": pd.DataFrame(ticket_rows)},
    )
