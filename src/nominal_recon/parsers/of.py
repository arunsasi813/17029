"""OF ledger dump parser (specification section 13, OF row).

The OF dump is the financial control source and the origin of the OF-derived
Manual Invoice and Spreadsheet contributions.  It is tab-delimited.

Two cautions from the specification are built in here:

* ``Document Number`` is the OF *journal* document, not a ticket, and neither
  it nor the feeder reference is a unique line identifier.  It is carried as
  ``journal_doc`` and never silently treated as a document.
* generation is validated on the **posting period**, not the invoice date.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_AED, SCALE_SOURCE
from .base import (
    ParseResult,
    RejectCollector,
    first_text,
    coverage_from,
    dominant_month,
    dominant_period,
    resolve_coverage,
    month_of,
    money_column,
    parse_amounts,
    parse_dates,
    parse_period,
    read_delimited,
    text,
)

SEP = "\t"

REQUIRED = (
    "Nominal",
    "Sub Nominal",
    "Financial Period",
    "Accounted Value",
    "Currency",
)


def normalise_invoice_ref(value: Any) -> str | None:
    """The OF invoice reference in its comparison form.

    OF already carries the reference in the compared shape, so this only
    trims and upper-cases.  Section 4.1 warns against broadly stripping
    characters from all invoice ids, so nothing else is removed here.
    """
    if value is None:
        return None
    token = str(value).strip().upper()
    return token or None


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
    rejects = RejectCollector("OF")
    rows = len(frame)

    nominal = text(frame, "Nominal")
    subnominal_raw = text(frame, "Sub Nominal")
    period_raw = text(frame, "Financial Period")
    year_raw = text(frame, "Financial Year")

    periods: list[str | None] = []
    for index in range(rows):
        try:
            periods.append(parse_period(period_raw[index], year_raw[index]))
        except ValueError as exc:
            periods.append(None)
            rejects.add(
                index,
                "INVALID_SCHEMA",
                str(exc),
                field_name="Financial Period",
                raw_value=period_raw[index],
                raw_record=frame.iloc[index],
            )

    gl_dates = parse_dates(frame, "GL Date", rejects)
    invoice_dates = parse_dates(frame, "Invoice Date", rejects)
    entered = parse_amounts(frame, "Entered Value", rejects, scale=SCALE_SOURCE)
    accounted = parse_amounts(frame, "Accounted Value", rejects, scale=SCALE_AED, required=True)

    # Accepted spellings of the OF invoice reference, in order. The legacy
    # dump and the live report do not title this field alike.
    invoice_raw, invoice_column = first_text(
        frame,
        ("Invoice Number", "Invoice Id", "Invoice ID", "Invoice No", "Invoice/Credit Note"),
    )
    # The sample dump names the journal document column "Book/Document Number";
    # the OF field itself is "Document Number". Accept either spelling.
    journal, journal_column = first_text(
        frame, ("Document Number", "Book/Document Number")
    )

    subnominal_ids: list[str | None] = []
    for index in range(rows):
        resolved = cfg.resolve_subnominal(subnominal_raw[index])
        subnominal_ids.append(resolved)
        if resolved is None and subnominal_raw[index] is not None:
            rejects.add(
                index,
                "SCOPE_UNKNOWN",
                f"Sub Nominal {subnominal_raw[index]!r} is not in the approved mapping",
                field_name="Sub Nominal",
                raw_value=subnominal_raw[index],
                raw_record=frame.iloc[index],
            )

    out = pd.DataFrame(
        {
            "of_line_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "nominal": nominal,
            "subnominal_raw": subnominal_raw,
            "subnominal_id": subnominal_ids,
            "period": periods,
            "financial_period_raw": period_raw,
            "financial_year_raw": year_raw,
            "gl_date": gl_dates,
            "entered_amount": money_column(entered),
            "entered_currency": text(frame, "Currency"),
            "accounted_aed": money_column(accounted),
            "invoice_id_raw": invoice_raw,
            "invoice_ref_normalised": [normalise_invoice_ref(v) for v in invoice_raw],
            "invoice_date": invoice_dates,
            "invoice_month": [month_of(d) for d in invoice_dates],
            "journal_doc": journal,
            "doc_seq_name": text(frame, "Document Seq Name"),
            "feeder_ref": text(frame, "Feeder Ref No."),
            "category": text(frame, "Category"),
            "batch_source": text(frame, "Batch Source"),
            "source_module": text(frame, "Source Module"),
            "rc": text(frame, "Reconciliation Code"),
            "cost_centre": text(frame, "Cost Center"),
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    start, end = coverage_from(gl_dates)

    # Section 13: *"generation is validated on the posting period, not the
    # invoice date"*.  The Financial Period is what the file states its posting
    # period to be, so it decides the month the file is filed under; the GL
    # Date is a fallback for a file that states none.  Filing by GL Date would
    # put a 31-JUL posting that belongs to period AUG-26 under July, where the
    # August run would never find it - and the OF file is the control, so that
    # row would simply be absent from the tie.
    stated_period = dominant_period(periods)
    gl_month = dominant_month(gl_dates)
    observed = stated_period or gl_month
    month, provenance, declared_clash = resolve_coverage(observed, coverage_month)
    period_clash = (
        gl_month if stated_period and gl_month and gl_month != stated_period else None
    )

    return ParseResult(
        source_type="OF",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "nominals": sorted({n for n in nominal if n}),
            "periods": sorted({p for p in periods if p}),
            "invoice_column": invoice_column,
            "journal_column": journal_column,
            "categories": sorted({c for c in text(frame, "Category") if c}),
            "batch_sources": sorted({b for b in text(frame, "Batch Source") if b}),
            "coverage_provenance": provenance,
            "coverage_declared_month": declared_clash,
            # Reported, not resolved: a GL Date month that differs from the
            # stated Financial Period is normal at a period boundary, and
            # which one a reviewer expected is worth seeing.
            "coverage_gl_month": period_clash,
        },
        observed_row_count=rows,
        observed_coverage_start=start,
        observed_coverage_end=end,
        coverage_month=month,
    )
