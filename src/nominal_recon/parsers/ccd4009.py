"""CCD4009 parser (specification sections 4 and 13).

Pipe-delimited despite the ``.csv`` extension.  The official files form the
consolidated, indexed archive the invoice ladder searches; interim files are
tagging-only and are kept in a separate pool.

Business rules implemented here:

* the invoice reference is normalised as the legacy query does -
  ``395099/26-27`` becomes ``3950992627R`` - with the raw reference kept and
  the *shape* validated rather than characters broadly stripped;
* for a CCD **Sale**, the charge and billed amounts are negated; any other
  value keeps its reported sign;
* a business key is built from the configured fields, so duplicate versions
  and mirrored extracts are distinguishable from separate payment rows.  A
  repeated ticket number or a repeated amount alone is **not** a duplicate.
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
    coverage_from,
    dominant_month,
    month_of,
    money_column,
    parse_amounts,
    parse_dates,
    read_delimited,
    resolve_coverage,
    text,
)

SEP = "|"

REQUIRED = (
    "Document Number",
    "Invoice/Credit Note",
    "Billing Currency",
    "Billed Amount",
    "Sale/Refund",
)

SALE = "sale"


def normalise_invoice_ref(
    value: Any, pattern: str, suffix: str = "R"
) -> tuple[str | None, bool]:
    """Normalise a CCD invoice reference to the OF comparison form.

    Returns ``(normalised, ok)``.  ``ok`` is ``False`` when the raw reference
    does not match the expected shape, which is reported rather than patched
    by stripping characters at random.
    """
    if value is None:
        return None, False
    token = str(value).strip()
    if not token:
        return None, False
    match = re.fullmatch(pattern, token)
    if not match:
        return None, False
    groups = match.groupdict()
    serial = groups.get("serial", "")
    y1 = groups.get("y1", "")
    y2 = groups.get("y2", "")
    return f"{serial}{y1}{y2}{suffix}".upper(), True


def apply_sale_sign(amount_scaled: int | None, sale_refund: str | None) -> int | None:
    """Negate a Sale amount; leave every other label's sign alone."""
    if amount_scaled is None:
        return None
    if (sale_refund or "").strip().casefold() == SALE:
        return -int(amount_scaled)
    return int(amount_scaled)


def build_business_key(row: dict[str, Any], fields: list[str]) -> str:
    """The approved business identity used for duplicate detection."""
    return "|".join("" if row.get(f) is None else str(row.get(f)) for f in fields)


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
    rejects = RejectCollector("CCD4009")
    rows = len(frame)

    sale_refund = text(frame, "Sale/Refund")
    invoice_raw = text(frame, "Invoice/Credit Note")

    billed_raw = parse_amounts(frame, "Billed Amount", rejects, scale=SCALE_SOURCE)
    charge_raw = parse_amounts(frame, "Charge Amount", rejects, scale=SCALE_SOURCE)
    transaction_dates = parse_dates(frame, "Transaction Date", rejects)
    process_dates = parse_dates(frame, "Process Date", rejects)

    normalised: list[str | None] = []
    ref_ok: list[bool] = []
    for index in range(rows):
        value, ok = normalise_invoice_ref(
            invoice_raw[index], cfg.ccd.invoice_ref_pattern, cfg.ccd.invoice_ref_suffix
        )
        normalised.append(value)
        ref_ok.append(ok)

    out = pd.DataFrame(
        {
            "ccd_line_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "generation": generation,
            "coverage_month": coverage_month,
            "carrier": text(frame, "Carrier Numeric Code"),
            "document": text(frame, "Document Number"),
            "invoice_ref_raw": invoice_raw,
            "invoice_ref_of_format": normalised,
            "invoice_ref_parse_ok": ref_ok,
            "billing_currency": text(frame, "Billing Currency"),
            "billed_raw": money_column(billed_raw),
            "billed_signed": money_column(
                [apply_sale_sign(billed_raw[i], sale_refund[i]) for i in range(rows)]
            ),
            "charge_currency": text(frame, "Charge Currency"),
            "charge_raw": money_column(charge_raw),
            "charge_signed": money_column(
                [apply_sale_sign(charge_raw[i], sale_refund[i]) for i in range(rows)]
            ),
            "sale_refund_raw": sale_refund,
            "transaction_date": transaction_dates,
            "process_date": process_dates,
            "payment_ref": text(frame, "Payment Reference"),
            "order_ref": text(frame, "Order Reference"),
            "payment_method": text(frame, "Payment Method"),
            "acquirer_account": text(frame, "Acquirer Account"),
            "business_file": text(frame, "File Name"),
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    out["business_key"] = [
        build_business_key(record, cfg.ccd.business_key_fields)
        for record in out.to_dict("records")
    ]

    for index in range(rows):
        if sale_refund[index] is None:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Sale/Refund is required to decide the sign of the billed amount",
                field_name="Sale/Refund",
                raw_record=frame.iloc[index],
            )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    coverage_month, provenance, declared_clash = resolve_coverage(
        dominant_month(process_dates) or dominant_month(transaction_dates), coverage_month
    )
    accepted = accepted.assign(coverage_month=coverage_month)

    start, end = coverage_from(process_dates or transaction_dates)
    unparsed = int(sum(1 for ok in ref_ok if not ok))
    return ParseResult(
        source_type="CCD4009",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "coverage_provenance": provenance,
            "coverage_declared_month": declared_clash,
            "invoice_refs_unparsed": unparsed,
            "invoice_months": sorted({month_of(d) for d in transaction_dates if d}),
            "business_files": sorted({v for v in out["business_file"] if v}),
        },
        observed_row_count=rows,
        observed_coverage_start=start,
        observed_coverage_end=end,
        coverage_month=coverage_month,
    )
