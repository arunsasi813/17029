"""Opening Exception Pool parser (specification sections 2.1, 12 and 13).

The pool has to start somewhere.  At cutover an opening set of unmatched
items is imported, each with the period it arose in, so that ageing and
roll-forward are correct from the first released period onward.

Two rules shape this parser:

* an opening item must carry a **signed AED** amount and its **original
  period**.  Ageing measured from the cutover date would understate the age
  of everything carried in, so a row without an origin period is rejected
  rather than dated to cutover;
* the opening baseline is evidence, not a draft.  The parser records who
  signed it off, and an unsigned baseline is reported so it cannot quietly
  become the comparison point for every later period.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_AED
from .base import (
    ParseResult,
    RejectCollector,
    month_of,
    money_column,
    parse_amounts,
    parse_dates,
    parse_period,
    read_excel,
    text,
)

REQUIRED = ("Outstanding AED",)

#: Spec section 5: Sale, Refund and Others are the only normalised classes.
CLASSES = {
    "sale": "Sale",
    "s": "Sale",
    "sales": "Sale",
    "refund": "Refund",
    "r": "Refund",
    "refunds": "Refund",
    "credit": "Refund",
    "others": "Others",
    "other": "Others",
}


def classify(value: Any, amount_scaled: int | None) -> tuple[str | None, bool]:
    """Normalise a supplied class; never guess one from the sign alone."""
    if value is not None:
        token = str(value).strip().lower()
        if token in CLASSES:
            return CLASSES[token], True
        if token:
            return None, False
    if amount_scaled is None:
        return None, False
    # Section 5 derives Sale/Refund from the amount sign only where the
    # source has no class of its own; zero stays Others.
    if amount_scaled > 0:
        return "Refund", True
    if amount_scaled < 0:
        return "Sale", True
    return "Others", True


def parse(
    path: str | Path,
    *,
    cfg,
    source_file_id: str,
    generation: str = "Official",
    sheet: str | None = None,
    cutover_period: str | None = None,
    **_: Any,
) -> ParseResult:
    frame, preamble = read_excel(path, REQUIRED, sheet=sheet)
    rejects = RejectCollector("OPENING_POOL")
    rows = len(frame)

    exception_codes = [s.code for s in cfg.exception_subnominals]
    sole = exception_codes[0] if len(exception_codes) == 1 else None

    cutover = cutover_period
    if cutover is None and sole is not None:
        cutover = cfg.subnominal(sole).cutover_period
    if cutover is None:
        raise ValueError(
            "an opening pool import needs the cutover period it is struck at; "
            "set cutover_period on the subnominal or pass it to parse()"
        )

    subnominal_raw = text(frame, "Subnominal")
    documents = text(frame, "Document")
    external = text(frame, "External Item Id")
    origin_raw = text(frame, "Origin Period")
    class_raw = text(frame, "Class")

    outstanding = parse_amounts(frame, "Outstanding AED", rejects, scale=SCALE_AED, required=True)
    original = parse_amounts(frame, "Original AED", rejects, scale=SCALE_AED)
    origin_dates = parse_dates(frame, "Origin Date", rejects)

    subnominals: list[str | None] = []
    origins: list[str | None] = []
    classes: list[str | None] = []

    for index in range(rows):
        code = cfg.resolve_subnominal(subnominal_raw[index]) if subnominal_raw[index] else sole
        if code is None:
            rejects.add(
                index,
                "SCOPE_UNKNOWN",
                "Subnominal is not configured for this nominal",
                field_name="Subnominal",
                raw_value=subnominal_raw[index],
                raw_record=frame.iloc[index],
            )
        subnominals.append(code)

        period = None
        if origin_raw[index]:
            try:
                period = parse_period(origin_raw[index])
            except ValueError as exc:
                rejects.add(
                    index,
                    "INVALID_SCHEMA",
                    f"Origin Period: {exc}",
                    field_name="Origin Period",
                    raw_value=origin_raw[index],
                    raw_record=frame.iloc[index],
                )
        if period is None:
            period = month_of(origin_dates[index])
        if period is None:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Origin Period: an opening item needs the period it arose in; "
                "ageing from the cutover date would understate its age",
                field_name="Origin Period",
                raw_value=origin_raw[index],
                raw_record=frame.iloc[index],
            )
        origins.append(period)

        klass, ok = classify(class_raw[index], outstanding[index])
        if not ok:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Class is neither Sale, Refund nor Others and cannot be derived",
                field_name="Class",
                raw_value=class_raw[index],
                raw_record=frame.iloc[index],
            )
        classes.append(klass)

    identifiers = [
        external[i] or documents[i] or f"{source_file_id}:{i}" for i in range(rows)
    ]

    out = pd.DataFrame(
        {
            "opening_item_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "subnominal_id": subnominals,
            "cutover_period": cutover,
            "external_item_id": identifiers,
            "document": documents,
            "carrier": text(frame, "Carrier"),
            "origin_period": origins,
            "origin_date": origin_dates,
            "original_aed": money_column(
                [original[i] if original[i] is not None else outstanding[i] for i in range(rows)]
            ),
            "outstanding_aed": money_column(outstanding),
            "normalised_class": classes,
            "source_type": text(frame, "Source"),
            "rc": text(frame, "RC"),
            "currency": text(frame, "Currency"),
            "of_reference": text(frame, "OF Reference"),
            "notes": text(frame, "Notes"),
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    return ParseResult(
        source_type="OPENING_POOL",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "cutover_period": cutover,
            "subnominals": sorted({s for s in accepted["subnominal_id"] if s}),
            "origin_periods": sorted({p for p in accepted["origin_period"] if p}),
            "signed_off": False,
            "note": (
                "The opening baseline is unsigned until an authorised actor signs it "
                "off; an unsigned baseline must not be used as the comparison point "
                "for a released period."
            ),
        },
        observed_row_count=rows,
        coverage_month=cutover,
    )
