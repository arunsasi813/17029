"""Consolidated FX rate reference parser (specification sections 3 and 13).

A reference workbook of currency, month and rate, separate from the IT
exchange details.  Required rate keys must be unique and positive: a missing
or ambiguous rate is an exception in computation, never a zero or a guessed
rate, and there is no unapproved latest-rate fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..schema import SCALE_RATE
from .base import (
    ParseResult,
    RejectCollector,
    money_column,
    parse_amounts,
    parse_period,
    read_excel,
    text,
)

REQUIRED = ("Currency", "Month", "Rate")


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
    rejects = RejectCollector("FX_RATE")
    rows = len(frame)

    currencies = text(frame, "Currency")
    month_raw = text(frame, "Month")
    rates = parse_amounts(frame, "Rate", rejects, scale=SCALE_RATE, required=True)

    months: list[str | None] = []
    for index in range(rows):
        try:
            months.append(parse_period(month_raw[index]))
        except ValueError as exc:
            months.append(None)
            rejects.add(
                index,
                "INVALID_SCHEMA",
                f"Month: {exc}",
                field_name="Month",
                raw_value=month_raw[index],
                raw_record=frame.iloc[index],
            )

    for index in range(rows):
        rate = rates[index]
        if rate is not None and rate <= 0:
            rejects.add(
                index,
                "INVALID_AMOUNT",
                "Rate must be positive; AED is not derived from a zero or negative rate",
                field_name="Rate",
                raw_value=text(frame, "Rate")[index],
                raw_record=frame.iloc[index],
            )
        if currencies[index] is None:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Currency is required for a rate record",
                field_name="Currency",
                raw_record=frame.iloc[index],
            )

    out = pd.DataFrame(
        {
            "rate_record_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "rate_currency": [None if c is None else c.strip().upper() for c in currencies],
            "rate_month": months,
            "rate_to_aed": money_column(rates),
            "helper": text(frame, "Helper"),
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    # Section 3: required rate keys must be unique. A duplicate is reported,
    # not resolved by taking one of them.
    duplicated = accepted.duplicated(["rate_currency", "rate_month"], keep=False)
    if duplicated.any():
        for _, row in accepted.loc[duplicated].iterrows():
            rejects.add(
                int(row["source_row"]),
                "FX_RATE_NONUNIQUE",
                f"more than one rate for {row['rate_currency']} {row['rate_month']}",
                field_name="Rate",
                raw_value=str(row["rate_to_aed"]),
            )
        accepted = accepted.loc[~duplicated].reset_index(drop=True)

    return ParseResult(
        source_type="FX_RATE",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "currencies": sorted({c for c in accepted["rate_currency"] if c}),
            "months": sorted({m for m in accepted["rate_month"] if m}),
            "duplicate_keys": int(duplicated.sum()) if len(accepted) or duplicated.any() else 0,
        },
        observed_row_count=rows,
        coverage_month=None,
    )
