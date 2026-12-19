"""Closing balance control parser (specification sections 2.7 and 13).

The closing control is an **independent** statement of the OF closing balance
for a subnominal and period.  It is not derived from the pool, which is the
whole point: comparing the pool against a number computed from the same pool
would prove nothing.

Section 13: *"Distinguish explicitly reported zero from no control record."*
A reported zero is a value and ties against an empty pool.  No record at all
is silence, and silence is reported as an absent control rather than read as
zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..money import SCALE_AED
from .base import (
    ParseResult,
    RejectCollector,
    money_column,
    parse_amounts,
    parse_period,
    read_excel,
    text,
)

REQUIRED = ("Period", "Closing AED")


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
    rejects = RejectCollector("CLOSING_CONTROL")
    rows = len(frame)

    exception_codes = [s.code for s in cfg.exception_subnominals]
    sole = exception_codes[0] if len(exception_codes) == 1 else None

    subnominal_raw = text(frame, "Subnominal")
    period_raw = text(frame, "Period")
    nominal_raw = text(frame, "Nominal")
    reference = text(frame, "Source Reference")

    # ``required=True``: a blank closing figure is not a reported zero.  The
    # row claims to be a control and carries no number, so it is a reject,
    # while a row that genuinely reports 0.00 parses to zero and is kept.
    closing = parse_amounts(frame, "Closing AED", rejects, scale=SCALE_AED, required=True)

    subnominals: list[str | None] = []
    periods: list[str | None] = []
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
        try:
            period = parse_period(period_raw[index])
        except ValueError as exc:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                f"Period: {exc}",
                field_name="Period",
                raw_value=period_raw[index],
                raw_record=frame.iloc[index],
            )
        if period is None and period_raw[index] is None:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Period is required; a control with no period cannot be tied to one",
                field_name="Period",
                raw_record=frame.iloc[index],
            )
        periods.append(period)

        if reference[index] is None:
            rejects.add(
                index,
                "INVALID_SCHEMA",
                "Source Reference is required; an unattributed control is not evidence",
                field_name="Source Reference",
                raw_record=frame.iloc[index],
            )

    out = pd.DataFrame(
        {
            "closing_control_id": [f"{source_file_id}:{i}" for i in range(rows)],
            "nominal": [n or cfg.nominal for n in nominal_raw],
            "subnominal_id": subnominals,
            "period": periods,
            "closing_aed": money_column(closing),
            "source_reference": reference,
            "source_version": text(frame, "Source Version"),
            "source_file_id": source_file_id,
            "source_row": list(range(rows)),
        }
    )

    rejected_rows = {r["source_row"] for r in rejects.rows}
    accepted = out.loc[~out["source_row"].isin(rejected_rows)].reset_index(drop=True)

    # One control per subnominal and period. Two disagreeing controls cannot
    # both be the independent statement, so neither is used.
    duplicated = accepted.duplicated(["subnominal_id", "period"], keep=False)
    if duplicated.any():
        for _, row in accepted.loc[duplicated].iterrows():
            rejects.add(
                int(row["source_row"]),
                "DUPLICATE_BUSINESS_ROW",
                f"more than one closing control for {row['subnominal_id']} {row['period']}",
                field_name="Closing AED",
            )
        accepted = accepted.loc[~duplicated].reset_index(drop=True)

    controls = {
        (row["subnominal_id"], row["period"]): row["closing_aed"]
        for _, row in accepted.iterrows()
    }

    return ParseResult(
        source_type="CLOSING_CONTROL",
        frame=accepted,
        rejects=rejects.rows,
        preamble=preamble,
        metadata={
            "controls": {f"{k[0]}|{k[1]}": v for k, v in controls.items()},
            "reported_zero": sorted(
                f"{k[0]}|{k[1]}" for k, v in controls.items() if v == 0
            ),
            "note": (
                "A control present with 0.00 is a reported zero. A subnominal and "
                "period absent from this list has no control record at all, which "
                "is not zero."
            ),
        },
        observed_row_count=rows,
    )


def control_for(
    frame: pd.DataFrame, subnominal_id: str, period: str
) -> tuple[int | None, bool]:
    """Look a control up.

    Returns ``(closing_scaled, present)``.  ``(None, False)`` means no control
    record exists; ``(0, True)`` means a control exists and reports zero.  The
    caller must treat those two differently.
    """
    if frame is None or frame.empty:
        return None, False
    hit = frame.loc[
        (frame["subnominal_id"] == subnominal_id) & (frame["period"] == period)
    ]
    if hit.empty:
        return None, False
    value = hit.iloc[0]["closing_aed"]
    if value is None or (isinstance(value, float) and value != value):
        return None, False
    return int(value), True
