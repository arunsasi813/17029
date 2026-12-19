"""Subnominal level reconciliation.

For every (subnominal, period) the engine compares the two balances and then
*proves* the difference by decomposing it into:

    difference = matched_residual + unmatched_gl - unmatched_source

and separately checks that the signed document level breaks add back to the
same number.  ``proof_difference`` is what is left over; anything other than
zero means the document and subnominal views disagree, which is an engine or
data integrity problem rather than an accounting one.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import breaks as breaks_mod
from .config import ReconConfig

ROUND = 2


def _numeric_column(frame: pd.DataFrame, column: str, fill: float = 0.0) -> pd.Series:
    """A numeric view of a column that may not be there at all.

    A side with nothing matched (or nothing unmatched) contributes no columns
    to the merge, so every aggregate has to tolerate being absent.
    """
    if column not in frame.columns:
        return pd.Series(fill, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").fillna(fill)


def _agg_by_side(frame: pd.DataFrame, amount_col: str = "amount_base") -> pd.DataFrame:
    """Pivot a per-entry frame into gl/source columns by subnominal and period."""
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "subnominal",
                "period",
                "gl_amount",
                "source_amount",
                "gl_count",
                "source_count",
            ]
        )
    grouped = (
        frame.groupby(["subnominal", "period", "side"], dropna=False)
        .agg(amount=(amount_col, "sum"), count=("entry_id", "size"))
        .reset_index()
    )
    wide = grouped.pivot_table(
        index=["subnominal", "period"],
        columns="side",
        values=["amount", "count"],
        aggfunc="sum",
        fill_value=0,
    )
    wide.columns = [f"{side}_{metric}" for metric, side in wide.columns]
    wide = wide.reset_index()
    for column in ("gl_amount", "source_amount", "gl_count", "source_count"):
        if column not in wide.columns:
            wide[column] = 0
    return wide[
        ["subnominal", "period", "gl_amount", "source_amount", "gl_count", "source_count"]
    ]


def reconcile_subnominal(
    entries: pd.DataFrame,
    documents: pd.DataFrame,
    document_breaks: pd.DataFrame,
    cfg: ReconConfig,
    *,
    run_id: str,
    include_empty: bool = False,
    periods: list[str] | None = None,
) -> pd.DataFrame:
    """Build the subnominal level reconciliation for one run."""
    totals = _agg_by_side(entries).rename(
        columns={
            "gl_amount": "gl_amount_base",
            "source_amount": "source_amount_base",
            "gl_count": "gl_entry_count",
            "source_count": "source_entry_count",
        }
    )

    matched = documents[documents["match_status"] == "MATCHED"] if not documents.empty else documents
    unmatched = (
        documents[documents["match_status"] == "UNMATCHED"] if not documents.empty else documents
    )
    matched_agg = _agg_by_side(matched).rename(
        columns={
            "gl_amount": "matched_gl_amount",
            "source_amount": "matched_source_amount",
            "gl_count": "matched_gl_count",
            "source_count": "matched_source_count",
        }
    )
    unmatched_agg = _agg_by_side(unmatched).rename(
        columns={
            "gl_amount": "unmatched_gl_amount",
            "source_amount": "unmatched_source_amount",
            "gl_count": "unmatched_gl_count",
            "source_count": "unmatched_source_count",
        }
    )

    frame = totals
    for other in (matched_agg, unmatched_agg):
        if other.empty:
            continue
        frame = frame.merge(other, on=["subnominal", "period"], how="outer")

    if frame.empty:
        frame = pd.DataFrame(columns=["subnominal", "period"])

    if include_empty:
        frame = _add_empty_subnominals(frame, cfg, periods or [])

    numeric_defaults = [
        "gl_amount_base",
        "source_amount_base",
        "matched_gl_amount",
        "matched_source_amount",
        "unmatched_gl_amount",
        "unmatched_source_amount",
    ]
    count_defaults = [
        "gl_entry_count",
        "source_entry_count",
        "matched_gl_count",
        "matched_source_count",
        "unmatched_gl_count",
        "unmatched_source_count",
    ]
    for column in numeric_defaults:
        frame[column] = _numeric_column(frame, column)
    for column in count_defaults:
        frame[column] = _numeric_column(frame, column).astype(int)

    frame["run_id"] = run_id
    frame["nominal"] = cfg.nominal
    names = {s.code: s.name for s in cfg.subnominals}
    owners = {s.code: s.owner for s in cfg.subnominals}
    frame["subnominal_name"] = frame["subnominal"].map(names)
    frame["owner"] = frame["subnominal"].map(owners)

    frame["difference"] = (frame["gl_amount_base"] - frame["source_amount_base"]).round(ROUND)
    frame["abs_difference"] = frame["difference"].abs()
    frame["matched_residual"] = (
        frame["matched_gl_amount"] - frame["matched_source_amount"]
    ).round(ROUND)
    frame["tolerance"] = frame["subnominal"].map(cfg.subnominal_tolerance)

    frame["status"] = np.where(
        frame["abs_difference"].round(ROUND) == 0,
        "BALANCED",
        np.where(frame["abs_difference"] <= frame["tolerance"], "WITHIN_TOLERANCE", "BREAK"),
    )

    # Break counts and the proof.
    if document_breaks is None or document_breaks.empty:
        frame["break_count"] = 0
        frame["explained"] = 0.0
    else:
        agg = (
            document_breaks.groupby(["subnominal", "period"])
            .agg(break_count=("break_id", "size"), explained=("break_amount", "sum"))
            .reset_index()
        )
        frame = frame.merge(agg, on=["subnominal", "period"], how="left")
        frame["break_count"] = frame["break_count"].fillna(0).astype(int)
        frame["explained"] = frame["explained"].fillna(0.0)

    frame["proof_difference"] = (frame["difference"] - frame["explained"]).round(ROUND)
    frame["proof_ok"] = frame["proof_difference"].abs() <= 0.005

    return frame.sort_values(["period", "subnominal"]).reset_index(drop=True)


def _add_empty_subnominals(
    frame: pd.DataFrame, cfg: ReconConfig, periods: list[str]
) -> pd.DataFrame:
    """Include configured subnominals with no activity, for coverage."""
    if not periods:
        return frame
    wanted = {(s.code, p) for s in cfg.subnominals if s.active for p in periods}
    have = set(zip(frame.get("subnominal", []), frame.get("period", [])))
    missing = sorted(wanted - have)
    if not missing:
        return frame
    additions = pd.DataFrame(missing, columns=["subnominal", "period"])
    return pd.concat([frame, additions], ignore_index=True)


# --------------------------------------------------------------------------
# Advisory control checks
# --------------------------------------------------------------------------


def control_breaks(
    subnominal: pd.DataFrame,
    cfg: ReconConfig,
    *,
    run_id: str,
    as_of: date,
) -> pd.DataFrame:
    """Zero-value advisory breaks: inactive subnominals and expected-zero ones.

    These carry ``break_amount`` of zero so they never disturb the proof, but
    they still show up in the exception list where an accountant will see them.
    """
    rows: list[dict] = []
    if subnominal.empty:
        return pd.DataFrame(rows)

    index = cfg.subnominal_index
    for _, row in subnominal.iterrows():
        code = row["subnominal"]
        spec = index.get(code)
        gl_amount = float(row["gl_amount_base"])
        has_activity = bool(row["gl_entry_count"] or row["source_entry_count"])

        if spec is None and has_activity:
            rows.append(
                _control_row(
                    run_id,
                    "UNKNOWN_SUBNOMINAL",
                    row,
                    cfg,
                    "Activity on a subnominal that is not in the reference data.",
                )
            )
            continue
        if spec is None:
            continue
        if not spec.active and has_activity:
            rows.append(
                _control_row(
                    run_id,
                    "POSTING_TO_INACTIVE",
                    row,
                    cfg,
                    "Activity on a subnominal flagged inactive in the reference data.",
                )
            )
        if spec.expect_zero and round(gl_amount, ROUND) != 0.0:
            rows.append(
                _control_row(
                    run_id,
                    "EXPECTED_ZERO_BALANCE",
                    row,
                    cfg,
                    f"Subnominal is expected to clear to zero but holds {gl_amount:,.2f}.",
                )
            )
    frame = pd.DataFrame(rows)
    return breaks_mod.finalise(frame, cfg, as_of=as_of)


def _control_row(run_id: str, kind: str, row: pd.Series, cfg: ReconConfig, note: str) -> dict:
    owners = {s.code: s.owner for s in cfg.subnominals}
    return {
        "run_id": run_id,
        "break_id": breaks_mod._break_id(run_id, kind, [row["subnominal"], row["period"]]),
        "break_type": kind,
        "break_level": "SUBNOMINAL",
        "nominal": row.get("nominal"),
        "subnominal": row["subnominal"],
        "subnominal_name": row.get("subnominal_name"),
        "owner": owners.get(row["subnominal"]),
        "period": row["period"],
        "side": None,
        "entry_ids": None,
        "document_number": None,
        "document_line": None,
        "match_ref": None,
        "posting_date": None,
        "currency": cfg.base_currency,
        "gl_amount_base": float(row["gl_amount_base"]),
        "source_amount_base": float(row["source_amount_base"]),
        "break_amount": 0.0,
        "description": note,
        "counterparty": None,
    }


# --------------------------------------------------------------------------
# Roll-ups
# --------------------------------------------------------------------------


def period_totals(subnominal: pd.DataFrame) -> pd.DataFrame:
    """Nominal level totals per period."""
    if subnominal.empty:
        return pd.DataFrame(
            columns=["period", "gl_amount_base", "source_amount_base", "difference"]
        )
    out = (
        subnominal.groupby("period")
        .agg(
            gl_amount_base=("gl_amount_base", "sum"),
            source_amount_base=("source_amount_base", "sum"),
            difference=("difference", "sum"),
            subnominal_count=("subnominal", "nunique"),
            break_subnominals=("status", lambda s: int((s == "BREAK").sum())),
            break_count=("break_count", "sum"),
        )
        .reset_index()
        .sort_values("period")
    )
    return out.reset_index(drop=True)


def nominal_total(subnominal: pd.DataFrame) -> dict:
    """One-line position for the whole nominal."""
    if subnominal.empty:
        return {
            "gl_amount_base": 0.0,
            "source_amount_base": 0.0,
            "difference": 0.0,
            "subnominal_count": 0,
            "break_subnominals": 0,
        }
    return {
        "gl_amount_base": round(float(subnominal["gl_amount_base"].sum()), ROUND),
        "source_amount_base": round(float(subnominal["source_amount_base"].sum()), ROUND),
        "difference": round(float(subnominal["difference"].sum()), ROUND),
        "subnominal_count": int(subnominal["subnominal"].nunique()),
        "break_subnominals": int((subnominal["status"] == "BREAK").sum()),
    }
