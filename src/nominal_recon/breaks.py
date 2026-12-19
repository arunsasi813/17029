"""Break classification, ageing and severity.

A break is a reconciling item: something that stops the GL side and the
source side agreeing.  The signed ``break_amount`` of every break for a
subnominal and period adds up exactly to that subnominal's difference, which
is what makes the reconciliation provable rather than merely indicative.

Break types
-----------
``MISSING_IN_SOURCE``    on the GL, nothing on the source side.
``MISSING_IN_GL``        on the source side, nothing on the GL.
``AMOUNT_DIFFERENCE``    matched, but the two sides disagree on the amount.
``TIMING_DIFFERENCE``    matched, but the two legs fall in different periods.
``SUBNOMINAL_MISMATCH``  the item exists on both sides under different
                         subnominals, so two subnominals are wrong.
``DUPLICATE``            the same item appears twice on one side.
``UNEXPLAINED``          a subnominal residual no document break accounts for.

Three further types are advisory controls raised at subnominal level with a
``break_amount`` of zero, so they never disturb the proof:
``POSTING_TO_INACTIVE``, ``EXPECTED_ZERO_BALANCE`` and ``UNKNOWN_SUBNOMINAL``.
"""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd

from .config import AgingConfig, ReconConfig

JOIN = "|"

BREAK_TYPES = (
    "MISSING_IN_SOURCE",
    "MISSING_IN_GL",
    "AMOUNT_DIFFERENCE",
    "TIMING_DIFFERENCE",
    "SUBNOMINAL_MISMATCH",
    "DUPLICATE",
    "UNEXPLAINED",
    "POSTING_TO_INACTIVE",
    "EXPECTED_ZERO_BALANCE",
    "UNKNOWN_SUBNOMINAL",
)

#: Advisory types carry no value and are excluded from the proof.
ADVISORY_BREAK_TYPES = (
    "POSTING_TO_INACTIVE",
    "EXPECTED_ZERO_BALANCE",
    "UNKNOWN_SUBNOMINAL",
)


# --------------------------------------------------------------------------
# Ageing and severity
# --------------------------------------------------------------------------


def age_days(posting_dates: pd.Series, as_of: date) -> pd.Series:
    parsed = pd.to_datetime(posting_dates, errors="coerce")
    delta = pd.Timestamp(as_of) - parsed
    return delta.dt.days.astype("Int32")


def age_bucket(days: pd.Series, cfg: AgingConfig | None = None) -> pd.Series:
    """Label each age with its bucket, e.g. ``31-60``."""
    cfg = cfg or AgingConfig()
    edges = sorted(int(b) for b in cfg.buckets)
    labels: list[str] = []
    lower = 0
    for edge in edges:
        labels.append(f"{lower}-{edge}" if lower == 0 else f"{lower + 1}-{edge}")
        lower = edge
    labels.append(f"{lower}+")

    numeric = pd.to_numeric(days, errors="coerce")
    out = pd.Series([None] * len(numeric), index=numeric.index, dtype=object)
    lower = -np.inf
    for edge, label in zip(edges, labels):
        out = out.where(~((numeric > lower) & (numeric <= edge)), label)
        lower = edge
    out = out.where(~(numeric > edges[-1]) if edges else True, labels[-1])
    return out


def severity(
    amounts: pd.Series, ages: pd.Series, cfg: AgingConfig | None = None
) -> pd.Series:
    """HIGH when the item is big or old, LOW when it is small and fresh."""
    cfg = cfg or AgingConfig()
    abs_amount = pd.to_numeric(amounts, errors="coerce").abs().fillna(0.0)
    numeric_age = pd.to_numeric(ages, errors="coerce").fillna(0)
    high = (abs_amount >= cfg.high_severity_amount) | (numeric_age >= cfg.high_severity_days)
    medium = (abs_amount >= cfg.high_severity_amount / 10) | (
        numeric_age >= cfg.high_severity_days / 3
    )
    return pd.Series(
        np.where(high, "HIGH", np.where(medium, "MEDIUM", "LOW")), index=amounts.index
    )


def _break_id(run_id: str, kind: str, parts: Sequence[str]) -> str:
    payload = "|".join([run_id, kind, *[str(p) for p in parts]])
    return "B" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:14]


# --------------------------------------------------------------------------
# Refining the classification of unmatched items
# --------------------------------------------------------------------------


def _label_unmatched(unmatched: pd.DataFrame) -> pd.Series:
    """Give each unmatched entry its most specific break type."""
    labels = pd.Series(
        np.where(unmatched["side"] == "gl", "MISSING_IN_SOURCE", "MISSING_IN_GL"),
        index=unmatched.index,
        dtype=object,
    )
    if unmatched.empty:
        return labels

    keyed = unmatched[unmatched["match_ref"].notna()].copy()
    if keyed.empty:
        return labels

    keyed["_key"] = (
        keyed["match_ref"].astype(str) + "\x1f" + keyed["amount_minor"].astype(str)
    )

    # Same reference and amount on the other side, but a different subnominal:
    # the item is posted, just in the wrong place.
    by_key_side = keyed.groupby(["_key", "side"])["subnominal"].agg(set)
    for key, group in keyed.groupby("_key", sort=False):
        sides = set(group["side"])
        if sides != {"gl", "source"}:
            continue
        gl_subs = by_key_side.get((key, "gl"), set())
        src_subs = by_key_side.get((key, "source"), set())
        if gl_subs and src_subs and gl_subs.isdisjoint(src_subs):
            labels.loc[group.index] = "SUBNOMINAL_MISMATCH"

    # The same item twice on one side within a subnominal.
    dup_key = (
        keyed["side"].astype(str)
        + "\x1f"
        + keyed["subnominal"].astype(str)
        + "\x1f"
        + keyed["_key"]
    )
    counts = dup_key.value_counts()
    duplicated = dup_key.map(counts) > 1
    dup_index = keyed.index[duplicated.to_numpy()]
    unlabelled = [i for i in dup_index if labels.loc[i] != "SUBNOMINAL_MISMATCH"]
    labels.loc[unlabelled] = "DUPLICATE"
    return labels


def _explanation(row: pd.Series, cfg: ReconConfig) -> str:
    gl, src = cfg.gl_label, cfg.source_label
    kind = row["break_type"]
    amount = row.get("break_amount") or 0.0
    if kind == "MISSING_IN_SOURCE":
        return f"Posted to the {gl} but absent from the {src}."
    if kind == "MISSING_IN_GL":
        return f"Present in the {src} but never posted to the {gl}."
    if kind == "AMOUNT_DIFFERENCE":
        return f"Matched on {row.get('match_ref') or 'reference'} but the two sides differ by {amount:,.2f}."
    if kind == "TIMING_DIFFERENCE":
        return "Matched across fiscal periods; the two legs post in different months."
    if kind == "SUBNOMINAL_MISMATCH":
        return "Same item on both sides but under different subnominals."
    if kind == "DUPLICATE":
        return "Appears more than once on this side with the same reference and amount."
    if kind == "UNEXPLAINED":
        return "Subnominal difference that no document level break accounts for."
    if kind in ADVISORY_BREAK_TYPES:
        return str(row.get("description") or "Advisory control check.")
    return ""


# --------------------------------------------------------------------------
# Document level breaks
# --------------------------------------------------------------------------


def document_breaks(
    documents: pd.DataFrame,
    entries: pd.DataFrame,
    cfg: ReconConfig,
    *,
    run_id: str,
    as_of: date,
) -> pd.DataFrame:
    """Build the document level break list from a match outcome."""
    rows: list[dict] = []
    if documents.empty:
        return pd.DataFrame(rows)

    detail_columns = [
        c
        for c in ("entry_id", "currency", "description", "counterparty", "subnominal_name")
        if c in entries.columns
    ]
    detail = entries[detail_columns].drop_duplicates("entry_id").set_index("entry_id")
    owners = {s.code: s.owner for s in cfg.subnominals}
    names = {s.code: s.name for s in cfg.subnominals}

    # -- one sided items ------------------------------------------------
    unmatched = documents[documents["match_status"] == "UNMATCHED"].copy()
    if not unmatched.empty:
        unmatched["break_type"] = _label_unmatched(unmatched)
        sign = np.where(unmatched["side"] == "gl", 1.0, -1.0)
        unmatched["break_amount"] = unmatched["amount_base"].astype(float) * sign
        for _, row in unmatched.iterrows():
            extra = detail.loc[row["entry_id"]] if row["entry_id"] in detail.index else {}
            rows.append(
                {
                    "run_id": run_id,
                    "break_id": _break_id(run_id, "ENTRY", [row["entry_id"]]),
                    "break_type": row["break_type"],
                    "break_level": "DOCUMENT",
                    "nominal": row.get("nominal"),
                    "subnominal": row["subnominal"],
                    "subnominal_name": names.get(row["subnominal"]),
                    "owner": owners.get(row["subnominal"]),
                    "period": row["period"],
                    "side": row["side"],
                    "entry_ids": row["entry_id"],
                    "document_number": row.get("document_number"),
                    "document_line": row.get("document_line"),
                    "match_ref": row.get("match_ref"),
                    "posting_date": row.get("posting_date"),
                    "currency": _get(extra, "currency"),
                    "gl_amount_base": float(row["amount_base"]) if row["side"] == "gl" else 0.0,
                    "source_amount_base": float(row["amount_base"])
                    if row["side"] == "source"
                    else 0.0,
                    "break_amount": float(row["break_amount"]),
                    "description": _get(extra, "description"),
                    "counterparty": _get(extra, "counterparty"),
                }
            )

    # -- residual inside in-period matches --------------------------------
    matched = documents[documents["match_status"] == "MATCHED"].copy()
    if not matched.empty:
        matched["period_diff"] = matched["period_diff"].fillna(False).astype(bool)
        in_period = matched[~matched["period_diff"]]
        residual = in_period[in_period["amount_diff"].abs().fillna(0.0) > 0]
        for match_id, group in residual.groupby("match_id", sort=False):
            gl_leg = group[group["side"] == "gl"]
            src_leg = group[group["side"] == "source"]
            first = group.iloc[0]
            rows.append(
                {
                    "run_id": run_id,
                    "break_id": _break_id(run_id, "RESIDUAL", [match_id]),
                    "break_type": "AMOUNT_DIFFERENCE",
                    "break_level": "DOCUMENT",
                    "nominal": first.get("nominal"),
                    "subnominal": first["subnominal"],
                    "subnominal_name": names.get(first["subnominal"]),
                    "owner": owners.get(first["subnominal"]),
                    "period": first["period"],
                    "side": None,
                    "entry_ids": JOIN.join(group["entry_id"].astype(str)),
                    "document_number": JOIN.join(
                        sorted({str(v) for v in group["document_number"].dropna()})
                    ),
                    "document_line": None,
                    "match_ref": first.get("match_ref"),
                    "posting_date": group["posting_date"].min(),
                    "currency": None,
                    "gl_amount_base": float(gl_leg["amount_base"].sum()),
                    "source_amount_base": float(src_leg["amount_base"].sum()),
                    "break_amount": float(
                        gl_leg["amount_base"].sum() - src_leg["amount_base"].sum()
                    ),
                    "description": None,
                    "counterparty": None,
                }
            )

        # -- timing: one leg in this period, the other elsewhere ----------
        timing = matched[matched["period_diff"]]
        if not timing.empty:
            for (match_id, period), group in timing.groupby(
                ["match_id", "period"], sort=False
            ):
                gl_leg = group[group["side"] == "gl"]
                src_leg = group[group["side"] == "source"]
                net = float(gl_leg["amount_base"].sum() - src_leg["amount_base"].sum())
                if round(net, 2) == 0.0:
                    continue
                first = group.iloc[0]
                other = timing[(timing["match_id"] == match_id) & (timing["period"] != period)]
                other_periods = sorted(set(other["period"]))
                rows.append(
                    {
                        "run_id": run_id,
                        "break_id": _break_id(run_id, "TIMING", [match_id, period]),
                        "break_type": "TIMING_DIFFERENCE",
                        "break_level": "DOCUMENT",
                        "nominal": first.get("nominal"),
                        "subnominal": first["subnominal"],
                        "subnominal_name": names.get(first["subnominal"]),
                        "owner": owners.get(first["subnominal"]),
                        "period": period,
                        "side": first["side"] if len(set(group["side"])) == 1 else None,
                        "entry_ids": JOIN.join(group["entry_id"].astype(str)),
                        "document_number": JOIN.join(
                            sorted({str(v) for v in group["document_number"].dropna()})
                        ),
                        "document_line": None,
                        "match_ref": first.get("match_ref"),
                        "posting_date": group["posting_date"].min(),
                        "currency": None,
                        "gl_amount_base": float(gl_leg["amount_base"].sum()),
                        "source_amount_base": float(src_leg["amount_base"].sum()),
                        "break_amount": net,
                        "description": (
                            "Counter leg posts in " + ", ".join(other_periods)
                            if other_periods
                            else None
                        ),
                        "counterparty": None,
                    }
                )

    frame = pd.DataFrame(rows)
    return finalise(frame, cfg, as_of=as_of)


def _get(extra, key):
    if isinstance(extra, pd.Series):
        value = extra.get(key)
        return None if value is None or pd.isna(value) else value
    return None


# --------------------------------------------------------------------------
# Subnominal level breaks
# --------------------------------------------------------------------------


def subnominal_breaks(
    subnominal: pd.DataFrame,
    cfg: ReconConfig,
    *,
    run_id: str,
    as_of: date,
    tolerance: float = 0.005,
) -> pd.DataFrame:
    """Raise a break where a subnominal difference is not fully explained."""
    rows: list[dict] = []
    if subnominal.empty:
        return pd.DataFrame(rows)

    owners = {s.code: s.owner for s in cfg.subnominals}
    unexplained = subnominal[subnominal["proof_difference"].abs() > tolerance]
    for _, row in unexplained.iterrows():
        rows.append(
            {
                "run_id": run_id,
                "break_id": _break_id(
                    run_id, "UNEXPLAINED", [row["subnominal"], row["period"]]
                ),
                "break_type": "UNEXPLAINED",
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
                "break_amount": float(row["proof_difference"]),
                "description": "Difference not accounted for by document level breaks.",
                "counterparty": None,
            }
        )
    return finalise(pd.DataFrame(rows), cfg, as_of=as_of)


# --------------------------------------------------------------------------
# Shared finishing
# --------------------------------------------------------------------------


def finalise(frame: pd.DataFrame, cfg: ReconConfig, *, as_of: date) -> pd.DataFrame:
    """Add ageing, severity, narrative and the absolute amount."""
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["abs_break_amount"] = frame["break_amount"].abs()
    frame["age_days"] = age_days(frame["posting_date"], as_of)
    frame["age_bucket"] = age_bucket(frame["age_days"], cfg.aging)
    frame["severity"] = severity(frame["break_amount"], frame["age_days"], cfg.aging)
    frame["explanation"] = frame.apply(lambda row: _explanation(row, cfg), axis=1)
    return frame.sort_values("abs_break_amount", ascending=False).reset_index(drop=True)


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts and values by break type."""
    if frame.empty:
        return pd.DataFrame(columns=["break_type", "break_count", "break_amount", "abs_break_amount"])
    out = (
        frame.groupby("break_type")
        .agg(
            break_count=("break_id", "size"),
            break_amount=("break_amount", "sum"),
            abs_break_amount=("abs_break_amount", "sum"),
        )
        .reset_index()
        .sort_values("abs_break_amount", ascending=False)
    )
    return out.reset_index(drop=True)
