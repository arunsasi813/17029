"""CCD invoice-level matching (specification sections 4 and 15).

The ladder is: **current month, then immediate previous, then immediate next,
then older official files**, newest first.  Only unresolved invoice keys move
down a rung, and the search stops as soon as an invoice ties.

Two prohibitions govern how a group is chosen, and they are what make this
module longer than a sum would be:

* *"Do not use amount-only matching, sum repeated snapshots, or choose
  arbitrarily between ambiguous sets."*
* *"do not select arbitrary subsets solely because their amounts sum to the
  invoice."*

So a candidate group is never searched for.  It is **determined** by the
invoice key: every eligible line in that month carrying the same normalised
invoice reference and billing currency, de-duplicated by approved business
key, is the group.  Its sum either explains the OF amount or it does not.  A
subset that happens to add up is not a match, and is never looked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import pandas as pd

from .config import ReconConfig
from .money import SCALE_SOURCE, from_scaled, sum_scaled
from .parsers.base import shift_month
from .reasons import Finding, make

#: Outcomes recorded on an invoice decision (schema ``invoice_match.outcome``).
MATCHED = "MATCHED"
PARTIAL = "PARTIAL"
NO_MATCH = "NO_MATCH"
AMBIGUOUS = "AMBIGUOUS"
BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class InvoiceKey:
    """What identifies an invoice for the purposes of the ladder."""

    invoice_ref: str
    currency: str

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.invoice_ref}/{self.currency}"


@dataclass
class OfInvoice:
    """One OF invoice to explain, with its anchors."""

    key: InvoiceKey
    expected_scaled: int | None
    of_line_ids: list[str]
    invoice_month: str | None
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.blocks_release for f in self.findings)


@dataclass
class MatchDecision:
    """The decision for one invoice, with the evidence behind it."""

    invoice_match_id: str
    key: InvoiceKey
    outcome: str
    expected_scaled: int | None
    matched_scaled: int | None
    variance_scaled: int | None
    of_line_ids: list[str]
    invoice_month: str | None
    strategy: str | None = None
    stages_searched: list[str] = field(default_factory=list)
    accepted_months: list[str] = field(default_factory=list)
    accepted_line_ids: list[str] = field(default_factory=list)
    alternative_line_ids: list[str] = field(default_factory=list)
    duplicate_line_ids: list[str] = field(default_factory=list)
    missing_coverage: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def reason_codes(self) -> list[str]:
        seen: list[str] = []
        for f in self.findings:
            if f.code not in seen:
                seen.append(f.code)
        return seen

    @property
    def resolved(self) -> bool:
        return self.outcome == MATCHED

    def as_row(self, *, run_id: str, subnominal: str, period: str, rule_version: str) -> dict:
        return {
            "invoice_match_id": self.invoice_match_id,
            "run_id": run_id,
            "subnominal_id": subnominal,
            "period": period,
            "invoice_ref": self.key.invoice_ref,
            "of_line_ids": "|".join(self.of_line_ids),
            "expected_amount": self.expected_scaled,
            "expected_currency": self.key.currency,
            "matched_amount": self.matched_scaled,
            "variance_amount": self.variance_scaled,
            "outcome": self.outcome,
            "strategy": self.strategy,
            "stages_searched": "|".join(self.stages_searched),
            "accepted_months": "|".join(self.accepted_months),
            "accepted_line_ids": "|".join(self.accepted_line_ids),
            "alternative_line_ids": "|".join(self.alternative_line_ids),
            "missing_coverage": "|".join(self.missing_coverage) or None,
            "reason_codes": "|".join(self.reason_codes) or None,
            "rule_version": rule_version,
        }


# --------------------------------------------------------------------------
# The eligible archive
# --------------------------------------------------------------------------


class CcdArchive:
    """Eligible official CCD lines, indexed for the ladder.

    Section 15: *"Eligible official source versions only."*  An Interim file
    is a half-month report and is not eligible for generation, so it never
    reaches this index.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        cfg: ReconConfig,
        *,
        eligible_file_ids: Iterable[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self._index: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self._months: set[str] = set()
        if frame is None or frame.empty:
            return

        work = frame
        if "generation" in work.columns:
            work = work.loc[work["generation"] == "Official"]
        if eligible_file_ids is not None:
            allowed = set(eligible_file_ids)
            work = work.loc[work["source_file_id"].isin(allowed)]

        for row in work.to_dict("records"):
            ref = row.get("invoice_ref_of_format")
            currency = _norm(row.get("billing_currency"))
            month = row.get("coverage_month")
            if not ref or not currency or not month:
                # A line whose key is incomplete is still evidence, but it
                # cannot be looked up by key. It is reported by generation as
                # an unsupported source row, not dropped here.
                continue
            self._months.add(str(month))
            self._index.setdefault((str(ref), currency, str(month)), []).append(row)

    @property
    def months(self) -> set[str]:
        """Coverage months the eligible archive actually holds."""
        return set(self._months)

    def __len__(self) -> int:
        return sum(len(v) for v in self._index.values())

    def group(self, key: InvoiceKey, month: str) -> tuple[list[dict], list[dict]]:
        """The determined group for a key in a month, and its duplicates.

        Section 15: a file hash flags a byte-identical reupload, but mirrored
        extracts and corrected versions can present the same business row
        twice with different line ids.  The approved business key is what
        separates those from two genuine payment rows, so lines sharing a
        business key are collapsed to one and the discarded ones are returned
        for reporting.
        """
        rows = self._index.get((key.invoice_ref, key.currency, month), [])
        kept: list[dict] = []
        duplicates: list[dict] = []
        seen: dict[str, dict] = {}
        for row in rows:
            identity = row.get("business_key")
            if identity and identity in seen:
                duplicates.append(row)
                continue
            if identity:
                seen[identity] = row
            kept.append(row)
        return kept, duplicates


# --------------------------------------------------------------------------
# The priority sequence
# --------------------------------------------------------------------------


def month_sequence(
    cfg: ReconConfig, anchor: str, available: Iterable[str]
) -> list[tuple[str, str]]:
    """The (stage, month) rungs to search, in order.

    ``older`` expands to the months the archive actually holds before the
    previous month, newest first by default, limited by
    ``ccd.older_limit_months``.
    """
    held = {str(m) for m in available}
    previous = shift_month(anchor, -1)
    following = shift_month(anchor, 1)
    rungs: list[tuple[str, str]] = []
    for stage in cfg.ccd.priority:
        if stage == "current":
            rungs.append(("current", anchor))
        elif stage == "previous":
            rungs.append(("previous", previous))
        elif stage == "next":
            rungs.append(("next", following))
        elif stage == "older":
            horizon = {
                shift_month(anchor, -(n + 2)) for n in range(cfg.ccd.older_limit_months)
            }
            older = sorted(held & horizon, reverse=cfg.ccd.older_order == "newest_first")
            rungs.extend(("older", m) for m in older)
    return rungs


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


def match_invoice(
    invoice: OfInvoice,
    archive: CcdArchive,
    cfg: ReconConfig,
    *,
    anchor_month: str,
    match_id: str,
    subnominal: str | None = None,
    period: str | None = None,
) -> MatchDecision:
    """Walk the ladder for one invoice and record what it found."""
    decision = MatchDecision(
        invoice_match_id=match_id,
        key=invoice.key,
        outcome=NO_MATCH,
        expected_scaled=invoice.expected_scaled,
        matched_scaled=None,
        variance_scaled=None,
        of_line_ids=list(invoice.of_line_ids),
        invoice_month=invoice.invoice_month,
        findings=list(invoice.findings),
    )

    if invoice.blocked:
        decision.outcome = BLOCKED
        return decision

    rungs = month_sequence(cfg, anchor_month, archive.months)
    partials: list[tuple[str, str, list[dict], int]] = []

    for stage, month in rungs:
        label = f"{stage}:{month}"
        decision.stages_searched.append(label)

        if month not in archive.months:
            # Section 4.3: show which coverage is missing rather than
            # substituting a half-month file.
            decision.missing_coverage.append(label)
            if stage == "next":
                decision.findings.append(
                    _finding(
                        cfg,
                        "NEXT_CCD_NOT_AVAILABLE",
                        f"no official CCD file covers {month}, so the next-month rung "
                        "of the ladder could not be searched",
                        invoice,
                        subnominal,
                        period,
                        {"coverage": month},
                    )
                )
            continue

        group, duplicates = archive.group(invoice.key, month)
        decision.duplicate_line_ids.extend(str(d["ccd_line_id"]) for d in duplicates)
        if duplicates:
            decision.findings.append(
                _finding(
                    cfg,
                    "DUPLICATE_BUSINESS_ROW",
                    f"{len(duplicates)} line(s) in {month} repeat an approved business "
                    "key and were counted once",
                    invoice,
                    subnominal,
                    period,
                    {"coverage": month, "collapsed": len(duplicates)},
                )
            )
        if not group:
            continue

        total = sum_scaled(r.get("billed_signed") for r in group)
        if invoice.expected_scaled is not None and total == invoice.expected_scaled:
            earlier = [str(r["ccd_line_id"]) for _, _, rows, _ in partials for r in rows]
            if earlier and cfg.ccd.cross_month_enabled:
                # Section 15: *"If both an independently complete month and a
                # cross-month set look valid while earlier rows remain
                # unexplained, report the ambiguity rather than using a
                # potentially duplicated set."*  Both readings are live only
                # where cross-month accumulation is permitted, so that is the
                # condition under which nothing is allocated.
                decision.outcome = AMBIGUOUS
                decision.matched_scaled = None
                decision.variance_scaled = None
                decision.alternative_line_ids = earlier + [
                    str(r["ccd_line_id"]) for r in group
                ]
                decision.findings.append(
                    _finding(
                        cfg,
                        "CCD_AMBIGUOUS",
                        f"{month} explains the invoice on its own, while "
                        f"{len(earlier)} eligible line(s) on earlier rungs stay "
                        "unexplained; the set may be a duplicated snapshot, so "
                        "nothing is allocated",
                        invoice,
                        subnominal,
                        period,
                        {
                            "complete_month": month,
                            "unexplained_lines": len(earlier),
                            "stages": "|".join(decision.stages_searched),
                        },
                    )
                )
                return decision

            decision.outcome = MATCHED
            decision.strategy = label
            decision.matched_scaled = total
            decision.variance_scaled = 0
            decision.accepted_months = [month]
            decision.accepted_line_ids = [str(r["ccd_line_id"]) for r in group]
            # Earlier rungs held eligible lines that this month explains without
            # them. They are preserved for review and allocated nothing.
            decision.alternative_line_ids = earlier
            return decision

        partials.append((stage, month, group, total))

    return _unresolved(decision, invoice, partials, cfg, subnominal, period)


def _unresolved(
    decision: MatchDecision,
    invoice: OfInvoice,
    partials: list[tuple[str, str, list[dict], int]],
    cfg: ReconConfig,
    subnominal: str | None,
    period: str | None,
) -> MatchDecision:
    """Decide what an unresolved invoice is: no match, partial or ambiguous."""
    if not partials:
        decision.outcome = NO_MATCH
        decision.findings.append(
            _finding(
                cfg,
                "CCD_NO_MATCH",
                "no eligible official CCD line carries this invoice reference and "
                "billing currency on any searched rung",
                invoice,
                subnominal,
                period,
                {"stages": "|".join(decision.stages_searched)},
            )
        )
        return decision

    decision.alternative_line_ids = [
        str(r["ccd_line_id"]) for _, _, rows, _ in partials for r in rows
    ]

    if not cfg.ccd.cross_month_enabled:
        stage, month, rows, total = partials[0]
        decision.outcome = PARTIAL
        decision.strategy = None
        decision.matched_scaled = None
        decision.variance_scaled = (
            None
            if invoice.expected_scaled is None
            else invoice.expected_scaled - total
        )
        decision.findings.append(
            _finding(
                cfg,
                "CCD_PARTIAL",
                f"the determined group in {month} nets to "
                f"{from_scaled(total, SCALE_SOURCE)} against an OF entered value of "
                f"{from_scaled(invoice.expected_scaled, SCALE_SOURCE)}; cross-month "
                "combination is disabled, so no amount is allocated",
                invoice,
                subnominal,
                period,
                {
                    "coverage": month,
                    "stage": stage,
                    "group_lines": len(rows),
                    "cross_month_enabled": False,
                },
            )
        )
        return decision

    # Cross-month accumulation, only under the approved rule. Every eligible
    # line from every searched rung is taken together: this is still a
    # determined set, not a subset chosen because it adds up.
    #
    # The business key is collapsed across the whole accumulated set, not only
    # within each month.  A mirrored or re-cut monthly extract can carry the
    # same business row in two files, and adding both would double a real
    # payment - the duplication section 15 says to guard against.  The rung
    # order decides which occurrence is kept, so the earliest-searched month
    # keeps the row and the later repeat is reported.
    all_rows = []
    repeated: list[dict] = []
    seen_keys: set[str] = set()
    for _, _, rows, _ in partials:
        for row in rows:
            identity = row.get("business_key")
            if identity and identity in seen_keys:
                repeated.append(row)
                continue
            if identity:
                seen_keys.add(identity)
            all_rows.append(row)
    if repeated:
        decision.duplicate_line_ids.extend(str(r["ccd_line_id"]) for r in repeated)
        decision.findings.append(
            _finding(
                cfg,
                "DUPLICATE_BUSINESS_ROW",
                f"{len(repeated)} line(s) repeat an approved business key in another "
                "searched month and were counted once in the cross-month set",
                invoice,
                subnominal,
                period,
                {
                    "collapsed": len(repeated),
                    "months": "|".join(
                        sorted({str(r["coverage_month"]) for r in repeated})
                    ),
                },
            )
        )
    months = sorted({str(r["coverage_month"]) for r in all_rows})
    total = sum_scaled(r.get("billed_signed") for r in all_rows)

    if invoice.expected_scaled is not None and total == invoice.expected_scaled:
        decision.outcome = MATCHED
        decision.strategy = "cross_month:" + "|".join(months)
        decision.matched_scaled = total
        decision.variance_scaled = 0
        decision.accepted_months = months
        decision.accepted_line_ids = [str(r["ccd_line_id"]) for r in all_rows]
        decision.alternative_line_ids = []
        return decision

    decision.outcome = PARTIAL
    decision.variance_scaled = (
        None if invoice.expected_scaled is None else invoice.expected_scaled - total
    )
    decision.findings.append(
        _finding(
            cfg,
            "CCD_PARTIAL",
            f"the eligible lines across {', '.join(months)} net to "
            f"{from_scaled(total, SCALE_SOURCE)} against an OF entered value of "
            f"{from_scaled(invoice.expected_scaled, SCALE_SOURCE)}",
            invoice,
            subnominal,
            period,
            {"months": "|".join(months), "group_lines": len(all_rows)},
        )
    )
    return decision


def match_invoices(
    invoices: Sequence[OfInvoice],
    archive: CcdArchive,
    cfg: ReconConfig,
    *,
    run_id: str,
    anchor_month: str,
    subnominal: str | None = None,
    period: str | None = None,
) -> list[MatchDecision]:
    """Walk the ladder for every unresolved invoice key."""
    decisions: list[MatchDecision] = []
    for index, invoice in enumerate(invoices):
        decisions.append(
            match_invoice(
                invoice,
                archive,
                cfg,
                anchor_month=anchor_month,
                match_id=f"{run_id}:inv{index:05d}",
                subnominal=subnominal,
                period=period,
            )
        )
    return decisions


# --------------------------------------------------------------------------
# Building the OF side
# --------------------------------------------------------------------------


def of_invoices(frame: pd.DataFrame, cfg: ReconConfig) -> list[OfInvoice]:
    """Group OF postings into the invoice keys the ladder will search.

    Section 4.5: the legacy group/expand joins on invoice number alone and can
    repeat CCD rows when several OF rows match.  Grouping the OF side first,
    by reference **and currency**, and keeping the parent OF ids, is what
    prevents that fan-out.
    """
    if frame is None or frame.empty:
        return []

    work = frame.loc[frame["invoice_ref_normalised"].notna()].copy()
    if work.empty:
        return []

    invoices: list[OfInvoice] = []
    for ref, rows in work.groupby("invoice_ref_normalised", sort=True):
        currencies = sorted({_norm(c) for c in rows["entered_currency"] if _norm(c)})
        months = sorted({str(m) for m in rows["invoice_month"] if m and not pd.isna(m)})
        line_ids = [str(v) for v in rows["of_line_id"]]
        findings: list[Finding] = []

        if len(currencies) != 1:
            # Section 4.5: block a conflicting currency rather than picking one.
            findings.append(
                make(
                    "OF_INVOICE_AMBIGUOUS",
                    f"OF rows for invoice {ref} carry "
                    f"{len(currencies) or 'no'} entered currencies, so the invoice "
                    "check has no single comparison currency",
                    overrides=cfg.severity_overrides,
                    target=str(ref),
                    detail={"currencies": "|".join(currencies), "of_lines": len(line_ids)},
                )
            )
        if len(months) > 1:
            findings.append(
                make(
                    "OF_INVOICE_AMBIGUOUS",
                    f"OF rows for invoice {ref} carry {len(months)} different invoice "
                    "dates, so the billing month for valuation is ambiguous",
                    overrides=cfg.severity_overrides,
                    target=str(ref),
                    detail={"invoice_months": "|".join(months)},
                )
            )

        invoices.append(
            OfInvoice(
                key=InvoiceKey(str(ref), currencies[0] if len(currencies) == 1 else ""),
                expected_scaled=sum_scaled(rows["entered_amount"]),
                of_line_ids=line_ids,
                invoice_month=months[0] if len(months) == 1 else None,
                findings=findings,
            )
        )
    return invoices


# --------------------------------------------------------------------------


def _finding(
    cfg: ReconConfig,
    code: str,
    message: str,
    invoice: OfInvoice,
    subnominal: str | None,
    period: str | None,
    detail: dict[str, Any],
) -> Finding:
    return make(
        code,
        message,
        overrides=cfg.severity_overrides,
        target=str(invoice.key),
        subnominal=subnominal,
        period=period,
        exposure_aed_scaled=None,
        detail=detail,
    )


def _norm(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    token = str(value).strip().upper()
    return token or None
