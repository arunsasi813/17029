"""Offsets, approval routing and Exchange Impact (specification sections 5 and 16).

Three rules decide everything here, and each one is a refusal:

* **Same document, same subnominal, and never Sale against Refund.**  Auto
  clearing happens within Sale or within Refund.  A Sale and a Refund never
  auto-clear *"even when residual is exactly zero"*.
* **A group must genuinely offset.**  Section 5: *"do not clear a lone small
  balance merely because it falls inside tolerance."*  A group therefore needs
  at least one positive and one negative line; a single AED 0.004 line is not
  an offset candidate however small it is.
* **No subset search.**  Section 5: *"At scale, avoid unbounded subset
  search. Test unambiguous groups first and route conflicting candidates to
  review rather than reusing rows or choosing arbitrarily."*  A candidate
  group is determined by its key - subnominal, document, class - and is tested
  as a whole.  If the whole group does not qualify it goes to review; no
  qualifying subset of it is ever hunted for.

What is deliberately **not** a filter: RC and currency.  Section 5 says not to
carry a mandatory same-RC or same-currency rule over from a different
reconciliation process, because this control is on signed AED.  Both are
preserved for review and reporting, and neither restricts a group.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from . import schema as sch
from .config import ReconConfig
from .intake import utc_now
from .money import SCALE_AED, from_scaled, sum_scaled
from .reasons import Finding, make
from .storage import ParquetStore, StaleWriteError

#: Routes a proposed group can take (schema ``offset_proposal.route``).
AUTO_ELIGIBLE = "AUTO_ELIGIBLE"
APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
BLOCKED = "BLOCKED"

#: Identifier prefixes (section 5). A system-generated but human-approved
#: proposal commits as MAN- with a SYSTEM_PROPOSAL origin flag.
AUTO = "AUTO"
MANUAL = "MAN"

SYSTEM = "SYSTEM"
MANUAL_ORIGIN = "MANUAL"
SYSTEM_PROPOSAL = "SYSTEM_PROPOSAL"

MIXED = "MIXED"

#: Section 5: the class that always needs approval.
OTHERS_CLASS = "Others"


class OffsetError(RuntimeError):
    """An offset could not be proposed or committed."""


class NotAuthorisedError(OffsetError):
    """The actor may not perform this offset."""


@dataclass
class Candidate:
    """One open Exception Pool line considered for a group."""

    exception_line_id: str
    subnominal_id: str
    document: str | None
    normalised_class: str
    source_type: str
    signed_aed_scaled: int
    row_version: int
    approval_required: bool
    rc: str | None = None
    billing_currency: str | None = None
    origin_period: str | None = None


@dataclass
class Proposal:
    """A determined candidate group and the route it must take."""

    proposal_id: str
    subnominal_id: str
    document: str | None
    normalised_class: str
    route: str
    candidates: list[Candidate]
    threshold_scaled: int
    status: str = "Proposed"
    blocked_reason: str | None = None
    run_id: str | None = None
    findings: list[Finding] = field(default_factory=list)
    created_at: datetime | None = None

    # -- arithmetic ----------------------------------------------------

    @property
    def line_ids(self) -> list[str]:
        return [c.exception_line_id for c in self.candidates]

    @property
    def group_sum_scaled(self) -> int:
        """The signed sum of the group's AED lines (section 14: residual_aed)."""
        return sum_scaled(c.signed_aed_scaled for c in self.candidates)

    @property
    def residual_scaled(self) -> int:
        """What stays open after the group clears: the same signed sum."""
        return self.group_sum_scaled

    @property
    def source_types(self) -> list[str]:
        return sorted({c.source_type for c in self.candidates})

    @property
    def auto_committable(self) -> bool:
        return self.route == AUTO_ELIGIBLE

    @property
    def reason_codes(self) -> list[str]:
        seen: list[str] = []
        for f in self.findings:
            if f.code not in seen:
                seen.append(f.code)
        return seen

    def as_row(self, cfg: ReconConfig) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "run_id": self.run_id,
            "subnominal_id": self.subnominal_id,
            "document": self.document or "",
            "normalised_class": self.normalised_class,
            "route": self.route,
            "status": self.status,
            "line_count": len(self.candidates),
            "line_ids": "|".join(self.line_ids),
            "line_versions": "|".join(str(c.row_version) for c in self.candidates),
            "group_sum_aed": self.group_sum_scaled,
            "residual_aed": self.residual_scaled,
            "threshold_aed": self.threshold_scaled,
            "source_types": "|".join(self.source_types),
            "reason_codes": "|".join(self.reason_codes) or None,
            "rule_version": cfg.rule_version,
            "blocked_reason": self.blocked_reason,
            "decided_by": None,
            "decided_at": None,
            "decision_note": None,
            "created_at": self.created_at or utc_now(),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "document": self.document,
            "class": self.normalised_class,
            "route": self.route,
            "lines": len(self.candidates),
            "group_sum_aed": from_scaled(self.group_sum_scaled, SCALE_AED),
            "residual_aed": from_scaled(self.residual_scaled, SCALE_AED),
            "sources": self.source_types,
            "reasons": self.reason_codes,
            "blocked_reason": self.blocked_reason,
        }


@dataclass
class CommitResult:
    """What a committed offset did."""

    reco_id: str
    prefix: str
    origin: str
    subnominal_id: str
    document: str | None
    line_ids: list[str]
    cleared_sum_scaled: int
    residual_scaled: int
    offset_date: date
    offset_timestamp: datetime
    carry_line_id: str | None = None
    approver: str | None = None
    reason_note: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "reco_id": self.reco_id,
            "origin": self.origin,
            "document": self.document,
            "lines": len(self.line_ids),
            "cleared_sum_aed": from_scaled(self.cleared_sum_scaled, SCALE_AED),
            "residual_aed": from_scaled(self.residual_scaled, SCALE_AED),
            "offset_date": self.offset_date.isoformat(),
            "carry_line_id": self.carry_line_id,
        }


# ==========================================================================
# Grouping
# ==========================================================================


def business_date(moment: datetime, tz_name: str) -> date:
    """The local business date of an instant (section 5).

    Exchange Impact is summed by the **actual offset date**, not the OF month
    end, and the configured timezone decides which day that is.  The instant
    itself is kept alongside, so a late-evening UTC commit is not silently
    re-dated.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(ZoneInfo(tz_name)).date()


def _text(value: Any) -> str | None:
    """A column value as text, with a missing value as ``None``.

    A pandas missing value is truthy, so ``value or None`` keeps NaN rather
    than clearing it; a NaN document would then look like a ticket and group
    with other NaN documents. Everything that reaches a key goes through here.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    token = str(value).strip()
    return token or None


def candidates_from(frame: pd.DataFrame) -> list[Candidate]:
    """Open Exception Pool lines as offset candidates."""
    if frame is None or frame.empty:
        return []
    out: list[Candidate] = []
    for record in frame.to_dict("records"):
        amount = record.get("signed_aed")
        if amount is None or pd.isna(amount):
            # A line with no amount is not an offset candidate. It is an
            # unresolved intake problem, reported elsewhere, not cleared here.
            continue
        out.append(
            Candidate(
                exception_line_id=str(record["exception_line_id"]),
                subnominal_id=str(record["subnominal_id"]),
                document=_text(record.get("document")),
                normalised_class=_text(record.get("normalised_class")) or MIXED,
                source_type=_text(record.get("source_type")) or "",
                signed_aed_scaled=int(amount),
                row_version=int(record.get("row_version") or 1),
                approval_required=bool(record.get("approval_required")),
                rc=_text(record.get("rc")),
                billing_currency=_text(record.get("billing_currency")),
                origin_period=_text(record.get("origin_period")),
            )
        )
    return out


class OffsetEngine:
    """Proposes and commits offsets against the Exception Pool."""

    def __init__(self, store: ParquetStore, cfg: ReconConfig) -> None:
        self.store = store
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Proposing
    # ------------------------------------------------------------------

    def propose(
        self,
        subnominal_id: str,
        *,
        run_id: str | None = None,
        candidates: Sequence[Candidate] | None = None,
        new_line_ids: Iterable[str] | None = None,
    ) -> list[Proposal]:
        """Derive the determined candidate groups for a subnominal.

        ``auto_offset_horizon`` decides what a run may look at.  Section 22's
        safe default is ``new_lines_only``: a run's automatic clearing sees
        only the lines it has just generated, so enabling auto-clear does not
        retroactively sweep the standing pool.
        """
        pool = list(candidates) if candidates is not None else self.open_lines(subnominal_id)

        horizon = self.cfg.thresholds.auto_offset_horizon
        if horizon == "new_lines_only" and new_line_ids is not None:
            allowed = {str(v) for v in new_line_ids}
            pool = [c for c in pool if c.exception_line_id in allowed]

        threshold = self.cfg.thresholds.auto_offset_aed_scaled
        groups: dict[tuple[str | None, str], list[Candidate]] = {}
        no_document: list[Candidate] = []

        for candidate in pool:
            if candidate.document is None:
                # Section 5: auto scope is same document. A line with no ticket
                # has no document to share, so it cannot join an automatic
                # group at all; it stays open and visible.
                no_document.append(candidate)
                continue
            groups.setdefault((candidate.document, candidate.normalised_class), []).append(
                candidate
            )

        proposals: list[Proposal] = []
        for (document, klass), members in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if len(members) < 2:
                continue
            proposals.append(
                self._route(subnominal_id, document, klass, members, threshold, run_id)
            )

        # Lines sharing a document but not a class: Sale against Refund. These
        # are a real, reviewable condition, so they are proposed as a mixed
        # group that can never auto-clear, rather than silently ignored.
        by_document: dict[str, list[Candidate]] = {}
        for candidate in pool:
            if candidate.document is not None:
                by_document.setdefault(candidate.document, []).append(candidate)
        for document, members in sorted(by_document.items()):
            classes = {c.normalised_class for c in members}
            if len(classes) > 1 and len(members) >= 2:
                proposals.append(
                    self._route(
                        subnominal_id, document, MIXED, members, threshold, run_id
                    )
                )

        return proposals

    def _route(
        self,
        subnominal_id: str,
        document: str | None,
        klass: str,
        members: list[Candidate],
        threshold: int,
        run_id: str | None,
    ) -> Proposal:
        """Decide which route a determined group must take."""
        proposal = Proposal(
            proposal_id=f"PROP-{subnominal_id}-{uuid.uuid4().hex[:10]}",
            subnominal_id=subnominal_id,
            document=document,
            normalised_class=klass,
            route=BLOCKED,
            candidates=list(members),
            threshold_scaled=threshold,
            run_id=run_id,
            created_at=utc_now(),
        )

        amounts = [c.signed_aed_scaled for c in members]
        has_positive = any(a > 0 for a in amounts)
        has_negative = any(a < 0 for a in amounts)
        classes = {c.normalised_class for c in members}
        needs_approval = any(c.approval_required for c in members) or klass == OTHERS_CLASS

        if not (has_positive and has_negative):
            # Section 5: a lone small balance is not cleared merely because it
            # falls inside the tolerance.
            proposal.route = BLOCKED
            proposal.blocked_reason = (
                "the group has no offsetting signs; a balance is not cleared merely "
                "because it falls inside the offset level"
            )
            return proposal

        if len(classes) > 1:
            # Sale against Refund: never automatic, at any residual.
            proposal.route = APPROVAL_REQUIRED
            proposal.findings.append(
                self._finding(
                    "APPROVAL_REQUIRED",
                    "the group mixes Sale and Refund, which never auto-clears even at "
                    "a residual of exactly zero"
                    + (
                        ""
                        if self.cfg.thresholds.manual_allows_mixed_class
                        else "; manual clearing of a mixed group is not permitted by "
                        "the current manual policy either"
                    ),
                    proposal,
                    {"classes": "|".join(sorted(classes))},
                )
            )
            return proposal

        if needs_approval:
            # Others, Spreadsheet, Receivables or Manual involved.
            proposal.route = APPROVAL_REQUIRED
            proposal.findings.append(
                self._finding(
                    "APPROVAL_REQUIRED",
                    "the group involves an approval-required source class, so no row "
                    "moves until an authorised approver accepts it",
                    proposal,
                    {"sources": "|".join(proposal.source_types)},
                )
            )
            return proposal

        if not self.cfg.thresholds.within_auto_offset(proposal.residual_scaled):
            proposal.route = APPROVAL_REQUIRED
            proposal.blocked_reason = None
            proposal.findings.append(
                self._finding(
                    "APPROVAL_REQUIRED",
                    f"the group's residual {from_scaled(proposal.residual_scaled, SCALE_AED)} "
                    f"exceeds the offset level "
                    f"{from_scaled(threshold, SCALE_AED)}, so it is routed to review "
                    "rather than cleared or broken into a qualifying subset",
                    proposal,
                    {
                        "residual_aed": str(from_scaled(proposal.residual_scaled, SCALE_AED)),
                        "threshold_aed": str(from_scaled(threshold, SCALE_AED)),
                    },
                )
            )
            return proposal

        proposal.route = AUTO_ELIGIBLE
        if not self.cfg.thresholds.auto_offset_enabled:
            # Section 22 safe default: propose, never commit.
            proposal.findings.append(
                self._finding(
                    "APPROVAL_REQUIRED",
                    "the group qualifies for automatic clearing, but automatic "
                    "clearing is disabled, so it is proposed and nothing moves",
                    proposal,
                    {"auto_offset_enabled": False},
                )
            )
        return proposal

    # ------------------------------------------------------------------
    # Reading the pool
    # ------------------------------------------------------------------

    def open_lines(self, subnominal_id: str) -> list[Candidate]:
        """Every open Exception Pool line for a subnominal."""
        frame = self.store.read(
            "exception_line",
            filters=[("subnominal_id", "==", subnominal_id), ("status", "==", "OPEN")],
            scaled=True,
        )
        return candidates_from(frame)

    def active_memberships(self, subnominal_id: str) -> set[str]:
        """Lines already cleared in an active committed group.

        Section 5: *"One amount-bearing line cannot be cleared in two active
        groups."*
        """
        memberships = self.store.read(
            "reconciliation_line", filters=[("subnominal_id", "==", subnominal_id)]
        )
        if memberships.empty:
            return set()
        recos = self.store.read(
            "reconciliation", filters=[("subnominal_id", "==", subnominal_id)]
        )
        active = (
            set(recos.loc[recos["status"] == "COMMITTED", "reco_id"].astype(str))
            if not recos.empty
            else set()
        )
        return {
            str(r["exception_line_id"])
            for _, r in memberships.iterrows()
            if str(r["reco_id"]) in active
        }

    # ------------------------------------------------------------------
    # Committing
    # ------------------------------------------------------------------

    def commit(
        self,
        proposal: Proposal,
        *,
        actor: str,
        approver: str | None = None,
        reason_note: str | None = None,
        authorised: bool = False,
        manual: bool = False,
        moment: datetime | None = None,
    ) -> CommitResult:
        """Commit a group: lines, membership and impact move together.

        Section 5: *"Lock or version-check the selected items, revalidate
        eligibility and permissions, then commit the group, offset lines and
        impact together."*  Parquet has no row lock, so the version check is
        optimistic: every selected line must still carry the row version it had
        when the proposal was made, or the whole commit is refused with
        ``STALE_LINE`` and nothing is written.
        """
        if proposal.route == BLOCKED:
            raise OffsetError(
                f"{proposal.proposal_id} is blocked and cannot be committed: "
                f"{proposal.blocked_reason}"
            )
        if proposal.route == APPROVAL_REQUIRED and not authorised:
            raise NotAuthorisedError(
                f"{proposal.proposal_id} needs an authorised approval before any row "
                "moves; it stays open"
            )
        if proposal.route == AUTO_ELIGIBLE and not authorised:
            if not self.cfg.thresholds.auto_offset_enabled:
                raise NotAuthorisedError(
                    f"{proposal.proposal_id} qualifies automatically, but automatic "
                    "clearing is disabled; approve it explicitly or enable it"
                )

        if manual and not reason_note:
            # Section 5: a manual offset carries a recorded reason.
            raise OffsetError("a manual offset needs a recorded reason")

        already = self.active_memberships(proposal.subnominal_id)
        clash = [lid for lid in proposal.line_ids if lid in already]
        if clash:
            raise StaleWriteError(
                f"{len(clash)} line(s) are already cleared in an active group: "
                f"{clash[:5]}"
            )

        # -- identifiers (section 5) ---------------------------------------
        # *"Distinct starts for system and manual IDs... system-generated but
        # human-approved proposals get MAN- plus a System proposal origin
        # flag."*  So AUTO- is reserved for a group the system cleared by
        # itself. The moment a person approves one, it is a human-approved
        # commit of a system proposal, whatever route it qualified for.
        system_committed = (
            not manual
            and proposal.route == AUTO_ELIGIBLE
            and self.cfg.thresholds.auto_offset_enabled
            and approver is None
        )
        if manual:
            prefix, origin = MANUAL, MANUAL_ORIGIN
        elif system_committed:
            prefix, origin = AUTO, SYSTEM
        else:
            prefix, origin = MANUAL, SYSTEM_PROPOSAL

        reco_id = f"{prefix}-{proposal.subnominal_id}-{uuid.uuid4().hex[:10]}"
        stamp = moment or utc_now()
        offset_date = business_date(stamp, self.cfg.timezone)
        residual = proposal.residual_scaled

        tables = (
            "exception_line",
            "reconciliation",
            "reconciliation_line",
            "exchange_impact_contribution",
            "offset_proposal",
        )
        with self.store.transaction(tables):
            # Optimistic version check, then the status change.
            self.store.update_rows(
                "exception_line",
                partition={"subnominal_id": proposal.subnominal_id},
                key_column="exception_line_id",
                updates={
                    c.exception_line_id: {
                        "status": "OFFSET",
                        "reco_id": reco_id,
                        "updated_at": stamp,
                    }
                    for c in proposal.candidates
                },
                expected_versions={
                    c.exception_line_id: c.row_version for c in proposal.candidates
                },
            )

            carry_line_id = None
            if residual != 0:
                # Section 5: keep an open nonzero impact represented in the
                # Exception Pool, so removing the offset lines does not change
                # the OF position. Exactly one carry line, never also a summed
                # report contribution (section 14).
                carry_line_id = f"{reco_id}:carry"
                self.store.write(
                    "exception_line",
                    pd.DataFrame([self._carry_line(proposal, reco_id, residual, stamp)]),
                )

            self.store.write(
                "reconciliation",
                pd.DataFrame(
                    [
                        {
                            "reco_id": reco_id,
                            "prefix": prefix,
                            "origin": origin,
                            "subnominal_id": proposal.subnominal_id,
                            "document": proposal.document,
                            "cross_document": proposal.document is None,
                            "proposal_id": proposal.proposal_id,
                            "status": "COMMITTED",
                            "offset_timestamp": stamp,
                            "offset_date": offset_date,
                            "timezone": self.cfg.timezone,
                            "line_count": len(proposal.candidates),
                            "cleared_sum_aed": proposal.group_sum_scaled,
                            "residual_aed": residual,
                            "threshold_aed": (
                                self.cfg.thresholds.manual_limit_aed_scaled
                                if manual
                                else proposal.threshold_scaled
                            ),
                            "threshold_version": (
                                self.cfg.thresholds.manual_limit_version
                                if manual
                                else self.cfg.thresholds.version
                            ),
                            "policy_version": self.cfg.policy_version,
                            "actor": actor,
                            "approver": approver,
                            "reason_note": reason_note,
                            "reversed_by": None,
                        }
                    ]
                ),
            )

            self.store.write(
                "reconciliation_line",
                pd.DataFrame(
                    [
                        {
                            "reco_id": reco_id,
                            "exception_line_id": c.exception_line_id,
                            "subnominal_id": proposal.subnominal_id,
                            "position": position,
                            "signed_aed": c.signed_aed_scaled,
                            "row_version_at_commit": c.row_version,
                            "committed_at": stamp,
                        }
                        for position, c in enumerate(proposal.candidates, start=1)
                    ]
                ),
            )

            # Section 5: *"a zero-group contribution remains auditable without a
            # separate financial line"* - so a zero contribution is still
            # recorded here, and simply carries no carry line.
            self.store.write(
                "exchange_impact_contribution",
                pd.DataFrame(
                    [
                        {
                            "impact_contribution_id": f"{reco_id}:impact",
                            "reco_id": reco_id,
                            "subnominal_id": proposal.subnominal_id,
                            "offset_date": offset_date,
                            "timezone": self.cfg.timezone,
                            "contribution_aed": residual,
                            "origin": origin,
                            "carry_line_id": carry_line_id,
                            "created_at": stamp,
                        }
                    ]
                ),
            )

            proposal.status = "Committed"
            row = proposal.as_row(self.cfg)
            row.update({"decided_by": approver or actor, "decided_at": stamp})
            self.store.write(
                "offset_proposal", sch.rows_to_frame([row], sch.OFFSET_PROPOSAL)
            )

        return CommitResult(
            reco_id=reco_id,
            prefix=prefix,
            origin=origin,
            subnominal_id=proposal.subnominal_id,
            document=proposal.document,
            line_ids=proposal.line_ids,
            cleared_sum_scaled=proposal.group_sum_scaled,
            residual_scaled=residual,
            offset_date=offset_date,
            offset_timestamp=stamp,
            carry_line_id=carry_line_id,
            approver=approver,
            reason_note=reason_note,
        )

    def _carry_line(
        self, proposal: Proposal, reco_id: str, residual: int, stamp: datetime
    ) -> dict[str, Any]:
        """The open Exchange Impact carry left by a committed group."""
        origin_periods = sorted(
            {c.origin_period for c in proposal.candidates if c.origin_period}
        )
        return {
            "exception_line_id": f"{reco_id}:carry",
            "origin": "RELEASE",
            "release_id": None,
            "opening_item_id": None,
            "line_id": None,
            "nominal": self.cfg.nominal,
            "subnominal_id": proposal.subnominal_id,
            # Section 14: a January exception worked in March keeps its January
            # origin period. The carry inherits the group's earliest origin.
            "origin_period": origin_periods[0] if origin_periods else proposal.document,
            "source_type": "EXCHANGE_IMPACT",
            "carrier": None,
            "document": proposal.document,
            "raw_class": "Exchange Impact",
            "normalised_class": OTHERS_CLASS,
            "approval_required": True,
            "signed_aed": residual,
            "billed_amount": None,
            "billing_currency": None,
            "entered_amount": None,
            "entered_currency": None,
            "rc": None,
            "invoice_ref": None,
            "status": "OPEN",
            "row_version": 1,
            "reco_id": reco_id,
            "impact_carry": True,
            "reason_codes": None,
            "opened_at": stamp,
            "updated_at": stamp,
        }

    # ------------------------------------------------------------------
    # Manual offsets (section 5)
    # ------------------------------------------------------------------

    def manual_group(
        self,
        subnominal_id: str,
        line_ids: Sequence[str],
        *,
        candidates: Sequence[Candidate] | None = None,
    ) -> Proposal:
        """Build a manual group from an explicit selection.

        A manual offset may cross documents within one subnominal.  Section 5:
        *"No cross-subnominal offset rule is defined."*  So a selection that
        reaches outside the subnominal is refused rather than interpreted.
        """
        pool = {
            c.exception_line_id: c
            for c in (candidates if candidates is not None else self.open_lines(subnominal_id))
        }
        missing = [lid for lid in line_ids if lid not in pool]
        if missing:
            raise StaleWriteError(
                f"{len(missing)} selected line(s) are not open in {subnominal_id}: "
                f"{missing[:5]}"
            )
        members = [pool[lid] for lid in line_ids]
        outside = sorted({c.subnominal_id for c in members} - {subnominal_id})
        if outside:
            raise OffsetError(
                "a manual offset stays within one subnominal; no cross-subnominal "
                f"offset rule is defined (selection reaches {outside})"
            )
        if len(members) < 2:
            raise OffsetError("an offset needs at least two lines")

        documents = sorted({c.document for c in members if c.document})
        classes = {c.normalised_class for c in members}
        cross_document = len({c.document for c in members}) > 1
        proposal = Proposal(
            proposal_id=f"MPROP-{subnominal_id}-{uuid.uuid4().hex[:10]}",
            subnominal_id=subnominal_id,
            document=documents[0] if documents and not cross_document else None,
            normalised_class=classes.pop() if len(classes) == 1 else MIXED,
            route=APPROVAL_REQUIRED,
            candidates=members,
            threshold_scaled=self.cfg.thresholds.manual_limit_aed_scaled,
            created_at=utc_now(),
        )

        if cross_document and not self.cfg.thresholds.manual_allows_cross_document:
            proposal.route = BLOCKED
            proposal.blocked_reason = (
                "the manual policy in force does not permit a cross-document offset"
            )
            return proposal
        if proposal.normalised_class == MIXED and not self.cfg.thresholds.manual_allows_mixed_class:
            proposal.route = BLOCKED
            proposal.blocked_reason = (
                "the manual policy in force does not permit clearing Sale against "
                "Refund; whether it should is an open Finance decision"
            )
            return proposal
        if not self.cfg.thresholds.within_manual_limit(proposal.residual_scaled):
            proposal.route = BLOCKED
            proposal.blocked_reason = (
                f"the residual {from_scaled(proposal.residual_scaled, SCALE_AED)} exceeds "
                f"the manual limit "
                f"{from_scaled(self.cfg.thresholds.manual_limit_aed_scaled, SCALE_AED)} "
                f"(version {self.cfg.thresholds.manual_limit_version})"
            )
            return proposal
        return proposal

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------

    def record(self, proposals: Sequence[Proposal]) -> int:
        """Store proposals without moving any row (section 14 stage 7)."""
        if not proposals:
            return 0
        return self._store_proposals([p.as_row(self.cfg) for p in proposals])

    def reject(self, proposal: Proposal, *, actor: str, note: str) -> None:
        """Reject a proposal; the rows stay open."""
        if not note or not str(note).strip():
            raise OffsetError("rejecting a proposal needs a recorded reason")
        proposal.status = "Rejected"
        row = proposal.as_row(self.cfg)
        row.update({"decided_by": actor, "decided_at": utc_now(), "decision_note": note})
        self._store_proposals([row])

    def _store_proposals(self, rows: list[dict[str, Any]]) -> int:
        """Write proposal rows so each proposal has exactly one current row.

        A proposal is recorded when it is raised and written again when it is
        decided.  Appending both would leave two rows under one proposal_id -
        one Proposed, one Rejected, the first with no decision timestamp to
        order them by - so "what is this proposal's status" would have two
        answers.  The row for a proposal already stored is replaced.
        """
        if not rows:
            return 0
        incoming = sch.rows_to_frame(rows, sch.OFFSET_PROPOSAL)
        subnominals = sorted({str(v) for v in incoming["subnominal_id"]})
        for subnominal_id in subnominals:
            mine = incoming.loc[incoming["subnominal_id"] == subnominal_id]
            existing = self.store.read(
                "offset_proposal", filters=[("subnominal_id", "==", subnominal_id)]
            )
            if not existing.empty:
                kept = existing.loc[~existing["proposal_id"].isin(set(mine["proposal_id"]))]
                mine = pd.concat([kept, mine], ignore_index=True)
            self.store.write("offset_proposal", mine, mode="replace_partitions")
        return len(rows)

    # ------------------------------------------------------------------
    # Exchange Impact reporting
    # ------------------------------------------------------------------

    def exchange_impact(
        self, subnominal_id: str, *, origin: str | None = None
    ) -> pd.DataFrame:
        """Daily signed impact by subnominal and actual offset date.

        Two accepted residuals of +0.01 on the same day make +0.02 of daily
        impact for that subnominal, not zero.  A day whose contributions net to
        zero is still shown, because the contributions beneath it are auditable.
        """
        frame = self.store.read(
            "exchange_impact_contribution",
            filters=[("subnominal_id", "==", subnominal_id)],
            scaled=True,
        )
        if frame.empty:
            return pd.DataFrame(
                columns=["subnominal_id", "offset_date", "contributions", "impact_aed"]
            )
        if origin is not None:
            frame = frame.loc[frame["origin"] == origin]
        grouped = (
            frame.groupby(["subnominal_id", "offset_date"], sort=True)
            .agg(contributions=("impact_contribution_id", "count"),
                 impact_scaled=("contribution_aed", "sum"))
            .reset_index()
        )
        grouped["impact_aed"] = grouped["impact_scaled"].map(
            lambda v: from_scaled(int(v), SCALE_AED)
        )
        return grouped.drop(columns=["impact_scaled"])

    # ------------------------------------------------------------------

    def _finding(
        self, code: str, message: str, proposal: Proposal, detail: dict[str, Any]
    ) -> Finding:
        return make(
            code,
            message,
            overrides=self.cfg.severity_overrides,
            subnominal=proposal.subnominal_id,
            target=proposal.proposal_id,
            exposure_aed_scaled=proposal.residual_scaled,
            detail=detail,
        )
