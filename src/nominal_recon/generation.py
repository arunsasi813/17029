"""Draft generation and the OF tie-out (specification sections 2.4, 2.5, 3, 4 and 14).

The generated document list is what claims to explain a subnominal's OF
movement for a period.  It is built from five branches:

* **SLP** - eligible SLP3209 detail, excluding the PGE journal sources;
* **CCD** - official CCD billed lines **accepted by an invoice decision**,
  valued in AED at the rate for their billing currency and the OF invoice
  month;
* **IT_EXCHANGE** - document adjustments, signed per the PROTYP rule;
* **MANUAL_INVOICE** and **SPREADSHEET** - the two OF-derived branches.

Then it is tied out: the signed AED total of that list, **before any
offsetting**, against the net OF ``Accounted Value`` for the subnominal and
period.  Section 2.5 is unambiguous about what that tie means:

    *"The AED 0.01 offset rule is not a permission to release an OF generation
    variance. Do not assume a separate release tolerance without approval."*

So the tie is exact, and nothing in this module can soften it.  An invoice
that did not resolve, a line with no approved rate and a ticket that was
never supplied all stay visible as variance.  Section 2.4: *"do not fabricate
tickets, silently discard them, or make unexplained differences disappear."*
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

import pandas as pd

from . import schema as sch
from .ccd_match import CcdArchive, MatchDecision, match_invoices, of_invoices
from .config import ReconConfig, Subnominal
from .fx import RateBook
from .intake import utc_now
from .money import SCALE_AED, SCALE_SOURCE, from_scaled, rescale, sum_scaled
from .reasons import Finding, blocking, make
from .storage import ParquetStore

#: Branch labels, as written to ``document_line.source_type``.
SLP = "SLP"
CCD = "CCD"
IT_EXCHANGE = "IT_EXCHANGE"
MANUAL_INVOICE = "MANUAL_INVOICE"
SPREADSHEET = "SPREADSHEET"
BRANCHES = (SLP, CCD, IT_EXCHANGE, MANUAL_INVOICE, SPREADSHEET)

#: Section 5: Sale and Refund partition the offset pool; Others needs approval.
OTHERS = "Others"


class GenerationError(RuntimeError):
    """The run cannot be computed at all."""


@dataclass
class Contribution:
    """One branch's share of the generated total."""

    source_type: str
    lines: int
    generated_aed_scaled: int
    unvalued_lines: int = 0
    documents_missing: int = 0

    def as_row(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "lines": self.lines,
            "generated_aed": from_scaled(self.generated_aed_scaled, SCALE_AED),
            "unvalued_lines": self.unvalued_lines,
            "documents_missing": self.documents_missing,
        }


@dataclass
class TieOut:
    """The monthly control for one subnominal and period (section 2.5)."""

    subnominal_id: str
    period: str
    of_control_scaled: int
    generated_scaled: int
    of_rows: int
    generated_lines: int

    @property
    def variance_scaled(self) -> int:
        """Net OF ``Accounted Value`` minus the signed AED generated detail."""
        return self.of_control_scaled - self.generated_scaled

    @property
    def tied(self) -> bool:
        """Exactly zero. There is no release tolerance to apply."""
        return self.variance_scaled == 0

    def as_row(self) -> dict[str, Any]:
        return {
            "subnominal_id": self.subnominal_id,
            "period": self.period,
            "of_accounted_aed": from_scaled(self.of_control_scaled, SCALE_AED),
            "generated_aed": from_scaled(self.generated_scaled, SCALE_AED),
            "variance_aed": from_scaled(self.variance_scaled, SCALE_AED),
            "tied": self.tied,
            "of_rows": self.of_rows,
            "generated_lines": self.generated_lines,
        }


@dataclass
class GenerationResult:
    """A draft run: the document list, its tie-out and everything unresolved."""

    run_id: str
    subnominal_id: str
    period: str
    rule_version: str
    config_fingerprint: str
    lines: pd.DataFrame
    invoice_decisions: list[MatchDecision] = field(default_factory=list)
    contributions: list[Contribution] = field(default_factory=list)
    tie_out: TieOut | None = None
    findings: list[Finding] = field(default_factory=list)
    source_file_ids: list[str] = field(default_factory=list)
    computed_at: datetime | None = None

    @property
    def tied(self) -> bool:
        return self.tie_out is not None and self.tie_out.tied

    @property
    def blocking_findings(self) -> list[Finding]:
        return blocking(self.findings)

    @property
    def blocked_by(self) -> list[str]:
        """Why this run may not be released, in reason-code terms.

        A failed tie is named explicitly as ``OF_VARIANCE`` so the two reasons
        a run is held - an unexplained variance, and a blocking control - are
        never confused with each other.
        """
        codes: list[str] = []
        if not self.tied:
            codes.append("OF_VARIANCE")
        for f in self.blocking_findings:
            if f.code not in codes:
                codes.append(f.code)
        return codes

    @property
    def releasable(self) -> bool:
        """Exact tie and no blocking control. There is no tolerance to apply."""
        return not self.blocked_by

    @property
    def state(self) -> str:
        """Section 16: the run state this draft has reached.

        Section 14 stage 6 fails a run when *"a required control fails"*, which
        covers both an unexplained OF variance and a blocking finding. Read
        ``blocked_by`` to see which it was.
        """
        return "Ready to Release" if self.releasable else "Tie-out Failed"

    def contribution_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.as_row() for c in self.contributions])

    def findings_frame(self) -> pd.DataFrame:
        return pd.DataFrame([f.as_row() for f in self.findings])

    def summary(self) -> dict[str, Any]:
        tie = self.tie_out.as_row() if self.tie_out else {}
        return {
            "run_id": self.run_id,
            "subnominal_id": self.subnominal_id,
            "period": self.period,
            "state": self.state,
            "lines": len(self.lines),
            **tie,
            "blocked_by": self.blocked_by,
            "findings": len(self.findings),
        }


# ==========================================================================
# The engine
# ==========================================================================


class Generator:
    """Builds one subnominal-period draft from the staged Parquet sources."""

    def __init__(self, store: ParquetStore, cfg: ReconConfig) -> None:
        self.store = store
        self.cfg = cfg

    # ------------------------------------------------------------------

    def generate(
        self,
        subnominal_id: str,
        period: str,
        *,
        run_id: str | None = None,
        eligible_file_ids: Iterable[str] | None = None,
    ) -> GenerationResult:
        """Compute a draft for one subnominal and period."""
        subnominal = self._eligible_subnominal(subnominal_id)
        if subnominal.cutover_period and period < subnominal.cutover_period:
            # Section 2: the baseline starts at the cutover, and history before
            # it is represented by the signed-off opening items, not recomputed.
            # Generating an earlier month would produce a second, unreviewed
            # account of a period the baseline already settles.
            raise GenerationError(
                f"{subnominal.code}: {period} is before the cutover period "
                f"{subnominal.cutover_period}; history before the cutover is the "
                "signed-off opening baseline and is not regenerated"
            )
        run = run_id or f"RUN-{subnominal.code}-{period}-{uuid.uuid4().hex[:8]}"
        allowed = None if eligible_file_ids is None else set(eligible_file_ids)

        result = GenerationResult(
            run_id=run,
            subnominal_id=subnominal.code,
            period=period,
            rule_version=self.cfg.rule_version,
            config_fingerprint=self.cfg.fingerprint,
            lines=sch.empty_frame(sch.DOCUMENT_LINE),
            computed_at=utc_now(),
        )

        # -- stage 3: the OF control, summed before anything is joined -----
        of = self._of_postings(subnominal.code, period, allowed)
        of_control = sum_scaled(of["accounted_aed"]) if not of.empty else 0
        if of.empty and not self.cfg.release.allow_zero_activity_release:
            # Section 14 stage 3: "No OF rows is not proof of a zero month."
            result.findings.append(
                self._finding(
                    "FILE_REQUIRED",
                    "no OF postings were found for this subnominal and period; an "
                    "absent extract is not evidence of a zero-movement month",
                    subnominal.code,
                    period,
                    {"period": period},
                )
            )

        # -- stage 4: the source contributions ------------------------------
        rate_book = RateBook.load(self.store, self.cfg)
        frames: list[pd.DataFrame] = []

        slp_lines, slp_findings = self._slp_branch(subnominal, period, run, allowed)
        frames.append(slp_lines)
        result.findings.extend(slp_findings)

        it_lines, it_findings = self._it_branch(subnominal, period, run, allowed)
        frames.append(it_lines)
        result.findings.extend(it_findings)

        # The OF-derived branches run first and declare which OF rows they
        # explain. Section 4.5: *"Never count one source amount twice."*  An
        # OF row already explained as a Manual Invoice or Spreadsheet line is
        # not also offered to the CCD invoice ladder, or its amount would be
        # generated twice from one source row.
        of_lines, of_findings, claimed = self._of_derived_branches(
            subnominal, period, run, of
        )
        frames.append(of_lines)
        result.findings.extend(of_findings)

        unclaimed = (
            of.loc[~of["of_line_id"].isin(claimed)].reset_index(drop=True)
            if not of.empty
            else of
        )
        ccd_lines, decisions, ccd_findings = self._ccd_branch(
            subnominal, period, run, unclaimed, rate_book, allowed
        )
        frames.append(ccd_lines)
        result.invoice_decisions = decisions
        result.findings.extend(ccd_findings)

        lines = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
            not f.empty for f in frames
        ) else sch.empty_frame(sch.DOCUMENT_LINE)
        result.lines = lines

        # -- stage 6: the independent control -------------------------------
        generated = sum_scaled(lines["generated_aed"]) if not lines.empty else 0
        result.tie_out = TieOut(
            subnominal_id=subnominal.code,
            period=period,
            of_control_scaled=of_control,
            generated_scaled=generated,
            of_rows=len(of),
            generated_lines=len(lines),
        )
        result.contributions = self._contributions(lines)
        if not result.tie_out.tied:
            result.findings.append(
                self._finding(
                    "OF_VARIANCE",
                    f"net OF Accounted Value {from_scaled(of_control, SCALE_AED)} does "
                    f"not equal the generated detail {from_scaled(generated, SCALE_AED)}; "
                    f"the unexplained variance is "
                    f"{from_scaled(result.tie_out.variance_scaled, SCALE_AED)} AED",
                    subnominal.code,
                    period,
                    {
                        "of_accounted_aed": str(from_scaled(of_control, SCALE_AED)),
                        "generated_aed": str(from_scaled(generated, SCALE_AED)),
                    },
                    exposure=result.tie_out.variance_scaled,
                )
            )

        # Every input the run read, not only the files the generated lines came
        # from.  The OF extract defines the control the month is tied against,
        # and a month explained entirely by SLP would otherwise not list it: the
        # release's idempotency key is built from this set, so a corrected OF
        # file would key identically to the one it corrects and the re-release
        # would be mistaken for a repeat of the first.
        read_from = {str(v) for v in lines["source_file_id"]} if not lines.empty else set()
        if not of.empty:
            read_from |= {str(v) for v in of["source_file_id"]}
        result.source_file_ids = sorted(read_from)
        return result

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist(self, result: GenerationResult, *, actor: str) -> None:
        """Write a draft run and its evidence to Parquet, atomically.

        Section 14 stage 8: *"Roll back or publish nothing on failure."*  The
        four tables move together inside one snapshot, so a half-written run
        cannot be read as a whole one.
        """
        tables = ("processing_run", "document_line", "invoice_match", "finding")
        with self.store.transaction(tables):
            self.store.write(
                "processing_run",
                sch.rows_to_frame([self._run_row(result, actor)], sch.PROCESSING_RUN),
            )
            if not result.lines.empty:
                self.store.write(
                    "document_line", result.lines, mode="replace_partitions"
                )
            decisions = [
                d.as_row(
                    run_id=result.run_id,
                    subnominal=result.subnominal_id,
                    period=result.period,
                    rule_version=result.rule_version,
                )
                for d in result.invoice_decisions
            ]
            if decisions:
                frame = sch.rows_to_frame(decisions, sch.INVOICE_MATCH)
                frame["ingested_at"] = utc_now()
                self.store.write("invoice_match", frame, mode="replace_partitions")
            if result.findings:
                self.store.write("finding", self._finding_rows(result))

    def _run_row(self, result: GenerationResult, actor: str) -> dict[str, Any]:
        tie = result.tie_out
        subnominal = self.cfg.subnominal(result.subnominal_id)
        return {
            "run_id": result.run_id,
            "nominal": self.cfg.nominal,
            "subnominal_id": result.subnominal_id,
            "period": result.period,
            "status": "ReadyToRelease" if result.releasable else "TieOutFailed",
            "manifest_id": manifest_id(result.source_file_ids),
            "rule_profile": subnominal.rule_profile,
            "rule_version": result.rule_version,
            "rounding_mode": self.cfg.rounding_mode,
            "of_net_aed": tie.of_control_scaled if tie else None,
            "generated_aed": tie.generated_scaled if tie else None,
            "generation_variance_aed": tie.variance_scaled if tie else None,
            "document_line_count": len(result.lines),
            "blocking_finding_count": len(result.blocking_findings),
            "warning_finding_count": len(result.findings) - len(result.blocking_findings),
            "tie_out_passed": result.releasable,
            "supersedes_run_id": None,
            "created_by": actor,
            "created_at": result.computed_at or utc_now(),
            "completed_at": utc_now(),
            "duration_seconds": None,
            "notes": "|".join(result.blocked_by) or None,
        }

    @staticmethod
    def _finding_rows(result: GenerationResult) -> pd.DataFrame:
        stamp = utc_now()
        rows = []
        for index, finding in enumerate(result.findings):
            row = finding.as_row()
            rows.append(
                {
                    "finding_id": f"{result.run_id}:f{index:04d}",
                    "run_id": result.run_id,
                    "reason_code": row["reason_code"],
                    "severity": row["severity"],
                    "message": row["message"],
                    "subnominal": row["subnominal"] or result.subnominal_id,
                    "period": row["period"] or result.period,
                    "target": row["target"],
                    "source_file_id": row["source_file_id"],
                    "source_row": row["source_row"],
                    "business_key": row["business_key"],
                    "exposure_aed": row["exposure_aed"],
                    "next_action": row["next_action"],
                    "detail": row["detail"],
                    "created_at": stamp,
                }
            )
        return sch.rows_to_frame(rows, sch.DOCUMENT_LINE)

    # ------------------------------------------------------------------
    # Eligibility
    # ------------------------------------------------------------------

    def _eligible_subnominal(self, code: str) -> Subnominal:
        resolved = self.cfg.resolve_subnominal(code)
        if resolved is None:
            raise GenerationError(f"{code!r} is not a configured subnominal of this nominal")
        subnominal = self.cfg.subnominal(resolved)
        if not subnominal.is_exception:
            # Rule CRD-01: only the Exception workflow is defined.
            raise GenerationError(
                f"{subnominal.code} is a {subnominal.type} subnominal; only the "
                "Exception workflow is specified, so it is never routed through "
                "the Exception engine"
            )
        if not subnominal.active:
            raise GenerationError(
                f"{subnominal.code} is inactive and read-only; no run may be computed"
            )
        return subnominal

    # ------------------------------------------------------------------
    # Readers
    # ------------------------------------------------------------------

    def _read(
        self,
        table: str,
        filters: list[tuple[str, str, Any]],
        allowed: set[str] | None,
    ) -> pd.DataFrame:
        frame = self.store.read(table, filters=filters, scaled=True)
        if allowed is not None and not frame.empty and "source_file_id" in frame.columns:
            frame = frame.loc[frame["source_file_id"].isin(allowed)].reset_index(drop=True)
        return frame

    def _of_postings(
        self, subnominal: str, period: str, allowed: set[str] | None
    ) -> pd.DataFrame:
        return self._read(
            "of_posting",
            [("subnominal_id", "==", subnominal), ("period", "==", period)],
            allowed,
        )

    # ------------------------------------------------------------------
    # Branch: SLP
    # ------------------------------------------------------------------

    def _slp_branch(
        self, subnominal: Subnominal, period: str, run: str, allowed: set[str] | None
    ) -> tuple[pd.DataFrame, list[Finding]]:
        frame = self._read(
            "slp_line",
            [("coverage_month", "==", period)],
            allowed,
        )
        if not frame.empty:
            frame = frame.loc[frame["subnominal_id"] == subnominal.code].reset_index(drop=True)
        if frame.empty:
            return sch.empty_frame(sch.DOCUMENT_LINE), []

        findings: list[Finding] = []
        rows: list[dict[str, Any]] = []
        for record in frame.to_dict("records"):
            document = _text(record.get("document"))
            codes: list[str] = []
            if document is None:
                # Section 13: an invalid or blank middle segment gets a reason,
                # not a made-up ticket. The money stays; the ticket does not.
                codes.append("DOCUMENT_MISSING")
            rows.append(
                self._line(
                    run,
                    subnominal,
                    period,
                    SLP,
                    source_line_id=record["slp_line_id"],
                    source_file_id=record["source_file_id"],
                    source_row=record["source_row"],
                    carrier=record.get("carrier"),
                    document=document,
                    document_origin="Other Reference middle segment",
                    raw_class=_text(record.get("sale_refund_raw")) or OTHERS,
                    entered_amount=record.get("charged_amount"),
                    entered_currency=record.get("transaction_currency"),
                    generated_aed=record.get("default_amount"),
                    rc=record.get("rc"),
                    cost_centre=record.get("cost_centre"),
                    reason_codes=codes,
                )
            )
        findings.extend(
            self._document_findings(rows, subnominal.code, period, SLP)
        )
        return sch.rows_to_frame(rows, sch.DOCUMENT_LINE), findings

    # ------------------------------------------------------------------
    # Branch: IT exchange
    # ------------------------------------------------------------------

    def _it_branch(
        self, subnominal: Subnominal, period: str, run: str, allowed: set[str] | None
    ) -> tuple[pd.DataFrame, list[Finding]]:
        frame = self._read("it_exchange_line", [("coverage_month", "==", period)], allowed)
        if not frame.empty:
            frame = frame.loc[frame["subnominal_id"] == subnominal.code].reset_index(drop=True)
        if frame.empty:
            return sch.empty_frame(sch.DOCUMENT_LINE), []

        rows = [
            self._line(
                run,
                subnominal,
                period,
                IT_EXCHANGE,
                source_line_id=record["it_line_id"],
                source_file_id=record["source_file_id"],
                source_row=record["source_row"],
                carrier=record.get("carrier"),
                document=record.get("document"),
                document_origin="DOCNUM",
                raw_class=_text(record.get("sale_refund_raw")) or OTHERS,
                # The legacy append adds EXCAMT alongside Amount in Default
                # Currency, so it is carried as AED. Its currency basis is not
                # stated in the extract and is recorded as an assumption.
                generated_aed=rescale(record.get("exchange_signed"), SCALE_SOURCE, SCALE_AED,
                                      rounding=self.cfg.rounding_mode),
                entered_amount=record.get("exchange_raw"),
                entered_currency=self.cfg.base_currency,
            )
            for record in frame.to_dict("records")
        ]
        return sch.rows_to_frame(rows, sch.DOCUMENT_LINE), self._document_findings(
            rows, subnominal.code, period, IT_EXCHANGE
        )

    # ------------------------------------------------------------------
    # Branch: CCD
    # ------------------------------------------------------------------

    def _ccd_branch(
        self,
        subnominal: Subnominal,
        period: str,
        run: str,
        of: pd.DataFrame,
        rate_book: RateBook,
        allowed: set[str] | None,
    ) -> tuple[pd.DataFrame, list[MatchDecision], list[Finding]]:
        invoices = of_invoices(of, self.cfg) if not of.empty else []
        if not invoices:
            return sch.empty_frame(sch.DOCUMENT_LINE), [], []

        archive = CcdArchive(
            self.store.read("ccd_line", scaled=True),
            self.cfg,
            eligible_file_ids=allowed,
        )
        decisions = match_invoices(
            invoices,
            archive,
            self.cfg,
            run_id=run,
            anchor_month=self._anchor_month(period, invoices),
            subnominal=subnominal.code,
            period=period,
        )

        findings: list[Finding] = []
        rows: list[dict[str, Any]] = []
        by_line = {
            str(r["ccd_line_id"]): r
            for r in self.store.read("ccd_line", scaled=True).to_dict("records")
        }

        for decision in decisions:
            findings.extend(decision.findings)
            if not decision.resolved:
                # An unresolved invoice contributes nothing and stays visible
                # as variance. Section 2.4 forbids making it disappear.
                continue
            for line_id in decision.accepted_line_ids:
                record = by_line.get(line_id)
                if record is None:  # pragma: no cover - index is built from the same read
                    continue
                valuation = rate_book.value(
                    record.get("billed_signed"),
                    SCALE_SOURCE,
                    record.get("billing_currency"),
                    decision.invoice_month,
                    subject=line_id,
                    subnominal=subnominal.code,
                    period=period,
                )
                codes: list[str] = []
                if valuation.finding is not None:
                    findings.append(valuation.finding)
                    codes.append(valuation.finding.code)
                if _text(record.get("document")) is None:
                    codes.append("DOCUMENT_MISSING")
                rows.append(
                    self._line(
                        run,
                        subnominal,
                        period,
                        CCD,
                        source_line_id=line_id,
                        source_file_id=record["source_file_id"],
                        source_row=record["source_row"],
                        carrier=record.get("carrier"),
                        document=record.get("document"),
                        document_origin="Document Number",
                        raw_class=_text(record.get("sale_refund_raw")) or OTHERS,
                        billed_amount=record.get("billed_signed"),
                        billing_currency=record.get("billing_currency"),
                        charge_amount=record.get("charge_signed"),
                        charge_currency=record.get("charge_currency"),
                        generated_aed=valuation.aed_scaled,
                        fx_rate_applied=valuation.rate_scaled,
                        fx_rate_record_id=valuation.rate_record_id,
                        invoice_ref=decision.key.invoice_ref,
                        invoice_match_id=decision.invoice_match_id,
                        reason_codes=codes,
                    )
                )

        frame = sch.rows_to_frame(rows, sch.DOCUMENT_LINE)
        findings.extend(self._document_findings(rows, subnominal.code, period, CCD))
        return frame, decisions, findings

    def _anchor_month(self, period: str, invoices: Sequence[Any]) -> str:
        """Which month anchors the ladder (section 15)."""
        if self.cfg.ccd.search_anchor == "of_period":
            return period
        months = sorted({i.invoice_month for i in invoices if i.invoice_month})
        return months[0] if months else period

    # ------------------------------------------------------------------
    # Branches: OF-derived Manual Invoice and Spreadsheet
    # ------------------------------------------------------------------

    def _of_derived_branches(
        self, subnominal: Subnominal, period: str, run: str, of: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[Finding], list[str]]:
        """Build both OF-derived branches and report which OF rows they claim."""
        if of.empty:
            return sch.empty_frame(sch.DOCUMENT_LINE), [], []

        policy = self.cfg.of_derived
        seq = of["doc_seq_name"].map(_upper)
        batch = of["batch_source"].map(_upper)
        manual_excluded_seq = {s.upper() for s in policy.manual_seq_exclusions}
        manual_excluded_batch = {s.upper() for s in policy.manual_batch_exclusions}

        is_manual = ~seq.isin(manual_excluded_seq) & ~batch.isin(manual_excluded_batch)
        is_spreadsheet = batch == policy.spreadsheet_batch_source.upper()
        overlap = is_manual & is_spreadsheet

        findings: list[Finding] = []
        if overlap.any():
            overlapping = of.loc[overlap]
            exposure = sum_scaled(overlapping["accounted_aed"])
            findings.append(
                self._finding(
                    "MANUAL_SPREADSHEET_OVERLAP",
                    f"{int(overlap.sum())} OF row(s) satisfy both the Manual Invoice and "
                    f"Spreadsheet predicates; the amount is counted once, under "
                    f"{policy.overlap_owner}, and which branch should own it is not "
                    "documented",
                    subnominal.code,
                    period,
                    {
                        "rows": int(overlap.sum()),
                        "owner": policy.overlap_owner,
                        "of_lines": "|".join(str(v) for v in overlapping["of_line_id"][:20]),
                    },
                    exposure=exposure,
                )
            )
            if policy.overlap_action == "block":
                raise GenerationError(
                    f"{int(overlap.sum())} OF rows satisfy both OF-derived predicates and "
                    "of_derived.overlap_action is 'block'; document which branch owns "
                    "them before computing this run"
                )
            # Count once: the owning branch keeps them, the other gives them up.
            if policy.overlap_owner == "spreadsheet":
                is_manual = is_manual & ~overlap
            else:
                is_spreadsheet = is_spreadsheet & ~overlap

        rows: list[dict[str, Any]] = []
        for record in of.loc[is_manual].to_dict("records"):
            rows.append(
                self._line(
                    run,
                    subnominal,
                    period,
                    MANUAL_INVOICE,
                    source_line_id=record["of_line_id"],
                    source_file_id=record["source_file_id"],
                    source_row=record["source_row"],
                    # Section 3: the legacy Manual Invoice query supplies no
                    # ticket allocation. None is recorded, never inferred.
                    document=None,
                    document_origin=None,
                    raw_class=_text(record.get("category")) or MANUAL_INVOICE,
                    entered_amount=record.get("entered_amount"),
                    entered_currency=record.get("entered_currency"),
                    generated_aed=record.get("accounted_aed"),
                    rc=record.get("rc"),
                    cost_centre=record.get("cost_centre"),
                    of_line_id=record["of_line_id"],
                    of_journal_doc=record.get("journal_doc"),
                    invoice_ref=record.get("invoice_ref_normalised"),
                    reason_codes=["DOCUMENT_MISSING"],
                )
            )

        for record in of.loc[is_spreadsheet].to_dict("records"):
            rc = _text(record.get("rc")) if policy.spreadsheet_document_from_rc else None
            codes = [] if rc is not None else ["DOCUMENT_MISSING"]
            rows.append(
                self._line(
                    run,
                    subnominal,
                    period,
                    SPREADSHEET,
                    source_line_id=record["of_line_id"],
                    source_file_id=record["source_file_id"],
                    source_row=record["source_row"],
                    document=rc,
                    document_origin="Reconciliation Code (unvalidated as a ticket)",
                    raw_class=_text(record.get("batch_source")) or SPREADSHEET,
                    entered_amount=record.get("entered_amount"),
                    entered_currency=record.get("entered_currency"),
                    generated_aed=record.get("accounted_aed"),
                    rc=record.get("rc"),
                    cost_centre=record.get("cost_centre"),
                    of_line_id=record["of_line_id"],
                    of_journal_doc=record.get("journal_doc"),
                    invoice_ref=record.get("invoice_ref_normalised"),
                    reason_codes=codes,
                )
            )

        frame = sch.rows_to_frame(rows, sch.DOCUMENT_LINE)
        for branch in (MANUAL_INVOICE, SPREADSHEET):
            findings.extend(
                self._document_findings(
                    [r for r in rows if r["source_type"] == branch],
                    subnominal.code,
                    period,
                    branch,
                )
            )
        claimed = [str(r["of_line_id"]) for r in rows if r.get("of_line_id")]
        return frame, findings, claimed

    # ------------------------------------------------------------------
    # Line construction
    # ------------------------------------------------------------------

    def _line(
        self,
        run: str,
        subnominal: Subnominal,
        period: str,
        source_type: str,
        *,
        source_line_id: Any,
        source_file_id: Any,
        source_row: Any,
        raw_class: Any,
        generated_aed: int | None,
        reason_codes: list[str] | None = None,
        **rest: Any,
    ) -> dict[str, Any]:
        normalised = normalise_class(raw_class, generated_aed, source_type)
        line = {
            "line_id": f"{run}:{source_type}:{source_line_id}",
            "run_id": run,
            "nominal": self.cfg.nominal,
            "subnominal_id": subnominal.code,
            "period": period,
            "source_type": source_type,
            "carrier": None,
            "document": None,
            "document_origin": None,
            # Required by the schema: where a source carries no label at all,
            # the honest raw value is the same "Others" the class normalises to.
            "raw_class": _text(raw_class) or OTHERS,
            "normalised_class": normalised,
            "approval_required": (
                source_type in self.cfg.of_derived.approval_required_sources
                or normalised == OTHERS
            ),
            "entered_amount": None,
            "entered_currency": None,
            "charge_amount": None,
            "charge_currency": None,
            "billed_amount": None,
            "billing_currency": None,
            "generated_aed": generated_aed,
            "fx_rate_applied": None,
            "fx_rate_record_id": None,
            "rc": None,
            "cost_centre": None,
            "of_line_id": None,
            "of_journal_doc": None,
            "invoice_ref": None,
            "invoice_match_id": None,
            "reason_codes": "|".join(reason_codes) if reason_codes else None,
            "source_line_id": str(source_line_id),
            "source_file_id": str(source_file_id),
            "source_row": int(source_row) if source_row is not None else 0,
            "rule_version": self.cfg.rule_version,
            "ingested_at": utc_now(),
        }
        line.update({k: v for k, v in rest.items() if k in line})
        for field_name in _TEXT_FIELDS:
            line[field_name] = _text(line[field_name])
        return line

    # ------------------------------------------------------------------
    # Findings and contributions
    # ------------------------------------------------------------------

    def _document_findings(
        self, rows: list[dict[str, Any]], subnominal: str, period: str, branch: str
    ) -> list[Finding]:
        missing = [r for r in rows if "DOCUMENT_MISSING" in (r.get("reason_codes") or "")]
        if not missing:
            return []
        exposure = sum_scaled(r.get("generated_aed") for r in missing)
        return [
            self._finding(
                "DOCUMENT_MISSING",
                f"{len(missing)} {branch} line(s) carry no ticket; the amount is kept "
                "and the ticket is left unsupplied rather than inferred",
                subnominal,
                period,
                {"branch": branch, "lines": len(missing)},
                exposure=exposure,
            )
        ]

    @staticmethod
    def _contributions(lines: pd.DataFrame) -> list[Contribution]:
        out: list[Contribution] = []
        if lines.empty:
            return out
        for source_type, rows in lines.groupby("source_type", sort=True):
            amounts = list(rows["generated_aed"])
            out.append(
                Contribution(
                    source_type=str(source_type),
                    lines=len(rows),
                    generated_aed_scaled=sum_scaled(amounts),
                    unvalued_lines=int(sum(1 for a in amounts if a is None or pd.isna(a))),
                    documents_missing=int(
                        rows["reason_codes"]
                        .fillna("")
                        .str.contains("DOCUMENT_MISSING")
                        .sum()
                    ),
                )
            )
        return out

    def _finding(
        self,
        code: str,
        message: str,
        subnominal: str,
        period: str,
        detail: dict[str, Any],
        *,
        exposure: int | None = None,
    ) -> Finding:
        return make(
            code,
            message,
            overrides=self.cfg.severity_overrides,
            subnominal=subnominal,
            period=period,
            exposure_aed_scaled=exposure,
            detail=detail,
        )


# ==========================================================================
# Manifest identity
# ==========================================================================


def manifest_id(source_file_ids: Iterable[str]) -> str:
    """A stable identity for the frozen input version set (section 14 stage 1).

    Two runs over the same accepted file versions get the same manifest id, so
    a repeat of the same command is recognisable as the same computation.
    """
    import hashlib

    joined = "|".join(sorted(str(v) for v in source_file_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# ==========================================================================
# Classification
# ==========================================================================

_SALE = {"sale", "s", "sales"}
_REFUND = {"refund", "r", "refunds", "credit", "credit note"}


def normalise_class(raw: Any, amount_scaled: int | None, source_type: str) -> str:
    """Sale, Refund or Others, keeping the raw label separate.

    Section 3: *"The legacy Append overloads ``Sale/Refund`` with source
    labels for some OF-derived items. Keep normalized class, source type and
    raw label as separate fields."*  So an OF-derived row labelled
    ``Spreadsheet`` is **Others**, not a Sale that happens to be negative.
    """
    if source_type in (MANUAL_INVOICE, SPREADSHEET):
        return OTHERS
    token = (_text(raw) or "").lower()
    if token in _SALE:
        return "Sale"
    if token in _REFUND:
        return "Refund"
    return OTHERS


#: The text columns of a generated line.  Every one is normalised on the way
#: out of :meth:`Generator._line`, so a null that arrived from Parquet as
#: ``NaN`` is stored as a null and not as the string ``"nan"``.
_TEXT_FIELDS = (
    "carrier",
    "document",
    "document_origin",
    "rc",
    "cost_centre",
    "of_line_id",
    "of_journal_doc",
    "invoice_ref",
    "invoice_match_id",
    "entered_currency",
    "charge_currency",
    "billing_currency",
    "fx_rate_record_id",
)


def _text(value: Any) -> str | None:
    """A stripped string, or None where there is no value.

    A null read back from Parquet arrives as ``NaN``, and ``NaN`` is truthy:
    ``if not document`` is False for a missing document, ``x or DEFAULT`` keeps
    the ``NaN``, and ``str(x)`` yields the literal ``"nan"``.  Every text field
    that reaches a decision or a stored row passes through here, so a blank
    source value stays blank instead of becoming a usable-looking ticket.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or None


def _upper(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().upper()
