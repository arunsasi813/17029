"""Reports (specification sections 2.5, 5, 14, 16 and 17).

Every figure here is formatted from an exact scaled integer at the point of
display.  Nothing is re-rounded on the way, and no subtotal is rounded to make
a total agree: section 14 forbids rounding each subtotal *"just to eliminate
variance."*

A missing amount shows as ``Not supplied``.  It is never shown as ``AED
0.00``, because a reader cannot tell those apart once they look the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from .config import ReconConfig
from .engine import CycleResult
from .generation import GenerationResult
from .money import SCALE_AED, format_amount, from_scaled
from .reasons import describe_register
from .release import RunningPosition
from .storage import ParquetStore

#: Written in the order a reviewer reads them (section 17).
SHEETS = (
    "tie_out",
    "contributions",
    "document_lines",
    "invoice_decisions",
    "findings",
    "proposals",
    "position",
    "open_pool",
    "exchange_impact",
    "manifest",
    "rejects",
    "reason_codes",
    "open_decisions",
)


@dataclass
class ReportSet:
    """The sheets of one report, and where they were written."""

    name: str
    sheets: dict[str, pd.DataFrame]
    paths: list[Path]

    def __getitem__(self, sheet: str) -> pd.DataFrame:
        return self.sheets[sheet]

    def summary(self) -> dict[str, int]:
        return {name: len(frame) for name, frame in self.sheets.items()}


def aed(value: Any) -> str:
    """An AED figure for display, or ``Not supplied`` when it is missing."""
    if value is None:
        return format_amount(None)
    if isinstance(value, int):
        return format_amount(from_scaled(value, SCALE_AED))
    try:
        if pd.isna(value):
            return format_amount(None)
    except (TypeError, ValueError):
        pass
    return format_amount(value)


def _amount_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(aed)
    return out


class Reporter:
    """Builds the review and control reports for a run."""

    def __init__(self, store: ParquetStore, cfg: ReconConfig) -> None:
        self.store = store
        self.cfg = cfg

    # ------------------------------------------------------------------

    def for_cycle(self, cycle: CycleResult) -> ReportSet:
        """Every sheet for one subnominal-period pass."""
        generation = cycle.generation
        sheets: dict[str, pd.DataFrame] = {
            "tie_out": self.tie_out(generation),
            "contributions": self.contributions(generation),
            "document_lines": self.document_lines(generation),
            "invoice_decisions": self.invoice_decisions(generation),
            "findings": self.findings(cycle),
            "proposals": self.proposals(cycle),
            "position": self.position(cycle.position),
            "open_pool": self.open_pool(cycle.subnominal_id),
            "exchange_impact": self.exchange_impact(cycle.subnominal_id),
            "manifest": self.manifest(),
            "rejects": self.rejects(),
            "reason_codes": pd.DataFrame(describe_register()),
            "open_decisions": pd.DataFrame(self.cfg.open_decisions()),
        }
        name = f"{cycle.subnominal_id}-{cycle.period}"
        return ReportSet(name=name, sheets=sheets, paths=[])

    # ------------------------------------------------------------------
    # Sheets
    # ------------------------------------------------------------------

    def tie_out(self, generation: GenerationResult | None) -> pd.DataFrame:
        """The monthly control, and what is holding the run.

        The variance is shown whether or not it is zero, and the release
        tolerance is printed beside it so a reader can see there is none.
        """
        if generation is None or generation.tie_out is None:
            return pd.DataFrame()
        tie = generation.tie_out
        return pd.DataFrame(
            [
                {
                    "subnominal": tie.subnominal_id,
                    "period": tie.period,
                    "net OF Accounted Value": aed(tie.of_control_scaled),
                    "generated detail (before offsetting)": aed(tie.generated_scaled),
                    "generation variance": aed(tie.variance_scaled),
                    "tied exactly": tie.tied,
                    "release tolerance": aed(
                        self.cfg.release.release_tolerance_aed_scaled
                    ),
                    "OF rows": tie.of_rows,
                    "generated lines": tie.generated_lines,
                    "run state": generation.state,
                    "blocked by": "|".join(generation.blocked_by) or "",
                    "rule version": generation.rule_version,
                    "config fingerprint": generation.config_fingerprint,
                }
            ]
        )

    def contributions(self, generation: GenerationResult | None) -> pd.DataFrame:
        """Each source's share, with a total that is the sum of the parts."""
        if generation is None or not generation.contributions:
            return pd.DataFrame()
        frame = generation.contribution_frame()
        total = {
            "source_type": "TOTAL",
            "lines": int(frame["lines"].sum()),
            "generated_aed": from_scaled(
                generation.tie_out.generated_scaled if generation.tie_out else 0,
                SCALE_AED,
            ),
            "unvalued_lines": int(frame["unvalued_lines"].sum()),
            "documents_missing": int(frame["documents_missing"].sum()),
        }
        frame = pd.concat([frame, pd.DataFrame([total])], ignore_index=True)
        return _amount_columns(frame, ["generated_aed"])

    def document_lines(self, generation: GenerationResult | None) -> pd.DataFrame:
        if generation is None or generation.lines.empty:
            return pd.DataFrame()
        columns = [
            "line_id", "source_type", "carrier", "document", "document_origin",
            "raw_class", "normalised_class", "approval_required", "entered_amount",
            "entered_currency", "billed_amount", "billing_currency", "generated_aed",
            "fx_rate_applied", "fx_rate_record_id", "rc", "invoice_ref",
            "invoice_match_id", "of_line_id", "of_journal_doc", "reason_codes",
            "source_file_id", "source_row",
        ]
        frame = generation.lines[[c for c in columns if c in generation.lines.columns]]
        return _amount_columns(frame.copy(), ["generated_aed"])

    def invoice_decisions(self, generation: GenerationResult | None) -> pd.DataFrame:
        if generation is None or not generation.invoice_decisions:
            return pd.DataFrame()
        rows = []
        for decision in generation.invoice_decisions:
            rows.append(
                {
                    "invoice_ref": decision.key.invoice_ref,
                    "currency": decision.key.currency,
                    "outcome": decision.outcome,
                    "strategy": decision.strategy,
                    "expected (entered)": decision.expected_scaled,
                    "matched (billed)": decision.matched_scaled,
                    "variance": decision.variance_scaled,
                    "stages searched": "|".join(decision.stages_searched),
                    "accepted months": "|".join(decision.accepted_months),
                    "accepted lines": len(decision.accepted_line_ids),
                    "alternatives kept": len(decision.alternative_line_ids),
                    "duplicates collapsed": len(decision.duplicate_line_ids),
                    "missing coverage": "|".join(decision.missing_coverage),
                    "reasons": "|".join(decision.reason_codes),
                    "of anchors": "|".join(decision.of_line_ids),
                }
            )
        return pd.DataFrame(rows)

    def findings(self, cycle: CycleResult) -> pd.DataFrame:
        """Every reason-coded condition, blocking ones first."""
        rows = [f.as_row() for f in cycle.findings]
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows)
        order = {"BLOCK": 0, "WARN": 1, "INFO": 2}
        frame["_order"] = frame["severity"].map(order).fillna(9)
        frame = frame.sort_values(["_order", "reason_code"]).drop(columns=["_order"])
        return _amount_columns(frame.reset_index(drop=True), ["exposure_aed"])

    def proposals(self, cycle: CycleResult) -> pd.DataFrame:
        if not cycle.proposals:
            return pd.DataFrame()
        rows = []
        for proposal in cycle.proposals:
            rows.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "document": proposal.document,
                    "class": proposal.normalised_class,
                    "route": proposal.route,
                    "lines": len(proposal.candidates),
                    "group sum": aed(proposal.group_sum_scaled),
                    "residual": aed(proposal.residual_scaled),
                    "offset level applied": aed(proposal.threshold_scaled),
                    "sources": "|".join(proposal.source_types),
                    "reasons": "|".join(proposal.reason_codes),
                    "blocked reason": proposal.blocked_reason,
                    "line_ids": "|".join(proposal.line_ids),
                }
            )
        return pd.DataFrame(rows)

    def position(self, position: RunningPosition | None) -> pd.DataFrame:
        """The running balance and the closing check, side by side.

        The computed roll-forward variance is shown, labelled as what it is:
        an internal consistency check, not evidence of agreement with OF.
        """
        if position is None:
            return pd.DataFrame()
        summary = position.summary()
        return pd.DataFrame(
            [
                {
                    "subnominal": summary["subnominal_id"],
                    "period": summary["period"],
                    "agreed opening": aed(summary["opening_aed"]),
                    "released net OF movement": aed(summary["released_movement_aed"]),
                    "expected position": aed(summary["expected_position_aed"]),
                    "open pool balance": aed(summary["open_pool_aed"]),
                    "of which open Exchange Impact carry": aed(
                        summary["of_which_open_carry_aed"]
                    ),
                    "independent OF closing control": (
                        aed(summary["closing_control_aed"])
                        if summary["closing_control_present"]
                        else "No control record"
                    ),
                    "closing variance": (
                        aed(summary["closing_variance_aed"])
                        if summary["closing_variance_aed"] is not None
                        else "Not calculable without a control"
                    ),
                    "roll-forward check (not OF evidence)": aed(
                        summary["rollforward_variance_aed"]
                    ),
                    "released periods": "|".join(summary["released_periods"]),
                }
            ]
        )

    def open_pool(self, subnominal_id: str) -> pd.DataFrame:
        frame = self.store.read(
            "exception_line",
            filters=[("subnominal_id", "==", subnominal_id), ("status", "==", "OPEN")],
        )
        if frame.empty:
            return frame
        columns = [
            "exception_line_id", "origin", "origin_period", "source_type", "carrier",
            "document", "raw_class", "normalised_class", "approval_required",
            "signed_aed", "rc", "billing_currency", "invoice_ref", "impact_carry",
            "reason_codes", "opened_at",
        ]
        frame = frame[[c for c in columns if c in frame.columns]].copy()
        frame = frame.sort_values(["origin_period", "document"], na_position="last")
        return _amount_columns(frame.reset_index(drop=True), ["signed_aed"])

    def exchange_impact(self, subnominal_id: str) -> pd.DataFrame:
        """Daily signed impact by actual offset date, with its groups beneath."""
        contributions = self.store.read(
            "exchange_impact_contribution",
            filters=[("subnominal_id", "==", subnominal_id)],
        )
        if contributions.empty:
            return contributions
        frame = contributions[
            [
                "offset_date", "reco_id", "origin", "contribution_aed",
                "carry_line_id", "timezone",
            ]
        ].copy()
        frame = frame.sort_values(["offset_date", "reco_id"]).reset_index(drop=True)
        daily = (
            contributions.groupby("offset_date", sort=True)["contribution_aed"]
            .sum()
            .to_dict()
        )
        frame["daily net for the date"] = frame["offset_date"].map(daily)
        return _amount_columns(frame, ["contribution_aed", "daily net for the date"])

    def manifest(self) -> pd.DataFrame:
        frame = self.store.read("source_file")
        if frame.empty:
            return frame
        columns = [
            "source_file_id", "source_type", "generation", "logical_key", "version",
            "state", "coverage_month", "declared_coverage_start",
            "observed_coverage_start", "observed_coverage_end", "declared_row_count",
            "observed_row_count", "accepted_row_count", "rejected_row_count",
            "reject_record_count", "excluded_row_count",
            "sha256", "original_filename", "supersedes_file_id", "rejection_reason",
            "uploaded_by", "uploaded_at",
        ]
        frame = frame[[c for c in columns if c in frame.columns]]
        return frame.sort_values(["source_type", "logical_key", "version"]).reset_index(
            drop=True
        )

    def rejects(self) -> pd.DataFrame:
        frame = self.store.read("reject_row")
        if frame.empty:
            return frame
        columns = [
            "source_type", "source_file_id", "source_row", "reason_code", "field",
            "raw_value", "message",
        ]
        return frame[[c for c in columns if c in frame.columns]].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def write(
        self,
        reports: ReportSet,
        *,
        output_dir: str | Path | None = None,
        sheets: Sequence[str] | None = None,
    ) -> ReportSet:
        """Write the report set to disk as configured."""
        target = Path(output_dir or self.cfg.reporting.output_dir)
        target.mkdir(parents=True, exist_ok=True)
        wanted = [s for s in (sheets or SHEETS) if s in reports.sheets]
        paths: list[Path] = []

        if self.cfg.reporting.write_csv:
            folder = target / reports.name
            folder.mkdir(parents=True, exist_ok=True)
            for sheet in wanted:
                frame = reports.sheets[sheet]
                path = folder / f"{sheet}.csv"
                frame.to_csv(path, index=False)
                paths.append(path)

        if self.cfg.reporting.write_excel:
            path = target / f"{reports.name}.xlsx"
            try:
                with pd.ExcelWriter(path, engine="openpyxl") as writer:
                    for sheet in wanted:
                        frame = reports.sheets[sheet]
                        if frame.empty:
                            frame = pd.DataFrame({"note": ["No rows"]})
                        frame.head(self.cfg.reporting.top_rows).to_excel(
                            writer, sheet_name=sheet[:31], index=False
                        )
                paths.append(path)
            except ImportError:  # pragma: no cover - openpyxl is an extra
                pass

        reports.paths = paths
        return reports
