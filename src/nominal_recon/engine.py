"""The monthly cycle, in one place (specification sections 2 and 14).

This is the orchestrator: it owns no accounting rule of its own.  Every
refusal it reports comes from the module that owns that rule - intake,
generation, offsets, release or tagging - so there is exactly one place where
each control lives.

The stages run in the order section 14 sets out, and a stage that fails stops
the ones after it rather than letting a later stage paper over it:

    1 Freeze -> 2 Validate and stage -> 3 Establish OF control
    -> 4 Build source contributions -> 5 Check coverage and duplicates
    -> 6 Independent control -> 7 Prepare offsets -> 8 Publish -> 9 Operate
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from .config import ReconConfig, load_config
from .generation import GenerationResult, Generator
from .intake import Intake, Registration
from .offsets import OffsetEngine, Proposal
from .reasons import Finding, blocking, make
from .release import ReleaseManager, ReleaseResult, RunningPosition
from .storage import ParquetStore
from .tagging import TagRunResult, Tagger


@dataclass
class CycleResult:
    """One subnominal-period pass through the cycle."""

    subnominal_id: str
    period: str
    generation: GenerationResult | None = None
    proposals: list[Proposal] = field(default_factory=list)
    release: ReleaseResult | None = None
    position: RunningPosition | None = None
    findings: list[Finding] = field(default_factory=list)
    stopped_at: str | None = None

    @property
    def blocking_findings(self) -> list[Finding]:
        return blocking(self.findings)

    def summary(self) -> dict[str, Any]:
        return {
            "subnominal_id": self.subnominal_id,
            "period": self.period,
            "stopped_at": self.stopped_at,
            "generation": self.generation.summary() if self.generation else None,
            "proposals": [p.summary() for p in self.proposals],
            "release": self.release.summary() if self.release else None,
            "position": self.position.summary() if self.position else None,
            "blocking": sorted({f.code for f in self.blocking_findings}),
        }


class Engine:
    """The whole module behind one object."""

    def __init__(self, cfg: ReconConfig, *, actor: str) -> None:
        cfg.require_valid()
        self.cfg = cfg
        self.actor = actor
        self.store = ParquetStore.from_config(cfg.storage)
        self.intake = Intake(self.store, cfg, actor=actor)
        self.generator = Generator(self.store, cfg)
        self.offsets = OffsetEngine(self.store, cfg)
        self.releases = ReleaseManager(self.store, cfg)
        self.tagger = Tagger(self.store, cfg)

    @classmethod
    def open(cls, config_path: str | Path | None = None, *, actor: str) -> "Engine":
        return cls(load_config(config_path), actor=actor)

    # ------------------------------------------------------------------
    # Stage 1 and 2: freeze, validate and stage
    # ------------------------------------------------------------------

    def register_configured_sources(
        self,
        *,
        coverage_start: date | None = None,
        target_subnominal: str | None = None,
        on_conflict: str = "hold",
    ) -> list[Registration]:
        """Register every configured slot that has a path."""
        out: list[Registration] = []
        for slot in self.cfg.sources:
            if not slot.path:
                continue
            out.append(
                self.intake.register(
                    slot.path,
                    source_type=slot.source_type,
                    generation=slot.generation,
                    declared_coverage_start=coverage_start,
                    target_subnominal=target_subnominal,
                    sheet=slot.sheet,
                    on_conflict=on_conflict,
                    **slot.read_options,
                )
            )
        return out

    def eligible_file_ids(self, *, coverage_month: str | None = None) -> list[str]:
        """Accepted official versions, the only inputs generation may consume.

        Reference inputs that are not month-scoped (FX rates, the closing
        control, the opening pool) are included whatever the coverage filter,
        because they do not carry a monthly coverage of their own.
        """
        manifest = self.intake.manifest()
        if manifest.empty:
            return []
        accepted = manifest.loc[
            (manifest["state"] == "Accepted") & (manifest["generation"] == "Official")
        ]
        if coverage_month is not None:
            month = accepted["coverage_month"]
            accepted = accepted.loc[month.isna() | (month == coverage_month)]
        return sorted(str(v) for v in accepted["source_file_id"])

    # ------------------------------------------------------------------
    # The cycle
    # ------------------------------------------------------------------

    def run_cycle(
        self,
        subnominal_id: str,
        period: str,
        *,
        release: bool = False,
        authorised: bool = False,
        note: str | None = None,
        restrict_inputs: bool = True,
        moment: datetime | None = None,
    ) -> CycleResult:
        """Compute, propose, optionally release, and report the position."""
        result = CycleResult(subnominal_id=subnominal_id, period=period)

        # -- required inputs ------------------------------------------------
        missing = self.intake.required_missing(period)
        result.findings.extend(missing)
        if blocking(missing):
            result.stopped_at = "2 Validate and stage"
            return result

        # -- stages 3 to 6 ----------------------------------------------------
        eligible = self.eligible_file_ids(coverage_month=period) if restrict_inputs else None
        generation = self.generator.generate(
            subnominal_id, period, eligible_file_ids=eligible
        )
        self.generator.persist(generation, actor=self.actor)
        result.generation = generation
        result.findings.extend(generation.findings)

        if not generation.releasable:
            # Section 14 stage 6: no Offset or Exception Pool movements from a
            # draft that failed a control.
            result.stopped_at = "6 Independent control"
            result.position = self.releases.running_position(subnominal_id, period)
            return result

        # -- stage 8: publish --------------------------------------------------
        if release:
            result.release = self.releases.release(
                generation,
                actor=self.actor,
                authorised=authorised,
                note=note,
                moment=moment,
            )
        else:
            result.stopped_at = "8 Publish (not requested)"

        # -- stage 7 and 9: proposals over the pool ----------------------------
        if result.release is not None:
            new_lines = [
                f"{result.release.release_id}:{line_id}"
                for line_id in generation.lines["line_id"]
            ]
            result.proposals = self.offsets.propose(
                subnominal_id, run_id=generation.run_id, new_line_ids=new_lines
            )
            self.offsets.record(result.proposals)

        result.position = self.releases.running_position(subnominal_id, period)
        result.findings.extend(result.position.findings)
        return result

    def run_sequence(
        self,
        subnominal_id: str,
        periods: Sequence[str],
        *,
        release: bool = False,
        authorised: bool = False,
    ) -> list[CycleResult]:
        """Queue several periods in order.

        Section 2.3: *"A bulk request may queue August, September and October
        in order, but a failed August stops subsequent releases for M692, not
        for unrelated subnominals."*
        """
        out: list[CycleResult] = []
        for period in periods:
            outcome = self.run_cycle(
                subnominal_id, period, release=release, authorised=authorised
            )
            out.append(outcome)
            if release and outcome.release is None:
                break
        return out

    def run_all(
        self,
        period: str,
        *,
        release: bool = False,
        authorised: bool = False,
    ) -> dict[str, CycleResult]:
        """Every processable subnominal for a period, independently.

        One subnominal failing does not stop another: section 2.3 scopes a
        failure to the subnominal it happened in.
        """
        out: dict[str, CycleResult] = {}
        for subnominal in self.cfg.processable_subnominals:
            try:
                out[subnominal.code] = self.run_cycle(
                    subnominal.code, period, release=release, authorised=authorised
                )
            except Exception as exc:  # noqa: BLE001 - reported, never swallowed
                # The failure is a finding like any other, so it reaches the
                # findings report rather than living only in a free-text field
                # a reader of that report would never see.
                failed = CycleResult(subnominal_id=subnominal.code, period=period)
                failed.stopped_at = f"failed: {type(exc).__name__}: {exc}"
                failed.findings.append(
                    make(
                        "RUN_FAILED",
                        f"{subnominal.code} {period} stopped on "
                        f"{type(exc).__name__}: {exc}",
                        overrides=self.cfg.severity_overrides,
                        subnominal=subnominal.code,
                        period=period,
                        detail={"error_type": type(exc).__name__},
                    )
                )
                out[subnominal.code] = failed
        return out

    # ------------------------------------------------------------------
    # Stage 9: operate
    # ------------------------------------------------------------------

    def tag(
        self, lookup_month: str, *, subnominals: Sequence[str] | None = None
    ) -> TagRunResult:
        return self.tagger.run(lookup_month, actor=self.actor, subnominals=subnominals)

    def position(self, subnominal_id: str, period: str) -> RunningPosition:
        return self.releases.running_position(subnominal_id, period)

    def open_pool(self, subnominal_id: str) -> pd.DataFrame:
        return self.store.read(
            "exception_line",
            filters=[("subnominal_id", "==", subnominal_id), ("status", "==", "OPEN")],
        )

    def status(self) -> dict[str, Any]:
        """A whole-module state summary, for the Administration view."""
        return {
            "nominal": self.cfg.nominal,
            "policy_version": self.cfg.policy_version,
            "rule_version": self.cfg.rule_version,
            "subnominals": [
                {
                    "code": s.code,
                    "type": s.type,
                    "active": s.active,
                    "processable": s.processable,
                    "watermark": self.releases.watermark(s.code) if s.processable else None,
                }
                for s in self.cfg.subnominals
            ],
            "tables": self.store.table_info().to_dict("records"),
            "open_decisions": self.cfg.open_decisions(),
        }
