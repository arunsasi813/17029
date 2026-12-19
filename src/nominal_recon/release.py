"""Release, the running balance and roll-forward (sections 2.3, 2.5-2.7, 14 and 16).

Releasing a month is the one irreversible step in the cycle, so this module
is written as a sequence of gates, every one of which can refuse:

* **Sequential periods** (2.3).  If M692 is released through July, August
  must be released before September.  A failed August stops September for
  M692 and for nobody else.  *"A failed or draft run does not advance the
  release watermark."*
* **An exact tie** (2.5).  There is no release tolerance to apply, and the
  AED 0.01 offset level is not one.
* **One active release per subnominal and period** (2.6), with version
  history kept for corrected runs, and a repeat release that is idempotent -
  the same command returns the existing result rather than releasing twice.
* **Active status and authority** rechecked at publish time (14 stage 8), not
  only when the draft was computed.

The running balance (2.7) is *"opening balance plus released net OF
movements"*.  The closing control is compared against it but never derived
from it: *"Do not use a computed roll-forward as the only evidence that it
agrees to OF."*  A subnominal and period with no control record is reported
as having none, which is not the same as a control reporting zero.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import pandas as pd

from . import schema as sch
from .config import ReconConfig, Subnominal
from .generation import GenerationResult
from .intake import utc_now
from .money import SCALE_AED, from_scaled, sum_scaled
from .parsers.base import shift_month
from .reasons import Finding, blocking, make
from .storage import ParquetStore

ACTIVE = True


class ReleaseError(RuntimeError):
    """A release was refused."""


class NotAuthorisedError(ReleaseError):
    """The actor may not release this subnominal and period."""


@dataclass
class ReleaseResult:
    """What a release did, or what it found already done."""

    release_id: str
    run_id: str
    subnominal_id: str
    period: str
    release_version: int
    idempotency_key: str
    of_net_scaled: int
    generated_scaled: int
    variance_scaled: int
    lines_admitted: int
    released_by: str
    released_at: datetime
    repeated: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "run_id": self.run_id,
            "subnominal_id": self.subnominal_id,
            "period": self.period,
            "version": self.release_version,
            "of_net_aed": from_scaled(self.of_net_scaled, SCALE_AED),
            "generated_aed": from_scaled(self.generated_scaled, SCALE_AED),
            "variance_aed": from_scaled(self.variance_scaled, SCALE_AED),
            "lines_admitted": self.lines_admitted,
            "repeated": self.repeated,
        }


@dataclass
class RunningPosition:
    """The running balance and its comparison with the closing control (2.7)."""

    subnominal_id: str
    period: str
    opening_scaled: int
    released_movement_scaled: int
    open_pool_scaled: int
    open_carry_scaled: int
    closing_control_scaled: int | None
    control_present: bool
    released_periods: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def expected_scaled(self) -> int:
        """Agreed opening AED plus cumulative released net OF movement."""
        return self.opening_scaled + self.released_movement_scaled

    @property
    def closing_variance_scaled(self) -> int | None:
        """Independent OF closing balance minus the signed open pool balance.

        ``None`` where no control record exists.  A control that reports zero
        gives a real number; silence does not.
        """
        if not self.control_present or self.closing_control_scaled is None:
            return None
        return self.closing_control_scaled - self.open_pool_scaled

    @property
    def rollforward_variance_scaled(self) -> int:
        """Expected position minus the open pool, both computed here.

        This is an internal consistency check only.  Section 2.7 forbids using
        it as evidence that the pool agrees to OF.
        """
        return self.expected_scaled - self.open_pool_scaled

    def summary(self) -> dict[str, Any]:
        return {
            "subnominal_id": self.subnominal_id,
            "period": self.period,
            "opening_aed": from_scaled(self.opening_scaled, SCALE_AED),
            "released_movement_aed": from_scaled(self.released_movement_scaled, SCALE_AED),
            "expected_position_aed": from_scaled(self.expected_scaled, SCALE_AED),
            "open_pool_aed": from_scaled(self.open_pool_scaled, SCALE_AED),
            "of_which_open_carry_aed": from_scaled(self.open_carry_scaled, SCALE_AED),
            "closing_control_aed": (
                from_scaled(self.closing_control_scaled, SCALE_AED)
                if self.control_present
                else None
            ),
            "closing_control_present": self.control_present,
            "closing_variance_aed": (
                from_scaled(self.closing_variance_scaled, SCALE_AED)
                if self.closing_variance_scaled is not None
                else None
            ),
            "rollforward_variance_aed": from_scaled(
                self.rollforward_variance_scaled, SCALE_AED
            ),
            "released_periods": self.released_periods,
        }


class ReleaseManager:
    """Releases tied runs and reports the running position."""

    def __init__(self, store: ParquetStore, cfg: ReconConfig) -> None:
        self.store = store
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Watermark and sequence
    # ------------------------------------------------------------------

    def releases(self, subnominal_id: str, *, active_only: bool = True) -> pd.DataFrame:
        frame = self.store.read(
            "period_release", filters=[("subnominal_id", "==", subnominal_id)], scaled=True
        )
        if frame.empty:
            return frame
        if active_only:
            frame = frame.loc[frame["is_active"]]
        return frame.sort_values(["period", "release_version"]).reset_index(drop=True)

    def watermark(self, subnominal_id: str) -> str | None:
        """The latest period released without a gap behind it.

        A later period released out of order does not advance the watermark,
        because section 2.3 requires the sequence to be unbroken.
        """
        frame = self.releases(subnominal_id)
        if frame.empty:
            return None
        periods = sorted({str(p) for p in frame["period"]})
        watermark = periods[0]
        for period in periods[1:]:
            if period != shift_month(watermark, 1):
                break
            watermark = period
        return watermark

    def period_gap(self, subnominal_id: str, period: str) -> Finding | None:
        """Whether an earlier period still has to be released first."""
        frame = self.releases(subnominal_id)
        released = set() if frame.empty else {str(p) for p in frame["period"]}
        if period in released:
            return None
        previous = shift_month(period, -1)
        subnominal = self.cfg.subnominal(subnominal_id)
        cutover = subnominal.cutover_period
        if cutover is not None and period <= cutover:
            return None
        if cutover is not None and previous <= cutover:
            # The month immediately after cutover has the opening baseline
            # behind it rather than a released period.
            return None
        if previous in released:
            return None
        return make(
            "PERIOD_GAP",
            f"{previous} has not been released for {subnominal_id}, so {period} cannot "
            "be released yet; a failed or draft run does not advance the watermark",
            overrides=self.cfg.severity_overrides,
            subnominal=subnominal_id,
            period=period,
            detail={"awaiting": previous, "watermark": self.watermark(subnominal_id)},
        )

    # ------------------------------------------------------------------
    # Releasing
    # ------------------------------------------------------------------

    def _baseline_gap(self, subnominal: Subnominal, period: str) -> Finding | None:
        """Whether the cutover baseline still has to be admitted.

        An *accepted* opening file with no rows is a signed-off baseline of
        nothing, which is a different thing from no baseline at all - the
        distinction this module holds everywhere else between missing and zero.
        So the gate asks whether the file was accepted, not whether rows exist,
        and then whether any rows it did carry have reached the pool.
        """
        cutover = subnominal.cutover_period
        if not cutover or period < cutover:
            return None

        accepted = self.store.read(
            "source_file", filters=[("source_type", "==", "OPENING")]
        )
        if not accepted.empty:
            accepted = accepted.loc[
                (accepted["state"] == "Accepted")
                & (accepted["generation"] == "Official")
            ]
        if accepted.empty:
            return self._finding(
                "FILE_REQUIRED",
                f"{subnominal.code} has a cutover period of {cutover} but no opening "
                "baseline has been accepted; a baseline of nothing must be supplied "
                "and signed off explicitly, because an absent baseline is not a "
                "baseline of zero",
                subnominal.code,
                period,
                {"cutover_period": cutover},
            )

        items = self.store.read(
            "opening_item",
            columns=["opening_item_id"],
            filters=[("subnominal_id", "==", subnominal.code)],
        )
        if items.empty:
            return None

        pool = self.store.read(
            "exception_line",
            columns=["exception_line_id"],
            filters=[("subnominal_id", "==", subnominal.code)],
        )
        admitted = set(pool["exception_line_id"]) if not pool.empty else set()
        waiting = [
            str(v) for v in items["opening_item_id"] if f"OPEN:{v}" not in admitted
        ]
        if not waiting:
            return None
        return self._finding(
            "FILE_REQUIRED",
            f"{len(waiting)} signed-off opening item(s) for {subnominal.code} have not "
            f"been admitted to the pool, and {period} is at or after the cutover "
            f"{cutover}; releasing first would leave the month with no opening balance "
            "beneath it",
            subnominal.code,
            period,
            {"cutover_period": cutover, "waiting": len(waiting)},
        )

    def preflight(
        self, result: GenerationResult, *, actor: str, authorised: bool
    ) -> list[Finding]:
        """Every gate, checked again at publish time (section 14 stage 8)."""
        findings: list[Finding] = []
        subnominal = self._recheck_subnominal(result.subnominal_id)

        if not authorised:
            findings.append(
                self._finding(
                    "NOT_AUTHORISED",
                    f"{actor} is not an authorised releaser for {subnominal.code}",
                    subnominal.code,
                    result.period,
                    {"actor": actor},
                )
            )

        gap = self.period_gap(subnominal.code, result.period)
        if gap is not None:
            findings.append(gap)

        # The draft's own blocking controls are rechecked, not trusted.
        findings.extend(result.blocking_findings)
        if not result.tied:
            findings.append(
                self._finding(
                    "OF_VARIANCE",
                    "the run does not tie to net OF Accounted Value; the AED 0.01 "
                    "offset level is not a release tolerance",
                    subnominal.code,
                    result.period,
                    {
                        "variance_aed": str(
                            from_scaled(result.tie_out.variance_scaled, SCALE_AED)
                            if result.tie_out
                            else None
                        )
                    },
                    exposure=result.tie_out.variance_scaled if result.tie_out else None,
                )
            )

        if result.lines.empty and not self.cfg.release.allow_zero_activity_release:
            findings.append(
                self._finding(
                    "FILE_REQUIRED",
                    "the run generated no detail; a zero-movement month needs approved "
                    "policy evidence before it can be released",
                    subnominal.code,
                    result.period,
                    {"lines": 0},
                )
            )

        # Section 2.1: the baseline is struck at the cutover, so a period at or
        # after it has no meaningful running position until the signed-off
        # opening items are in the pool.  This was previously reported only by
        # running_position - after the release had already happened - which is
        # too late to stop anything: the month would sit in the pool with no
        # opening balance beneath it and the roll-forward would read as if the
        # subnominal had started from nothing.
        baseline = self._baseline_gap(subnominal, result.period)
        if baseline is not None:
            findings.append(baseline)

        if self.cfg.release.require_closing_control:
            control, present = self._closing_control(subnominal.code, result.period)
            if not present:
                findings.append(
                    self._finding(
                        "CLOSING_VARIANCE",
                        "no independent OF closing control has been supplied for this "
                        "period, and one is required by policy; an absent control is "
                        "not a control reporting zero",
                        subnominal.code,
                        result.period,
                        {"control_present": False},
                    )
                )

        unresolved = self._unresolved_documents(result)
        if unresolved and self.cfg.release.unresolved_documents == "block":
            findings.append(
                self._finding(
                    "DOCUMENT_MISSING",
                    f"{unresolved} generated line(s) carry no ticket and policy blocks "
                    "release on unresolved ticket detail",
                    subnominal.code,
                    result.period,
                    {"lines": unresolved},
                )
            )
        return findings

    def release(
        self,
        result: GenerationResult,
        *,
        actor: str,
        authorised: bool = False,
        note: str | None = None,
        moment: datetime | None = None,
    ) -> ReleaseResult:
        """Release a tied run, or return the existing release unchanged.

        Section 2.6: *"A repeat release must be idempotent."*  The key is the
        subnominal, period and frozen input manifest, so re-running the same
        command over the same accepted file versions returns what was already
        committed instead of releasing a second time.
        """
        subnominal = self._recheck_subnominal(result.subnominal_id)
        key = idempotency_key(subnominal.code, result.period, result.source_file_ids)

        existing = self._by_key(subnominal.code, key)
        if existing is not None:
            return existing

        refusals = self.preflight(result, actor=actor, authorised=authorised)
        blocked = blocking(refusals)
        if blocked:
            codes = ", ".join(sorted({f.code for f in blocked}))
            if any(f.code == "NOT_AUTHORISED" for f in blocked):
                raise NotAuthorisedError(
                    f"{actor} may not release {subnominal.code} {result.period}"
                )
            raise ReleaseError(
                f"{subnominal.code} {result.period} cannot be released: {codes}"
            )

        stamp = moment or utc_now()
        prior = self.releases(subnominal.code, active_only=False)
        version = 1
        superseded: list[str] = []
        if not prior.empty:
            same_period = prior.loc[prior["period"] == result.period]
            if not same_period.empty:
                version = int(pd.to_numeric(same_period["release_version"]).max()) + 1
                superseded = [
                    str(v)
                    for v in same_period.loc[same_period["is_active"], "release_id"]
                ]
                if not self.cfg.release.corrections_enabled:
                    raise ReleaseError(
                        f"{subnominal.code} {result.period} already has an active "
                        "release and corrections are disabled; a corrected release "
                        "needs an approved, audited workflow"
                    )

        release_id = f"REL-{subnominal.code}-{result.period}-v{version}"
        tie = result.tie_out
        lines = self._pool_rows(result, release_id, stamp)

        tables = ("period_release", "exception_line", "processing_run", "audit_event")
        with self.store.transaction(tables):
            if superseded:
                self.store.update_rows(
                    "period_release",
                    partition={"subnominal_id": subnominal.code},
                    key_column="release_id",
                    updates={
                        rid: {"is_active": False, "superseded_by": release_id}
                        for rid in superseded
                    },
                )
            self.store.write(
                "period_release",
                pd.DataFrame(
                    [
                        {
                            "release_id": release_id,
                            "run_id": result.run_id,
                            "subnominal_id": subnominal.code,
                            "period": result.period,
                            "release_version": version,
                            "is_active": ACTIVE,
                            "idempotency_key": key,
                            "of_net_aed": tie.of_control_scaled if tie else 0,
                            "generated_aed": tie.generated_scaled if tie else 0,
                            "generation_variance_aed": tie.variance_scaled if tie else 0,
                            "document_line_count": len(result.lines),
                            "released_by": actor,
                            "released_at": stamp,
                            "superseded_by": None,
                            "notes": note,
                        }
                    ]
                ),
            )
            if lines:
                self.store.write(
                    "exception_line", sch.rows_to_frame(lines, sch.EXCEPTION_LINE)
                )
            self._audit(
                actor,
                "RELEASE",
                "period_release",
                release_id,
                subnominal.code,
                result.period,
                stamp,
            )

        return ReleaseResult(
            release_id=release_id,
            run_id=result.run_id,
            subnominal_id=subnominal.code,
            period=result.period,
            release_version=version,
            idempotency_key=key,
            of_net_scaled=tie.of_control_scaled if tie else 0,
            generated_scaled=tie.generated_scaled if tie else 0,
            variance_scaled=tie.variance_scaled if tie else 0,
            lines_admitted=len(lines),
            released_by=actor,
            released_at=stamp,
        )

    # ------------------------------------------------------------------
    # The Exception Pool
    # ------------------------------------------------------------------

    def _pool_rows(
        self, result: GenerationResult, release_id: str, stamp: datetime
    ) -> list[dict[str, Any]]:
        """Admit the released document lines to the Exception Pool."""
        if result.lines.empty:
            return []
        rows: list[dict[str, Any]] = []
        for record in result.lines.to_dict("records"):
            rows.append(
                {
                    "exception_line_id": f"{release_id}:{record['line_id']}",
                    "origin": "RELEASE",
                    "release_id": release_id,
                    "opening_item_id": None,
                    "line_id": record["line_id"],
                    "nominal": record["nominal"],
                    "subnominal_id": record["subnominal_id"],
                    # Section 14: the origin period never moves. A January
                    # exception worked in March is still a January exception.
                    "origin_period": record["period"],
                    "source_type": record["source_type"],
                    "carrier": record.get("carrier"),
                    "document": record.get("document"),
                    "raw_class": record["raw_class"],
                    "normalised_class": record["normalised_class"],
                    "approval_required": bool(record["approval_required"]),
                    "signed_aed": record.get("generated_aed"),
                    "billed_amount": record.get("billed_amount"),
                    "billing_currency": record.get("billing_currency"),
                    "entered_amount": record.get("entered_amount"),
                    "entered_currency": record.get("entered_currency"),
                    "rc": record.get("rc"),
                    "invoice_ref": record.get("invoice_ref"),
                    "status": "OPEN",
                    "row_version": 1,
                    "reco_id": None,
                    "impact_carry": False,
                    "reason_codes": record.get("reason_codes"),
                    "opened_at": stamp,
                    "updated_at": stamp,
                }
            )
        return rows

    def admit_opening(
        self, subnominal_id: str, *, actor: str, authorised: bool = False
    ) -> int:
        """Admit the signed-off opening items to the pool (section 2.1).

        Idempotent, and authorised like any other financial write.  The cutover
        admission is a one-off that two operators, or a retried job, can easily
        run twice; appending it again would double the opening balance, and the
        roll-forward would then tie happily against the wrong baseline.  An
        item already in the pool is skipped, and the count returned is of items
        newly admitted.
        """
        if not authorised:
            raise NotAuthorisedError(
                f"{actor} may not admit the opening baseline for {subnominal_id}; "
                "admitting it is a financial write and needs release authority"
            )
        items = self.store.read(
            "opening_item", filters=[("subnominal_id", "==", subnominal_id)], scaled=True
        )
        if items.empty:
            return 0

        existing = self.store.read(
            "exception_line",
            columns=["exception_line_id"],
            filters=[("subnominal_id", "==", subnominal_id)],
        )
        already = set(existing["exception_line_id"]) if not existing.empty else set()
        items = items.loc[
            ~items["opening_item_id"].map(lambda v: f"OPEN:{v}").isin(already)
        ]
        if items.empty:
            return 0

        stamp = utc_now()
        rows = [
            {
                "exception_line_id": f"OPEN:{record['opening_item_id']}",
                "origin": "OPENING",
                "release_id": None,
                "opening_item_id": record["opening_item_id"],
                "line_id": None,
                "nominal": self.cfg.nominal,
                "subnominal_id": record["subnominal_id"],
                "origin_period": record["origin_period"],
                "source_type": record.get("source_type") or "OPENING",
                "carrier": record.get("carrier"),
                "document": record.get("document"),
                "raw_class": record["normalised_class"],
                "normalised_class": record["normalised_class"],
                "approval_required": record["normalised_class"] == "Others",
                "signed_aed": record["outstanding_aed"],
                "billed_amount": None,
                "billing_currency": record.get("currency"),
                "entered_amount": None,
                "entered_currency": record.get("currency"),
                "rc": record.get("rc"),
                "invoice_ref": record.get("of_reference"),
                "status": "OPEN",
                "row_version": 1,
                "reco_id": None,
                "impact_carry": False,
                "reason_codes": None,
                "opened_at": stamp,
                "updated_at": stamp,
            }
            for record in items.to_dict("records")
        ]
        with self.store.transaction(("exception_line", "audit_event")):
            self.store.write(
                "exception_line", sch.rows_to_frame(rows, sch.EXCEPTION_LINE)
            )
            self._audit(
                actor, "ADMIT_OPENING", "opening_item", subnominal_id,
                subnominal_id, None, stamp,
            )
        return len(rows)

    # ------------------------------------------------------------------
    # The running position (section 2.7)
    # ------------------------------------------------------------------

    def running_position(self, subnominal_id: str, period: str) -> RunningPosition:
        """Opening plus released movement, against the pool and the control."""
        subnominal = self.cfg.subnominal(subnominal_id)

        opening = self.store.read(
            "opening_item", filters=[("subnominal_id", "==", subnominal_id)], scaled=True
        )
        opening_total = sum_scaled(opening["outstanding_aed"]) if not opening.empty else 0

        releases = self.releases(subnominal_id)
        released = (
            releases.loc[releases["period"] <= period] if not releases.empty else releases
        )
        movement = sum_scaled(released["of_net_aed"]) if not released.empty else 0

        pool = self.store.read(
            "exception_line",
            filters=[("subnominal_id", "==", subnominal_id), ("status", "==", "OPEN")],
            scaled=True,
        )
        pool_total = sum_scaled(pool["signed_aed"]) if not pool.empty else 0
        carry_total = (
            sum_scaled(pool.loc[pool["impact_carry"], "signed_aed"])
            if not pool.empty
            else 0
        )

        control, present = self._closing_control(subnominal_id, period)
        position = RunningPosition(
            subnominal_id=subnominal_id,
            period=period,
            opening_scaled=opening_total,
            released_movement_scaled=movement,
            open_pool_scaled=pool_total,
            open_carry_scaled=carry_total,
            closing_control_scaled=control,
            control_present=present,
            released_periods=sorted({str(p) for p in released["period"]})
            if not released.empty
            else [],
        )

        if not present:
            position.findings.append(
                self._finding(
                    "CLOSING_VARIANCE",
                    "no independent OF closing control exists for this subnominal and "
                    "period, so the pool balance has nothing to be verified against; a "
                    "computed roll-forward is not that evidence",
                    subnominal_id,
                    period,
                    {"control_present": False},
                )
            )
        elif position.closing_variance_scaled != 0:
            position.findings.append(
                self._finding(
                    "CLOSING_VARIANCE",
                    f"the independent OF closing control "
                    f"{from_scaled(control, SCALE_AED)} differs from the open pool "
                    f"balance {from_scaled(pool_total, SCALE_AED)} by "
                    f"{from_scaled(position.closing_variance_scaled, SCALE_AED)}; the "
                    "monthly movement may still have tied",
                    subnominal_id,
                    period,
                    {
                        "closing_control_aed": str(from_scaled(control, SCALE_AED)),
                        "open_pool_aed": str(from_scaled(pool_total, SCALE_AED)),
                    },
                    exposure=position.closing_variance_scaled,
                )
            )

        if opening.empty and subnominal.cutover_period:
            position.findings.append(
                self._finding(
                    "FILE_REQUIRED",
                    f"no opening items are imported for {subnominal_id} although a "
                    f"cutover period of {subnominal.cutover_period} is configured",
                    subnominal_id,
                    period,
                    {"cutover_period": subnominal.cutover_period},
                )
            )
        return position

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _recheck_subnominal(self, code: str) -> Subnominal:
        resolved = self.cfg.resolve_subnominal(code)
        if resolved is None:
            raise ReleaseError(f"{code!r} is not a configured subnominal")
        subnominal = self.cfg.subnominal(resolved)
        if not subnominal.is_exception:
            raise ReleaseError(
                f"{subnominal.code} is a {subnominal.type} subnominal and has no "
                "defined release workflow"
            )
        if not subnominal.active:
            raise ReleaseError(f"{subnominal.code} is inactive and read-only")
        return subnominal

    def _closing_control(self, subnominal_id: str, period: str) -> tuple[int | None, bool]:
        frame = self.store.read(
            "closing_control",
            filters=[("subnominal_id", "==", subnominal_id)],
            scaled=True,
        )
        if frame.empty:
            return None, False
        hit = frame.loc[frame["period"] == period]
        if hit.empty:
            return None, False
        value = hit.iloc[0]["closing_aed"]
        if value is None or pd.isna(value):
            return None, False
        return int(value), True

    def _by_key(self, subnominal_id: str, key: str) -> ReleaseResult | None:
        frame = self.releases(subnominal_id, active_only=False)
        if frame.empty:
            return None
        hit = frame.loc[frame["idempotency_key"] == key]
        if hit.empty:
            return None
        row = hit.sort_values("release_version").iloc[-1]
        return ReleaseResult(
            release_id=str(row["release_id"]),
            run_id=str(row["run_id"]),
            subnominal_id=subnominal_id,
            period=str(row["period"]),
            release_version=int(row["release_version"]),
            idempotency_key=key,
            of_net_scaled=int(row["of_net_aed"]),
            generated_scaled=int(row["generated_aed"]),
            variance_scaled=int(row["generation_variance_aed"]),
            lines_admitted=int(row["document_line_count"]),
            released_by=str(row["released_by"]),
            released_at=row["released_at"],
            repeated=True,
        )

    @staticmethod
    def _unresolved_documents(result: GenerationResult) -> int:
        if result.lines.empty:
            return 0
        codes = result.lines["reason_codes"].fillna("")
        return int(codes.str.contains("DOCUMENT_MISSING").sum())

    def _audit(
        self,
        actor: str,
        action: str,
        target_type: str,
        target_id: str,
        subnominal_id: str | None,
        period: str | None,
        stamp: datetime,
        *,
        result: str = "OK",
        reason_code: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.store.write(
            "audit_event",
            pd.DataFrame(
                [
                    {
                        "event_id": uuid.uuid4().hex,
                        "event_date": stamp.date().isoformat(),
                        "actor": actor,
                        "action": action,
                        "target_type": target_type,
                        "target_id": target_id,
                        "subnominal_id": subnominal_id,
                        "period": period,
                        "result": result,
                        "reason_code": reason_code,
                        "correlation_id": None,
                        # Section 19: log ids, never raw financial evidence.
                        "detail": detail,
                        "occurred_at": stamp,
                    }
                ]
            ),
        )

    def _finding(
        self,
        code: str,
        message: str,
        subnominal: str,
        period: str | None,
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


def idempotency_key(subnominal_id: str, period: str, source_file_ids: Iterable[str]) -> str:
    """Subnominal, period and the frozen input version set."""
    joined = "|".join([subnominal_id, period, *sorted(str(v) for v in source_file_ids)])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]
