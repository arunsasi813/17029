"""File intake (specification sections 13, 16 and 19).

Registration is deliberately separate from parsing, and acceptance is
separate from both.  Section 13 is explicit about why:

* *"distinguish an identical upload from a new version for the same period"* -
  byte-identical content is a duplicate and must not create a second set of
  financial rows;
* *"Different content for the same coverage may be a correction, replacement,
  or additional business batch; never decide from the filename alone"* - so a
  new version for a coverage that already has an accepted one is **held**,
  not promoted.  Somebody has to say which of the three it is;
* *"Keep missing distinct from zero and do not guess locale, period, or
  account."*

A file therefore moves Uploaded -> Validating -> Accepted / Rejected, and an
earlier version becomes Superseded only when an actor says so (section 16).
Rows reach the canonical tables only from an Accepted version.
"""

from __future__ import annotations

import re
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from . import schema as sch
from .config import ReconConfig
from .parsers import ParseResult, parser_for
from .parsers.base import sha256_file
from .reasons import Finding, make
from .storage import ParquetStore

#: Section 16 source-version states.
STATES = ("Uploaded", "Validating", "Accepted", "Rejected", "Superseded")

ConflictAction = Literal["hold", "supersede", "additional_batch"]

#: Section 19: uploads are guarded against unsupported formats, oversized
#: input and unsafe archives.  Extensions are an allow-list, not a filter.
ALLOWED_SUFFIXES = {
    "OF": {".txt", ".tsv", ".csv", ".dat"},
    "SLP3209": {".txt", ".csv", ".dat", ".psv"},
    "CCD4009": {".csv", ".txt", ".dat", ".psv"},
    "IT_EXCHANGE": {".xlsx", ".xlsm"},
    "FX_RATE": {".xlsx", ".xlsm"},
    "RECEIVABLES": {".xlsx", ".xlsm"},
    "OPENING": {".xlsx", ".xlsm", ".csv"},
    "CLOSING": {".xlsx", ".xlsm", ".csv"},
}

MAX_UPLOAD_BYTES = 512 * 1024 * 1024

#: An .xlsx is a zip. A workbook that carries a macro part is refused rather
#: than opened: section 19 names macros among the upload risks.
MACRO_PARTS = ("vbaproject.bin", "vbaproject.bin".upper())

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class IntakeError(RuntimeError):
    """Registration could not proceed at all."""


@dataclass
class Registration:
    """The outcome of registering one file."""

    source_file_id: str
    source_type: str
    logical_key: str
    generation: str
    version: int
    state: str
    sha256: str
    original_filename: str
    object_path: str | None = None
    coverage_month: str | None = None
    observed_row_count: int = 0
    accepted_row_count: int = 0
    rejected_row_count: int = 0
    reject_record_count: int = 0
    excluded_row_count: int = 0
    supersedes_file_id: str | None = None
    duplicate_of: str | None = None
    held_against: str | None = None
    rejection_reason: str | None = None
    findings: list[Finding] = field(default_factory=list)
    result: ParseResult | None = None

    @property
    def accepted(self) -> bool:
        return self.state == "Accepted"

    @property
    def staged(self) -> bool:
        """True where this version's rows reached the canonical tables."""
        return self.accepted and self.accepted_row_count > 0

    def summary(self) -> dict[str, Any]:
        return {
            "source_file_id": self.source_file_id,
            "source_type": self.source_type,
            "logical_key": self.logical_key,
            "version": self.version,
            "state": self.state,
            "coverage_month": self.coverage_month,
            "observed": self.observed_row_count,
            "accepted": self.accepted_row_count,
            "rejected": self.rejected_row_count,
            "reject_reasons": self.reject_record_count,
            "excluded": self.excluded_row_count,
            "duplicate_of": self.duplicate_of,
            "held_against": self.held_against,
            "reasons": sorted({f.code for f in self.findings}),
        }


#: Which canonical table each source type stages into.
TARGET_TABLE = {
    "OF": "of_posting",
    "SLP3209": "slp_line",
    "CCD4009": "ccd_line",
    "IT_EXCHANGE": "it_exchange_line",
    "FX_RATE": "fx_rate",
    "RECEIVABLES": "receivables_line",
    "OPENING": "opening_item",
    "CLOSING": "closing_control",
}

#: Side frames a parser may return, and the table each goes to.
SIDE_TABLE = {"receivables_ticket": "receivables_ticket"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


class Intake:
    """Registers input files and stages their parsed rows."""

    def __init__(
        self,
        store: ParquetStore,
        cfg: ReconConfig,
        *,
        actor: str,
        max_bytes: int = MAX_UPLOAD_BYTES,
    ) -> None:
        self.store = store
        self.cfg = cfg
        self.actor = actor
        self.max_bytes = int(max_bytes)
        self.raw_root = Path(cfg.storage.raw_root)

    def _finding(self, code: str, message: str, **kwargs: Any) -> Finding:
        """A finding whose severity honours this deployment's overrides."""
        return make(code, message, overrides=self.cfg.severity_overrides, **kwargs)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        path: str | Path,
        *,
        source_type: str,
        generation: str = "Official",
        logical_key: str | None = None,
        declared_coverage_start: date | None = None,
        declared_coverage_end: date | None = None,
        declared_row_count: int | None = None,
        target_subnominal: str | None = None,
        on_conflict: ConflictAction = "hold",
        preserve: bool = True,
        parse: bool = True,
        **parser_kwargs: Any,
    ) -> Registration:
        """Register one file and, unless held or rejected, stage its rows."""
        if source_type not in TARGET_TABLE:
            raise IntakeError(f"unknown source type {source_type!r}")
        if generation not in ("Official", "Interim"):
            raise IntakeError("generation must be Official or Interim")
        if on_conflict not in ("hold", "supersede", "additional_batch"):
            raise IntakeError(f"unknown conflict action {on_conflict!r}")

        source = Path(path)
        original_filename = source.name
        digest = self._guard(source, source_type)

        key = logical_key or self._logical_key(
            source_type, generation, declared_coverage_start, target_subnominal
        )
        manifest = self._manifest(source_type)
        file_id = f"{source_type}-{uuid.uuid4().hex[:12]}"

        registration = Registration(
            source_file_id=file_id,
            source_type=source_type,
            logical_key=key,
            generation=generation,
            version=self._next_version(manifest, key),
            state="Uploaded",
            sha256=digest,
            original_filename=original_filename,
        )

        # ---- identical content ------------------------------------------
        # Section 15: "A file hash flags byte-identical reuploads."
        same = manifest.loc[
            (manifest["sha256"] == digest) & (manifest["state"] != "Rejected")
        ]
        if not same.empty:
            prior = same.iloc[0]
            registration.duplicate_of = str(prior["source_file_id"])
            registration.state = "Rejected"
            registration.rejection_reason = "DUPLICATE_FILE"
            registration.findings.append(
                self._finding(
                    "DUPLICATE_FILE",
                    "byte-identical content is already registered for this source; "
                    "it must not create a second set of financial rows",
                    source_file_id=file_id,
                    detail={
                        "already_registered_as": str(prior["source_file_id"]),
                        "logical_key": str(prior["logical_key"]),
                        "version": int(prior["version"]),
                    },
                )
            )
            self._record(registration, declared_coverage_start, declared_coverage_end,
                         declared_row_count, target_subnominal)
            return registration

        if not parse:
            self._record(registration, declared_coverage_start, declared_coverage_end,
                         declared_row_count, target_subnominal)
            return registration

        # ---- parse -------------------------------------------------------
        registration.state = "Validating"
        slot_sheet = parser_kwargs.pop("sheet", None)
        # The declared coverage is a fallback only. Section 13: a file's own
        # content decides the month it is filed under; a declaration is no
        # better evidence than a filename.
        parser_kwargs.setdefault(
            "coverage_month",
            declared_coverage_start.strftime("%Y-%m") if declared_coverage_start else None,
        )
        result = parser_for(source_type)(
            source,
            cfg=self.cfg,
            source_file_id=file_id,
            generation=generation,
            sheet=slot_sheet,
            **parser_kwargs,
        )
        registration.result = result
        registration.coverage_month = result.coverage_month
        registration.observed_row_count = result.observed_row_count
        registration.accepted_row_count = result.accepted_row_count
        registration.rejected_row_count = result.rejected_row_count
        registration.reject_record_count = result.reject_record_count
        registration.excluded_row_count = result.excluded_row_count

        registration.findings.extend(
            self._coverage_findings(
                registration,
                result,
                declared_coverage_start,
                declared_coverage_end,
                declared_row_count,
            )
        )

        # ---- different content for a settled coverage ----------------------
        clash = self._clashing_version(manifest, key, registration.coverage_month)
        if clash is not None and on_conflict == "hold":
            registration.state = "Uploaded"
            registration.held_against = clash
            registration.findings.append(
                self._finding(
                    "VERSION_CONFLICT",
                    "an accepted version already stands for this coverage and the "
                    "content differs; the new file is held until an actor says "
                    "whether it corrects, replaces or adds to it",
                    source_file_id=file_id,
                    detail={
                        "accepted_version": clash,
                        "logical_key": key,
                        "decide": "correction | replacement | additional_batch",
                    },
                )
            )
            self._record(registration, declared_coverage_start, declared_coverage_end,
                         declared_row_count, target_subnominal)
            return registration
        if clash is not None and on_conflict == "supersede":
            registration.supersedes_file_id = clash

        # ---- accept and stage ---------------------------------------------
        registration.state = "Accepted"
        self._record(registration, declared_coverage_start, declared_coverage_end,
                     declared_row_count, target_subnominal)
        if preserve:
            registration.object_path = self._preserve(source, source_type, digest)
            self._restate(registration, object_path=registration.object_path)
        self._stage(registration, result)
        if registration.supersedes_file_id:
            self.supersede(registration.supersedes_file_id, by=registration.source_file_id)
        return registration

    # ------------------------------------------------------------------
    # Safety controls (section 19)
    # ------------------------------------------------------------------

    def _guard(self, source: Path, source_type: str) -> str:
        if not source.is_file():
            raise IntakeError(f"{source.name}: not a readable file")
        size = source.stat().st_size
        if size == 0:
            raise IntakeError(f"{source.name}: file is empty")
        if size > self.max_bytes:
            raise IntakeError(
                f"{source.name}: {size} bytes exceeds the configured upload limit "
                f"of {self.max_bytes}"
            )
        suffix = source.suffix.lower()
        allowed = ALLOWED_SUFFIXES[source_type]
        if suffix not in allowed:
            raise IntakeError(
                f"{source.name}: {suffix or 'no extension'} is not an approved "
                f"format for {source_type} ({sorted(allowed)})"
            )
        if suffix in (".xlsx", ".xlsm"):
            self._guard_workbook(source)
        return sha256_file(source)

    @staticmethod
    def _guard_workbook(source: Path) -> None:
        """Refuse a workbook that is unreadable, zip-unsafe or macro-bearing."""
        try:
            with zipfile.ZipFile(source) as archive:
                names = archive.namelist()
                for name in names:
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise IntakeError(
                            f"{source.name}: workbook contains an unsafe member path"
                        )
                if any(Path(n).name.lower() == "vbaproject.bin" for n in names):
                    raise IntakeError(
                        f"{source.name}: workbook carries a macro project; supply a "
                        "macro-free extract"
                    )
        except zipfile.BadZipFile as exc:
            raise IntakeError(f"{source.name}: not a readable workbook") from exc

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    def _manifest(self, source_type: str | None = None) -> pd.DataFrame:
        filters = [("source_type", "==", source_type)] if source_type else None
        frame = self.store.read("source_file", filters=filters)
        if frame.empty:
            return sch.empty_frame(sch.SOURCE_FILE)
        return frame

    @staticmethod
    def _next_version(manifest: pd.DataFrame, logical_key: str) -> int:
        if manifest.empty:
            return 1
        same = manifest.loc[manifest["logical_key"] == logical_key]
        if same.empty:
            return 1
        return int(pd.to_numeric(same["version"]).max()) + 1

    @staticmethod
    def _clashing_version(
        manifest: pd.DataFrame, logical_key: str, coverage_month: str | None
    ) -> str | None:
        """An Accepted version already standing for this coverage, if any."""
        if manifest.empty:
            return None
        live = manifest.loc[
            (manifest["logical_key"] == logical_key) & (manifest["state"] == "Accepted")
        ]
        if live.empty:
            return None
        if coverage_month is not None and "coverage_month" in live.columns:
            narrowed = live.loc[live["coverage_month"] == coverage_month]
            if not narrowed.empty:
                live = narrowed
        return str(live.sort_values("version").iloc[-1]["source_file_id"])

    def _logical_key(
        self,
        source_type: str,
        generation: str,
        declared_start: date | None,
        target_subnominal: str | None,
    ) -> str:
        parts = [source_type, generation]
        if target_subnominal:
            parts.append(target_subnominal)
        parts.append(declared_start.strftime("%Y-%m") if declared_start else "undeclared")
        return "|".join(parts)

    # ------------------------------------------------------------------
    # Coverage comparison (section 13)
    # ------------------------------------------------------------------

    def _coverage_findings(
        self,
        registration: Registration,
        result: ParseResult,
        declared_start: date | None,
        declared_end: date | None,
        declared_rows: int | None,
    ) -> list[Finding]:
        findings: list[Finding] = []
        observed_start = result.observed_coverage_start
        observed_end = result.observed_coverage_end

        if declared_start and observed_start and observed_start < declared_start:
            findings.append(
                self._finding(
                    "COVERAGE_MISMATCH",
                    "the file holds dates earlier than the declared coverage start",
                    source_file_id=registration.source_file_id,
                    detail={
                        "declared_start": declared_start.isoformat(),
                        "observed_start": observed_start.isoformat(),
                    },
                )
            )
        if declared_end and observed_end and observed_end > declared_end:
            findings.append(
                self._finding(
                    "COVERAGE_MISMATCH",
                    "the file holds dates later than the declared coverage end",
                    source_file_id=registration.source_file_id,
                    detail={
                        "declared_end": declared_end.isoformat(),
                        "observed_end": observed_end.isoformat(),
                    },
                )
            )
        gl_month = result.metadata.get("coverage_gl_month")
        if gl_month:
            findings.append(
                self._finding(
                    "COVERAGE_MISMATCH",
                    "the month of the file's posting dates differs from the financial "
                    "period its rows state; the stated period is used, because "
                    "generation is validated on the posting period",
                    source_file_id=registration.source_file_id,
                    detail={
                        "stated_period": result.coverage_month,
                        "posting_date_month": gl_month,
                    },
                )
            )

        clash = result.metadata.get("coverage_declared_month")
        if clash:
            findings.append(
                self._finding(
                    "COVERAGE_MISMATCH",
                    "the declared coverage month differs from the month the file's "
                    "own content reports; the content is used",
                    source_file_id=registration.source_file_id,
                    detail={
                        "declared_month": clash,
                        "observed_month": result.coverage_month,
                    },
                )
            )

        declared = declared_rows if declared_rows is not None else result.declared_row_count
        if declared is not None and int(declared) != int(result.observed_row_count):
            findings.append(
                self._finding(
                    "COVERAGE_MISMATCH",
                    "the declared row count does not agree with the rows read",
                    source_file_id=registration.source_file_id,
                    detail={
                        "declared_rows": int(declared),
                        "observed_rows": int(result.observed_row_count),
                    },
                )
            )
        return findings

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def _record(
        self,
        registration: Registration,
        declared_start: date | None,
        declared_end: date | None,
        declared_rows: int | None,
        target_subnominal: str | None,
    ) -> None:
        result = registration.result
        row = {
            "source_file_id": registration.source_file_id,
            "source_type": registration.source_type,
            "logical_key": registration.logical_key,
            "generation": registration.generation,
            "original_filename": registration.original_filename,
            "object_path": registration.object_path,
            "sha256": registration.sha256,
            "version": registration.version,
            "state": registration.state,
            "target_subnominal": target_subnominal,
            "declared_coverage_start": declared_start,
            "declared_coverage_end": declared_end,
            "observed_coverage_start": result.observed_coverage_start if result else None,
            "observed_coverage_end": result.observed_coverage_end if result else None,
            "coverage_month": registration.coverage_month,
            "declared_row_count": declared_rows,
            "observed_row_count": registration.observed_row_count,
            "accepted_row_count": registration.accepted_row_count,
            "rejected_row_count": registration.rejected_row_count,
            "reject_record_count": registration.reject_record_count,
            "excluded_row_count": registration.excluded_row_count,
            "supersedes_file_id": registration.supersedes_file_id,
            "uploaded_by": self.actor,
            "uploaded_at": utc_now(),
            "rejection_reason": registration.rejection_reason,
        }
        self.store.write("source_file", pd.DataFrame([row]))
        if result is not None and result.rejects:
            self._write_rejects(registration, result.rejects)

    def _restate(self, registration: Registration, **values: Any) -> None:
        self.store.update_rows(
            "source_file",
            partition={"source_type": registration.source_type},
            key_column="source_file_id",
            updates={registration.source_file_id: values},
        )

    def _write_rejects(self, registration: Registration, rejects: list[dict[str, Any]]) -> None:
        stamp = utc_now()
        rows = [
            {
                "reject_id": f"{registration.source_file_id}:r{i}",
                "source_type": registration.source_type,
                "source_file_id": registration.source_file_id,
                "source_row": int(r["source_row"]),
                "reason_code": r["reason_code"],
                "message": r["message"],
                "field": r.get("field"),
                "raw_value": r.get("raw_value"),
                "raw_record": r.get("raw_record"),
                "ingested_at": stamp,
            }
            for i, r in enumerate(rejects)
        ]
        self.store.write("reject_row", pd.DataFrame(rows))

    def _stage(self, registration: Registration, result: ParseResult) -> None:
        """Write accepted rows to the canonical table for the source type."""
        stamp = utc_now()
        table = TARGET_TABLE[registration.source_type]
        frame = result.frame.copy()
        if not frame.empty:
            self._check_filing_keys(registration, frame, table)
            frame["ingested_at"] = stamp
            self.store.write(table, frame)
        for name, side in (result.side_frames or {}).items():
            target = SIDE_TABLE.get(name)
            if target is None or side is None or side.empty:
                continue
            side = side.copy()
            side["ingested_at"] = stamp
            self.store.write(target, side)

    @staticmethod
    def _check_filing_keys(
        registration: Registration, frame: pd.DataFrame, table: str
    ) -> None:
        """Refuse to file rows that have no value for a partition key.

        A coverage month is how a row is filed and later selected.  Rather
        than invent one, say plainly that the file cannot be filed and why.
        """
        tbl = sch.ALL_TABLES[table]
        for key in tbl.partition_by:
            if key not in frame.columns or frame[key].isna().any():
                missing = int(frame[key].isna().sum()) if key in frame.columns else len(frame)
                raise IntakeError(
                    f"{registration.original_filename}: {missing} row(s) have no "
                    f"{key!r}, so they cannot be filed. The file states no coverage "
                    "of its own; declare the coverage on registration."
                )

    # ------------------------------------------------------------------
    # State transitions (section 16)
    # ------------------------------------------------------------------

    def accept(self, source_file_id: str, *, source_type: str) -> None:
        """Promote a held version once an actor has decided it is the one."""
        self.store.update_rows(
            "source_file",
            partition={"source_type": source_type},
            key_column="source_file_id",
            updates={source_file_id: {"state": "Accepted"}},
        )

    def reject(self, source_file_id: str, *, source_type: str, reason_code: str) -> None:
        self.store.update_rows(
            "source_file",
            partition={"source_type": source_type},
            key_column="source_file_id",
            updates={source_file_id: {"state": "Rejected", "rejection_reason": reason_code}},
        )

    def supersede(self, source_file_id: str, *, by: str) -> None:
        """Mark an earlier version superseded.

        Section 16: *"Superseding affects new runs and never rewrites frozen
        manifests."*  The superseded version's rows stay exactly where they
        are; only new runs stop selecting them.
        """
        manifest = self._manifest()
        hit = manifest.loc[manifest["source_file_id"] == source_file_id]
        if hit.empty:
            raise IntakeError(f"no registered file {source_file_id!r} to supersede")
        self.store.update_rows(
            "source_file",
            partition={"source_type": str(hit.iloc[0]["source_type"])},
            key_column="source_file_id",
            updates={source_file_id: {"state": "Superseded"}},
        )

    # ------------------------------------------------------------------
    # Preservation
    # ------------------------------------------------------------------

    def _preserve(self, source: Path, source_type: str, digest: str) -> str:
        """Copy the original bytes to an immutable, content-addressed path."""
        safe = _SAFE_NAME.sub("_", source.name) or "upload"
        target_dir = self.raw_root / source_type / digest[:2] / digest
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / safe
        if not target.exists():
            target.write_bytes(source.read_bytes())
        return str(target)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def manifest(self, source_type: str | None = None) -> pd.DataFrame:
        """The registered file manifest, newest version last."""
        frame = self._manifest(source_type)
        if frame.empty:
            return frame
        return frame.sort_values(["source_type", "logical_key", "version"]).reset_index(
            drop=True
        )

    def official_versions(self, source_type: str) -> pd.DataFrame:
        """Accepted official versions, the only ones generation may consume."""
        frame = self._manifest(source_type)
        if frame.empty:
            return frame
        return frame.loc[
            (frame["state"] == "Accepted") & (frame["generation"] == "Official")
        ].reset_index(drop=True)

    def required_missing(self, coverage_month: str | None = None) -> list[Finding]:
        """FILE_REQUIRED for every required slot with no accepted version."""
        findings: list[Finding] = []
        for slot in self.cfg.sources:
            if not slot.required:
                continue
            frame = self.official_versions(slot.source_type)
            if coverage_month is not None and not frame.empty:
                frame = frame.loc[frame["coverage_month"] == coverage_month]
            if frame.empty:
                findings.append(
                    self._finding(
                        "FILE_REQUIRED",
                        f"required official input {slot.name!r} has no accepted "
                        "version for this coverage",
                        target=slot.name,
                        period=coverage_month,
                        detail={"source_type": slot.source_type},
                    )
                )
        return findings
