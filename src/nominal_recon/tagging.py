"""Next month tagging (specification section 6).

A tag says: this open document was seen in the selected lookup month's
half-month CCD or SLP data.  *"Presence of the document in either relevant
half-month CCD or SLP is sufficient."*

The tag is **evidence only**: *"it changes no amount, no offset status and no
monthly release watermark."*  Nothing in this module writes to the Exception
Pool, the offset tables or the release watermark, and the tag never
participates in a tie-out.

The hard part is not finding the documents; it is forgetting them.  Section 6:
*"A June open item found in July but not in December's half-month data must
lose its old tag when the December lookup is run."*  So a published run
**replaces** the tag set for its scope: it is calculated into staging first
and published atomically, items outside the scope keep their tags, and a
document that is no longer present ends with no tag at all - blank, never a
stale month.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

import pandas as pd

from .config import ReconConfig
from .intake import utc_now
from .reasons import Finding, make
from .storage import ParquetStore

#: Interim generations are the half-month reports. Section 6: official
#: monthly CCD supersedes the matching interim CCD, and provisional data is
#: never unioned into the official archive.
INTERIM = "Interim"


class TagError(RuntimeError):
    """A tag run could not be published."""


@dataclass
class TagRunResult:
    """One lookup run and what it published."""

    tag_run_id: str
    lookup_month: str
    scope: list[str]
    status: str
    snapshot_version: int
    tags_written: int = 0
    tags_cleared: int = 0
    documents_checked: int = 0
    ccd_file_ids: list[str] = field(default_factory=list)
    slp_file_ids: list[str] = field(default_factory=list)
    coverage_warning: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    started_at: datetime | None = None
    published_at: datetime | None = None
    failure_reason: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "tag_run_id": self.tag_run_id,
            "lookup_month": self.lookup_month,
            "scope": self.scope,
            "status": self.status,
            "version": self.snapshot_version,
            "documents_checked": self.documents_checked,
            "tags_written": self.tags_written,
            "tags_cleared": self.tags_cleared,
            "coverage_warning": self.coverage_warning,
            "reasons": sorted({f.code for f in self.findings}),
        }


class Tagger:
    """Calculates and publishes next-month tags."""

    def __init__(self, store: ParquetStore, cfg: ReconConfig) -> None:
        self.store = store
        self.cfg = cfg

    # ------------------------------------------------------------------

    def run(
        self,
        lookup_month: str,
        *,
        actor: str,
        subnominals: Sequence[str] | None = None,
        moment: datetime | None = None,
    ) -> TagRunResult:
        """Look the month up and publish a replacement tag set for the scope."""
        scope = self._scope(subnominals)
        started = moment or utc_now()
        run_id = f"TAG-{lookup_month}-{uuid.uuid4().hex[:8]}"
        result = TagRunResult(
            tag_run_id=run_id,
            lookup_month=lookup_month,
            scope=scope,
            status="Validating",
            snapshot_version=self._next_version(scope),
            started_at=started,
        )

        # -- the interim evidence ------------------------------------------
        ccd = self._interim("ccd_line", lookup_month, "coverage_month")
        slp = self._interim("slp_line", lookup_month, "coverage_month")
        result.ccd_file_ids = _file_ids(ccd)
        result.slp_file_ids = _file_ids(slp)

        if ccd.empty:
            result.coverage_warning.append(f"interim CCD {lookup_month}")
        if slp.empty:
            result.coverage_warning.append(f"interim SLP {lookup_month}")
        if ccd.empty and slp.empty:
            # Section 6: *"Do not populate the tag using a stale month or by
            # default for every carried-forward item."*  With no evidence at
            # all the run still publishes - and publishing an empty set is
            # exactly how last month's tags are cleared.
            result.findings.append(
                self._finding(
                    "NEXT_CCD_NOT_AVAILABLE",
                    f"no interim CCD or SLP data covers {lookup_month}; the run "
                    "publishes an empty tag set for its scope rather than keeping the "
                    "previous month's tags",
                    lookup_month,
                    {"scope": "|".join(scope)},
                )
            )

        ccd_documents = _documents(ccd, "document")
        slp_documents = _documents(slp, "document")

        # -- the open pool in scope -----------------------------------------
        rows: list[dict[str, Any]] = []
        checked = 0
        for subnominal_id in scope:
            pool = self.store.read(
                "exception_line",
                filters=[
                    ("subnominal_id", "==", subnominal_id),
                    ("status", "==", "OPEN"),
                ],
            )
            if pool.empty:
                continue
            for record in pool.to_dict("records"):
                document = _text(record.get("document"))
                if document is None:
                    # No ticket, nothing to look up. It is not tagged, and it
                    # is not treated as absent evidence either.
                    continue
                checked += 1
                in_ccd = document in ccd_documents
                in_slp = document in slp_documents
                if not (in_ccd or in_slp):
                    continue
                hits = ccd_documents.get(document, []) + slp_documents.get(document, [])
                rows.append(
                    {
                        "tag_id": f"{run_id}:{record['exception_line_id']}",
                        "tag_run_id": run_id,
                        "subnominal_id": subnominal_id,
                        "exception_line_id": str(record["exception_line_id"]),
                        "document": document,
                        "lookup_month": lookup_month,
                        "found_in_ccd": in_ccd,
                        "found_in_slp": in_slp,
                        "source_hits": "|".join(hits[:20]),
                        "snapshot_version": result.snapshot_version,
                        "published_at": started,
                    }
                )

        result.documents_checked = checked
        result.status = "Calculated"

        # -- publish the replacement atomically ------------------------------
        published = moment or utc_now()
        previous = self._existing_tags(scope)
        try:
            with self.store.transaction(("document_tag", "tag_run")):
                for subnominal_id in scope:
                    # Replace the scope's tags: delete then write, inside one
                    # snapshot, so a failed run cannot leave half the tags
                    # blank. Items outside the scope are untouched.
                    self.store.delete_partition("document_tag", subnominal_id=subnominal_id)
                if rows:
                    self.store.write("document_tag", pd.DataFrame(rows))
                result.tags_written = len(rows)
                result.tags_cleared = max(previous - len(rows), 0)
                result.status = "Published"
                result.published_at = published
                self.store.write("tag_run", pd.DataFrame([self._run_row(result, actor)]))
        except Exception as exc:  # pragma: no cover - surfaced to the caller
            result.status = "Failed"
            result.failure_reason = type(exc).__name__
            self.store.write("tag_run", pd.DataFrame([self._run_row(result, actor)]))
            raise TagError(
                f"tag run {run_id} failed and published nothing; the previous tags "
                "stand unchanged"
            ) from exc

        return result

    # ------------------------------------------------------------------

    def tags(self, subnominal_id: str | None = None) -> pd.DataFrame:
        """The published tags. A document with no row simply has no tag."""
        filters = (
            [("subnominal_id", "==", subnominal_id)] if subnominal_id is not None else None
        )
        return self.store.read("document_tag", filters=filters)

    def runs(self) -> pd.DataFrame:
        frame = self.store.read("tag_run")
        if frame.empty:
            return frame
        return frame.sort_values(["lookup_month", "snapshot_version"]).reset_index(drop=True)

    # ------------------------------------------------------------------

    def _scope(self, subnominals: Sequence[str] | None) -> list[str]:
        if subnominals is None:
            return [s.code for s in self.cfg.processable_subnominals]
        resolved: list[str] = []
        for raw in subnominals:
            code = self.cfg.resolve_subnominal(raw)
            if code is None:
                raise TagError(f"{raw!r} is not a configured subnominal")
            subnominal = self.cfg.subnominal(code)
            if not subnominal.processable:
                raise TagError(
                    f"{code} is {'inactive' if not subnominal.active else subnominal.type}; "
                    "only an active Exception subnominal is eligible for tagging"
                )
            resolved.append(code)
        return sorted(set(resolved))

    def _interim(self, table: str, month: str, month_column: str) -> pd.DataFrame:
        frame = self.store.read(
            table, filters=[(month_column, "==", month)]
        )
        if frame.empty or "generation" not in frame.columns:
            return frame.iloc[0:0] if frame.empty else frame
        # Section 6: official monthly data supersedes the matching interim
        # file; the lookup reads the provisional pool only.
        return frame.loc[frame["generation"] == INTERIM].reset_index(drop=True)

    def _existing_tags(self, scope: Iterable[str]) -> int:
        total = 0
        for subnominal_id in scope:
            frame = self.store.read(
                "document_tag", filters=[("subnominal_id", "==", subnominal_id)]
            )
            total += len(frame)
        return total

    def _next_version(self, scope: Sequence[str]) -> int:
        frame = self.store.read("tag_run")
        if frame.empty:
            return 1
        key = "|".join(scope)
        same = frame.loc[frame["scope_subnominals"] == key]
        if same.empty:
            return 1
        return int(pd.to_numeric(same["snapshot_version"]).max()) + 1

    def _run_row(self, result: TagRunResult, actor: str) -> dict[str, Any]:
        return {
            "tag_run_id": result.tag_run_id,
            "lookup_month": result.lookup_month,
            "scope_subnominals": "|".join(result.scope),
            "status": result.status,
            "snapshot_version": result.snapshot_version,
            "ccd_file_ids": "|".join(result.ccd_file_ids) or None,
            "slp_file_ids": "|".join(result.slp_file_ids) or None,
            "coverage_warning": "|".join(result.coverage_warning) or None,
            "tags_written": result.tags_written,
            "tags_cleared": result.tags_cleared,
            "documents_checked": result.documents_checked,
            "reason_codes": "|".join(sorted({f.code for f in result.findings})) or None,
            "started_by": actor,
            "started_at": result.started_at or utc_now(),
            "published_at": result.published_at,
            "failure_reason": result.failure_reason,
        }

    def _finding(
        self, code: str, message: str, lookup_month: str, detail: dict[str, Any]
    ) -> Finding:
        return make(
            code,
            message,
            overrides=self.cfg.severity_overrides,
            period=lookup_month,
            detail=detail,
        )


def _text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    token = str(value).strip()
    return token or None


def _documents(frame: pd.DataFrame, column: str) -> dict[str, list[str]]:
    """Document identity to the evidence line ids that carry it."""
    out: dict[str, list[str]] = {}
    if frame is None or frame.empty or column not in frame.columns:
        return out
    id_column = next(
        (c for c in ("ccd_line_id", "slp_line_id") if c in frame.columns), None
    )
    for record in frame.to_dict("records"):
        document = _text(record.get(column))
        if document is None:
            continue
        out.setdefault(document, []).append(
            str(record.get(id_column)) if id_column else ""
        )
    return out


def _file_ids(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "source_file_id" not in frame.columns:
        return []
    return sorted({str(v) for v in frame["source_file_id"]})
