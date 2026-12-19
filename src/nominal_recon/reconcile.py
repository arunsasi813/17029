"""End-to-end reconciliation run.

One call reads canonical entries out of Parquet, matches at document level,
reconciles at subnominal level, classifies the breaks and writes every output
back as Parquet under a single ``run_id``.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterable, Sequence

import pandas as pd

from . import breaks as breaks_mod
from . import schema as sch
from . import subnominal as subnominal_mod
from .config import ReconConfig
from .matching import MatchOutcome, match_documents
from .storage import ParquetStore, utc_now

ENGINE_VERSION = "0.1.0"


class ReconciliationError(RuntimeError):
    """Raised when a reconciliation run cannot complete."""


@dataclass
class ReconResult:
    """Everything one run produced, in memory and (optionally) on disk."""

    run_id: str
    nominal: str
    as_of_date: date
    period_from: str | None
    period_to: str | None
    entries: pd.DataFrame
    documents: pd.DataFrame
    matches: pd.DataFrame
    subnominal: pd.DataFrame
    breaks: pd.DataFrame
    stage_stats: pd.DataFrame
    run_row: dict = field(default_factory=dict)
    persisted: bool = False

    # -- headline numbers -------------------------------------------------
    @property
    def gl_amount(self) -> float:
        return round(float(self.subnominal["gl_amount_base"].sum()), 2) if len(self.subnominal) else 0.0

    @property
    def source_amount(self) -> float:
        return (
            round(float(self.subnominal["source_amount_base"].sum()), 2)
            if len(self.subnominal)
            else 0.0
        )

    @property
    def difference(self) -> float:
        return round(self.gl_amount - self.source_amount, 2)

    @property
    def match_rate(self) -> float:
        if self.documents.empty:
            return 0.0
        return round(
            float((self.documents["match_status"] == "MATCHED").sum()) / len(self.documents), 4
        )

    @property
    def proof_ok(self) -> bool:
        if self.subnominal.empty:
            return True
        return bool(self.subnominal["proof_ok"].all())

    @property
    def document_breaks(self) -> pd.DataFrame:
        if self.breaks.empty:
            return self.breaks
        return self.breaks[self.breaks["break_level"] == "DOCUMENT"]

    def summary(self) -> dict:
        """A compact dictionary suitable for logging or a status line."""
        subs = self.subnominal
        return {
            "run_id": self.run_id,
            "nominal": self.nominal,
            "as_of_date": str(self.as_of_date),
            "periods": f"{self.period_from or '*'}..{self.period_to or '*'}",
            "gl_amount": self.gl_amount,
            "source_amount": self.source_amount,
            "difference": self.difference,
            "entries": int(len(self.documents)),
            "matched": int((self.documents["match_status"] == "MATCHED").sum())
            if not self.documents.empty
            else 0,
            "unmatched": int((self.documents["match_status"] == "UNMATCHED").sum())
            if not self.documents.empty
            else 0,
            "match_rate": self.match_rate,
            "subnominals": int(subs["subnominal"].nunique()) if len(subs) else 0,
            "subnominal_breaks": int((subs["status"] == "BREAK").sum()) if len(subs) else 0,
            "breaks": int(len(self.breaks)),
            "abs_break_amount": round(float(self.breaks["abs_break_amount"].sum()), 2)
            if len(self.breaks)
            else 0.0,
            "proof_ok": self.proof_ok,
        }

    def subnominal_view(self) -> pd.DataFrame:
        """The subnominal reconciliation, trimmed for human reading."""
        if self.subnominal.empty:
            return self.subnominal
        columns = [
            "period",
            "subnominal",
            "subnominal_name",
            "owner",
            "gl_amount_base",
            "source_amount_base",
            "difference",
            "tolerance",
            "status",
            "unmatched_gl_count",
            "unmatched_source_count",
            "break_count",
            "proof_ok",
        ]
        return self.subnominal[[c for c in columns if c in self.subnominal.columns]]


# --------------------------------------------------------------------------


def make_run_id(nominal: str, started: datetime | None = None) -> str:
    started = started or utc_now()
    return f"{nominal}_{started.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"


def run_reconciliation(
    store: ParquetStore,
    cfg: ReconConfig,
    *,
    period_from: str | None = None,
    period_to: str | None = None,
    as_of: date | None = None,
    subnominals: Iterable[str] | None = None,
    include_empty: bool = False,
    persist: bool = True,
    notes: str | None = None,
    run_id: str | None = None,
) -> ReconResult:
    """Run the full reconciliation for a nominal over a period range."""
    cfg.require_valid()
    started = utc_now()
    clock = time.perf_counter()
    as_of = as_of or date.today()
    run_id = run_id or make_run_id(cfg.nominal, started)

    entries = store.read_entries(
        nominal=cfg.nominal,
        period_from=period_from,
        period_to=period_to,
        subnominals=list(subnominals) if subnominals else None,
    )
    if entries.empty:
        raise ReconciliationError(
            f"no entries found for nominal {cfg.nominal} in "
            f"{period_from or '*'}..{period_to or '*'} - ingest a feed first"
        )

    sides = set(entries["side"].unique())
    if sides != {"gl", "source"}:
        missing = {"gl", "source"} - sides
        raise ReconciliationError(
            f"entries only cover side(s) {sorted(sides)}; nothing to reconcile against "
            f"(missing {sorted(missing)})"
        )

    outcome: MatchOutcome = match_documents(entries, cfg, run_id=run_id)
    documents = outcome.documents

    doc_breaks = breaks_mod.document_breaks(
        documents, entries, cfg, run_id=run_id, as_of=as_of
    )
    documents = _stamp_break_types(documents, doc_breaks)

    periods = sorted(entries["period"].dropna().unique().tolist())
    subnominal = subnominal_mod.reconcile_subnominal(
        entries,
        documents,
        doc_breaks,
        cfg,
        run_id=run_id,
        include_empty=include_empty,
        periods=periods,
    )

    sub_breaks = breaks_mod.subnominal_breaks(subnominal, cfg, run_id=run_id, as_of=as_of)
    ctrl_breaks = subnominal_mod.control_breaks(subnominal, cfg, run_id=run_id, as_of=as_of)
    all_breaks = _concat(doc_breaks, sub_breaks, ctrl_breaks)

    finished = utc_now()
    run_row = _run_row(
        cfg=cfg,
        run_id=run_id,
        as_of=as_of,
        period_from=period_from or (periods[0] if periods else None),
        period_to=period_to or (periods[-1] if periods else None),
        started=started,
        finished=finished,
        duration=time.perf_counter() - clock,
        entries=entries,
        documents=documents,
        subnominal=subnominal,
        all_breaks=all_breaks,
        notes=notes,
    )

    result = ReconResult(
        run_id=run_id,
        nominal=cfg.nominal,
        as_of_date=as_of,
        period_from=run_row["period_from"],
        period_to=run_row["period_to"],
        entries=entries,
        documents=documents,
        matches=outcome.matches,
        subnominal=subnominal,
        breaks=all_breaks,
        stage_stats=outcome.stage_stats,
        run_row=run_row,
    )

    if persist:
        persist_result(store, result)
        if cfg.storage.retain_runs:
            store.prune_runs(int(cfg.storage.retain_runs))
    return result


def _concat(*frames: pd.DataFrame) -> pd.DataFrame:
    usable = [f for f in frames if f is not None and not f.empty]
    if not usable:
        return pd.DataFrame()
    return pd.concat(usable, ignore_index=True).sort_values(
        "abs_break_amount", ascending=False
    ).reset_index(drop=True)


def _stamp_break_types(documents: pd.DataFrame, doc_breaks: pd.DataFrame) -> pd.DataFrame:
    """Copy the break classification back onto the per-entry document table."""
    if documents.empty or doc_breaks.empty:
        return documents
    mapping: dict[str, str] = {}
    for _, row in doc_breaks.iterrows():
        ids = str(row["entry_ids"] or "")
        for entry_id in filter(None, ids.split("|")):
            mapping[entry_id] = row["break_type"]
    out = documents.copy()
    out["break_type"] = out["entry_id"].map(mapping)
    return out


def _run_row(
    *,
    cfg: ReconConfig,
    run_id: str,
    as_of: date,
    period_from: str | None,
    period_to: str | None,
    started: datetime,
    finished: datetime,
    duration: float,
    entries: pd.DataFrame,
    documents: pd.DataFrame,
    subnominal: pd.DataFrame,
    all_breaks: pd.DataFrame,
    notes: str | None,
) -> dict:
    gl = entries[entries["side"] == "gl"]
    src = entries[entries["side"] == "source"]
    matched = int((documents["match_status"] == "MATCHED").sum()) if len(documents) else 0
    total = len(documents)
    return {
        "run_id": run_id,
        "nominal": cfg.nominal,
        "run_type": "period" if (period_from or period_to) else "full",
        "as_of_date": as_of,
        "period_from": period_from,
        "period_to": period_to,
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": round(duration, 3),
        "config_fingerprint": cfg.fingerprint,
        "engine_version": ENGINE_VERSION,
        "gl_entry_count": len(gl),
        "source_entry_count": len(src),
        "gl_amount_base": round(float(gl["amount_base"].sum()), 2),
        "source_amount_base": round(float(src["amount_base"].sum()), 2),
        "difference": round(
            float(gl["amount_base"].sum() - src["amount_base"].sum()), 2
        ),
        "matched_entry_count": matched,
        "unmatched_entry_count": total - matched,
        "match_rate": round(matched / total, 4) if total else 0.0,
        "subnominal_count": int(subnominal["subnominal"].nunique()) if len(subnominal) else 0,
        "subnominal_break_count": int((subnominal["status"] == "BREAK").sum())
        if len(subnominal)
        else 0,
        "break_count": len(all_breaks),
        "abs_break_amount": round(float(all_breaks["abs_break_amount"].sum()), 2)
        if len(all_breaks)
        else 0.0,
        "status": "COMPLETED",
        "notes": notes,
    }


def persist_result(store: ParquetStore, result: ReconResult) -> dict[str, int]:
    """Write every output table of a run to Parquet under its ``run_id``."""
    written: dict[str, int] = {}
    written["recon_documents"] = store.write(
        sch.RECON_DOCUMENTS, result.documents, mode="replace_partitions"
    )
    written["recon_matches"] = store.write(
        sch.RECON_MATCHES, result.matches, mode="replace_partitions"
    )
    written["recon_subnominal"] = store.write(
        sch.RECON_SUBNOMINAL, result.subnominal, mode="replace_partitions"
    )
    written["recon_breaks"] = store.write(
        sch.RECON_BREAKS, result.breaks, mode="replace_partitions"
    )
    store.register_run(result.run_row)
    written["runs"] = 1
    result.persisted = True
    return written


def load_result(store: ParquetStore, run_id: str | None = None) -> ReconResult:
    """Rebuild a :class:`ReconResult` from Parquet for a previous run."""
    run_id = run_id or store.latest_run_id()
    if not run_id:
        raise ReconciliationError("no reconciliation runs have been recorded yet")
    runs = store.read(sch.RUNS, filters=[("run_id", "=", run_id)])
    if runs.empty:
        raise ReconciliationError(f"run {run_id!r} is not in the run registry")
    row = runs.iloc[0].to_dict()
    outputs = store.run_outputs(run_id)
    as_of = pd.to_datetime(row.get("as_of_date")).date()
    return ReconResult(
        run_id=run_id,
        nominal=str(row.get("nominal")),
        as_of_date=as_of,
        period_from=row.get("period_from"),
        period_to=row.get("period_to"),
        entries=pd.DataFrame(),
        documents=outputs["recon_documents"],
        matches=outputs["recon_matches"],
        subnominal=outputs["recon_subnominal"],
        breaks=outputs["recon_breaks"],
        stage_stats=pd.DataFrame(),
        run_row=row,
        persisted=True,
    )


def compare_runs(store: ParquetStore, run_ids: Sequence[str] | None = None) -> pd.DataFrame:
    """Side-by-side headline numbers for recent runs."""
    runs = store.runs()
    if run_ids:
        runs = runs[runs["run_id"].isin(list(run_ids))]
    columns = [
        "run_id",
        "as_of_date",
        "period_from",
        "period_to",
        "gl_amount_base",
        "source_amount_base",
        "difference",
        "match_rate",
        "break_count",
        "abs_break_amount",
        "duration_seconds",
    ]
    return runs[[c for c in columns if c in runs.columns]].reset_index(drop=True)
