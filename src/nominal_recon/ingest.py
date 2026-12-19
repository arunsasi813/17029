"""Load source feeds into the canonical Parquet entry store.

Raw CSV/Excel never survives past this module: it is read, normalised onto
the canonical schema and written straight out as Parquet.
"""

from __future__ import annotations

import glob as globlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence

import pandas as pd

from . import schema as sch
from .config import ReconConfig, SourceConfig
from .normalize import dedupe_entries, normalize_source
from .storage import ParquetStore

IngestMode = Literal["replace_source", "append", "overwrite"]


class IngestError(RuntimeError):
    """Raised when a source feed cannot be ingested."""


@dataclass
class IngestResult:
    """What one source ingest did."""

    source_name: str
    side: str
    batch_id: str
    files: list[str] = field(default_factory=list)
    rows_read: int = 0
    rows_written: int = 0
    rows_dropped_by_filter: int = 0
    duplicates_removed: int = 0
    periods: list[str] = field(default_factory=list)
    amount_base: float = 0.0

    def as_dict(self) -> dict:
        return {
            "source": self.source_name,
            "side": self.side,
            "batch_id": self.batch_id,
            "files": len(self.files),
            "rows_read": self.rows_read,
            "rows_written": self.rows_written,
            "rows_dropped_by_filter": self.rows_dropped_by_filter,
            "duplicates_removed": self.duplicates_removed,
            "periods": ",".join(self.periods),
            "amount_base": round(self.amount_base, 2),
        }


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------


def resolve_paths(source: SourceConfig, base_dir: Path | None = None) -> list[Path]:
    """Expand a source's path pattern into concrete files."""
    if not source.path:
        raise IngestError(f"source {source.name!r} has no path configured")
    pattern = source.path
    if base_dir is not None and not Path(pattern).is_absolute():
        pattern = str(Path(base_dir) / pattern)
    matches = sorted(Path(p) for p in globlib.glob(pattern, recursive=True))
    files = [p for p in matches if p.is_file()]
    if not files:
        raise IngestError(f"source {source.name!r}: no files matched {pattern!r}")
    return files


def read_raw(path: Path, source: SourceConfig) -> pd.DataFrame:
    """Read one raw file into a frame, everything as text where possible."""
    options = dict(source.read_options or {})
    fmt = source.format
    try:
        if fmt in ("csv", "tsv"):
            options.setdefault("dtype", str)
            options.setdefault("keep_default_na", True)
            if fmt == "tsv":
                options.setdefault("sep", "\t")
            return pd.read_csv(path, **options)
        if fmt == "parquet":
            return pd.read_parquet(path, **options)
        if fmt == "excel":
            options.setdefault("dtype", str)
            return pd.read_excel(path, **options)
    except Exception as exc:  # pragma: no cover - surfaced to the operator
        raise IngestError(f"source {source.name!r}: failed reading {path}: {exc}") from exc
    raise IngestError(f"source {source.name!r}: unsupported format {fmt!r}")


# --------------------------------------------------------------------------
# Ingest
# --------------------------------------------------------------------------


def _write_entries(
    store: ParquetStore,
    entries: pd.DataFrame,
    *,
    source_name: str,
    mode: IngestMode,
) -> int:
    """Persist canonical entries, honouring the requested write mode."""
    if entries.empty:
        return 0

    if mode == "append":
        return store.write(sch.ENTRIES, entries, mode="append")
    if mode == "overwrite":
        return store.write(sch.ENTRIES, entries, mode="overwrite")

    # replace_source: swap out this source's rows in the touched partitions
    # only, leaving any other feed on the same side untouched.
    keys = entries[["period", "side"]].drop_duplicates()
    frames: list[pd.DataFrame] = [entries]
    for _, key in keys.iterrows():
        existing = store.read(
            sch.ENTRIES,
            filters=[
                ("period", "=", str(key["period"])),
                ("side", "=", str(key["side"])),
            ],
        )
        if len(existing):
            frames.append(existing[existing["source_name"] != source_name])
    combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else entries
    combined, _ = dedupe_entries(combined)
    return store.write(sch.ENTRIES, combined, mode="replace_partitions")


def ingest_frame(
    store: ParquetStore,
    cfg: ReconConfig,
    source: SourceConfig | str,
    raw: pd.DataFrame,
    *,
    mode: IngestMode = "replace_source",
    source_file: str | None = None,
    batch_id: str | None = None,
) -> IngestResult:
    """Ingest an already-loaded frame.  Useful for tests and API callers."""
    source_cfg = cfg.source(source) if isinstance(source, str) else source
    batch_id = batch_id or f"{source_cfg.name}-{uuid.uuid4().hex[:10]}"
    result = IngestResult(
        source_name=source_cfg.name, side=source_cfg.side, batch_id=batch_id
    )
    result.rows_read = len(raw)
    if source_file:
        result.files.append(source_file)

    entries = normalize_source(
        raw, source_cfg, cfg, batch_id=batch_id, source_file=source_file
    )
    result.rows_dropped_by_filter = result.rows_read - len(entries)
    entries, dropped = dedupe_entries(entries)
    result.duplicates_removed = dropped

    result.rows_written = len(entries)
    result.periods = sorted(entries["period"].dropna().unique().tolist())
    result.amount_base = float(entries["amount_base"].sum()) if len(entries) else 0.0

    _write_entries(store, entries, source_name=source_cfg.name, mode=mode)
    return result


def ingest_source(
    store: ParquetStore,
    cfg: ReconConfig,
    source: SourceConfig | str,
    *,
    paths: Sequence[str | Path] | None = None,
    base_dir: Path | None = None,
    mode: IngestMode = "replace_source",
) -> IngestResult:
    """Ingest every file behind one configured source."""
    source_cfg = cfg.source(source) if isinstance(source, str) else source
    files = (
        [Path(p) for p in paths]
        if paths
        else resolve_paths(source_cfg, base_dir=base_dir)
    )

    batch_id = f"{source_cfg.name}-{uuid.uuid4().hex[:10]}"
    frames: list[pd.DataFrame] = []
    result = IngestResult(
        source_name=source_cfg.name, side=source_cfg.side, batch_id=batch_id
    )

    for path in files:
        raw = read_raw(path, source_cfg)
        result.rows_read += len(raw)
        result.files.append(str(path))
        entries = normalize_source(
            raw, source_cfg, cfg, batch_id=batch_id, source_file=str(path)
        )
        frames.append(entries)

    entries = (
        pd.concat(frames, ignore_index=True) if frames else sch.empty_frame(sch.ENTRIES)
    )
    result.rows_dropped_by_filter = result.rows_read - len(entries)
    entries, dropped = dedupe_entries(entries)
    result.duplicates_removed = dropped
    result.rows_written = len(entries)
    result.periods = sorted(entries["period"].dropna().unique().tolist())
    result.amount_base = float(entries["amount_base"].sum()) if len(entries) else 0.0

    _write_entries(store, entries, source_name=source_cfg.name, mode=mode)
    return result


def ingest_all(
    store: ParquetStore,
    cfg: ReconConfig,
    *,
    sources: Iterable[str] | None = None,
    base_dir: Path | None = None,
    mode: IngestMode = "replace_source",
) -> list[IngestResult]:
    """Ingest every configured source (or the named subset)."""
    wanted = set(sources) if sources else None
    results: list[IngestResult] = []
    for source_cfg in cfg.sources:
        if wanted is not None and source_cfg.name not in wanted:
            continue
        results.append(
            ingest_source(store, cfg, source_cfg, base_dir=base_dir, mode=mode)
        )
    if wanted:
        missing = wanted - {s.name for s in cfg.sources}
        if missing:
            raise IngestError(f"unknown source(s): {sorted(missing)}")
    return results


def results_frame(results: Iterable[IngestResult]) -> pd.DataFrame:
    rows = [r.as_dict() for r in results]
    return pd.DataFrame(rows) if rows else pd.DataFrame()
