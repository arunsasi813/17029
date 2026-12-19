"""Parquet backend for Project 17029.

All persisted state is Parquet.  There is no database, no CSV and no pickle in
the backend: CSV, TSV and Excel appear only as inbound source extracts, and
CSV/Excel only ever leave as human reports.

Layout under ``storage.root``::

    data/
      source_file/        source_type=/part-*.parquet
      of_posting/         period=/part-*.parquet
      slp_line/           coverage_month=/part-*.parquet
      ccd_line/           generation=/coverage_month=/part-*.parquet
      document_line/      subnominal_id=/period=/part-*.parquet
      exception_line/     subnominal_id=/part-*.parquet
      reconciliation/     subnominal_id=/part-*.parquet
      finding/            run_id=/part-*.parquet
      ...

Writes are staged into ``data/.staging`` and promoted with an atomic rename,
so a failed run never leaves a half-written partition behind.

A Parquet dataset gives no row locking.  Section 9 proposes PostgreSQL for the
*shared workflow* of the multi-user application; this module is the
reconciliation engine, so it provides optimistic concurrency instead: every
mutable row carries ``row_version`` and :meth:`ParquetStore.update_rows`
refuses a stale write.  A deployment with concurrent reviewers still needs the
shared workflow store that section 9 describes.
"""

from __future__ import annotations

import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import schema as sch
from .config import StorageConfig

WriteMode = Literal["append", "overwrite", "replace_partitions"]


class StorageError(RuntimeError):
    """The Parquet backend cannot satisfy a request."""


class StaleWriteError(StorageError):
    """A row changed underneath an optimistic update (reason code STALE_LINE)."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ParquetStore:
    """A typed wrapper over a directory of Parquet datasets."""

    def __init__(
        self,
        root: str | Path = "data",
        *,
        compression: str = "zstd",
        row_group_size: int = 128_000,
    ) -> None:
        self.root = Path(root)
        self.compression = compression
        self.row_group_size = int(row_group_size)

    @classmethod
    def from_config(cls, cfg: StorageConfig) -> "ParquetStore":
        return cls(
            cfg.root_path, compression=cfg.compression, row_group_size=cfg.row_group_size
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"ParquetStore(root={str(self.root)!r})"

    # -- paths -----------------------------------------------------------
    def _table(self, table: sch.Table | str) -> sch.Table:
        if isinstance(table, sch.Table):
            return table
        try:
            return sch.ALL_TABLES[table]
        except KeyError as exc:
            raise StorageError(
                f"unknown table {table!r}; known tables: {sorted(sch.ALL_TABLES)}"
            ) from exc

    def dataset_path(self, table: sch.Table | str) -> Path:
        return self.root / self._table(table).name

    def _partitioning(self, table: sch.Table) -> ds.Partitioning | None:
        if not table.partition_by:
            return None
        fields = [table.column(n).field.with_nullable(False) for n in table.partition_by]
        return ds.partitioning(pa.schema(fields), flavor="hive")

    def exists(self, table: sch.Table | str) -> bool:
        path = self.dataset_path(table)
        return path.exists() and any(path.rglob("*.parquet"))

    # -- writing -----------------------------------------------------------
    def write(
        self,
        table: sch.Table | str,
        frame: pd.DataFrame,
        *,
        mode: WriteMode = "append",
        strict: bool = True,
    ) -> int:
        """Write ``frame`` to ``table``; returns the row count written."""
        tbl = self._table(table)
        target = self.dataset_path(tbl)

        if frame is None or len(frame) == 0:
            if mode == "overwrite" and target.exists():
                shutil.rmtree(target)
            return 0

        arrow = sch.to_arrow(frame, tbl, strict=strict)

        if mode == "overwrite" and target.exists():
            shutil.rmtree(target)
        elif mode == "replace_partitions" and tbl.partition_by and target.exists():
            for keys in self._partition_keys(arrow, tbl):
                self.delete_partition(tbl, **keys)

        staging = self.root / ".staging" / f"{tbl.name}-{uuid.uuid4().hex}"
        staging.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:12]
        try:
            ds.write_dataset(
                arrow,
                base_dir=staging,
                format="parquet",
                partitioning=self._partitioning(tbl),
                basename_template=f"part-{token}-{{i}}.parquet",
                existing_data_behavior="overwrite_or_ignore",
                file_options=ds.ParquetFileFormat().make_write_options(
                    compression=self.compression
                ),
                max_rows_per_group=self.row_group_size,
                create_dir=True,
            )
            self._promote(staging, target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            stage_root = self.root / ".staging"
            if stage_root.exists() and not any(stage_root.iterdir()):
                stage_root.rmdir()
        return int(len(arrow))

    @staticmethod
    def _partition_keys(arrow: pa.Table, table: sch.Table) -> list[dict[str, Any]]:
        frame = arrow.select(list(table.partition_by)).to_pandas().drop_duplicates()
        return frame.to_dict("records")

    @staticmethod
    def _promote(staging: Path, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        for src in sorted(staging.rglob("*.parquet")):
            dest = target / src.relative_to(staging)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)

    def delete_partition(self, table: sch.Table | str, **keys: Any) -> bool:
        tbl = self._table(table)
        if not tbl.partition_by:
            raise StorageError(f"table {tbl.name!r} is not partitioned")
        unknown = set(keys) - set(tbl.partition_by)
        if unknown:
            raise StorageError(f"{tbl.name}: not partition keys: {sorted(unknown)}")
        path = self.dataset_path(tbl)
        for name in tbl.partition_by:
            if name not in keys:
                break
            path = path / f"{name}={keys[name]}"
        if path.exists():
            shutil.rmtree(path)
            return True
        return False

    def drop(self, table: sch.Table | str) -> None:
        path = self.dataset_path(table)
        if path.exists():
            shutil.rmtree(path)

    # -- reading -----------------------------------------------------------
    def read(
        self,
        table: sch.Table | str,
        *,
        columns: Sequence[str] | None = None,
        filters: Any = None,
        scaled: bool = False,
    ) -> pd.DataFrame:
        """Read a dataset into pandas.

        With ``scaled=True`` monetary columns come back as int64 scaled by
        their declared scale, ready for exact integer arithmetic.
        """
        tbl = self._table(table)
        if not self.exists(tbl):
            frame = sch.empty_frame(tbl)
            frame = frame[list(columns)] if columns else frame
            return sch.to_scaled(frame, tbl) if scaled else frame

        dataset = ds.dataset(
            self.dataset_path(tbl), format="parquet", partitioning=self._partitioning(tbl)
        )
        arrow = dataset.to_table(
            columns=list(columns) if columns else None, filter=self._expression(filters)
        )
        frame = arrow.to_pandas(date_as_object=False)
        if columns is None:
            frame = frame[[c for c in tbl.column_names if c in frame.columns]]
        frame = frame.reset_index(drop=True)
        return sch.to_scaled(frame, tbl) if scaled else frame

    @staticmethod
    def _expression(filters: Any):
        if filters is None:
            return None
        if isinstance(filters, ds.Expression):
            return filters
        if isinstance(filters, (list, tuple)):
            return pq.filters_to_expression(list(filters))
        raise StorageError(f"unsupported filter type {type(filters).__name__}")

    def scan(self, table: sch.Table | str) -> ds.Dataset:
        tbl = self._table(table)
        if not self.exists(tbl):
            raise StorageError(f"dataset {tbl.name!r} does not exist under {self.root}")
        return ds.dataset(
            self.dataset_path(tbl), format="parquet", partitioning=self._partitioning(tbl)
        )

    def count(self, table: sch.Table | str) -> int:
        return int(self.scan(table).count_rows()) if self.exists(table) else 0

    # -- optimistic update --------------------------------------------------
    def update_rows(
        self,
        table: sch.Table | str,
        *,
        partition: dict[str, Any],
        key_column: str,
        updates: dict[str, dict[str, Any]],
        expected_versions: dict[str, int] | None = None,
        version_column: str = "row_version",
    ) -> int:
        """Apply keyed updates to one partition, rejecting stale writes.

        ``updates`` maps a key value to the columns to set.  When
        ``expected_versions`` is given, every named row must still carry that
        version or the whole call is refused with :class:`StaleWriteError` -
        nothing is written.  Section 5: *"If another reviewer cleared a line
        first, reject the stale selection and show the reason."*
        """
        tbl = self._table(table)
        clauses = [(k, "=", v) for k, v in partition.items()]
        current = self.read(tbl, filters=clauses or None, scaled=True)
        if current.empty:
            raise StorageError(f"{tbl.name}: partition {partition} holds no rows")

        indexed = current.set_index(key_column, drop=False)
        missing = [k for k in updates if k not in indexed.index]
        if missing:
            raise StaleWriteError(
                f"{tbl.name}: {len(missing)} row(s) are no longer present: {missing[:5]}"
            )

        if expected_versions:
            stale = {
                key: (int(indexed.loc[key, version_column]), expected)
                for key, expected in expected_versions.items()
                if int(indexed.loc[key, version_column]) != int(expected)
            }
            if stale:
                detail = ", ".join(
                    f"{k} is at version {found} not {expected}"
                    for k, (found, expected) in list(stale.items())[:5]
                )
                raise StaleWriteError(f"{tbl.name}: stale selection rejected - {detail}")

        for key, changes in updates.items():
            for column, value in changes.items():
                indexed.loc[key, column] = value
            if version_column in indexed.columns:
                indexed.loc[key, version_column] = int(indexed.loc[key, version_column]) + 1

        updated = indexed.reset_index(drop=True)
        self.write(tbl, updated, mode="replace_partitions")
        return len(updates)

    def append_rows(self, table: sch.Table | str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        return self.write(table, pd.DataFrame(rows), mode="append")

    # -- introspection -------------------------------------------------------
    def table_info(self) -> pd.DataFrame:
        rows = []
        for name, tbl in sch.ALL_TABLES.items():
            path = self.dataset_path(tbl)
            files = sorted(path.rglob("*.parquet")) if path.exists() else []
            rows.append(
                {
                    "table": name,
                    "spec_ref": tbl.spec_ref,
                    "exists": bool(files),
                    "files": len(files),
                    "rows": int(self.scan(tbl).count_rows()) if files else 0,
                    "bytes": sum(f.stat().st_size for f in files),
                    "partition_by": "/".join(tbl.partition_by) or None,
                }
            )
        return pd.DataFrame(rows)

    def transaction(self, tables: Sequence[str]) -> "_Snapshot":
        """Capture the named datasets so a failed multi-table write can roll back.

        Parquet has no transactions.  Section 14 stage 8 requires that a
        failed publish leaves nothing behind, so the engine snapshots the
        datasets it is about to touch and restores them on failure.
        """
        return _Snapshot(self, tables)


class _Snapshot:
    """Copy-on-enter, restore-on-failure guard across several datasets."""

    def __init__(self, store: ParquetStore, tables: Sequence[str]) -> None:
        self.store = store
        self.tables = list(tables)
        self._backup = store.root / ".snapshot" / uuid.uuid4().hex

    def __enter__(self) -> "_Snapshot":
        self._backup.mkdir(parents=True, exist_ok=True)
        for name in self.tables:
            source = self.store.dataset_path(name)
            if source.exists():
                shutil.copytree(source, self._backup / name)
        return self

    def __exit__(self, exc_type, exc, tb) -> Literal[False]:
        if exc_type is not None:
            for name in self.tables:
                target = self.store.dataset_path(name)
                if target.exists():
                    shutil.rmtree(target)
                saved = self._backup / name
                if saved.exists():
                    shutil.copytree(saved, target)
        shutil.rmtree(self._backup, ignore_errors=True)
        parent = self.store.root / ".snapshot"
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
        return False


def ensure(frame: pd.DataFrame, table: sch.Table, *, strict: bool = True) -> pd.DataFrame:
    """Conform a frame without writing it; useful for in-memory assertions."""
    return sch.conform(frame, table, strict=strict)


def apply_rounding(cfg_rounding: str, fn: Callable[[], Any]) -> Any:  # pragma: no cover
    """Reserved hook for a run-scoped rounding context."""
    return fn()
