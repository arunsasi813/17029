"""Parquet backend for the reconciliation.

All persisted state is Parquet.  There is no database, no CSV and no pickle
in the backend; CSV/Excel only ever appear as inbound source files or as
human-facing report exports.

Layout under ``storage.root``::

    data/
      entries/            fiscal_year=/period=/side=/part-*.parquet
      recon_documents/    run_id=/part-*.parquet
      recon_matches/      run_id=/part-*.parquet
      recon_subnominal/   run_id=/part-*.parquet
      recon_breaks/       run_id=/part-*.parquet
      runs/               part-*.parquet

Writes are staged into a sibling ``.staging`` directory and promoted with an
atomic rename, so a crashed run never leaves a half written partition behind.
"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import schema as sch
from .config import StorageConfig

WriteMode = Literal["append", "overwrite", "replace_partitions"]


class StorageError(RuntimeError):
    """Raised when the Parquet backend cannot satisfy a request."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ParquetStore:
    """A thin, typed wrapper over a directory of Parquet datasets."""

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

    # -- construction ----------------------------------------------------
    @classmethod
    def from_config(cls, cfg: StorageConfig) -> "ParquetStore":
        return cls(
            cfg.root_path,
            compression=cfg.compression,
            row_group_size=cfg.row_group_size,
        )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"ParquetStore(root={str(self.root)!r}, compression={self.compression!r})"

    # -- paths -----------------------------------------------------------
    def _table(self, table: sch.Table | str) -> sch.Table:
        if isinstance(table, sch.Table):
            return table
        try:
            return sch.ALL_TABLES[table]
        except KeyError as exc:  # pragma: no cover - programmer error
            raise StorageError(f"unknown table {table!r}") from exc

    def dataset_path(self, table: sch.Table | str) -> Path:
        return self.root / self._table(table).name

    def _staging_path(self, table: sch.Table) -> Path:
        return self.root / ".staging" / f"{table.name}-{uuid.uuid4().hex}"

    def _partitioning(self, table: sch.Table) -> ds.Partitioning | None:
        if not table.partition_by:
            return None
        fields = [table.column(name).field.with_nullable(False) for name in table.partition_by]
        return ds.partitioning(pa.schema(fields), flavor="hive")

    def exists(self, table: sch.Table | str) -> bool:
        path = self.dataset_path(table)
        return path.exists() and any(path.rglob("*.parquet"))

    # -- writing ---------------------------------------------------------
    def write(
        self,
        table: sch.Table | str,
        df: pd.DataFrame,
        *,
        mode: WriteMode = "append",
        strict: bool = True,
    ) -> int:
        """Write ``df`` to ``table``; returns the number of rows written.

        ``append``              add files alongside whatever is there.
        ``replace_partitions``  drop only the partitions present in ``df``.
        ``overwrite``           drop the whole dataset first.
        """
        tbl = self._table(table)
        target = self.dataset_path(tbl)

        if df is None or len(df) == 0:
            if mode == "overwrite" and target.exists():
                shutil.rmtree(target)
            return 0

        arrow = sch.to_arrow(df, tbl, strict=strict)

        if mode == "overwrite" and target.exists():
            shutil.rmtree(target)
        elif mode == "replace_partitions" and tbl.partition_by and target.exists():
            for keys in self._partition_keys(arrow, tbl):
                self.delete_partition(tbl, **keys)

        staging = self._staging_path(tbl)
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
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            stage_root = self.root / ".staging"
            if stage_root.exists() and not any(stage_root.iterdir()):
                stage_root.rmdir()
        return int(len(arrow))

    @staticmethod
    def _partition_keys(arrow: pa.Table, table: sch.Table) -> list[dict[str, Any]]:
        cols = list(table.partition_by)
        frame = arrow.select(cols).to_pandas().drop_duplicates()
        return frame.to_dict("records")

    @staticmethod
    def _promote(staging: Path, target: Path) -> None:
        """Move freshly written files from staging into the live dataset."""
        target.mkdir(parents=True, exist_ok=True)
        for src in sorted(staging.rglob("*.parquet")):
            rel = src.relative_to(staging)
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dest)

    def delete_partition(self, table: sch.Table | str, **keys: Any) -> bool:
        """Remove one partition directory; returns True when something went."""
        tbl = self._table(table)
        if not tbl.partition_by:
            raise StorageError(f"table {tbl.name!r} is not partitioned")
        missing = set(keys) - set(tbl.partition_by)
        if missing:
            raise StorageError(f"{tbl.name}: not partition keys: {sorted(missing)}")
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

    # -- reading ---------------------------------------------------------
    def read(
        self,
        table: sch.Table | str,
        *,
        columns: Sequence[str] | None = None,
        filters: Any = None,
    ) -> pd.DataFrame:
        """Read a dataset into pandas, applying partition and row filters."""
        tbl = self._table(table)
        if not self.exists(tbl):
            frame = sch.empty_frame(tbl)
            return frame[list(columns)] if columns else frame

        dataset = ds.dataset(
            self.dataset_path(tbl),
            format="parquet",
            partitioning=self._partitioning(tbl),
            schema=None,
        )
        expression = self._to_expression(filters)
        arrow = dataset.to_table(columns=list(columns) if columns else None, filter=expression)
        frame = arrow.to_pandas(date_as_object=False)
        if columns is None:
            ordered = [c for c in tbl.column_names if c in frame.columns]
            frame = frame[ordered]
        return frame.reset_index(drop=True)

    @staticmethod
    def _to_expression(filters: Any):
        if filters is None:
            return None
        if isinstance(filters, ds.Expression):
            return filters
        if isinstance(filters, (list, tuple)):
            return pq.filters_to_expression(list(filters))
        raise StorageError(f"unsupported filter type {type(filters).__name__}")

    def scan(self, table: sch.Table | str) -> ds.Dataset:
        """The raw Arrow dataset, for callers that want to stream."""
        tbl = self._table(table)
        if not self.exists(tbl):
            raise StorageError(f"dataset {tbl.name!r} does not exist under {self.root}")
        return ds.dataset(
            self.dataset_path(tbl), format="parquet", partitioning=self._partitioning(tbl)
        )

    # -- entries convenience ---------------------------------------------
    def read_entries(
        self,
        *,
        nominal: str | None = None,
        period_from: str | None = None,
        period_to: str | None = None,
        sides: Iterable[str] | None = None,
        subnominals: Iterable[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Read canonical entries with the usual reconciliation filters."""
        clauses: list[tuple[str, str, Any]] = []
        if nominal:
            clauses.append(("nominal", "=", nominal))
        if period_from:
            clauses.append(("period", ">=", period_from))
        if period_to:
            clauses.append(("period", "<=", period_to))
        if sides:
            clauses.append(("side", "in", list(sides)))
        if subnominals:
            clauses.append(("subnominal", "in", list(subnominals)))
        return self.read(sch.ENTRIES, columns=columns, filters=clauses or None)

    def entry_count(self) -> int:
        if not self.exists(sch.ENTRIES):
            return 0
        return int(self.scan(sch.ENTRIES).count_rows())

    # -- run registry ------------------------------------------------------
    def register_run(self, row: dict[str, Any]) -> None:
        """Append (or replace) one row in the run registry."""
        run_id = row.get("run_id")
        if not run_id:
            raise StorageError("register_run requires a run_id")
        existing = self.read(sch.RUNS)
        if len(existing) and (existing["run_id"] == run_id).any():
            existing = existing[existing["run_id"] != run_id]
            frame = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
            self.write(sch.RUNS, frame, mode="overwrite")
        else:
            self.write(sch.RUNS, pd.DataFrame([row]), mode="append")

    def runs(self, limit: int | None = None) -> pd.DataFrame:
        frame = self.read(sch.RUNS)
        if len(frame):
            frame = frame.sort_values("started_at", ascending=False).reset_index(drop=True)
        return frame.head(limit) if limit else frame

    def latest_run_id(self) -> str | None:
        frame = self.runs(limit=1)
        return None if frame.empty else str(frame.loc[0, "run_id"])

    def run_outputs(self, run_id: str) -> dict[str, pd.DataFrame]:
        """Every output table for one run."""
        return {
            name: self.read(name, filters=[("run_id", "=", run_id)])
            for name in ("recon_subnominal", "recon_documents", "recon_matches", "recon_breaks")
        }

    def delete_run(self, run_id: str) -> None:
        for name in ("recon_subnominal", "recon_documents", "recon_matches", "recon_breaks"):
            self.delete_partition(name, run_id=run_id)
        runs = self.read(sch.RUNS)
        if len(runs):
            self.write(sch.RUNS, runs[runs["run_id"] != run_id], mode="overwrite")

    def prune_runs(self, keep: int) -> list[str]:
        """Delete all but the ``keep`` most recent runs; returns what went."""
        frame = self.runs()
        if len(frame) <= keep:
            return []
        dropped = [str(r) for r in frame["run_id"].iloc[keep:]]
        for run_id in dropped:
            self.delete_run(run_id)
        return dropped

    # -- introspection -----------------------------------------------------
    def table_info(self) -> pd.DataFrame:
        """Row counts, file counts and on-disk size per dataset."""
        rows = []
        for name, tbl in sch.ALL_TABLES.items():
            path = self.dataset_path(tbl)
            files = sorted(path.rglob("*.parquet")) if path.exists() else []
            rows.append(
                {
                    "table": name,
                    "path": str(path),
                    "exists": bool(files),
                    "files": len(files),
                    "rows": int(self.scan(tbl).count_rows()) if files else 0,
                    "bytes": sum(f.stat().st_size for f in files),
                    "partition_by": "/".join(tbl.partition_by) or None,
                }
            )
        return pd.DataFrame(rows)
