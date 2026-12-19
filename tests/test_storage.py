"""The Parquet backend: layout, typing, partitions and the run registry."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pyarrow.parquet as pq
import pytest

from nominal_recon import schema as sch
from nominal_recon.storage import ParquetStore, StorageError
from tests.conftest import entries, entry


def _frame():
    return entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1", posted="2026-01-05"),
        entry("source", 100.00, doc="S1", ref="PAY-1", posted="2026-01-05"),
        entry("gl", 250.00, doc="G2", ref="PAY-2", posted="2026-02-05"),
    )


# --------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------


def test_everything_is_written_as_parquet(store):
    store.write(sch.ENTRIES, _frame())
    files = list(store.root.rglob("*"))
    data_files = [f for f in files if f.is_file()]
    assert data_files, "nothing was written"
    assert all(f.suffix == ".parquet" for f in data_files), (
        f"non-Parquet files in the backend: {[f.name for f in data_files if f.suffix != '.parquet']}"
    )


def test_every_dataset_opens_with_plain_pandas(store, cfg):
    """The backend must be readable by anything, not just this package.

    Partition keys have to stay string-typed for that: an integer key comes
    back as a dictionary array that pandas.read_parquet cannot convert.
    """
    from datetime import date

    from nominal_recon.reconcile import run_reconciliation

    store.write(sch.ENTRIES, _frame())
    run_reconciliation(store, cfg, as_of=date(2026, 4, 30))

    for name in sch.ALL_TABLES:
        if not store.exists(name):
            continue
        frame = pd.read_parquet(store.dataset_path(name))
        assert len(frame) > 0, name
        for key in sch.ALL_TABLES[name].partition_by:
            assert key in frame.columns, f"{name} lost its partition key {key}"


def test_entries_round_trip_with_their_types(store):
    store.write(sch.ENTRIES, _frame())
    out = store.read(sch.ENTRIES)

    assert len(out) == 3
    assert set(out.columns) == set(sch.ENTRIES.column_names)
    assert out["amount_minor"].dtype.kind == "i"
    assert out["amount_base"].dtype.kind == "f"
    assert pd.api.types.is_datetime64_any_dtype(out["posting_date"])
    assert sorted(out["amount_base"]) == [100.0, 100.0, 250.0]


def test_the_dataset_is_partitioned_as_declared(store):
    store.write(sch.ENTRIES, _frame())
    partitions = {
        p.relative_to(store.dataset_path(sch.ENTRIES)).parts[:2]
        for p in store.dataset_path(sch.ENTRIES).rglob("*.parquet")
    }
    assert ("period=2026-01", "side=gl") in partitions
    assert ("period=2026-02", "side=gl") in partitions


def test_partition_filters_are_pushed_down(store):
    store.write(sch.ENTRIES, _frame())
    january = store.read_entries(period_from="2026-01", period_to="2026-01")
    assert len(january) == 2
    assert set(january["period"]) == {"2026-01"}

    gl_only = store.read_entries(sides=["gl"])
    assert set(gl_only["side"]) == {"gl"}


def test_reading_a_missing_dataset_returns_an_empty_typed_frame(store):
    out = store.read(sch.RECON_BREAKS)
    assert out.empty
    assert list(out.columns) == sch.RECON_BREAKS.column_names


def test_the_written_file_carries_the_declared_arrow_schema(store):
    store.write(sch.ENTRIES, _frame())
    path = next(store.dataset_path(sch.ENTRIES).rglob("*.parquet"))
    stored = pq.read_schema(path)
    # Partition columns live in the directory names, not the file.
    for column in sch.ENTRIES.columns:
        if column.name in sch.ENTRIES.partition_by:
            continue
        assert stored.field(column.name).type == column.dtype, column.name


# --------------------------------------------------------------------------
# Write modes
# --------------------------------------------------------------------------


def test_append_adds_rows_without_losing_the_existing_ones(store):
    store.write(sch.ENTRIES, _frame())
    extra = entries(entry("source", 250.00, doc="S2", ref="PAY-2", posted="2026-02-05"))
    store.write(sch.ENTRIES, extra, mode="append")
    assert len(store.read(sch.ENTRIES)) == 4


def test_replace_partitions_only_touches_the_partitions_in_the_new_data(store):
    store.write(sch.ENTRIES, _frame())
    replacement = entries(
        entry("gl", 999.00, doc="G9", ref="PAY-9", posted="2026-01-20"),
    )
    store.write(sch.ENTRIES, replacement, mode="replace_partitions")

    out = store.read(sch.ENTRIES)
    january_gl = out[(out["period"] == "2026-01") & (out["side"] == "gl")]
    assert january_gl["amount_base"].tolist() == [999.00], "the partition was not replaced"
    assert len(out[out["period"] == "2026-02"]) == 1, "an untouched partition was lost"
    assert len(out[(out["period"] == "2026-01") & (out["side"] == "source")]) == 1


def test_overwrite_clears_the_whole_dataset(store):
    store.write(sch.ENTRIES, _frame())
    store.write(
        sch.ENTRIES,
        entries(entry("gl", 1.00, doc="G1", ref="PAY-1", posted="2026-03-01")),
        mode="overwrite",
    )
    assert len(store.read(sch.ENTRIES)) == 1


def test_writing_nothing_is_a_no_op(store):
    assert store.write(sch.ENTRIES, sch.empty_frame(sch.ENTRIES)) == 0
    assert not store.exists(sch.ENTRIES)


def test_no_staging_directory_is_left_behind(store):
    store.write(sch.ENTRIES, _frame())
    assert not (store.root / ".staging").exists()


def test_delete_partition_removes_just_that_slice(store):
    store.write(sch.ENTRIES, _frame())
    assert store.delete_partition(sch.ENTRIES, period="2026-02") is True
    assert set(store.read(sch.ENTRIES)["period"]) == {"2026-01"}
    assert store.delete_partition(sch.ENTRIES, period="2027-01") is False


def test_delete_partition_rejects_a_non_partition_key(store):
    store.write(sch.ENTRIES, _frame())
    with pytest.raises(StorageError, match="not partition keys"):
        store.delete_partition(sch.ENTRIES, subnominal="17029.100")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def test_a_missing_required_column_is_refused(store):
    frame = _frame().drop(columns=["amount_minor"])
    with pytest.raises(ValueError, match="amount_minor"):
        store.write(sch.ENTRIES, frame)


def test_a_null_in_a_required_column_is_refused(store):
    frame = _frame()
    frame.loc[0, "subnominal"] = None
    with pytest.raises(ValueError, match="required but has"):
        store.write(sch.ENTRIES, frame)


def test_extra_columns_are_dropped_rather_than_stored(store):
    frame = _frame()
    frame["not_in_the_schema"] = "x"
    store.write(sch.ENTRIES, frame)
    assert "not_in_the_schema" not in store.read(sch.ENTRIES).columns


def test_an_unknown_table_name_is_refused(store):
    with pytest.raises(StorageError, match="unknown table"):
        store.read("no_such_table")


# --------------------------------------------------------------------------
# Run registry
# --------------------------------------------------------------------------


def _run_row(run_id: str, started: datetime) -> dict:
    return {
        "run_id": run_id,
        "nominal": "17029",
        "as_of_date": date(2026, 3, 31),
        "started_at": started,
        "status": "COMPLETED",
        "difference": 1.23,
    }


def test_runs_are_registered_newest_first(store):
    store.register_run(_run_row("r1", datetime(2026, 4, 1, 9, 0)))
    store.register_run(_run_row("r2", datetime(2026, 4, 2, 9, 0)))
    assert store.runs()["run_id"].tolist() == ["r2", "r1"]
    assert store.latest_run_id() == "r2"


def test_registering_the_same_run_twice_replaces_it(store):
    store.register_run(_run_row("r1", datetime(2026, 4, 1, 9, 0)))
    row = _run_row("r1", datetime(2026, 4, 1, 9, 0))
    row["difference"] = 99.99
    store.register_run(row)

    runs = store.runs()
    assert len(runs) == 1
    assert runs.iloc[0]["difference"] == pytest.approx(99.99)


def test_register_run_requires_a_run_id(store):
    with pytest.raises(StorageError, match="requires a run_id"):
        store.register_run({"nominal": "17029"})


def test_prune_keeps_the_most_recent_runs(store):
    for index in range(5):
        store.register_run(_run_row(f"r{index}", datetime(2026, 4, index + 1, 9, 0)))
    dropped = store.prune_runs(keep=2)
    assert sorted(dropped) == ["r0", "r1", "r2"]
    assert store.runs()["run_id"].tolist() == ["r4", "r3"]


def test_table_info_reports_what_is_on_disk(store):
    store.write(sch.ENTRIES, _frame())
    info = store.table_info().set_index("table")
    assert info.loc["entries", "rows"] == 3
    assert info.loc["entries", "bytes"] > 0
    assert bool(info.loc["entries", "exists"]) is True
    assert bool(info.loc["recon_breaks", "exists"]) is False


def test_the_store_can_be_built_from_configuration(cfg):
    built = ParquetStore.from_config(cfg.storage)
    assert built.root == cfg.storage.root_path
    assert built.compression == "snappy"
