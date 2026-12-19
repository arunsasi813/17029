"""The Parquet store: round trips, partitions, versions and rollback.

The user's requirement is that all backend data is stored as Parquet, so the
store is what every other part of the module depends on.  These tests pin the
behaviour the rest of the code assumes: that money survives the round trip
exactly, that a partition can be replaced without touching its neighbours,
that a stale write is refused, and that a failed multi-table write leaves
nothing behind.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from nominal_recon import schema as sch
from nominal_recon.parsers.base import money_column
from nominal_recon.storage import ParquetStore, StaleWriteError

NOW = dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc)


@pytest.fixture
def store(cfg) -> ParquetStore:
    return ParquetStore.from_config(cfg.storage)


def control(cid, subnominal, period, aed):
    return {
        "closing_control_id": cid, "nominal": "17029", "subnominal_id": subnominal,
        "period": period, "closing_aed": aed, "source_reference": "OF close",
        "source_version": "v1", "source_file_id": "manual", "source_row": 0,
        "ingested_at": NOW,
    }


def pool(lid, aed, *, subnominal="M692", period="2026-08", version=1, status="OPEN"):
    return {
        "exception_line_id": lid, "origin": "RELEASE", "release_id": "REL",
        "opening_item_id": None, "line_id": lid, "nominal": "17029",
        "subnominal_id": subnominal, "origin_period": period, "source_type": "SLP",
        "carrier": "176", "document": "DOC-A", "raw_class": "Sale",
        "normalised_class": "Sale", "approval_required": False, "signed_aed": aed,
        "billed_amount": None, "billing_currency": "AED", "entered_amount": None,
        "entered_currency": "AED", "rc": "RC", "invoice_ref": None, "status": status,
        "row_version": version, "reco_id": None, "impact_carry": False,
        "reason_codes": None, "opened_at": NOW, "updated_at": NOW,
    }


def line(lid, subnominal, period, aed):
    return {
        "line_id": lid, "run_id": "R1", "nominal": "17029",
        "subnominal_id": subnominal, "period": period, "source_type": "SLP",
        "carrier": "176", "document": "DOC-A", "document_origin": "test",
        "raw_class": "Sale", "normalised_class": "Sale", "approval_required": False,
        "entered_amount": None, "entered_currency": "AED", "charge_amount": None,
        "charge_currency": None, "billed_amount": None, "billing_currency": None,
        "generated_aed": aed, "fx_rate_applied": None, "fx_rate_record_id": None,
        "rc": None, "cost_centre": None, "of_line_id": None, "of_journal_doc": None,
        "invoice_ref": None, "invoice_match_id": None, "reason_codes": None,
        "source_line_id": lid, "source_file_id": "F1", "source_row": 0,
        "rule_version": "v1", "ingested_at": NOW,
    }


# --------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------


def test_money_survives_the_round_trip_exactly(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([
        control("C1", "M692", "2026-08", -125_075),
        control("C2", "M692", "2026-09", 1),
    ]))
    frame = store.read("closing_control").sort_values("closing_control_id")
    assert list(frame["closing_aed"]) == [Decimal("-1250.75"), Decimal("0.01")]

    scaled = store.read("closing_control", scaled=True).sort_values("closing_control_id")
    assert list(scaled["closing_aed"]) == [-125_075, 1]
    assert str(scaled["closing_aed"].dtype) == "Int64"


def test_a_missing_amount_reads_back_as_missing_and_not_as_zero(store: ParquetStore):
    """Section 13: an absent figure is Not supplied, never AED 0.00."""
    frame = pd.DataFrame([
        line("L1", "M692", "2026-08", 100),
        line("L2", "M692", "2026-08", 100),
    ])
    # A plain list holding None becomes a float column, which the schema
    # refuses; money_column is the supported way to build one.
    frame["entered_amount"] = money_column([None, 0])
    store.write("document_line", frame)
    read = store.read("document_line", scaled=True).sort_values("line_id")
    assert read.iloc[0]["entered_amount"] is pd.NA         # supplied nothing
    assert read.iloc[1]["entered_amount"] == 0             # supplied a zero


def test_a_pandas_read_parquet_can_open_the_dataset(store: ParquetStore, cfg):
    """The partition keys are strings so an ordinary reader can open them."""
    store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 1)]))
    frame = pd.read_parquet(store.dataset_path("closing_control"))
    assert frame.loc[0, "subnominal_id"] == "M692"
    assert frame.loc[0, "period"] == "2026-08"


# --------------------------------------------------------------------------
# Partitions
# --------------------------------------------------------------------------


def test_replacing_one_partition_leaves_its_neighbours_alone(store: ParquetStore):
    """document_line partitions on subnominal and period, so a rerun of one
    month replaces that month alone."""
    store.write("document_line", pd.DataFrame([
        line("L1", "M692", "2026-08", 100),
        line("L2", "M692", "2026-09", 200),
        line("L3", "M700", "2026-08", 300),
    ]))
    store.write(
        "document_line",
        pd.DataFrame([line("L9", "M692", "2026-08", 900)]),
        mode="replace_partitions",
    )
    frame = store.read("document_line", scaled=True).sort_values("line_id")
    assert list(frame["line_id"]) == ["L2", "L3", "L9"]
    assert list(frame["generated_aed"]) == [200, 300, 900]


def test_a_replace_covers_the_whole_key_where_the_table_declares_one_level(
    store: ParquetStore,
):
    """closing_control partitions on the subnominal only, so replacing it
    replaces every period of that subnominal - which is what the declared
    partitioning means, and why a caller that wants one month must say so."""
    store.write("closing_control", pd.DataFrame([
        control("C1", "M692", "2026-08", 100),
        control("C2", "M692", "2026-09", 200),
        control("C3", "M700", "2026-08", 300),
    ]))
    store.write(
        "closing_control",
        pd.DataFrame([control("C9", "M692", "2026-08", 900)]),
        mode="replace_partitions",
    )
    frame = store.read("closing_control", scaled=True).sort_values("closing_control_id")
    assert list(frame["closing_control_id"]) == ["C3", "C9"]


def test_a_filtered_read_only_touches_the_partitions_it_needs(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([
        control("C1", "M692", "2026-08", 100),
        control("C2", "M692", "2026-09", 200),
    ]))
    frame = store.read(
        "closing_control", filters=[("period", "==", "2026-09")], scaled=True
    )
    assert list(frame["closing_control_id"]) == ["C2"]


def test_deleting_a_partition_removes_only_that_partition(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([
        control("C1", "M692", "2026-08", 100),
        control("C2", "M692", "2026-09", 200),
        control("C3", "M700", "2026-08", 300),
    ]))
    store.delete_partition("closing_control", subnominal_id="M700")
    frame = store.read("closing_control").sort_values("closing_control_id")
    assert list(frame["closing_control_id"]) == ["C1", "C2"]


def test_an_overwrite_replaces_the_whole_table(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 100)]))
    store.write(
        "closing_control",
        pd.DataFrame([control("C9", "M692", "2026-12", 900)]),
        mode="overwrite",
    )
    frame = store.read("closing_control")
    assert list(frame["closing_control_id"]) == ["C9"]


# --------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------


def test_an_update_bumps_the_row_version(store: ParquetStore):
    store.write("exception_line", pd.DataFrame([pool("L1", 100)]))
    store.update_rows(
        "exception_line",
        partition={"subnominal_id": "M692"},
        key_column="exception_line_id",
        updates={"L1": {"status": "OFFSET"}},
        expected_versions={"L1": 1},
    )
    frame = store.read("exception_line", scaled=True)
    assert frame.loc[0, "status"] == "OFFSET"
    assert frame.loc[0, "row_version"] == 2


def test_a_stale_update_is_refused_and_changes_nothing(store: ParquetStore):
    store.write("exception_line", pd.DataFrame([pool("L1", 100, version=3)]))
    with pytest.raises(StaleWriteError):
        store.update_rows(
            "exception_line",
            partition={"subnominal_id": "M692"},
            key_column="exception_line_id",
            updates={"L1": {"status": "OFFSET"}},
            expected_versions={"L1": 1},
        )
    frame = store.read("exception_line", scaled=True)
    assert frame.loc[0, "status"] == "OPEN"
    assert frame.loc[0, "row_version"] == 3


def test_updating_a_row_that_is_not_there_is_refused(store: ParquetStore):
    store.write("exception_line", pd.DataFrame([pool("L1", 100)]))
    with pytest.raises(StaleWriteError):
        store.update_rows(
            "exception_line",
            partition={"subnominal_id": "M692"},
            key_column="exception_line_id",
            updates={"L-NOPE": {"status": "OFFSET"}},
        )


# --------------------------------------------------------------------------
# Rollback
# --------------------------------------------------------------------------


def test_a_failed_transaction_restores_every_table_it_touched(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 100)]))
    store.write("exception_line", pd.DataFrame([pool("L1", 100)]))

    with pytest.raises(RuntimeError):
        with store.transaction(("closing_control", "exception_line")):
            store.write(
                "closing_control",
                pd.DataFrame([control("C2", "M692", "2026-09", 200)]),
            )
            store.write("exception_line", pd.DataFrame([pool("L2", 200)]))
            raise RuntimeError("the worker stopped")

    assert list(store.read("closing_control")["closing_control_id"]) == ["C1"]
    assert list(store.read("exception_line")["exception_line_id"]) == ["L1"]


def test_a_transaction_that_succeeds_keeps_its_writes(store: ParquetStore):
    with store.transaction(("closing_control",)):
        store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 1)]))
    assert store.count("closing_control") == 1


def test_a_rollback_restores_a_table_that_did_not_exist_before(store: ParquetStore):
    assert not store.exists("closing_control")
    with pytest.raises(RuntimeError):
        with store.transaction(("closing_control",)):
            store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 1)]))
            raise RuntimeError("stop")
    assert store.count("closing_control") == 0


# --------------------------------------------------------------------------
# Building frames from row dicts
# --------------------------------------------------------------------------


def test_a_money_column_mixing_amounts_and_nulls_stays_exact():
    """The ordinary case: a released month holding both a CCD line, which has a
    billed amount, and an SLP line, which has none.  pd.DataFrame would infer
    float64 for that column and every amount in it would become a binary
    float."""
    rows = [
        {"billed_amount": None, "generated_aed": -50_000},
        {"billed_amount": 60_000_000, "generated_aed": 23_623},
    ]
    frame = sch.rows_to_frame(rows, sch.DOCUMENT_LINE)
    assert str(frame["billed_amount"].dtype) == "Int64"
    assert frame["billed_amount"].tolist() == [pd.NA, 60_000_000]
    assert frame.loc[0, "billed_amount"] is pd.NA        # missing, not 0


def test_a_money_column_of_nothing_but_nulls_is_still_an_amount_column():
    frame = sch.rows_to_frame(
        [{"billed_amount": None}, {"billed_amount": None}], sch.DOCUMENT_LINE
    )
    assert str(frame["billed_amount"].dtype) == "Int64"


def test_a_frame_built_from_rows_can_be_written(store: ParquetStore):
    rows = [
        dict(line("L1", "M692", "2026-08", 100), billed_amount=None),
        dict(line("L2", "M692", "2026-08", 200), billed_amount=60_000_000),
    ]
    store.write("document_line", sch.rows_to_frame(rows, sch.DOCUMENT_LINE))
    read = store.read("document_line", scaled=True).sort_values("line_id")
    assert read.iloc[0]["billed_amount"] is pd.NA
    assert read.iloc[1]["billed_amount"] == 60_000_000


# --------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------


def test_a_write_outside_the_declared_schema_is_refused(store: ParquetStore):
    with pytest.raises((ValueError, KeyError)):
        store.write("closing_control", pd.DataFrame([{"not_a_column": 1}]))


def test_reading_a_table_that_was_never_written_gives_the_empty_shape(store: ParquetStore):
    frame = store.read("document_line")
    assert frame.empty
    assert list(frame.columns) == [c.name for c in sch.DOCUMENT_LINE.columns]


def test_table_info_reports_what_is_on_disk(store: ParquetStore):
    store.write("closing_control", pd.DataFrame([control("C1", "M692", "2026-08", 1)]))
    info = store.table_info()
    frame = info if isinstance(info, pd.DataFrame) else pd.DataFrame(info)
    rows = {r["table"]: r for r in frame.to_dict("records")}
    assert rows["closing_control"]["rows"] == 1
    assert rows["document_line"]["rows"] == 0
