"""The canonical schemas and the conforming helpers."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pyarrow as pa
import pytest

from nominal_recon import schema as sch


def test_every_table_declares_an_arrow_schema():
    for name, table in sch.ALL_TABLES.items():
        assert isinstance(table.arrow_schema, pa.Schema), name
        assert len(table.arrow_schema) == len(table.columns)
        assert len(set(table.column_names)) == len(table.columns), f"{name} has a duplicate column"


def test_partition_keys_are_real_required_columns():
    for name, table in sch.ALL_TABLES.items():
        for key in table.partition_by:
            column = table.column(key)
            assert column.required, f"{name}: partition key {key} must be required"


def test_conform_adds_missing_optional_columns_as_nulls():
    frame = pd.DataFrame({"run_id": ["r1"], "break_id": ["b1"], "break_type": ["DUPLICATE"],
                          "break_level": ["DOCUMENT"]})
    out = sch.conform(frame, sch.RECON_BREAKS)
    assert list(out.columns) == sch.RECON_BREAKS.column_names
    assert out["counterparty"].isna().all()


def test_conform_drops_columns_that_are_not_in_the_schema():
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "break_id": ["b1"],
            "break_type": ["DUPLICATE"],
            "break_level": ["DOCUMENT"],
            "invented": ["x"],
        }
    )
    assert "invented" not in sch.conform(frame, sch.RECON_BREAKS).columns


def test_conform_raises_on_a_missing_required_column():
    with pytest.raises(ValueError, match="required column"):
        sch.conform(pd.DataFrame({"break_id": ["b1"]}), sch.RECON_BREAKS)


def test_conform_raises_on_a_null_in_a_required_column():
    frame = pd.DataFrame(
        {
            "run_id": [None],
            "break_id": ["b1"],
            "break_type": ["DUPLICATE"],
            "break_level": ["DOCUMENT"],
        }
    )
    with pytest.raises(ValueError, match="required but has"):
        sch.conform(frame, sch.RECON_BREAKS)


@pytest.mark.parametrize(
    "raw,expected",
    [("true", True), ("Y", True), ("no", False), ("0", False), (True, True), (None, None)],
)
def test_boolean_coercion_accepts_what_extracts_actually_contain(raw, expected):
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "nominal": ["17029"],
            "subnominal": ["17029.100"],
            "period": ["2026-01"],
            "status": ["BALANCED"],
            "proof_ok": [raw],
        }
    )
    out = sch.conform(frame, sch.RECON_SUBNOMINAL)
    value = out["proof_ok"].iloc[0]
    if expected is None:
        assert pd.isna(value)
    else:
        assert bool(value) is expected


def test_numeric_coercion_handles_text_and_blanks():
    frame = pd.DataFrame(
        {
            "run_id": ["r1", "r1"],
            "nominal": ["17029", "17029"],
            "subnominal": ["17029.100", "17029.100"],
            "period": ["2026-01", "2026-01"],
            "status": ["BREAK", "BREAK"],
            "gl_amount_base": ["1234.56", ""],
            "gl_entry_count": ["3", None],
        }
    )
    out = sch.conform(frame, sch.RECON_SUBNOMINAL)
    assert out["gl_amount_base"].iloc[0] == pytest.approx(1234.56)
    assert pd.isna(out["gl_amount_base"].iloc[1])
    assert out["gl_entry_count"].iloc[0] == 3


def test_dates_are_truncated_to_the_day():
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "break_id": ["b1"],
            "break_type": ["DUPLICATE"],
            "break_level": ["DOCUMENT"],
            "posting_date": [datetime(2026, 1, 5, 14, 30)],
        }
    )
    out = sch.conform(frame, sch.RECON_BREAKS)
    assert out["posting_date"].iloc[0] == pd.Timestamp("2026-01-05")


def test_to_arrow_produces_the_declared_types():
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "break_id": ["b1"],
            "break_type": ["DUPLICATE"],
            "break_level": ["DOCUMENT"],
            "break_amount": [12.5],
            "age_days": [31],
            "posting_date": ["2026-01-05"],
        }
    )
    table = sch.to_arrow(frame, sch.RECON_BREAKS)
    assert table.schema.field("break_amount").type == pa.float64()
    assert table.schema.field("age_days").type == pa.int32()
    assert table.schema.field("posting_date").type == pa.date32()
    assert table.num_rows == 1


def test_an_empty_frame_still_has_the_full_shape():
    frame = sch.empty_frame(sch.ENTRIES)
    assert frame.empty
    assert list(frame.columns) == sch.ENTRIES.column_names


def test_the_data_dictionary_covers_every_column():
    described = sch.describe()
    expected = sum(len(t.columns) for t in sch.ALL_TABLES.values())
    assert len(described) == expected
    undescribed = described[described["description"].str.len() == 0]
    assert undescribed.empty, (
        "every column needs a description: "
        f"{undescribed[['table', 'column']].to_dict('records')}"
    )


def test_a_text_flag_column_is_interpreted_not_rejected():
    """Extracts carry reversal flags as text; conforming must cope."""
    frame = pd.DataFrame(
        {
            "entry_id": ["e1", "e2", "e3"],
            "side": ["gl"] * 3,
            "source_name": ["f"] * 3,
            "nominal": ["17029"] * 3,
            "subnominal": ["17029.100"] * 3,
            "document_number": ["D1", "D2", "D3"],
            "posting_date": ["2026-01-05"] * 3,
            "fiscal_year": [2026] * 3,
            "period": ["2026-01"] * 3,
            "amount": [1.0, 2.0, 3.0],
            "amount_minor": [100, 200, 300],
            "batch_id": ["b"] * 3,
            "ingested_at": [datetime(2026, 2, 1)] * 3,
            "is_reversal": ["Y", "N", ""],
        }
    )
    out = sch.conform(frame, sch.ENTRIES)
    assert bool(out["is_reversal"].iloc[0]) is True
    assert bool(out["is_reversal"].iloc[1]) is False
    assert pd.isna(out["is_reversal"].iloc[2])


def test_an_uninterpretable_flag_is_reported_rather_than_guessed():
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "nominal": ["17029"],
            "subnominal": ["17029.100"],
            "period": ["2026-01"],
            "status": ["BREAK"],
            "proof_ok": ["maybe"],
        }
    )
    with pytest.raises(ValueError, match="true/false flag"):
        sch.conform(frame, sch.RECON_SUBNOMINAL)
