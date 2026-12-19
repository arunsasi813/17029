"""Configuration and schema: the safe defaults and the stored shapes.

Section 22 names the settings that must ship off, and section 9 forbids
binary floating point for accounting decisions.  Both are properties of the
module rather than of any one run, so they are asserted here.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pytest

from nominal_recon import schema as sch
from nominal_recon.config import ReconConfig, Subnominal
from nominal_recon.reasons import (
    BLOCK,
    CODES,
    EXTENSION_CODES,
    OPEN_DECISION_CODES,
    REGISTER,
    describe_register,
    make,
    severity_of,
)

# --------------------------------------------------------------------------
# Safe defaults
# --------------------------------------------------------------------------


def test_the_shipped_configuration_has_every_switch_off(cfg: ReconConfig):
    """Section 22: the unsafe behaviours are disabled until an owner enables them."""
    assert cfg.thresholds.auto_offset_enabled is False
    assert cfg.ccd.cross_month_enabled is False
    assert cfg.receivables_enabled is False
    assert cfg.release.corrections_enabled is False
    assert cfg.thresholds.auto_offset_horizon == "new_lines_only"


def test_the_release_tolerance_cannot_be_configured_away(cfg: ReconConfig):
    """It is a property, so no YAML key and no caller can introduce one."""
    assert cfg.release.release_tolerance_aed_scaled == 0
    with pytest.raises(AttributeError):
        cfg.release.release_tolerance_aed_scaled = 500


def test_a_subnominal_tolerance_is_not_a_release_tolerance(cfg: ReconConfig):
    """A per-subnominal review threshold never relaxes the exact tie."""
    cfg.subnominals[0].subnominal_tolerance_aed = Decimal("5.00")
    assert cfg.release.release_tolerance_aed_scaled == 0


def test_only_an_active_exception_subnominal_is_processable():
    exception = Subnominal(code="M692", type="Exception", active=True)
    credit = Subnominal(code="C100", type="Credit", active=True)
    retired = Subnominal(code="M999", type="Exception", active=False)
    assert exception.processable and exception.is_exception
    assert credit.is_exception is False and credit.processable is False
    assert retired.processable is False


def test_the_open_decisions_are_listed_rather_than_guessed(cfg: ReconConfig):
    """Section 21: unresolved decisions are surfaced, not silently defaulted."""
    decisions = cfg.open_decisions()
    assert len(decisions) >= 8
    for entry in decisions:
        assert entry["decision"] and entry["spec"] and entry["state"]


# --------------------------------------------------------------------------
# Reason codes
# --------------------------------------------------------------------------


def test_the_register_covers_the_specified_codes_and_marks_the_rest():
    """Every extension beyond section 16 is declared as one."""
    assert len(CODES) == len(REGISTER)
    assert set(EXTENSION_CODES) <= set(CODES)
    described = {d["reason_code"]: d for d in describe_register()}
    for code in EXTENSION_CODES:
        assert described[code]["spec_proposed"] is False
    for code in set(CODES) - set(EXTENSION_CODES):
        assert described[code]["spec_proposed"] is True


def test_every_reason_carries_a_next_action():
    for code, entry in REGISTER.items():
        assert entry.next_action, f"{code} has no next action"
        assert entry.description, f"{code} has no description"


def test_an_open_decision_is_flagged_as_one():
    assert set(OPEN_DECISION_CODES) == {"CCD_PARTIAL", "DOCUMENT_MISSING"}
    for code in OPEN_DECISION_CODES:
        assert REGISTER[code].open_decision is True


def test_severity_is_configurable_but_the_default_is_the_specified_one():
    assert severity_of("OF_VARIANCE") == BLOCK
    assert severity_of("OF_VARIANCE", {"OF_VARIANCE": "WARN"}) == "WARN"
    with pytest.raises(KeyError):
        severity_of("NOT_A_CODE")


def test_a_blocking_finding_says_so_and_carries_its_exposure():
    finding = make(
        "OF_VARIANCE", "the month does not tie", subnominal="M692",
        period="2026-08", exposure_aed_scaled=-1,
    )
    assert finding.blocks_release is True
    assert finding.exposure_aed == Decimal("-0.01")
    row = finding.as_row()
    assert row["reason_code"] == "OF_VARIANCE"
    assert row["severity"] == BLOCK


def test_a_downgraded_block_stops_blocking_and_the_override_is_visible():
    finding = make("OF_VARIANCE", "x", overrides={"OF_VARIANCE": "WARN"})
    assert finding.severity == "WARN"
    assert finding.blocks_release is False


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def test_every_table_names_the_section_it_comes_from():
    for table in sch.ALL_TABLES.values():
        assert table.spec_ref, f"{table.name} has no spec reference"
        assert table.description, f"{table.name} has no description"


#: The only binary floats in the schema, each a diagnostic that no accounting
#: decision reads.  Anything else of that type is a defect, so the list is
#: declared here and the test fails if the schema grows another.
ALLOWED_FLOAT_COLUMNS = {("processing_run", "duration_seconds")}


def test_no_accounting_column_is_a_binary_float():
    """Section 9: never use binary floating point for accounting decisions."""
    floats = {
        (table.name, column.name)
        for table in sch.ALL_TABLES.values()
        for column in table.columns
        if pa.types.is_floating(column.dtype)
    }
    assert floats == ALLOWED_FLOAT_COLUMNS, (
        "a binary float appeared outside the declared diagnostics: "
        f"{sorted(floats - ALLOWED_FLOAT_COLUMNS)}"
    )


def test_every_amount_column_is_an_exact_decimal():
    """A column that holds money is decimal128, whatever its name suggests."""
    money = (sch.AMOUNT_AED, sch.AMOUNT_SOURCE, sch.RATE)
    #: Named like money but deliberately not money: a version label, and the
    #: offending text of a rejected row, which is kept exactly as written
    #: precisely because it would not parse as a number.
    not_money = {"row_version", "row_version_at_commit", "raw_value"}
    found = 0
    for table in sch.ALL_TABLES.values():
        for column in table.columns:
            name = column.name
            looks_like_money = (
                name.endswith("_aed")
                or name.endswith("_amount")
                or name.endswith("_signed")
                or name.endswith("_value")
                or name.startswith("rate_to")
            )
            if looks_like_money and name not in not_money:
                found += 1
                assert column.dtype in money, (
                    f"{table.name}.{name} looks like money but is {column.dtype}"
                )
    assert found > 20, "the money-column check matched almost nothing"


def test_a_float_amount_is_refused_outright():
    frame = pd.DataFrame([{
        "closing_control_id": "C1", "nominal": "17029", "subnominal_id": "M692",
        "period": "2026-08", "closing_aed": 800.00,          # a binary float
        "source_reference": "x", "source_version": "v1",
        "source_file_id": "f", "source_row": 0,
        "ingested_at": pd.Timestamp.now(tz="UTC"),
    }])
    with pytest.raises(TypeError, match="never a binary float"):
        sch.conform(frame, sch.CLOSING_CONTROL)


def test_an_integer_amount_is_taken_as_already_scaled():
    frame = pd.DataFrame([{
        "closing_control_id": "C1", "nominal": "17029", "subnominal_id": "M692",
        "period": "2026-08", "closing_aed": 80000,
        "source_reference": "x", "source_version": "v1",
        "source_file_id": "f", "source_row": 0,
        "ingested_at": pd.Timestamp.now(tz="UTC"),
    }])
    table = sch.to_arrow(sch.conform(frame, sch.CLOSING_CONTROL), sch.CLOSING_CONTROL)
    assert table.column("closing_aed")[0].as_py() == Decimal("800.00")


def test_a_required_column_cannot_be_null():
    frame = pd.DataFrame([{
        "closing_control_id": None, "nominal": "17029", "subnominal_id": "M692",
        "period": "2026-08", "closing_aed": 80000,
        "source_reference": "x", "source_version": "v1",
        "source_file_id": "f", "source_row": 0,
        "ingested_at": pd.Timestamp.now(tz="UTC"),
    }])
    with pytest.raises(ValueError, match="required"):
        sch.conform(frame, sch.CLOSING_CONTROL)


def test_every_partition_key_is_a_string():
    """An integer partition key reads back as a dictionary array pandas cannot
    convert, so every key is declared as text."""
    for table in sch.ALL_TABLES.values():
        for key in table.partition_by:
            column = {c.name: c for c in table.columns}[key]
            assert column.dtype == pa.string(), (
                f"{table.name} partitions on a non-string {key}"
            )
            assert column.required, f"{table.name}.{key} partitions on a nullable column"


def test_an_empty_frame_still_has_the_full_shape():
    frame = sch.empty_frame(sch.DOCUMENT_LINE)
    assert list(frame.columns) == [c.name for c in sch.DOCUMENT_LINE.columns]
    assert frame.empty


def test_the_glossary_and_describe_agree_with_the_tables():
    described = sch.describe()
    assert set(described["table"]) == set(sch.ALL_TABLES)
    assert sch.GLOSSARY, "the glossary is empty"

    # Every column a reviewer can see is described somewhere: the column's own
    # text, or the glossary for one that means the same in every table.
    undescribed = described.loc[described["description"] == ""]
    assert undescribed.empty, (
        f"{len(undescribed)} column(s) have no description: "
        + ", ".join(f"{r.table}.{r.column}" for r in undescribed.itertuples())
    )
