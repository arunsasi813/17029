"""End-to-end reconciliation, break classification and the proof.

The central invariant: for every (subnominal, period) the signed document
breaks must add back to the balance difference exactly.  If that ever fails
the reconciliation is not provable, so it is asserted on hand-built cases,
on the shipped demo data and on randomised data.
"""

from __future__ import annotations

import random
from datetime import date

import pandas as pd
import pytest

from nominal_recon import schema as sch
from nominal_recon.breaks import age_bucket, severity
from nominal_recon.ingest import ingest_frame
from nominal_recon.reconcile import (
    ReconciliationError,
    load_result,
    run_reconciliation,
)
from nominal_recon.sampledata import build_sample_frames
from tests.conftest import entries, entry

AS_OF = date(2026, 4, 30)


def _seed(store, frame):
    store.write(sch.ENTRIES, frame)


def _run(store, cfg, **kwargs):
    kwargs.setdefault("as_of", AS_OF)
    return run_reconciliation(store, cfg, **kwargs)


def assert_proof_holds(result):
    """Every subnominal-period difference must be fully explained."""
    subs = result.subnominal
    assert not subs.empty
    assert subs["proof_ok"].all(), subs.loc[
        ~subs["proof_ok"],
        ["subnominal", "period", "difference", "proof_difference"],
    ].to_string()

    doc_breaks = result.document_breaks
    for (sub, period), row in subs.set_index(["subnominal", "period"]).iterrows():
        explained = 0.0
        if not doc_breaks.empty:
            slice_ = doc_breaks[
                (doc_breaks["subnominal"] == sub) & (doc_breaks["period"] == period)
            ]
            explained = float(slice_["break_amount"].sum())
        assert round(float(row["difference"]), 2) == pytest.approx(
            round(explained, 2), abs=0.005
        ), f"{sub} {period}: difference {row['difference']} vs breaks {explained}"


# --------------------------------------------------------------------------
# Break classification
# --------------------------------------------------------------------------


def test_a_clean_reconciliation_has_no_breaks(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 100.00, doc="G1", ref="PAY-1"),
            entry("source", 100.00, doc="S1", ref="PAY-1"),
        ),
    )
    result = _run(store, cfg)

    assert result.difference == 0.0
    assert result.breaks.empty
    assert result.subnominal["status"].tolist() == ["BALANCED"]
    assert result.proof_ok


def test_an_item_only_on_the_ledger_is_missing_in_source(store, cfg):
    _seed(store, entries(entry("gl", 486.20, doc="G1", ref="EXP-1")))
    _seed(
        store,
        entries(entry("source", 486.20, doc="S1", ref="OTHER-1", sub="17029.200")),
    )
    result = _run(store, cfg)

    kinds = set(result.breaks["break_type"])
    assert "MISSING_IN_SOURCE" in kinds
    assert "MISSING_IN_GL" in kinds
    assert_proof_holds(result)


def test_an_amount_difference_is_one_break_not_two(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 1_250.00, doc="G1", ref="PAY-1"),
            entry("source", 1_205.00, doc="S1", ref="PAY-1"),
        ),
    )
    result = _run(store, cfg)

    assert result.breaks["break_type"].tolist() == ["AMOUNT_DIFFERENCE"]
    assert result.breaks.iloc[0]["break_amount"] == pytest.approx(45.00)
    assert_proof_holds(result)


def test_a_cross_period_match_raises_a_timing_break_in_each_period(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 7_410.00, doc="G1", ref="PENSION", posted="2026-01-29"),
            entry("source", 7_410.00, doc="S1", ref="PENSION", posted="2026-02-03"),
        ),
    )
    result = _run(store, cfg)

    timing = result.breaks[result.breaks["break_type"] == "TIMING_DIFFERENCE"]
    assert len(timing) == 2
    assert set(timing["period"]) == {"2026-01", "2026-02"}
    assert timing["break_amount"].sum() == pytest.approx(0.0)
    # Each period shows the gross item even though they net to nil overall.
    assert result.subnominal.set_index("period").loc["2026-01", "difference"] == pytest.approx(
        7_410.00
    )
    assert_proof_holds(result)


def test_the_same_item_under_two_subnominals_is_a_subnominal_mismatch(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 2_640.00, sub="17029.100", doc="G1", ref="PAY-1"),
            entry("source", 2_640.00, sub="17029.200", doc="S1", ref="PAY-1"),
        ),
    )
    result = _run(store, cfg)

    assert set(result.breaks["break_type"]) == {"SUBNOMINAL_MISMATCH"}
    assert set(result.breaks["subnominal"]) == {"17029.100", "17029.200"}
    assert result.breaks["break_amount"].sum() == pytest.approx(0.0)
    assert_proof_holds(result)


def test_a_double_posting_on_one_side_is_a_duplicate(store, cfg):
    _seed(
        store,
        entries(
            entry("source", 742.10, doc="S1", line="1", ref="EXP-1"),
            entry("source", 742.10, doc="S1", line="2", ref="EXP-1"),
            entry("gl", 500.00, doc="G1", ref="OTHER-1"),
        ),
    )
    result = _run(store, cfg)

    duplicates = result.breaks[result.breaks["break_type"] == "DUPLICATE"]
    assert len(duplicates) == 2
    assert_proof_holds(result)


def test_breaks_carry_ageing_severity_and_a_narrative(store, cfg):
    _seed(store, entries(entry("gl", 50_000.00, doc="G1", ref="PAY-1", posted="2026-01-05")))
    _seed(store, entries(entry("source", 1.00, doc="S1", ref="PAY-9", sub="17029.200")))
    result = _run(store, cfg)

    row = result.breaks.iloc[0]
    assert row["age_days"] == (AS_OF - date(2026, 1, 5)).days
    assert row["age_bucket"] == "91-180"
    assert row["severity"] == "HIGH"
    assert row["explanation"]
    assert row["owner"] == "Team A"
    assert row["subnominal_name"] == "Alpha"


# --------------------------------------------------------------------------
# Subnominal level
# --------------------------------------------------------------------------


def test_a_difference_inside_tolerance_is_not_a_break(store, cfg):
    cfg.tolerances.subnominal_abs = 1.00
    _seed(
        store,
        entries(
            entry("gl", 100.50, doc="G1", ref="PAY-1"),
            entry("source", 100.00, doc="S1", ref="PAY-2", posted="2026-01-25"),
        ),
    )
    result = _run(store, cfg)
    assert result.subnominal.iloc[0]["status"] == "WITHIN_TOLERANCE"


def test_a_per_subnominal_tolerance_overrides_the_default(store, cfg):
    cfg.subnominals[0].tolerance = 0.0
    _seed(
        store,
        entries(
            entry("gl", 100.50, doc="G1", ref="PAY-1"),
            entry("source", 100.00, doc="S1", ref="PAY-2", posted="2026-01-25"),
        ),
    )
    result = _run(store, cfg)
    assert result.subnominal.iloc[0]["status"] == "BREAK"


def test_each_subnominal_and_period_is_reported_once(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 10.00, sub="17029.100", doc="G1", ref="A-1", posted="2026-01-05"),
            entry("gl", 20.00, sub="17029.200", doc="G2", ref="B-1", posted="2026-01-06"),
            entry("source", 10.00, sub="17029.100", doc="S1", ref="A-1", posted="2026-01-05"),
            entry("source", 20.00, sub="17029.200", doc="S2", ref="B-1", posted="2026-02-06"),
        ),
    )
    result = _run(store, cfg)
    assert not result.subnominal.duplicated(["subnominal", "period"]).any()


def test_activity_on_an_inactive_subnominal_is_flagged_without_value(store, cfg):
    cfg.subnominals[1].active = False
    _seed(
        store,
        entries(
            entry("gl", 315.00, sub="17029.200", doc="G1", ref="LEG-1"),
            entry("source", 315.00, sub="17029.200", doc="S1", ref="LEG-1"),
        ),
    )
    result = _run(store, cfg)

    advisory = result.breaks[result.breaks["break_type"] == "POSTING_TO_INACTIVE"]
    assert len(advisory) == 1
    assert advisory.iloc[0]["break_amount"] == 0.0
    assert_proof_holds(result)


def test_a_suspense_that_should_clear_is_flagged(store, cfg):
    cfg.subnominals[0].expect_zero = True
    _seed(
        store,
        entries(
            entry("gl", 4_250.00, doc="G1", ref="SUSP-1"),
            entry("source", 4_250.00, doc="S1", ref="SUSP-1"),
        ),
    )
    result = _run(store, cfg)
    assert "EXPECTED_ZERO_BALANCE" in set(result.breaks["break_type"])


def test_activity_on_an_unknown_subnominal_is_flagged(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 612.40, sub="17029.777", doc="G1", ref="UNK-1"),
            entry("source", 612.40, sub="17029.777", doc="S1", ref="UNK-1"),
        ),
    )
    result = _run(store, cfg)
    assert "UNKNOWN_SUBNOMINAL" in set(result.breaks["break_type"])


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def test_a_run_is_persisted_as_parquet_and_can_be_reloaded(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 100.00, doc="G1", ref="PAY-1"),
            entry("source", 95.00, doc="S1", ref="PAY-1"),
        ),
    )
    result = _run(store, cfg)
    assert result.persisted

    for table in ("recon_documents", "recon_matches", "recon_subnominal", "recon_breaks"):
        assert store.exists(table), f"{table} was not written"
        stored = store.read(table, filters=[("run_id", "=", result.run_id)])
        assert len(stored) > 0

    reloaded = load_result(store, result.run_id)
    assert reloaded.run_id == result.run_id
    assert len(reloaded.breaks) == len(result.breaks)
    assert reloaded.subnominal["difference"].sum() == pytest.approx(
        result.subnominal["difference"].sum()
    )


def test_rerunning_replaces_the_run_rather_than_doubling_it(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 100.00, doc="G1", ref="PAY-1"),
            entry("source", 95.00, doc="S1", ref="PAY-1"),
        ),
    )
    first = _run(store, cfg, run_id="fixed-run")
    second = _run(store, cfg, run_id="fixed-run")

    stored = store.read("recon_documents", filters=[("run_id", "=", "fixed-run")])
    assert len(stored) == len(second.documents) == len(first.documents)
    assert len(store.runs()) == 1


def test_runs_are_isolated_from_one_another(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 100.00, doc="G1", ref="PAY-1"),
            entry("source", 95.00, doc="S1", ref="PAY-1"),
        ),
    )
    first = _run(store, cfg)
    second = _run(store, cfg)
    assert first.run_id != second.run_id
    assert len(store.runs()) == 2
    store.delete_run(first.run_id)
    assert store.read("recon_breaks", filters=[("run_id", "=", first.run_id)]).empty
    assert not store.read("recon_breaks", filters=[("run_id", "=", second.run_id)]).empty


def test_reconciling_with_no_entries_is_an_explicit_error(store, cfg):
    with pytest.raises(ReconciliationError, match="no entries found"):
        _run(store, cfg)


def test_reconciling_one_sided_data_is_an_explicit_error(store, cfg):
    _seed(store, entries(entry("gl", 100.00, doc="G1", ref="PAY-1")))
    with pytest.raises(ReconciliationError, match="nothing to reconcile"):
        _run(store, cfg)


def test_the_period_filter_narrows_the_run(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 10.00, doc="G1", ref="A-1", posted="2026-01-05"),
            entry("source", 10.00, doc="S1", ref="A-1", posted="2026-01-05"),
            entry("gl", 20.00, doc="G2", ref="B-1", posted="2026-02-05"),
            entry("source", 20.00, doc="S2", ref="B-1", posted="2026-02-05"),
        ),
    )
    result = _run(store, cfg, period_from="2026-02", period_to="2026-02")
    assert set(result.subnominal["period"]) == {"2026-02"}
    assert len(result.documents) == 2


# --------------------------------------------------------------------------
# The shipped demo data and randomised data
# --------------------------------------------------------------------------


def test_the_demo_dataset_reconciles_and_proves_out(store, cfg, tmp_path):
    gl, sub = build_sample_frames(seed=17029, clean_pairs=40)

    # Map the demo extracts onto the test configuration's column names.
    gl_mapped = pd.DataFrame(
        {
            "sub": gl["SubAccount"],
            "doc": gl["DocNo"],
            "posted": gl["PostingDate"],
            "amount": gl["DebitAmount"].astype(float) - gl["CreditAmount"].astype(float),
            "ref": gl["Reference"],
        }
    )
    sub_mapped = pd.DataFrame(
        {
            "sub": sub["sub_nominal"],
            "doc": sub["source_doc"],
            "posted": sub["value_date"],
            "amount": sub["amount"],
            "ref": sub["our_ref"],
        }
    )
    ingest_frame(store, cfg, "gl_feed", gl_mapped)
    ingest_frame(store, cfg, "sub_feed", sub_mapped)

    result = _run(store, cfg)
    assert_proof_holds(result)
    assert result.match_rate > 0.85
    found = set(result.breaks["break_type"])
    for expected in (
        "AMOUNT_DIFFERENCE",
        "TIMING_DIFFERENCE",
        "SUBNOMINAL_MISMATCH",
        "DUPLICATE",
        "MISSING_IN_SOURCE",
        "MISSING_IN_GL",
    ):
        assert expected in found, f"the demo data should contain a {expected}"


@pytest.mark.parametrize("seed", [1, 2, 3, 17029])
def test_the_proof_holds_on_randomised_data(store, cfg, seed):
    """Whatever the data, the difference must decompose into the breaks."""
    rng = random.Random(seed)
    rows = []
    for index in range(80):
        sub = rng.choice(["17029.100", "17029.200"])
        posted = f"2026-0{rng.randint(1, 3)}-{rng.randint(1, 28):02d}"
        amount = round(rng.uniform(-5_000, 5_000), 2)
        ref = f"REF-{rng.randint(1, 60):05d}"
        roll = rng.random()
        if roll < 0.55:  # agreeing pair
            rows.append(entry("gl", amount, sub=sub, doc=f"G{index}", ref=ref, posted=posted))
            rows.append(entry("source", amount, sub=sub, doc=f"S{index}", ref=ref, posted=posted))
        elif roll < 0.7:  # amount difference
            rows.append(entry("gl", amount, sub=sub, doc=f"G{index}", ref=ref, posted=posted))
            rows.append(
                entry(
                    "source",
                    round(amount + rng.uniform(-50, 50), 2),
                    sub=sub,
                    doc=f"S{index}",
                    ref=ref,
                    posted=posted,
                )
            )
        elif roll < 0.8:  # timing
            rows.append(entry("gl", amount, sub=sub, doc=f"G{index}", ref=ref, posted="2026-01-20"))
            rows.append(
                entry("source", amount, sub=sub, doc=f"S{index}", ref=ref, posted="2026-02-20")
            )
        elif roll < 0.9:  # ledger only
            rows.append(entry("gl", amount, sub=sub, doc=f"G{index}", ref=ref, posted=posted))
        else:  # feed only
            rows.append(entry("source", amount, sub=sub, doc=f"S{index}", ref=ref, posted=posted))

    _seed(store, entries(*rows))
    result = _run(store, cfg)
    assert_proof_holds(result)
    assert result.documents["entry_id"].is_unique
    assert len(result.documents) == len(result.entries)


def test_the_summary_reports_what_the_tables_contain(store, cfg):
    _seed(
        store,
        entries(
            entry("gl", 100.00, doc="G1", ref="PAY-1"),
            entry("source", 95.00, doc="S1", ref="PAY-1"),
        ),
    )
    result = _run(store, cfg)
    summary = result.summary()
    assert summary["entries"] == len(result.documents)
    assert summary["breaks"] == len(result.breaks)
    assert summary["difference"] == pytest.approx(5.00)
    assert summary["proof_ok"] is True


# --------------------------------------------------------------------------
# Ageing helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "days,bucket",
    [(0, "0-30"), (30, "0-30"), (31, "31-60"), (60, "31-60"), (91, "91-180"), (400, "180+")],
)
def test_age_buckets(days, bucket):
    assert age_bucket(pd.Series([days])).iloc[0] == bucket


def test_severity_rises_with_value_and_age():
    amounts = pd.Series([50.0, 2_000.0, 50_000.0])
    ages = pd.Series([1, 40, 5])
    assert severity(amounts, ages).tolist() == ["LOW", "MEDIUM", "HIGH"]
