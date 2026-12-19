"""The document level matching ladder."""

from __future__ import annotations

import pandas as pd
import pytest

from nominal_recon.matching import MAX_PAIRS_PER_BUCKET, match_documents, unmatched
from tests.conftest import entries, entry

RUN = "test-run"


def _run(cfg, frame):
    return match_documents(frame, cfg, run_id=RUN)


def _status(outcome, entry_id: str) -> str:
    row = outcome.documents.loc[outcome.documents["entry_id"] == entry_id]
    assert len(row) == 1, f"{entry_id} should appear exactly once"
    return str(row.iloc[0]["match_status"])


# --------------------------------------------------------------------------
# Exact matching
# --------------------------------------------------------------------------


def test_identical_lines_match_on_reference_and_amount(cfg):
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1001"),
        entry("source", 100.00, doc="S1", ref="pay 1001"),
    )
    outcome = _run(cfg, frame)

    assert outcome.matched_entry_count == 2
    assert outcome.unmatched_entry_count == 0
    assert len(outcome.matches) == 1
    match = outcome.matches.iloc[0]
    assert match["match_stage"] == "exact_ref_amount"
    assert match["amount_diff"] == 0.0
    assert bool(match["within_tolerance"]) is True


def test_every_entry_appears_exactly_once_in_the_outcome(cfg):
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1"),
        entry("source", 100.00, doc="S1", ref="PAY-1"),
        entry("gl", 50.00, doc="G2", ref="PAY-2"),
    )
    outcome = _run(cfg, frame)
    assert len(outcome.documents) == 3
    assert outcome.documents["entry_id"].is_unique


def test_a_line_is_never_matched_twice(cfg):
    """Two GL lines, one feed line: exactly one pair, one orphan."""
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1"),
        entry("gl", 100.00, doc="G2", ref="PAY-1"),
        entry("source", 100.00, doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 2
    assert outcome.unmatched_entry_count == 1
    assert outcome.documents["match_id"].dropna().nunique() == 1


def test_different_subnominals_do_not_match(cfg):
    frame = entries(
        entry("gl", 100.00, sub="17029.100", doc="G1", ref="PAY-1"),
        entry("source", 100.00, sub="17029.200", doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.unmatched_entry_count == 2


def test_blank_references_never_match_each_other(cfg):
    """Two unrelated items with no reference must not pair on emptiness."""
    frame = entries(
        entry("gl", 100.00, doc="G1", ref=None, posted="2026-01-02"),
        entry("source", 250.00, doc="S1", ref=None, posted="2026-03-20"),
    )
    outcome = _run(cfg, frame)
    assert outcome.unmatched_entry_count == 2


def test_same_amount_on_both_sides_matches_inside_the_date_window(cfg):
    frame = entries(
        entry("gl", 400.00, doc="G1", ref=None, posted="2026-01-10"),
        entry("source", 400.00, doc="S1", ref=None, posted="2026-01-13"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 2
    assert outcome.matches.iloc[0]["match_stage"] == "amount_date_window"


def test_same_amount_outside_the_date_window_does_not_match(cfg):
    frame = entries(
        entry("gl", 400.00, doc="G1", ref=None, posted="2026-01-10"),
        entry("source", 400.00, doc="S1", ref=None, posted="2026-02-20"),
    )
    outcome = _run(cfg, frame)
    assert outcome.unmatched_entry_count == 2


# --------------------------------------------------------------------------
# Tolerance
# --------------------------------------------------------------------------


def test_a_penny_rounding_difference_matches_within_tolerance(cfg):
    frame = entries(
        entry("gl", 100.01, doc="G1", ref="PAY-1"),
        entry("source", 100.00, doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 2
    assert outcome.matches.iloc[0]["match_stage"] == "ref_amount_tolerance"
    assert outcome.matches.iloc[0]["amount_diff"] == pytest.approx(0.01)


def test_a_real_difference_is_matched_but_flagged_out_of_tolerance(cfg):
    frame = entries(
        entry("gl", 1_250.00, doc="G1", ref="PAY-1"),
        entry("source", 1_205.00, doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    match = outcome.matches.iloc[0]
    assert match["match_stage"] == "ref_amount_difference"
    assert match["amount_diff"] == pytest.approx(45.00)
    assert bool(match["within_tolerance"]) is False


def test_percentage_tolerance_widens_for_large_values(cfg):
    cfg.tolerances.amount_pct = 0.001  # 10bp
    frame = entries(
        entry("gl", 100_000.00, doc="G1", ref="PAY-1"),
        entry("source", 99_950.00, doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matches.iloc[0]["match_stage"] == "ref_amount_tolerance"
    assert bool(outcome.matches.iloc[0]["within_tolerance"]) is True


def test_the_closest_candidate_is_preferred(cfg):
    """With two possible partners the engine takes the exact one."""
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1", entry_id="gl-exact"),
        entry("source", 100.00, doc="S1", ref="PAY-1", entry_id="src-exact"),
        entry("source", 100.01, doc="S2", ref="PAY-1", entry_id="src-near"),
    )
    outcome = _run(cfg, frame)
    assert _status(outcome, "gl-exact") == "MATCHED"
    assert _status(outcome, "src-exact") == "MATCHED"
    assert _status(outcome, "src-near") == "UNMATCHED"


# --------------------------------------------------------------------------
# Group matching
# --------------------------------------------------------------------------


def test_one_gl_line_matches_several_feed_lines_that_net_to_it(cfg):
    frame = entries(
        entry("gl", 9_000.00, doc="G1", ref="NI-FEB"),
        entry("source", 4_000.00, doc="S1", line="1", ref="NI-FEB"),
        entry("source", 3_000.00, doc="S1", line="2", ref="NI-FEB"),
        entry("source", 2_000.00, doc="S1", line="3", ref="NI-FEB"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 4
    match = outcome.matches.iloc[0]
    assert match["match_stage"] == "ref_group_net"
    assert match["gl_entry_count"] == 1
    assert match["source_entry_count"] == 3
    assert match["amount_diff"] == pytest.approx(0.0)


def test_a_group_that_does_not_net_off_is_left_unmatched(cfg):
    frame = entries(
        entry("gl", 9_000.00, doc="G1", ref="NI-FEB"),
        entry("source", 4_000.00, doc="S1", line="1", ref="NI-FEB"),
        entry("source", 3_000.00, doc="S1", line="2", ref="NI-FEB"),
    )
    outcome = _run(cfg, frame)
    # The reference bucket does not net, so only the forced amount-difference
    # stage pairs anything, leaving the third line outstanding.
    assert outcome.unmatched_entry_count >= 1
    assert outcome.documents["entry_id"].is_unique


def test_group_matching_handles_debits_and_credits_netting_to_zero(cfg):
    frame = entries(
        entry("gl", 500.00, doc="G1", line="1", ref="NET-1"),
        entry("gl", -200.00, doc="G1", line="2", ref="NET-1"),
        entry("source", 300.00, doc="S1", ref="NET-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 3
    assert outcome.matches.iloc[0]["match_cardinality"] == "many_to_many"


# --------------------------------------------------------------------------
# Cross period and stage ordering
# --------------------------------------------------------------------------


def test_a_cross_period_match_is_recorded_as_a_period_difference(cfg):
    frame = entries(
        entry("gl", 7_410.00, doc="G1", ref="PENSION-JAN", posted="2026-01-29"),
        entry("source", 7_410.00, doc="S1", ref="PENSION-JAN", posted="2026-02-03"),
    )
    outcome = _run(cfg, frame)
    assert outcome.matched_entry_count == 2
    assert outcome.documents["period_diff"].all()


def test_require_same_period_prevents_a_cross_period_match(cfg):
    for stage in cfg.matching.stages:
        stage.require_same_period = True
    frame = entries(
        entry("gl", 7_410.00, doc="G1", ref="PENSION-JAN", posted="2026-01-29"),
        entry("source", 7_410.00, doc="S1", ref="PENSION-JAN", posted="2026-02-03"),
    )
    outcome = _run(cfg, frame)
    assert outcome.unmatched_entry_count == 2


def test_stage_statistics_account_for_every_line(cfg):
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1"),
        entry("source", 100.00, doc="S1", ref="PAY-1"),
        entry("gl", 77.00, doc="G2", ref="PAY-9", posted="2026-01-02"),
    )
    outcome = _run(cfg, frame)
    stats = outcome.stage_stats
    assert stats["entries_matched"].sum() == outcome.matched_entry_count
    assert int(stats.iloc[-1]["entries_remaining"]) == outcome.unmatched_entry_count


def test_disabled_stages_are_skipped(cfg):
    for stage in cfg.matching.stages:
        stage.enabled = stage.name == "exact_ref_amount"
    frame = entries(
        entry("gl", 100.01, doc="G1", ref="PAY-1"),
        entry("source", 100.00, doc="S1", ref="PAY-1"),
    )
    outcome = _run(cfg, frame)
    assert outcome.unmatched_entry_count == 2
    assert list(outcome.stage_stats["match_stage"]) == ["exact_ref_amount"]


def test_unmatched_helper_filters_by_side(cfg):
    frame = entries(
        entry("gl", 100.00, doc="G1", ref="PAY-1"),
        entry("source", 250.00, doc="S1", ref="PAY-2", posted="2026-03-01"),
    )
    outcome = _run(cfg, frame)
    assert len(unmatched(outcome.documents, "gl")) == 1
    assert len(unmatched(outcome.documents, "source")) == 1


# --------------------------------------------------------------------------
# Scale
# --------------------------------------------------------------------------


def test_large_buckets_fall_back_to_the_ordered_walk(cfg):
    """A bucket past the cross-product cap must still pair everything up."""
    size = int(MAX_PAIRS_PER_BUCKET**0.5) + 40
    rows = []
    for index in range(size):
        amount = 10.00 + index
        rows.append(entry("gl", amount, doc=f"G{index}", ref="BULK-1"))
        rows.append(entry("source", amount, doc=f"S{index}", ref="BULK-1"))
    frame = entries(*rows)

    outcome = match_documents(frame, cfg, run_id=RUN)
    assert outcome.matched_entry_count == 2 * size
    assert outcome.documents["entry_id"].is_unique


def test_matching_requires_the_canonical_columns(cfg):
    with pytest.raises(ValueError, match="missing column"):
        match_documents(pd.DataFrame({"entry_id": ["a"]}), cfg, run_id=RUN)
