"""Offsets, release, roll-forward and tagging.

Section 5 is document-level offsetting within the Exception Pool, section 6
the release lifecycle and roll-forward, section 7 the next-month tagging.
The spec's own worked examples are reproduced where it gives them.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from nominal_recon.offsets import (
    APPROVAL_REQUIRED,
    AUTO_ELIGIBLE,
    BLOCKED,
    NotAuthorisedError,
    OffsetEngine,
    OffsetError,
    business_date,
)
from nominal_recon.release import ReleaseError
from nominal_recon.release import NotAuthorisedError as ReleaseNotAuthorised
from nominal_recon.storage import StaleWriteError
from nominal_recon.tagging import TagError

from .conftest import AUG, AUG_START, SEP, of_row

NOW = dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc)


def pool_line(lid, document, klass, aed, *, source="SLP", approval=False,
              subnominal="M692", period=AUG, carry=False):
    return {
        "exception_line_id": lid, "origin": "RELEASE", "release_id": "REL",
        "opening_item_id": None, "line_id": lid, "nominal": "17029",
        "subnominal_id": subnominal, "origin_period": period, "source_type": source,
        "carrier": "176", "document": document, "raw_class": klass,
        "normalised_class": klass, "approval_required": approval,
        "signed_aed": aed, "billed_amount": None, "billing_currency": "AED",
        "entered_amount": None, "entered_currency": "AED", "rc": "RC",
        "invoice_ref": None, "status": "OPEN", "row_version": 1, "reco_id": None,
        "impact_carry": carry, "reason_codes": None, "opened_at": NOW,
        "updated_at": NOW,
    }


def simple_month(engine, fixtures, period, amount, document="DOCA"):
    label = {"2026-08": "AUG", "2026-09": "SEP", "2026-10": "OCT"}[period]
    engine.intake.register(
        fixtures.of(f"of_{period}.txt", [of_row(amount, period=label)]),
        source_type="OF",
        declared_coverage_start=dt.date(int(period[:4]), int(period[5:]), 1),
    )
    engine.intake.register(
        fixtures.slp(
            f"slp_{period}.txt",
            [["R1", "26-27", "PAX Level2", f"176/{document}/26-27", "17029692",
              "CC", "RC", "AED", amount, amount, f"15-{label}-2026"]],
        ),
        source_type="SLP3209",
        declared_coverage_start=dt.date(int(period[:4]), int(period[5:]), 1),
    )


# ==========================================================================
# Offsets, section 5
# ==========================================================================


def test_the_specs_worked_example_leaves_a_one_cent_residual(engine, cfg):
    """Section 5: +100.00 against -99.99 on one document, same class."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    proposal = OffsetEngine(engine.store, cfg).propose("M692")[0]
    assert proposal.residual_scaled == 1
    assert proposal.route == AUTO_ELIGIBLE
    assert [m for m in proposal.line_ids] == ["A", "B"]


def test_an_auto_eligible_group_is_still_held_while_auto_is_off(engine, cfg):
    """Section 22: automatic offsetting ships disabled."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    proposal = offsets.propose("M692")[0]
    assert cfg.thresholds.auto_offset_enabled is False
    with pytest.raises(NotAuthorisedError):
        offsets.commit(proposal, actor="system")
    assert engine.store.count("reconciliation") == 0


def test_a_system_self_clear_is_identified_as_one(engine, cfg):
    """An AUTO- identifier is reserved for a clear with no human in it."""
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    committed = offsets.commit(offsets.propose("M692")[0], actor="system")
    assert committed.reco_id.startswith("AUTO-")
    row = engine.store.read("reconciliation").iloc[0]
    assert row["origin"] == "SYSTEM"
    assert row["approver"] is None or pd.isna(row["approver"])


def test_an_approved_group_is_not_identified_as_automatic(engine, cfg):
    """A human approved it, so it is not a system self-clear however it was
    proposed."""
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    committed = offsets.commit(
        offsets.propose("M692")[0], actor="reviewer",
        approver="finance.lead", authorised=True,
    )
    assert committed.reco_id.startswith("MAN-")


def test_a_committed_group_carries_its_residual_as_one_open_line(engine, cfg):
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    offsets.commit(offsets.propose("M692")[0], actor="system")
    pool = engine.store.read("exception_line", scaled=True)
    cleared = pool.loc[pool["status"] == "OFFSET"]
    carries = pool.loc[pool["impact_carry"].astype(bool)]
    assert len(cleared) == 2
    assert len(carries) == 1
    assert carries.iloc[0]["signed_aed"] == 1
    assert carries.iloc[0]["status"] == "OPEN"
    open_lines = pool.loc[pool["status"] == "OPEN"]
    assert open_lines["signed_aed"].sum() == 1       # the open balance is the residual
    # The cleared lines keep their amounts, so the group remains auditable.
    assert cleared["signed_aed"].sum() == 1


def test_a_group_that_nets_to_zero_leaves_no_carry_line(engine, cfg):
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -10_000),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    offsets.commit(offsets.propose("M692")[0], actor="system")
    pool = engine.store.read("exception_line", scaled=True)
    assert set(pool["status"]) == {"OFFSET"}
    assert not pool["impact_carry"].astype(bool).any()
    assert engine.store.count("exchange_impact_contribution") == 1   # a zero one


def test_lines_on_different_documents_are_never_one_automatic_group(engine, cfg):
    """Section 5: offsetting is within the same document."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCB", "Sale", -10_000),
    ]))
    assert OffsetEngine(engine.store, cfg).propose("M692") == []


def test_a_manual_group_may_cross_documents_but_needs_a_reason(engine, cfg):
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCB", "Sale", -10_000),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    group = offsets.manual_group("M692", ["A", "B"])
    with pytest.raises(OffsetError, match="reason"):
        offsets.commit(group, actor="reviewer", manual=True, authorised=True)
    with pytest.raises(NotAuthorisedError):
        offsets.commit(group, actor="reviewer", manual=True, reason_note="agreed")
    committed = offsets.commit(
        group, actor="reviewer", manual=True, authorised=True,
        reason_note="agreed with the carrier on 2026-09-01",
    )
    assert committed.reco_id.startswith("MAN-")
    assert engine.store.read("reconciliation").iloc[0]["reason_note"]


def test_a_manual_group_mixing_classes_across_documents_is_blocked(engine, cfg):
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCB", "Others", -10_000, source="SPREADSHEET",
                  approval=True),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    group = offsets.manual_group("M692", ["A", "B"])
    assert group.route == BLOCKED


def test_replaying_a_committed_proposal_is_refused(engine, cfg):
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    proposal = offsets.propose("M692")[0]
    offsets.commit(proposal, actor="system")
    with pytest.raises(StaleWriteError):
        offsets.commit(proposal, actor="system")
    assert engine.store.count("reconciliation") == 1


def test_a_rejected_proposal_is_recorded_with_its_reason(engine, cfg):
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000),
        pool_line("B", "DOCA", "Sale", -9_999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    proposal = offsets.propose("M692")[0]
    offsets.record([proposal])
    assert engine.store.read("offset_proposal").iloc[0]["status"] == "Proposed"

    with pytest.raises(OffsetError, match="reason"):
        offsets.reject(proposal, actor="reviewer", note="")
    offsets.reject(proposal, actor="reviewer", note="the carrier disputes it")

    stored = engine.store.read("offset_proposal")
    assert len(stored) == 1                          # one current row, not two
    assert stored.iloc[0]["status"] == "Rejected"
    assert "disputes" in str(stored.iloc[0]["decision_note"])
    assert stored.iloc[0]["decided_by"] == "reviewer"
    pool = engine.store.read("exception_line", scaled=True)
    assert set(pool["status"]) == {"OPEN"}           # nothing moved


def test_two_slp_lines_of_opposite_sign_are_opposite_classes(engine, fixtures, cfg):
    """A consequence worth stating: PAX Level2 derives Sale or Refund from the
    sign, so two opposite-signed SLP lines on one document are always opposite
    classes - and section 5 never auto-clears a Sale against a Refund.  An
    automatic offset of an SLP pair therefore cannot arise."""
    cfg.thresholds.auto_offset_enabled = True
    engine.intake.register(
        fixtures.of("of.txt", [of_row("100.00"), of_row("-99.99")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [
            ["R1", "26-27", "PAX Level2", "176/TKT2001/26-27", "17029692", "CC",
             "RC", "AED", "100.00", "100.00", "15-AUG-2026"],
            ["R2", "26-27", "PAX Level2", "176/TKT2001/26-27", "17029692", "CC",
             "RC", "AED", "-99.99", "-99.99", "16-AUG-2026"],
        ]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    pool = engine.store.read("exception_line", scaled=True)
    assert sorted(pool["normalised_class"]) == ["Refund", "Sale"]
    proposal = OffsetEngine(engine.store, cfg).propose("M692")[0]
    assert proposal.residual_scaled == 1
    assert proposal.route == APPROVAL_REQUIRED       # never automatic


# -- Exchange Impact, section 5 -------------------------------------------


def test_the_business_date_is_the_local_one(cfg):
    """Section 5: the impact is dated in the configured business timezone."""
    assert cfg.timezone == "Asia/Dubai"
    late = dt.datetime(2026, 8, 20, 21, 30, tzinfo=dt.timezone.utc)
    assert business_date(late, cfg.timezone) == dt.date(2026, 8, 21)
    early = dt.datetime(2026, 8, 20, 10, 0, tzinfo=dt.timezone.utc)
    assert business_date(early, cfg.timezone) == dt.date(2026, 8, 20)


def test_the_daily_impact_is_dated_when_the_offset_happened(engine, cfg):
    """Not the OF period it cleared: an August line offset in September is
    September's impact."""
    cfg.thresholds.auto_offset_enabled = True
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOCA", "Sale", 10_000, period=AUG),
        pool_line("B", "DOCA", "Sale", -9_999, period=AUG),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    offsets.commit(
        offsets.propose("M692")[0], actor="system",
        moment=dt.datetime(2026, 9, 2, 6, 0, tzinfo=dt.timezone.utc),
    )
    impact = offsets.exchange_impact("M692")
    assert str(impact.iloc[0]["offset_date"])[:10] == "2026-09-02"
    assert impact.iloc[0]["impact_aed"] == Decimal("0.01")


# ==========================================================================
# Release and roll-forward, section 6
# ==========================================================================


def test_a_release_moves_the_generated_lines_into_the_pool(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.generator.generate("M692", AUG)
    released = engine.releases.release(result, actor="finance.lead", authorised=True)
    assert released.lines_admitted == 1
    pool = engine.store.read("exception_line", scaled=True)
    assert pool["signed_aed"].sum() == -20_000
    assert set(pool["origin"]) == {"RELEASE"}
    assert set(pool["release_id"]) == {released.release_id}


def test_an_unauthorised_actor_cannot_release(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.generator.generate("M692", AUG)
    with pytest.raises(ReleaseNotAuthorised):
        engine.releases.release(result, actor="viewer")
    assert engine.store.count("period_release") == 0
    assert engine.store.count("exception_line") == 0


def test_a_blocked_run_cannot_be_released(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-77.77")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    with pytest.raises(ReleaseError):
        engine.releases.release(result, actor="finance.lead", authorised=True)


def test_the_watermark_only_advances_over_an_unbroken_sequence(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-100.00")
    simple_month(engine, fixtures, SEP, "-50.00", document="DOCB")
    assert engine.releases.watermark("M692") is None

    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    assert engine.releases.watermark("M692") == AUG

    engine.releases.release(
        engine.generator.generate("M692", SEP), actor="finance.lead", authorised=True
    )
    assert engine.releases.watermark("M692") == SEP


def test_the_rollforward_reproduces_the_specs_illustration(engine, fixtures, cfg):
    """Section 6: opening +1,000.00, a released movement of -200.00, so the
    expected close is +800.00; an independent control of 800.00 agrees."""
    engine.intake.register(
        fixtures.opening(
            "opening.xlsx",
            [("M692", "DOCZ", "2026-06", "1000.00", "1000.00", "Sale", "SLP3209",
              "AED", "")],
        ),
        source_type="OPENING", declared_coverage_start=dt.date(2026, 7, 1),
        on_conflict="supersede",
    )
    engine.releases.admit_opening("M692", actor="finance.lead", authorised=True)

    simple_month(engine, fixtures, AUG, "-200.00")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )

    engine.intake.register(
        fixtures.closing(
            "closing.xlsx",
            [("17029", "M692", "Aug-26", "800.00", "OF close Aug-26", "v1")],
        ),
        source_type="CLOSING", declared_coverage_start=AUG_START,
    )
    position = engine.position("M692", AUG)
    assert position.opening_scaled == 100_000
    assert position.released_movement_scaled == -20_000
    assert position.expected_scaled == 80_000
    assert position.open_pool_scaled == 80_000
    assert position.rollforward_variance_scaled == 0
    assert position.closing_variance_scaled == 0


def test_a_control_that_disagrees_is_reported_and_nothing_is_adjusted(
    engine, fixtures
):
    simple_month(engine, fixtures, AUG, "-200.00")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    engine.intake.register(
        fixtures.closing(
            "closing.xlsx",
            [("17029", "M692", "Aug-26", "-199.95", "OF close Aug-26", "v1")],
        ),
        source_type="CLOSING", declared_coverage_start=AUG_START,
    )
    position = engine.position("M692", AUG)
    assert position.open_pool_scaled == -20_000       # untouched
    assert position.closing_variance_scaled == 5
    assert any(f.code == "CLOSING_VARIANCE" for f in position.findings)


def test_no_control_record_is_not_a_zero_variance(engine, fixtures):
    """Section 13: missing is not zero, and a variance against nothing is not
    calculable."""
    simple_month(engine, fixtures, AUG, "-200.00")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    position = engine.position("M692", AUG)
    assert position.closing_variance_scaled is None
    assert position.rollforward_variance_scaled == 0   # the internal check still runs


def test_an_offset_does_not_change_the_pool_total(engine, fixtures, cfg):
    """The roll-forward holds across an offset: clearing moves nothing."""
    cfg.thresholds.auto_offset_enabled = True
    simple_month(engine, fixtures, AUG, "-200.00")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    engine.store.append_rows("exception_line", [
        pool_line("X", "DOCA", "Sale", 10_000),
        pool_line("Y", "DOCA", "Sale", -9_999),
    ])
    def open_balance():
        pool = engine.store.read("exception_line", scaled=True)
        return pool.loc[pool["status"] == "OPEN", "signed_aed"].sum()

    before = open_balance()
    offsets = OffsetEngine(engine.store, cfg)
    for proposal in offsets.propose("M692"):
        if proposal.route == AUTO_ELIGIBLE:
            offsets.commit(proposal, actor="system")
    assert open_balance() == before


def test_a_repeat_release_is_idempotent(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.generator.generate("M692", AUG)
    first = engine.releases.release(result, actor="finance.lead", authorised=True)
    second = engine.releases.release(result, actor="finance.lead", authorised=True)
    assert second.release_id == first.release_id and second.repeated
    assert engine.store.count("period_release") == 1
    assert engine.store.count("exception_line") == 1


def test_a_second_release_of_the_same_period_is_refused_while_corrections_are_off(
    engine, fixtures, cfg
):
    simple_month(engine, fixtures, AUG, "-200.00")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    # A different run over different inputs, so not a repeat of the first.
    engine.intake.register(
        fixtures.slp(
            "slp_extra.txt",
            [["R9", "26-27", "PAX Level2", "176/DOCX/26-27", "17029692", "CC",
              "RC", "AED", "-1.00", "-1.00", "16-AUG-2026"]],
        ),
        source_type="SLP3209", declared_coverage_start=AUG_START,
        on_conflict="additional_batch",
    )
    assert cfg.release.corrections_enabled is False
    with pytest.raises(ReleaseError):
        engine.releases.release(
            engine.generator.generate("M692", AUG), actor="finance.lead",
            authorised=True,
        )


def test_admitting_the_opening_baseline_needs_authority(engine, fixtures):
    engine.intake.register(
        fixtures.opening(
            "opening.xlsx",
            [("M692", "DOCZ", "2026-06", "600.00", "600.00", "Sale", "SLP3209",
              "AED", "")],
        ),
        source_type="OPENING", declared_coverage_start=dt.date(2026, 7, 1),
        on_conflict="supersede",
    )
    with pytest.raises(ReleaseNotAuthorised):
        engine.releases.admit_opening("M692", actor="viewer")
    assert engine.store.count("exception_line") == 0


def test_the_cutover_month_cannot_release_before_its_baseline_is_admitted(
    engine, fixtures, cfg
):
    """Section 2.1: the baseline is struck at the cutover.

    Releasing first would leave the month in the pool with no opening balance
    beneath it, and the roll-forward would read as though the subnominal had
    started from nothing.  The gate is at publish time, not after it.
    """
    engine.intake.register(
        fixtures.opening(
            "opening_real.xlsx",
            [("M692", "DOCZ", "2026-06", "600.00", "600.00", "Sale", "SLP3209",
              "AED", "")],
        ),
        source_type="OPENING", declared_coverage_start=dt.date(2026, 7, 1),
        on_conflict="supersede",
    )
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.generator.generate("M692", AUG)
    assert result.tied                                   # the month itself is fine

    with pytest.raises(ReleaseError, match="FILE_REQUIRED"):
        engine.releases.release(result, actor="finance.lead", authorised=True)
    assert engine.store.count("period_release") == 0
    refusal = engine.releases.preflight(
        result, actor="finance.lead", authorised=True
    )[0]
    assert "have not been admitted" in refusal.message

    engine.releases.admit_opening("M692", actor="finance.lead", authorised=True)
    released = engine.releases.release(result, actor="finance.lead", authorised=True)
    assert released.release_id
    position = engine.position("M692", AUG)
    assert position.opening_scaled == 60_000             # the baseline is beneath it


def test_a_baseline_of_nothing_counts_only_when_it_is_signed_off(
    engine, fixtures, cfg
):
    """An absent baseline is not a baseline of zero.

    The engine fixture signs off an empty one, so August releases.  Strip the
    accepted opening file and the same month is refused, because nobody has
    stated that there was nothing outstanding at cutover.
    """
    simple_month(engine, fixtures, AUG, "-200.00")
    assert engine.releases.preflight(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    ) == []

    engine.store.drop("source_file")
    refusals = engine.releases.preflight(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    assert [f.code for f in refusals] == ["FILE_REQUIRED"]
    assert "signed off" in refusals[0].message


def test_a_period_before_the_cutover_needs_no_baseline(engine, fixtures, cfg):
    """The gate applies at and after the cutover, not before it."""
    cfg.subnominals[0].cutover_period = "2026-12"
    engine.store.drop("source_file")
    assert engine.releases._baseline_gap(cfg.subnominals[0], AUG) is None
    assert engine.releases._baseline_gap(cfg.subnominals[0], "2026-12") is not None


def test_an_opening_baseline_is_admitted_once(engine, fixtures):
    engine.intake.register(
        fixtures.opening(
            "opening.xlsx",
            [("M692", "DOCZ", "2026-06", "600.00", "600.00", "Sale", "SLP3209",
              "AED", "")],
        ),
        source_type="OPENING", declared_coverage_start=dt.date(2026, 7, 1),
        on_conflict="supersede",
    )
    assert engine.releases.admit_opening(
        "M692", actor="finance.lead", authorised=True
    ) == 1
    # Running the cutover admission again admits nothing: appending it twice
    # would double the opening balance and the roll-forward would then tie
    # against the wrong baseline.
    assert engine.releases.admit_opening(
        "M692", actor="finance.lead", authorised=True
    ) == 0
    pool = engine.store.read("exception_line", scaled=True)
    assert len(pool) == 1
    assert set(pool["origin"]) == {"OPENING"}


# ==========================================================================
# Tagging, section 7
# ==========================================================================


def test_tagging_writes_a_hit_and_clears_one_that_is_gone(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00", document="DOCA")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    engine.intake.register(
        fixtures.ccd(
            "ccd_oct.csv",
            [["176", "DOCA", "395099/26-27", "AED", "1.00", "Sale", "15-OCT-2026",
              "15-OCT-2026", "B1", "AED", "1.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", generation="Interim",
        declared_coverage_start=dt.date(2026, 10, 1),
    )
    first = engine.tag("2026-10")
    assert first.tags_written == 1
    tag = engine.tagger.tags("M692").iloc[0]
    assert bool(tag["found_in_ccd"]) is True
    assert tag["document"] == "DOCA"

    engine.intake.register(
        fixtures.ccd(
            "ccd_dec.csv",
            [["176", "DOCOTHER", "395100/26-27", "AED", "1.00", "Sale",
              "15-DEC-2026", "15-DEC-2026", "B1", "AED", "1.00", "P", "O",
              "CARD", "ACQ"]],
        ),
        source_type="CCD4009", generation="Interim",
        declared_coverage_start=dt.date(2026, 12, 1),
    )
    second = engine.tag("2026-12")
    assert second.tags_cleared == 1
    assert len(engine.tagger.tags("M692")) == 0


def test_a_tag_run_publishes_all_at_once_or_not_at_all(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00", document="DOCA")
    engine.releases.release(
        engine.generator.generate("M692", AUG), actor="finance.lead", authorised=True
    )
    engine.intake.register(
        fixtures.ccd(
            "ccd_oct.csv",
            [["176", "DOCA", "395099/26-27", "AED", "1.00", "Sale", "15-OCT-2026",
              "15-OCT-2026", "B1", "AED", "1.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", generation="Interim",
        declared_coverage_start=dt.date(2026, 10, 1),
    )
    original = engine.store.write
    calls = {"n": 0}

    def failing(table, frame, **kwargs):
        calls["n"] += 1
        if table == "document_tag":
            raise RuntimeError("the worker stopped")
        return original(table, frame, **kwargs)

    engine.store.write = failing
    with pytest.raises(TagError):
        engine.tag("2026-10")
    engine.store.write = original

    # No tag was published, and the failed run is recorded so the gap is
    # visible rather than looking like a month nobody ran.
    assert engine.store.count("document_tag") == 0
    runs = engine.store.read("tag_run")
    assert len(runs) == 1
    assert runs.iloc[0]["status"] == "Failed"
    assert runs.iloc[0]["tags_written"] == 0
    assert runs.iloc[0]["failure_reason"]


def test_tagging_an_empty_pool_is_a_published_run_with_nothing_in_it(engine):
    run = engine.tag("2026-10")
    assert run.status == "Published"
    assert run.tags_written == 0 and run.tags_cleared == 0
