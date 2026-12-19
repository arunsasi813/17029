"""Generation: the five branches, the tie-out and what blocks a release.

Section 14 stage 6 is the independent control: the generated signed AED
detail must equal the net OF ``Accounted Value`` for the subnominal and
period, exactly.  These tests pin what each branch contributes, that no
amount is counted twice, and that the tie is exact.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from nominal_recon.generation import (
    CCD,
    IT_EXCHANGE,
    MANUAL_INVOICE,
    SLP,
    SPREADSHEET,
    GenerationError,
    Generator,
    normalise_class,
)

from .conftest import AUG, AUG_START, of_row


def slp_row(amount, document="TKT1001", *, jv="Normal JV", account="17029692",
            reference="R1", date="15-AUG-2026", currency="AED"):
    return [reference, "26-27", jv, f"176/{document}/26-27", account, "CC",
            "RC", currency, amount, amount, date]


def ccd_row(document="T1", invoice="395099/26-27", currency="AED", billed="100.00",
            kind="Sale", date="15-AUG-2026"):
    return ["176", document, invoice, currency, billed, kind, date, date,
            "B1", currency, billed, "P", "O", "CARD", "ACQ"]


def it_row(document="DOC-I", amount="200.00", kind="S", date="2026-08-05"):
    return ("176", kind, document, amount, "17029692", date,
            "E", "26-27", "F", "26-27", "1")


# --------------------------------------------------------------------------
# The five branches together
# --------------------------------------------------------------------------


def test_the_five_branches_tie_to_the_of_control_exactly(engine, fixtures):
    """The spec's shape: OF net equals SLP plus CCD plus IT plus the two
    OF-derived branches, to the cent."""
    engine.intake.register(
        fixtures.of("of.txt", [
            of_row("-700.00"),                                 # SLP plus IT
            of_row("100.00", invoice="3950992627R", invoice_date="15-AUG-2026",
                   entered="100.00"),                            # the CCD invoice
            of_row("-60.00", batch="MANUAL", seq="SEQ-M"),        # Manual Invoice
            of_row("-40.00", batch="Spreadsheet", seq="RAPPSC", rc="RC-SS"),
        ]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [slp_row("-500.00")]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        # A CCD Sale is negated, so a billed Refund of 100.00 is +100.00.
        fixtures.ccd("ccd.csv", [ccd_row(billed="100.00", kind="Refund")]),
        source_type="CCD4009", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.it_exchange("it.xlsx", [it_row(amount="200.00", kind="R")]),
        source_type="IT_EXCHANGE", declared_coverage_start=AUG_START,
    )

    result = engine.generator.generate("M692", AUG)
    by_branch = {c.source_type: c.generated_aed_scaled for c in result.contributions}
    assert by_branch == {
        SLP: -50_000, CCD: 10_000, IT_EXCHANGE: -20_000,
        MANUAL_INVOICE: -6_000, SPREADSHEET: -4_000,
    }
    assert result.tie_out.of_control_scaled == -70_000
    assert result.tie_out.generated_scaled == -70_000
    assert result.tie_out.variance_scaled == 0
    assert result.tie_out.tied and result.releasable
    assert result.state and "fail" not in result.state.lower()


def test_an_unexplained_of_row_blocks_with_the_variance_named(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-77.77")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    assert result.tie_out.variance_scaled == -7_777
    assert not result.releasable
    assert result.blocked_by == ["OF_VARIANCE"]
    variance = next(f for f in result.findings if f.code == "OF_VARIANCE")
    assert variance.exposure_aed == Decimal("-77.77")
    assert "77.77" in variance.message


def test_a_variance_of_one_cent_still_blocks(engine, fixtures, cfg):
    """There is no release tolerance, so the smallest variance blocks."""
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-500.01")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [slp_row("-500.00")]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    assert result.tie_out.variance_scaled == -1
    assert not result.releasable
    assert cfg.release.release_tolerance_aed_scaled == 0


def test_a_tie_that_passes_while_another_control_blocks_is_not_called_a_tie_failure(
    engine, fixtures
):
    """A blocked run names what blocked it, not the control that passed.

    Two OF rows carry one invoice reference in two billing currencies, so the
    invoice's identity is ambiguous and nothing may be allocated against it -
    while the month's own net still ties, because the two rows cancel.
    """
    engine.intake.register(
        fixtures.of("of.txt", [
            of_row("100.00", invoice="3950992627R", invoice_date="15-AUG-2026",
                   entered="100.00", currency="EUR"),
            of_row("-100.00", invoice="3950992627R", invoice_date="15-AUG-2026",
                   entered="-100.00", currency="USD"),
        ]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    assert result.tie_out.variance_scaled == 0          # the month ties
    assert not result.releasable                        # but the invoice does not
    assert "OF_VARIANCE" not in result.blocked_by
    assert "OF_INVOICE_AMBIGUOUS" in result.blocked_by


def test_an_unmatched_invoice_warns_without_stopping_the_month(engine, fixtures):
    """An invoice with no CCD evidence stays an open decision, not a halt: the
    amount is in the pool and the reason says what to do about it."""
    engine.intake.register(
        fixtures.of("of.txt", [
            of_row("0.00", invoice="3950992627R", invoice_date="15-AUG-2026",
                   entered="100.00"),
        ]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    codes = {f.code for f in result.findings}
    assert "CCD_NO_MATCH" in codes
    assert not any(f.blocks_release for f in result.findings)
    assert result.releasable
    decision = result.invoice_decisions[0]
    assert decision.outcome == "NO_MATCH"
    assert decision.accepted_line_ids == []


# --------------------------------------------------------------------------
# No amount counted twice
# --------------------------------------------------------------------------


def test_an_of_row_claimed_by_a_derived_branch_never_reaches_the_ccd_ladder(
    engine, fixtures
):
    """A Manual Invoice row carrying an invoice reference is counted once."""
    engine.intake.register(
        fixtures.of("of.txt", [
            of_row("-60.00", batch="MANUAL", seq="SEQ-M",
                   invoice="3950992627R", invoice_date="15-AUG-2026",
                   entered="-60.00"),
        ]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.ccd("ccd.csv", [ccd_row(billed="60.00", kind="Refund")]),
        source_type="CCD4009", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    assert len(result.lines) == 1
    assert result.lines.iloc[0]["source_type"] == MANUAL_INVOICE
    assert result.invoice_decisions == []              # the ladder never ran
    assert result.tie_out.variance_scaled == 0


def test_the_excluded_jv_sources_never_reach_generation(engine, fixtures):
    """Section 3: two JV sources are excluded from the legacy append."""
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-20.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [
            slp_row("-20.00", document="TKT1001", reference="R1"),
            slp_row("-99.00", document="TKT1002", reference="R2",
                    jv="PGE Exchange Rate JV"),
            slp_row("-88.00", document="TKT1003", reference="R3", jv="PGE Invoice"),
        ]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    assert list(result.lines["document"]) == ["TKT1001"]
    assert result.tie_out.variance_scaled == 0


def test_an_interim_file_is_not_eligible_for_generation(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-20.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp_i.txt", [slp_row("-20.00")]),
        source_type="SLP3209", generation="Interim",
        declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate(
        "M692", AUG, eligible_file_ids=engine.eligible_file_ids(coverage_month=AUG)
    )
    assert result.lines.empty or SLP not in set(result.lines["source_type"])
    assert not result.releasable                       # the month does not tie


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,amount,source,expected",
    [
        ("Sale", 100, SLP, "Sale"),
        ("sale", -100, SLP, "Sale"),            # the label, not the sign
        ("Refund", 100, SLP, "Refund"),
        ("R", -100, CCD, "Refund"),
        ("Spreadsheet", -100, SPREADSHEET, "Others"),
        ("Sale", -100, MANUAL_INVOICE, "Others"),   # OF-derived is never a Sale
        (None, -100, SLP, "Others"),
        ("something else", -100, SLP, "Others"),
    ],
)
def test_the_normalised_class_keeps_the_raw_label_separate(raw, amount, source, expected):
    """Section 3: the legacy append overloads Sale/Refund with source labels."""
    assert normalise_class(raw, amount, source) == expected


def test_an_others_line_always_requires_approval(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-40.00", batch="Spreadsheet", rc="RC-SS")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    line = result.lines.iloc[0]
    assert line["normalised_class"] == "Others"
    assert bool(line["approval_required"]) is True


# --------------------------------------------------------------------------
# Eligibility
# --------------------------------------------------------------------------


def test_a_credit_subnominal_is_refused(engine, cfg):
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(Subnominal(code="C100", type="Credit"))
    with pytest.raises(GenerationError, match="Credit"):
        Generator(engine.store, cfg).generate("C100", AUG)


def test_an_inactive_subnominal_is_refused(engine, cfg):
    cfg.subnominals[0].active = False
    with pytest.raises(GenerationError, match="inactive"):
        Generator(engine.store, cfg).generate("M692", AUG)


def test_an_unknown_subnominal_is_refused(engine, cfg):
    with pytest.raises(GenerationError):
        Generator(engine.store, cfg).generate("NOPE", AUG)


def test_a_period_before_the_cutover_is_refused(engine, cfg):
    """The baseline starts at the cutover; nothing before it is generated."""
    assert cfg.subnominals[0].cutover_period == "2026-07"
    with pytest.raises(GenerationError, match="cutover"):
        Generator(engine.store, cfg).generate("M692", "2026-06")
    # The cutover month itself is in scope.
    Generator(engine.store, cfg).generate("M692", "2026-07")


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def test_persisting_a_run_writes_every_table_or_none(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-20.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [slp_row("-20.00")]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    engine.generator.persist(result, actor="test.actor")
    assert engine.store.count("processing_run") == 1
    assert engine.store.count("document_line") == 1

    # A re-run of the same month replaces its lines rather than adding to them.
    again = engine.generator.generate("M692", AUG)
    engine.generator.persist(again, actor="test.actor")
    assert engine.store.count("document_line") == 1
    assert engine.store.count("processing_run") == 2       # both runs are recorded


def test_a_draft_run_moves_nothing_into_the_pool(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-20.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    engine.generator.persist(result, actor="test.actor")
    assert engine.store.count("exception_line") == 0


def test_the_run_records_its_rule_version_and_inputs(engine, fixtures, cfg):
    registration = engine.intake.register(
        fixtures.of("of.txt", [of_row("-20.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", [slp_row("-20.00")]),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    result = engine.generator.generate("M692", AUG)
    engine.generator.persist(result, actor="test.actor")
    run = engine.store.read("processing_run").iloc[0]
    assert run["rule_version"] == cfg.rule_version
    assert run["created_by"] == "test.actor"
    assert registration.source_file_id in result.source_file_ids
