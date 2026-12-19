"""The acceptance scenarios of specification section 20, T01 to T18.

Each test names the scenario it covers and asserts the stated pass criteria.
The numbers are the specification's own illustrative figures where it gives
them; where it does not, they are chosen to sit on a rule's boundary.

T17 and T18 are partly environmental.  What is testable here - that unreleased
work is invisible, that a retry duplicates nothing, and that a failed write
publishes nothing - is tested.  What needs a stopped worker, a restored
backup or production-shaped volume is named in the test and left to the
deployment's own acceptance run rather than pretended at.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from nominal_recon.ccd_match import (
    AMBIGUOUS,
    MATCHED,
    NO_MATCH,
    PARTIAL,
    CcdArchive,
    InvoiceKey,
    OfInvoice,
    match_invoice,
    of_invoices,
)
from nominal_recon.fx import RateBook
from nominal_recon.generation import Generator
from nominal_recon.money import SCALE_SOURCE
from nominal_recon.offsets import (
    APPROVAL_REQUIRED,
    AUTO_ELIGIBLE,
    BLOCKED,
    NotAuthorisedError,
    OffsetEngine,
)
from nominal_recon.release import NotAuthorisedError as ReleaseNotAuthorised
from nominal_recon.release import ReleaseError
from nominal_recon.storage import StaleWriteError

from .conftest import AUG, AUG_START, OCT_START, SEP, SEP_START, of_row

S = 10**SCALE_SOURCE


# ===========================================================================
# Helpers
# ===========================================================================


def register(engine, fixtures, **files):
    """Register a set of named files, returning their registrations."""
    out = {}
    for name, (path, source_type, start, extra) in files.items():
        out[name] = engine.intake.register(
            path,
            source_type=source_type,
            declared_coverage_start=start,
            target_subnominal="M692",
            **extra,
        )
    return out


def simple_month(engine, fixtures, period_label, period, amount, document):
    """An OF month explained by one IT exchange line of the same amount."""
    engine.intake.register(
        fixtures.of(f"of_{period}.txt", [of_row(amount, period=period_label)]),
        source_type="OF",
        declared_coverage_start=dt.date(int(period[:4]), int(period[5:]), 1),
        target_subnominal="M692",
    )
    engine.intake.register(
        fixtures.it_exchange(
            f"it_{period}.xlsx",
            [("176", "R" if amount.startswith("-") else "S", document,
              amount.lstrip("-"), "17029692", f"{period}-05", "E", "26-27",
              "F", "26-27", "1")],
        ),
        source_type="IT_EXCHANGE",
        declared_coverage_start=dt.date(int(period[:4]), int(period[5:]), 1),
        target_subnominal="M692",
    )


def pool_line(lid, document, klass, aed, *, source="SLP", approval=False,
              period=AUG, version=1):
    now = dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc)
    return {
        "exception_line_id": lid, "origin": "RELEASE", "release_id": "REL",
        "opening_item_id": None, "line_id": lid, "nominal": "17029",
        "subnominal_id": "M692", "origin_period": period, "source_type": source,
        "carrier": "176", "document": document, "raw_class": klass,
        "normalised_class": klass, "approval_required": approval,
        "signed_aed": aed, "billed_amount": None, "billing_currency": "AED",
        "entered_amount": None, "entered_currency": "AED", "rc": "RC",
        "invoice_ref": None, "status": "OPEN", "row_version": version,
        "reco_id": None, "impact_carry": False, "reason_codes": None,
        "opened_at": now, "updated_at": now,
    }


def ccd_record(line_id, ref, currency, month, billed, *, business_key=None,
               document="T1"):
    return {
        "ccd_line_id": line_id, "generation": "Official", "coverage_month": month,
        "invoice_ref_of_format": ref, "billing_currency": currency,
        "billed_signed": int(billed * S), "carrier": "176", "document": document,
        "business_key": business_key or f"176|{document}|{ref}|{currency}|{billed}",
        "source_file_id": "C1", "source_row": 0,
    }


# ===========================================================================
# T01 Opening
# ===========================================================================


def test_t01_opening_baseline_ties_and_original_rows_remain_auditable(
    engine, fixtures, cfg
):
    """T01: cutover at July with known signed rows; a mismatching control."""
    engine.intake.register(
        fixtures.opening(
            "opening.xlsx",
            [("M692", "DOC-1", "2026-05", "600.00", "600.00", "Refund", "SLP3209", "AED", ""),
             ("M692", "DOC-2", "2026-06", "400.00", "400.00", "Refund", "SLP3209", "AED", "")],
        ),
        source_type="OPENING",
        declared_coverage_start=dt.date(2026, 7, 1),
        target_subnominal="M692",
    )
    assert engine.releases.admit_opening(
        "M692", actor="finance.lead", authorised=True
    ) == 2

    # the original rows are still there, unchanged, beside the pool
    original = engine.store.read("opening_item", scaled=True)
    assert len(original) == 2
    assert original["outstanding_aed"].sum() == 100_000

    # a control that does not match the baseline reports a variance, and the
    # baseline is not adjusted to make it agree
    engine.store.write(
        "closing_control",
        pd.DataFrame([{
            "closing_control_id": "CL1", "nominal": "17029", "subnominal_id": "M692",
            "period": "2026-07", "closing_aed": 99_000,
            "source_reference": "OF close Jul-26", "source_version": "v1",
            "source_file_id": "manual", "source_row": 0,
            "ingested_at": dt.datetime.now(dt.timezone.utc),
        }]),
    )
    position = engine.position("M692", "2026-07")
    assert position.open_pool_scaled == 100_000
    assert position.closing_variance_scaled == -1_000
    assert any(f.code == "CLOSING_VARIANCE" for f in position.findings)


# ===========================================================================
# T02 Sequence and scope
# ===========================================================================


def test_t02_september_cannot_commit_before_august(engine, fixtures):
    """T02: queue September first; August has not been released."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    simple_month(engine, fixtures, "SEP", SEP, "-50.00", "DOC-S")

    september = engine.generator.generate("M692", SEP)
    assert september.tied

    gap = engine.releases.period_gap("M692", SEP)
    assert gap is not None and gap.code == "PERIOD_GAP"
    with pytest.raises(ReleaseError, match="PERIOD_GAP"):
        engine.releases.release(september, actor="finance.lead", authorised=True)

    # August releases, and only then does September become releasable
    august = engine.generator.generate("M692", AUG)
    engine.releases.release(august, actor="finance.lead", authorised=True)
    assert engine.releases.watermark("M692") == AUG
    assert engine.releases.period_gap("M692", SEP) is None


def test_t02_a_failed_subnominal_does_not_stop_an_unrelated_one(engine, fixtures, cfg):
    """T02: in parallel another subnominal is ready."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(
        Subnominal(code="M700", type="Exception", account_codes=["17029700"],
                   cutover_period="2026-07")
    )
    # M692 has an OF movement nothing explains; M700 nets to nothing.
    engine.intake.register(
        fixtures.of(
            "of.txt",
            [of_row("-77.77", period="AUG"),
             of_row("0.00", period="AUG", subnominal="M700")],
        ),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    # The two other required monthly files exist but carry nothing for August.
    engine.intake.register(
        fixtures.slp("slp.txt", []), source_type="SLP3209",
        declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.ccd("ccd.csv", []), source_type="CCD4009",
        declared_coverage_start=AUG_START,
    )
    cfg.release.allow_zero_activity_release = True

    results = engine.run_all(AUG)
    assert results["M692"].generation is not None       # it got past staging
    assert not results["M692"].generation.releasable    # and failed on its own
    assert results["M692"].generation.blocked_by == ["OF_VARIANCE"]
    assert results["M700"].generation.releasable        # unaffected
    assert results["M700"].generation.tie_out.variance_scaled == 0


# ===========================================================================
# T03 Monthly tie versus the close
# ===========================================================================


def test_t03_the_monthly_tie_is_separate_from_the_closing_variance(engine, fixtures):
    """T03: August ties at -200.00 while the independent close differs by 0.05."""
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-200.00", period="AUG")]),
        source_type="OF", declared_coverage_start=AUG_START, target_subnominal="M692",
    )
    engine.intake.register(
        fixtures.it_exchange(
            "it.xlsx",
            [("176", "R", "DOC-A", "200.00", "17029692", "2026-08-05",
              "E", "26-27", "F", "26-27", "1")],
        ),
        source_type="IT_EXCHANGE", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    engine.intake.register(
        fixtures.closing(
            "closing.xlsx",
            [("17029", "M692", "Aug-26", "-199.95", "OF close Aug-26", "v1")],
        ),
        source_type="CLOSING", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )

    result = engine.generator.generate("M692", AUG)
    assert result.tie_out.variance_scaled == 0        # the monthly tie passed
    assert result.releasable

    engine.releases.release(result, actor="finance.lead", authorised=True)
    position = engine.position("M692", AUG)
    assert position.closing_variance_scaled == 5      # -199.95 - (-200.00)
    assert any(f.code == "CLOSING_VARIANCE" for f in position.findings)

    # no artificial balancing line was created to make the close agree
    pool = engine.open_pool("M692")
    assert len(pool) == 1
    assert "BALANC" not in "".join(str(v) for v in pool["source_type"]).upper()


# ===========================================================================
# T04 Missing controls
# ===========================================================================


def test_t04_missing_is_distinguished_from_a_genuine_zero(engine, fixtures, cfg):
    """T04: no applicable OF rows, compared with an approved zero month."""
    absent = engine.generator.generate("M692", AUG)
    assert absent.tie_out.of_rows == 0
    assert any(f.code == "FILE_REQUIRED" for f in absent.findings)
    assert not absent.releasable                      # never a fabricated zero

    with pytest.raises(ReleaseError):
        engine.releases.release(absent, actor="finance.lead", authorised=True)

    # an approved zero month, with the policy that permits it, is different
    cfg.release.allow_zero_activity_release = True
    engine.intake.register(
        fixtures.of("of_zero.txt", [of_row("0.00", period="SEP")]),
        source_type="OF", declared_coverage_start=SEP_START, target_subnominal="M692",
    )
    zero = engine.generator.generate("M692", SEP)
    assert zero.tie_out.of_rows == 1
    assert zero.tie_out.of_control_scaled == 0
    assert zero.releasable


def test_t04_an_invalid_of_row_is_rejected_with_a_reason(engine, fixtures):
    """T04: an invalid file does not become an empty month."""
    registration = engine.intake.register(
        fixtures.of("of.txt", [of_row("not a number", period="AUG")]),
        source_type="OF", declared_coverage_start=AUG_START, target_subnominal="M692",
    )
    assert registration.rejected_row_count == 1
    rejects = engine.store.read("reject_row")
    assert rejects.loc[0, "reason_code"] == "INVALID_AMOUNT"


# ===========================================================================
# T05 Fan-out
# ===========================================================================


def test_t05_conflicting_of_invoice_rows_block_rather_than_double(cfg):
    """T05: one CCD line against two OF rows with conflicting invoice dates."""
    of = pd.DataFrame([
        {"of_line_id": "o1", "invoice_ref_normalised": "3950992627R",
         "entered_currency": "EUR", "entered_amount": 100 * S,
         "invoice_month": "2026-08"},
        {"of_line_id": "o2", "invoice_ref_normalised": "3950992627R",
         "entered_currency": "EUR", "entered_amount": 100 * S,
         "invoice_month": "2026-09"},
    ])
    invoices = of_invoices(of, cfg)
    assert len(invoices) == 1                         # one key, two anchors
    assert invoices[0].of_line_ids == ["o1", "o2"]
    assert invoices[0].blocked
    assert any(f.code == "OF_INVOICE_AMBIGUOUS" for f in invoices[0].findings)

    archive = CcdArchive(
        pd.DataFrame([ccd_record("c1", "3950992627R", "EUR", "2026-08", 100)]), cfg
    )
    decision = match_invoice(
        invoices[0], archive, cfg, anchor_month="2026-08", match_id="m1"
    )
    assert decision.outcome == "BLOCKED"
    assert decision.accepted_line_ids == []           # nothing doubled


# ===========================================================================
# T06 Cross-month
# ===========================================================================


def test_t06_only_distinct_verified_lines_count(cfg):
    """T06: EUR 60 current, EUR 40 previous, and a duplicate EUR 40 older."""
    rows = [
        ccd_record("c1", "395R", "EUR", "2026-08", 60),
        ccd_record("c2", "395R", "EUR", "2026-07", 40, business_key="K40"),
        ccd_record("c3", "395R", "EUR", "2026-06", 40, business_key="K40"),
    ]
    archive = CcdArchive(pd.DataFrame(rows), cfg)
    invoice = OfInvoice(InvoiceKey("395R", "EUR"), 100 * S, ["o1"], "2026-08")

    # with cross-month disabled the invoice stays open, nothing allocated
    held = match_invoice(invoice, archive, cfg, anchor_month="2026-08", match_id="m1")
    assert held.outcome == PARTIAL
    assert held.accepted_line_ids == []
    assert "CCD_PARTIAL" in held.reason_codes

    # with it enabled, the two distinct months explain the invoice
    cfg.ccd.cross_month_enabled = True
    taken = match_invoice(invoice, archive, cfg, anchor_month="2026-08", match_id="m2")
    assert taken.outcome == MATCHED
    assert taken.accepted_months == ["2026-07", "2026-08"]
    assert taken.matched_scaled == 100 * S


def test_t06_a_repeated_business_key_is_counted_once(cfg):
    """T06: a mirrored extract must not double an amount."""
    rows = [
        ccd_record("c1", "395R", "EUR", "2026-08", 70, business_key="SAME"),
        ccd_record("c2", "395R", "EUR", "2026-08", 70, business_key="SAME"),
    ]
    archive = CcdArchive(pd.DataFrame(rows), cfg)
    invoice = OfInvoice(InvoiceKey("395R", "EUR"), 70 * S, ["o1"], "2026-08")
    decision = match_invoice(invoice, archive, cfg, anchor_month="2026-08", match_id="m")
    assert decision.outcome == MATCHED
    assert decision.matched_scaled == 70 * S
    assert decision.duplicate_line_ids == ["c2"]
    assert "DUPLICATE_BUSINESS_ROW" in decision.reason_codes


def test_t06_ambiguous_identity_stays_open(cfg):
    """T06: a later month ties alone while earlier lines stay unexplained."""
    cfg.ccd.cross_month_enabled = True
    rows = [
        ccd_record("c1", "395R", "EUR", "2026-08", 15),
        ccd_record("c2", "395R", "EUR", "2026-07", 90),
    ]
    archive = CcdArchive(pd.DataFrame(rows), cfg)
    invoice = OfInvoice(InvoiceKey("395R", "EUR"), 90 * S, ["o1"], "2026-08")
    decision = match_invoice(invoice, archive, cfg, anchor_month="2026-08", match_id="m")
    assert decision.outcome == AMBIGUOUS
    assert decision.accepted_line_ids == []
    assert "CCD_AMBIGUOUS" in decision.reason_codes


# ===========================================================================
# T07 Search order
# ===========================================================================


def test_t07_the_ladder_searches_in_order_and_stops_when_an_invoice_ties(cfg):
    """T07: one invoice ties in the current month, one only in an older file."""
    rows = [
        ccd_record("c1", "AAA", "EUR", "2026-08", 10),
        ccd_record("c2", "BBB", "EUR", "2026-05", 20),
    ]
    archive = CcdArchive(pd.DataFrame(rows), cfg)

    current = match_invoice(
        OfInvoice(InvoiceKey("AAA", "EUR"), 10 * S, ["o1"], "2026-08"),
        archive, cfg, anchor_month="2026-08", match_id="m1",
    )
    assert current.outcome == MATCHED
    assert current.stages_searched == ["current:2026-08"]   # stopped at the tie

    older = match_invoice(
        OfInvoice(InvoiceKey("BBB", "EUR"), 20 * S, ["o2"], "2026-08"),
        archive, cfg, anchor_month="2026-08", match_id="m2",
    )
    assert older.outcome == MATCHED
    assert older.strategy == "older:2026-05"


def test_t07_a_missing_next_month_is_named_not_substituted(cfg):
    """T07: the next official file does not exist yet."""
    archive = CcdArchive(
        pd.DataFrame([ccd_record("c1", "AAA", "EUR", "2026-08", 10)]), cfg
    )
    decision = match_invoice(
        OfInvoice(InvoiceKey("ZZZ", "EUR"), 10 * S, ["o1"], "2026-08"),
        archive, cfg, anchor_month="2026-08", match_id="m",
    )
    assert decision.outcome == NO_MATCH
    assert "next:2026-09" in decision.missing_coverage
    assert "NEXT_CCD_NOT_AVAILABLE" in decision.reason_codes


def test_t07_a_backfill_does_not_rewrite_a_released_month(engine, fixtures):
    """T07: an archive backfill arriving after release changes nothing."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)
    released = engine.releases.release(result, actor="finance.lead", authorised=True)
    before = engine.store.read("exception_line", scaled=True)["signed_aed"].sum()

    engine.intake.register(
        fixtures.ccd(
            "ccd_backfill.csv",
            [["176", "T9", "395099/26-27", "EUR", "80.00", "Refund", "15-AUG-2026",
              "15-AUG-2026", "B1", "EUR", "80.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    after = engine.store.read("exception_line", scaled=True)["signed_aed"].sum()
    assert after == before
    assert engine.releases.releases("M692").iloc[0]["release_id"] == released.release_id


# ===========================================================================
# T08 FX
# ===========================================================================


def test_t08_charge_amount_is_never_used_for_the_billed_tie(engine, fixtures, cfg):
    """T08: the charge currency differs from the billing currency."""
    engine.intake.register(
        fixtures.ccd(
            "ccd.csv",
            [["176", "T1", "395099/26-27", "EUR", "80.00", "Refund", "15-AUG-2026",
              "15-AUG-2026", "B1", "USD", "95.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    line = engine.store.read("ccd_line", scaled=True).iloc[0]
    assert line["billed_signed"] == 80 * S            # the comparison basis
    assert line["charge_signed"] == 95 * S           # preserved, never substituted
    assert line["billing_currency"] == "EUR"
    assert line["charge_currency"] == "USD"


def test_t08_a_missing_or_duplicate_rate_blocks_the_aed_path(cfg):
    """T08: the billed tie is exact but the approved rate is missing."""
    book = RateBook(
        pd.DataFrame([
            {"rate_currency": "USD", "rate_month": "2026-08",
             "rate_to_aed": 36725000000, "rate_record_id": "r1"},
            {"rate_currency": "USD", "rate_month": "2026-08",
             "rate_to_aed": 36730000000, "rate_record_id": "r2"},
            {"rate_currency": "EUR", "rate_month": "2026-08",
             "rate_to_aed": 39372000000, "rate_record_id": "r3"},
        ]),
        cfg,
    )
    missing = book.value(60 * S, SCALE_SOURCE, "GBP", "2026-08")
    assert missing.aed_scaled is None
    assert missing.finding.code == "FX_RATE_MISSING"

    duplicated = book.value(60 * S, SCALE_SOURCE, "USD", "2026-08")
    assert duplicated.aed_scaled is None
    assert duplicated.finding.code == "FX_RATE_NONUNIQUE"

    # a rate exists for August but not September: no nearby month is borrowed
    wrong_month = book.value(60 * S, SCALE_SOURCE, "EUR", "2026-09")
    assert wrong_month.aed_scaled is None
    assert wrong_month.finding.code == "FX_RATE_MISSING"

    valued = book.value(60 * S, SCALE_SOURCE, "EUR", "2026-08")
    assert valued.aed_scaled == 23623           # 60.00 x 3.9372, rounded once


def test_t08_the_of_invoice_month_decides_the_rate(engine, fixtures, cfg):
    """T08: valuation uses the OF invoice month, not the run period."""
    engine.intake.register(
        fixtures.of(
            "of.txt",
            [of_row("236.23", period="AUG", entered="60.00", currency="EUR",
                    invoice="3950992627R", invoice_date="15-JUL-2026")],
        ),
        source_type="OF", declared_coverage_start=AUG_START, target_subnominal="M692",
    )
    engine.intake.register(
        fixtures.ccd(
            "ccd.csv",
            [["176", "T1", "395099/26-27", "EUR", "60.00", "Refund", "15-AUG-2026",
              "15-AUG-2026", "B1", "EUR", "60.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    # July has a rate; August deliberately has a different one.
    engine.intake.register(
        fixtures.fx("fx.xlsx", [("EUR", "Jul-26", "3.9372", ""),
                                ("EUR", "Aug-26", "9.9999", "")]),
        source_type="FX_RATE", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    result = engine.generator.generate("M692", AUG)
    ccd_lines = result.lines.loc[result.lines["source_type"] == "CCD"]
    assert len(ccd_lines) == 1
    assert ccd_lines.iloc[0]["generated_aed"] == 23623      # the July rate
    assert result.tie_out.variance_scaled == 0


# ===========================================================================
# T09 Manual and Spreadsheet overlap
# ===========================================================================


def test_t09_an_overlapping_of_row_contributes_once(engine, fixtures):
    """T09: one OF row satisfies both legacy filters."""
    engine.intake.register(
        fixtures.of(
            "of.txt",
            [of_row("-40.00", period="AUG", batch="Spreadsheet", seq="SEQ-X",
                    rc="RC-SS")],
        ),
        source_type="OF", declared_coverage_start=AUG_START, target_subnominal="M692",
    )
    result = engine.generator.generate("M692", AUG)
    assert len(result.lines) == 1                       # not two contributions
    assert result.lines.iloc[0]["source_type"] == "SPREADSHEET"
    assert result.tie_out.variance_scaled == 0          # counted exactly once
    assert any(f.code == "MANUAL_SPREADSHEET_OVERLAP" for f in result.findings)


def test_t09_an_unusable_rc_is_flagged_and_the_amount_is_kept(engine, fixtures):
    """T09: the RC cannot serve as a document; the amount is not discarded."""
    engine.intake.register(
        fixtures.of(
            "of.txt",
            [of_row("-40.00", period="AUG", batch="Spreadsheet", seq="SEQ-X", rc="")],
        ),
        source_type="OF", declared_coverage_start=AUG_START, target_subnominal="M692",
    )
    result = engine.generator.generate("M692", AUG)
    line = result.lines.iloc[0]
    assert pd.isna(line["document"])
    assert "DOCUMENT_MISSING" in (line["reason_codes"] or "")
    assert line["generated_aed"] == -4000               # the money is still there
    assert result.tie_out.variance_scaled == 0


# ===========================================================================
# T10 Class rules
# ===========================================================================


def test_t10_auto_offset_is_same_class_same_document_only(engine, cfg):
    """T10: Sale, Refund and special-source candidates on one document."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("S1", "DOC-A", "Sale", 10000),
        pool_line("S2", "DOC-A", "Sale", -9999),
        pool_line("M1", "DOC-B", "Sale", 10000),
        pool_line("M2", "DOC-B", "Refund", -9999),
        pool_line("P1", "DOC-C", "Others", 10000, source="SPREADSHEET", approval=True),
        pool_line("P2", "DOC-C", "Others", -9999, source="SPREADSHEET", approval=True),
        pool_line("X1", "DOC-D", "Sale", 10000),
        pool_line("Y1", "DOC-E", "Sale", -10000),
    ]))
    routes = {p.document: p.route for p in OffsetEngine(engine.store, cfg).propose("M692")}
    assert routes["DOC-A"] == AUTO_ELIGIBLE             # Sale with Sale
    assert routes["DOC-B"] == APPROVAL_REQUIRED         # Sale with Refund, never auto
    assert routes["DOC-C"] == APPROVAL_REQUIRED         # special source
    assert "DOC-D" not in routes and "DOC-E" not in routes   # different documents


def test_t10_a_special_source_never_auto_clears_even_at_zero(engine, cfg):
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("P1", "DOC-C", "Others", 10000, source="SPREADSHEET", approval=True),
        pool_line("P2", "DOC-C", "Others", -10000, source="SPREADSHEET", approval=True),
    ]))
    engine_offsets = OffsetEngine(engine.store, cfg)
    proposal = engine_offsets.propose("M692")[0]
    assert proposal.residual_scaled == 0
    assert proposal.route == APPROVAL_REQUIRED
    with pytest.raises(NotAuthorisedError):
        engine_offsets.commit(proposal, actor="reviewer")


# ===========================================================================
# T11 Tolerance boundaries
# ===========================================================================


@pytest.mark.parametrize(
    "second,residual,expected_route",
    [
        (-10002, -2, APPROVAL_REQUIRED),   # -0.02 is outside the level
        (-10001, -1, AUTO_ELIGIBLE),       # -0.01 is inside, inclusive
        (-10000, 0, AUTO_ELIGIBLE),        #  0.00 is inside
        (-9999, 1, AUTO_ELIGIBLE),         # +0.01 is inside, inclusive
        (-9998, 2, APPROVAL_REQUIRED),     # +0.02 is outside
    ],
)
def test_t11_every_boundary_of_the_offset_level(
    engine, cfg, second, residual, expected_route
):
    """T11: two opposite signed lines at each boundary of the rule."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 10000),
        pool_line("B", "DOC-A", "Sale", second),
    ]))
    proposal = OffsetEngine(engine.store, cfg).propose("M692")[0]
    assert proposal.residual_scaled == residual
    assert proposal.route == expected_route


def test_t11_a_lone_small_balance_does_not_clear(engine, cfg):
    """T11: a lone +0.01 is not cleared merely for being small."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 1),
        pool_line("B", "DOC-A", "Sale", 1),
    ]))
    proposal = OffsetEngine(engine.store, cfg).propose("M692")[0]
    assert proposal.residual_scaled == 2
    assert proposal.route == BLOCKED
    assert "no offsetting signs" in proposal.blocked_reason


def test_t11_exclusive_interpretation_is_available_without_code_change(engine, cfg):
    """T11: inclusive versus exactly-one-cent is a configured decision."""
    cfg.thresholds.auto_offset_inclusive = False
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 10000),
        pool_line("B", "DOC-A", "Sale", -9999),
    ]))
    proposal = OffsetEngine(engine.store, cfg).propose("M692")[0]
    assert proposal.residual_scaled == 1
    assert proposal.route == APPROVAL_REQUIRED


# ===========================================================================
# T12 Approval race
# ===========================================================================


def test_t12_one_financial_commit_per_line(engine, cfg):
    """T12: two reviewers select overlapping items at the same time."""
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 10000),
        pool_line("B", "DOC-A", "Sale", -9999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    first = offsets.propose("M692")[0]
    second = offsets.propose("M692")[0]      # the other reviewer's selection

    offsets.commit(first, actor="reviewer.a", approver="finance.lead", authorised=True)

    with pytest.raises(StaleWriteError):
        offsets.commit(second, actor="reviewer.b", approver="finance.lead",
                       authorised=True)

    # exactly one reconciliation, one impact contribution, and no partial
    # consumption of the remaining members
    assert len(engine.store.read("reconciliation")) == 1
    assert len(engine.store.read("exchange_impact_contribution")) == 1
    assert len(engine.store.read("reconciliation_line")) == 2


def test_t12_a_stale_version_is_refused_before_anything_moves(engine, cfg):
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 10000),
        pool_line("B", "DOC-A", "Sale", -9999),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    proposal = offsets.propose("M692")[0]
    # someone else touches a line, bumping its version
    engine.store.update_rows(
        "exception_line",
        partition={"subnominal_id": "M692"},
        key_column="exception_line_id",
        updates={"A": {"rc": "RC-CHANGED"}},
    )
    with pytest.raises(StaleWriteError):
        offsets.commit(proposal, actor="reviewer.b", approver="finance.lead",
                       authorised=True)
    assert engine.store.count("reconciliation") == 0
    assert engine.store.count("exchange_impact_contribution") == 0


# ===========================================================================
# T13 Signed daily impact
# ===========================================================================


def test_t13_daily_impact_is_signed_summed_and_not_backdated(engine, cfg):
    """T13: two +0.01 groups for M692, and a -0.01 group elsewhere."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(Subnominal(code="M700", account_codes=["17029700"]))
    rows = [
        pool_line("A1", "DOC-A", "Sale", 10000),
        pool_line("A2", "DOC-A", "Sale", -9999),
        pool_line("B1", "DOC-B", "Sale", 20000),
        pool_line("B2", "DOC-B", "Sale", -19999),
    ]
    other = [dict(r, subnominal_id="M700",
                  exception_line_id=f"O{i}") for i, r in enumerate(rows[:2])]
    other[0]["signed_aed"] = -10000
    other[1]["signed_aed"] = 9999
    engine.store.write("exception_line", pd.DataFrame(rows + other))

    offsets = OffsetEngine(engine.store, cfg)
    # the OF period is August; the offsets actually happen in September
    moment = dt.datetime(2026, 9, 2, 6, 0, tzinfo=dt.timezone.utc)
    for proposal in offsets.propose("M692"):
        if proposal.route == AUTO_ELIGIBLE:
            offsets.commit(proposal, actor="a", approver="finance.lead",
                           authorised=True, moment=moment)
    for proposal in offsets.propose("M700"):
        if proposal.route == AUTO_ELIGIBLE:
            offsets.commit(proposal, actor="a", approver="finance.lead",
                           authorised=True, moment=moment)

    m692 = offsets.exchange_impact("M692")
    m700 = offsets.exchange_impact("M700")
    assert len(m692) == 1
    assert str(m692.iloc[0]["offset_date"])[:10] == "2026-09-02"   # not Aug month end
    # Decimal, compared exactly: an approximate equality on money would pass
    # for a figure that is wrong in the last place.
    assert m692.iloc[0]["impact_aed"] == Decimal("0.02")
    assert m692.iloc[0]["contributions"] == 2                   # both groups linked
    assert m700.iloc[0]["impact_aed"] == Decimal("-0.01")       # kept separate


# ===========================================================================
# T14 Release retry
# ===========================================================================


def test_t14_an_identical_release_retry_duplicates_nothing(engine, fixtures):
    """T14: retry the identical release after the first one committed."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)

    first = engine.releases.release(result, actor="finance.lead", authorised=True)
    pool_after_first = engine.store.count("exception_line")

    second = engine.releases.release(result, actor="finance.lead", authorised=True)
    assert second.release_id == first.release_id
    assert second.repeated is True
    assert engine.store.count("exception_line") == pool_after_first
    assert len(engine.releases.releases("M692", active_only=False)) == 1
    assert engine.store.count("exchange_impact_contribution") == 0


# ===========================================================================
# T15 Tags
# ===========================================================================


def test_t15_a_replacement_run_clears_a_hit_that_is_no_longer_there(
    engine, fixtures
):
    """T15: tagged in October, absent from December's half-month data."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)
    engine.releases.release(result, actor="finance.lead", authorised=True)

    engine.intake.register(
        fixtures.ccd(
            "ccd_oct.csv",
            [["176", "DOC-A", "395099/26-27", "AED", "1.00", "Sale", "15-OCT-2026",
              "15-OCT-2026", "B1", "AED", "1.00", "P", "O", "CARD", "ACQ"]],
        ),
        source_type="CCD4009", generation="Interim",
        declared_coverage_start=OCT_START, target_subnominal="M692",
    )
    october = engine.tag("2026-10")
    assert october.status == "Published"
    assert october.tags_written == 1

    engine.intake.register(
        fixtures.ccd(
            "ccd_dec.csv",
            [["176", "DOC-OTHER", "395100/26-27", "AED", "1.00", "Sale",
              "15-DEC-2026", "15-DEC-2026", "B1", "AED", "1.00", "P", "O",
              "CARD", "ACQ"]],
        ),
        source_type="CCD4009", generation="Interim",
        declared_coverage_start=dt.date(2026, 12, 1), target_subnominal="M692",
    )
    december = engine.tag("2026-12")
    assert december.status == "Published"
    assert december.tags_written == 0
    assert december.tags_cleared == 1
    assert len(engine.tagger.tags("M692")) == 0      # blank, not a stale October


def test_t15_tagging_creates_no_exception_and_moves_no_amount(engine, fixtures):
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)
    engine.releases.release(result, actor="finance.lead", authorised=True)
    before = engine.store.read("exception_line", scaled=True)
    watermark = engine.releases.watermark("M692")

    engine.tag("2026-10")

    after = engine.store.read("exception_line", scaled=True)
    assert len(after) == len(before)
    assert after["signed_aed"].sum() == before["signed_aed"].sum()
    assert sorted(after["status"]) == sorted(before["status"])
    assert engine.releases.watermark("M692") == watermark


def test_t15_an_out_of_scope_subnominal_keeps_its_tags(engine, cfg, fixtures):
    """T15: run December for M692 only."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(Subnominal(code="M700", account_codes=["17029700"]))
    engine.store.write("document_tag", pd.DataFrame([{
        "tag_id": "T-OTHER", "tag_run_id": "TAG-OLD", "subnominal_id": "M700",
        "exception_line_id": "L-OTHER", "document": "DOC-Z",
        "lookup_month": "2026-07", "found_in_ccd": True, "found_in_slp": False,
        "source_hits": "c1", "snapshot_version": 1,
        "published_at": dt.datetime.now(dt.timezone.utc),
    }]))
    engine.tag("2026-12", subnominals=["M692"])
    assert len(engine.tagger.tags("M700")) == 1      # untouched


# ===========================================================================
# T16 Authorisation
# ===========================================================================


def test_t16_prohibited_writes_fail_regardless_of_any_interface(engine, fixtures, cfg):
    """T16: unassigned actor, inactive subnominal, missing release authority."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)

    # no release authority
    with pytest.raises(ReleaseNotAuthorised):
        engine.releases.release(result, actor="viewer")
    assert engine.store.count("period_release") == 0

    # a direct manual offset without authority
    engine.store.write("exception_line", pd.DataFrame([
        pool_line("A", "DOC-A", "Sale", 10000),
        pool_line("B", "DOC-B", "Sale", -10000),
    ]))
    offsets = OffsetEngine(engine.store, cfg)
    manual = offsets.manual_group("M692", ["A", "B"])
    with pytest.raises(NotAuthorisedError):
        offsets.commit(manual, actor="viewer", manual=True, reason_note="because")
    assert engine.store.count("reconciliation") == 0

    # an inactive subnominal is read-only
    cfg.subnominals[0].active = False
    with pytest.raises(ReleaseError, match="inactive"):
        engine.releases.release(result, actor="finance.lead", authorised=True)
    with pytest.raises(Exception, match="inactive"):
        Generator(engine.store, cfg).generate("M692", AUG)


def test_t16_a_credit_subnominal_is_never_routed_through_the_exception_engine(
    engine, cfg
):
    """Rule CRD-01: only the Exception workflow is specified."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(
        Subnominal(code="C100", type="Credit", account_codes=["17029100"])
    )
    with pytest.raises(Exception, match="Credit"):
        Generator(engine.store, cfg).generate("C100", AUG)
    assert "C100" not in [s.code for s in cfg.processable_subnominals]


# ===========================================================================
# T17 Recovery (what is testable without stopping a worker)
# ===========================================================================


def test_t17_unreleased_work_is_invisible_to_the_pool(engine, fixtures):
    """T17: unreleased staging stays invisible."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)
    engine.generator.persist(result, actor="test.actor")

    assert engine.store.count("document_line") == 1     # the draft exists
    assert engine.store.count("exception_line") == 0    # the pool does not see it
    assert engine.store.count("period_release") == 0


def test_t17_a_failed_write_publishes_nothing(engine, fixtures):
    """T17: a release either fully exists or does not."""
    simple_month(engine, fixtures, "AUG", AUG, "-100.00", "DOC-A")
    result = engine.generator.generate("M692", AUG)

    # break the second write of the transaction, after the first has happened
    original = engine.store.write
    calls = {"n": 0}

    def failing(table, frame, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("worker stopped")
        return original(table, frame, **kwargs)

    engine.store.write = failing
    with pytest.raises(RuntimeError):
        engine.releases.release(result, actor="finance.lead", authorised=True)
    engine.store.write = original

    assert engine.store.count("period_release") == 0
    assert engine.store.count("exception_line") == 0

    # and the same release then succeeds cleanly
    released = engine.releases.release(result, actor="finance.lead", authorised=True)
    assert engine.store.count("period_release") == 1
    assert released.repeated is False


@pytest.mark.skip(
    reason="T17 also requires stopping a worker mid-import and restoring an "
    "approved backup; that belongs to the deployment's acceptance run, not to "
    "a unit test, and is not simulated here."
)
def test_t17_restore_from_an_approved_backup():  # pragma: no cover
    raise AssertionError("run in the deployment environment")


# ===========================================================================
# T18 Scale (shape, not production volume)
# ===========================================================================


def test_t18_a_large_month_stays_exact_and_does_not_double_clear(engine, cfg):
    """T18: many lines, checked for financial consistency rather than latency."""
    rows = []
    for i in range(2000):
        rows.append(pool_line(f"L{i:05d}", f"DOC-{i // 2:05d}", "Sale",
                              10000 if i % 2 == 0 else -9999))
    engine.store.write("exception_line", pd.DataFrame(rows))

    offsets = OffsetEngine(engine.store, cfg)
    proposals = offsets.propose("M692")
    assert len(proposals) == 1000
    assert all(p.route == AUTO_ELIGIBLE for p in proposals)

    for proposal in proposals[:50]:
        offsets.commit(proposal, actor="a", approver="finance.lead", authorised=True)

    memberships = engine.store.read("reconciliation_line")
    assert len(memberships) == 100
    assert memberships["exception_line_id"].nunique() == 100   # no line cleared twice

    pool = engine.store.read("exception_line", scaled=True)
    cleared = pool.loc[pool["status"] == "OFFSET"]
    assert len(cleared) == 100
    # 50 groups of +0.01 make exactly +0.50 of impact, carried as 50 open lines
    carries = pool.loc[pool["impact_carry"] & (pool["status"] == "OPEN")]
    assert len(carries) == 50
    assert carries["signed_aed"].sum() == 50


@pytest.mark.skip(
    reason="T18 also requires production-shaped volume with measured latency, "
    "queue pressure and browser memory against agreed targets; those targets "
    "and that environment are not available here."
)
def test_t18_production_shaped_volume_and_latency():  # pragma: no cover
    raise AssertionError("run in the deployment environment")
