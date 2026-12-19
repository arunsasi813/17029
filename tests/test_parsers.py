"""Source parser contracts (specification section 13)."""

from __future__ import annotations

import datetime as dt

import pytest

from nominal_recon.parsers import parser_for
from nominal_recon.parsers.base import parse_date, parse_period, shift_month
from nominal_recon.parsers.ccd4009 import apply_sale_sign, normalise_invoice_ref
from nominal_recon.parsers.it_exchange import apply_procedure_sign, label_for
from nominal_recon.parsers.slp3209 import classify, split_other_reference

from .conftest import of_row


# ---------------------------------------------------------------------------
# Dates and periods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("15-OCT-2026", dt.date(2026, 10, 15)),   # the "T" in OCT is not a time marker
        ("15-oct-2026", dt.date(2026, 10, 15)),
        ("2026-10-15T09:30:00Z", dt.date(2026, 10, 15)),
        ("2026-10-15 09:30:00+04:00", dt.date(2026, 10, 15)),
        ("15/10/2026", dt.date(2026, 10, 15)),
        ("20261015", dt.date(2026, 10, 15)),
    ],
)
def test_dates_parse_under_explicit_rules(text, expected):
    assert parse_date(text) == expected


def test_an_unrecognised_date_is_refused_not_guessed():
    with pytest.raises(ValueError, match="unrecognised date"):
        parse_date("sometime in October")


@pytest.mark.parametrize(
    "raw,year,expected",
    [
        ("AUG-26", None, "2026-08"),
        ("AUG", "2026", "2026-08"),
        ("2026-08", None, "2026-08"),
        ("08", "26", "2026-08"),
        ("8", "2026", "2026-08"),
    ],
)
def test_periods_parse_in_every_supplied_shape(raw, year, expected):
    assert parse_period(raw, year) == expected


def test_month_arithmetic_crosses_year_ends():
    assert shift_month("2026-01", -1) == "2025-12"
    assert shift_month("2026-12", 1) == "2027-01"


# ---------------------------------------------------------------------------
# SLP3209
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reference,expected",
    [
        ("176/3950992627/26-27", ("176", "3950992627", True)),
        ("176/ABC123/X", ("176", "ABC123", True)),
        ("176/", ("176", None, False)),
        ("176//26-27", ("176", None, False)),
        ("", (None, None, False)),
        (None, (None, None, False)),
    ],
)
def test_other_reference_middle_segment(reference, expected):
    # The financial year "26-27" holds a hyphen; only the slash separates
    # segments, so the hyphen must not split the reference.
    assert split_other_reference(reference) == expected


def test_pax_level2_class_follows_the_default_currency_sign():
    assert classify("PAX Level2", 100) == "Sale"
    assert classify("PAX Level2", -100) == "Refund"
    assert classify("PAX Level2", 0) == "Others"
    assert classify("Something Else", 100) == "Others"


def test_slp_excludes_the_pge_journal_sources_without_rejecting_them(fixtures, cfg):
    path = fixtures.slp(
        "slp.txt",
        [
            ["JV1", "26-27", "PAX Level2", "176/DOC-A/26-27", "17029692", "CC1",
             "RC1", "AED", "-10.00", "-10.00", "15-AUG-2026"],
            ["JV2", "26-27", "PGE Invoice", "176/DOC-B/26-27", "17029692", "CC1",
             "RC2", "AED", "99.00", "99.00", "15-AUG-2026"],
            ["JV3", "26-27", "PGE Exchange Rate JV", "176/DOC-C/26-27", "17029692",
             "CC1", "RC3", "AED", "5.00", "5.00", "15-AUG-2026"],
        ],
    )
    result = parser_for("SLP3209")(path, cfg=cfg, source_file_id="S1")
    assert result.observed_row_count == 3
    assert result.accepted_row_count == 1
    assert result.rejected_row_count == 0           # excluded, not rejected
    assert result.metadata["excluded_jv_source_rows"] == 2


def test_a_blank_rc_stays_blank(fixtures, cfg):
    path = fixtures.slp(
        "slp.txt",
        [["JV1", "26-27", "PAX Level2", "176/DOC-A/26-27", "17029692", "CC1",
          "", "AED", "-10.00", "-10.00", "15-AUG-2026"]],
    )
    result = parser_for("SLP3209")(path, cfg=cfg, source_file_id="S1")
    assert result.frame.loc[0, "rc"] is None


# ---------------------------------------------------------------------------
# CCD4009
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("395099/26-27", ("3950992627R", True)),    # the specification's example
        ("1234/25-26", ("12342526R", True)),
        ("395099-26-27", (None, False)),
        ("ABC/26-27", (None, False)),
        ("", (None, False)),
        (None, (None, False)),
    ],
)
def test_invoice_reference_normalisation(raw, expected, cfg):
    assert normalise_invoice_ref(
        raw, cfg.ccd.invoice_ref_pattern, cfg.ccd.invoice_ref_suffix
    ) == expected


def test_only_a_ccd_sale_is_negated():
    assert apply_sale_sign(6_000000, "Sale") == -6_000000
    assert apply_sale_sign(6_000000, "Refund") == 6_000000
    assert apply_sale_sign(None, "Sale") is None


def test_ccd_is_pipe_delimited_despite_the_csv_extension(fixtures, cfg):
    path = fixtures.ccd(
        "ccd.csv",
        [["176", "T1", "395099/26-27", "EUR", "80.00", "Refund", "15-AUG-2026",
          "15-AUG-2026", "B1", "EUR", "80.00", "P1", "O1", "CARD", "ACQ1"]],
    )
    assert path.suffix == ".csv"
    result = parser_for("CCD4009")(path, cfg=cfg, source_file_id="C1")
    assert result.accepted_row_count == 1
    assert result.frame.loc[0, "invoice_ref_of_format"] == "3950992627R"
    assert result.frame.loc[0, "coverage_month"] == "2026-08"


def test_a_missing_sale_refund_label_is_rejected(fixtures, cfg):
    path = fixtures.ccd(
        "ccd.csv",
        [["176", "T1", "395099/26-27", "EUR", "80.00", "", "15-AUG-2026",
          "15-AUG-2026", "B1", "EUR", "80.00", "P1", "O1", "CARD", "ACQ1"]],
    )
    result = parser_for("CCD4009")(path, cfg=cfg, source_file_id="C1")
    assert result.accepted_row_count == 0
    assert result.rejects[0]["reason_code"] == "INVALID_SCHEMA"


# ---------------------------------------------------------------------------
# IT exchange
# ---------------------------------------------------------------------------


def test_it_exchange_negates_only_a_refund_procedure():
    assert apply_procedure_sign(5_000000, "R") == -5_000000
    assert apply_procedure_sign(5_000000, "S") == 5_000000
    assert label_for("R") == "Refund"
    assert label_for("S") == "Sale"


def test_it_exchange_reads_a_named_sheet_not_the_first_one(fixtures, cfg):
    path = fixtures.it_exchange(
        "it.xlsx",
        [("176", "R", "DOC-A", "50.00", "17029692", "2026-08-10",
          "E1", "26-27", "F1", "26-27", "1")],
        sheet="Select slpmoptrn",
    )
    result = parser_for("IT_EXCHANGE")(
        path, cfg=cfg, source_file_id="I1", sheet="Select slpmoptrn"
    )
    assert result.accepted_row_count == 1
    assert result.frame.loc[0, "exchange_signed"] == -50_000000


def test_an_unmapped_account_is_out_of_scope(fixtures, cfg):
    path = fixtures.it_exchange(
        "it.xlsx",
        [("176", "R", "DOC-A", "50.00", "99999999", "2026-08-10",
          "E1", "26-27", "F1", "26-27", "1")],
    )
    result = parser_for("IT_EXCHANGE")(path, cfg=cfg, source_file_id="I1")
    assert result.rejects[0]["reason_code"] == "SCOPE_UNKNOWN"


# ---------------------------------------------------------------------------
# OF
# ---------------------------------------------------------------------------


def test_of_uses_the_posting_period_not_the_invoice_date(fixtures, cfg):
    path = fixtures.of(
        "of.txt",
        [of_row("-100.00", period="AUG", year="2026",
                invoice="3950992627R", invoice_date="15-SEP-2026")],
    )
    result = parser_for("OF")(path, cfg=cfg, source_file_id="O1")
    assert result.frame.loc[0, "period"] == "2026-08"          # posting period
    assert result.frame.loc[0, "invoice_month"] == "2026-09"   # kept, but separate


def test_of_detects_the_header_after_a_preamble(fixtures, cfg):
    from .conftest import OF_HEADER

    path = fixtures.delimited(
        "of.txt", OF_HEADER, [of_row("-100.00")], "\t",
        preamble=["Oracle Financials extract", "", "Nominal 17029", ""],
    )
    result = parser_for("OF")(path, cfg=cfg, source_file_id="O1")
    assert result.accepted_row_count == 1
    assert result.preamble


def test_an_unmapped_subnominal_is_out_of_scope(fixtures, cfg):
    path = fixtures.of("of.txt", [of_row("-100.00", subnominal="M999")])
    result = parser_for("OF")(path, cfg=cfg, source_file_id="O1")
    assert result.rejects[0]["reason_code"] == "SCOPE_UNKNOWN"


def test_a_blank_accounted_value_is_rejected_not_zeroed(fixtures, cfg):
    path = fixtures.of("of.txt", [of_row("", entered="-100.00")])
    result = parser_for("OF")(path, cfg=cfg, source_file_id="O1")
    assert result.accepted_row_count == 0
    assert result.rejects[0]["reason_code"] == "INVALID_AMOUNT"
    assert "not zero" in result.rejects[0]["message"]


# ---------------------------------------------------------------------------
# FX, opening and closing
# ---------------------------------------------------------------------------


def test_duplicate_fx_keys_withdraw_both_rates(fixtures, cfg):
    path = fixtures.fx(
        "fx.xlsx",
        [("USD", "Aug-26", "3.6725", ""), ("USD", "Aug-26", "3.6730", ""),
         ("EUR", "Aug-26", "3.9372", "")],
    )
    result = parser_for("FX_RATE")(path, cfg=cfg, source_file_id="F1")
    assert sorted(result.frame["rate_currency"]) == ["EUR"]
    assert {r["reason_code"] for r in result.rejects} == {"FX_RATE_NONUNIQUE"}


def test_a_non_positive_rate_is_refused(fixtures, cfg):
    path = fixtures.fx("fx.xlsx", [("EUR", "Aug-26", "0", "")])
    result = parser_for("FX_RATE")(path, cfg=cfg, source_file_id="F1")
    assert result.accepted_row_count == 0


def test_an_opening_item_needs_the_period_it_arose_in(fixtures, cfg):
    path = fixtures.opening(
        "opening.xlsx",
        [("M692", "DOC-A", "", "100.00", "100.00", "Refund", "SLP3209", "AED", "")],
    )
    result = parser_for("OPENING")(
        path, cfg=cfg, source_file_id="P1", cutover_period="2026-07"
    )
    assert result.accepted_row_count == 0
    assert "ageing" in result.rejects[0]["message"]


def test_a_reported_zero_closing_control_is_a_value(fixtures, cfg):
    from nominal_recon.parsers.closing import control_for

    path = fixtures.closing(
        "closing.xlsx",
        [("17029", "M692", "Aug-26", "0.00", "OF trial balance", "v1")],
    )
    result = parser_for("CLOSING")(path, cfg=cfg, source_file_id="L1")
    assert control_for(result.frame, "M692", "2026-08") == (0, True)
    assert control_for(result.frame, "M692", "2026-09") == (None, False)


def test_a_blank_closing_control_is_not_a_reported_zero(fixtures, cfg):
    path = fixtures.closing(
        "closing.xlsx", [("17029", "M692", "Aug-26", "", "OF trial balance", "v1")]
    )
    result = parser_for("CLOSING")(path, cfg=cfg, source_file_id="L1")
    assert result.accepted_row_count == 0
    assert result.rejects[0]["reason_code"] == "INVALID_AMOUNT"


def test_receivables_keeps_one_amount_on_one_row(fixtures, cfg):
    path = fixtures.workbook(
        "recv.xlsx",
        [
            ("Acquirer Account", "Billing Currency", "Invoice/Credit Note",
             "Invoice/Credit Note - Month", "Invoice/Credit Note - Amount",
             "Document Number", "Billed Amount"),
            ("ACQ-1", "AED", "395100/26-27", "Aug-26", "900.00",
             "111 222 333", "900.00"),
        ],
    )
    result = parser_for("RECEIVABLES")(path, cfg=cfg, source_file_id="R1")
    assert result.accepted_row_count == 1                     # one money row
    assert result.frame.loc[0, "ticket_count"] == 3
    assert len(result.side_frames["receivables_ticket"]) == 3  # three candidates
    assert "allocation is not supplied" in result.frame.loc[0, "reason"]
