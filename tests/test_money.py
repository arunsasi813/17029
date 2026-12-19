"""Exact money (specification sections 9 and 18)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from nominal_recon.money import (
    SCALE_AED,
    SCALE_SOURCE,
    AmountError,
    NumberFormat,
    format_amount,
    from_scaled,
    multiply_rate,
    parse_decimal,
    rescale,
    sum_scaled,
    to_scaled,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("1,234.56", Decimal("1234.56")),
        ("(99.01)", Decimal("-99.01")),
        ("12.34-", Decimal("-12.34")),
        ("-0.01", Decimal("-0.01")),
        ("0", Decimal("0")),
        ("  7  ", Decimal("7")),
    ],
)
def test_parses_source_text_exactly(text, expected):
    assert parse_decimal(text) == expected


@pytest.mark.parametrize("blank", ["", "   ", "-", "NULL", "N/A", "NIL", None])
def test_a_blank_amount_is_missing_not_zero(blank):
    assert parse_decimal(blank) is None


def test_a_binary_float_is_refused_outright():
    with pytest.raises(AmountError, match="binary float"):
        parse_decimal(1234.56)


def test_malformed_text_is_refused_not_coerced():
    with pytest.raises(AmountError):
        parse_decimal("1.2.3")
    with pytest.raises(AmountError):
        parse_decimal("twelve")


def test_missing_displays_as_not_supplied_and_zero_as_zero():
    assert format_amount(None) == "Not supplied"
    assert format_amount(Decimal("0")) == "0.00"
    assert format_amount(None) != format_amount(Decimal("0"))


def test_half_up_rounds_away_from_zero_symmetrically():
    assert to_scaled(Decimal("100.005"), SCALE_AED) == 10001
    assert to_scaled(Decimal("-100.005"), SCALE_AED) == -10001


def test_fx_multiplication_rounds_once_at_the_end():
    # EUR 60.00 at 3.9372 is 236.232, which reports as 236.23.
    assert multiply_rate(60_000000, SCALE_SOURCE, Decimal("3.9372")) == 23623


def test_rounding_once_differs_from_rounding_each_part():
    # Three lines of 0.005 round to 0.02 once, but to 0.03 if each is rounded
    # first. Section 14 forbids the second.
    parts = [Decimal("0.005")] * 3
    once = to_scaled(sum(parts), SCALE_AED)
    each = sum(to_scaled(p, SCALE_AED) for p in parts)
    assert once == 2
    assert each == 3


def test_rescale_widens_without_rounding_and_narrows_with_it():
    assert rescale(1234, SCALE_AED, SCALE_SOURCE) == 12340000
    assert rescale(12_345678, SCALE_SOURCE, SCALE_AED) == 1235


def test_sum_skips_missing_rather_than_treating_it_as_zero():
    assert sum_scaled([100, None, -40]) == 60


def test_scaled_round_trip_is_lossless():
    for text in ("0.01", "-0.01", "999999999.99", "-250.75"):
        value = parse_decimal(text)
        assert from_scaled(to_scaled(value, SCALE_AED), SCALE_AED) == value


def test_european_format_is_parsed_only_when_declared():
    european = NumberFormat(decimal_sep=",", thousands_sep=".")
    assert parse_decimal("1.234,56", european) == Decimal("1234.56")
    # and the same text under the default format is not silently reinterpreted
    with pytest.raises(AmountError):
        parse_decimal("1.234,56")
