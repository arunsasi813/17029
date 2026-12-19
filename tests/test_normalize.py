"""Normalisation: money, references, keys and source mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from nominal_recon.config import MatchingConfig, from_dict
from nominal_recon.normalize import (
    build_entry_ids,
    derive_period,
    normalize_reference,
    normalize_source,
    to_minor,
)
from tests.conftest import BASE_CONFIG


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, 0),
        (1.0, 100),
        (1.005, 101),
        (-1.005, -101),
        (0.1 + 0.2, 30),
        (1234.565, 123457),
        (-1234.565, -123457),
        (99999999.99, 9999999999),
    ],
)
def test_to_minor_rounds_half_away_from_zero(value, expected):
    assert int(to_minor(pd.Series([value])).iloc[0]) == expected


def test_to_minor_is_exact_for_float_artefacts():
    # 0.1 + 0.2 == 0.30000000000000004 as a float; as pence it must be 30.
    amounts = pd.Series([0.1, 0.2, 0.3])
    assert to_minor(amounts).tolist() == [10, 20, 30]
    assert int(to_minor(pd.Series([0.1 + 0.2])).iloc[0]) == int(
        to_minor(pd.Series([0.3])).iloc[0]
    )


def test_to_minor_treats_missing_as_zero():
    assert to_minor(pd.Series([None, float("nan"), 5.0])).tolist() == [0, 0, 500]


# --------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PAY-000123", "PAY123"),
        ("pay 000123", "PAY123"),
        ("PAY123", "PAY123"),
        ("  INV/4455  ", "INV4455"),
        ("0001234", "1234"),
        ("1234", "1234"),
        ("INV.00.4455", "INV4455"),
    ],
)
def test_normalize_reference_strips_noise(raw, expected):
    assert normalize_reference(pd.Series([raw])).iloc[0] == expected


def test_normalize_reference_lets_padded_and_unpadded_references_meet():
    """The GL's "PAY-000123" and the feed's "pay 123" are the same item."""
    out = normalize_reference(pd.Series(["PAY-000123", "pay 123", "PAY123"]))
    assert out.nunique() == 1


def test_normalize_reference_blanks_short_and_empty_values():
    out = normalize_reference(pd.Series(["", "  ", "-", "12", None, "ABC"]))
    assert out.isna().tolist() == [True, True, True, True, True, False]
    assert out.iloc[5] == "ABC"


def test_normalize_reference_strip_never_empties_an_all_zero_value():
    # Stripping must never turn a value into the empty string.
    cfg = MatchingConfig(reference_min_length=1)
    assert normalize_reference(pd.Series(["0000"]), cfg).iloc[0] == "0"


def test_normalize_reference_respects_configuration():
    cfg = MatchingConfig(
        reference_uppercase=False, reference_strip_leading_zeros=False, reference_min_length=1
    )
    assert normalize_reference(pd.Series(["pay-0012"]), cfg).iloc[0] == "pay0012"


# --------------------------------------------------------------------------
# Keys and periods
# --------------------------------------------------------------------------


def test_derive_period_is_calendar_month():
    dates = pd.Series(["2026-01-31", "2026-02-01", "2026-12-31"])
    assert derive_period(dates).tolist() == ["2026-01", "2026-02", "2026-12"]


def test_entry_ids_are_deterministic_and_disambiguate_duplicates():
    frame = pd.DataFrame(
        {
            "side": ["gl", "gl", "gl"],
            "source_name": ["f", "f", "f"],
            "company_code": ["GB01", "GB01", "GB01"],
            "nominal": ["17029"] * 3,
            "subnominal": ["17029.100"] * 3,
            "document_number": ["D1", "D1", "D2"],
            "document_line": ["1", "1", "1"],
            "posting_date": pd.to_datetime(["2026-01-05"] * 3),
            "amount_minor": [1000, 1000, 1000],
        }
    )
    ids = build_entry_ids(frame)
    assert ids.nunique() == 3, "identical lines must still get distinct ids"
    assert build_entry_ids(frame).tolist() == ids.tolist(), "ids must be stable"


# --------------------------------------------------------------------------
# Source mapping
# --------------------------------------------------------------------------


def _cfg():
    return from_dict(dict(BASE_CONFIG))


def test_normalize_source_maps_and_types_a_feed():
    cfg = _cfg()
    raw = pd.DataFrame(
        {
            "sub": ["17029.100", "17029.200"],
            "doc": ["D1", "D2"],
            "posted": ["2026-01-05", "2026-02-28"],
            "amount": ["100.50", "-250.00"],
            "ref": ["PAY-0001", "pay 0002"],
        }
    )
    out = normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")

    assert out["side"].tolist() == ["gl", "gl"]
    assert out["nominal"].tolist() == ["17029", "17029"]
    assert out["period"].tolist() == ["2026-01", "2026-02"]
    assert out["fiscal_year"].tolist() == [2026, 2026]
    assert out["amount_base"].tolist() == [100.50, -250.00]
    assert out["amount_minor"].tolist() == [10050, -25000]
    assert out["drcr"].tolist() == ["D", "C"]
    assert out["match_ref"].tolist() == ["PAY1", "PAY2"]
    assert out["subnominal_name"].tolist() == ["Alpha", "Beta"]


def test_normalize_source_builds_amount_from_debit_and_credit():
    raw_cfg = dict(BASE_CONFIG)
    raw_cfg["sources"] = [
        {
            "name": "gl_feed",
            "side": "gl",
            "column_map": {
                "subnominal": "sub",
                "document_number": "doc",
                "posting_date": "posted",
            },
            "amount_from_debit_credit": {"debit": "dr", "credit": "cr"},
        },
        BASE_CONFIG["sources"][1],
    ]
    cfg = from_dict(raw_cfg)
    raw = pd.DataFrame(
        {
            "sub": ["17029.100"] * 3,
            "doc": ["D1", "D2", "D3"],
            "posted": ["2026-01-05"] * 3,
            "dr": ["100.00", "0.00", ""],
            "cr": ["0.00", "40.00", "15.00"],
        }
    )
    out = normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")
    assert out["amount_base"].tolist() == [100.0, -40.0, -15.0]


def test_normalize_source_inverts_sign_when_configured():
    raw_cfg = dict(BASE_CONFIG)
    sources = [dict(s) for s in BASE_CONFIG["sources"]]
    sources[1]["sign"] = "invert"
    raw_cfg["sources"] = sources
    cfg = from_dict(raw_cfg)
    raw = pd.DataFrame(
        {
            "sub": ["17029.100"],
            "doc": ["D1"],
            "posted": ["2026-01-05"],
            "amount": ["100.00"],
            "ref": ["PAY-1"],
        }
    )
    out = normalize_source(raw, cfg.source("sub_feed"), cfg, batch_id="b1")
    assert out["amount_base"].tolist() == [-100.0]


def test_normalize_source_falls_back_to_document_number_for_the_match_reference():
    cfg = _cfg()
    raw = pd.DataFrame(
        {
            "sub": ["17029.100"],
            "doc": ["DOC-98765"],
            "posted": ["2026-01-05"],
            "amount": ["10.00"],
            "ref": [""],
        }
    )
    out = normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")
    assert out["match_ref"].iloc[0] == "DOC98765"


def test_normalize_source_applies_filters():
    raw_cfg = dict(BASE_CONFIG)
    sources = [dict(s) for s in BASE_CONFIG["sources"]]
    sources[0]["filters"] = {"nominal_in": ["17029"], "exclude_zero_amounts": True}
    raw_cfg["sources"] = sources
    cfg = from_dict(raw_cfg)
    raw = pd.DataFrame(
        {
            "sub": ["17029.100", "17029.100"],
            "doc": ["D1", "D2"],
            "posted": ["2026-01-05", "2026-01-06"],
            "amount": ["0.00", "5.00"],
            "ref": ["PAY-1", "PAY-2"],
        }
    )
    out = normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")
    assert out["document_number"].tolist() == ["D2"]


def test_normalize_source_rejects_an_unmapped_required_column():
    cfg = _cfg()
    raw = pd.DataFrame({"sub": ["17029.100"], "posted": ["2026-01-05"], "amount": ["1.00"]})
    with pytest.raises(ValueError, match="not present in the input file"):
        normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")


def test_normalize_source_rejects_unparseable_dates():
    cfg = _cfg()
    raw = pd.DataFrame(
        {
            "sub": ["17029.100"],
            "doc": ["D1"],
            "posted": ["not a date"],
            "amount": ["1.00"],
            "ref": ["PAY-1"],
        }
    )
    with pytest.raises(ValueError, match="unparseable posting_date"):
        normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")


def test_unmapped_subnominal_falls_back_to_a_named_bucket():
    raw_cfg = dict(BASE_CONFIG)
    sources = [dict(s) for s in BASE_CONFIG["sources"]]
    column_map = dict(sources[0]["column_map"])
    column_map.pop("subnominal")
    sources[0] = {**sources[0], "column_map": column_map}
    raw_cfg["sources"] = sources
    cfg = from_dict(raw_cfg)
    raw = pd.DataFrame(
        {"doc": ["D1"], "posted": ["2026-01-05"], "amount": ["1.00"], "ref": ["PAY-1"]}
    )
    out = normalize_source(raw, cfg.source("gl_feed"), cfg, batch_id="b1")
    assert out["subnominal"].iloc[0] == "17029.UNASSIGNED"
