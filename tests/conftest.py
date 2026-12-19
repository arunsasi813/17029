"""Shared fixtures and builders for the reconciliation test suite."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from nominal_recon import ParquetStore, from_dict
from nominal_recon import schema as sch
from nominal_recon.normalize import normalize_reference, to_minor

NOMINAL = "17029"

BASE_CONFIG = {
    "nominal": NOMINAL,
    "nominal_name": "Test control account",
    "base_currency": "GBP",
    "gl_label": "GL",
    "source_label": "Feed",
    "tolerances": {
        "amount_abs": 0.01,
        "amount_pct": 0.0,
        "subnominal_abs": 1.00,
        "date_window_days": 5,
    },
    "sources": [
        {
            "name": "gl_feed",
            "side": "gl",
            "format": "csv",
            "path": "inbox/gl/*.csv",
            "column_map": {
                "subnominal": "sub",
                "document_number": "doc",
                "posting_date": "posted",
                "amount": "amount",
                "reference": "ref",
            },
        },
        {
            "name": "sub_feed",
            "side": "source",
            "format": "csv",
            "path": "inbox/sub/*.csv",
            "column_map": {
                "subnominal": "sub",
                "document_number": "doc",
                "posting_date": "posted",
                "amount": "amount",
                "reference": "ref",
            },
        },
    ],
    "subnominals": [
        {"code": "17029.100", "name": "Alpha", "owner": "Team A"},
        {"code": "17029.200", "name": "Beta", "owner": "Team B"},
    ],
    "matching": {
        "stages": [
            {
                "name": "exact_ref_amount",
                "keys": ["subnominal", "match_ref", "amount_minor"],
                "cardinality": "one_to_one",
                "amount_tolerance": 0.0,
            },
            {
                "name": "ref_amount_tolerance",
                "keys": ["subnominal", "match_ref"],
                "cardinality": "one_to_one",
            },
            {
                "name": "ref_group_net",
                "keys": ["subnominal", "match_ref"],
                "cardinality": "many_to_many",
            },
            {
                "name": "amount_date_window",
                "keys": ["subnominal", "amount_minor"],
                "cardinality": "one_to_one",
                "date_window_days": 5,
            },
            {
                "name": "ref_amount_difference",
                "keys": ["subnominal", "match_ref"],
                "cardinality": "one_to_one",
                "allow_any_amount": True,
            },
        ]
    },
}


@pytest.fixture
def cfg(tmp_path):
    """A small but complete configuration pointing at a temporary store."""
    raw = dict(BASE_CONFIG)
    raw["storage"] = {"root": str(tmp_path / "data"), "compression": "snappy"}
    raw["reporting"] = {"output_dir": str(tmp_path / "reports")}
    return from_dict(raw)


@pytest.fixture
def store(cfg):
    return ParquetStore.from_config(cfg.storage)


# --------------------------------------------------------------------------
# Entry builders
# --------------------------------------------------------------------------


def entry(
    side: str,
    amount: float,
    *,
    sub: str = "17029.100",
    doc: str = "D1",
    line: str = "1",
    posted: str = "2026-01-15",
    ref: str | None = None,
    counterparty: str | None = None,
    nominal: str = NOMINAL,
    entry_id: str | None = None,
) -> dict:
    """One canonical entry, with every required field populated."""
    posting = pd.Timestamp(posted)
    return {
        "entry_id": entry_id or f"{side}-{sub}-{doc}-{line}-{amount}-{posted}",
        "side": side,
        "source_name": "gl_feed" if side == "gl" else "sub_feed",
        "source_system": "test",
        "nominal": nominal,
        "subnominal": sub,
        "company_code": "GB01",
        "document_number": doc,
        "document_line": line,
        "document_date": posting,
        "posting_date": posting,
        "fiscal_year": posting.year,
        "period": posting.strftime("%Y-%m"),
        "currency": "GBP",
        "amount": amount,
        "amount_base": amount,
        "amount_minor": int(round(amount * 100)),
        "drcr": "D" if amount >= 0 else "C",
        "reference": ref,
        "match_ref": ref,
        "counterparty": counterparty,
        "description": "test entry",
        "is_reversal": False,
        "batch_id": "test-batch",
        "ingested_at": datetime(2026, 4, 1, 12, 0, 0),
        "source_file": "test.csv",
        "source_row": 0,
    }


def entries(*rows: dict) -> pd.DataFrame:
    """Build a conformed canonical entries frame from :func:`entry` rows."""
    frame = pd.DataFrame(list(rows))
    frame["match_ref"] = normalize_reference(frame["match_ref"])
    frame["amount_minor"] = to_minor(frame["amount_base"])
    return sch.conform(frame, sch.ENTRIES, strict=True)


@pytest.fixture
def make_entries():
    return entries


@pytest.fixture
def as_of():
    return date(2026, 4, 30)
