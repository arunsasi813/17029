"""Source parsers for Project 17029.

Each parser turns one official or interim extract into the canonical Parquet
record for its source, under the common intake contract of specification
section 13.  Raw text is preserved, identifiers never become floats, missing
is never zero, and every rejected row carries a reason code.
"""

from __future__ import annotations

from .base import (
    ParseResult,
    RejectCollector,
    detect_header,
    read_delimited,
    read_excel,
    sha256_file,
)

__all__ = [
    "ParseResult",
    "RejectCollector",
    "detect_header",
    "read_delimited",
    "read_excel",
    "sha256_file",
    "PARSERS",
    "parser_for",
]


def parser_for(source_type: str):
    """The parse function for a source type."""
    from . import ccd4009, closing, fx_rates, it_exchange, of, opening, receivables, slp3209

    table = {
        "OF": of.parse,
        "SLP3209": slp3209.parse,
        "CCD4009": ccd4009.parse,
        "IT_EXCHANGE": it_exchange.parse,
        "FX_RATE": fx_rates.parse,
        "RECEIVABLES": receivables.parse,
        "OPENING": opening.parse,
        "CLOSING": closing.parse,
    }
    try:
        return table[source_type]
    except KeyError as exc:
        raise KeyError(f"no parser for source type {source_type!r}") from exc


PARSERS = (
    "OF",
    "SLP3209",
    "CCD4009",
    "IT_EXCHANGE",
    "FX_RATE",
    "RECEIVABLES",
    "OPENING",
    "CLOSING",
)
