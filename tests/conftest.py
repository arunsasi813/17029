"""Shared fixtures: a configured engine over a temporary Parquet store.

Section 19: *"Dev/test data should use approved representative extracts or
explicitly approved test fixtures, not unrestricted production copies."*  Every
fixture here is built in the test, from numbers chosen to exercise a rule.
Nothing is copied from a real extract.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from nominal_recon.config import load_config
from nominal_recon.engine import Engine

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "nominal_17029.yaml"

AUG = "2026-08"
SEP = "2026-09"
OCT = "2026-10"
AUG_START = dt.date(2026, 8, 1)
SEP_START = dt.date(2026, 9, 1)
OCT_START = dt.date(2026, 10, 1)

OF_HEADER = [
    "Nominal", "Sub Nominal", "Financial Period", "Financial Year",
    "Accounted Value", "Entered Value", "Currency", "Source Module", "Category",
    "Batch Source", "Book/Document Number", "Invoice Id", "Invoice Date",
    "Document Seq Name", "Reconciliation Code", "Cost Center",
]
SLP_HEADER = [
    "Reference No", "Fin. Year", "JV Source", "Other Reference", "Account Code",
    "Cost Centre", "Reco. Code", "Currency Code", "Amount",
    "Amount in Default Currency", "FTN Date",
]
CCD_HEADER = [
    "Carrier Numeric Code", "Document Number", "Invoice/Credit Note",
    "Billing Currency", "Billed Amount", "Sale/Refund", "Transaction Date",
    "Process Date", "File Name", "Charge Currency", "Charge Amount",
    "Payment Reference", "Order Reference", "Payment Method", "Acquirer Account",
]
IT_HEADER = [
    "CARNUMCOD", "PROTYP", "DOCNUM", "EXCAMT", "ACCCOD", "FTNDAT",
    "EXCFTNNUM", "EXCFINYER", "FTNNUM", "FINYER", "FILSEQNUM",
]


class Fixtures:
    """Builds input files for a test, in its own directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    # -- delimited ------------------------------------------------------

    def delimited(self, name: str, header, rows, sep: str, preamble=()) -> Path:
        path = self.root / name
        lines = [*preamble, sep.join(header)]
        lines += [sep.join("" if c is None else str(c) for c in row) for row in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def of(self, name: str, rows) -> Path:
        return self.delimited(name, OF_HEADER, rows, "\t")

    def slp(self, name: str, rows) -> Path:
        return self.delimited(name, SLP_HEADER, rows, "|")

    def ccd(self, name: str, rows) -> Path:
        return self.delimited(name, CCD_HEADER, rows, "|")

    # -- workbooks -------------------------------------------------------

    def workbook(self, name: str, rows, sheet: str = "Sheet1") -> Path:
        from openpyxl import Workbook

        book = Workbook()
        ws = book.active
        ws.title = sheet
        for row in rows:
            ws.append(list(row))
        path = self.root / name
        book.save(path)
        return path

    def it_exchange(self, name: str, rows, sheet: str = "Sheet1") -> Path:
        return self.workbook(name, [tuple(IT_HEADER), *rows], sheet=sheet)

    def fx(self, name: str, rows) -> Path:
        return self.workbook(name, [("Currency", "Month", "Rate", "Helper"), *rows])

    def closing(self, name: str, rows) -> Path:
        return self.workbook(
            name,
            [
                ("Nominal", "Subnominal", "Period", "Closing AED",
                 "Source Reference", "Source Version"),
                *rows,
            ],
        )

    def opening(self, name: str, rows) -> Path:
        return self.workbook(
            name,
            [
                ("Subnominal", "Document", "Origin Period", "Original AED",
                 "Outstanding AED", "Class", "Source", "Currency", "Notes"),
                *rows,
            ],
        )


def of_row(
    amount: str,
    *,
    period: str = "AUG",
    year: str = "2026",
    entered: str | None = None,
    currency: str = "AED",
    batch: str = "RAPID",
    seq: str = "RAPPSC",
    doc: str = "JV-1",
    invoice: str = "",
    invoice_date: str = "",
    category: str = "Invoice",
    rc: str = "RC-1",
    subnominal: str = "M692",
):
    """One OF posting. Defaults keep it out of both OF-derived branches."""
    return [
        "17029", subnominal, period, year, amount, entered if entered is not None else amount,
        currency, "Payables", category, batch, doc, invoice, invoice_date, seq, rc, "CC1",
    ]


@pytest.fixture
def fixtures(tmp_path: Path) -> Fixtures:
    return Fixtures(tmp_path / "inputs")


@pytest.fixture
def cfg(tmp_path: Path):
    """The project configuration, pointed at a temporary Parquet store."""
    configuration = load_config(CONFIG)
    configuration.storage.root = str(tmp_path / "data")
    configuration.storage.raw_root = str(tmp_path / "data" / "raw")
    configuration.reporting.output_dir = str(tmp_path / "reports")
    configuration.subnominals[0].cutover_period = "2026-07"
    return configuration


@pytest.fixture
def engine(cfg, fixtures) -> Engine:
    """An engine whose cutover baseline has been signed off as empty.

    The configuration sets a cutover period, and a period at or after the
    cutover may not be released until the signed-off opening baseline is in the
    pool.  A baseline of nothing is a real answer - a subnominal can have had
    nothing outstanding at cutover - but it has to be stated, because an absent
    baseline is not a baseline of zero.  So every test starts from an accepted,
    empty one; a test that wants real opening items supersedes it.
    """
    engine = Engine(cfg, actor="test.actor")
    engine.intake.register(
        fixtures.opening("opening_empty.xlsx", []),
        source_type="OPENING",
        declared_coverage_start=dt.date(2026, 7, 1),
    )
    return engine
