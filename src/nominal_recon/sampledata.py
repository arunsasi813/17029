"""Demo extracts, so the pipeline can be exercised before the real feeds land.

``write_sample_inbox`` writes a GL extract and a sub-ledger extract in the
shape the shipped configuration expects, seeded with one example of every
break the engine can classify.  It is deterministic for a given seed.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .config import ReconConfig

GL_COLUMNS = [
    "CompanyCode",
    "GLAccount",
    "SubAccount",
    "DocNo",
    "LineNo",
    "DocType",
    "DocDate",
    "PostingDate",
    "Period",
    "Currency",
    "DebitAmount",
    "CreditAmount",
    "Reference",
    "Narrative",
    "Partner",
]

SUB_COLUMNS = [
    "entity",
    "nominal",
    "sub_nominal",
    "source_doc",
    "line",
    "doc_date",
    "value_date",
    "ccy",
    "amount",
    "our_ref",
    "their_ref",
    "description",
    "counterparty",
]

COMPANY = "GB01"
SUBNOMINALS = ["17029.100", "17029.200", "17029.300", "17029.400"]
PERIODS = ["2026-01", "2026-02", "2026-03"]
NARRATIVES = {
    "17029.100": "Monthly salary run",
    "17029.200": "Employer pension contribution",
    "17029.300": "PAYE and NI remittance",
    "17029.400": "Employee expense reimbursement",
    "17029.900": "Unallocated payroll item",
    "17029.950": "Legacy payroll clearing",
    "17029.777": "Unmapped payroll item",
}


class _Builder:
    """Collects GL and sub-ledger rows with a shared document counter."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.gl: list[dict] = []
        self.sub: list[dict] = []
        self._doc = 500_000

    def next_doc(self) -> int:
        self._doc += 1
        return self._doc

    # -- row writers ----------------------------------------------------
    def gl_row(
        self,
        *,
        subnominal: str,
        amount: float,
        posting: date,
        reference: str,
        doc_no: int | None = None,
        line: int = 1,
        doc_type: str = "PY",
        partner: str = "",
        narrative: str | None = None,
    ) -> int:
        doc_no = doc_no or self.next_doc()
        self.gl.append(
            {
                "CompanyCode": COMPANY,
                "GLAccount": "17029",
                "SubAccount": subnominal,
                "DocNo": f"GL{doc_no}",
                "LineNo": line,
                "DocType": doc_type,
                "DocDate": posting.isoformat(),
                "PostingDate": posting.isoformat(),
                "Period": posting.strftime("%Y-%m"),
                "Currency": "GBP",
                "DebitAmount": f"{amount:.2f}" if amount >= 0 else "0.00",
                "CreditAmount": f"{-amount:.2f}" if amount < 0 else "0.00",
                "Reference": reference,
                "Narrative": narrative or NARRATIVES.get(subnominal, "Payroll posting"),
                "Partner": partner,
            }
        )
        return doc_no

    def sub_row(
        self,
        *,
        subnominal: str,
        amount: float,
        posting: date,
        reference: str,
        doc_no: int | None = None,
        line: int = 1,
        counterparty: str = "",
        description: str | None = None,
        their_ref: str = "",
    ) -> int:
        doc_no = doc_no or self.next_doc()
        self.sub.append(
            {
                "entity": COMPANY,
                "nominal": "17029",
                "sub_nominal": subnominal,
                "source_doc": f"PR{doc_no}",
                "line": line,
                "doc_date": posting.isoformat(),
                "value_date": posting.isoformat(),
                "ccy": "GBP",
                "amount": f"{amount:.2f}",
                "our_ref": reference,
                "their_ref": their_ref,
                "description": description
                or NARRATIVES.get(subnominal, "Payroll posting"),
                "counterparty": counterparty,
            }
        )
        return doc_no

    def pair(
        self,
        *,
        subnominal: str,
        amount: float,
        posting: date,
        reference: str,
        gl_amount: float | None = None,
        sub_posting: date | None = None,
        sub_reference: str | None = None,
        sub_subnominal: str | None = None,
        counterparty: str = "",
    ) -> None:
        """A document that exists on both sides, optionally with a twist."""
        doc_no = self.next_doc()
        self.gl_row(
            subnominal=subnominal,
            amount=gl_amount if gl_amount is not None else amount,
            posting=posting,
            reference=reference,
            doc_no=doc_no,
            partner=counterparty,
        )
        self.sub_row(
            subnominal=sub_subnominal or subnominal,
            amount=amount,
            posting=sub_posting or posting,
            reference=sub_reference if sub_reference is not None else reference,
            doc_no=doc_no,
            counterparty=counterparty,
        )


def _period_dates(period: str) -> tuple[date, date]:
    year, month = (int(p) for p in period.split("-"))
    start = date(year, month, 1)
    end = date(year + (month == 12), (month % 12) + 1, 1) - timedelta(days=1)
    return start, end


def _random_day(rng: random.Random, period: str) -> date:
    start, end = _period_dates(period)
    return start + timedelta(days=rng.randint(0, (end - start).days))


def build_sample_frames(
    seed: int = 17029, *, clean_pairs: int = 120
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (gl_frame, subledger_frame) for the demo dataset."""
    b = _Builder(seed)
    rng = b.rng
    counterparties = [f"EMP{n:05d}" for n in range(1, 41)]

    # -- the bulk: clean, fully agreeing documents ------------------------
    for index in range(clean_pairs):
        period = PERIODS[index % len(PERIODS)]
        subnominal = SUBNOMINALS[index % len(SUBNOMINALS)]
        posting = _random_day(rng, period)
        amount = round(rng.uniform(85, 9_500), 2)
        if index % 5 == 0:
            amount = -amount
        b.pair(
            subnominal=subnominal,
            amount=amount,
            posting=posting,
            reference=f"PAY-{index + 1:06d}",
            counterparty=rng.choice(counterparties),
        )

    # -- reference formatting noise: must still match ---------------------
    for index in range(6):
        period = PERIODS[index % len(PERIODS)]
        b.pair(
            subnominal="17029.100",
            amount=round(rng.uniform(500, 4_000), 2),
            posting=_random_day(rng, period),
            reference=f"PAY-{900 + index:06d}",
            sub_reference=f"pay {900 + index}",  # lower case, spaced, no dash
        )

    # -- amount difference ------------------------------------------------
    b.pair(
        subnominal="17029.100",
        amount=1_205.00,
        gl_amount=1_250.00,
        posting=date(2026, 1, 19),
        reference="PAY-010001",
        counterparty="EMP00007",
    )
    b.pair(
        subnominal="17029.300",
        amount=18_430.55,
        gl_amount=18_430.80,
        posting=date(2026, 2, 20),
        reference="HMRC-FEB26",
    )

    # -- timing difference: same item, different periods -------------------
    b.pair(
        subnominal="17029.200",
        amount=7_410.00,
        posting=date(2026, 1, 29),
        sub_posting=date(2026, 2, 3),
        reference="PENSION-JAN26",
    )

    # -- subnominal mismatch ----------------------------------------------
    b.pair(
        subnominal="17029.100",
        sub_subnominal="17029.200",
        amount=2_640.00,
        posting=date(2026, 3, 11),
        reference="PAY-020002",
        counterparty="EMP00019",
    )

    # -- on the GL only ----------------------------------------------------
    b.gl_row(
        subnominal="17029.400",
        amount=486.20,
        posting=date(2026, 2, 14),
        reference="EXP-554120",
        partner="EMP00031",
        narrative="Expense claim posted directly to the ledger",
    )
    b.gl_row(
        subnominal="17029.300",
        amount=-3_900.00,
        posting=date(2026, 3, 26),
        reference="JNL-889201",
        doc_type="SA",
        narrative="Manual journal, no payroll support",
    )

    # -- in the feed only --------------------------------------------------
    b.sub_row(
        subnominal="17029.100",
        amount=1_980.75,
        posting=date(2026, 1, 8),
        reference="PAY-030003",
        counterparty="EMP00004",
        description="Late starter, not yet journalled",
    )

    # -- double posting in the feed ----------------------------------------
    for line in (1, 2):
        b.sub_row(
            subnominal="17029.400",
            amount=742.10,
            posting=date(2026, 3, 4),
            reference="EXP-667001",
            doc_no=770_001,
            line=line,
            counterparty="EMP00022",
            description="Expense claim submitted twice",
        )

    # -- one GL line against several feed lines ----------------------------
    group_doc = b.next_doc()
    b.gl_row(
        subnominal="17029.300",
        amount=9_000.00,
        posting=date(2026, 2, 27),
        reference="NI-FEB26",
        doc_no=group_doc,
        narrative="NI remittance, posted as one line",
    )
    for line, part in enumerate([4_000.00, 3_000.00, 2_000.00], start=1):
        b.sub_row(
            subnominal="17029.300",
            amount=part,
            posting=date(2026, 2, 27),
            reference="NI-FEB26",
            doc_no=group_doc,
            line=line,
            description="NI remittance instalment",
        )

    # -- no usable reference: matched on amount, counterparty and date ------
    for index in range(3):
        posting = date(2026, 3, 16 + index)
        amount = round(rng.uniform(300, 1_200), 2)
        counterparty = counterparties[index]
        b.gl_row(
            subnominal="17029.400",
            amount=amount,
            posting=posting,
            reference="",
            partner=counterparty,
            narrative="Expense reimbursement, reference not carried",
        )
        b.sub_row(
            subnominal="17029.400",
            amount=amount,
            posting=posting + timedelta(days=2),
            reference="",
            counterparty=counterparty,
            description="Expense reimbursement, reference not carried",
        )

    # -- control checks ----------------------------------------------------
    # suspense that should have cleared to zero
    b.pair(
        subnominal="17029.900",
        amount=4_250.00,
        posting=date(2026, 3, 31),
        reference="SUSP-0331",
    )
    # activity on a closed subnominal
    b.pair(
        subnominal="17029.950",
        amount=315.00,
        posting=date(2026, 2, 9),
        reference="LEG-000042",
    )
    # a subnominal that is not in the reference data at all
    b.pair(
        subnominal="17029.777",
        amount=612.40,
        posting=date(2026, 3, 19),
        reference="UNK-000001",
    )

    gl = pd.DataFrame(b.gl, columns=GL_COLUMNS)
    sub = pd.DataFrame(b.sub, columns=SUB_COLUMNS)
    gl = gl.sort_values(["PostingDate", "DocNo"]).reset_index(drop=True)
    sub = sub.sort_values(["value_date", "source_doc"]).reset_index(drop=True)
    return gl, sub


def write_sample_inbox(
    inbox: str | Path = "inbox",
    cfg: ReconConfig | None = None,
    *,
    seed: int = 17029,
    clean_pairs: int = 120,
) -> list[Path]:
    """Write the demo extracts where the shipped configuration expects them."""
    del cfg  # the shipped paths are fixed; kept for call-site symmetry
    root = Path(inbox)
    gl_dir = root / "gl"
    sub_dir = root / "subledger"
    gl_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    gl, sub = build_sample_frames(seed, clean_pairs=clean_pairs)
    gl_path = gl_dir / "gl_17029_2026Q1.csv"
    sub_path = sub_dir / "payroll_17029_2026Q1.csv"
    gl.to_csv(gl_path, index=False)
    sub.to_csv(sub_path, index=False)
    return [gl_path, sub_path]
