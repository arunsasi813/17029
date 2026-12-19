"""Canonical Parquet schemas for Project 17029.

Every backend dataset is a Parquet dataset with an explicit Arrow schema.
The tables follow the persistent entities of specification section 18.

Amounts
-------
Monetary columns are stored as Arrow ``decimal128`` so the files are exact and
portable.  In memory the engine carries the same column as an **int64 scaled by
the column's declared scale** - exact fixed point, per section 9 - and
:func:`conform` converts between the two.  A binary float in a monetary column
is refused outright rather than silently stored.

Partition keys
--------------
Partition keys are string-typed on purpose: an integer key comes back from a
bare ``pandas.read_parquet`` as a dictionary array that pandas cannot convert,
and these files are meant to open in pandas, Polars, DuckDB or Spark alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from .money import SCALE_AED, SCALE_SOURCE, from_scaled

# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------

STR = pa.string()
I64 = pa.int64()
I32 = pa.int32()
BOOL = pa.bool_()
DATE = pa.date32()
TS = pa.timestamp("us", tz="UTC")

#: Source/transaction amounts, keeping the precision the source supplied.
AMOUNT_SOURCE = pa.decimal128(28, SCALE_SOURCE)
#: The reportable AED accounting basis.
AMOUNT_AED = pa.decimal128(20, SCALE_AED)
#: FX rates, which need more places than money.
RATE = pa.decimal128(20, 10)
SCALE_RATE = 10


def scale_of(dtype: pa.DataType) -> int | None:
    """The declared decimal scale of a monetary column, if it is one."""
    return dtype.scale if pa.types.is_decimal(dtype) else None


# --------------------------------------------------------------------------
# Column and table definitions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    dtype: pa.DataType
    description: str = ""
    required: bool = False

    @property
    def field(self) -> pa.Field:
        return pa.field(self.name, self.dtype, nullable=not self.required)

    @property
    def is_amount(self) -> bool:
        return pa.types.is_decimal(self.dtype)


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    partition_by: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""
    spec_ref: str = ""

    @property
    def arrow_schema(self) -> pa.Schema:
        return pa.schema([c.field for c in self.columns])

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def amount_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.is_amount]

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name} has no column {name!r}")


# --------------------------------------------------------------------------
# Shared column groups
# --------------------------------------------------------------------------

LINEAGE = (
    Column("source_file_id", STR, "File the row was read from.", required=True),
    Column("source_row", I64, "0-based row offset inside the source file.", required=True),
)

INGEST_STAMP = (
    Column("ingested_at", TS, "UTC timestamp the row was staged.", required=True),
)


# ==========================================================================
# Intake
# ==========================================================================

SOURCE_FILE = Table(
    name="source_file",
    spec_ref="18 Source file/version",
    description="Manifest of every registered input file and version.",
    partition_by=("source_type",),
    columns=(
        Column("source_file_id", STR, "Surrogate key for this file version.", required=True),
        Column("source_type", STR, "OF / SLP3209 / CCD4009 / IT_EXCHANGE / FX_RATE / RECEIVABLES / OPENING / CLOSING.", required=True),
        Column("logical_key", STR, "Source role plus coverage, identifying the slot this file fills.", required=True),
        Column("generation", STR, "Official or Interim.", required=True),
        Column("original_filename", STR, "Name as supplied.", required=True),
        Column("object_path", STR, "Preserved location of the immutable original."),
        Column("sha256", STR, "Content hash of the original bytes.", required=True),
        Column("version", I32, "Version within the logical key, 1-based.", required=True),
        Column("state", STR, "Uploaded / Validating / Accepted / Rejected / Superseded.", required=True),
        Column("target_subnominal", STR, "Subnominal the upload was scoped to, where declared."),
        Column("declared_coverage_start", DATE, "Coverage start as declared by the uploader."),
        Column("declared_coverage_end", DATE, "Coverage end as declared by the uploader."),
        Column("observed_coverage_start", DATE, "Coverage start observed in the file content."),
        Column("observed_coverage_end", DATE, "Coverage end observed in the file content."),
        Column("coverage_month", STR, "Primary coverage month, YYYY-MM."),
        Column("declared_row_count", I64, "Row count the source declared, where stated."),
        Column("observed_row_count", I64, "Rows actually read.", required=True),
        Column("accepted_row_count", I64, "Rows that passed validation.", required=True),
        Column("rejected_row_count", I64, "Distinct source rows rejected; observed = accepted + rejected.", required=True),
        Column("reject_record_count", I64, "Reasons raised across those rows; one row can fail several checks.", required=True),
        Column("excluded_row_count", I64, "Rows left out by a documented exclusion rule, not rejected.", required=True),
        Column("supersedes_file_id", STR, "The version this file replaces, if any."),
        Column("uploaded_by", STR, "Actor who registered the file.", required=True),
        Column("uploaded_at", TS, "UTC registration timestamp.", required=True),
        Column("rejection_reason", STR, "Reason code when the version was rejected."),
    ),
)

REJECT_ROW = Table(
    name="reject_row",
    spec_ref="13 Common intake contract",
    description="Source rows that could not be accepted, with their reason.",
    partition_by=("source_type",),
    columns=(
        Column("reject_id", STR, required=True),
        Column("source_type", STR, required=True),
        *LINEAGE,
        Column("reason_code", STR, "Reason code from the register.", required=True),
        Column("message", STR, "What was wrong with the row.", required=True),
        Column("field", STR, "Field that failed, where it is a single field."),
        Column("raw_value", STR, "The offending value, preserved as text."),
        Column("raw_record", STR, "The whole row as text, for evidence."),
        *INGEST_STAMP,
    ),
)

# ==========================================================================
# Parsed sources
# ==========================================================================

OF_POSTING = Table(
    name="of_posting",
    spec_ref="13 OF parser",
    description="Parsed OF ledger postings; the financial control source.",
    partition_by=("period",),
    columns=(
        Column("of_line_id", STR, required=True),
        Column("nominal", STR, "Nominal account, 17029.", required=True),
        Column("subnominal_raw", STR, "Sub Nominal exactly as OF supplied it.", required=True),
        Column("subnominal_id", STR, "Mapped approved subnominal; null when unmapped."),
        Column("period", STR, "OF financial period, YYYY-MM.", required=True),
        Column("financial_period_raw", STR, "Financial Period as supplied."),
        Column("financial_year_raw", STR, "Financial Year as supplied."),
        Column("gl_date", DATE, "GL date of the posting."),
        Column("entered_amount", AMOUNT_SOURCE, "Signed Entered Value in the entered currency."),
        Column("entered_currency", STR, "Currency of Entered Value."),
        Column("accounted_aed", AMOUNT_AED, "Signed Accounted Value in AED.", required=True),
        Column("invoice_id_raw", STR, "Invoice Number as supplied."),
        Column("invoice_ref_normalised", STR, "Invoice reference in the comparison form."),
        Column("invoice_date", DATE, "Invoice Date; drives the FX billing month."),
        Column("invoice_month", STR, "Billing month derived from invoice_date, YYYY-MM."),
        Column("journal_doc", STR, "OF Document Number (the journal document, not a ticket)."),
        Column("doc_seq_name", STR, "Document Seq Name."),
        Column("feeder_ref", STR, "Feeder Ref No."),
        Column("category", STR, "Category."),
        Column("batch_source", STR, "Batch Source."),
        Column("source_module", STR, "Source Module."),
        Column("rc", STR, "Reconciliation Code, preserved as raw text."),
        Column("cost_centre", STR, "Cost Center."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

SLP_LINE = Table(
    name="slp_line",
    spec_ref="13 SLP3209 parser",
    description="Parsed SLP3209 audit trail lines.",
    partition_by=("coverage_month",),
    columns=(
        Column("slp_line_id", STR, required=True),
        Column("coverage_month", STR, "Coverage month of the report, YYYY-MM.", required=True),
        Column("generation", STR, "Official or Interim.", required=True),
        Column("jv_ref", STR, "Reference No."),
        Column("fiscal_year_raw", STR, "Fin. Year as supplied."),
        Column("jv_source_raw", STR, "JV Source as supplied.", required=True),
        Column("other_ref_raw", STR, "Other Reference as supplied."),
        Column("carrier", STR, "Carrier segment of Other Reference."),
        Column("document", STR, "Document number: the middle segment of Other Reference."),
        Column("document_parse_ok", BOOL, "False when the middle segment was absent or invalid.", required=True),
        Column("account_raw", STR, "Account Code as supplied."),
        Column("subnominal_id", STR, "Mapped approved subnominal; null when unmapped."),
        Column("cost_centre", STR, "Cost Centre."),
        Column("rc", STR, "Reco. Code, preserved as raw text; blank stays blank."),
        Column("transaction_currency", STR, "Currency Code."),
        Column("charged_amount", AMOUNT_SOURCE, "Signed Amount in the transaction currency."),
        Column("default_amount", AMOUNT_AED, "Signed Amount in Default Currency (AED)."),
        Column("sale_refund_raw", STR, "Sale/Refund as classified for PAX Level2."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

CCD_LINE = Table(
    name="ccd_line",
    spec_ref="13 CCD4009 parser",
    description="Parsed CCD4009 lines; the official indexed archive.",
    partition_by=("generation", "coverage_month"),
    columns=(
        Column("ccd_line_id", STR, required=True),
        Column("generation", STR, "Official or Interim.", required=True),
        Column("coverage_month", STR, "Coverage month of the file, YYYY-MM.", required=True),
        Column("carrier", STR, "Carrier Numeric Code."),
        Column("document", STR, "Document Number (the ticket)."),
        Column("invoice_ref_raw", STR, "Invoice/Credit Note as supplied."),
        Column("invoice_ref_of_format", STR, "Invoice reference normalised to the OF comparison form."),
        Column("invoice_ref_parse_ok", BOOL, "False when the reference did not match the expected shape.", required=True),
        Column("billing_currency", STR, "Billing currency of Billed Amount."),
        Column("billed_raw", AMOUNT_SOURCE, "Billed Amount exactly as reported."),
        Column("billed_signed", AMOUNT_SOURCE, "Billed Amount after the Sale negation rule."),
        Column("charge_currency", STR, "Charge currency."),
        Column("charge_raw", AMOUNT_SOURCE, "Charge Amount as reported; operational attribute only."),
        Column("charge_signed", AMOUNT_SOURCE, "Charge Amount after the Sale negation rule."),
        Column("sale_refund_raw", STR, "Sale/Refund as supplied.", required=True),
        Column("transaction_date", DATE, "Transaction date."),
        Column("process_date", DATE, "CCD Process Date."),
        Column("payment_ref", STR, "Payment reference."),
        Column("order_ref", STR, "Order reference."),
        Column("payment_method", STR, "Payment method."),
        Column("acquirer_account", STR, "Acquirer Account."),
        Column("business_file", STR, "Internal business File Name."),
        Column("business_key", STR, "Approved business identity used for duplicate detection."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

IT_EXCHANGE_LINE = Table(
    name="it_exchange_line",
    spec_ref="13 IT Exchange parser",
    description="Parsed IT exchange document adjustments.",
    partition_by=("coverage_month",),
    columns=(
        Column("it_line_id", STR, required=True),
        Column("coverage_month", STR, "Coverage month, YYYY-MM.", required=True),
        Column("carrier", STR, "CARNUMCOD."),
        Column("document", STR, "DOCNUM.", required=True),
        Column("procedure_type", STR, "PROTYP; R is a refund.", required=True),
        Column("exchange_raw", AMOUNT_SOURCE, "EXCAMT exactly as supplied."),
        Column("exchange_signed", AMOUNT_SOURCE, "EXCAMT negated for PROTYP = R."),
        Column("account_raw", STR, "ACCCOD as supplied."),
        Column("subnominal_id", STR, "Mapped approved subnominal; null when unmapped."),
        Column("ftn_date", DATE, "FTNDAT."),
        Column("exchange_ref", STR, "EXCFTNNUM with EXCFINYER."),
        Column("origin_ref", STR, "FTNNUM with FINYER."),
        Column("file_seq", STR, "FILSEQNUM."),
        Column("sale_refund_raw", STR, "Sale or Refund label derived from PROTYP.", required=True),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

FX_RATE = Table(
    name="fx_rate",
    spec_ref="13 Monthly FX rate reference",
    description="Consolidated currency-to-AED rates by month.",
    partition_by=("rate_month",),
    columns=(
        Column("rate_record_id", STR, required=True),
        Column("rate_currency", STR, "Billing currency the rate applies to.", required=True),
        Column("rate_month", STR, "Billing month, YYYY-MM.", required=True),
        Column("rate_to_aed", RATE, "Units of AED per unit of currency; must be positive.", required=True),
        Column("helper", STR, "Helper column preserved from the reference workbook."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

RECEIVABLES_LINE = Table(
    name="receivables_line",
    spec_ref="13 Receivables parser",
    description="Parsed receivables rows; not enabled for generation by default.",
    partition_by=("invoice_month",),
    columns=(
        Column("receivables_line_id", STR, required=True),
        Column("invoice_month", STR, "Invoice/Credit Note - Month, YYYY-MM.", required=True),
        Column("invoice_ref", STR, "Invoice/Credit Note."),
        Column("invoice_ref_of_format", STR, "Invoice reference in the OF comparison form."),
        Column("invoice_amount", AMOUNT_SOURCE, "Invoice/Credit Note - Amount."),
        Column("billed_amount", AMOUNT_SOURCE, "Billed Amount."),
        Column("currency", STR, "Billing Currency."),
        Column("acquirer_account", STR, "Acquirer Account."),
        Column("ticket_count", I32, "How many tickets this one amount covers.", required=True),
        Column("reason", STR, "Why the row is unallocated, where it is."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

RECEIVABLES_TICKET = Table(
    name="receivables_ticket",
    spec_ref="13 Receivables parser",
    description="Candidate tickets behind a receivables row, kept off the money row.",
    partition_by=("invoice_month",),
    columns=(
        Column("receivables_line_id", STR, required=True),
        Column("invoice_month", STR, required=True),
        Column("document", STR, "One candidate ticket.", required=True),
        Column("position", I32, "Order within the row's ticket list.", required=True),
        *INGEST_STAMP,
    ),
)

# ==========================================================================
# Opening and closing controls
# ==========================================================================

OPENING_ITEM = Table(
    name="opening_item",
    spec_ref="2.1 and 13 Opening pool",
    description="Opening Exception Pool items imported at cutover.",
    partition_by=("subnominal_id",),
    columns=(
        Column("opening_item_id", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("cutover_period", STR, "Period the opening balance is struck at, YYYY-MM.", required=True),
        Column("external_item_id", STR, "Document or external open-item identifier.", required=True),
        Column("document", STR, "Ticket, where the opening row carries one."),
        Column("carrier", STR),
        Column("origin_period", STR, "Original accounting period of the item, YYYY-MM."),
        Column("origin_date", DATE, "Original transaction or posting date."),
        Column("original_aed", AMOUNT_AED, "Signed AED amount when the item arose.", required=True),
        Column("outstanding_aed", AMOUNT_AED, "Signed AED still open at cutover.", required=True),
        Column("normalised_class", STR, "Sale / Refund / Others.", required=True),
        Column("source_type", STR, "Where the opening item originated."),
        Column("rc", STR),
        Column("currency", STR),
        Column("of_reference", STR, "OF reference where available."),
        Column("notes", STR),
        Column("signed_off_by", STR, "Actor who signed the cutover baseline off."),
        Column("signed_off_at", TS),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)

CLOSING_CONTROL = Table(
    name="closing_control",
    spec_ref="2.7 and 13 Closing balance control",
    description="Independently supplied OF closing balance per subnominal and period.",
    partition_by=("subnominal_id",),
    columns=(
        Column("closing_control_id", STR, required=True),
        Column("nominal", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("period", STR, "Financial period the control is struck at, YYYY-MM.", required=True),
        Column("closing_aed", AMOUNT_AED, "Signed closing balance; an explicit reported zero is a value.", required=True),
        Column("source_reference", STR, "Where the control came from.", required=True),
        Column("source_version", STR, "Version of that control."),
        *LINEAGE,
        *INGEST_STAMP,
    ),
)


# ==========================================================================
# Runs and releases
# ==========================================================================

PROCESSING_RUN = Table(
    name="processing_run",
    spec_ref="14 and 18 Run & release",
    description="One generation run for a subnominal and period.",
    columns=(
        Column("run_id", STR, required=True),
        Column("nominal", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("period", STR, "OF financial period, YYYY-MM.", required=True),
        Column("status", STR, "Draft / Queued / Computing / TieOutFailed / ReadyToRelease / Released / Cancelled.", required=True),
        Column("manifest_id", STR, "Hash of the frozen input version set.", required=True),
        Column("rule_profile", STR, "Rule profile applied.", required=True),
        Column("rule_version", STR, "Version of the rule set and thresholds.", required=True),
        Column("rounding_mode", STR, "Rounding mode in force for this run.", required=True),
        Column("of_net_aed", AMOUNT_AED, "Net OF Accounted Value for the period."),
        Column("generated_aed", AMOUNT_AED, "Signed AED of the generated detail, before offsetting."),
        Column("generation_variance_aed", AMOUNT_AED, "of_net_aed minus generated_aed."),
        Column("document_line_count", I64),
        Column("blocking_finding_count", I32),
        Column("warning_finding_count", I32),
        Column("tie_out_passed", BOOL, "True when every blocking control passed."),
        Column("supersedes_run_id", STR, "Earlier run this corrected version replaces."),
        Column("created_by", STR, required=True),
        Column("created_at", TS, required=True),
        Column("completed_at", TS),
        Column("duration_seconds", pa.float64(), "Wall clock duration; diagnostic only, never an amount."),
        Column("notes", STR),
    ),
)

PERIOD_RELEASE = Table(
    name="period_release",
    spec_ref="2.6 and 18 Run & release",
    description="Released monthly batches; one active release per subnominal and period.",
    partition_by=("subnominal_id",),
    columns=(
        Column("release_id", STR, required=True),
        Column("run_id", STR, "Run that was released.", required=True),
        Column("subnominal_id", STR, required=True),
        Column("period", STR, required=True),
        Column("release_version", I32, "Version within the subnominal and period, 1-based.", required=True),
        Column("is_active", BOOL, "False once a corrected release supersedes this one.", required=True),
        Column("idempotency_key", STR, "Key that makes a repeated release return the same result.", required=True),
        Column("of_net_aed", AMOUNT_AED, required=True),
        Column("generated_aed", AMOUNT_AED, required=True),
        Column("generation_variance_aed", AMOUNT_AED, required=True),
        Column("document_line_count", I64, required=True),
        Column("released_by", STR, required=True),
        Column("released_at", TS, required=True),
        Column("superseded_by", STR, "Release that replaced this one."),
        Column("notes", STR),
    ),
)

# ==========================================================================
# Generated document list and invoice decisions
# ==========================================================================

DOCUMENT_LINE = Table(
    name="document_line",
    spec_ref="2.4, 3 and 18 Exception line",
    description="The generated document-level list that explains the OF movement.",
    partition_by=("subnominal_id", "period"),
    columns=(
        Column("line_id", STR, required=True),
        Column("run_id", STR, "Run that generated the line.", required=True),
        Column("nominal", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("period", STR, "Origin accounting period, YYYY-MM.", required=True),
        Column("source_type", STR, "SLP / CCD / IT_EXCHANGE / MANUAL_INVOICE / SPREADSHEET / RECEIVABLES.", required=True),
        Column("carrier", STR),
        Column("document", STR, "Ticket; null when the source supplied none."),
        Column("document_origin", STR, "Which field the document came from."),
        Column("raw_class", STR, "Sale/Refund label exactly as the legacy append wrote it.", required=True),
        Column("normalised_class", STR, "Sale / Refund / Others, for offset partitioning.", required=True),
        Column("approval_required", BOOL, "True for Others, Spreadsheet, Receivables and Manual.", required=True),
        Column("entered_amount", AMOUNT_SOURCE, "Signed amount in the entered currency, where applicable."),
        Column("entered_currency", STR),
        Column("charge_amount", AMOUNT_SOURCE, "Operational charge amount; never used in the invoice check."),
        Column("charge_currency", STR),
        Column("billed_amount", AMOUNT_SOURCE, "Signed billed amount, the invoice comparison basis."),
        Column("billing_currency", STR),
        Column("generated_aed", AMOUNT_AED, "Signed AED accounting basis for the monthly control.", required=True),
        Column("fx_rate_applied", RATE, "Rate used to value the line, where one was."),
        Column("fx_rate_record_id", STR, "Rate record applied, for audit."),
        Column("rc", STR, "Reconciliation Code, preserved as raw text."),
        Column("cost_centre", STR),
        Column("of_line_id", STR, "OF posting this line was derived from, where it was."),
        Column("of_journal_doc", STR, "OF Document Number retained as OF DOC."),
        Column("invoice_ref", STR, "Invoice reference in the OF comparison form."),
        Column("invoice_match_id", STR, "Invoice decision behind a CCD line."),
        Column("reason_codes", STR, "Pipe separated reason codes attached to this line."),
        Column("source_line_id", STR, "Identifier of the originating parsed source row.", required=True),
        *LINEAGE,
        Column("rule_version", STR, required=True),
        *INGEST_STAMP,
    ),
)

INVOICE_MATCH = Table(
    name="invoice_match",
    spec_ref="4 and 15 CCD candidate selection",
    description="One invoice-level matching decision and its search evidence.",
    partition_by=("subnominal_id", "period"),
    columns=(
        Column("invoice_match_id", STR, required=True),
        Column("run_id", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("period", STR, "OF period that anchored the search.", required=True),
        Column("invoice_ref", STR, "Normalised invoice reference.", required=True),
        Column("of_line_ids", STR, "Pipe separated OF anchors.", required=True),
        Column("expected_amount", AMOUNT_SOURCE, "Signed OF Entered Value to be explained.", required=True),
        Column("expected_currency", STR, required=True),
        Column("matched_amount", AMOUNT_SOURCE, "Signed billed amount accepted, in the same currency."),
        Column("variance_amount", AMOUNT_SOURCE, "expected_amount minus matched_amount."),
        Column("outcome", STR, "MATCHED / PARTIAL / NO_MATCH / AMBIGUOUS / BLOCKED.", required=True),
        Column("strategy", STR, "Which priority stage produced the accepted set."),
        Column("stages_searched", STR, "Pipe separated priority stages actually searched.", required=True),
        Column("accepted_months", STR, "Pipe separated coverage months of accepted lines."),
        Column("accepted_line_ids", STR, "Pipe separated accepted CCD line ids."),
        Column("alternative_line_ids", STR, "Candidates preserved for review but not allocated."),
        Column("missing_coverage", STR, "Coverage that would have been searched but is absent."),
        Column("reason_codes", STR, "Pipe separated reason codes for the decision."),
        Column("rule_version", STR, required=True),
        *INGEST_STAMP,
    ),
)

# ==========================================================================
# Exception Pool, offsets and Exchange Impact
# ==========================================================================

EXCEPTION_LINE = Table(
    name="exception_line",
    spec_ref="18 Exception line",
    description="The Exception Pool: released document lines and opening items.",
    partition_by=("subnominal_id",),
    columns=(
        Column("exception_line_id", STR, required=True),
        Column("origin", STR, "RELEASE or OPENING.", required=True),
        Column("release_id", STR, "Release that admitted the line, for released origin."),
        Column("opening_item_id", STR, "Opening item, for opening origin."),
        Column("line_id", STR, "Generated document line, for released origin."),
        Column("nominal", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("origin_period", STR, "Accounting period the item arose in, YYYY-MM.", required=True),
        Column("source_type", STR, required=True),
        Column("carrier", STR),
        Column("document", STR, "Ticket; null where none was supplied."),
        Column("raw_class", STR, required=True),
        Column("normalised_class", STR, required=True),
        Column("approval_required", BOOL, required=True),
        Column("signed_aed", AMOUNT_AED, "Immutable signed AED of the item.", required=True),
        Column("billed_amount", AMOUNT_SOURCE),
        Column("billing_currency", STR),
        Column("entered_amount", AMOUNT_SOURCE),
        Column("entered_currency", STR),
        Column("rc", STR),
        Column("invoice_ref", STR),
        Column("status", STR, "OPEN / OFFSET.", required=True),
        Column("row_version", I32, "Optimistic lock; incremented on every status change.", required=True),
        Column("reco_id", STR, "Committed reconciliation that cleared the line."),
        Column("impact_carry", BOOL, "True when the line represents an open Exchange Impact carry.", required=True),
        Column("reason_codes", STR),
        Column("opened_at", TS, required=True),
        Column("updated_at", TS, required=True),
    ),
)

OFFSET_PROPOSAL = Table(
    name="offset_proposal",
    spec_ref="5 and 16 Offset proposal",
    description="Proposed offset groups awaiting approval or auto-commit.",
    partition_by=("subnominal_id",),
    columns=(
        Column("proposal_id", STR, required=True),
        Column("run_id", STR, "Run that derived the proposal."),
        Column("subnominal_id", STR, required=True),
        Column("document", STR, "Document the group shares.", required=True),
        Column("normalised_class", STR, "Shared class, or MIXED where approval is required.", required=True),
        Column("route", STR, "AUTO_ELIGIBLE / APPROVAL_REQUIRED / BLOCKED.", required=True),
        Column("status", STR, "Proposed / Approved / Committed / Rejected / Stale.", required=True),
        Column("line_count", I32, required=True),
        Column("line_ids", STR, "Pipe separated exception line ids.", required=True),
        Column("line_versions", STR, "Pipe separated row versions at proposal time.", required=True),
        Column("group_sum_aed", AMOUNT_AED, "Signed sum of the group's AED lines.", required=True),
        Column("residual_aed", AMOUNT_AED, "Signed residual left by the group.", required=True),
        Column("threshold_aed", AMOUNT_AED, "Offset level applied.", required=True),
        Column("source_types", STR, "Pipe separated source types in the group.", required=True),
        Column("reason_codes", STR),
        Column("rule_version", STR, required=True),
        Column("blocked_reason", STR, "Why a blocked proposal cannot proceed."),
        Column("decided_by", STR, "Approver or rejector."),
        Column("decided_at", TS),
        Column("decision_note", STR),
        Column("created_at", TS, required=True),
    ),
)

RECONCILIATION = Table(
    name="reconciliation",
    spec_ref="5 Offset Pool and 18 Offset and membership",
    description="Committed offsets; history is never rewritten.",
    partition_by=("subnominal_id",),
    columns=(
        Column("reco_id", STR, "AUTO- or MAN- prefixed identifier.", required=True),
        Column("prefix", STR, "AUTO or MAN.", required=True),
        Column("origin", STR, "SYSTEM / MANUAL / SYSTEM_PROPOSAL.", required=True),
        Column("subnominal_id", STR, required=True),
        Column("document", STR, "Shared document, or null for a cross-document manual offset."),
        Column("cross_document", BOOL, "True for an authorised manual cross-document offset.", required=True),
        Column("proposal_id", STR, "Proposal this commit came from, where there was one."),
        Column("status", STR, "COMMITTED or REVERSED.", required=True),
        Column("offset_timestamp", TS, "Exact commit instant, UTC.", required=True),
        Column("offset_date", DATE, "Actual business offset date in the configured timezone.", required=True),
        Column("timezone", STR, "Timezone the business date was derived in.", required=True),
        Column("line_count", I32, required=True),
        Column("cleared_sum_aed", AMOUNT_AED, "Signed sum of the cleared lines.", required=True),
        Column("residual_aed", AMOUNT_AED, "Signed residual retained as Exchange Impact.", required=True),
        Column("threshold_aed", AMOUNT_AED, "Limit in force at the time of clearing.", required=True),
        Column("threshold_version", STR, "Version of that limit.", required=True),
        Column("policy_version", STR, required=True),
        Column("actor", STR, "Who performed the offset.", required=True),
        Column("approver", STR, "Who approved it, where approval was needed."),
        Column("reason_note", STR, "Recorded reason, required for manual offsets."),
        Column("reversed_by", STR, "Correction event that reversed this offset."),
    ),
)

RECONCILIATION_LINE = Table(
    name="reconciliation_line",
    spec_ref="18 Offset and membership",
    description="Group membership: one committed active membership per line.",
    partition_by=("subnominal_id",),
    columns=(
        Column("reco_id", STR, required=True),
        Column("exception_line_id", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("position", I32, "Stable commit order within the group.", required=True),
        Column("signed_aed", AMOUNT_AED, "The line's signed AED at the moment of clearing.", required=True),
        Column("row_version_at_commit", I32, required=True),
        Column("committed_at", TS, required=True),
    ),
)

EXCHANGE_IMPACT = Table(
    name="exchange_impact_contribution",
    spec_ref="5 Exchange Impact and 18",
    description="Signed residual contributions, summed by subnominal and actual offset date.",
    partition_by=("subnominal_id",),
    columns=(
        Column("impact_contribution_id", STR, required=True),
        Column("reco_id", STR, "The reconciliation that produced the residual.", required=True),
        Column("subnominal_id", STR, required=True),
        Column("offset_date", DATE, "Actual business offset date, not OF month end.", required=True),
        Column("timezone", STR, required=True),
        Column("contribution_aed", AMOUNT_AED, "Signed residual contribution; may be zero.", required=True),
        Column("origin", STR, "SYSTEM / MANUAL / SYSTEM_PROPOSAL, for report filtering.", required=True),
        Column("carry_line_id", STR, "Exception line representing an open nonzero carry."),
        Column("created_at", TS, required=True),
    ),
)

# ==========================================================================
# Next month tagging
# ==========================================================================

TAG_RUN = Table(
    name="tag_run",
    spec_ref="6 and 16 Tag run",
    description="Next-month lookup runs; a published snapshot replaces the prior one.",
    columns=(
        Column("tag_run_id", STR, required=True),
        Column("lookup_month", STR, "Month whose interim data was searched, YYYY-MM.", required=True),
        Column("scope_subnominals", STR, "Pipe separated subnominals in scope.", required=True),
        Column("status", STR, "Queued / Validating / Calculated / Published / Failed.", required=True),
        Column("snapshot_version", I32, "Version within the scope, 1-based.", required=True),
        Column("ccd_file_ids", STR, "Interim CCD versions searched."),
        Column("slp_file_ids", STR, "Interim SLP versions searched."),
        Column("coverage_warning", STR, "Which expected interim coverage was absent."),
        Column("tags_written", I32),
        Column("tags_cleared", I32),
        Column("documents_checked", I64),
        Column("reason_codes", STR),
        Column("started_by", STR, required=True),
        Column("started_at", TS, required=True),
        Column("published_at", TS),
        Column("failure_reason", STR),
    ),
)

DOCUMENT_TAG = Table(
    name="document_tag",
    spec_ref="6 and 18 Tag run/result",
    description="Published next-month tags; absence is blank, never a stale month.",
    partition_by=("subnominal_id",),
    columns=(
        Column("tag_id", STR, required=True),
        Column("tag_run_id", STR, required=True),
        Column("subnominal_id", STR, required=True),
        Column("exception_line_id", STR, required=True),
        Column("document", STR, required=True),
        Column("lookup_month", STR, "Month the tag refers to, YYYY-MM.", required=True),
        Column("found_in_ccd", BOOL, required=True),
        Column("found_in_slp", BOOL, required=True),
        Column("source_hits", STR, "Pipe separated evidence line ids.", required=True),
        Column("snapshot_version", I32, required=True),
        Column("published_at", TS, required=True),
    ),
)

# ==========================================================================
# Findings and audit
# ==========================================================================

FINDING = Table(
    name="finding",
    spec_ref="16 Reason codes for UI and reports",
    description="Reason-coded conditions raised by a run.",
    partition_by=("run_id",),
    columns=(
        Column("finding_id", STR, required=True),
        Column("run_id", STR, required=True),
        Column("reason_code", STR, required=True),
        Column("severity", STR, "BLOCK / WARN / INFO.", required=True),
        Column("message", STR, required=True),
        Column("subnominal", STR),
        Column("period", STR),
        Column("target", STR, "What the finding is about."),
        Column("source_file_id", STR),
        Column("source_row", I64),
        Column("business_key", STR),
        Column("exposure_aed", AMOUNT_AED, "Signed money at risk; null means genuinely unknown."),
        Column("next_action", STR, required=True),
        Column("detail", STR),
        Column("created_at", TS, required=True),
    ),
)

AUDIT_EVENT = Table(
    name="audit_event",
    spec_ref="8 and 18 Audit and notes",
    description="Append-only record of who did what.",
    partition_by=("event_date",),
    columns=(
        Column("event_id", STR, required=True),
        Column("event_date", STR, "UTC date of the event, YYYY-MM-DD.", required=True),
        Column("actor", STR, required=True),
        Column("action", STR, required=True),
        Column("target_type", STR, required=True),
        Column("target_id", STR, required=True),
        Column("subnominal_id", STR),
        Column("period", STR),
        Column("result", STR, "OK / REJECTED / FAILED.", required=True),
        Column("reason_code", STR),
        Column("correlation_id", STR),
        Column("detail", STR, "No payment identifiers or raw customer data."),
        Column("occurred_at", TS, required=True),
    ),
)

ALL_TABLES: dict[str, Table] = {
    t.name: t
    for t in (
        SOURCE_FILE,
        REJECT_ROW,
        OF_POSTING,
        SLP_LINE,
        CCD_LINE,
        IT_EXCHANGE_LINE,
        FX_RATE,
        RECEIVABLES_LINE,
        RECEIVABLES_TICKET,
        OPENING_ITEM,
        CLOSING_CONTROL,
        PROCESSING_RUN,
        PERIOD_RELEASE,
        DOCUMENT_LINE,
        INVOICE_MATCH,
        EXCEPTION_LINE,
        OFFSET_PROPOSAL,
        RECONCILIATION,
        RECONCILIATION_LINE,
        EXCHANGE_IMPACT,
        TAG_RUN,
        DOCUMENT_TAG,
        FINDING,
        AUDIT_EVENT,
    )
}


# ==========================================================================
# Conforming
# ==========================================================================

TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "1", "x"})
FALSE_TOKENS = frozenset({"false", "f", "no", "n", "0"})
BLANK_TOKENS = frozenset({"", "-", "null", "none", "n/a", "na"})


def _as_bool(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if not isinstance(value, str) and pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value).strip().lower()
    if token in TRUE_TOKENS:
        return True
    if token in FALSE_TOKENS:
        return False
    if token in BLANK_TOKENS:
        return None
    raise ValueError(f"cannot interpret {value!r} as a true/false flag")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, Decimal)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - exotic objects
        return False


def _coerce_amount(series: pd.Series, column: Column) -> pd.Series:
    """Bring a monetary column to exact :class:`Decimal` at its declared scale.

    An int64 input is read as an amount already scaled by the column's scale,
    which is how the engine carries money in memory.  A binary float is
    refused: section 9 forbids float in accounting paths, and accepting one
    here would launder a value that has already lost exactness.
    """
    scale = column.dtype.scale
    exponent = Decimal(1).scaleb(-scale)

    if pd.api.types.is_float_dtype(series.dtype):
        raise TypeError(
            f"column {column.name!r} is monetary: pass int64 scaled by {scale}, "
            "text, or Decimal - never a binary float"
        )

    def one(value: Any) -> Decimal | None:
        if _is_missing(value):
            return None
        if isinstance(value, Decimal):
            return value.quantize(exponent)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return from_scaled(int(value), scale)
        if isinstance(value, float):
            raise TypeError(
                f"column {column.name!r} received a binary float ({value!r}); "
                "monetary values must be int64-scaled, text or Decimal"
            )
        return Decimal(str(value).strip()).quantize(exponent)

    # Built explicitly as an object column rather than with Series.map, whose
    # result dtype depends on the pandas version: on pandas 3.1 a map over a
    # nullable Int64 column keeps the Int64 dtype, which would hand Arrow an
    # integer column to store as decimal128.  Arrow rejects that outright on
    # some versions and would otherwise store the scaled integer as though it
    # were already a decimal - a hundredfold error on every amount.  The dtype
    # is therefore stated, never inferred.
    return pd.Series(
        [one(value) for value in series], index=series.index, dtype=object
    )


def _coerce_series(series: pd.Series, column: Column) -> pd.Series:
    dtype = column.dtype

    if pa.types.is_decimal(dtype):
        return _coerce_amount(series, column)

    if dtype == DATE:
        parsed = pd.to_datetime(series, errors="coerce")
        if getattr(parsed.dtype, "tz", None) is not None:
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        return parsed.dt.floor("D")

    if pa.types.is_timestamp(dtype):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        return parsed

    if pa.types.is_boolean(dtype):
        if pd.api.types.is_bool_dtype(series.dtype):
            return series.astype("boolean")
        return pd.Series(
            [_as_bool(v) for v in series], index=series.index, dtype=object
        ).astype("boolean")

    if pa.types.is_integer(dtype):
        numeric = pd.to_numeric(series, errors="coerce")
        bits = 64 if pa.types.is_int64(dtype) else 32
        return numeric.round().astype(f"Int{bits}")

    if pa.types.is_floating(dtype):
        return pd.to_numeric(series, errors="coerce").astype("float64")

    return pd.Series(
        [None if _is_missing(v) else str(v) for v in series],
        index=series.index,
        dtype=object,
    )


def conform(frame: pd.DataFrame, table: Table, *, strict: bool = True) -> pd.DataFrame:
    """Return ``frame`` with exactly ``table``'s columns, in order, exactly typed."""
    out = pd.DataFrame(index=frame.index)
    for column in table.columns:
        if column.name in frame.columns:
            out[column.name] = _coerce_series(frame[column.name], column)
        else:
            if column.required and strict:
                raise ValueError(
                    f"required column {column.name!r} missing for table {table.name!r}"
                )
            out[column.name] = pd.Series([None] * len(frame), index=frame.index, dtype=object)
    if strict:
        for column in table.columns:
            if column.required and out[column.name].isna().any():
                count = int(out[column.name].isna().sum())
                raise ValueError(
                    f"column {column.name!r} of {table.name!r} is required but has "
                    f"{count} null value(s)"
                )
    return out


def to_arrow(frame: pd.DataFrame, table: Table, *, strict: bool = True) -> pa.Table:
    conformed = conform(frame, table, strict=strict)
    return pa.Table.from_pandas(
        conformed, schema=table.arrow_schema, preserve_index=False, safe=False
    )


def empty_frame(table: Table) -> pd.DataFrame:
    return table.arrow_schema.empty_table().to_pandas()


def rows_to_frame(rows: Sequence[Mapping[str, Any]], table: Table) -> pd.DataFrame:
    """Build a frame from row dicts with the monetary columns typed.

    ``pd.DataFrame(rows)`` infers a column's type from its values, and a
    monetary column holding a mix of scaled integers and ``None`` - a released
    month with both a CCD line, which has a billed amount, and an SLP line,
    which has none - infers as ``float64``.  Every such amount would then be a
    binary float, which the schema rightly refuses, so the write fails on the
    ordinary case rather than the unusual one.  Declaring the monetary columns
    as nullable ``Int64`` up front keeps the integers exact and the nulls null.
    """
    if not rows:
        return empty_frame(table)
    records = list(rows)
    frame = pd.DataFrame(records)
    for column in table.columns:
        if column.name not in frame.columns or not pa.types.is_decimal(column.dtype):
            continue
        # Read the ORIGINAL values, not the column pandas has already inferred:
        # by the time a mixed int-and-None column reaches the frame it is
        # float64 and the integers it held are no longer integers.
        original = [record.get(column.name) for record in records]
        present = [v for v in original if not _is_missing(v)]
        if not present:
            frame[column.name] = pd.array([None] * len(records), dtype="Int64")
        elif all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            for v in present
        ):
            frame[column.name] = pd.array(
                [None if _is_missing(v) else int(v) for v in original], dtype="Int64"
            )
    return frame


def to_scaled(frame: pd.DataFrame, table: Table, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Convert monetary columns from ``Decimal`` back to scaled ``int64``.

    Read a dataset, call this, and arithmetic is exact integer fixed point
    again.  Missing stays missing: a null amount becomes ``pd.NA``, never 0.
    """
    from .money import to_scaled as _to_scaled

    out = frame.copy()
    wanted = set(columns) if columns else set(table.amount_columns)
    for name in table.amount_columns:
        if name not in out.columns or name not in wanted:
            continue
        scale = table.column(name).dtype.scale
        out[name] = out[name].map(
            lambda v: pd.NA if _is_missing(v) else _to_scaled(Decimal(str(v)), scale)
        ).astype("Int64")
    return out


def describe(tables: Iterable[Table] | None = None) -> pd.DataFrame:
    rows = []
    for table in tables if tables is not None else ALL_TABLES.values():
        for column in table.columns:
            rows.append(
                {
                    "table": table.name,
                    "spec_ref": table.spec_ref,
                    "column": column.name,
                    "arrow_type": str(column.dtype),
                    "required": column.required,
                    "partition_key": column.name in table.partition_by,
                    "description": column.description or GLOSSARY.get(column.name, ""),
                }
            )
    return pd.DataFrame(rows)


GLOSSARY: dict[str, str] = {
    "source_file_id": "File the row was read from.",
    "source_row": "0-based row offset inside the source file.",
    "ingested_at": "UTC timestamp the row was staged.",
    "run_id": "Generation run the row belongs to.",
    "subnominal_id": "Approved subnominal the row belongs to.",
    "nominal": "Nominal account, 17029.",
    "period": "Financial period, YYYY-MM.",
    "coverage_month": "Coverage month of the source file, YYYY-MM.",
    "carrier": "Carrier numeric code.",
    "document": "Ticket / document number.",
    "rc": "Reconciliation Code, preserved as raw text.",
    "cost_centre": "Cost centre as supplied.",
    "rule_version": "Version of the rule set that produced the row.",
    "generation": "Official or Interim.",
    "invoice_month": "Billing month of the invoice, YYYY-MM.",
    "reason_codes": "Pipe separated reason codes attached to the row.",
    "created_at": "UTC creation timestamp.",
    "invoice_ref": "Invoice reference in the OF comparison form.",
    "notes": "Free text recorded against the row.",
    "subnominal": "Approved subnominal the row belongs to.",
    "billing_currency": "Currency of the billed amount.",
    "entered_currency": "Currency of the entered value.",
    "charge_currency": "Currency of the operational charge amount.",
    "currency": "Currency as supplied.",
    "acquirer_account": "Acquirer account as supplied.",
    # -- identifiers ---------------------------------------------------
    "reject_id": "Identifier of this rejected source row.",
    "of_line_id": "Identifier of this parsed OF posting.",
    "slp_line_id": "Identifier of this parsed SLP3209 line.",
    "ccd_line_id": "Identifier of this parsed CCD4009 line.",
    "it_line_id": "Identifier of this parsed IT Exchange row.",
    "rate_record_id": "Identifier of this approved rate record.",
    "receivables_line_id": "Identifier of this parsed Receivables line.",
    "opening_item_id": "Identifier of this cutover opening item.",
    "closing_control_id": "Identifier of this independent closing control.",
    "line_id": "Identifier of this generated document line.",
    "invoice_match_id": "Identifier of this invoice matching decision.",
    "exception_line_id": "Identifier of this Exception Pool line.",
    "proposal_id": "Identifier of this offset proposal.",
    "reco_id": "Identifier of this committed reconciliation group.",
    "impact_contribution_id": "Identifier of this Exchange Impact contribution.",
    "release_id": "Identifier of this period release.",
    "tag_run_id": "Identifier of the tagging run that wrote the row.",
    "tag_id": "Identifier of this document tag.",
    "finding_id": "Identifier of this finding.",
    "event_id": "Identifier of this audit event.",
    "correlation_id": "Groups the events of one user action.",
    "business_key": "Approved key that identifies the same business row across extracts.",
    # -- classification ------------------------------------------------
    "source_type": "Source the row came from.",
    "raw_class": "Sale/Refund label exactly as the source wrote it.",
    "normalised_class": "Sale / Refund / Others, for offset partitioning.",
    "approval_required": "True where the line may never clear without an approver.",
    "expected_currency": "Currency the OF invoice was entered in.",
    "timezone": "IANA zone the business date was derived in.",
    "policy_version": "Version of the offset policy applied.",
    # -- amounts -------------------------------------------------------
    "billed_amount": "Signed billed amount, the invoice comparison basis.",
    "entered_amount": "Signed amount in the entered currency.",
    "of_net_aed": "Net OF Accounted Value for the subnominal and period.",
    "generated_aed": "Net signed AED of the generated detail.",
    "generation_variance_aed": "OF net less generated detail; zero in a released period.",
    # -- counts --------------------------------------------------------
    "line_count": "Lines in the group.",
    "document_line_count": "Generated document lines in the run.",
    "blocking_finding_count": "Findings that block release.",
    "warning_finding_count": "Findings that warn without blocking.",
    "tags_written": "Document tags written by the run.",
    "tags_cleared": "Stale document tags removed by the run.",
    "documents_checked": "Open pool documents the run looked up.",
    "snapshot_version": "Version of the tag snapshot the row belongs to.",
    "row_version_at_commit": "Line version the commit was checked against.",
    # -- tagging -------------------------------------------------------
    "found_in_ccd": "The document was present in the CCD lookup data.",
    "found_in_slp": "The document was present in the SLP lookup data.",
    # -- findings and audit --------------------------------------------
    "reason_code": "Reason code from the register.",
    "message": "Human readable statement of what was found.",
    "next_action": "What the register says to do about it.",
    "detail": "Supporting values, as JSON text.",
    "actor": "User or service that performed the action.",
    "action": "What was done.",
    "target_type": "Kind of object the action was performed on.",
    "target_id": "Identifier of that object.",
    "decision_note": "Reason the decider recorded.",
    "failure_reason": "Why the run did not publish.",
    # -- actors and timestamps -----------------------------------------
    "created_by": "Actor who started the run.",
    "started_by": "Actor who started the run.",
    "released_by": "Actor who released the period.",
    "completed_at": "UTC timestamp the run finished.",
    "started_at": "UTC timestamp the run started.",
    "released_at": "UTC timestamp the period was released.",
    "published_at": "UTC timestamp the rows became visible.",
    "decided_at": "UTC timestamp the decision was recorded.",
    "committed_at": "UTC timestamp the group was committed.",
    "signed_off_at": "UTC timestamp the baseline was signed off.",
    "occurred_at": "UTC timestamp the action happened.",
    "opened_at": "UTC timestamp the line entered the pool.",
    "updated_at": "UTC timestamp the line last changed.",
}
