"""Reason codes, severity and findings.

Specification section 16 defines the reason codes the UI and reports use.  A
finding records *why* something is unresolved, what it affects and what signed
money is exposed, so that nothing is ever silently dropped or zeroed.

Severity is configurable with safe defaults (section 16): *"financial-control
failures block release; informational tags do not."*
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable

from .money import SCALE_AED, from_scaled

BLOCK = "BLOCK"
WARN = "WARN"
INFO = "INFO"
SEVERITIES = (BLOCK, WARN, INFO)


@dataclass(frozen=True)
class Reason:
    """One reason code in the register."""

    code: str
    description: str
    default_severity: str
    next_action: str
    #: True where section 11 or 22 leaves the handling open for Finance.
    open_decision: bool = False
    #: True where the code is **not** in the proposed list of section 16.
    #: The specification calls that list "proposed", so the register may be
    #: extended, but an extension is marked so a reader can tell at a glance
    #: which codes came from the specification and which did not.
    extension: bool = False


_REGISTER: tuple[Reason, ...] = (
    # -- intake -----------------------------------------------------------
    Reason(
        "FILE_REQUIRED",
        "A required official input for the run is absent.",
        BLOCK,
        "Upload the missing official input for the declared coverage.",
    ),
    Reason(
        "INVALID_SCHEMA",
        "The file does not present the required canonical headers.",
        BLOCK,
        "Correct the extract or map the source profile, then re-upload.",
    ),
    Reason(
        "INVALID_AMOUNT",
        "A monetary value is present but not a valid fixed-point amount.",
        BLOCK,
        "Correct the source value; it is not treated as zero.",
    ),
    Reason(
        "SCOPE_UNKNOWN",
        "An account or subnominal could not be mapped to approved scope.",
        BLOCK,
        "Add the account to the approved subnominal mapping.",
    ),
    Reason(
        "DUPLICATE_FILE",
        "Byte-identical content already registered for this source and coverage.",
        BLOCK,
        "Confirm whether this is a re-upload, a correction or a new batch.",
    ),
    Reason(
        "DUPLICATE_BUSINESS_ROW",
        "The same business row appears more than once across accepted inputs.",
        BLOCK,
        "Resolve the duplicate before release; no amount may be counted twice.",
    ),
    # -- period and scope --------------------------------------------------
    Reason(
        "PERIOD_GAP",
        "An earlier period for this subnominal has not been released.",
        BLOCK,
        "Release the earlier period first; periods are sequential.",
    ),
    Reason(
        "INACTIVE_SUBNOMINAL",
        "The subnominal is inactive and is read-only.",
        BLOCK,
        "No upload, generation, release or clearing is permitted.",
    ),
    Reason(
        "NOT_AUTHORISED",
        "The actor lacks the effective permission for this action and scope.",
        BLOCK,
        "Request the capability for that subnominal through an access group.",
    ),
    # -- invoice matching --------------------------------------------------
    Reason(
        "OF_INVOICE_AMBIGUOUS",
        "An invoice reference resolves to conflicting OF rows.",
        BLOCK,
        "Resolve the conflict; a source amount must never be counted twice.",
    ),
    Reason(
        "CCD_NO_MATCH",
        "No official CCD line was found for the invoice in any searched period.",
        WARN,
        "Supply the covering official CCD file or investigate the invoice.",
    ),
    Reason(
        "CCD_PARTIAL",
        "Official CCD lines explain only part of the invoice amount.",
        WARN,
        "Supply the remaining coverage or confirm the cross-month policy.",
        open_decision=True,
    ),
    Reason(
        "CCD_AMBIGUOUS",
        "More than one candidate set would satisfy the invoice.",
        BLOCK,
        "Report the ambiguity; do not select a potentially duplicated set.",
    ),
    Reason(
        "NEXT_CCD_NOT_AVAILABLE",
        "The next-month official CCD needed for the lookup is not yet loaded.",
        WARN,
        "Show the missing coverage; never substitute an interim file.",
    ),
    # -- FX ----------------------------------------------------------------
    Reason(
        "FX_RATE_MISSING",
        "No approved rate for the billing currency and OF invoice month.",
        BLOCK,
        "Load the consolidated rate; AED is not derived from a guessed rate.",
    ),
    Reason(
        "FX_RATE_NONUNIQUE",
        "More than one active rate for the billing currency and month.",
        BLOCK,
        "Resolve the duplicate rate record before valuation.",
    ),
    # -- generation --------------------------------------------------------
    Reason(
        "DOCUMENT_MISSING",
        "An amount carries no usable document identifier.",
        WARN,
        "Investigate the ticket; the amount is retained, never fabricated.",
        open_decision=True,
    ),
    Reason(
        "MANUAL_SPREADSHEET_OVERLAP",
        "An OF amount qualifies as both a Manual Invoice and a Spreadsheet line.",
        BLOCK,
        "Apply the documented precedence rule; do not contribute both.",
    ),
    # -- control -----------------------------------------------------------
    Reason(
        "OF_VARIANCE",
        "Generated signed AED detail does not equal net OF Accounted Value.",
        BLOCK,
        "Explain the variance; the AED 0.01 offset level is not a release tolerance.",
    ),
    Reason(
        "CLOSING_VARIANCE",
        "The independent OF closing control differs from the open pool balance.",
        WARN,
        "Report separately; the monthly movement may still have tied.",
    ),
    # -- workflow ----------------------------------------------------------
    Reason(
        "APPROVAL_REQUIRED",
        "A proposed offset involves a source class that needs approval.",
        WARN,
        "Route to the approval queue; rows stay open until approved.",
    ),
    Reason(
        "STALE_LINE",
        "A selected line changed version or was cleared by another actor.",
        BLOCK,
        "Re-read the selection and retry; the stale commit is rejected.",
    ),
    # -- extensions beyond the proposed list of section 16 ------------------
    Reason(
        "COVERAGE_MISMATCH",
        "Declared coverage or row count does not agree with the file content.",
        WARN,
        "Confirm which is right before the version is accepted; the file is "
        "not re-dated to match the declaration.",
        extension=True,
    ),
    Reason(
        "RUN_FAILED",
        "The run stopped on an unexpected error and produced no draft.",
        BLOCK,
        "Read the recorded error, fix the cause and recompute; nothing was "
        "published, so no figure changed.",
        extension=True,
    ),
    Reason(
        "UPLOAD_UNSAFE",
        "The upload failed a safety control: size, extension, archive or macro.",
        BLOCK,
        "Supply the extract in an approved format within the configured limit.",
        extension=True,
    ),
    Reason(
        "VERSION_CONFLICT",
        "Different content was supplied for a coverage that already has an "
        "accepted version.",
        BLOCK,
        "Decide explicitly whether this is a correction, a replacement or an "
        "additional business batch; section 13 forbids deciding from the "
        "filename.",
        extension=True,
    ),
)

REGISTER: dict[str, Reason] = {r.code: r for r in _REGISTER}
CODES: tuple[str, ...] = tuple(REGISTER)

#: Codes added beyond the proposed list of section 16.
EXTENSION_CODES: tuple[str, ...] = tuple(
    code for code, reason in REGISTER.items() if reason.extension
)

#: Codes whose handling specification sections 11 and 22 leave open.
OPEN_DECISION_CODES: tuple[str, ...] = tuple(
    code for code, reason in REGISTER.items() if reason.open_decision
)


def reason(code: str) -> Reason:
    try:
        return REGISTER[code]
    except KeyError as exc:
        raise KeyError(
            f"unknown reason code {code!r}; the register holds {sorted(REGISTER)}"
        ) from exc


def severity_of(code: str, overrides: dict[str, str] | None = None) -> str:
    """Effective severity for a code, honouring configured overrides."""
    if overrides and code in overrides:
        value = overrides[code]
        if value not in SEVERITIES:
            raise ValueError(f"severity for {code} must be one of {SEVERITIES}, got {value!r}")
        return value
    return reason(code).default_severity


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


@dataclass
class Finding:
    """One unresolved or noteworthy condition.

    ``exposure_aed_scaled`` is the signed money at risk where it is known;
    ``None`` means the exposure is genuinely unknown, which is not zero.
    """

    code: str
    severity: str
    message: str
    subnominal: str | None = None
    period: str | None = None
    target: str | None = None
    source_file_id: str | None = None
    source_row: int | None = None
    business_key: str | None = None
    exposure_aed_scaled: int | None = None
    next_action: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def blocks_release(self) -> bool:
        return self.severity == BLOCK

    @property
    def exposure_aed(self) -> Decimal | None:
        return from_scaled(self.exposure_aed_scaled, SCALE_AED)

    def as_row(self) -> dict[str, Any]:
        return {
            "reason_code": self.code,
            "severity": self.severity,
            "message": self.message,
            "subnominal": self.subnominal,
            "period": self.period,
            "target": self.target,
            "source_file_id": self.source_file_id,
            "source_row": self.source_row,
            "business_key": self.business_key,
            "exposure_aed": self.exposure_aed_scaled,
            "next_action": self.next_action or reason(self.code).next_action,
            "detail": _render_detail(self.detail),
        }


def _render_detail(detail: dict[str, Any]) -> str | None:
    if not detail:
        return None
    return "; ".join(f"{k}={v}" for k, v in sorted(detail.items()))


def make(
    code: str,
    message: str,
    *,
    overrides: dict[str, str] | None = None,
    **kwargs: Any,
) -> Finding:
    """Build a finding, resolving severity from the register and overrides."""
    return Finding(
        code=code,
        severity=severity_of(code, overrides),
        message=message,
        next_action=kwargs.pop("next_action", None) or reason(code).next_action,
        **kwargs,
    )


def blocking(findings: Iterable[Finding]) -> list[Finding]:
    return [f for f in findings if f.blocks_release]


def describe_register() -> list[dict[str, Any]]:
    """The register, for the Administration screen and documentation."""
    return [
        {
            "reason_code": r.code,
            "default_severity": r.default_severity,
            "open_decision": r.open_decision,
            "spec_proposed": not r.extension,
            "description": r.description,
            "next_action": r.next_action,
        }
        for r in _REGISTER
    ]
