"""Configuration for Project 17029.

Everything the engine does is driven from YAML so that a new feed, a changed
threshold or a new subnominal never needs a code change.

Safe defaults
-------------
Specification section 22 gives a safe design for every decision Finance has
not yet closed, and this module encodes those defaults rather than guessing a
permissive one:

``auto_offset_enabled``        ``False`` - *"disable production auto-offset
                               until signed off"*.
``cross_month_ccd_enabled``    ``False`` - *"no unsupported automatic
                               combination"*.
``receivables_enabled``        ``False`` - Receivables is not in the supplied
                               M692 append and is enabled only after scope,
                               signs and allocation are validated.
``corrections_enabled``        ``False`` - *"until defined, disable"*.
``auto_offset_horizon``        ``new_lines_only`` - a generation run's
                               auto-clear touches only newly generated lines.
``release_tolerance_aed``      ``0`` and not configurable - the AED 0.01 offset
                               level is **not** a release tolerance.

Credit subnominals are listed and configured but never routed through the
Exception engine (rule CRD-01).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from pathlib import Path
from typing import Any, Literal

import yaml

from .money import DEFAULT_ROUNDING, ROUNDING_MODES, SCALE_AED, parse_decimal, to_scaled
from .reasons import SEVERITIES, REGISTER

DEFAULT_CONFIG_PATH = Path("config/nominal_17029.yaml")

SubnominalType = Literal["Exception", "Credit"]
SOURCE_TYPES = (
    "OF",
    "SLP3209",
    "CCD4009",
    "IT_EXCHANGE",
    "FX_RATE",
    "RECEIVABLES",
    "OPENING",
    "CLOSING",
)
GENERATIONS = ("Official", "Interim")

#: Source classes that may never clear without approval (section 5).
APPROVAL_SOURCE_TYPES = ("MANUAL_INVOICE", "SPREADSHEET", "RECEIVABLES")


class ConfigError(ValueError):
    """The configuration cannot be used as given."""


def _aed(value: Any, *, field_name: str) -> int:
    """Parse an AED threshold into a scaled integer, never a float."""
    parsed = parse_decimal(value, field=field_name)
    if parsed is None:
        raise ConfigError(f"{field_name} must be an amount, got {value!r}")
    return to_scaled(parsed, SCALE_AED)


# --------------------------------------------------------------------------


@dataclass
class Subnominal:
    """One subnominal and its approved account mapping."""

    code: str
    name: str = ""
    type: SubnominalType = "Exception"
    active: bool = True
    owner: str = ""
    rule_profile: str = "m692_legacy"
    #: Exact source account codes that map here. Section 3 replaces the legacy
    #: substring account filter with an exact mapping.
    account_codes: list[str] = field(default_factory=list)
    #: How OF writes this subnominal, e.g. "M692".
    of_code: str | None = None
    #: Alternative support spelling, e.g. "17029-692".
    support_code: str | None = None
    cutover_period: str | None = None
    subnominal_tolerance_aed: str | None = None

    def __post_init__(self) -> None:
        if self.type not in ("Exception", "Credit"):
            raise ConfigError(f"subnominal {self.code}: type must be Exception or Credit")
        if self.of_code is None:
            self.of_code = self.code

    @property
    def is_exception(self) -> bool:
        return self.type == "Exception"

    @property
    def processable(self) -> bool:
        """Only an active Exception subnominal may be generated or released."""
        return self.is_exception and self.active

    @property
    def aliases(self) -> list[str]:
        values = [self.code, self.of_code, self.support_code]
        return [v for v in values if v]


@dataclass
class Thresholds:
    """Offset levels and their versions."""

    #: Section 5: AED 0.01 is the stated generation offset level.
    auto_offset_aed: str = "0.01"
    #: Section 11.1 open: inclusive of the level, or strictly below it.
    auto_offset_inclusive: bool = True
    #: Section 22 safe default: propose, never commit, until Finance signs off.
    auto_offset_enabled: bool = False
    #: Section 22: a run's auto-clear sees only its own newly generated lines.
    auto_offset_horizon: Literal["new_lines_only", "all_open"] = "new_lines_only"
    #: Section 5: the manual limit effective at the time of clearing.
    manual_limit_aed: str = "0.00"
    manual_limit_version: str = "unset"
    #: Section 5 open: whether manual clearing may mix Sale and Refund.
    manual_allows_mixed_class: bool = False
    #: Section 5 open: whether a cross-document manual offset is permitted.
    manual_allows_cross_document: bool = True
    version: str = "v1"

    @property
    def auto_offset_aed_scaled(self) -> int:
        return _aed(self.auto_offset_aed, field_name="thresholds.auto_offset_aed")

    @property
    def manual_limit_aed_scaled(self) -> int:
        return _aed(self.manual_limit_aed, field_name="thresholds.manual_limit_aed")

    def within_auto_offset(self, residual_scaled: int) -> bool:
        limit = self.auto_offset_aed_scaled
        magnitude = abs(int(residual_scaled))
        return magnitude <= limit if self.auto_offset_inclusive else magnitude < limit

    def within_manual_limit(self, residual_scaled: int) -> bool:
        return abs(int(residual_scaled)) <= self.manual_limit_aed_scaled


@dataclass
class CcdPolicy:
    """How the official CCD archive is searched (sections 4 and 15)."""

    priority: list[str] = field(
        default_factory=lambda: ["current", "previous", "next", "older"]
    )
    older_order: Literal["newest_first", "oldest_first"] = "newest_first"
    older_limit_months: int = 24
    #: Section 22 safe default: no automatic cross-month combination.
    cross_month_enabled: bool = False
    #: Section 15: which month anchors the first lookup.
    search_anchor: Literal["of_period", "invoice_month"] = "of_period"
    #: Section 4.1: the expected shape of a raw CCD invoice reference.
    invoice_ref_pattern: str = r"^(?P<serial>\d+)/(?P<y1>\d{2})-(?P<y2>\d{2})$"
    invoice_ref_suffix: str = "R"
    #: Section 15: the approved business identity for duplicate detection.
    business_key_fields: list[str] = field(
        default_factory=lambda: [
            "carrier",
            "document",
            "invoice_ref_of_format",
            "billing_currency",
            "billed_raw",
            "payment_ref",
        ]
    )

    def __post_init__(self) -> None:
        allowed = {"current", "previous", "next", "older"}
        unknown = set(self.priority) - allowed
        if unknown:
            raise ConfigError(f"ccd.priority has unknown stage(s) {sorted(unknown)}")


@dataclass
class ReleasePolicy:
    """What may and may not be released (sections 2.5, 2.6 and 11.2)."""

    #: Section 11.2 open: whether unresolved ticket detail blocks a release.
    unresolved_documents: Literal["warn", "block"] = "warn"
    #: Section 14 stage 3: no OF rows is not proof of a zero month.
    allow_zero_activity_release: bool = False
    #: Section 22: corrections to a released month need an approved workflow.
    corrections_enabled: bool = False
    require_closing_control: bool = False

    @property
    def release_tolerance_aed_scaled(self) -> int:
        """Always zero.

        Section 2.5: *"The AED 0.01 offset rule is not a permission to release
        an OF generation variance."*  This is a property, not a setting, so no
        configuration can introduce a release tolerance by accident.
        """
        return 0


@dataclass
class OfDerived:
    """The OF-derived Manual Invoice and Spreadsheet branches (section 3).

    These were hard-coded predicates in the legacy query.  Section 3 says to
    rebuild them as explicit, configured branches rather than copying the
    pasted query, so each predicate is declared here.
    """

    #: Manual Invoice: OF rows whose Document Seq Name is not one of these...
    manual_seq_exclusions: list[str] = field(
        default_factory=lambda: ["RAPPSC", "RAPPSI"]
    )
    #: ...and whose Batch Source is not one of these.
    manual_batch_exclusions: list[str] = field(default_factory=lambda: ["RAPID"])
    #: Spreadsheet: OF rows whose Batch Source equals this.
    spreadsheet_batch_source: str = "Spreadsheet"
    #: Section 3: *"Do not create both a Manual Invoice and Spreadsheet
    #: contribution for the same OF amount unless a documented rule justifies
    #: it."*  A Spreadsheet row satisfies the Manual Invoice predicate too, so
    #: one branch has to own it. The more specific rule owns it by default,
    #: the amount is counted once, and the overlap is always reported.
    overlap_owner: Literal["spreadsheet", "manual_invoice"] = "spreadsheet"
    #: Safe default: count the amount once and report. Set to "block" to
    #: refuse the run until Finance documents which branch owns the rows.
    overlap_action: Literal["count_once", "block"] = "count_once"
    #: Section 3: the Spreadsheet branch substitutes RC as a candidate
    #: document. Whether RC is a usable document identifier is open, so it is
    #: recorded with its origin and never silently treated as a ticket.
    spreadsheet_document_from_rc: bool = True
    #: Section 5 and 3: Manual, Spreadsheet and Receivables classes must never
    #: be auto-cleared.
    approval_required_sources: list[str] = field(
        default_factory=lambda: ["MANUAL_INVOICE", "SPREADSHEET", "RECEIVABLES"]
    )

    def __post_init__(self) -> None:
        if self.overlap_owner not in ("spreadsheet", "manual_invoice"):
            raise ConfigError("of_derived.overlap_owner must be spreadsheet or manual_invoice")
        if self.overlap_action not in ("count_once", "block"):
            raise ConfigError("of_derived.overlap_action must be count_once or block")


@dataclass
class SourceSlot:
    """One configured input slot."""

    name: str
    source_type: str
    generation: str = "Official"
    path: str | None = None
    required: bool = True
    sheet: str | None = None
    read_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_type not in SOURCE_TYPES:
            raise ConfigError(
                f"source {self.name}: source_type must be one of {SOURCE_TYPES}"
            )
        if self.generation not in GENERATIONS:
            raise ConfigError(f"source {self.name}: generation must be one of {GENERATIONS}")


@dataclass
class StorageConfig:
    root: str = "data"
    raw_root: str = "data/raw"
    compression: str = "zstd"
    row_group_size: int = 128_000

    @property
    def root_path(self) -> Path:
        return Path(self.root)


@dataclass
class ReportingConfig:
    output_dir: str = "reports"
    write_excel: bool = True
    write_csv: bool = True
    top_rows: int = 200


@dataclass
class ReconConfig:
    """The whole configuration for nominal 17029."""

    nominal: str = "17029"
    nominal_name: str = ""
    base_currency: str = "AED"
    #: Section 5: the local business date the actual offset date is derived in.
    timezone: str = "Asia/Dubai"
    #: Section 11.1 open: rounding mode, stamped on every run.
    rounding_mode: str = DEFAULT_ROUNDING
    rule_version: str = "v1"
    subnominals: list[Subnominal] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)
    ccd: CcdPolicy = field(default_factory=CcdPolicy)
    of_derived: OfDerived = field(default_factory=OfDerived)
    release: ReleasePolicy = field(default_factory=ReleasePolicy)
    sources: list[SourceSlot] = field(default_factory=list)
    storage: StorageConfig = field(default_factory=StorageConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    #: Section 3: Receivables stays off until scope and allocation are validated.
    receivables_enabled: bool = False
    #: Section 16: severity is configurable, with the register's safe defaults.
    severity_overrides: dict[str, str] = field(default_factory=dict)
    config_path: str | None = None

    # -- lookups ---------------------------------------------------------
    @property
    def subnominal_index(self) -> dict[str, Subnominal]:
        return {s.code: s for s in self.subnominals}

    def subnominal(self, code: str) -> Subnominal:
        try:
            return self.subnominal_index[code]
        except KeyError as exc:
            raise ConfigError(f"no subnominal {code!r} in the approved mapping") from exc

    @property
    def exception_subnominals(self) -> list[Subnominal]:
        return [s for s in self.subnominals if s.is_exception]

    @property
    def processable_subnominals(self) -> list[Subnominal]:
        return [s for s in self.subnominals if s.processable]

    @property
    def alias_map(self) -> dict[str, str]:
        """Every accepted spelling of a subnominal, mapped to its code.

        Section 18: OF ``M692`` and support ``17029-692`` resolve to the same
        subnominal only through this explicit mapping.
        """
        mapping: dict[str, str] = {}
        for sub in self.subnominals:
            for alias in sub.aliases:
                key = alias.strip().upper()
                if key in mapping and mapping[key] != sub.code:
                    raise ConfigError(
                        f"alias {alias!r} maps to both {mapping[key]} and {sub.code}"
                    )
                mapping[key] = sub.code
        return mapping

    @property
    def account_map(self) -> dict[str, str]:
        """Exact source account code to subnominal; never a substring match."""
        mapping: dict[str, str] = {}
        for sub in self.subnominals:
            for account in sub.account_codes:
                key = str(account).strip().upper()
                if key in mapping and mapping[key] != sub.code:
                    raise ConfigError(
                        f"account {account!r} maps to both {mapping[key]} and {sub.code}"
                    )
                mapping[key] = sub.code
        return mapping

    def resolve_subnominal(self, raw: Any) -> str | None:
        """Map a raw subnominal spelling to an approved code, or ``None``."""
        if raw is None:
            return None
        return self.alias_map.get(str(raw).strip().upper())

    def resolve_account(self, raw: Any) -> str | None:
        """Map an exact source account code to an approved subnominal."""
        if raw is None:
            return None
        return self.account_map.get(str(raw).strip().upper())

    def source(self, name: str) -> SourceSlot:
        for slot in self.sources:
            if slot.name == name:
                return slot
        raise ConfigError(f"no source slot named {name!r}")

    def sources_of(self, source_type: str, generation: str | None = None) -> list[SourceSlot]:
        return [
            s
            for s in self.sources
            if s.source_type == source_type and (generation is None or s.generation == generation)
        ]

    # -- integrity -------------------------------------------------------
    def validate(self) -> list[str]:
        problems: list[str] = []
        if not self.nominal:
            problems.append("nominal must be set")
        if self.rounding_mode not in ROUNDING_MODES:
            problems.append(
                f"rounding_mode must be one of {sorted(ROUNDING_MODES)}, got {self.rounding_mode!r}"
            )
        if not self.subnominals:
            problems.append("at least one subnominal must be configured")

        codes = [s.code for s in self.subnominals]
        duplicates = {c for c in codes if codes.count(c) > 1}
        if duplicates:
            problems.append(f"duplicate subnominal codes: {sorted(duplicates)}")
        try:
            self.alias_map
        except ConfigError as exc:
            problems.append(str(exc))
        try:
            self.account_map
        except ConfigError as exc:
            problems.append(str(exc))

        for code, severity in self.severity_overrides.items():
            if code not in REGISTER:
                problems.append(f"severity override for unknown reason code {code!r}")
            elif severity not in SEVERITIES:
                problems.append(f"severity for {code} must be one of {SEVERITIES}")

        for required in ("OF",):
            if not self.sources_of(required, "Official"):
                problems.append(f"an Official {required} source slot is required")

        try:
            if self.thresholds.auto_offset_aed_scaled < 0:
                problems.append("thresholds.auto_offset_aed must not be negative")
            if self.thresholds.manual_limit_aed_scaled < 0:
                problems.append("thresholds.manual_limit_aed must not be negative")
        except ConfigError as exc:
            problems.append(str(exc))

        if self.thresholds.auto_offset_enabled and self.thresholds.manual_limit_version == "unset":
            problems.append(
                "auto_offset_enabled requires an approved threshold version; "
                "section 22 keeps automatic clearing disabled until it is signed off"
            )
        return problems

    def require_valid(self) -> None:
        problems = self.validate()
        if problems:
            raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(problems))

    # -- provenance -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("config_path", None)
        return payload

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @property
    def policy_version(self) -> str:
        payload = json.dumps(
            {
                "thresholds": asdict(self.thresholds),
                "ccd": asdict(self.ccd),
                "release": asdict(self.release),
                "rounding": self.rounding_mode,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def open_decisions(self) -> list[dict[str, str]]:
        """What is still running on a safe default rather than a Finance decision."""
        items = []
        if not self.thresholds.auto_offset_enabled:
            items.append(
                {
                    "decision": "AED 0.01 offset level and rounding stage",
                    "spec": "11.1 / 22",
                    "state": "Automatic clearing is DISABLED; groups are proposed only.",
                }
            )
        if self.thresholds.manual_limit_version == "unset":
            items.append(
                {
                    "decision": "Manual offset limit and administration",
                    "spec": "5 / 22",
                    "state": "Manual limit is 0.00 with no approved version, so manual "
                    "clearing beyond an exact net of zero is refused.",
                }
            )
        if not self.ccd.cross_month_enabled:
            items.append(
                {
                    "decision": "Multi-month partial CCD matching",
                    "spec": "4.4 / 22",
                    "state": "Cross-month combination is DISABLED; partials stay open.",
                }
            )
        if not self.receivables_enabled:
            items.append(
                {
                    "decision": "Receivables scope, signs and allocation",
                    "spec": "3 / 22",
                    "state": "Receivables is parsed and stored but contributes nothing.",
                }
            )
        if not self.release.corrections_enabled:
            items.append(
                {
                    "decision": "Correction and reopen authority",
                    "spec": "22",
                    "state": "Reversal and released-month correction are DISABLED.",
                }
            )
        items.append(
            {
                "decision": "Manual Invoice and Spreadsheet overlap",
                "spec": "3",
                "state": f"Overlapping OF rows are owned by {self.of_derived.overlap_owner} "
                f"and the amount is counted once ({self.of_derived.overlap_action}); "
                "which branch should own them is not documented.",
            }
        )
        if self.of_derived.spreadsheet_document_from_rc:
            items.append(
                {
                    "decision": "Reconciliation Code as a document identifier",
                    "spec": "3",
                    "state": "The Spreadsheet branch records RC as a candidate document "
                    "with its origin; whether RC is a usable ticket is unvalidated.",
                }
            )
        items.append(
            {
                "decision": "Unresolved ticket detail at release",
                "spec": "11.2",
                "state": f"Treated as {self.release.unresolved_documents.upper()}.",
            }
        )
        return items


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _build(cls, data: Any):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f"expected a mapping for {cls.__name__}, got {type(data).__name__}")
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{cls.__name__}: unknown key(s) {sorted(unknown)}")
    return cls(**data)


def from_dict(raw: dict[str, Any], *, config_path: str | None = None) -> ReconConfig:
    raw = dict(raw)
    unknown = set(raw) - set(ReconConfig.__dataclass_fields__)
    if unknown:
        raise ConfigError(f"unknown top level key(s) {sorted(unknown)}")

    cfg = ReconConfig(
        nominal=str(raw.get("nominal", "17029")),
        nominal_name=raw.get("nominal_name", "") or "",
        base_currency=raw.get("base_currency", "AED"),
        timezone=raw.get("timezone", "Asia/Dubai"),
        rounding_mode=raw.get("rounding_mode", DEFAULT_ROUNDING),
        rule_version=str(raw.get("rule_version", "v1")),
        subnominals=[_build(Subnominal, s) for s in raw.get("subnominals") or []],
        thresholds=_build(Thresholds, raw.get("thresholds")),
        ccd=_build(CcdPolicy, raw.get("ccd")),
        of_derived=_build(OfDerived, raw.get("of_derived")),
        release=_build(ReleasePolicy, raw.get("release")),
        sources=[_build(SourceSlot, s) for s in raw.get("sources") or []],
        storage=_build(StorageConfig, raw.get("storage")),
        reporting=_build(ReportingConfig, raw.get("reporting")),
        receivables_enabled=bool(raw.get("receivables_enabled", False)),
        severity_overrides=dict(raw.get("severity_overrides") or {}),
        config_path=config_path,
    )
    cfg.require_valid()
    return cfg


def load_config(path: str | Path | None = None) -> ReconConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level of the configuration must be a mapping")
    return from_dict(raw, config_path=str(path))
