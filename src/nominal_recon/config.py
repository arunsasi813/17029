"""Configuration model for the nominal 17029 reconciliation.

The engine is driven entirely by a YAML file so that a new feed, a new
subnominal or a changed tolerance never needs a code change.  See
``config/nominal_17029.yaml`` for the shipped configuration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Side = Literal["gl", "source"]
Cardinality = Literal["one_to_one", "one_to_many", "many_to_many"]

DEFAULT_CONFIG_PATH = Path("config/nominal_17029.yaml")


class ConfigError(ValueError):
    """Raised when the configuration cannot be used."""


# --------------------------------------------------------------------------


@dataclass
class Tolerances:
    """Money and timing tolerances.

    ``amount_abs`` is applied per document match, ``subnominal_abs`` to a
    whole subnominal balance.  ``amount_pct`` (0-1) widens the document
    tolerance for large values; the effective tolerance is the greater of the
    two.
    """

    amount_abs: float = 0.01
    amount_pct: float = 0.0
    subnominal_abs: float = 1.00
    date_window_days: int = 5

    def document_tolerance(self, magnitude: float) -> float:
        return max(self.amount_abs, abs(magnitude) * self.amount_pct)


@dataclass
class StorageConfig:
    """Where the Parquet backend lives and how it is written."""

    root: str = "data"
    compression: str = "zstd"
    row_group_size: int = 128_000
    retain_runs: int | None = None

    @property
    def root_path(self) -> Path:
        return Path(self.root)


@dataclass
class SourceConfig:
    """One input feed.

    ``column_map`` maps canonical column -> source column name.  Anything the
    source does not carry is left null, except for required canonical columns,
    which must either be mapped or supplied through ``constants`` /
    ``derive``.
    """

    name: str
    side: Side
    format: str = "csv"
    path: str | None = None
    system: str | None = None
    column_map: dict[str, str] = field(default_factory=dict)
    constants: dict[str, Any] = field(default_factory=dict)
    read_options: dict[str, Any] = field(default_factory=dict)
    sign: Literal["as_is", "invert"] = "as_is"
    amount_from_debit_credit: dict[str, str] | None = None
    filters: dict[str, Any] = field(default_factory=dict)
    subnominal_from: str | None = None
    subnominal_regex: str | None = None
    reference_fallbacks: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.side not in ("gl", "source"):
            raise ConfigError(f"source {self.name!r}: side must be 'gl' or 'source'")
        if self.format not in ("csv", "parquet", "excel", "tsv"):
            raise ConfigError(f"source {self.name!r}: unsupported format {self.format!r}")


@dataclass
class SubnominalConfig:
    """Reference data for one subnominal."""

    code: str
    name: str = ""
    owner: str = ""
    tolerance: float | None = None
    active: bool = True
    expect_zero: bool = False


@dataclass
class MatchStage:
    """One pass of the document matching engine.

    Stages run in order.  Each stage only looks at entries still unmatched.
    """

    name: str
    keys: list[str]
    cardinality: Cardinality = "one_to_one"
    amount_tolerance: float | None = None
    date_window_days: int | None = None
    require_same_period: bool = False
    allow_any_amount: bool = False
    enabled: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.cardinality not in ("one_to_one", "one_to_many", "many_to_many"):
            raise ConfigError(f"stage {self.name!r}: bad cardinality {self.cardinality!r}")
        if not self.keys:
            raise ConfigError(f"stage {self.name!r}: at least one key is required")
        if self.allow_any_amount and self.amount_tolerance is not None:
            raise ConfigError(
                f"stage {self.name!r}: allow_any_amount and amount_tolerance are mutually "
                "exclusive"
            )
        if self.allow_any_amount and "amount_minor" in self.keys:
            raise ConfigError(
                f"stage {self.name!r}: allow_any_amount cannot be combined with an "
                "amount_minor key"
            )


@dataclass
class MatchingConfig:
    stages: list[MatchStage] = field(default_factory=list)
    reference_strip_chars: str = " -/.,:;#*"
    reference_strip_leading_zeros: bool = True
    reference_uppercase: bool = True
    reference_min_length: int = 3

    @property
    def active_stages(self) -> list[MatchStage]:
        return [s for s in self.stages if s.enabled]


@dataclass
class AgingConfig:
    buckets: list[int] = field(default_factory=lambda: [30, 60, 90, 180])
    high_severity_days: int = 90
    high_severity_amount: float = 10_000.0


@dataclass
class ReportingConfig:
    output_dir: str = "reports"
    write_excel: bool = True
    write_csv: bool = True
    top_breaks: int = 100


@dataclass
class ReconConfig:
    """The whole configuration for one nominal."""

    nominal: str
    nominal_name: str = ""
    base_currency: str = "GBP"
    gl_label: str = "General Ledger"
    source_label: str = "Sub-ledger"
    tolerances: Tolerances = field(default_factory=Tolerances)
    storage: StorageConfig = field(default_factory=StorageConfig)
    sources: list[SourceConfig] = field(default_factory=list)
    subnominals: list[SubnominalConfig] = field(default_factory=list)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    aging: AgingConfig = field(default_factory=AgingConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    config_path: str | None = None

    # -- lookups ---------------------------------------------------------
    def source(self, name: str) -> SourceConfig:
        for s in self.sources:
            if s.name == name:
                return s
        raise ConfigError(f"no source named {name!r}")

    def sources_for(self, side: Side) -> list[SourceConfig]:
        return [s for s in self.sources if s.side == side]

    @property
    def subnominal_index(self) -> dict[str, SubnominalConfig]:
        return {s.code: s for s in self.subnominals}

    def subnominal_tolerance(self, code: str) -> float:
        sub = self.subnominal_index.get(code)
        if sub is not None and sub.tolerance is not None:
            return float(sub.tolerance)
        return float(self.tolerances.subnominal_abs)

    def label(self, side: Side) -> str:
        return self.gl_label if side == "gl" else self.source_label

    # -- integrity -------------------------------------------------------
    def validate(self) -> list[str]:
        """Return a list of problems; empty means the config is usable."""
        problems: list[str] = []
        if not self.nominal:
            problems.append("nominal must be set")
        if not self.sources_for("gl"):
            problems.append("at least one source with side 'gl' is required")
        if not self.sources_for("source"):
            problems.append("at least one source with side 'source' is required")
        if not self.matching.active_stages:
            problems.append("at least one enabled matching stage is required")
        names = [s.name for s in self.sources]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            problems.append(f"duplicate source names: {sorted(dupes)}")
        codes = [s.code for s in self.subnominals]
        dupes = {c for c in codes if codes.count(c) > 1}
        if dupes:
            problems.append(f"duplicate subnominal codes: {sorted(dupes)}")
        allowed_keys = {
            "subnominal",
            "match_ref",
            "amount_minor",
            "abs_amount_minor",
            "document_number",
            "period",
            "fiscal_year",
            "currency",
            "counterparty",
            "company_code",
            "document_type",
            "posting_date",
        }
        for stage in self.matching.stages:
            bad = set(stage.keys) - allowed_keys
            if bad:
                problems.append(f"stage {stage.name!r}: unsupported keys {sorted(bad)}")
        return problems

    def require_valid(self) -> None:
        problems = self.validate()
        if problems:
            raise ConfigError(
                "invalid configuration:\n  - " + "\n  - ".join(problems)
            )

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("config_path", None)
        return d

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _build(cls, data: Any):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f"expected a mapping for {cls.__name__}, got {type(data).__name__}")
    known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{cls.__name__}: unknown key(s) {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> ReconConfig:
    """Load and validate a configuration file."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level of the configuration must be a mapping")
    return from_dict(raw, config_path=str(path))


def from_dict(raw: dict[str, Any], *, config_path: str | None = None) -> ReconConfig:
    """Build a :class:`ReconConfig` from a plain mapping."""
    raw = dict(raw)
    known_top = set(ReconConfig.__dataclass_fields__)
    unknown = set(raw) - known_top
    if unknown:
        raise ConfigError(f"unknown top level key(s) {sorted(unknown)}")

    cfg = ReconConfig(
        nominal=str(raw.get("nominal", "")),
        nominal_name=raw.get("nominal_name", "") or "",
        base_currency=raw.get("base_currency", "GBP"),
        gl_label=raw.get("gl_label", "General Ledger"),
        source_label=raw.get("source_label", "Sub-ledger"),
        tolerances=_build(Tolerances, raw.get("tolerances")),
        storage=_build(StorageConfig, raw.get("storage")),
        sources=[_build(SourceConfig, s) for s in raw.get("sources") or []],
        subnominals=[_build(SubnominalConfig, s) for s in raw.get("subnominals") or []],
        aging=_build(AgingConfig, raw.get("aging")),
        reporting=_build(ReportingConfig, raw.get("reporting")),
        config_path=config_path,
    )

    matching_raw = dict(raw.get("matching") or {})
    stages_raw = matching_raw.pop("stages", None) or []
    matching = _build(MatchingConfig, matching_raw)
    matching.stages = [_build(MatchStage, s) for s in stages_raw]
    cfg.matching = matching

    cfg.require_valid()
    return cfg


def default_matching_stages() -> list[MatchStage]:
    """The out-of-the-box matching ladder, strictest first."""
    return [
        MatchStage(
            name="exact_ref_amount",
            keys=["subnominal", "match_ref", "amount_minor"],
            cardinality="one_to_one",
            amount_tolerance=0.0,
            description="Same subnominal, same reference, identical amount.",
        ),
        MatchStage(
            name="ref_amount_tolerance",
            keys=["subnominal", "match_ref"],
            cardinality="one_to_one",
            description="Same reference, amount within tolerance.",
        ),
        MatchStage(
            name="document_amount",
            keys=["subnominal", "document_number", "amount_minor"],
            cardinality="one_to_one",
            description="Same document number and amount where references differ.",
        ),
        MatchStage(
            name="ref_group_net",
            keys=["subnominal", "match_ref"],
            cardinality="many_to_many",
            description="Many-to-many net off against a shared reference.",
        ),
        MatchStage(
            name="amount_date_window",
            keys=["subnominal", "amount_minor"],
            cardinality="one_to_one",
            date_window_days=5,
            description="No usable reference: equal amount inside the date window.",
        ),
    ]
