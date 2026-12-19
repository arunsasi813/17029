"""Reconciliation engine for nominal 17029.

Reconciles a general ledger nominal against its source/sub-ledger feed at two
levels - subnominal (balance) and document (line item) - and stores every
backend dataset as Parquet.

Typical use::

    from nominal_recon import load_config, ParquetStore, ingest_all, run_reconciliation

    cfg = load_config("config/nominal_17029.yaml")
    store = ParquetStore.from_config(cfg.storage)
    ingest_all(store, cfg)
    result = run_reconciliation(store, cfg, period_from="2026-01", period_to="2026-03")
    print(result.summary())
    print(result.subnominal_view())
"""

from __future__ import annotations

from .breaks import BREAK_TYPES, document_breaks, subnominal_breaks
from .config import (
    ConfigError,
    MatchStage,
    MatchingConfig,
    ReconConfig,
    SourceConfig,
    SubnominalConfig,
    Tolerances,
    default_matching_stages,
    from_dict,
    load_config,
)
from .ingest import IngestError, IngestResult, ingest_all, ingest_frame, ingest_source
from .matching import MatchOutcome, match_documents
from .normalize import normalize_reference, normalize_source, to_minor
from .reconcile import (
    ENGINE_VERSION,
    ReconResult,
    ReconciliationError,
    compare_runs,
    load_result,
    run_reconciliation,
)
from .storage import ParquetStore, StorageError
from .subnominal import nominal_total, period_totals, reconcile_subnominal

__version__ = ENGINE_VERSION

__all__ = [
    "BREAK_TYPES",
    "ConfigError",
    "ENGINE_VERSION",
    "IngestError",
    "IngestResult",
    "MatchOutcome",
    "MatchStage",
    "MatchingConfig",
    "ParquetStore",
    "ReconConfig",
    "ReconResult",
    "ReconciliationError",
    "SourceConfig",
    "StorageError",
    "SubnominalConfig",
    "Tolerances",
    "compare_runs",
    "default_matching_stages",
    "document_breaks",
    "from_dict",
    "ingest_all",
    "ingest_frame",
    "ingest_source",
    "load_config",
    "load_result",
    "match_documents",
    "nominal_total",
    "normalize_reference",
    "normalize_source",
    "period_totals",
    "reconcile_subnominal",
    "run_reconciliation",
    "subnominal_breaks",
    "to_minor",
    "__version__",
]
