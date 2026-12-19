"""Project 17029 reconciliation module.

A Python reconciliation engine for nominal 17029, at **subnominal level** (the
exact monthly tie of generated signed AED detail to net OF ``Accounted
Value``) and at **document level** (offsetting within the Exception Pool), with
every backend table stored as Parquet.

The specification is the authority for every rule here; each module names the
sections it implements, and every value the specification leaves open runs on
its declared safe default until Finance decides otherwise.  Read
``ReconConfig.open_decisions()`` for what is currently running on one.
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "load_config",
    "ReconConfig",
    "Engine",
    "ParquetStore",
]


def __getattr__(name: str):
    # Imported lazily so that `import nominal_recon` stays cheap and a missing
    # optional dependency surfaces at the point of use, not at import.
    if name in ("load_config", "ReconConfig"):
        from . import config

        return getattr(config, name)
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name == "ParquetStore":
        from .storage import ParquetStore

        return ParquetStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
