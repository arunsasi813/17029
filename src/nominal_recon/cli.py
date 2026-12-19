"""Command line entry point.

The operational commands are added with the engine (file intake, generation,
tie-out, offsets, release and reporting).  Until then this entry point does
the one useful thing it honestly can: report what the module currently holds,
so the installed console script never pretends to run a reconciliation it
cannot yet run.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import ConfigError, load_config
from .reasons import describe_register
from .schema import ALL_TABLES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="recon17029", description="Nominal 17029 reconciliation module"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("config", help="load a configuration and report its state")
    show.add_argument("path", nargs="?", default=None)

    sub.add_parser("tables", help="list the Parquet tables and their partitions")
    sub.add_parser("reasons", help="list the reason code register")

    args = parser.parse_args(argv)

    if args.command == "config":
        try:
            cfg = load_config(args.path)
        except ConfigError as exc:
            print(f"configuration is not usable: {exc}", file=sys.stderr)
            return 2
        problems = cfg.validate()
        print(f"nominal {cfg.nominal} | rule {cfg.policy_version}")
        for s in cfg.subnominals:
            state = "active" if s.active else "inactive"
            print(f"  {s.code}: {s.type}, {state}, profile {s.rule_profile}")
        for decision in cfg.open_decisions():
            print(f"  open [{decision['spec']}] {decision['decision']}: {decision['state']}")
        for problem in problems:
            print(f"  PROBLEM: {problem}", file=sys.stderr)
        return 1 if problems else 0

    if args.command == "tables":
        for table in ALL_TABLES.values():
            keys = "/".join(table.partition_by) or "-"
            print(f"{table.name:30s} {len(table.columns):3d} cols  by {keys:28s} s{table.spec_ref}")
        return 0

    if args.command == "reasons":
        for row in describe_register():
            mark = "" if row["spec_proposed"] else "  (extension)"
            print(f"{row['reason_code']:24s} {row['default_severity']:5s} "
                  f"{row['description']}{mark}")
        return 0

    return 2  # pragma: no cover - argparse enforces the command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
