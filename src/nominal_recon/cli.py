"""Command line interface for the nominal 17029 reconciliation module.

Every command reports what it refused as well as what it did, and exits
non-zero when a financial control failed, so a scheduled run cannot report
success by saying nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from typing import Any, Sequence

import pandas as pd

from . import __version__
from .config import ConfigError, load_config
from .engine import Engine
from .intake import IntakeError
from .offsets import OffsetError
from .reasons import describe_register
from .release import ReleaseError
from .report import Reporter
from .schema import ALL_TABLES, describe
from .tagging import TagError

EXIT_OK = 0
EXIT_CONTROL_FAILED = 1
EXIT_USAGE = 2

EXAMPLES = """\
a month, start to finish:

  recon17029 -c nominal_17029.yaml config
      check the configuration loads, and see which decisions are still open

  recon17029 -c nominal_17029.yaml register of_aug.txt --type OF \\
      --coverage-start 2026-08-01
      register each input: OF, SLP3209, CCD4009, IT_EXCHANGE, FX_RATE,
      OPENING, CLOSING, RECEIVABLES

  recon17029 -c nominal_17029.yaml admit-opening M692 --authorised
      admit the signed-off opening baseline, once, before the cutover month

  recon17029 -c nominal_17029.yaml run M692 2026-08 --report
      compute the month and write the reports, without releasing

  recon17029 -c nominal_17029.yaml --actor you run M692 2026-08 \\
      --release --authorised
      release it, once the month ties to the cent

  recon17029 -c nominal_17029.yaml position M692 2026-08
      the running balance against the independent closing control

exit codes:
  0  the control passed
  1  a control failed, or the run was blocked; nothing was published
  2  the command line or the configuration could not be used

the configuration is yours to supply: subnominals, account codes and
thresholds are site specific. Start from config/nominal_17029.yaml.
"""


def _print_findings(findings: Sequence[Any], indent: str = "  ") -> None:
    for finding in findings:
        print(f"{indent}{finding.severity:5s} {finding.code}: {finding.message}")
        if finding.next_action:
            print(f"{indent}      next: {finding.next_action}")


def _print_frame(frame: pd.DataFrame, limit: int = 50) -> None:
    if frame is None or frame.empty:
        print("  (no rows)")
        return
    print(frame.head(limit).to_string(index=False))
    if len(frame) > limit:
        print(f"  ... {len(frame) - limit} more row(s)")


def _date(value: str | None) -> date | None:
    return None if value is None else datetime.strptime(value, "%Y-%m-%d").date()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recon17029",
        description="Project 17029 reconciliation: subnominal and document level.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-c", "--config", default=None, help="configuration file")
    parser.add_argument("--actor", default="cli", help="who is running this command")
    # Not required: running the tool with no arguments at all is how someone
    # finds out what it does - above all a double-clicked executable, which
    # gets no chance to type one - so that prints the help instead of a bare
    # "the following arguments are required: command".
    sub = parser.add_subparsers(dest="command", required=False)

    show = sub.add_parser("config", help="load a configuration and report its state")
    show.add_argument("--json", action="store_true")

    sub.add_parser("tables", help="list the Parquet tables and their partitions")
    sub.add_parser("columns", help="describe every column of every table")
    sub.add_parser("reasons", help="list the reason code register")
    sub.add_parser("status", help="report module state and release watermarks")

    register = sub.add_parser("register", help="register one input file")
    register.add_argument("path")
    register.add_argument("--type", required=True, dest="source_type")
    register.add_argument("--generation", default="Official", choices=["Official", "Interim"])
    register.add_argument("--coverage-start", default=None)
    register.add_argument("--coverage-end", default=None)
    register.add_argument("--rows", type=int, default=None, dest="declared_rows")
    register.add_argument("--subnominal", default=None)
    register.add_argument("--sheet", default=None)
    register.add_argument(
        "--on-conflict", default="hold", choices=["hold", "supersede", "additional_batch"]
    )

    sub.add_parser("manifest", help="list every registered file version")
    sub.add_parser("rejects", help="list rejected source rows with their reasons")

    run = sub.add_parser("run", help="compute a draft for a subnominal and period")
    run.add_argument("subnominal")
    run.add_argument("period", help="YYYY-MM")
    run.add_argument("--release", action="store_true")
    run.add_argument("--authorised", action="store_true")
    run.add_argument("--note", default=None)
    run.add_argument("--report", action="store_true", help="write the report set")
    run.add_argument("--output", default=None)

    seq = sub.add_parser("sequence", help="queue several periods in order")
    seq.add_argument("subnominal")
    seq.add_argument("periods", nargs="+")
    seq.add_argument("--release", action="store_true")
    seq.add_argument("--authorised", action="store_true")

    opening = sub.add_parser(
        "admit-opening", help="admit the signed-off opening baseline to the pool"
    )
    opening.add_argument("subnominal")
    opening.add_argument(
        "--authorised",
        action="store_true",
        help="confirm release authority; admitting the baseline is a financial write",
    )

    position = sub.add_parser("position", help="report the running balance")
    position.add_argument("subnominal")
    position.add_argument("period")

    pool = sub.add_parser("pool", help="list the open Exception Pool")
    pool.add_argument("subnominal")

    propose = sub.add_parser("propose", help="derive offset proposals")
    propose.add_argument("subnominal")

    impact = sub.add_parser("impact", help="report daily Exchange Impact")
    impact.add_argument("subnominal")

    tag = sub.add_parser("tag", help="run a next-month lookup")
    tag.add_argument("lookup_month")
    tag.add_argument("--subnominal", action="append", default=None)

    return parser


def _own_console() -> bool:
    """True where this process opened the console it is printing to.

    A frozen executable started from Explorer gets a console of its own, which
    closes the moment the process exits - so the help it just printed is never
    read.  Started from a shell the console belongs to the shell, and pausing
    would hang anything scripted, so the two cases are told apart rather than
    guessed at: on Windows the console's process list holds exactly this
    process when it was double-clicked.
    """
    if not getattr(sys, "frozen", False) or sys.platform != "win32":
        return False
    try:
        import ctypes

        buffer = (ctypes.c_uint * 8)()
        count = ctypes.windll.kernel32.GetConsoleProcessList(buffer, 8)
    except Exception:  # pragma: no cover - not Windows, or no console at all
        return False
    return count == 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        if _own_console():  # pragma: no cover - Explorer only
            print()
            try:
                input("Press Enter to close this window. ")
            except (EOFError, KeyboardInterrupt):
                pass
        return EXIT_USAGE

    # -- commands that need no store -----------------------------------
    if args.command == "tables":
        for table in ALL_TABLES.values():
            keys = "/".join(table.partition_by) or "-"
            print(f"{table.name:30s} {len(table.columns):3d} cols  by {keys:28s} s{table.spec_ref}")
        return EXIT_OK

    if args.command == "columns":
        _print_frame(describe(), limit=10_000)
        return EXIT_OK

    if args.command == "reasons":
        for row in describe_register():
            mark = "" if row["spec_proposed"] else "  (extension)"
            print(
                f"{row['reason_code']:24s} {row['default_severity']:5s} "
                f"{row['description']}{mark}"
            )
        return EXIT_OK

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration is not usable: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.command == "config":
        problems = cfg.validate()
        if args.json:
            print(json.dumps(
                {
                    "nominal": cfg.nominal,
                    "policy_version": cfg.policy_version,
                    "fingerprint": cfg.fingerprint,
                    "problems": problems,
                    "open_decisions": cfg.open_decisions(),
                },
                indent=2,
            ))
        else:
            print(f"nominal {cfg.nominal} | rule {cfg.policy_version}")
            for s in cfg.subnominals:
                state = "active" if s.active else "inactive"
                print(f"  {s.code}: {s.type}, {state}, profile {s.rule_profile}")
            print(f"  release tolerance: {cfg.release.release_tolerance_aed_scaled} "
                  "(fixed; not configurable)")
            for decision in cfg.open_decisions():
                print(f"  open [{decision['spec']}] {decision['decision']}")
                print(f"        {decision['state']}")
            for problem in problems:
                print(f"  PROBLEM: {problem}", file=sys.stderr)
        return EXIT_CONTROL_FAILED if problems else EXIT_OK

    engine = Engine(cfg, actor=args.actor)

    try:
        return _dispatch(args, engine)
    except (IntakeError, ReleaseError, OffsetError, TagError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_CONTROL_FAILED


def _dispatch(args: argparse.Namespace, engine: Engine) -> int:
    if args.command == "status":
        state = engine.status()
        print(f"nominal {state['nominal']} | rule {state['policy_version']}")
        for s in state["subnominals"]:
            print(f"  {s['code']}: {s['type']}, "
                  f"{'active' if s['active'] else 'inactive'}, "
                  f"released through {s['watermark'] or 'nothing'}")
        print("\ntables:")
        _print_frame(pd.DataFrame(state["tables"]))
        return EXIT_OK

    if args.command == "register":
        registration = engine.intake.register(
            args.path,
            source_type=args.source_type,
            generation=args.generation,
            declared_coverage_start=_date(args.coverage_start),
            declared_coverage_end=_date(args.coverage_end),
            declared_row_count=args.declared_rows,
            target_subnominal=args.subnominal,
            sheet=args.sheet,
            on_conflict=args.on_conflict,
        )
        for key, value in registration.summary().items():
            print(f"  {key}: {value}")
        _print_findings(registration.findings)
        return EXIT_CONTROL_FAILED if registration.state == "Rejected" else EXIT_OK

    if args.command == "manifest":
        _print_frame(Reporter(engine.store, engine.cfg).manifest())
        return EXIT_OK

    if args.command == "rejects":
        _print_frame(Reporter(engine.store, engine.cfg).rejects())
        return EXIT_OK

    if args.command == "run":
        cycle = engine.run_cycle(
            args.subnominal,
            args.period,
            release=args.release,
            authorised=args.authorised,
            note=args.note,
        )
        reporter = Reporter(engine.store, engine.cfg)
        reports = reporter.for_cycle(cycle)
        print("tie-out:")
        _print_frame(reports["tie_out"].T.reset_index().rename(
            columns={"index": "measure", 0: "value"}
        ))
        print("\ncontributions:")
        _print_frame(reports["contributions"])
        if cycle.findings:
            print("\nfindings:")
            _print_findings(cycle.findings)
        if cycle.release is not None:
            print("\nreleased:", cycle.release.release_id,
                  "(repeat)" if cycle.release.repeated else "")
        elif cycle.stopped_at:
            print(f"\nstopped at stage: {cycle.stopped_at}")
        if args.report:
            reporter.write(reports, output_dir=args.output)
            print("\nwritten:")
            for path in reports.paths:
                print(f"  {path}")
        blocked = bool(cycle.blocking_findings) or (
            cycle.generation is not None and not cycle.generation.releasable
        )
        return EXIT_CONTROL_FAILED if blocked else EXIT_OK

    if args.command == "sequence":
        results = engine.run_sequence(
            args.subnominal, args.periods,
            release=args.release, authorised=args.authorised,
        )
        failed = False
        for cycle in results:
            tie = cycle.generation.tie_out if cycle.generation else None
            print(f"{cycle.period}: "
                  f"{'released ' + cycle.release.release_id if cycle.release else cycle.stopped_at}")
            if tie is not None:
                print(f"   variance {tie.variance_scaled / 100:.2f} AED | tied {tie.tied}")
            if cycle.blocking_findings:
                failed = True
                _print_findings(cycle.blocking_findings, indent="   ")
        if len(results) < len(args.periods):
            print(f"\nstopped after {len(results)} of {len(args.periods)} period(s); "
                  "a failed period stops the ones behind it for this subnominal only")
            failed = True
        return EXIT_CONTROL_FAILED if failed else EXIT_OK

    if args.command == "admit-opening":
        try:
            admitted = engine.releases.admit_opening(
                args.subnominal, actor=args.actor, authorised=args.authorised
            )
        except ReleaseError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_CONTROL_FAILED
        if admitted:
            print(f"admitted {admitted} opening item(s) for {args.subnominal}")
        else:
            print(
                f"nothing to admit for {args.subnominal}: the baseline is already in "
                "the pool, or no opening items were imported"
            )
        return EXIT_OK

    if args.command == "position":
        position = engine.position(args.subnominal, args.period)
        reporter = Reporter(engine.store, engine.cfg)
        _print_frame(reporter.position(position).T.reset_index().rename(
            columns={"index": "measure", 0: "value"}
        ))
        if position.findings:
            print("\nfindings:")
            _print_findings(position.findings)
        return EXIT_CONTROL_FAILED if position.findings else EXIT_OK

    if args.command == "pool":
        _print_frame(Reporter(engine.store, engine.cfg).open_pool(args.subnominal))
        return EXIT_OK

    if args.command == "propose":
        proposals = engine.offsets.propose(args.subnominal)
        engine.offsets.record(proposals)
        for proposal in proposals:
            print(f"  {proposal.proposal_id} {proposal.route}")
            for key, value in proposal.summary().items():
                if key != "proposal_id":
                    print(f"      {key}: {value}")
            _print_findings(proposal.findings, indent="      ")
        if not proposals:
            print("  (no candidate groups)")
        return EXIT_OK

    if args.command == "impact":
        _print_frame(Reporter(engine.store, engine.cfg).exchange_impact(args.subnominal))
        return EXIT_OK

    if args.command == "tag":
        result = engine.tag(args.lookup_month, subnominals=args.subnominal)
        for key, value in result.summary().items():
            print(f"  {key}: {value}")
        _print_findings(result.findings)
        return EXIT_CONTROL_FAILED if result.status == "Failed" else EXIT_OK

    return EXIT_USAGE  # pragma: no cover - argparse enforces the command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
