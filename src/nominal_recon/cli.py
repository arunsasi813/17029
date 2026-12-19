"""Command line interface.

    recon17029 validate
    recon17029 sample                       # write demo extracts into inbox/
    recon17029 ingest
    recon17029 run --from 2026-01 --to 2026-03 --report
    recon17029 subnominal --breaks-only
    recon17029 breaks --type MISSING_IN_GL --top 20
    recon17029 status
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from . import report as report_mod
from . import schema as sch
from .config import ConfigError, ReconConfig, load_config
from .ingest import IngestError, ingest_all, results_frame
from .reconcile import ReconciliationError, load_result, run_reconciliation
from .storage import ParquetStore


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from exc


def _show(frame: pd.DataFrame, *, limit: int | None = None) -> None:
    if frame is None or frame.empty:
        print("(no rows)")
        return
    view = frame.head(limit) if limit else frame
    with pd.option_context(
        "display.max_columns", None, "display.width", 200, "display.max_colwidth", 36
    ):
        print(view.to_string(index=False))


def _load(args) -> tuple[ReconConfig, ParquetStore]:
    cfg = load_config(args.config)
    if getattr(args, "data_root", None):
        cfg.storage.root = args.data_root
    return cfg, ParquetStore.from_config(cfg.storage)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_validate(args) -> int:
    cfg, store = _load(args)
    print(f"Configuration : {cfg.config_path}")
    print(f"Nominal       : {cfg.nominal} {cfg.nominal_name}".rstrip())
    print(f"Base currency : {cfg.base_currency}")
    print(f"Parquet root  : {cfg.storage.root_path.resolve()}")
    print(f"Fingerprint   : {cfg.fingerprint}")
    print()
    print("Sources")
    for source in cfg.sources:
        print(
            f"  {source.name:<16} side={source.side:<7} format={source.format:<8} "
            f"path={source.path}"
        )
    print()
    print(f"Subnominals ({len(cfg.subnominals)})")
    for sub in cfg.subnominals:
        flags = []
        if not sub.active:
            flags.append("inactive")
        if sub.expect_zero:
            flags.append("expect-zero")
        if sub.tolerance is not None:
            flags.append(f"tolerance={sub.tolerance}")
        print(
            f"  {sub.code:<13}{sub.name:<34}{sub.owner:<22}"
            f"{' '.join(flags)}"
        )
    print()
    print("Matching ladder")
    for index, stage in enumerate(cfg.matching.active_stages, start=1):
        print(
            f"  {index}. {stage.name:<28}{stage.cardinality:<14}"
            f"keys={'+'.join(stage.keys)}"
        )
    print()
    print("Configuration is valid.")
    return 0


def cmd_schema(args) -> int:
    frame = sch.describe()
    if args.table:
        frame = frame[frame["table"] == args.table]
        if frame.empty:
            print(f"No such table {args.table!r}. Known: {', '.join(sch.ALL_TABLES)}")
            return 1
    _show(frame)
    return 0


def cmd_sample(args) -> int:
    from .sampledata import write_sample_inbox

    cfg, _ = _load(args)
    files = write_sample_inbox(Path(args.inbox), cfg, seed=args.seed)
    print(f"Wrote {len(files)} sample extract(s):")
    for path in files:
        print(f"  {path}")
    print("\nNext: recon17029 ingest && recon17029 run --report")
    return 0


def cmd_ingest(args) -> int:
    cfg, store = _load(args)
    results = ingest_all(
        store,
        cfg,
        sources=args.source or None,
        base_dir=Path(args.base_dir) if args.base_dir else None,
        mode=args.mode,
    )
    _show(results_frame(results))
    total = sum(r.rows_written for r in results)
    print(f"\n{total:,} canonical entries in {store.dataset_path(sch.ENTRIES)}")
    return 0


def cmd_run(args) -> int:
    cfg, store = _load(args)
    result = run_reconciliation(
        store,
        cfg,
        period_from=args.period_from,
        period_to=args.period_to,
        as_of=args.as_of,
        subnominals=args.subnominal or None,
        include_empty=args.include_empty,
        persist=not args.no_persist,
        notes=args.notes,
    )

    if args.json:
        print(json.dumps(result.summary(), indent=2, default=str))
    else:
        print(report_mod.render_summary(result, cfg))
        print()
        print(report_mod.render_subnominal(result, cfg, breaks_only=args.breaks_only))
        if not result.breaks.empty:
            print()
            print(report_mod.render_breaks(result.breaks, top=args.top))

    if args.report:
        files = report_mod.write_reports(result, cfg)
        print(f"\nReports written to {Path(cfg.reporting.output_dir) / result.run_id}")
        for path in files:
            print(f"  {path}")

    if not result.proof_ok:
        print("\nPROOF FAILED: the subnominal difference is not fully explained.", file=sys.stderr)
        return 3
    if args.fail_on_break and len(result.breaks):
        return 1
    return 0


def cmd_status(args) -> int:
    cfg, store = _load(args)
    print(f"Parquet root: {cfg.storage.root_path.resolve()}\n")
    info = store.table_info()
    info["size"] = info["bytes"].map(_human_bytes)
    _show(info[["table", "exists", "files", "rows", "size", "partition_by"]])
    runs = store.runs(limit=5)
    if not runs.empty:
        print("\nRecent runs")
        _show(
            runs[
                [
                    "run_id",
                    "as_of_date",
                    "period_from",
                    "period_to",
                    "difference",
                    "break_count",
                    "match_rate",
                ]
            ]
        )
    return 0


def _human_bytes(value: int) -> str:
    size = float(value or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GB"


def cmd_runs(args) -> int:
    _, store = _load(args)
    _show(store.runs(limit=args.limit))
    return 0


def cmd_subnominal(args) -> int:
    cfg, store = _load(args)
    result = load_result(store, args.run)
    print(report_mod.render_subnominal(result, cfg, breaks_only=args.breaks_only))
    return 0


def cmd_breaks(args) -> int:
    cfg, store = _load(args)
    result = load_result(store, args.run)
    frame = result.breaks
    if frame.empty:
        print("No breaks recorded for this run.")
        return 0
    if args.type:
        frame = frame[frame["break_type"].isin(args.type)]
    if args.subnominal:
        frame = frame[frame["subnominal"].isin(args.subnominal)]
    if args.period:
        frame = frame[frame["period"] == args.period]
    if args.severity:
        frame = frame[frame["severity"].isin(args.severity)]
    if args.min_amount is not None:
        frame = frame[frame["abs_break_amount"] >= args.min_amount]
    frame = frame.reset_index(drop=True)

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)
        print(f"{len(frame):,} break(s) written to {args.csv}")
        return 0

    print(report_mod.render_breaks(frame, top=args.top))
    return 0


def cmd_documents(args) -> int:
    _, store = _load(args)
    result = load_result(store, args.run)
    frame = result.documents
    if args.unmatched:
        frame = frame[frame["match_status"] == "UNMATCHED"]
    if args.subnominal:
        frame = frame[frame["subnominal"].isin(args.subnominal)]
    if args.side:
        frame = frame[frame["side"] == args.side]
    columns = [
        "side",
        "subnominal",
        "period",
        "document_number",
        "posting_date",
        "match_ref",
        "amount_base",
        "match_status",
        "match_stage",
        "amount_diff",
        "break_type",
    ]
    _show(frame[[c for c in columns if c in frame.columns]], limit=args.limit)
    return 0


def cmd_entries(args) -> int:
    cfg, store = _load(args)
    frame = store.read_entries(
        nominal=cfg.nominal,
        period_from=args.period_from,
        period_to=args.period_to,
        sides=[args.side] if args.side else None,
        subnominals=args.subnominal or None,
    )
    if args.summary:
        from .normalize import summarise_entries

        _show(summarise_entries(frame))
        return 0
    columns = [
        "side",
        "source_name",
        "subnominal",
        "period",
        "document_number",
        "posting_date",
        "match_ref",
        "amount_base",
        "currency",
    ]
    _show(frame[[c for c in columns if c in frame.columns]], limit=args.limit)
    print(f"\n{len(frame):,} entries")
    return 0


def cmd_report(args) -> int:
    cfg, store = _load(args)
    result = load_result(store, args.run)
    files = report_mod.write_reports(result, cfg, output_dir=args.output)
    for path in files:
        print(path)
    return 0


def cmd_prune(args) -> int:
    _, store = _load(args)
    dropped = store.prune_runs(args.keep)
    print(f"Pruned {len(dropped)} run(s): {', '.join(dropped) if dropped else 'none'}")
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recon17029",
        description="Subnominal and document level reconciliation for a GL nominal, "
        "backed entirely by Parquet.",
    )
    parser.add_argument(
        "-c", "--config", default="config/nominal_17029.yaml", help="configuration YAML"
    )
    parser.add_argument("--data-root", help="override storage.root from the configuration")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check the configuration and show what it declares")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("schema", help="print the Parquet data dictionary")
    p.add_argument("--table", help="limit to one table")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("sample", help="write demo extracts so the pipeline can be tried")
    p.add_argument("--inbox", default="inbox", help="directory to write into")
    p.add_argument("--seed", type=int, default=17029, help="random seed")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("ingest", help="load source feeds into the Parquet entry store")
    p.add_argument("--source", action="append", help="only this source (repeatable)")
    p.add_argument("--base-dir", help="resolve relative source paths against this directory")
    p.add_argument(
        "--mode",
        choices=["replace_source", "append", "overwrite"],
        default="replace_source",
        help="replace_source swaps this feed's rows in the periods it covers",
    )
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("run", help="run the reconciliation")
    p.add_argument("--from", dest="period_from", help="first fiscal period, YYYY-MM")
    p.add_argument("--to", dest="period_to", help="last fiscal period, YYYY-MM")
    p.add_argument("--as-of", type=_parse_date, help="date to age breaks against (YYYY-MM-DD)")
    p.add_argument("--subnominal", action="append", help="restrict to this subnominal")
    p.add_argument(
        "--include-empty", action="store_true", help="show configured subnominals with no activity"
    )
    p.add_argument("--no-persist", action="store_true", help="do not write the run to Parquet")
    p.add_argument("--report", action="store_true", help="also export Excel/CSV")
    p.add_argument("--breaks-only", action="store_true", help="only show breaking subnominals")
    p.add_argument("--top", type=int, default=25, help="how many breaks to print")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument("--notes", help="free text stored against the run")
    p.add_argument(
        "--fail-on-break", action="store_true", help="exit non-zero when any break exists"
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status", help="what is in the Parquet store")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("runs", help="list reconciliation runs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("subnominal", help="subnominal level reconciliation for a run")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--breaks-only", action="store_true")
    p.set_defaults(func=cmd_subnominal)

    p = sub.add_parser("breaks", help="the exception list for a run")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--type", action="append", help="filter by break type (repeatable)")
    p.add_argument("--subnominal", action="append", help="filter by subnominal (repeatable)")
    p.add_argument("--period", help="filter by fiscal period")
    p.add_argument("--severity", action="append", choices=["HIGH", "MEDIUM", "LOW"])
    p.add_argument("--min-amount", type=float, help="only breaks at or above this gross value")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--csv", help="write the filtered breaks to this CSV instead of printing")
    p.set_defaults(func=cmd_breaks)

    p = sub.add_parser("documents", help="document level detail for a run")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--unmatched", action="store_true", help="only unmatched lines")
    p.add_argument("--subnominal", action="append")
    p.add_argument("--side", choices=["gl", "source"])
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_documents)

    p = sub.add_parser("entries", help="canonical entries in the Parquet store")
    p.add_argument("--from", dest="period_from")
    p.add_argument("--to", dest="period_to")
    p.add_argument("--side", choices=["gl", "source"])
    p.add_argument("--subnominal", action="append")
    p.add_argument("--summary", action="store_true", help="aggregate instead of listing")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_entries)

    p = sub.add_parser("report", help="export a stored run to Excel/CSV")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--output", help="output directory")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("prune", help="delete all but the most recent runs")
    p.add_argument("--keep", type=int, default=12)
    p.set_defaults(func=cmd_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, IngestError, ReconciliationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
