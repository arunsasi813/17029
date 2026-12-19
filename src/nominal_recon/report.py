"""Human facing output: console summaries and Excel/CSV exports.

The Parquet datasets are the system of record.  Everything here is a view of
them for people, written into ``reporting.output_dir``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import breaks as breaks_mod
from . import subnominal as subnominal_mod
from .config import ReconConfig
from .reconcile import ReconResult

MONEY = "{:>18,.2f}"


def _money(value: float) -> str:
    return MONEY.format(float(value or 0.0))


def _rule(width: int = 78) -> str:
    return "-" * width


def _text(value) -> str:
    """Render a possibly-missing cell as an empty string rather than ``nan``."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value)


# --------------------------------------------------------------------------
# Console
# --------------------------------------------------------------------------


def render_summary(result: ReconResult, cfg: ReconConfig) -> str:
    """A one-screen reconciliation statement for the terminal."""
    lines: list[str] = []
    add = lines.append

    add(_rule())
    add(f"Nominal {cfg.nominal} - {cfg.nominal_name}".strip())
    add(
        f"Run {result.run_id}   as at {result.as_of_date}   "
        f"periods {result.period_from or '*'}..{result.period_to or '*'}"
    )
    add(_rule())
    add(f"{cfg.gl_label:<34}{_money(result.gl_amount)}")
    add(f"{cfg.source_label:<34}{_money(result.source_amount)}")
    add(f"{'Difference':<34}{_money(result.difference)}")
    add("")

    matched = int((result.documents["match_status"] == "MATCHED").sum()) if len(result.documents) else 0
    total = len(result.documents)
    add(
        f"Documents  {total:,} lines   matched {matched:,} "
        f"({result.match_rate * 100:.1f}%)   unmatched {total - matched:,}"
    )

    if not result.subnominal.empty:
        sub = result.subnominal
        add(
            f"Subnominals {sub['subnominal'].nunique()} across {len(sub)} "
            f"subnominal-period position(s): "
            f"{(sub['status'] == 'BALANCED').sum()} balanced, "
            f"{(sub['status'] == 'WITHIN_TOLERANCE').sum()} within tolerance, "
            f"{(sub['status'] == 'BREAK').sum()} breaking"
        )
    add(f"Proof      {'OK - difference fully explained' if result.proof_ok else 'FAILED'}")
    add("")

    if not result.stage_stats.empty:
        add("Matching ladder")
        add(f"  {'stage':<28}{'matches':>9}{'lines':>9}{'remaining':>11}")
        for _, row in result.stage_stats.iterrows():
            add(
                f"  {str(row['match_stage']):<28}{int(row['matches']):>9,}"
                f"{int(row['entries_matched']):>9,}{int(row['entries_remaining']):>11,}"
            )
        add("")

    if not result.breaks.empty:
        add("Breaks by type")
        summary = breaks_mod.summarise(result.breaks)
        add(f"  {'type':<24}{'count':>8}{'net value':>18}{'gross value':>18}")
        for _, row in summary.iterrows():
            add(
                f"  {str(row['break_type']):<24}{int(row['break_count']):>8,}"
                f"{_money(row['break_amount'])}{_money(row['abs_break_amount'])}"
            )
    else:
        add("No breaks: both sides agree at document and subnominal level.")

    add(_rule())
    return "\n".join(lines)


def render_subnominal(result: ReconResult, cfg: ReconConfig, *, breaks_only: bool = False) -> str:
    """The subnominal reconciliation as a fixed-width table."""
    frame = result.subnominal
    if frame.empty:
        return "No subnominal activity in scope."
    if breaks_only:
        frame = frame[frame["status"] == "BREAK"]
        if frame.empty:
            return "Every subnominal is within tolerance."

    lines = [
        f"{'period':<9}{'subnominal':<13}{'name':<30}"
        f"{cfg.gl_label[:17]:>18}{cfg.source_label[:17]:>18}{'difference':>16}  status",
        _rule(110),
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"{str(row['period']):<9}{str(row['subnominal']):<13}"
            f"{_text(row.get('subnominal_name'))[:29]:<30}"
            f"{_money(row['gl_amount_base'])}{_money(row['source_amount_base'])}"
            f"{float(row['difference']):>16,.2f}  {row['status']}"
        )
    lines.append(_rule(110))
    totals = subnominal_mod.nominal_total(frame)
    lines.append(
        f"{'TOTAL':<52}{_money(totals['gl_amount_base'])}"
        f"{_money(totals['source_amount_base'])}{totals['difference']:>16,.2f}"
    )
    return "\n".join(lines)


def render_breaks(breaks: pd.DataFrame, *, top: int = 25) -> str:
    """The top breaks by value."""
    if breaks.empty:
        return "No breaks."
    frame = breaks.head(top)
    lines = [
        f"{'subnominal':<12}{'period':<9}{'type':<22}{'reference':<18}"
        f"{'amount':>15}{'age':>6}  document",
        _rule(108),
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"{str(row['subnominal']):<12}{str(row['period']):<9}"
            f"{str(row['break_type']):<22}{_text(row.get('match_ref'))[:17]:<18}"
            f"{float(row['break_amount']):>15,.2f}"
            f"{'' if pd.isna(row.get('age_days')) else int(row['age_days']):>6}  "
            f"{_text(row.get('document_number'))[:28]}"
        )
    lines.append(_rule(108))
    lines.append(
        f"{len(breaks):,} break(s), gross value "
        f"{float(breaks['abs_break_amount'].sum()):,.2f}"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# File exports
# --------------------------------------------------------------------------


def _summary_frame(result: ReconResult, cfg: ReconConfig) -> pd.DataFrame:
    summary = result.summary()
    rows = [
        ("Nominal", f"{cfg.nominal} {cfg.nominal_name}".strip()),
        ("Run id", result.run_id),
        ("As at", str(result.as_of_date)),
        ("Periods", summary["periods"]),
        (cfg.gl_label, summary["gl_amount"]),
        (cfg.source_label, summary["source_amount"]),
        ("Difference", summary["difference"]),
        ("Document lines", summary["entries"]),
        ("Matched lines", summary["matched"]),
        ("Unmatched lines", summary["unmatched"]),
        ("Match rate", f"{summary['match_rate'] * 100:.1f}%"),
        ("Subnominals", summary["subnominals"]),
        ("Subnominals breaking", summary["subnominal_breaks"]),
        ("Breaks", summary["breaks"]),
        ("Gross break value", summary["abs_break_amount"]),
        ("Proof", "OK" if summary["proof_ok"] else "FAILED"),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"])


def write_reports(
    result: ReconResult,
    cfg: ReconConfig,
    *,
    output_dir: str | Path | None = None,
    excel: bool | None = None,
    csv: bool | None = None,
) -> list[Path]:
    """Export the run for people; returns the files written."""
    directory = Path(output_dir or cfg.reporting.output_dir) / result.run_id
    directory.mkdir(parents=True, exist_ok=True)
    want_excel = cfg.reporting.write_excel if excel is None else excel
    want_csv = cfg.reporting.write_csv if csv is None else csv

    sheets: dict[str, pd.DataFrame] = {
        "Summary": _summary_frame(result, cfg),
        "Subnominal": result.subnominal_view(),
        "Breaks": result.breaks.head(cfg.reporting.top_breaks)
        if not result.breaks.empty
        else result.breaks,
        "Period totals": subnominal_mod.period_totals(result.subnominal),
        "Matching ladder": result.stage_stats,
        "Unmatched lines": result.documents[result.documents["match_status"] == "UNMATCHED"]
        if not result.documents.empty
        else result.documents,
    }

    written: list[Path] = []
    if want_csv:
        for name, frame in sheets.items():
            path = directory / f"{name.lower().replace(' ', '_')}.csv"
            frame.to_csv(path, index=False)
            written.append(path)

    if want_excel:
        path = directory / f"recon_{cfg.nominal}_{result.run_id}.xlsx"
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for name, frame in sheets.items():
                    frame.to_excel(writer, sheet_name=name[:31], index=False)
            written.append(path)
        except ImportError:
            # openpyxl is an optional extra; the CSVs already carry the data.
            pass

    return written


def write_text_summary(result: ReconResult, cfg: ReconConfig, path: str | Path) -> Path:
    """Write the console statement to a text file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(
        [
            render_summary(result, cfg),
            render_subnominal(result, cfg),
            render_breaks(result.breaks, top=cfg.reporting.top_breaks),
        ]
    )
    target.write_text(body + "\n", encoding="utf-8")
    return target
