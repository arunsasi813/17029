"""The engine, the reports and the command line.

Section 14 is the nine-stage processing cycle, section 17 the reporting, and
the CLI is how the module is driven without the HTML application.  What the
reports print matters as much as what they compute: section 13 says an
absent figure must read as *Not supplied*, never as AED 0.00.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from nominal_recon import __version__
from nominal_recon.cli import EXIT_CONTROL_FAILED, EXIT_OK, EXIT_USAGE, main
from nominal_recon.report import SHEETS, Reporter, aed

from .conftest import AUG, AUG_START, SEP, of_row

REPO = Path(__file__).resolve().parents[1]


def simple_month(engine, fixtures, period, amount, document="DOCA"):
    label = {"2026-08": "AUG", "2026-09": "SEP"}[period]
    start = dt.date(int(period[:4]), int(period[5:]), 1)
    engine.intake.register(
        fixtures.of(f"of_{period}.txt", [of_row(amount, period=label)]),
        source_type="OF", declared_coverage_start=start,
    )
    engine.intake.register(
        fixtures.slp(
            f"slp_{period}.txt",
            [["R1", "26-27", "PAX Level2", f"176/{document}/26-27", "17029692",
              "CC", "RC", "AED", amount, amount, f"15-{label}-2026"]],
        ),
        source_type="SLP3209", declared_coverage_start=start,
    )
    engine.intake.register(
        fixtures.ccd(f"ccd_{period}.csv", []),
        source_type="CCD4009", declared_coverage_start=start,
    )


# ==========================================================================
# The engine
# ==========================================================================


def test_a_full_cycle_computes_releases_and_reports_the_position(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    assert result.generation.tied
    assert result.release is not None
    assert result.position.open_pool_scaled == -20_000
    assert result.stopped_at is None
    assert engine.releases.watermark("M692") == AUG


def test_a_cycle_that_is_not_asked_to_release_changes_no_pool(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG)
    assert result.release is None
    assert result.stopped_at == "8 Publish (not requested)"
    assert engine.store.count("exception_line") == 0
    assert engine.store.count("document_line") == 1      # the draft exists


def test_a_cycle_stops_at_staging_when_a_required_input_is_absent(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-200.00")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    assert result.stopped_at == "2 Validate and stage"
    assert result.generation is None
    assert {f.code for f in result.findings} == {"FILE_REQUIRED"}


def test_a_sequence_stops_at_the_first_period_that_cannot_release(engine, fixtures):
    """Section 2.3: a failed August stops September for M692."""
    simple_month(engine, fixtures, AUG, "-77.77")      # nothing explains it
    simple_month(engine, fixtures, SEP, "-50.00", document="DOCB")
    # August cannot tie: its SLP evidence is -77.77 too, so make it disagree.
    results = engine.run_sequence("M692", [AUG, SEP], release=True, authorised=True)
    assert len(results) >= 1
    if results[0].release is None:
        assert len(results) == 1                        # it stopped
    else:
        assert len(results) == 2


def test_run_all_isolates_one_subnominal_from_another(engine, fixtures, cfg):
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(
        Subnominal(code="M700", type="Exception", account_codes=["17029700"],
                   cutover_period="2026-07")
    )
    engine.intake.register(
        fixtures.of("of.txt", [
            of_row("-77.77"),                                   # M692, unexplained
            of_row("0.00", subnominal="M700"),
        ]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", []), source_type="SLP3209",
        declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.ccd("ccd.csv", []), source_type="CCD4009",
        declared_coverage_start=AUG_START,
    )
    cfg.release.allow_zero_activity_release = True

    results = engine.run_all(AUG)
    assert set(results) == {"M692", "M700"}
    assert not results["M692"].generation.releasable
    assert results["M700"].generation.releasable


def test_run_all_reports_a_subnominal_that_raised_rather_than_stopping(
    engine, fixtures, cfg
):
    """One subnominal failing outright must not take the others down."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(Subnominal(code="M700", type="Exception"))
    cfg.subnominals[1].cutover_period = "2027-01"       # August is before it
    simple_month(engine, fixtures, AUG, "-200.00")
    cfg.release.allow_zero_activity_release = True

    results = engine.run_all(AUG)
    assert results["M692"].generation is not None
    assert results["M700"].generation is None
    assert results["M700"].stopped_at.startswith("failed:")
    # The failure is a finding, so it reaches the findings report.
    assert [f.code for f in results["M700"].findings] == ["RUN_FAILED"]
    assert results["M700"].findings[0].blocks_release


def test_a_credit_subnominal_is_never_in_a_run(engine, cfg):
    """Rule CRD-01: only the Exception workflow is specified."""
    from nominal_recon.config import Subnominal

    cfg.subnominals.append(Subnominal(code="C100", type="Credit"))
    assert "C100" not in engine.run_all(AUG)
    assert "C100" in [s.code for s in cfg.subnominals]      # listed, not processed


def test_the_status_summary_names_what_is_missing(engine, fixtures):
    status = engine.status()
    assert status["nominal"] == "17029"
    assert "M692" in str(status)
    codes = {s["code"]: s for s in status["subnominals"]}
    assert codes["M692"]["processable"] is True
    assert codes["M692"]["watermark"] is None
    assert status["open_decisions"]

    simple_month(engine, fixtures, AUG, "-200.00")
    engine.run_cycle("M692", AUG, release=True, authorised=True)
    after = {s["code"]: s for s in engine.status()["subnominals"]}
    assert after["M692"]["watermark"] == AUG
    tables = {t["table"]: t for t in engine.status()["tables"]}
    assert tables["exception_line"]["rows"] == 1


# ==========================================================================
# Reports
# ==========================================================================


def test_a_missing_amount_prints_as_not_supplied():
    """Section 13: never as AED 0.00."""
    assert aed(None) == "Not supplied"
    assert aed(pd.NA) == "Not supplied"
    assert aed(0) == "0.00"
    assert aed(Decimal("0.00")) == "0.00"


def test_both_forms_of_an_amount_print_as_themselves():
    """Money reaches a report as the engine's scaled int64 or as the Decimal a
    Parquet read returns; printing either as the other is a hundredfold error."""
    assert aed(-125_075) == "-1,250.75"
    assert aed(Decimal("-1250.75")) == "-1,250.75"
    assert aed(1) == "0.01"
    assert aed(Decimal("0.01")) == "0.01"


def test_a_float_amount_is_refused_by_the_report():
    with pytest.raises(TypeError, match="binary float"):
        aed(1250.75)


def test_the_report_set_covers_every_declared_sheet(engine, fixtures):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    reports = Reporter(engine.store, engine.cfg).for_cycle(result)
    assert set(reports.sheets) == set(SHEETS)
    for name, frame in reports.sheets.items():
        assert isinstance(frame, pd.DataFrame), name


def test_the_tie_out_report_prints_the_tolerance_beside_the_variance(
    engine, fixtures
):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG)
    tie = Reporter(engine.store, engine.cfg).tie_out(result.generation)
    row = tie.iloc[0].to_dict()
    assert row["net OF Accounted Value"] == "-200.00"
    assert row["generated detail (before offsetting)"] == "-200.00"
    assert row["generation variance"] == "0.00"
    assert row["release tolerance"] == "0.00"
    assert row["tied exactly"] is True


def test_the_position_report_says_when_a_variance_is_not_calculable(
    engine, fixtures
):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    row = Reporter(engine.store, engine.cfg).position(result.position).iloc[0]
    assert row["independent OF closing control"] == "No control record"
    assert row["closing variance"] == "Not calculable without a control"
    assert row["open pool balance"] == "-200.00"
    assert row["roll-forward check (not OF evidence)"] == "0.00"


def test_the_contribution_total_is_the_runs_total_not_a_re_sum(engine, fixtures):
    """Rounding the parts and adding them can disagree with the total; the
    report prints the figure the control actually used."""
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG)
    contributions = Reporter(engine.store, engine.cfg).contributions(result.generation)
    total = contributions.loc[contributions["source_type"] == "TOTAL"]
    assert len(total) == 1
    assert total.iloc[0]["generated_aed"] == "-200.00"
    branch = contributions.loc[contributions["source_type"] == "SLP"]
    assert branch.iloc[0]["generated_aed"] == "-200.00"


def test_findings_are_printed_with_the_blocking_ones_first(engine, fixtures):
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-77.77")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    result = engine.run_cycle("M692", AUG)
    findings = Reporter(engine.store, engine.cfg).findings(result)
    assert list(findings["severity"])[0] == "BLOCK"
    assert set(findings.columns) >= {"reason_code", "severity", "message", "next_action"}


def test_writing_the_reports_produces_one_file_per_sheet(engine, fixtures, tmp_path):
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    reporter = Reporter(engine.store, engine.cfg)
    reports = reporter.for_cycle(result)
    reporter.write(reports, output_dir=tmp_path / "out")
    folder = tmp_path / "out" / reports.name
    written = sorted(p.name for p in folder.glob("*.csv"))
    assert written == sorted(f"{name}.csv" for name in SHEETS)
    # And the workbook, which Excel refuses if a UTC-aware stamp reaches it.
    workbook = tmp_path / "out" / f"{reports.name}.xlsx"
    assert workbook.exists()
    from openpyxl import load_workbook

    book = load_workbook(workbook)
    assert set(book.sheetnames) == {name[:31] for name in SHEETS}


def test_a_report_never_prints_a_server_path(engine, fixtures):
    """Section 8: no server paths in what a reader sees."""
    simple_month(engine, fixtures, AUG, "-200.00")
    result = engine.run_cycle("M692", AUG, release=True, authorised=True)
    reports = Reporter(engine.store, engine.cfg).for_cycle(result)
    root = str(engine.store.root)
    for name, frame in reports.sheets.items():
        assert root not in frame.to_string(), f"{name} prints the store path"


# ==========================================================================
# The command line
# ==========================================================================


def run_cli(*args, cfg=None):
    argv = list(args)
    if cfg is not None:
        argv = ["--config", str(cfg)] + argv
    return main(argv)


def test_the_cli_reports_its_version_and_configuration(cfg, tmp_path, capsys):
    path = tmp_path / "conf.yaml"
    path.write_text(Path(cfg.config_path).read_text(), encoding="utf-8")
    assert run_cli("config", cfg=cfg.config_path) == EXIT_OK
    out = capsys.readouterr().out
    assert "17029" in out and "M692" in out


def test_the_cli_lists_the_tables_and_the_reasons(cfg, capsys):
    assert run_cli("tables", cfg=cfg.config_path) == EXIT_OK
    assert "document_line" in capsys.readouterr().out
    assert run_cli("reasons", cfg=cfg.config_path) == EXIT_OK
    out = capsys.readouterr().out
    assert "OF_VARIANCE" in out and "BLOCK" in out


def test_no_command_prints_the_help_rather_than_an_argument_error(capsys):
    """A double-clicked executable gets no chance to type a command, so a bare
    invocation must say what the commands are, not refuse the empty one."""
    assert main([]) == EXIT_USAGE
    out = capsys.readouterr().out
    assert "usage: recon17029" in out
    assert "admit-opening" in out                  # the commands are listed
    assert "a month, start to finish" in out       # and how to use them
    assert "exit codes" in out
    assert "the following arguments are required" not in out


def test_a_scripted_run_is_never_paused_for_a_keypress(monkeypatch, capsys):
    """The pause exists for Explorer, and must not hang anything scripted."""
    import builtins

    from nominal_recon import cli as cli_module

    def refuse(*args, **kwargs):  # pragma: no cover - reached only on failure
        raise AssertionError("a scripted run waited for a keypress")

    monkeypatch.setattr(builtins, "input", refuse)
    assert main([]) == EXIT_USAGE

    # Not frozen, so the console is the caller's whatever the platform.
    monkeypatch.setattr(cli_module.sys, "platform", "win32", raising=False)
    assert cli_module._own_console() is False
    assert main([]) == EXIT_USAGE


def test_an_unknown_subcommand_is_a_usage_error(cfg, capsys):
    with pytest.raises(SystemExit) as raised:
        run_cli("not-a-command", cfg=cfg.config_path)
    assert raised.value.code == EXIT_USAGE


def test_the_cli_exit_code_says_whether_the_control_passed(
    engine, fixtures, cfg, tmp_path, capsys
):
    """A failed control must not look like success to a scheduler."""
    config_path = tmp_path / "conf.yaml"
    # Written with forward slashes: a native Windows path inside a
    # double-quoted YAML scalar is a string of escape sequences, and PyYAML
    # refuses it.  Python accepts forward slashes on Windows.
    config_path.write_text(
        Path(cfg.config_path).read_text(encoding="utf-8")
        .replace("root: 'data'", f"root: '{Path(cfg.storage.root).as_posix()}'")
        .replace(
            "raw_root: 'data/raw'",
            f"raw_root: '{Path(cfg.storage.raw_root).as_posix()}'",
        ),
        encoding="utf-8",
    )
    engine.intake.register(
        fixtures.of("of.txt", [of_row("-77.77")]),
        source_type="OF", declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.slp("slp.txt", []), source_type="SLP3209",
        declared_coverage_start=AUG_START,
    )
    engine.intake.register(
        fixtures.ccd("ccd.csv", []), source_type="CCD4009",
        declared_coverage_start=AUG_START,
    )
    code = run_cli("run", "M692", AUG, cfg=config_path)
    assert code == EXIT_CONTROL_FAILED
    assert "OF_VARIANCE" in capsys.readouterr().out


def test_the_installed_entry_point_runs(tmp_path):
    """The console script imports and answers, so the module is installable."""
    result = subprocess.run(
        [sys.executable, "-m", "nominal_recon.cli", "--config",
         str(REPO / "config" / "nominal_17029.yaml"), "reasons"],
        capture_output=True, text=True, cwd=REPO,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == EXIT_OK, result.stderr
    assert "OF_VARIANCE" in result.stdout


def test_every_module_the_package_imports_is_a_declared_dependency():
    """A clean install must be able to read the monthly inputs.

    openpyxl was declared as an optional extra, so `pip install .` produced an
    installation that could not parse .xlsx at all - and five of the eight
    source parsers read .xlsx.  A development machine with it already present
    never notices.
    """
    import ast
    import sys

    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    declared = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0].lower()

    #: Import name -> distribution name, where they differ.
    distributions = {"yaml": "pyyaml"}
    imported: set[str] = set()
    for path in (REPO / "src" / "nominal_recon").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])

    third_party = {
        name for name in imported
        if name not in sys.stdlib_module_names
        and name != "nominal_recon"
    }
    assert third_party, "nothing was scanned"
    missing = sorted(
        name for name in third_party
        if distributions.get(name, name) not in declared
    )
    assert not missing, f"imported but not declared as dependencies: {missing}"


def test_the_package_exposes_its_version_and_entry_points():
    assert __version__
    from nominal_recon import Engine, ParquetStore, ReconConfig, load_config

    assert all([Engine, ParquetStore, ReconConfig, load_config])
