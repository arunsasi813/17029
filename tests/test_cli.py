"""The command line, driven end to end over the shipped configuration."""

from __future__ import annotations

import json

import pytest

from nominal_recon.cli import main

CONFIG = "config/nominal_17029.yaml"


@pytest.fixture
def workspace(tmp_path):
    """A temporary inbox and Parquet root seeded with the demo extracts."""
    inbox = tmp_path / "inbox"
    data = tmp_path / "data"
    assert main(["-c", CONFIG, "sample", "--inbox", str(inbox)]) == 0
    assert (
        main(
            [
                "-c",
                CONFIG,
                "--data-root",
                str(data),
                "ingest",
                "--base-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    return tmp_path, data


def _run(data, *args):
    return main(["-c", CONFIG, "--data-root", str(data), *args])


def test_validate_describes_the_configuration(capsys):
    assert main(["-c", CONFIG, "validate"]) == 0
    out = capsys.readouterr().out
    assert "Nominal       : 17029" in out
    assert "Configuration is valid." in out


def test_schema_prints_the_data_dictionary(capsys):
    assert main(["-c", CONFIG, "schema", "--table", "entries"]) == 0
    out = capsys.readouterr().out
    assert "amount_minor" in out
    assert "subnominal" in out


def test_schema_rejects_an_unknown_table(capsys):
    assert main(["-c", CONFIG, "schema", "--table", "nope"]) == 1


def test_sample_then_ingest_then_run(workspace, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    out = capsys.readouterr().out
    assert "Nominal 17029" in out
    assert "Difference" in out
    assert "Proof      OK" in out
    assert "Breaks by type" in out


def test_run_emits_json_on_request(workspace, capsys):
    _, data = workspace
    assert _run(data, "run", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["nominal"] == "17029"
    assert payload["proof_ok"] is True
    assert payload["entries"] > 0


def test_run_restricted_to_a_period(workspace, capsys):
    _, data = workspace
    assert _run(data, "run", "--from", "2026-02", "--to", "2026-02", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["periods"] == "2026-02..2026-02"


def test_run_can_fail_the_build_when_breaks_exist(workspace):
    _, data = workspace
    assert _run(data, "run", "--fail-on-break") == 1


def test_status_lists_the_parquet_datasets(workspace, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    capsys.readouterr()
    assert _run(data, "status") == 0
    out = capsys.readouterr().out
    assert "entries" in out
    assert "recon_subnominal" in out
    assert "Recent runs" in out


def test_subnominal_and_breaks_read_back_the_stored_run(workspace, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    capsys.readouterr()

    assert _run(data, "subnominal", "--breaks-only") == 0
    assert "BREAK" in capsys.readouterr().out

    assert _run(data, "breaks", "--type", "MISSING_IN_GL") == 0
    out = capsys.readouterr().out
    assert "MISSING_IN_GL" in out


def test_breaks_can_be_exported_to_csv(workspace, tmp_path, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    capsys.readouterr()
    target = tmp_path / "out" / "breaks.csv"
    assert _run(data, "breaks", "--csv", str(target)) == 0
    assert target.exists()
    assert "break_type" in target.read_text(encoding="utf-8")


def test_documents_and_entries_can_be_listed(workspace, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    capsys.readouterr()

    assert _run(data, "documents", "--unmatched", "--limit", "5") == 0
    assert "match_status" in capsys.readouterr().out

    assert _run(data, "entries", "--summary") == 0
    assert "entry_count" in capsys.readouterr().out


def test_report_writes_files_for_a_stored_run(workspace, tmp_path, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    capsys.readouterr()
    output = tmp_path / "reports"
    assert _run(data, "report", "--output", str(output)) == 0
    written = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert written
    assert any(name.endswith(".csv") for name in written)


def test_prune_drops_old_runs(workspace, capsys):
    _, data = workspace
    assert _run(data, "run") == 0
    assert _run(data, "run") == 0
    capsys.readouterr()
    assert _run(data, "prune", "--keep", "1") == 0
    assert "Pruned 1 run(s)" in capsys.readouterr().out


def test_running_with_no_data_reports_an_error(tmp_path, capsys):
    assert main(["-c", CONFIG, "--data-root", str(tmp_path / "empty"), "run"]) == 2
    assert "no entries found" in capsys.readouterr().err


def test_a_bad_configuration_path_reports_an_error(capsys):
    assert main(["-c", "config/missing.yaml", "validate"]) == 2
    assert "not found" in capsys.readouterr().err
