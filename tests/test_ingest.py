"""Ingest: reading feeds from disk and keeping the entry store coherent."""

from __future__ import annotations

import pandas as pd
import pytest

from nominal_recon import schema as sch
from nominal_recon.ingest import IngestError, ingest_all, ingest_frame, ingest_source


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


GL_ROWS = [
    {"sub": "17029.100", "doc": "G1", "posted": "2026-01-05", "amount": "100.00", "ref": "PAY-1"},
    {"sub": "17029.200", "doc": "G2", "posted": "2026-02-05", "amount": "-50.00", "ref": "PAY-2"},
]
SUB_ROWS = [
    {"sub": "17029.100", "doc": "S1", "posted": "2026-01-05", "amount": "100.00", "ref": "PAY-1"},
]


def test_ingest_reads_csv_and_writes_parquet(store, cfg, tmp_path):
    _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS)
    result = ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)

    assert result.rows_read == 2
    assert result.rows_written == 2
    assert result.periods == ["2026-01", "2026-02"]
    assert result.amount_base == pytest.approx(50.00)

    stored = store.read(sch.ENTRIES)
    assert len(stored) == 2
    assert set(stored["source_name"]) == {"gl_feed"}
    assert all(f.suffix == ".parquet" for f in store.root.rglob("*") if f.is_file())


def test_ingest_all_loads_every_configured_feed(store, cfg, tmp_path):
    _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS)
    _write_csv(tmp_path / "inbox" / "sub" / "jan.csv", SUB_ROWS)
    results = ingest_all(store, cfg, base_dir=tmp_path)

    assert {r.source_name for r in results} == {"gl_feed", "sub_feed"}
    stored = store.read(sch.ENTRIES)
    assert set(stored["side"]) == {"gl", "source"}
    assert len(stored) == 3


def test_several_files_behind_one_source_are_all_read(store, cfg, tmp_path):
    _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS[:1])
    _write_csv(tmp_path / "inbox" / "gl" / "feb.csv", GL_ROWS[1:])
    result = ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)
    assert len(result.files) == 2
    assert len(store.read(sch.ENTRIES)) == 2


def test_reingesting_the_same_file_does_not_double_count(store, cfg, tmp_path):
    _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS)
    ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)
    ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)
    assert len(store.read(sch.ENTRIES)) == 2


def test_a_corrected_file_replaces_the_previous_load(store, cfg, tmp_path):
    path = _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS)
    ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)

    corrected = [dict(GL_ROWS[0], amount="175.00"), GL_ROWS[1]]
    _write_csv(path, corrected)
    ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)

    stored = store.read(sch.ENTRIES)
    assert len(stored) == 2
    assert sorted(stored["amount_base"]) == [-50.00, 175.00]


def test_replacing_one_feed_leaves_another_on_the_same_side_alone(store, cfg, tmp_path):
    """Two feeds can share a side; reloading one must not delete the other."""
    second = dict(cfg.source("gl_feed").__dict__)
    second["name"] = "gl_feed_two"
    from nominal_recon.config import SourceConfig

    cfg.sources.append(SourceConfig(**second))

    ingest_frame(store, cfg, "gl_feed", pd.DataFrame(GL_ROWS[:1]))
    ingest_frame(
        store,
        cfg,
        "gl_feed_two",
        pd.DataFrame(
            [
                {
                    "sub": "17029.100",
                    "doc": "X1",
                    "posted": "2026-01-09",
                    "amount": "11.00",
                    "ref": "OTH-1",
                }
            ]
        ),
    )
    # Reload the first feed only.
    ingest_frame(store, cfg, "gl_feed", pd.DataFrame(GL_ROWS[:1]))

    stored = store.read(sch.ENTRIES)
    assert set(stored["source_name"]) == {"gl_feed", "gl_feed_two"}
    assert len(stored) == 2


def test_append_mode_keeps_both_loads(store, cfg):
    ingest_frame(store, cfg, "gl_feed", pd.DataFrame(GL_ROWS), mode="append")
    ingest_frame(store, cfg, "gl_feed", pd.DataFrame(GL_ROWS), mode="append")
    assert len(store.read(sch.ENTRIES)) == 4


def test_identical_lines_in_one_file_are_both_kept(store, cfg):
    """A genuine double posting is data, not a duplicate load."""
    rows = [GL_ROWS[0], dict(GL_ROWS[0])]
    result = ingest_frame(store, cfg, "gl_feed", pd.DataFrame(rows))
    assert result.duplicates_removed == 0
    assert len(store.read(sch.ENTRIES)) == 2


def test_a_missing_file_is_reported_clearly(store, cfg, tmp_path):
    with pytest.raises(IngestError, match="no files matched"):
        ingest_source(store, cfg, "gl_feed", base_dir=tmp_path)


def test_an_unknown_source_is_reported_clearly(store, cfg, tmp_path):
    _write_csv(tmp_path / "inbox" / "gl" / "jan.csv", GL_ROWS)
    _write_csv(tmp_path / "inbox" / "sub" / "jan.csv", SUB_ROWS)
    with pytest.raises(IngestError, match="unknown source"):
        ingest_all(store, cfg, sources=["nope"], base_dir=tmp_path)


def test_ingest_reports_rows_dropped_by_a_filter(store, cfg):
    cfg.source("gl_feed").filters = {"exclude_zero_amounts": True}
    rows = GL_ROWS + [
        {"sub": "17029.100", "doc": "G9", "posted": "2026-01-05", "amount": "0.00", "ref": "Z-1"}
    ]
    result = ingest_frame(store, cfg, "gl_feed", pd.DataFrame(rows))
    assert result.rows_read == 3
    assert result.rows_written == 2
    assert result.rows_dropped_by_filter == 1


def test_an_unsupported_filter_is_reported(store, cfg):
    cfg.source("gl_feed").filters = {"nonsense": True}
    with pytest.raises(ValueError, match="unsupported filter"):
        ingest_frame(store, cfg, "gl_feed", pd.DataFrame(GL_ROWS))


def test_parquet_sources_can_be_ingested_too(store, cfg, tmp_path):
    source = cfg.source("sub_feed")
    source.format = "parquet"
    source.path = "inbox/sub/*.parquet"
    path = tmp_path / "inbox" / "sub" / "jan.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(SUB_ROWS).to_parquet(path, index=False)

    result = ingest_source(store, cfg, "sub_feed", base_dir=tmp_path)
    assert result.rows_written == 1
