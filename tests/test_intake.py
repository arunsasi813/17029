"""Intake: versions, duplicates, coverage, safety and the manifest.

Section 13 is the common intake contract, and section 19 requires uploads to
be protected against untrusted formats, path traversal, unsafe archives and
macros, and oversized or malformed input.  Both are tested here.
"""

from __future__ import annotations

import zipfile

import pytest

from nominal_recon.intake import IntakeError

from .conftest import AUG, AUG_START, OF_HEADER, SEP_START, of_row


def register_of(engine, fixtures, name, rows, **kwargs):
    kwargs.setdefault("declared_coverage_start", AUG_START)
    kwargs.setdefault("target_subnominal", "M692")
    return engine.intake.register(
        fixtures.of(name, rows), source_type="OF", **kwargs
    )


# --------------------------------------------------------------------------
# Versions and duplicates
# --------------------------------------------------------------------------


def test_a_first_upload_is_accepted_and_staged(engine, fixtures):
    registration = register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    assert registration.state == "Accepted"
    assert registration.version == 1
    assert registration.staged
    assert engine.store.count("of_posting") == 1


def test_a_byte_identical_reupload_is_rejected_as_a_duplicate(engine, fixtures):
    first = register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    again = register_of(engine, fixtures, "of_copy.txt", [of_row("-100.00")])
    assert again.state == "Rejected"
    assert again.duplicate_of == first.source_file_id
    assert "DUPLICATE_FILE" in [f.code for f in again.findings]
    assert engine.store.count("of_posting") == 1      # nothing staged twice


def test_different_content_for_a_settled_coverage_is_held_for_a_decision(
    engine, fixtures
):
    """Section 13: the engine does not choose between a correction, a
    replacement and an additional batch on the uploader's behalf."""
    register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    second = register_of(engine, fixtures, "of_v2.txt", [of_row("-200.00")])
    assert second.state == "Uploaded"                 # held, not accepted
    assert "VERSION_CONFLICT" in [f.code for f in second.findings]
    assert engine.store.count("of_posting") == 1      # the held rows are not staged
    detail = next(f for f in second.findings if f.code == "VERSION_CONFLICT").detail
    assert detail["decide"] == "correction | replacement | additional_batch"


def test_a_supersede_marks_the_earlier_version_and_stages_the_new_one(engine, fixtures):
    first = register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    second = register_of(
        engine, fixtures, "of_v2.txt", [of_row("-200.00")], on_conflict="supersede"
    )
    assert second.state == "Accepted"
    assert second.supersedes_file_id == first.source_file_id
    manifest = engine.intake.manifest()
    states = dict(zip(manifest["source_file_id"], manifest["state"]))
    assert states[first.source_file_id] == "Superseded"
    assert states[second.source_file_id] == "Accepted"
    assert engine.intake.official_versions("OF")["source_file_id"].tolist() == [
        second.source_file_id
    ]


def test_an_additional_batch_keeps_both_versions(engine, fixtures):
    """Section 4: a month can legitimately carry more than one business batch."""
    first = register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    second = register_of(
        engine, fixtures, "of_b2.txt", [of_row("-200.00")],
        on_conflict="additional_batch",
    )
    assert second.state == "Accepted"
    assert second.version == 2
    official = set(engine.intake.official_versions("OF")["source_file_id"])
    assert official == {first.source_file_id, second.source_file_id}
    assert engine.store.count("of_posting") == 2


def test_an_interim_generation_does_not_displace_the_official_one(engine, fixtures):
    official = register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    register_of(engine, fixtures, "of_i.txt", [of_row("-150.00")], generation="Interim")
    assert engine.intake.official_versions("OF")["source_file_id"].tolist() == [
        official.source_file_id
    ]


# --------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------


def test_the_content_decides_the_coverage_month_and_the_declaration_is_a_fallback(
    engine, fixtures
):
    registration = register_of(
        engine, fixtures, "of.txt", [of_row("-100.00", period="AUG")],
        declared_coverage_start=SEP_START,
    )
    assert registration.coverage_month == AUG            # the file says August
    assert "COVERAGE_MISMATCH" in [f.code for f in registration.findings]


def test_the_stated_financial_period_decides_the_month_not_the_posting_date(
    engine, fixtures
):
    """Section 13: generation is validated on the posting period.

    A 31-JUL posting that belongs to period AUG-26 is filed under August, so
    the August run finds it; filing it by its GL Date would hide it from the
    control it belongs to.
    """
    header = list(OF_HEADER) + ["GL Date"]
    rows = [of_row("-100.00", period="AUG") + ["31-JUL-2026"],
            of_row("-50.00", period="AUG") + ["31-JUL-2026"]]
    registration = engine.intake.register(
        fixtures.delimited("of.txt", header, rows, "\t"),
        source_type="OF", declared_coverage_start=AUG_START,
        target_subnominal="M692",
    )
    assert registration.coverage_month == AUG
    mismatch = [f for f in registration.findings if f.code == "COVERAGE_MISMATCH"]
    assert any(f.detail.get("posting_date_month") == "2026-07" for f in mismatch)
    assert engine.store.read("of_posting")["period"].tolist() == [AUG, AUG]


def test_a_declared_row_count_that_disagrees_is_reported(engine, fixtures):
    registration = register_of(
        engine, fixtures, "of.txt", [of_row("-100.00")], declared_row_count=5
    )
    mismatch = [f for f in registration.findings if f.code == "COVERAGE_MISMATCH"]
    assert any(f.detail.get("declared_rows") == 5 for f in mismatch)


def test_row_counts_reconcile_across_the_manifest(engine, fixtures):
    """observed equals accepted plus rejected plus excluded, for every file."""
    register_of(
        engine, fixtures, "of.txt",
        [of_row("-100.00"), of_row("not a number"), of_row("-1.00")],
    )
    engine.intake.register(
        fixtures.slp(
            "slp.txt",
            [["R1", "26-27", "PGE Exchange Rate JV", "176/DOC-A/26-27", "17029692",
              "CC", "RC", "AED", "10.00", "10.00", "15-AUG-2026"],
             ["R2", "26-27", "Normal JV", "176/DOC-B/26-27", "17029692",
              "CC", "RC", "AED", "20.00", "20.00", "15-AUG-2026"]],
        ),
        source_type="SLP3209", declared_coverage_start=AUG_START,
    )
    manifest = engine.store.read("source_file")
    for row in manifest.to_dict("records"):
        assert row["observed_row_count"] == (
            row["accepted_row_count"]
            + row["rejected_row_count"]
            + row["excluded_row_count"]
        ), f"{row['source_type']} row counts do not reconcile"

    slp = manifest.loc[manifest["source_type"] == "SLP3209"].iloc[0]
    assert slp["excluded_row_count"] == 1              # the excluded JV source
    assert slp["accepted_row_count"] == 1


def test_one_row_with_two_bad_fields_counts_once_and_reports_twice(engine, fixtures):
    registration = register_of(engine, fixtures, "of.txt", [of_row("not a number")])
    assert registration.rejected_row_count == 1        # one row
    assert registration.reject_record_count == 2       # two reasons
    rejects = engine.store.read("reject_row")
    assert len(rejects) == 2
    assert set(rejects["source_row"]) == {0}


def test_a_file_whose_partition_key_would_be_null_is_refused_with_a_reason(
    engine, fixtures
):
    """A row with no month cannot be filed, and saying so beats a null key."""
    with pytest.raises(IntakeError, match="coverage"):
        engine.intake.register(
            fixtures.of("of.txt", [of_row("-100.00", period="", year="")]),
            source_type="OF",
            target_subnominal="M692",
        )


# --------------------------------------------------------------------------
# Upload safety, section 19
# --------------------------------------------------------------------------


def test_an_unexpected_extension_is_refused(engine, fixtures, tmp_path):
    path = tmp_path / "payload.exe"
    path.write_bytes(b"MZ")
    with pytest.raises(IntakeError, match="not an approved format"):
        engine.intake.register(path, source_type="OF", target_subnominal="M692")


def test_a_file_that_is_not_there_is_refused(engine, tmp_path):
    with pytest.raises(IntakeError):
        engine.intake.register(
            tmp_path / "absent.txt", source_type="OF", target_subnominal="M692"
        )


def test_an_oversized_upload_is_refused_before_it_is_parsed(engine, fixtures):
    engine.intake.max_bytes = 10
    with pytest.raises(IntakeError, match="larger|size|bytes"):
        register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    manifest = engine.intake.manifest()
    assert "OF" not in set(manifest["source_type"])      # never reached the manifest


def test_a_workbook_carrying_a_macro_project_is_refused(engine, tmp_path):
    """Section 19: unsafe macros are refused rather than opened."""
    path = tmp_path / "fx.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/vbaProject.bin", b"\x00\x01")
    with pytest.raises(IntakeError, match="macro|vba"):
        engine.intake.register(
            path, source_type="FX_RATE", target_subnominal="M692",
            declared_coverage_start=AUG_START,
        )


def test_a_workbook_with_a_traversing_member_is_refused(engine, tmp_path):
    """Section 19: path traversal in an archive member is refused."""
    path = tmp_path / "fx.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("../../etc/passwd", "root")
    with pytest.raises(IntakeError, match="traversal|outside|path"):
        engine.intake.register(
            path, source_type="FX_RATE", target_subnominal="M692",
            declared_coverage_start=AUG_START,
        )


def test_a_refusal_does_not_name_a_server_path(engine, fixtures, tmp_path):
    """Section 8: do not expose server paths in error messages."""
    secret = tmp_path / "very" / "private" / "place"
    secret.mkdir(parents=True)
    path = secret / "payload.exe"
    path.write_bytes(b"MZ")
    with pytest.raises(IntakeError) as raised:
        engine.intake.register(path, source_type="OF", target_subnominal="M692")
    message = str(raised.value)
    assert str(secret) not in message
    assert "payload.exe" in message          # the name is enough to identify it


# --------------------------------------------------------------------------
# Preservation and the manifest
# --------------------------------------------------------------------------


def test_the_original_bytes_are_preserved_under_their_hash(engine, fixtures):
    registration = register_of(
        engine, fixtures, "of.txt", [of_row("-100.00")], preserve=True
    )
    assert registration.object_path
    stored = engine.store.read("source_file")
    assert stored.loc[0, "object_path"] == registration.object_path
    assert registration.sha256 in registration.object_path


def test_the_manifest_lists_every_version_with_its_state(engine, fixtures):
    register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    register_of(engine, fixtures, "of_v2.txt", [of_row("-200.00")])
    of_versions = engine.intake.manifest()
    of_versions = of_versions.loc[of_versions["source_type"] == "OF"]
    assert len(of_versions) == 2
    assert set(of_versions["state"]) == {"Accepted", "Uploaded"}


def test_the_required_inputs_are_named_when_they_are_absent(engine, fixtures):
    missing = engine.intake.required_missing(AUG)
    codes = {f.code for f in missing}
    assert codes == {"FILE_REQUIRED"}
    assert {f.detail["source_type"] for f in missing} == {"OF", "SLP3209", "CCD4009"}
    assert all(f.blocks_release for f in missing)

    register_of(engine, fixtures, "of.txt", [of_row("-100.00")])
    still = {f.detail["source_type"] for f in engine.intake.required_missing(AUG)}
    assert still == {"SLP3209", "CCD4009"}


def test_an_accepted_file_for_another_month_does_not_satisfy_this_one(
    engine, fixtures
):
    register_of(engine, fixtures, "of.txt", [of_row("-100.00", period="AUG")])
    missing = {f.detail["source_type"] for f in engine.intake.required_missing("2026-09")}
    assert "OF" in missing


def test_rejected_rows_are_recorded_in_file_order(engine, fixtures):
    registration = register_of(
        engine, fixtures, "of.txt",
        [of_row("-1.00"), of_row("bad"), of_row("-2.00"), of_row("worse")],
    )
    assert registration.rejected_row_count == 2
    rejects = engine.store.read("reject_row")
    assert list(rejects["source_row"]) == sorted(rejects["source_row"])
