"""Configuration loading and validation."""

from __future__ import annotations

import copy

import pytest
import yaml

from nominal_recon import schema as sch
from nominal_recon.config import ConfigError, ReconConfig, from_dict, load_config
from tests.conftest import BASE_CONFIG

SHIPPED = "config/nominal_17029.yaml"


# --------------------------------------------------------------------------
# The shipped configuration
# --------------------------------------------------------------------------


def test_the_shipped_configuration_loads_and_validates():
    cfg = load_config(SHIPPED)
    assert cfg.nominal == "17029"
    assert cfg.validate() == []
    assert [s.side for s in cfg.sources].count("gl") >= 1
    assert [s.side for s in cfg.sources].count("source") >= 1
    assert cfg.matching.active_stages


def test_the_shipped_configuration_only_maps_real_canonical_columns():
    cfg = load_config(SHIPPED)
    canonical = set(sch.ENTRIES.column_names)
    for source in cfg.sources:
        unknown = set(source.column_map) - canonical
        assert not unknown, f"{source.name} maps unknown column(s) {sorted(unknown)}"
        for fallback in source.reference_fallbacks:
            assert fallback in canonical


def test_the_shipped_matching_ladder_runs_strictest_first():
    cfg = load_config(SHIPPED)
    names = [s.name for s in cfg.matching.active_stages]
    assert names[0] == "exact_ref_amount"
    assert names[-1] == "ref_amount_difference", (
        "the forced amount-difference stage must stay last so it never "
        "pre-empts a tighter rule"
    )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def test_a_configuration_with_only_one_side_is_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["sources"] = [raw["sources"][0]]
    with pytest.raises(ConfigError, match="side 'source'"):
        from_dict(raw)


def test_duplicate_source_names_are_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["sources"][1]["name"] = raw["sources"][0]["name"]
    with pytest.raises(ConfigError, match="duplicate source names"):
        from_dict(raw)


def test_duplicate_subnominal_codes_are_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["subnominals"].append({"code": "17029.100", "name": "Clash"})
    with pytest.raises(ConfigError, match="duplicate subnominal codes"):
        from_dict(raw)


def test_an_unsupported_matching_key_is_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["matching"]["stages"][0]["keys"] = ["subnominal", "narrative_text"]
    with pytest.raises(ConfigError, match="unsupported keys"):
        from_dict(raw)


def test_an_unknown_configuration_key_is_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["tolerancs"] = {"amount_abs": 1}
    with pytest.raises(ConfigError, match="unknown top level key"):
        from_dict(raw)


def test_a_bad_side_is_refused():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["sources"][0]["side"] = "ledger"
    with pytest.raises(ConfigError, match="side must be"):
        from_dict(raw)


def test_allow_any_amount_cannot_be_combined_with_an_amount_key():
    raw = copy.deepcopy(BASE_CONFIG)
    raw["matching"]["stages"][0]["allow_any_amount"] = True
    with pytest.raises(ConfigError, match="allow_any_amount"):
        from_dict(raw)


def test_a_missing_configuration_file_is_reported_clearly():
    with pytest.raises(ConfigError, match="not found"):
        load_config("config/does_not_exist.yaml")


def test_a_non_mapping_configuration_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(path)


# --------------------------------------------------------------------------
# Behaviour
# --------------------------------------------------------------------------


def test_tolerance_lookup_prefers_the_subnominal_override():
    cfg = from_dict(copy.deepcopy(BASE_CONFIG))
    cfg.subnominals[0].tolerance = 5.0
    assert cfg.subnominal_tolerance("17029.100") == 5.0
    assert cfg.subnominal_tolerance("17029.200") == cfg.tolerances.subnominal_abs
    assert cfg.subnominal_tolerance("17029.999") == cfg.tolerances.subnominal_abs


def test_the_document_tolerance_takes_the_wider_of_absolute_and_percentage():
    cfg = from_dict(copy.deepcopy(BASE_CONFIG))
    cfg.tolerances.amount_abs = 0.01
    cfg.tolerances.amount_pct = 0.001
    assert cfg.tolerances.document_tolerance(10.0) == pytest.approx(0.01)
    assert cfg.tolerances.document_tolerance(100_000.0) == pytest.approx(100.0)


def test_the_fingerprint_changes_with_the_configuration():
    cfg = from_dict(copy.deepcopy(BASE_CONFIG))
    before = cfg.fingerprint
    cfg.tolerances.amount_abs = 0.05
    assert cfg.fingerprint != before


def test_an_unknown_source_name_is_reported():
    cfg = from_dict(copy.deepcopy(BASE_CONFIG))
    with pytest.raises(ConfigError, match="no source named"):
        cfg.source("nope")


def test_the_shipped_configuration_is_valid_yaml_as_written():
    with open(SHIPPED, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    assert isinstance(raw, dict)
    assert isinstance(from_dict(raw), ReconConfig)
