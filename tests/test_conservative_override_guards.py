"""Reject ineffective or build-only suite overrides before scheduling work."""
import copy
import shutil

import pytest
import yaml

from smr_dc_learning.integrated import ROOT, demand, experiments, suite_catalog


@pytest.mark.parametrize("cell, message", [
    ({"demand_overrides": {"macro": {"scneario": "high"}}}, "demand.macro.scneario"),
    ({"demand_overrides": {"grouping": {"max_radius_km": 50}}}, "require rebuilding"),
    ({"wacc_typo": 0.01}, "model.wacc_typo"),
])
def test_suite_rejects_bad_overrides_before_input_loading(tmp_path, cell, message):
    root = tmp_path / "project"
    shutil.copytree(ROOT / "config/integrated", root / "config/integrated")
    path = root / "config/integrated/experiments_national.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["experiments"]["invalid_override"] = {"cells": {"bad": cell}}
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ValueError, match=message):
        suite_catalog.build_suite_plan("private_cost", root=root)


def test_shared_guard_allows_existing_runtime_projection_and_screening_settings():
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    before = copy.deepcopy(cfg)
    experiments.validate_cell_overrides(
        cfg, {"wacc": 0.06},
        {"macro": {"scenario": "high"}, "projection": {"ramp_years": 4},
         "grouping": {"screening_end_year": 2045}},
    )
    assert cfg == before
