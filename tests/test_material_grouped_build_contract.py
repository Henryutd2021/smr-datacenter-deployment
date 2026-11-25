"""A stored grouped reference depends on the projection used to pool and shortlist it."""
from copy import deepcopy

import pytest

from smr_dc_learning.integrated.input_provenance import stage_contract


@pytest.mark.parametrize("field,value", [
    ("projection", {"reconciliation": "condition_odds", "ramp_years": 3}),
    ("macro", {"scenario": "high"}),
    ("years", [2026, 2080]),
])
def test_grouped_build_changes_when_reference_projection_changes(field, value):
    cfg = {"inputs": {}, "demand": {"grouping": {"enabled": True},
           "projection": {"reconciliation": "sequential_deferral", "ramp_years": 3},
           "macro": {"scenario": "reference"}, "years": [2026, 2070]}}
    changed = deepcopy(cfg)
    changed["demand"][field] = value
    assert stage_contract("demand", cfg) != stage_contract("demand", changed)


def test_ungrouped_inventory_keeps_runtime_projection_flexibility():
    cfg = {"inputs": {}, "demand": {"grouping": {"enabled": False},
           "projection": {"ramp_years": 3}}}
    changed = deepcopy(cfg)
    changed["demand"]["projection"]["ramp_years"] = 4
    assert stage_contract("demand", cfg) == stage_contract("demand", changed)


def test_grouped_build_hashes_projection_sources_and_forecasts(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import input_provenance as ip, schema
    monkeypatch.setattr(ip, "upstream_metadata", lambda *args: {})
    monkeypatch.setattr(ip, "geographic_inputs", lambda *args: {})
    cfg = {"inputs": {}, "demand": {"grouping": {"enabled": True}}}
    meta = schema.BuildMeta("example", inputs={"forecasts_config": "forecast.yaml", "forecast_manifest": "manifest.json"})
    ip.bind_stage_provenance(meta, "demand", tmp_path, cfg, tmp_path / "out")
    assert "forecasts_config" in meta.inputs and "forecast_manifest" in meta.inputs
    assert "forecasts_config" not in meta.runtime_inputs
    assert "src/smr_dc_learning/integrated/demand_projection.py" in meta.source_files
    assert "src/smr_dc_learning/integrated/macro_demand.py" in meta.source_files
