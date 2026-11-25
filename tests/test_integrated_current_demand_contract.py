"""Removed demand switches must fail clearly instead of silently changing accounting."""
from pathlib import Path

import pytest
import yaml

from smr_dc_learning.integrated.demand import load_config


@pytest.mark.parametrize("section,key,value", [
    ("demand", "cluster_radius_km", 50),
    ("demand", "service_year_spread_years", [-1, 3]),
    ("demand", "existing_load_eligible", False),
    ("model", "existing_load_eligible", False),
    ("model", "terminal_demand_extension", "last_observed_year"),
])
def test_removed_settings_are_rejected(tmp_path, section, key, value):
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump({section: {key: value}}))
    with pytest.raises(ValueError, match=key):
        load_config(path)


@pytest.mark.parametrize("section", ["macro", "inventory"])
def test_removed_enable_switch_cannot_reactivate_a_legacy_demand_path(tmp_path, section):
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump({"demand": {section: {"enabled": False}}}))
    with pytest.raises(ValueError, match=section):
        load_config(path)


def test_current_configuration_contains_only_used_timing_parameters():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config/integrated/national_demand.yaml")
    assert cfg["demand"]["service_year_lag_years"] == {
        "under_construction": {"minimum": 1, "central": 2},
        "planned": {"minimum": 2, "central": 4},
    }
    assert "existing_load_eligible" not in cfg["demand"]
    assert "terminal_demand_extension" not in cfg["model"]
