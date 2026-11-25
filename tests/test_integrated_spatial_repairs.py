"""Scenario-local land budgets and canonical physical plants."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from smr_dc_learning.integrated import candidates, runner

ROOT = Path(__file__).resolve().parents[1]
S0 = "S0_baseline_open"
S2 = "S2_screen_strict"


def land(label=1, area=120.0, modules=24, available=True):
    return dict(patch_label=label, physical_land_id=f"patch-{S2}-{label}", patch_area_ha=area,
                compact_core_ha_by_archetype={"IPWR77_6pack": min(area, modules * 26.0 / 6)},
                max_modules_by_archetype={"ipwr77": modules}, capacity_count_basis=candidates.MODULE_CAPACITY_BASIS, available=available,
                area_known=True, area_assumed=False, area_basis="screened_connected_patch")


def site(site_id="patch-a", payload=None, site_type="siting_patch"):
    return dict(site_id=site_id, site_type=site_type, site_class="main", state_gate_class=0,
                earliest_order_year=2033, source_scenario=S0, patch_area_ha=4720.68,
                compact_core_ha_by_archetype=json.dumps({"IPWR77_6pack": 3888.81}),
                max_modules_by_archetype=json.dumps({"ipwr77": 24}), capacity_count_basis=candidates.MODULE_CAPACITY_BASIS,
                scenario_land_attributes=json.dumps(payload if payload is not None else {S2: land()}),
                **{f"available__{S2}": True, f"available__{S0}": True})


def select(rows, designs=("ipwr77",), scenario=S2):
    params = SimpleNamespace(cfg={}, designs={name: None for name in designs})
    cfg = {"candidates": {"patches": {"scenario": S2}}}
    return runner.select_sites(cfg, pd.DataFrame(rows), params, scenario)


def test_target_scenario_replaces_area_core_and_module_limits_together():
    row = site(payload={S0: land(area=4720.68), S2: land(area=26.0, modules=6)})
    result = select([row]).iloc[0]
    assert result.patch_area_ha == pytest.approx(26.0)
    assert json.loads(result.compact_core_ha_by_archetype)["IPWR77_6pack"] == 26.0
    assert json.loads(result.max_modules_by_archetype) == {"ipwr77": 6}
    assert select([site(payload={S2: land(modules=0, available=False)})]).empty


def test_target_scenario_missing_metadata_fails_closed_despite_point_flag():
    assert select([site(payload={S0: land()})]).empty


def test_scenario_exclusion_applies_to_plants_too():
    row = site("plant-3251", {S2: land(available=False)}, "existing_nuclear")
    assert select([row]).empty


def test_one_deterministic_representation_per_containing_patch_including_plants():
    rows = [site("patch-b"), site("patch-a"), site("plant-3251", site_type="existing_nuclear")]
    chosen = select(rows)
    shuffled = select(list(reversed(rows)))
    assert len(chosen) == 1
    assert chosen.site_id.tolist() == shuffled.site_id.tolist()
    assert json.loads(chosen.iloc[0].max_modules_by_archetype)["ipwr77"] == 24


def test_duplicate_land_does_not_hide_a_distinct_connected_patch():
    rows = [site("patch-a"), site("patch-b"), site("patch-c", {S2: land(label=2)})]
    assert len(select(rows)) == 2


def test_target_scenario_can_promote_an_old_micro_class_to_active_module_site():
    row = site(payload={S0: land(modules=0), S2: land(modules=6)})
    row["site_class"] = "micro"
    assert select([row]).site_id.tolist() == ["patch-a"]


def test_legacy_point_flags_require_rebuild():
    row = site()
    del row["scenario_land_attributes"]
    with pytest.raises(ValueError, match="rebuild"):
        select([row])


def test_plant_classes_share_one_eia_entity_without_summing_intertie():
    columns = ["Plant Code", "Plant Name", "State", "County", "Latitude", "Longitude", "Balancing Authority Code",
               "Name of Water Source", "Ash Impoundment?", "Grid Voltage (kV)", "op_mw_nuclear", "op_mw_coal",
               "retired_mw_coal", "op_mw_total", "retired_mw_total", "coal_planned_retirement_year"]
    raw = pd.DataFrame([[3251, "H B Robinson", "SC", "Darlington", 34.4017, -80.1589, "CPLW", "Lake", "N", 230,
                         768.6, 0.0, 222.9, 768.6, 222.9, np.nan]], columns=columns)
    cfg = dict(plants={"existing_nuclear": {"min_op_mw_nuclear": 1}, "retired_coal": {"min_retired_mw_coal": 50},
                       "operating_coal_retiring": {"min_op_mw_coal": 50, "requires_planned_retirement": True}})
    result = candidates.plant_sites(raw, cfg)
    assert len(result) == 1
    row = result.iloc[0]
    assert row.site_id == "plant-3251" and row.physical_site_id == "eia-3251"
    assert row.plant_mw_intertie == pytest.approx(415.05)
    assert set(json.loads(row.plant_use_classes)) == {"existing_nuclear", "retired_coal"}


@pytest.fixture
def tiny_patch_sources(tmp_path):
    folder = tmp_path / "patches"
    folder.mkdir()
    labels = np.array([[1, 1, 2, 3, 0]], dtype=np.int32)
    with rasterio.open(folder / f"labels_{S2}.tif", "w", driver="GTiff", height=1, width=5, count=1,
                       dtype="int32", nodata=0, crs="EPSG:5070", transform=from_origin(0, 90, 90, 90)) as raster:
        raster.write(labels, 1)
    pd.DataFrame([dict(label=1, area_ha=28.0, core_k6_ha=26.0),
                  dict(label=2, area_ha=0.0, core_k6_ha=0.0)]).to_parquet(folder / f"patches_{S2}.parquet")
    points = pd.DataFrame(dict(site_id=[f"s{i}" for i in range(5)], x_albers=[45, 135, 225, 315, 405], y_albers=[45] * 5))
    ccfg = dict(archetype_map={"ipwr77": "IPWR77_6pack"}, footprint_scenario="central",
                max_modules_per_site={"ipwr77": 24}, plant_site_default_area_ha={"existing_nuclear": 60})
    archetypes = {"IPWR77_6pack": {"modules": 6, "footprint_ha": {"central": 26.0}}}
    return tmp_path, points, ccfg, archetypes


def test_connected_patch_lookup_preserves_known_small_and_zero_areas(tiny_patch_sources):
    folder, points, cfg, archetypes = tiny_patch_sources
    assert hasattr(candidates, "scenario_land_at_points"), "Need target-scenario connected-patch lookup"
    records = candidates.scenario_land_at_points(points, folder, S2, cfg, archetypes)
    assert records[0]["patch_area_ha"] == pytest.approx(28.0)
    assert records[0]["max_modules_by_archetype"] == {"ipwr77": 6}
    assert records[0]["physical_land_id"] == records[1]["physical_land_id"]
    assert records[2]["area_known"] and records[2]["patch_area_ha"] == 0.0
    assert not records[2]["available"] and not records[2]["area_assumed"]


def test_missing_label_metadata_and_excluded_cells_have_no_capacity(tiny_patch_sources):
    folder, points, cfg, archetypes = tiny_patch_sources
    assert hasattr(candidates, "scenario_land_at_points"), "Need target-scenario connected-patch lookup"
    records = candidates.scenario_land_at_points(points, folder, S2, cfg, archetypes)
    for record in records[3:]:
        assert not record["available"]
        assert record["max_modules_by_archetype"] == {"ipwr77": 0}
        assert record["patch_area_ha"] == 0.0 and not record["area_assumed"]
    assert records[3]["area_basis"] == "missing_patch_metadata"
    assert records[4]["area_basis"] == "excluded_by_scenario"
