"""Only explicitly tagged individual-module site capacities may enter the planner."""
import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from smr_dc_learning.integrated import candidates

MODULE_BASIS = "ipwr77_modules_v2"
SCENARIO = "S2_screen_strict"


def test_current_module_capacity_is_preserved_without_rescaling():
    original = pd.DataFrame([dict(site_id="a", max_modules_by_archetype='{"ipwr77": 4}', capacity_count_basis=MODULE_BASIS)])
    normalized = candidates.normalize_module_capacities(original)
    assert json.loads(normalized.iloc[0].max_modules_by_archetype) == {"ipwr77": 4}
    pd.testing.assert_frame_equal(candidates.normalize_module_capacities(normalized), normalized)
    assert json.loads(original.iloc[0].max_modules_by_archetype)["ipwr77"] == 4


def test_scenario_switch_keeps_explicit_current_module_counts():
    def record(count):
        return dict(max_modules_by_archetype={"ipwr77": count}, capacity_count_basis=MODULE_BASIS, available=True, area_known=True,
                    physical_land_id=f"patch-{count}", patch_area_ha=52.0)
    original = pd.DataFrame([dict(max_modules_by_archetype='{"ipwr77": 12}', capacity_count_basis=MODULE_BASIS,
                                 scenario_land_attributes=json.dumps({"loose": record(12), "strict": record(6)}))])
    first = candidates.resolve_scenario_land(original, "loose")
    assert json.loads(first.iloc[0].max_modules_by_archetype) == {"ipwr77": 12}
    second = candidates.resolve_scenario_land(first, "strict")
    assert json.loads(second.iloc[0].max_modules_by_archetype) == {"ipwr77": 6}
    third = candidates.resolve_scenario_land(second, "loose")
    assert json.loads(third.iloc[0].max_modules_by_archetype) == {"ipwr77": 12}
    assert all(r["capacity_count_basis"] == MODULE_BASIS
               for r in json.loads(third.iloc[0].scenario_land_attributes).values())


def test_mixed_legacy_and_current_tables_require_rebuilding():
    sites = pd.DataFrame([
        dict(max_modules_by_archetype={"ipwr77": 2}),
        dict(max_modules_by_archetype={"ipwr77": 3}, capacity_count_basis=MODULE_BASIS),
    ])
    with pytest.raises(ValueError, match="rebuild"):
        candidates.normalize_module_capacities(sites)


@pytest.mark.parametrize("basis", [None, "deployment_packs_v1", "reactors", "packs_v9"])
def test_unknown_capacity_units_are_not_silently_reinterpreted(basis):
    sites = pd.DataFrame([dict(max_modules_by_archetype={"ipwr77": 2}, capacity_count_basis=basis)])
    with pytest.raises(ValueError, match="capacity_count_basis"):
        candidates.normalize_module_capacities(sites)


@pytest.mark.parametrize("basis", [None, "deployment_packs_v1"])
def test_scenario_records_require_their_own_current_capacity_marker(basis):
    record = dict(max_modules_by_archetype={"ipwr77": 2}, capacity_count_basis=basis)
    sites = pd.DataFrame([dict(max_modules_by_archetype={"ipwr77": 2}, capacity_count_basis=MODULE_BASIS,
                               scenario_land_attributes=json.dumps({SCENARIO: record}))])
    with pytest.raises(ValueError, match="rebuild"):
        candidates.normalize_module_capacities(sites)


@pytest.mark.parametrize("count", [-1, 1.5, float("nan")])
def test_invalid_module_capacity_cannot_be_truncated_or_inflated(count):
    sites = pd.DataFrame([dict(max_modules_by_archetype={"ipwr77": count}, capacity_count_basis=MODULE_BASIS)])
    with pytest.raises(ValueError, match="capacity"):
        candidates.normalize_module_capacities(sites)


@pytest.mark.parametrize("footprint,modules,core,cap,expected", [
    (26.0, 6, 60.0, 24, 12),
    (26.0, 6, 60.0, 9, 9),
    (26.0, 6, 25.0, 24, 0),
    (5.0, 1, 19.0, 24, 3),
])
def test_fresh_land_builder_uses_footprint_unit_then_caps_individual_modules(
        tmp_path, footprint, modules, core, cap, expected):
    folder = tmp_path / "patches"
    folder.mkdir()
    with rasterio.open(folder / f"labels_{SCENARIO}.tif", "w", driver="GTiff", height=1, width=1,
                       count=1, dtype="int32", nodata=0, crs="EPSG:5070", transform=from_origin(0, 90, 90, 90)) as raster:
        raster.write(np.array([[1]], dtype=np.int32), 1)
    kernel = candidates.footprint_kernel(footprint)
    pd.DataFrame([dict(label=1, area_ha=100.0, **{f"core_k{kernel}_ha": core})]).to_parquet(
        folder / f"patches_{SCENARIO}.parquet")
    points = pd.DataFrame(dict(x_albers=[45], y_albers=[45]))
    cfg = dict(archetype_map={"ipwr77": "test_geometry"}, footprint_scenario="central",
               max_modules_per_site={"ipwr77": cap})
    archetypes = {"test_geometry": dict(modules=modules, footprint_ha={"central": footprint})}
    record = candidates.scenario_land_at_points(points, tmp_path, SCENARIO, cfg, archetypes)[0]
    assert record["max_modules_by_archetype"] == {"ipwr77": expected}
    assert record["capacity_count_basis"] == MODULE_BASIS
    assert record["available"] == (expected > 0)


def test_removed_legacy_config_cap_requires_individual_module_setting():
    with pytest.raises(ValueError, match="max_packs_per_site"):
        candidates._module_cap("ipwr77", {"max_packs_per_site": {"ipwr77": 4}})
