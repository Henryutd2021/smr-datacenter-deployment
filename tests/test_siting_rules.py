"""Rule evaluation, scenario composition and patch core-area logic on synthetic layers."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window

from smr_dc_learning.siting import grid as g
from smr_dc_learning.siting.distance import encode_distance
from smr_dc_learning.siting.layers import LayerInfo, update_manifest
from smr_dc_learning.siting.patches import build_patches, footprint_kernels
from smr_dc_learning.siting.rules import Rule, evaluate, load_rules
from smr_dc_learning.siting.scenarios import load_scenarios, run_scenario
from smr_dc_learning.siting.vectors import write_array

ROOT = Path(__file__).resolve().parents[1]


def make_layers(tmp_path):
    gr = g.Grid(g.NLCD_WKT, 0.0, 40 * 90.0, 90.0, 40, 60)
    layer_dir = tmp_path / "layers"
    layer_dir.mkdir()
    land = np.ones(gr.shape, np.uint8)
    land[:, :5] = 0  # sea
    valid = np.full(gr.shape, 9, np.uint8)
    water = np.zeros(gr.shape, np.uint8)
    water[10:15, 20:30] = 80  # a lake
    dist = np.full(gr.shape, 30_000.0)
    dist[:, 40:] = 50.0  # near a road
    pop = np.zeros((8, 12), np.uint64)  # 450 m grid
    pop[0:2, 0:3] = 100_000  # dense town in the NW
    for name, arr, nodata, scale in [("mask_conus", land, None, 90), ("nlcd_valid_n", valid, None, 90), ("frac_water", water, 255, 90),
                                     ("dist_road_primary", encode_distance(dist, 50_000), 65535, 90), ("pop_r10000", pop, None, 450)]:
        grd = gr if scale == 90 else gr.coarsen(5)
        write_array(layer_dir / f"{name}.tif", arr, grd, nodata=nodata)
        update_manifest(layer_dir, [LayerInfo(name, str(layer_dir / f"{name}.tif"), str(arr.dtype), "", nodata, [], "", scale_m=scale)])
    return gr, layer_dir


def test_rule_evaluate_and_density_threshold(tmp_path):
    gr, layer_dir = make_layers(tmp_path)
    manifest = json.loads((layer_dir / "layers_manifest.json").read_text())
    w = Window(0, 0, 60, 40)
    hit, unknown = evaluate(Rule("r", "hard_exclusion", "frac_water", ">=", 50), manifest, w, gr)
    assert hit[12, 25] and not hit[0, 0] and not unknown.any()
    rule = Rule("p", "screening_guidance", "pop_r10000", ">", density_per_km2=193.05, radius_m=10000)
    assert abs(rule.threshold() - 193.05 * math.pi * 100) < 1e-6
    hit, _ = evaluate(rule, manifest, w, gr)
    assert hit[0, 0] and not hit[39, 59]
    hit, unknown = evaluate(Rule("m", "info_only", "missing_layer", "==", 1), manifest, w, gr)
    assert unknown.all() and not hit.any()


def test_scenario_and_patches(tmp_path):
    gr, layer_dir = make_layers(tmp_path)
    rules = {"X_WATER": Rule("X_WATER", "hard_exclusion", "frac_water", ">=", 50, label="water"),
             "X_ROAD": Rule("X_ROAD", "fixed_setback", "dist_road_primary", "<", 100, label="road"),
             "X_POP": Rule("X_POP", "screening_guidance", "pop_r10000", ">", density_per_km2=193.05, radius_m=10000),
             "F_ROAD": Rule("F_ROAD", "info_only", "dist_road_primary", "<", 1000)}
    scen = {"exclusions": ["X_WATER", "X_ROAD", "X_POP"], "flags": ["F_ROAD"], "description": "t", "extends": None}
    res = run_scenario("T", scen, rules, gr, layer_dir, tmp_path / "scen", workers=2)
    land_cells = 40 * 55
    assert res["land_cells"] == land_cells
    excl = {r["id"]: r for r in res["exclusion_rules"]}
    assert excl["X_WATER"]["hit_km2"] == 50 * gr.cell_area_km2
    assert excl["X_ROAD"]["hit_km2"] == 40 * 20 * gr.cell_area_km2
    assert excl["X_POP"]["hit_km2"] > 0 and excl["X_POP"]["first_cause_km2"] <= excl["X_POP"]["hit_km2"]
    assert res["available_cells"] + res["excluded_cells"] == land_cells
    with rasterio.open(tmp_path / "scen" / "status_T.tif") as src:
        st = src.read(1)
    assert st[12, 25] == 1 and st[0, 0] == 2 and st[30, 10] == 0
    arche_cfg = tmp_path / "arche.yaml"
    arche_cfg.write_text(yaml.safe_dump({"archetypes": {"A": {"footprint_ha": {"compact": 0.5, "central": 8.0, "generous": 200.0}}}}))
    (layer_dir / "state_fips.tif").write_bytes(b"")  # not in manifest -> skipped by sampler
    summary = build_patches("T", gr, layer_dir, tmp_path / "scen", tmp_path / "patches", arche_cfg, workers=2, polygon_min_ha=1.0)
    df = pd.read_parquet(tmp_path / "patches" / "patches_T.parquet")
    assert summary["patches"] >= 1
    assert abs(summary["available_km2"] - res["available_cells"] * gr.cell_area_km2) < 1e-9
    assert df.area_ha.sum() <= res["available_cells"] * gr.cell_area_km2 * 100 + 1e-9
    assert (df["core_k1_ha"] == df.area_ha).all()
    big = df.sort_values("area_ha").iloc[-1]
    assert big["feasible__A__compact"] and big["feasible__A__central"]
    assert not big["feasible__A__generous"] or big.area_ha >= 200
    assert footprint_kernels({"A": {"footprint_ha": {"c": 0.5, "g": 200.0}}}, 90.0) == {1: 0.5, 16: 200.0}


def test_project_rules_and_scenarios_load():
    rules = load_rules(ROOT / "siting/config/rules.yaml")
    scen = load_scenarios(ROOT / "siting/config/scenarios.yaml")
    for s in scen.values():
        assert len(s["exclusions"]) <= 64 and len(s["flags"]) <= 64
        assert all(r in rules for r in s["exclusions"] + s["flags"])
        assert not set(s["exclusions"]) & set(s["flags"])
    assert "X_POP_R2K_500" in scen["S2_screen_strict"]["exclusions"]
    assert "X_AIRPORT_LONG_6096" in scen["S1_screen_moderate"]["flags"]
    assert "X_AIRPORT_LONG_6096" not in scen["S2_screen_strict"]["flags"]


def test_alaska_residence_setback_is_not_a_national_default_exclusion():
    """18 AAC 87.300 (823 m to the nearest residence) binds in Alaska only, and the CONUS grid has no Alaska cells:
    the default strict screen keeps the inherited 250 m rule and records 823 m as a flag."""
    scen = load_scenarios(ROOT / "siting/config/scenarios.yaml")
    s2 = scen["S2_screen_strict"]
    assert "X_RESIDENCE_823" not in s2["exclusions"]
    assert "X_RESIDENCE_823" in s2["flags"]
    assert "X_RESIDENCE_250" in s2["exclusions"]
    for name in ("S0_baseline_open", "S1_screen_moderate", "S3_state_gates", "S7_brownfield_redevelopment"):
        assert "X_RESIDENCE_823" not in scen[name]["exclusions"]


def test_structure_cells_from_centroids_and_large_footprints():
    from shapely.geometry import box

    from smr_dc_learning.siting.layers.structures import cells_from_frame

    gr = g.Grid(g.NLCD_WKT, 0.0, 40 * 90.0, 90.0, 40, 60)
    tr_inv = __import__("pyproj").Transformer.from_crs(gr.crs, "EPSG:4326", always_xy=True)
    xs, ys = np.array([45.0, 45.0, 10 * 90 + 45.0, -500.0]), np.array([40 * 90 - 45.0, 40 * 90 - 45.0, 40 * 90 - 5 * 90 - 45.0, 100.0])
    lon, lat = tr_inv.transform(xs, ys)
    occ = np.array(["Residential", "Commercial", "Residential", "Residential"])  # last point falls outside the grid
    big = [box(20 * 90 + 1, 40 * 90 - 4 * 90 + 1, 22 * 90 - 1, 40 * 90 - 2 * 90 - 1)]  # 2 x 2 cells at rows 2-3, cols 20-21
    any_idx, res_idx = cells_from_frame(gr, occ, lon, lat, big, np.array([False]))
    assert set(any_idx.tolist()) == {0, 5 * 60 + 10, 2 * 60 + 20, 2 * 60 + 21, 3 * 60 + 20, 3 * 60 + 21}
    assert set(res_idx.tolist()) == {0, 5 * 60 + 10}
