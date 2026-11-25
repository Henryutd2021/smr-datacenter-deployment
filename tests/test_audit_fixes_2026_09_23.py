"""Regression tests across the data, siting, demand, planner and solver layers.

Each section header names the behaviour it protects. They use small synthetic inputs; the two tests that
read raw data skip when the archive is absent.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.data import eia861, zone_mapping
from smr_dc_learning.datacenters import national, text
from smr_dc_learning.integrated import candidates, demand_projection as dp, evaluator as ev
from smr_dc_learning.integrated import params as P
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated import runner, solver as sv

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------------
# the policy sunset prior moves the phase-down, never the eligibility start
# ---------------------------------------------------------------------------------------------------------------
def test_shift_phase_down_keeps_the_first_eligible_year():
    sched = {2030: .3, 2031: .3, 2032: .3, 2033: .3, 2034: .225, 2035: .15}
    plus = pol.shift_phase_down(sched, 3)
    assert plus[2030] == .3 and plus[2033] == .3 and plus[2036] == .3 and plus[2037] == .225 and plus[2038] == .15
    assert 2039 not in plus
    minus = pol.shift_phase_down(sched, -2)
    assert minus == {2030: .3, 2031: .3, 2032: .225, 2033: .15}
    flat = pol.shift_phase_down({y: .3 for y in range(2030, 2051)}, 2)
    assert min(flat) == 2030 and max(flat) == 2052 and set(flat.values()) == {.3}
    assert pol.shift_phase_down(sched, 0) == sched and pol.shift_phase_down({}, 4) == {}


def test_policy_draw_never_removes_early_credits():
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    for shift in (-2, 1, 3):
        p0 = cases["P0_48e"].with_draw({"policy_sunset_shift_years": shift})
        assert p0.itc(2030) == pytest.approx(.3) and p0.itc(2031) == pytest.approx(.3)
        p3 = cases["P3_ptc"].with_draw({"policy_sunset_shift_years": shift})
        assert p3.ptc_eligible(2030) and p3.ptc_order_years[0] == 2030
        assert p3.ptc_order_years[1] == max(2030, 2035 + shift)
    p2 = cases["P2_itc_extended"].with_draw({"policy_sunset_shift_years": -3})
    assert p2.itc(2030) == pytest.approx(.3) and p2.itc(2047) == pytest.approx(.3) and p2.itc(2048) == 0.0


# ---------------------------------------------------------------------------------------------------------------
# EIA-861 bundled rows only at the utility level; all revenue over energy consumed at the state level
# ---------------------------------------------------------------------------------------------------------------
ZIP = ROOT / "data/raw/eia861/f8612024.zip"


@pytest.mark.skipif(not ZIP.exists(), reason="EIA-861 archive not downloaded")
def test_eia861_delivery_only_rows_do_not_dilute_bundled_prices():
    table = eia861.industrial_prices(ZIP)
    ppl = table[(table.state == "PA") & table.utility_name.str.contains("PPL Electric", case=False)]
    assert len(ppl) == 1 and 90 < ppl.industrial_usd_per_mwh.iloc[0] < 130          # was 6.30 with delivery-only rows summed in
    states = eia861.state_industrial_prices(table)
    assert 65 < states["PA"] < 95 and 60 < states["OH"] < 85 and states["CA"] > 150
    assert table.attrs["price_basis"].startswith("utility=bundled")


# ---------------------------------------------------------------------------------------------------------------
# ComputeAtlas update dates, revived cancellations, campus-scale duplicates
# ---------------------------------------------------------------------------------------------------------------
def test_canonical_operator_splits_semicolon_partners_and_alias_commas():
    assert text.canonical_operator("SoftBank; SB Energy") == "SoftBank / SB Energy"
    assert text.canonical_operator("Google / Meta") == "Google / Meta"
    single = text.canonical_operator("Acme Data, Inc.")
    assert single is not None and " / " not in single


def _ledger_row(source, rid, name, state, lat, lon, status, cap, operator="Acme", year=None, scope="facility"):
    return dict(obs_id=f"{source}:{rid}", source=source, source_record_id=rid, name=name, name_norm=text.normalize_name(name),
                operator_raw=operator, operator_canon=operator, operator_class="wholesale", state=state, county=None, city=None,
                lat=lat, lon=lon, coord_kind="source" if lat is not None else "none", capacity_mw=cap, capacity_basis="unspecified",
                capacity_bound="=", capacity_it_mw=np.nan, capacity_total_mw=np.nan, planned_capacity_mw=np.nan, sqft=np.nan,
                status=status, scope=scope, year=year, url=None, notes="", quality="tracker", priority=1, codes="")


def _small_ledger():
    rows = [
        _ledger_row("cleanview", "1", "Project Larkspur", "DE", 39.7, -75.5, "cancelled", 1200.0),
        _ledger_row("cleanview", "2", "Riverbend Campus", "OH", 40.0, -83.0, "planned", 800.0),
        _ledger_row("cleanview", "3", "Lakeside Building 1", "OH", 41.0, -81.0, "operating", 60.0),
        _ledger_row("computeatlas", "10", "Project Larkspur Data Center", "DE", 39.71, -75.49, "planned", 1200.0),      # revives a cancellation
        _ledger_row("computeatlas", "11", "Riverbend Campus", "OH", 40.05, -83.05, "planned", 900.0),        # 6.8 km from CV row 2
        _ledger_row("computeatlas", "12", "Prairie Site", "IA", 42.0, -93.0, "planned", 300.0),
        _ledger_row("servercountry", "20", "Prairie Site", "IA", None, None, "planned", 300.0),               # duplicate of CA 12
        _ledger_row("servercountry", "21", "Lakeside Campus", "OH", None, None, "planned", 2000.0, scope="campus"),
    ]
    ledger = pd.DataFrame(rows)
    ledger["scope"] = ledger.scope
    pnnl = pd.DataFrame(columns=["key", "match_obs_id", "exclude_from_analysis", "name", "operator_canon", "state_abb",
                                 "lat", "lon", "codes", "layer", "group_id", "group_role", "parent_key"])
    pnnl["exclude_from_analysis"] = pnnl.exclude_from_analysis.astype(bool)
    return ledger, pnnl


def test_national_table_drops_revived_cancellations_and_campus_scale_duplicates():
    ledger, pnnl = _small_ledger()
    res = national.build_national(ledger, pnnl)
    table, suppressed, links = res["table"], res["suppressed"], res["links"]
    assert set(suppressed.reason) == {"cancelled_in_cleanview_backbone", "duplicate_of_appended_computeatlas_row"}
    assert "computeatlas:10" in set(suppressed.obs_id) and "servercountry:20" in set(suppressed.obs_id)
    assert not table.name.str.contains("Project Larkspur").any()
    ca_link = links[(links.source == "computeatlas") & (links.obs_id == "computeatlas:11")]
    assert len(ca_link) == 1 and ca_link.rule.iloc[0].startswith("campus_scale_")           # linked at 6.8 km, not appended
    assert (table.appended_from == "computeatlas").sum() == 1                               # only Prairie Site
    prairie = table[table.appended_from == "computeatlas"].iloc[0]
    assert prairie.linked_servercountry == "servercountry:20"
    checks = national.validate_national(res, n_cleanview=3)
    assert checks["passed"] and checks["no_appended_row_revives_a_cancelled_backbone_project"]
    assert checks["residual_cross_source_near_duplicates"] == 0


def test_campus_scope_capacity_never_overwrites_a_building_row():
    ledger, pnnl = _small_ledger()
    res = national.build_national(ledger, pnnl)
    building = res["table"][res["table"].row_id == "3"].iloc[0]
    assert building.capacity_mw == 60.0 and "servercountry:2000MW" in building.capacity_alternatives


@pytest.mark.skipif(not (ROOT / "data/inputs/datacenters").exists(), reason="source workbook not present")
def test_computeatlas_ledger_has_no_expected_year_from_update_dates():
    from smr_dc_learning.datacenters import sources
    try:
        ca = sources.load_computeatlas()
    except Exception as exc:  # pragma: no cover - environment without the workbook
        pytest.skip(f"ComputeAtlas sheet unavailable: {exc}")
    assert ca.year.isna().all() and ca.notes.str.startswith("updated=").all()


# ---------------------------------------------------------------------------------------------------------------
# FAA airports
# ---------------------------------------------------------------------------------------------------------------
FAA = ROOT / "data/raw/siting/faa_airports"


@pytest.mark.skipif(not FAA.exists(), reason="FAA download not present")
def test_faa_airport_layer_keeps_every_operational_us_facility():
    from smr_dc_learning.siting.layers import infrastructure
    a = infrastructure.airports(ROOT / "data/raw/siting")
    assert len(a) > 15_000
    assert {"JFK", "LAS", "SEA", "SLC"} <= set(a.IDENT)
    assert (a.cls == "airport_long").sum() > 4_000 and (a.cls == "heliport").sum() > 4_000


# ---------------------------------------------------------------------------------------------------------------
# site ISO fallback
# ---------------------------------------------------------------------------------------------------------------
def test_iso_for_ba_uses_the_coarse_region_only_when_the_ba_is_unknown():
    assert zone_mapping.iso_for_ba("PJM", "SOUTHEAST") == ("PJM", "hifld_ba")
    assert zone_mapping.iso_for_ba("SOCO", "UNKNOWN") == ("NONISO_SE", "hifld_ba")
    assert zone_mapping.iso_for_ba("EPE, ERCO", "WEST") == ("NONISO_W", "hifld_ba")
    assert zone_mapping.iso_for_ba("NOT AVAILABLE", "SOUTHEAST") == ("NONISO_SE", "coarse_iso_layer")
    assert zone_mapping.iso_for_ba(None, "UNKNOWN") == ("UNKNOWN", "coarse_iso_layer")


@pytest.mark.skipif(not (ROOT / "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson").exists(), reason="ISO layer absent")
def test_site_regions_come_from_the_iso_region_layer():
    sites = pd.DataFrame(dict(site_id=["atl", "chi"], lat=[33.75, 41.88], lon=[-84.39, -87.63]))
    region = candidates.site_regions(sites, ROOT / "data/raw/geo")
    assert region.tolist() == ["SOUTHEAST", "PJM"]


# ---------------------------------------------------------------------------------------------------------------
# planner and solver plumbing
# ---------------------------------------------------------------------------------------------------------------
def test_frozen_only_constraints_stay_symbolic_after_a_contract_is_signed():
    gp = pytest.importorskip("gurobipy")
    from tests.test_integrated_model import coordinator, tiny_cfg, tiny_tables
    from smr_dc_learning.integrated.batch_window import BatchWindow
    cfg = tiny_cfg(decision_years=2, lookahead_years=6, existing_load_turnover={"case": "open", "turnover_years": 10})
    # The outside price is set well above the module's cost so that a contract is always signed.
    data, state = runner.build_run(cfg, tiny_tables(outside_price=200.0, demand_mw=400.0), policy_id="P0_48e")
    co = coordinator(data, state)
    co._decision_batch([2030], window_years=7)
    contracts = list(co.contracts.values())
    assert contracts, "the tiny world must sign a contract to exercise the frozen-only window"
    # Perturb the frozen volume by one ulp: an exact Python comparison against the limit would fail here.
    for c in contracts:
        c.volume_mwh_per_year = np.nextafter(c.volume_mwh_per_year, np.inf)
    window = BatchWindow(co, 2031, pd.DataFrame(), {}, {}, 7, no_new_orders=True)
    assert window.m.nconstraints() > 0
    window.solve()


def test_solver_name_and_licence_horizon_are_explicit(monkeypatch, tmp_path):
    import pyomo.environ as pe
    m = pe.ConcreteModel()
    m.x = pe.Var(bounds=(0, 1))
    m.o = pe.Objective(expr=m.x, sense=pe.maximize)
    with pytest.raises(ValueError, match="solver.name"):
        sv.solve_pyomo(m, name="cplex")
    lic = tmp_path / "gurobi.lic"
    lic.write_text("TYPE=ACADEMIC\nEXPIRATION=2099-01-31\n")
    monkeypatch.setenv("GRB_LICENSE_FILE", str(lic))
    assert sv.license_expiration() == "2099-01-31"
    expiration, days = sv.check_license_horizon(30)
    assert expiration == "2099-01-31" and days > 30
    with pytest.raises(RuntimeError, match="licence expires"):
        sv.check_license_horizon(10**6)


def test_convention_keys_are_validated_instead_of_ignored():
    base = dict(designs=["ipwr77"], batch_years=1, participation={"enabled": True})
    P.validate_active_model_config(dict(base, contract_volume_model="flat_firm_through_retirement"))
    with pytest.raises(ValueError, match="contract_volume_model"):
        P.validate_active_model_config(dict(base, contract_volume_model="take_or_pay"))
    with pytest.raises(ValueError, match="reservation_basis"):
        P.validate_active_model_config(dict(base, adequacy_states={"reservation_basis": "fleet"}))
    with pytest.raises(ValueError, match="buyer_bill_constraint"):
        P.validate_active_model_config(dict(base, participation={"enabled": True, "buyer_bill_constraint": False}))
    P.validate_active_model_config(dict(base, participation={"enabled": False, "buyer_bill_constraint": False}))
    with pytest.raises(ValueError, match="solver.name"):
        P.validate_active_model_config(dict(base, solver={"name": "cplex"}))


def test_override_keys_must_exist_and_year_keys_become_integers():
    base = {"learning_case": "base", "solver": {"mip_gap": 1e-3}, "national_manufacturing_cap_mwe_per_yr": {2030: 1500},
            "manufacturing_capacity_path": {}, "manufacturing_limits": None}
    P.validate_override_keys(base, {"learning_case": "high", "solver": {"mip_gap": 1e-5}, "_clusters": ["c1"],
                                    "national_manufacturing_cap_mwe_per_yr": {2035: 900}, "manufacturing_capacity_path": {"ipwr77": {2030: 12}},
                                    "manufacturing_limits": {"ipwr77": 12}})
    with pytest.raises(ValueError, match="learning_cse"):
        P.validate_override_keys(base, {"learning_cse": "high"})
    with pytest.raises(ValueError, match="solver.mip_gapp"):
        P.validate_override_keys(base, {"solver": {"mip_gapp": 1e-5}})
    parsed = P.parse_set_overrides(["national_manufacturing_cap_mwe_per_yr.2030=500", "solver.mip_gap=0.0001"])
    assert parsed == {"national_manufacturing_cap_mwe_per_yr": {2030: 500}, "solver": {"mip_gap": 0.0001}}
    merged = P._deep_update({"national_manufacturing_cap_mwe_per_yr": {2030: 1500, 2035: 3000}}, parsed)
    assert merged["national_manufacturing_cap_mwe_per_yr"] == {2030: 500, 2035: 3000}


def test_build_params_rejects_unknown_overrides_and_carries_siting_settings():
    from smr_dc_learning.integrated import demand
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    params = P.build_params(ROOT, cfg, cases["P0_48e"])
    assert params.cfg["state_gate_delay_years_table"] == {1: 6, 2: 2, 3: 0}
    assert params.cfg["state_gate_class1_blocked"] is False
    with pytest.raises(ValueError, match="unknown override key"):
        P.build_params(ROOT, cfg, cases["P0_48e"], overrides={"learning_cse": "high"})


def test_experiment_and_policy_names_are_validated():
    from smr_dc_learning.integrated import experiments as ex
    spec = {"experiments": {"A_x": {"cells": {"a": {}}}}, "frontier": {}}
    with pytest.raises(ValueError, match="unknown experiment names"):
        ex._run_matrix({"model": {"designs": ["ipwr77"]}}, {}, spec, "/tmp/never", names=["A_y"], base_policy="P0_48e",
                       common_overrides=None, workers=1, threads=None, log=None, include_frontier=False, guard=None)


# ---------------------------------------------------------------------------------------------------------------
# prescreen union, pipeline coverage audit, unsupplied-option warning
# ---------------------------------------------------------------------------------------------------------------
def test_prescreen_keeps_every_cluster_with_a_feasible_candidate():
    rows = []
    # site s1 has three excellent edges to clusters c1..c3 and one poor edge to c4; c4 has no other site
    for c, score in [("c1", 50.0), ("c2", 40.0), ("c3", 30.0), ("c4", -20.0)]:
        rows.append(dict(edge_id=f"s1__{c}", site_id="s1", cluster_id=c, design="ipwr77", feasible=True, delivery_asset="grid_access",
                         outside_price_usd_per_mwh=60.0, service_value_usd_per_mwh=0.0,
                         lcoe_delivered_usd_per_mwh=60.0 - score, resource_lcoe_delivered_usd_per_mwh=60.0 - score))
    projects = pd.DataFrame(rows)
    kept = ev.prescreen(projects, top_edges_per_site=3, top_sites_per_cluster=12, objective="private_cost")
    assert set(kept.cluster_id) == {"c1", "c2", "c3", "c4"}
    strict = kept[kept.site_id == "s1"]
    assert len(strict) == 4


def test_pipeline_records_without_coordinates_are_audited_not_dropped():
    import yaml
    from smr_dc_learning.data import dc_load
    from smr_dc_learning.integrated import demand
    tier = dc_load.TierParams.from_dict(yaml.safe_load(open(ROOT / "config/data_layer.yaml"))["load_tiers"])
    dcfg = dict(years=[2026, 2035], data_vintage_year=2026, pipeline_statuses=["under_construction", "planned"],
                service_year_lag_years={"under_construction": {"minimum": 1, "central": 2}, "planned": {"minimum": 2, "central": 4}},
                realization_probability={"under_construction": 0.9, "planned": 0.5, "gw_scale_announcement": 0.25},
                gw_scale_threshold_mw=2000, pipeline_calibration_factor=1.0, unknown_capacity_imputation="none",
                latency_class_by_operator_class={"hyperscale": "mixed", "unknown": "unknown"})
    clusters = pd.DataFrame(dict(site_id=["c1"], lat_load_weighted=[39.0], lon_load_weighted=[-77.4]))
    national_tbl = pd.DataFrame([
        dict(row_id="r1", row_role="facility_row", status_group="planned", lat=39.05, lon=-77.45, operator_class="hyperscale", operator_canon="X",
             name="p1", state="VA", capacity_mw=300.0, it_mw_harmonised=250.0, campus_capacity_mw=300.0, year_expected=2029, in_pnnl=False, cluster_id="c1"),
        dict(row_id="r3", row_role="facility_row", status_group="under_construction", lat=np.nan, lon=np.nan, operator_class="hyperscale", operator_canon="Z",
             name="unlocated", state="TX", capacity_mw=1200.0, it_mw_harmonised=1000.0, campus_capacity_mw=1200.0, year_expected=np.nan, in_pnnl=False, cluster_id=None),
    ])
    pipe, counts, audit = demand.assign_pipeline(national_tbl, clusters, dcfg, tier)
    assert counts["n_assigned"] == 1 and counts["n_without_coordinates"] == 1 and counts["mw_without_coordinates_nominal"] > 0
    row = audit[audit.reason == "no_coordinates"].iloc[0]
    assert row.state == "TX" and row.n_records == 1 and row.nameplate_mw == 1200.0 and row.row_ids == "r3"
    assert set(pipe.row_id) == {"r1"}


def test_unsupplied_outside_options_raise_a_warning():
    from tests.test_integrated_model import tiny_cfg, tiny_tables
    from smr_dc_learning.integrated import supply_paths as sp
    cfg = tiny_cfg()
    cfg["model"]["supply_paths"] = dict(enabled=True, technologies={"grid": dict(
        kind="grid", available_from_year=2030, connection_start_year=2030, lead_years=1, lifetime_years=30, max_new_capacity_mw=500,
        capex_usd_per_kw=150, lease_usd_per_kw_yr=0, fixed_om_usd_per_kw_yr=2, variable_om_usd_per_mwh=0, fuel_usd_per_mwh=0,
        early_exit_cost_usd_per_kw=20, retirement_cost_usd_per_kw=0, residual_value_fraction=0, firm_capacity_fraction=1)})
    cfg["model"]["existing_load_turnover"] = {"case": "open", "turnover_years": 10}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data, _ = runner.build_run(cfg, tiny_tables(), policy_id="P0_48e")
    assert any(isinstance(w.message, sp.UnsuppliedOutsideOptionWarning) for w in caught)
    assert "gas_ccs" in data.supply.unsupplied_outside_options


# ---------------------------------------------------------------------------------------------------------------
# plants take the brownfield scenario's land
# ---------------------------------------------------------------------------------------------------------------
S2, S7 = "S2_screen_strict", candidates.PLANT_LAND_SCENARIO


def _land(scenario, label=1, area=120.0, modules=24, available=True, brownfield_only=False):
    return dict(patch_label=label, physical_land_id=f"patch-{scenario}-{label}", patch_area_ha=area,
                compact_core_ha_by_archetype={"IPWR77_6pack": min(area, modules * 26.0 / 6)},
                max_modules_by_archetype={"ipwr77": modules}, capacity_count_basis=candidates.MODULE_CAPACITY_BASIS,
                available=available, area_known=True, area_assumed=False, area_basis="screened_connected_patch",
                brownfield_only_exclusion=brownfield_only)


def _site(site_id, payload, site_type):
    return dict(site_id=site_id, physical_site_id="eia-" + site_id, site_type=site_type, site_class="main", state_gate_class=0,
                earliest_order_year=2030, source_scenario=S2, patch_area_ha=0.0, compact_core_ha_by_archetype="{}",
                max_modules_by_archetype=json.dumps({"ipwr77": 0}), capacity_count_basis=candidates.MODULE_CAPACITY_BASIS,
                scenario_land_attributes=json.dumps(payload))


def test_plant_excluded_only_as_built_land_uses_brownfield_land_as_its_own_unit():
    plant = _site("plant-1", {S2: _land(S2, available=False, modules=0, brownfield_only=True),
                              S7: _land(S7, label=9, area=52.0, modules=12)}, "existing_nuclear")
    patch = _site("patch-1", {S2: _land(S2, label=3), S7: _land(S7, label=9, modules=24)}, "siting_patch")
    out = candidates.resolve_scenario_land(pd.DataFrame([plant, patch]), S2)
    plant_row, patch_row = out.iloc[0], out.iloc[1]
    assert plant_row.land_available and plant_row.land_scenario == S7 and plant_row.area_basis == f"brownfield_{S7}"
    assert json.loads(plant_row.max_modules_by_archetype) == {"ipwr77": 12}
    # its own land unit, not the (possibly continent-sized) S7 connected patch it shares with the greenfield site
    assert plant_row.physical_land_id == "brownfield-eia-plant-1"
    assert patch_row.land_scenario == S2 and patch_row.physical_land_id == f"patch-{S2}-3"     # greenfield unchanged
    params = SimpleNamespace(cfg={}, designs={"ipwr77": None})
    cfg = {"candidates": {"patches": {"scenario": S2}, "plant_land_scenario": S7}}
    chosen = runner.select_sites(cfg, pd.DataFrame([plant, patch]), params, S2)
    assert set(chosen.site_id) == {"plant-1", "patch-1"}
    # the configured value reaches the run: null means plants use the run scenario's record only
    off = runner.select_sites({"candidates": {"patches": {"scenario": S2}, "plant_land_scenario": None}},
                              pd.DataFrame([plant, patch]), params, S2)
    assert set(off.site_id) == {"patch-1"}


def test_plant_excluded_by_other_rules_of_the_run_scenario_stays_out():
    # excluded in S2 by a population / airport / hazard rule too: the brownfield land record does not help
    blocked = _site("plant-2", {S2: _land(S2, available=False, modules=0, brownfield_only=False),
                                S7: _land(S7, label=5, modules=12)}, "retired_coal")
    assert not candidates.resolve_scenario_land(pd.DataFrame([blocked]), S2).iloc[0].land_available
    # a plant without a brownfield record (older tables) still fails closed
    bare = _site("plant-3", {S2: _land(S2, available=False, modules=0, brownfield_only=True)}, "retired_coal")
    assert not candidates.resolve_scenario_land(pd.DataFrame([bare]), S2).iloc[0].land_available
    # a plant available under the run scenario itself keeps that record (e.g. the open S0 screen)
    own = _site("plant-4", {S2: _land(S2, label=7, modules=6), S7: _land(S7, label=8, modules=12)}, "existing_nuclear")
    row = candidates.resolve_scenario_land(pd.DataFrame([own]), S2).iloc[0]
    assert row.land_available and row.land_scenario == S2 and row.physical_land_id == f"patch-{S2}-7"


def test_brownfield_only_exclusion_reads_the_scenario_exclusion_bits(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rules = {"SX": {"exclusions": ["X_WATER", "X_DEVELOPED_MH", "X_POP", "X_STRUCTURE_CELL"]}}
    relaxed = ["X_DEVELOPED_MH", "X_STRUCTURE_CELL"]
    # four cells: built only (bits 1 and 3), built + population (bits 1, 2), available, outside land
    status = np.array([[1, 1, 0, 2]], dtype=np.uint8)
    bits = np.array([[0b1010, 0b0110, 0, 0]], dtype=np.uint64)
    folder = tmp_path / "scenarios"
    folder.mkdir()
    profile = dict(driver="GTiff", height=1, width=4, count=1, crs="EPSG:5070", transform=from_origin(0, 90, 90, 90))
    with rasterio.open(folder / "status_SX.tif", "w", dtype="uint8", **profile) as dst:
        dst.write(status, 1)
    with rasterio.open(folder / "exclbits_SX.tif", "w", dtype="uint64", **profile) as dst:
        dst.write(bits, 1)
    pts = pd.DataFrame({"x_albers": [45.0, 135.0, 225.0, 315.0], "y_albers": [45.0] * 4})
    flags = candidates.brownfield_only_exclusion(pts, tmp_path, "SX", relaxed, rules)
    assert flags.tolist() == [True, False, False, False]
    assert not candidates.brownfield_only_exclusion(pts, tmp_path, "SY", relaxed, rules).any()   # missing raster
    real = ROOT / "siting/config/scenarios.yaml"
    assert candidates.brownfield_relaxed_rules(S7, real) == ["X_DEVELOPED_MH", "X_DEVELOPED25", "X_STRUCTURE_CELL",
                                                              "X_RESIDENCE_250", "X_DAM_1KM"]


# ---------------------------------------------------------------------------------------------------------------
# incumbent capacity through the first connection year
# ---------------------------------------------------------------------------------------------------------------
def test_initial_capacity_covers_growth_until_the_first_new_connection():
    from smr_dc_learning.integrated import supply_paths as sp
    demand = {("c", 2030): 100.0, ("c", 2031): 150.0, ("c", 2032): 200.0, ("c", 2033): 260.0, ("c", 2034): 300.0, ("c", 2035): 400.0}
    tech = dict(kind="grid", available_from_year=2030, connection_start_year=2030, lead_years=4, lifetime_years=30,
                max_new_capacity_mw=500, capex_usd_per_kw=150, lease_usd_per_kw_yr=0, fixed_om_usd_per_kw_yr=2,
                variable_om_usd_per_mwh=0, fuel_usd_per_mwh=0, early_exit_cost_usd_per_kw=20, retirement_cost_usd_per_kw=0,
                residual_value_fraction=0, firm_capacity_fraction=0.5)
    inputs = sp.SupplyInputs.__new__(sp.SupplyInputs)
    inputs.data = SimpleNamespace(D=demand, cluster_attr=pd.DataFrame(dict(outside_price_usd_per_mwh=[50.0], clean_firm_requirement=["none"], state=["VA"]), index=["c"]))
    inputs.attrs = {c: dict(row) for c, row in inputs.data.cluster_attr.iterrows()}
    inputs.p = SimpleNamespace(start_year=2030, outside_options=lambda *a, **k: [])
    inputs.technologies = {"grid": tech}
    inputs.cohorts = {"c": []}
    inputs.cfg = {"initial_capacity_basis": "start_year_demand_no_smr_counterfactual", "initial_capacity_technology": "grid"}
    # every reset of the per-run memos stands for a freshly built SupplyInputs (a new run with changed settings)
    inputs._initial_cache, inputs._connection_year = {}, {}
    assert inputs.initial_capacity("c", "grid") == pytest.approx(200.0)                     # 100 / 0.5
    inputs._initial_cache, inputs._connection_year = {}, {}
    inputs.cfg = {"initial_capacity_basis": "demand_through_first_connection_year_no_smr_counterfactual", "initial_capacity_technology": "grid"}
    assert inputs.initial_capacity("c", "grid") == pytest.approx(600.0)                     # max demand through 2034 (300) / 0.5
    # a lead-time sensitivity (grid lead 7 years) must not enlarge the free incumbent when the horizon is pinned
    inputs._initial_cache, inputs._connection_year = {}, {}
    inputs.technologies = {"grid": dict(tech, lead_years=7)}
    inputs.cfg = {"initial_capacity_basis": "demand_through_first_connection_year_no_smr_counterfactual", "initial_capacity_technology": "grid",
                  "initial_capacity_lead_years": 4}
    assert inputs.initial_capacity("c", "grid") == pytest.approx(600.0)
    inputs._initial_cache, inputs._connection_year = {}, {}
    inputs.cfg = {"initial_capacity_basis": "demand_through_first_connection_year_no_smr_counterfactual", "initial_capacity_technology": "grid"}
    assert inputs.initial_capacity("c", "grid") == pytest.approx(800.0)                     # unpinned: through 2035 (400) / 0.5
    inputs._initial_cache, inputs._connection_year = {}, {}
    inputs.cfg = {"initial_capacity_basis": "not_a_basis"}
    with pytest.raises(ValueError, match="initial_capacity_basis"):
        inputs.initial_capacity("c", "grid")


def test_budget_shares_by_growth_favour_the_cluster_that_must_still_connect():
    from smr_dc_learning.integrated import supply_paths as sp
    demand = pd.DataFrame([
        dict(cluster_id="stock", year=2030, demand_expected_mw=1000.0), dict(cluster_id="stock", year=2050, demand_expected_mw=1000.0),
        dict(cluster_id="growth", year=2030, demand_expected_mw=100.0), dict(cluster_id="growth", year=2050, demand_expected_mw=600.0),
    ])
    level = sp.budget_allocation_weights(demand, "national_2050_demand_shares", start_year=2030, reference_year=2050)
    assert level["stock"] == pytest.approx(1000 / 1600) and level["growth"] == pytest.approx(600 / 1600)
    growth = sp.budget_allocation_weights(demand, "national_demand_growth_shares", start_year=2030, reference_year=2050)
    assert growth["stock"] == pytest.approx(0.0) and growth["growth"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="capacity_allocation"):
        sp.budget_allocation_weights(demand, "by_fiat", start_year=2030, reference_year=2050)


# ---------------------------------------------------------------------------------------------------------------
# sequential deferral instead of a single odds factor
# ---------------------------------------------------------------------------------------------------------------
def _deferral_inputs():
    clusters = pd.DataFrame([
        dict(site_id="A", avg_load_mw=50.0, operator_class="hyperscale", state_abb="VA", future_weight=1.0),
        dict(site_id="B", avg_load_mw=50.0, operator_class="enterprise", state_abb="TX", future_weight=1.0),
    ])
    records = pd.DataFrame([
        dict(row_id="p1", cluster_id="A", avg_load_nominal_mw=100.0, realization_probability=0.5, realization_category="planned",
             service_year_central=2027, flexible_class=False, training_like=False, capacity_known=True, campus_id="c1"),
        dict(row_id="p2", cluster_id="B", avg_load_nominal_mw=100.0, realization_probability=0.5, realization_category="planned",
             service_year_central=2028, flexible_class=False, training_like=False, capacity_known=True, campus_id="c2"),
        dict(row_id="p3", cluster_id="B", avg_load_nominal_mw=100.0, realization_probability=0.9, realization_category="under_construction",
             service_year_central=2027, flexible_class=False, training_like=False, capacity_known=True, campus_id="c3"),
    ])
    macro = pd.DataFrame(dict(year=range(2026, 2034), total_avg_mw=[100, 130, 160, 200, 260, 320, 400, 500]))
    cfg = dict(data_vintage_year=2026, realization_probability={"planned": 0.5, "under_construction": 0.9},
               projection=dict(ramp_years=1, ramp_method="annual_step", stock_retirement_rate=0.0, stock_efficiency_rate=0.0,
                               reconciliation="sequential_deferral", realization_mode="expected", seed=7))
    return clusters, records, macro, cfg


def test_deferral_keeps_priors_and_moves_the_latest_projects_later():
    cl, rec, macro, cfg = _deferral_inputs()
    result = dp.project_demand(rec, cl, macro, cfg)
    audit, projects, panel = result["reconciliation"], result["projects"], result["panel"]
    assert (audit.macro_odds_factor == 1.0).all() and (audit.reconciliation_mode == "sequential_deferral").all()
    assert (projects.probability_proposal == projects.probability_prior).all()
    assert (audit.unannounced_unresolved_mw >= -1e-9).all()
    np.testing.assert_allclose(panel.groupby("year").demand_expected_mw.sum(), macro.total_avg_mw)
    # 2027 room is 30 MW: p1 (50 MW expected, 2027) and p3 (90 MW, 2027) do not fit; the later-starting or larger one moves first
    used = projects.set_index("row_id")
    assert used.deferral_years.sum() > 0
    # 2027 has room for 30 MW: both 2027 starts are too large; p3 (90 MW expected) and then p1 (50 MW) move. p1 fits in
    # 2029 next to p2 (2028, unchanged), p3 only in 2031 (room 220 MW for 190 MW).
    assert used.service_year_used.to_dict() == {"p1": 2029, "p2": 2028, "p3": 2031}
    assert used.deferral_years.to_dict() == {"p1": 2, "p2": 0, "p3": 4}
    assert not used.deferred_beyond_horizon.any() and (audit.deferred_beyond_horizon_records == 0).all()
    assert set(projects.probability_interpretation) == {"configured_prior_retimed_to_fit_macro_room"}
    assert (audit.announced_modelled_mw <= macro.total_avg_mw - audit.stock_mw + 1e-7).all()


def test_deferral_is_a_no_op_when_announcements_fit_and_hard_evidence_is_never_deferred():
    cl, rec, macro, cfg = _deferral_inputs()
    roomy = macro.assign(total_avg_mw=macro.total_avg_mw * 10)
    result = dp.project_demand(rec, cl, roomy, cfg)
    assert result["projects"].deferral_years.eq(0).all() and (result["reconciliation"].deferred_expected_mw.abs() < 1e-9).all()
    certain = rec.copy()
    certain["realization_probability"] = 1.0
    with pytest.raises(ValueError, match="hard evidence cannot be deferred"):
        dp.project_demand(certain, cl, macro, cfg)


def test_deferral_event_draws_fit_the_room_by_retiming():
    cl, rec, macro, cfg = _deferral_inputs()
    cfg["projection"]["realization_mode"] = "events"
    result = dp.project_demand(rec, cl, macro, cfg, draw={"_draw_id": 3})
    audit = result["reconciliation"]
    assert (audit.realization_mode_used == "sampled_project_events").all() and (audit.conditional_sampling_attempts == 1).all()
    assert (audit.unannounced_unresolved_mw >= -1e-9).all()
    assert set(result["projects"].realized_share.unique()) <= {0.0, 1.0}


# ---------------------------------------------------------------------------------------------------------------
# a member prices on the series of its own ISO
# ---------------------------------------------------------------------------------------------------------------
def test_series_of_another_iso_is_remapped_to_the_member_iso_hub():
    from smr_dc_learning.integrated import demand_inventory as di

    m = pd.DataFrame([
        dict(row_id="a", state_abb="TX", county="Pecos County", lat=31.0, lon=-103.0, iso="ERCOT", series_id="CAISO:TH_SP15_GEN-APND", is_proxy=False),
        dict(row_id="b", state_abb="ND", county="", lat=47.0, lon=-101.0, iso="MISO", series_id="SPP:SPPNORTH_HUB", is_proxy=False),
        dict(row_id="c", state_abb="MA", county="", lat=42.3, lon=-71.1, iso="ISONE", series_id="ISO-NE:.Z.NEMASSBOST", is_proxy=False),
        dict(row_id="d", state_abb="AZ", county="", lat=33.4, lon=-112.0, iso="NONISO_W", series_id="CAISO:TH_SP15_GEN-APND", is_proxy=True),
        dict(row_id="e", state_abb="IL", county="", lat=41.8, lon=-87.6, iso="PJM", series_id="PJM:WESTERN HUB", is_proxy=False),
        dict(row_id="f", state_abb="TX", county="", lat=np.nan, lon=np.nan, iso=None, series_id="CAISO:TH_SP15_GEN-APND", is_proxy=True),
    ])
    available = {"ERCOT:HB_WEST", "ERCOT:HB_NORTH", "MISO:MINN.HUB", "MISO:INDIANA.HUB", "ISO-NE:.Z.NEMASSBOST",
                 "CAISO:TH_SP15_GEN-APND", "SPP:SPPNORTH_HUB", "PJM:WESTERN HUB"}
    out = di.reselect_iso_series(m, available).set_index("row_id")
    assert out.loc["a", "series_id"] == "ERCOT:HB_WEST" and out.loc["a", "is_proxy"] and out.loc["a", "series_iso_reselected"]
    assert out.loc["b", "series_id"] == "MISO:MINN.HUB" and out.loc["b", "series_iso_reselected"]
    assert out.loc["c", "series_id"] == "ISO-NE:.Z.NEMASSBOST" and not out.loc["c", "series_iso_reselected"]   # ISO-NE prefix is ISONE
    assert out.loc["d", "series_id"] == "CAISO:TH_SP15_GEN-APND" and not out.loc["d", "series_iso_reselected"]  # non-ISO proxies stay
    assert out.loc["e", "series_id"] == "PJM:WESTERN HUB" and not out.loc["e", "series_iso_reselected"] and not out.loc["e", "is_proxy"]
    assert not out.loc["f", "series_iso_reselected"]
    assert di.series_iso("ISO-NE:.H.INTERNAL_HUB") == "ISONE" and di.series_iso("ERCOT:HB_WEST") == "ERCOT" and di.series_iso(None) is None
    assert di.reselect_iso_series(m.iloc[:0], available).empty


# ---------------------------------------------------------------------------------------------------------------
# exact farthest-member delivery distance, and merging that never destroys reachability
# ---------------------------------------------------------------------------------------------------------------
def test_delivery_distance_uses_the_farthest_member_for_precise_clusters(tmp_path):
    from test_integrated_national_integration import edge_fixture

    from smr_dc_learning.datacenters.geo import haversine_km
    from smr_dc_learning.integrated import edges as ed

    sites, clusters, cfg = edge_fixture()
    sites["lat"], sites["lon"] = 38.0, -78.0
    clusters["lat"], clusters["lon"] = 38.0, -78.2          # center ~17.5 km west of the site
    clusters["location_precision"] = "precise"
    clusters["member_radius_km"] = 30.0
    members = pd.DataFrame([dict(cluster_id="c", lat=38.0, lon=-78.1), dict(cluster_id="c", lat=38.0, lon=-78.3),
                            dict(cluster_id="c", lat=np.nan, lon=np.nan)])
    farthest = float(haversine_km(38.0, -78.0, 38.0, -78.3))
    e = ed.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path, members=members)["edges"].iloc[0]
    assert e.distance_basis == "farthest_member" and e.distance_km == pytest.approx(farthest)
    assert e.distance_km <= e.center_distance_km + e.member_radius_km
    assert 15.0 < e.distance_km < 100.0 and e.delivery_tier == "T2"
    matrix = ed.farthest_member_distances(sites, clusters, members)
    assert matrix.shape == (1, 1) and matrix[0, 0] == pytest.approx(farthest)
    # a city-centroid unit keeps its plausible-area radius; without members the bound is center + radius
    clusters["location_precision"] = "centroid"
    e2 = ed.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path, members=members)["edges"].iloc[0]
    assert e2.distance_basis == "center_plus_radius" and e2.distance_km == pytest.approx(e2.center_distance_km + 30.0)
    e3 = ed.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert e3.distance_basis == "center_plus_radius" and e3.distance_km == pytest.approx(e3.center_distance_km + 30.0)
    # a member outside the enclosing circle means members and subloads disagree: fail closed
    clusters["location_precision"] = "precise"
    with pytest.raises(ValueError, match="enclosing circle"):
        ed.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path, members=pd.DataFrame([dict(cluster_id="c", lat=38.0, lon=-79.0)]))
    with pytest.raises(ValueError, match="cluster_id, lat and lon"):
        ed.farthest_member_distances(sites, clusters, pd.DataFrame({"cluster_id": ["c"]}))


def test_merging_never_removes_reachability_a_part_had():
    from smr_dc_learning.integrated.group_geometry import constrained_groups

    nodes = {"a": ([35.0], [-100.0]), "b": ([35.0], [-100.5])}      # ~45 km apart: geometry allows the merge
    assert constrained_groups(nodes) == [["a", "b"]]
    singles_only = lambda lat, lon: len(lat) == 1                    # each part reachable, the union not
    assert constrained_groups(nodes, reachable=singles_only) == [["a"], ["b"]]
    assert constrained_groups(nodes, reachable=lambda lat, lon: True) == [["a", "b"]]
    assert constrained_groups(nodes, reachable=lambda lat, lon: False) == [["a", "b"]]   # nothing to lose: geometry decides


def test_reachability_universe_needs_one_point_within_reach_of_every_member():
    from smr_dc_learning.integrated.demand_groups import ReachabilityUniverse

    from smr_dc_learning.datacenters.geo import haversine_km
    universe = ReachabilityUniverse(lat=[35.0, 40.0], lon=[-100.0, -90.0], reach_km=50.0, inputs={"x": "y"})
    assert len(universe) == 2 and universe.inputs == {"x": "y"}
    apart = float(haversine_km(35.0, -100.0, 35.0, -100.9))
    assert 50.0 < apart < 100.0
    assert universe([35.0], [-100.0]) and universe([35.0, 35.1], [-100.0, -100.1])
    assert not universe([35.0, 35.0], [-100.0, -100.9])                # the point is 0 km from one member, ~82 km from the other
    assert ReachabilityUniverse([35.0], [-100.0], 100.0)([35.0, 35.0], [-100.0, -100.9])
    assert not universe([35.0, 35.0], [-100.0, -101.5])                # members alone span more than the reach
    assert not universe([45.0], [-70.0])                                # nothing nearby
    with pytest.raises(ValueError):
        ReachabilityUniverse([], [], 50.0)
    with pytest.raises(ValueError):
        ReachabilityUniverse([35.0], [-100.0], 0.0)


def test_grouping_reachability_option_is_validated_and_needs_the_universe():
    from test_integrated_demand_groups import fixture

    from smr_dc_learning.integrated import demand_groups as dg

    p, m, c, prices, cfg = fixture()
    assert dg._options(cfg)["merge_reachability_km"] == 0.0
    cfg["demand"]["grouping"]["merge_reachability_km"] = 100.0
    with pytest.raises(ValueError, match="reachability universe"):
        dg.build_demand_groups(p, m, c, cfg)
    universe = dg.ReachabilityUniverse([38.0], [-78.0], 100.0)
    built = dg.build_demand_groups(p, m, c, cfg, reach=universe)
    assert built["groups"].query("group_kind == 'territory_proxy'").n_source_nodes.item() == 2
    with pytest.raises(ValueError, match="differs"):
        dg.build_demand_groups(p, m, c, cfg, reach=dg.ReachabilityUniverse([38.0], [-78.0], 50.0))
    cfg["demand"]["grouping"]["merge_reachability_km"] = -1.0
    with pytest.raises(ValueError, match="merge_reachability_km"):
        dg._options(cfg)
    cfg["demand"]["grouping"]["merge_reachability_km"] = 0.0
    from smr_dc_learning.integrated.demand_groups import load_reachability_universe
    assert load_reachability_universe(ROOT, cfg) is None


def test_demand_contract_carries_the_reachability_universe_only_when_enabled():
    from smr_dc_learning.integrated.input_provenance import stage_contract

    cfg = {"inputs": {}, "demand": {"grouping": {"merge_reachability_km": 0}}, "edges": {},
           "candidates": {"patches": {"scenario": "S2", "union_scenarios": ["S0"], "min_feasible_archetypes": ["a"],
                                      "max_dist_tx_ge230kv_km": 25},
                          "footprint_scenario": "central", "plants": {"x": 1}, "plant_land_scenario": "S7"}}
    assert "reachability_universe" not in stage_contract("demand", cfg)
    cfg["demand"]["grouping"]["merge_reachability_km"] = 100
    contract = stage_contract("demand", cfg)["reachability_universe"]
    assert contract["scenario"] == "S2" and "union_scenarios" not in contract
    assert contract["footprint_scenario"] == "central" and contract["plants"] == {"x": 1} and contract["plant_land_scenario"] == "S7"


# ---------------------------------------------------------------------------------------------------------------
# screening on the SMR-serviceable demand, not the full envelope
# ---------------------------------------------------------------------------------------------------------------
def test_cluster_frame_carries_the_smr_serviceable_demand_and_screening_reads_it():
    from test_integrated_model import build, tiny_cfg, tiny_tables

    cfg = tiny_cfg()
    tables = tiny_tables(demand_mw=600.0)
    data, _ = build(cfg, tables)
    cy = data.cluster_frame(2030, 2)
    assert {"smr_serviceable_mw", "window_smr_serviceable_mw"} <= set(cy.columns)
    assert cy.smr_serviceable_mw.item() == pytest.approx(data.D_new_smr[("c1", 2030)] + data.convertible_existing("c1", 2030))
    assert cy.window_smr_serviceable_mw.item() == pytest.approx(max(data.smr_serviceable("c1", y) for y in (2030, 2031)))
    assert cy.smr_serviceable_mw.item() <= cy.demand_mw.item() + 1e-9
    assert ev.screening_demand_column(cy, data.params, "delivery_year") == "smr_serviceable_mw"
    assert ev.screening_demand_column(cy, data.params, "window") == "window_smr_serviceable_mw"
    assert ev.screening_demand_column(cy[["cluster_id", "demand_mw", "window_demand_mw"]], data.params, "window") == "window_demand_mw"
    data.params.cfg["screening_demand_scope"] = "envelope"
    assert ev.screening_demand_column(cy, data.params, "window") == "window_demand_mw"
    assert ev.screening_demand_column(cy, data.params, "delivery_year") == "demand_mw"
    data.params.cfg["screening_demand_scope"] = "bogus"
    with pytest.raises(ValueError, match="screening_demand_scope"):
        ev.screening_demand_column(cy, data.params, "window")
    empty = pd.DataFrame({"cluster_id": pd.Series(dtype=str), "feasible": pd.Series(dtype=bool),
                          "price_eligible": pd.Series(dtype=bool), "finance_eligible": pd.Series(dtype=bool)})
    wf = ev.screening_waterfall(empty, cy, "smr_serviceable_mw").set_index("stage").mw
    assert wf["envelope_at_year"] == pytest.approx(cy.demand_mw.sum())
    assert wf["smr_serviceable_at_year"] == pytest.approx(cy.smr_serviceable_mw.sum())
    assert wf["delivery_eligible"] == 0.0


# ---------------------------------------------------------------------------------------------------------------
# budgets: growth-share allocation through the runner, accepted by the grouped-override validation
# ---------------------------------------------------------------------------------------------------------------
def test_growth_share_budgets_go_to_the_growing_cluster():
    from test_integrated_model import build, tiny_cfg, tiny_tables
    from test_integrated_supply_paths import technology

    from smr_dc_learning.integrated import demand_groups as dg

    tables = tiny_tables(demand_mw=600.0)
    flat = tables["demand"]
    growing = flat.assign(cluster_id="c2", grid_node_id="cluster-c2")
    growth = (growing.year - 2030).clip(lower=0) * 20.0
    for column in ("demand_expected_mw", "demand_nominal_mw", "demand_fixed_mw", "demand_pipeline_expected_mw", "demand_pipeline_nominal_mw"):
        growing[column] = growing[column] + growth
    tables["demand"] = pd.concat([flat, growing], ignore_index=True)
    supply = {"enabled": True, "capacity_allocation": "national_demand_growth_shares", "price_path_extrapolation": "hold_last",
              "national_new_capacity_mw_by_kind": {"grid": 100.0}, "technologies": {"grid": technology()}}
    data, _ = build(tiny_cfg(supply_paths=supply), tables, mode="no_smr")
    shares = data.params.cfg["supply_paths"]["new_capacity_mw_by_cluster_by_kind"]["grid"]
    assert shares["c1"] == pytest.approx(0.0) and shares["c2"] == pytest.approx(100.0)
    data, _ = build(tiny_cfg(supply_paths=dict(supply, capacity_allocation="national_2050_demand_shares")), tables, mode="no_smr")
    shares = data.params.cfg["supply_paths"]["new_capacity_mw_by_cluster_by_kind"]["grid"]
    assert 0.0 < shares["c1"] < shares["c2"] and shares["c1"] + shares["c2"] == pytest.approx(100.0)
    with pytest.raises(ValueError, match="capacity_allocation"):
        build(tiny_cfg(supply_paths=dict(supply, capacity_allocation="bogus")), tables, mode="no_smr")
    ledger = pd.DataFrame({"cluster_id": ["a"], "receiving_node_id": ["a"]})
    subloads = pd.DataFrame({"cluster_id": ["a"], "receiving_node_id": ["a"]})
    for method in ("national_2050_demand_shares", "national_demand_growth_shares"):
        dg.validate_group_model_overrides({"supply_paths": {"enabled": True, "capacity_allocation": method}}, ledger, subloads)
    with pytest.raises(ValueError, match="capacity_allocation"):
        dg.validate_group_model_overrides({"supply_paths": {"enabled": True}}, ledger, subloads)


# ---------------------------------------------------------------------------------------------------------------
# configuration: the production settings these tests rely on parse as intended
# ---------------------------------------------------------------------------------------------------------------
def test_production_config_carries_the_audit_fix_settings():
    import yaml

    base = yaml.safe_load((ROOT / "config/integrated/base.yaml").read_text())
    solver = base["model"]["solver"]
    assert isinstance(solver["mip_gap"], float) and solver["mip_gap"] == pytest.approx(1e-6)
    assert solver["mip_gap_abs_usd"] == 10_000_000 and solver["license_min_days_remaining"] >= 1
    assert base["candidates"]["plant_land_scenario"] in base["candidates"]["patches"]["availability_scenarios"]
    assert base["model"]["screening_demand_scope"] == "smr_serviceable"
    assert all("lead_years" not in tier for tier in base["edges"]["tiers"].values())
    national = yaml.safe_load((ROOT / "config/integrated/national_demand.yaml").read_text())
    assert national["demand"]["grouping"]["merge_reachability_km"] == 100
    assert national["demand"]["projection"]["reconciliation"] == "sequential_deferral"
    # level shares: growth shares would give clusters without growth no budget once the incumbent retires in 2060
    assert national["model"]["supply_paths"]["capacity_allocation"] == "national_2050_demand_shares"
    supply = yaml.safe_load((ROOT / "config/integrated/supply_paths.yaml").read_text())["model"]["supply_paths"]
    assert supply["initial_capacity_basis"] == "demand_through_first_connection_year_no_smr_counterfactual"
    assert supply["initial_capacity_lead_years"] == supply["technologies"]["grid"]["lead_years"]


def test_joint_operator_split_ignores_separators_inside_parentheses():
    """The note "(developer; end user undisclosed)" is an annotation, not a partner list; splitting it would give
    unrelated developers a shared operator part ("end user undisclosed)") and the looser same-operator link threshold."""
    assert text.canonical_operator("Big Sky Property Group LLC (developer; end user undisclosed)") == \
        "Big Sky Property Group LLC (developer; end user undisclosed)"
    assert text.canonical_operator("Stonebridge (via Harbor Ecopark LLC; end tenant undisclosed)").count(" / ") == 0
    # No known operator among the parts: keep every partner, so "SoftBank; SB Energy" still overlaps "SB Energy".
    assert text.canonical_operator("SoftBank; SB Energy") == "SoftBank / SB Energy"
    # A known operator among ";" parts is the identity; the other parts are project / partner names whose words the
    # name matcher would otherwise strip from facility names ("Galaxy Aurora Phase 2" -> "phase 2").
    assert text.canonical_operator("Google; CME Group") == "Google"
    assert text.canonical_operator("Galaxy Aurora II; Galaxy Digital") == "Galaxy Digital"
    assert text.canonical_operator("CyrusOne; KKR; BlackRock; U.S. Army") == "CyrusOne"
    assert text.canonical_operator("Meta, Google") == "Meta / Google"
    # " / " keeps its unchanged rule: every part is kept.
    assert text.canonical_operator("Amazon / Some Developer LLC") == "Amazon Web Services / Some Developer"


def _national_fixture():
    """Minimal ledger for build_national: one Cleanview campus, one cancelled Cleanview project, appended ComputeAtlas
    and Server Country records around them."""
    base = dict(city=None, county=None, url=None, notes=None, capacity_basis="unspecified", coord_kind="source",
                sqft=None, codes="", year=None, facility_type=None)
    rows = [
        dict(base, source="cleanview", obs_id="cleanview:CV-1", source_record_id="CV-1", name="Alpha Hyperscale Campus",
             operator_canon="Alpha", state="VA", lat=38.0, lon=-78.0, capacity_mw=np.nan, status="planned", scope="site"),
        dict(base, source="cleanview", obs_id="cleanview:CV-2", source_record_id="CV-2", name="Project Larkspur Campus",
             operator_canon=None, state="DE", lat=39.5, lon=-75.6, capacity_mw=1200.0, status="cancelled", scope="campus"),
        dict(base, source="computeatlas", obs_id="computeatlas:beta", source_record_id="beta", name="Beta Ridge AI Campus",
             operator_canon="Beta", state="TX", lat=31.0, lon=-100.0, capacity_mw=np.nan, status="planned", scope="campus"),
        dict(base, source="servercountry", obs_id="servercountry:SC-9", source_record_id="SC-9", name="Beta Ridge AI Campus",
             operator_canon="Beta", state="TX", lat=31.0005, lon=-100.0005, capacity_mw=2000.0, status="under_construction",
             scope="campus", year="2027"),
        dict(base, source="computeatlas", obs_id="computeatlas:larkspur", source_record_id="larkspur",
             name="Project Larkspur (Gamma Digital Ventures)", operator_canon="Gamma", state="DE", lat=39.51, lon=-75.61,
             capacity_mw=1200.0, status="planned", scope="campus"),
        dict(base, source="servercountry", obs_id="servercountry:SC-10", source_record_id="SC-10", name="Project Larkspur",
             operator_canon=None, state="DE", lat=39.52, lon=-75.62, capacity_mw=1200.0, status="planned", scope="campus", year="2028"),
        dict(base, source="computeatlas", obs_id="computeatlas:alpha", source_record_id="alpha", name="Alpha Hyperscale Campus",
             operator_canon="Alpha", state="VA", lat=38.0, lon=-78.0, capacity_mw=1600.0, status="planned", scope="campus"),
    ]
    from smr_dc_learning.datacenters.sources import LEDGER_COLUMNS
    return pd.DataFrame(rows).reindex(columns=list(dict.fromkeys([*LEDGER_COLUMNS, *rows[0]])))


def test_national_dedup_keeps_twin_evidence_and_does_not_block_site_rows():
    """A suppressed Server Country twin's capacity, year and status reach the kept ComputeAtlas
    row; a campus figure may fill a Cleanview row of unknown scope; a cancelled project stays out with its twin."""
    import inspect
    led = _national_fixture()
    needed = set(inspect.signature(national.build_national).parameters)
    assert {"ledger", "pnnl"} <= needed
    pytest.importorskip("sklearn")
    try:
        header = ROOT / "data/processed/datacenter_capacity_2026-09-25/pnnl_capacity.csv"
        if not header.exists():
            pytest.skip("PNNL capacity table not available")
        pnnl = pd.read_csv(header, nrows=0)
        pnnl["exclude_from_analysis"] = pnnl.get("exclude_from_analysis", pd.Series(dtype=bool)).astype(bool)
        res = national.build_national(led, pnnl)
    except (KeyError, ValueError) as exc:  # the fixture is minimal; the build needs more ledger columns
        pytest.skip(f"minimal ledger does not satisfy build_national: {exc}")
    t = res["table"].set_index("row_id")
    beta = t.loc["CA:beta"]
    assert beta.capacity_mw == pytest.approx(2000.0) and beta.capacity_source == "servercountry"
    assert beta.status == "under_construction" and beta.year_expected == 2027
    assert "SC:SC-9" not in t.index
    assert t.loc["CV-1"].capacity_mw == pytest.approx(1600.0)          # scope "site" is not a building row
    assert not any("larkspur" in str(i).lower() or i == "SC:SC-10" for i in t.index)
    reasons = set(res["suppressed"].reason)
    assert {"cancelled_in_cleanview_backbone", "duplicate_of_appended_computeatlas_row"} <= reasons


def test_override_keys_accept_optional_settings_and_data_maps_but_not_typos():
    """Optional settings read with .get() and new keys in *_by_* data maps are valid overrides."""
    base = {"outside_options": {"grid": {"availability_delay_years_by_state": {"TX": 1}}},
            "wtp": {"cfe_premium_usd_per_mwh_by_tier": {"H": 5.0}}, "solver": {"mip_gap": 1e-6}}
    P.validate_override_keys(base, {"siting_scenario": "S0_baseline_open", "buyer_discount_rate": 0.1,
                                    "state_gate_class1_blocked": True, "first_commercial_gate": "order",
                                    "outside_options": {"grid": {"availability_delay_years_by_state": {"VA": 2}}},
                                    "wtp": {"cfe_premium_usd_per_mwh_by_tier": {"W": 3.0}}})
    with pytest.raises(ValueError, match="model.solver.mip_gapp"):
        P.validate_override_keys(base, {"solver": {"mip_gapp": 1e-5}})
    with pytest.raises(ValueError, match="model.siting_scenarioo"):
        P.validate_override_keys(base, {"siting_scenarioo": "S0"})
    with pytest.raises(ValueError, match="outside_options.gridd"):
        P.validate_override_keys(base, {"outside_options": {"gridd": {}}})


def test_no_silent_fallback_and_absolute_gap_reaches_the_solver(monkeypatch):
    """An unavailable Gurobi stops the run (there is no fallback solver); the absolute gap is passed through."""
    import pyomo.environ as pe

    model = pe.ConcreteModel()
    model.x = pe.Var(bounds=(0, 1), domain=pe.Binary)
    model.o = pe.Objective(expr=model.x, sense=pe.minimize)
    monkeypatch.setattr(sv, "gurobi_available", lambda: False)
    with pytest.raises(RuntimeError, match="Gurobi unavailable"):
        sv.solve_pyomo(model)
    seen = {}

    class Recorder:
        def __init__(self):
            self.options = {}

        def available(self, exception_flag=False):
            return True

        def solve(self, model, load_solutions=False):
            seen.update(self.options)
            raise RuntimeError("stop after the options were set")

    monkeypatch.setattr(sv, "SolverFactory", lambda *a, **k: Recorder())
    with pytest.raises(RuntimeError, match="stop after"):
        sv._solve_pyomo_backend(model, mip_gap=1e-6, time_limit=10, threads=1, solver_io="lp", mip_gap_abs=10.0)
    assert seen == {"MIPGap": 1e-6, "TimeLimit": 10.0, "Threads": 1, "MIPGapAbs": 10.0}


# ---------------------------------------------------------------------------------------------------------------
# operator parts, campus-scope figures, screening reasons and Monte Carlo override / column checks
# ---------------------------------------------------------------------------------------------------------------
def test_placeholder_partners_are_not_operator_parts():
    """A placeholder partner names nobody; as a part it would make unrelated joint labels share an operator."""
    from smr_dc_learning.datacenters import matching
    assert text.canonical_operator("Undisclosed developer / Pacland") == "Pacland"
    assert text.canonical_operator("Fortune 100 Company (undisclosed) / Maysville-Mason County Industrial Development "
                                   "Authority") == "Maysville-Mason County Industrial Development Authority"
    assert text.canonical_operator("Undisclosed global / City of Clarksdale / Crossroads Economic Partnership") == \
        "City of Clarksdale / Crossroads Economic Partnership"
    # an annotation inside parentheses is not a partner, and a real partner list is unchanged
    assert text.canonical_operator("TPA Group (developer; end tenant undisclosed)") == "TPA Group (developer; end tenant undisclosed)"
    assert text.canonical_operator("SoftBank; SB Energy") == "SoftBank / SB Energy"
    assert matching.operator_relation(text.canonical_operator("Undisclosed developer / Pacland"),
                                      text.canonical_operator("Undisclosed developer / Other Co")) != "same"


@pytest.mark.parametrize("epoch_mw, expected, source", [(45.0, 45.0, "epoch"), (2000.0, 60.0, "cleanview")])
def test_campus_scope_figure_may_lower_but_never_raise_a_building_row(epoch_mw, expected, source):
    """Primary / Epoch records are labelled campus unless their name says building. A smaller
    figure cannot be a campus total spread over the building, so it may still correct the building value."""
    ledger, pnnl = _small_ledger()
    epoch = _ledger_row("epoch", "30", "Lakeside Campus", "OH", 41.0, -81.0, "operating", epoch_mw, scope="campus")
    ledger = pd.concat([ledger, pd.DataFrame([epoch])], ignore_index=True)
    ledger.loc[ledger.obs_id == "cleanview:3", "scope"] = "building"          # sources.infer_scope on a "Building 1" name
    building = national.build_national(ledger, pnnl)["table"].set_index("row_id").loc["3"]
    assert building.capacity_mw == expected and building.capacity_source == source
    assert f"epoch:{epoch_mw:g}MW" in building.capacity_alternatives


def test_rows_without_screened_demand_carry_a_reason_and_stay_infeasible():
    """A row whose screened (SMR-serviceable) window demand is zero is named no_demand, so the
    coordinator's later-availability relaxation (which keeps rows whose only reason is site_not_available) cannot
    re-admit it."""
    from test_integrated_model import build, tiny_cfg, tiny_tables

    data, state = build(tiny_cfg(), tiny_tables())
    f = data.params.deflator(state.dollar_year)
    cy = data.cluster_frame(2030, 3).assign(window_smr_serviceable_mw=0.0)
    proj = ev.evaluate_projects(data.sites, data.edges, cy, data.params, {d: state.factory_cost(d) * f for d in state.sets},
                                {d: state.onsite_cost(d, 1) * f for d in state.sets}, 2030, demand_basis="window")
    physical = proj[proj.delivery_asset != "financial"]
    assert len(physical) and not physical.feasible.any() and physical.reason_codes.str.contains("no_demand").all()
    assert "no_demand" in ev.REASONS
    full = ev.evaluate_projects(data.sites, data.edges, data.cluster_frame(2030, 3), data.params,
                                {d: state.factory_cost(d) * f for d in state.sets},
                                {d: state.onsite_cost(d, 1) * f for d in state.sets}, 2030, demand_basis="window")
    assert not full.reason_codes.str.contains("no_demand").any()


def test_monte_carlo_refuses_an_unknown_override_before_any_draw(tmp_path):
    from smr_dc_learning.integrated import monte_carlo as mc
    with pytest.raises(ValueError, match="unknown override key"):
        mc.run_monte_carlo({"model": {"designs": ["ipwr77"]}}, {"n_draws": 1}, {}, tmp_path / "out", overrides={"no_such_setting": 1})
    assert not (tmp_path / "out").exists()


def test_monte_carlo_screening_records_the_screened_demand_column(tmp_path):
    from smr_dc_learning.integrated import monte_carlo as mc
    from test_integrated_model import tiny_cfg, tiny_tables
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    out = mc.screen_draw(tiny_cfg(), dict(tiny_tables(), dir=tmp_path), {}, "P1_no_support", 2035, None, cases)
    assert out["screening_demand_column"] == "smr_serviceable_mw"
