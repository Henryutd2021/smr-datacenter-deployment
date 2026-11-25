"""Plant land rule, deferral cap, effective delivery tiers, multi-buyer area groups and SMR-reach diagnostics."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import ROOT, candidates, runner

S2, S7 = "S2_screen_strict", candidates.PLANT_LAND_SCENARIO
SCENARIOS = ROOT / "siting/config/scenarios.yaml"


# ---------------------------------------------------------------------------------------------------------------
# Plant land: the plant's own infrastructure and the full brownfield-scenario rule
# ---------------------------------------------------------------------------------------------------------------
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


def test_plant_relaxed_rules_add_the_plants_own_transmission_row_and_helipad():
    ccfg = {"plant_self_infrastructure_rules": ["X_TX_ROW", "X_HELIPORT_1524"]}
    assert candidates.plant_relaxed_rules(S7, SCENARIOS, ccfg) == [
        "X_DEVELOPED_MH", "X_DEVELOPED25", "X_STRUCTURE_CELL", "X_RESIDENCE_250", "X_DAM_1KM", "X_TX_ROW", "X_HELIPORT_1524"]
    assert candidates.plant_relaxed_rules(S7, SCENARIOS, {}) == [
        "X_DEVELOPED_MH", "X_DEVELOPED25", "X_STRUCTURE_CELL", "X_RESIDENCE_250", "X_DAM_1KM"]
    with pytest.raises(ValueError, match="X_NOT_A_RULE"):
        candidates.plant_relaxed_rules(S7, SCENARIOS, {"plant_self_infrastructure_rules": ["X_NOT_A_RULE"]})


def test_brownfield_scenario_rule_admits_a_plant_the_run_scenario_excludes_for_other_reasons():
    # Excluded in S2 by a population rule as well: the default rule keeps it out, the scenario cell admits it on S7 land.
    plant = _site("plant-9", {S2: _land(S2, available=False, modules=0, brownfield_only=False),
                              S7: _land(S7, label=4, area=80.0, modules=18)}, "existing_nuclear")
    cfg = {"candidates": {"patches": {"scenario": S2}, "plant_land_scenario": S7}}
    default = runner.select_sites(cfg, pd.DataFrame([plant]), SimpleNamespace(cfg={}, designs={"ipwr77": None}), S2)
    assert default.empty
    params = SimpleNamespace(cfg={"plant_land_rule": "brownfield_scenario"}, designs={"ipwr77": None})
    chosen = runner.select_sites(cfg, pd.DataFrame([plant]), params, S2)
    assert chosen.site_id.tolist() == ["plant-9"]
    row = chosen.iloc[0]
    assert row.land_scenario == S7 and row.physical_land_id == "brownfield-eia-plant-9"
    assert json.loads(row.max_modules_by_archetype) == {"ipwr77": 18}
    with pytest.raises(ValueError, match="plant_land_rule"):
        runner.select_sites(cfg, pd.DataFrame([plant]), SimpleNamespace(cfg={"plant_land_rule": "open"}, designs={"ipwr77": None}), S2)


def test_plant_infrastructure_rules_are_part_of_the_demand_build_contract():
    from smr_dc_learning.integrated.input_provenance import stage_contract

    cfg = {"demand": {"grouping": {"merge_reachability_km": 100}}, "candidates": {"patches": {"scenario": S2},
           "plant_self_infrastructure_rules": ["X_TX_ROW"]}}
    other = json.loads(json.dumps(cfg))
    other["candidates"]["plant_self_infrastructure_rules"] = ["X_TX_ROW", "X_HELIPORT_1524"]
    assert stage_contract("demand", cfg) != stage_contract("demand", other)


# ---------------------------------------------------------------------------------------------------------------
# Deferral cap: an announcement that would be pushed past the cap is not realized within the horizon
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


def test_deferral_cap_cancels_instead_of_pushing_a_project_past_the_cap():
    from smr_dc_learning.integrated import demand_projection as dp

    cl, rec, macro, cfg = _deferral_inputs()
    # Uncapped, p3 moves four years (2027 -> 2031); with a three-year cap it is cancelled at its fourth deferral.
    cfg["projection"]["max_deferral_years"] = 3
    result = dp.project_demand(rec, cl, macro, cfg)
    used = result["projects"].set_index("row_id")
    audit = result["reconciliation"].set_index("year")
    assert used.deferral_years.to_dict() == {"p1": 2, "p2": 0, "p3": 3}
    assert used.deferral_cancelled.to_dict() == {"p1": False, "p2": False, "p3": True}
    assert used.service_year_used.to_dict() == {"p1": 2029, "p2": 2028, "p3": 2030}
    assert (audit.cancelled_records == 1).all()
    # the national path still closes; p3's 90 MW expected load becomes unannounced / unresolved demand from 2030
    np.testing.assert_allclose(result["panel"].groupby("year").demand_expected_mw.sum(), macro.total_avg_mw)
    assert audit.loc[2031, "announced_modelled_mw"] == pytest.approx(100.0)
    assert audit.loc[2031, "unannounced_unresolved_mw"] == pytest.approx(120.0)
    assert audit.loc[2029, "unannounced_unresolved_mw"] == pytest.approx(0.0)


def test_uncapped_deferral_is_unchanged_and_an_invalid_cap_is_rejected():
    from smr_dc_learning.integrated import demand_projection as dp

    cl, rec, macro, cfg = _deferral_inputs()
    used = dp.project_demand(rec, cl, macro, cfg)["projects"].set_index("row_id")
    assert used.deferral_years.to_dict() == {"p1": 2, "p2": 0, "p3": 4} and not used.deferral_cancelled.any()
    cfg["projection"]["max_deferral_years"] = 0
    with pytest.raises(ValueError, match="max_deferral_years"):
        dp.project_demand(rec, cl, macro, cfg)


def test_deferral_summary_splits_candidate_load_by_deferral():
    from smr_dc_learning.integrated.demand_groups import candidate_deferral_summary

    projects = pd.DataFrame(dict(
        row_id=["a", "b", "c", "d"], cluster_id=["n1", "n1", "n2", "n3"], nominal_mw_used=[100.0, 50.0, 80.0, 40.0],
        realized_share=[0.5, 1.0, 0.5, 1.0], service_year_used=[2030, 2036, 2031, 2032], ramp_years_used=[1.0, 1.0, 1.0, 1.0],
        ramp_method=["annual_step"] * 4, deferral_years=[0, 7, 3, 9], deferral_cancelled=[False, False, False, True]))
    mapping = pd.DataFrame(dict(source_cluster_id=["n1", "n2", "n3"], demand_group_id=["G1", "G2", "G1"]))
    groups = pd.DataFrame(dict(demand_group_id=["G1", "G2"], is_smr_candidate=[True, False]))
    out = candidate_deferral_summary(projects, mapping, groups, year=2050).set_index(["scope", "deferral"])
    # candidate G1: a (50 MW, not deferred), b (50 MW, deferred 7 years), d cancelled (0 MW in 2050, counted separately)
    assert out.loc[("smr_candidates", "not_deferred"), "mw"] == pytest.approx(50.0)
    assert out.loc[("smr_candidates", "deferred_over_5_years"), "mw"] == pytest.approx(50.0)
    assert out.loc[("smr_candidates", "deferred_over_5_years"), "share"] == pytest.approx(0.5)
    assert out.loc[("smr_candidates", "cancelled_by_deferral_cap"), "records"] == 1
    assert out.loc[("national", "deferred_1_to_5_years"), "mw"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------------------------------------------
# LBNL 2028 reference point
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (ROOT / "data/inputs/datacenter_forecasts/snapshots").is_dir(),
                    reason="needs the source snapshots in data/inputs/datacenter_forecasts/snapshots (not shipped)")
def test_reference_macro_path_passes_through_the_published_2028_value():
    from smr_dc_learning.integrated.demand import load_config
    from smr_dc_learning.integrated.macro_demand import load_forecast

    cfg = load_config(ROOT / "config/integrated/national_demand.yaml")
    path = load_forecast(ROOT, cfg, range(2026, 2031)).set_index("year")
    assert path.loc[2028, "total_twh"] == pytest.approx(464.0)
    assert path.loc[2028, "provenance_status"] == "source_reported"
    assert path.loc[2030, "total_twh"] == pytest.approx(649.0)
    # log-linear between the printed points: 2026 halfway (in log space) from 192 TWh (2024) to 464 TWh (2028)
    assert path.loc[2026, "total_twh"] == pytest.approx((192.0 * 464.0) ** 0.5)


# ---------------------------------------------------------------------------------------------------------------
# Effective delivery tiers: T3 needs an organised market; a candidate needs at least one tier it can actually hold
# ---------------------------------------------------------------------------------------------------------------
def _non_market_units(precision, level, ba=None):
    from copy import deepcopy

    from tests.test_integrated_demand_groups import fixture

    p, m, c, prices, cfg = fixture()
    # n2 (200 MW pipeline) becomes a single unit in the non-market Southeast
    for frame in (p,):
        mask = frame.cluster_id.eq("n2")
        frame.loc[mask, ["iso", "region", "series_id"]] = ["NONISO_SE", "SOUTHEAST", "MISO:LOUISIANA.HUB"]
        frame.loc[mask, "location_precision"] = precision
        frame.loc[mask, "identity_level"] = level
        frame.loc[mask, "balancing_authority"] = ba
        frame.loc[mask, "candidate_isos"] = "NONISO_SE"
    return p, m, c, prices, deepcopy(cfg)


def _unit(result):
    groups = result["groups"]
    return groups[groups.source_evidence_classes.str.contains("iso|ba_area")].iloc[0]


def test_iso_area_units_have_no_deterministic_tier_in_non_market_regions():
    from smr_dc_learning.integrated import demand_groups as dg

    p, m, c, prices, cfg = _non_market_units("centroid", "iso")
    built = dg.build_demand_groups(p, m, c, cfg)
    result = dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], cfg)
    unit = _unit(result)
    assert unit.group_kind == "iso_area"
    assert unit.smr_tiers_deterministic == "" and unit.smr_tiers_scenario == "T2"
    assert unit.evidence_class_allowed and not unit.is_smr_candidate
    assert unit.candidate_tier == "no_effective_delivery_tier"
    sampled = json.loads(json.dumps(cfg))
    sampled["model"]["smr_eligibility"] = dict(evidence_classes=["territory_proxy", "iso_area"], identity_scenarios="sample")
    result = dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], sampled)
    assert _unit(result).is_smr_candidate          # the sampled identity may open a same-BA path


def test_non_market_iso_and_ba_units_keep_the_tiers_they_can_hold():
    from smr_dc_learning.integrated import demand_groups as dg

    p, m, c, prices, cfg = _non_market_units("precise", "iso")
    built = dg.build_demand_groups(p, m, c, cfg)
    unit = _unit(dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], cfg))
    assert unit.group_kind == "iso_proxy" and unit.smr_tiers_deterministic == "T1" and unit.is_smr_candidate
    p, m, c, prices, cfg = _non_market_units("centroid", "ba", ba="SOCO")
    built = dg.build_demand_groups(p, m, c, cfg)
    unit = _unit(dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], cfg))
    assert unit.group_kind == "ba_area" and unit.smr_tiers_deterministic == "T2" and unit.is_smr_candidate
    subloads = built["subloads"].set_index("demand_group_id")
    assert subloads.loc[unit.demand_group_id, "smr_tiers_deterministic"] == "T2"   # the tiers the edge builder reads


# ---------------------------------------------------------------------------------------------------------------
# Multi-buyer aggregation: small city-centroid units (pooled by the size floor alone) that share a balancing
# authority form one T2/T3 buyer group; a unit that clears the floor keeps its own group
# ---------------------------------------------------------------------------------------------------------------
def _area_units(lat3, pipe2=80.0, pipe3=80.0):
    from copy import deepcopy

    from tests.test_integrated_demand_groups import fixture

    p, m, c, prices, cfg = fixture()
    coords = {"n2": (33.75, -84.39), "n3": (lat3, -84.39)}
    for cid, (lat, lon) in coords.items():
        pmask, mmask = p.cluster_id.eq(cid), m.cluster_id.eq(cid)
        p.loc[pmask, ["lat", "lon"]] = [lat, lon]
        m.loc[mmask, ["lat", "lon"]] = [lat, lon]
        p.loc[pmask, ["iso", "region", "series_id", "balancing_authority"]] = ["NONISO_SE", "SOUTHEAST", "MISO:LOUISIANA.HUB", "SOCO"]
        p.loc[pmask, ["location_precision", "identity_level", "geographic_evidence"]] = ["centroid", "ba", "centroid_only"]
        mw = pipe2 if cid == "n2" else pipe3
        p.loc[pmask & p.year.ge(2035), ["demand_pipeline_expected_mw", "demand_pipeline_nominal_mw"]] = [mw, 3 * mw]
        p.loc[pmask & p.year.ge(2035), "demand_nominal_mw"] = 20.0 + 3 * mw
        p.loc[pmask & p.year.ge(2035), "demand_expected_mw"] = 20.0 + mw
    cfg = deepcopy(cfg)
    cfg["demand"]["grouping"]["pool_single_units_below_nominal_mw"] = 50.0
    cfg["demand"]["inventory"] = {"identity_candidates": {"centroid_area_radius_km": 25.0}}
    return p, m, c, prices, cfg


def test_centroid_units_that_clear_the_pooling_floor_keep_their_own_groups():
    from smr_dc_learning.integrated import demand_groups as dg

    # ~30 km apart, 80 MW expected / 240 MW nominal each: both clear the 50 MW floor alone, so neither merges. A merged
    # group's T2 bound must reach every member, which could cost a unit sites it reaches on its own.
    p, m, c, prices, cfg = _area_units(lat3=34.02)
    built = dg.build_demand_groups(p, m, c, cfg)
    groups = built["groups"][built["groups"].group_kind.eq("ba_area")]
    assert len(groups) == 2 and groups.n_source_nodes.eq(1).all()
    assert groups.enclosing_radius_km.eq(25.0).all()           # each keeps its own plausible-location circle
    assert groups.smr_tiers_deterministic.eq("T2").all()
    members = built["members"].set_index("source_cluster_id")
    assert members.loc[["n2", "n3"], "assignment_reason"].eq("single_facility_city_centroid_plausible_area_shares_one_ba").all()


def test_a_small_centroid_unit_never_joins_a_unit_that_clears_the_floor():
    from smr_dc_learning.integrated import demand_groups as dg

    # n2 (80 MW) clears the floor alone; n3 (7 MW expected / 21 MW nominal plus 20 MW stock = 41 MW) does not. Together
    # they would, but n2 keeps its own group and n3, without a small partner, stays pooled.
    p, m, c, prices, cfg = _area_units(lat3=34.02, pipe3=7.0)
    built = dg.build_demand_groups(p, m, c, cfg)
    kinds = built["mapping"].merge(built["groups"][["demand_group_id", "group_kind", "n_source_nodes"]],
                                   on="demand_group_id").set_index("source_cluster_id")
    assert kinds.loc["n2", "group_kind"] == "ba_area" and kinds.loc["n2", "n_source_nodes"] == 1
    assert kinds.loc["n3", "group_kind"] == "background_pool"


def test_distant_centroid_units_stay_apart_and_a_lone_small_one_is_pooled():
    from smr_dc_learning.integrated import demand_groups as dg

    p, m, c, prices, cfg = _area_units(lat3=36.5, pipe3=9.0)    # ~305 km apart: beyond every radius cap
    built = dg.build_demand_groups(p, m, c, cfg)
    kinds = built["mapping"].merge(built["groups"][["demand_group_id", "group_kind"]], on="demand_group_id").set_index("source_cluster_id")
    assert kinds.loc["n2", "group_kind"] == "ba_area"
    # 9 MW expected / 27 MW nominal plus 20 MW stock = 47 MW: below the 50 MW floor, the lone unit is pooled
    assert kinds.loc["n3", "group_kind"] == "background_pool"
    assert kinds.loc["n3", "source_evidence_class"] == "ba_area"


def test_small_neighbouring_centroid_units_are_pooled_only_when_their_aggregate_stays_small():
    from smr_dc_learning.integrated import demand_groups as dg

    # 7 MW expected / 21 MW nominal plus 20 MW stock = 41 MW each: each alone is below the 50 MW floor, together 82 MW
    p, m, c, prices, cfg = _area_units(lat3=34.02, pipe2=7.0, pipe3=7.0)
    built = dg.build_demand_groups(p, m, c, cfg)
    kinds = built["mapping"].merge(built["groups"][["demand_group_id", "group_kind", "n_source_nodes"]],
                                   on="demand_group_id").set_index("source_cluster_id")
    assert kinds.loc["n2", "group_kind"] == kinds.loc["n3", "group_kind"] == "ba_area"
    assert kinds.loc["n2", "demand_group_id"] == kinds.loc["n3", "demand_group_id"] and kinds.loc["n2", "n_source_nodes"] == 2
    area = built["groups"].set_index("group_kind").loc["ba_area"]
    assert area.electrical_cell_id == "BA:VA:NONISO_SE:SOCO"
    assert area.smr_tiers_deterministic == "T2"                # no private wire for a city centroid, no T3 outside a market
    # member bound: the enclosing radius of the two centroids plus each centroid's 25 km plausible area
    assert area.enclosing_radius_km == pytest.approx(15.0 + 25.0, abs=0.2)
    members = built["members"].set_index("source_cluster_id")
    assert members.loc[["n2", "n3"], "assignment_reason"].eq("small_city_centroid_units_sharing_one_ba_merged_as_multi_buyer_group").all()
    result = dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], cfg)
    unit = result["groups"].set_index("group_kind").loc["ba_area"]
    # screened on the serviceable load: 7 + 7 MW announced (the unknown-contract stock stays locked), group threshold 100
    assert unit.candidate_threshold_mw == 100.0 and unit.sustained_expected_mw == pytest.approx(14.0)
    cfg["demand"]["grouping"]["pool_single_units_below_nominal_mw"] = 90.0   # the aggregate (82 MW) is still too small
    built = dg.build_demand_groups(p, m, c, cfg)
    kinds = built["mapping"].merge(built["groups"][["demand_group_id", "group_kind"]], on="demand_group_id").set_index("source_cluster_id")
    assert kinds.loc["n2", "group_kind"] == kinds.loc["n3", "group_kind"] == "background_pool"


# ---------------------------------------------------------------------------------------------------------------
# SMR-reachable demand waterfall and candidate edge diagnostics (MW-weighted, by reason)
# ---------------------------------------------------------------------------------------------------------------
def _reach_panel():
    rows = [
        # cluster, kind, tier label, effective tiers, iso, pipeline MW, unannounced MW
        ("c_edge", "territory_proxy", "priority_candidate", "T1|T2|T3", "PJM", 500.0, 0.0),
        ("c_t1only", "location_only", "explicit_candidate", "T1", "ERCOT", 300.0, 0.0),
        ("c_nonmkt", "ba_proxy", "priority_candidate", "T1|T2", "NONISO_SE", 200.0, 0.0),
        ("c_far", "territory_proxy", "explicit_candidate", "T1|T2|T3", "MISO", 150.0, 0.0),
        ("c_small", "territory_proxy", "boundary_watchlist", "T1|T2|T3", "PJM", 60.0, 0.0),
        ("c_pool", "background_pool", "background_pool", "", "ERCOT", 40.0, 0.0),
        ("c_excl", "area_scenario", "evidence_class_excluded", "", "PJM", 70.0, 0.0),
        ("c_notier", "iso_area", "no_effective_delivery_tier", "", "NONISO_W", 80.0, 0.0),
        ("c_rr", "regional_residual", "regional_residual_uncertain", "T2|T3", "PJM", 0.0, 1000.0),
        ("c_empty", "territory_proxy", "priority_candidate", "T1|T2|T3", "PJM", 0.0, 0.0),   # candidate group's zero-load subload
    ]
    frame = pd.DataFrame(rows, columns=["cluster_id", "group_kind", "candidate_tier", "smr_tiers_deterministic", "iso",
                                        "demand_pipeline_expected_mw", "demand_unannounced_mw"])
    frame["year"] = 2050
    frame["is_smr_candidate"] = frame.candidate_tier.isin(["priority_candidate", "explicit_candidate", "regional_scenario_candidate"])
    frame["demand_group_id"] = "G-" + frame.cluster_id
    return frame


def test_reachable_waterfall_accounts_every_mw_of_new_load_once():
    from smr_dc_learning.integrated.smr_reach import reachable_waterfall

    panel = _reach_panel()
    edges = pd.DataFrame(dict(cluster_id=["c_edge", "c_edge"], delivery_tier=["T2", "T3"]))
    out = reachable_waterfall(panel, edges, year=2050, residual_share=0.0).set_index("stage").mw
    assert out["national_new_load"] == pytest.approx(2400.0)
    assert out["unannounced_not_serviceable"] == pytest.approx(1000.0)
    assert out["accounting_pools"] == pytest.approx(40.0)
    assert out["evidence_class_not_admitted"] == pytest.approx(70.0)
    assert out["no_effective_delivery_tier"] == pytest.approx(80.0)
    assert out["below_screening_threshold"] == pytest.approx(60.0)
    assert out["candidate_without_usable_edge"] == pytest.approx(650.0)
    assert out["smr_reachable_candidate_load"] == pytest.approx(500.0)
    removed = out.drop(["national_new_load", "smr_reachable_candidate_load"]).sum()
    assert out["national_new_load"] - removed == pytest.approx(out["smr_reachable_candidate_load"])
    shared = reachable_waterfall(panel, edges, year=2050, residual_share=0.25).set_index("stage").mw
    assert shared["unannounced_not_serviceable"] == pytest.approx(750.0)
    assert shared["below_screening_threshold"] == pytest.approx(60.0 + 250.0)   # the residual share that failed the screen


def test_candidates_without_usable_edges_carry_a_reason():
    from smr_dc_learning.integrated.smr_reach import candidate_edge_diagnostics

    panel = _reach_panel()
    edges = pd.DataFrame(dict(cluster_id=["c_edge"], delivery_tier=["T2"]))
    out = candidate_edge_diagnostics(panel, edges, year=2050).set_index("cluster_id")
    # a subload without SMR-serviceable load in the year is not a candidate that lacks an edge
    assert set(out.index) == {"c_edge", "c_t1only", "c_nonmkt", "c_far"}
    assert out.loc["c_edge", "usable_edges"] == 1 and out.loc["c_edge", "reason"] == "has_usable_edge"
    assert out.loc["c_t1only", "reason"] == "identity_limited_private_wire_only" and out.loc["c_t1only", "reason_class"] == "data"
    assert out.loc["c_nonmkt", "reason"] == "outside_organised_market_no_same_iso_path"
    assert out.loc["c_nonmkt", "reason_class"] == "model_scope"
    assert out.loc["c_far", "reason"] == "no_available_site_within_tier_reach" and out.loc["c_far", "reason_class"] == "siting"
    assert out.loc["c_far", "pipeline_expected_mw"] == pytest.approx(150.0)


def test_candidates_outside_a_run_cluster_subset_are_not_reported_as_siting_gaps():
    from smr_dc_learning.integrated.smr_reach import candidate_edge_diagnostics

    panel = _reach_panel()
    edges = pd.DataFrame(dict(cluster_id=["c_edge"], delivery_tier=["T2"]))
    out = candidate_edge_diagnostics(panel, edges, year=2050, run_clusters=["c_edge", "c_t1only"]).set_index("cluster_id")
    assert out.loc["c_far", "reason"] == "outside_run_cluster_subset" and out.loc["c_far", "reason_class"] == "run_scope"
    assert out.loc["c_nonmkt", "reason_class"] == "run_scope"
    assert out.loc["c_t1only", "reason"] == "identity_limited_private_wire_only"      # inside the subset: its own reason
    assert out.loc["c_edge", "reason"] == "has_usable_edge"


def test_a_run_reports_its_reach_waterfall_and_candidate_diagnostics(monkeypatch):
    from smr_dc_learning.integrated import national_inputs
    from tests.test_integrated_pool_eligibility import gated_tables

    cfg, tables, panel = gated_tables()
    panel = panel.assign(candidate_tier="priority_candidate", group_kind="territory_proxy", smr_tiers_deterministic="T1|T2|T3",
                         demand_group_id="G1", demand_pipeline_expected_mw=250.0)
    groups = pd.DataFrame(dict(demand_group_id=["G1"], is_smr_candidate=[True]))
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame(),
        groups=groups, group_years=pd.DataFrame(), group_reconciliation=pd.DataFrame(), full_demand_ledger=panel))
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support")
    assert set(data.edges.edge_id) == {"e_dg", "e_ba"}
    waterfall = data.smr_reach_waterfall.set_index("stage")
    year = int(waterfall.year.iloc[0])
    load = panel[panel.year.eq(year)].drop_duplicates("cluster_id").demand_pipeline_expected_mw.sum()
    assert load > 0 and waterfall.loc["smr_reachable_candidate_load", "mw"] == pytest.approx(load)
    assert waterfall.loc["candidate_without_usable_edge", "mw"] == pytest.approx(0.0)
    diagnostics = data.candidate_edge_diagnostics
    assert (diagnostics.reason == "has_usable_edge").all() and diagnostics.usable_edges.sum() == 2


def test_a_cluster_subset_run_labels_the_candidates_it_left_out(monkeypatch):
    from smr_dc_learning.integrated import national_inputs
    from tests.test_integrated_pool_eligibility import gated_tables

    cfg, tables, panel = gated_tables()
    panel = panel.assign(candidate_tier="priority_candidate", group_kind="territory_proxy", smr_tiers_deterministic="T1|T2|T3",
                         demand_group_id="G1", demand_pipeline_expected_mw=250.0)
    national = pd.concat([panel, panel.assign(cluster_id="c2", demand_group_id="G2")], ignore_index=True)
    groups = pd.DataFrame(dict(demand_group_id=["G1", "G2"], is_smr_candidate=[True, True]))
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=national, supply_cohorts=None, outside_price_paths=None, reconciliation=pd.DataFrame(), projects=pd.DataFrame(),
        groups=groups, group_years=pd.DataFrame(), group_reconciliation=pd.DataFrame(), full_demand_ledger=national))
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", clusters=["c1"])
    diagnostics = data.candidate_edge_diagnostics.set_index("cluster_id")
    assert diagnostics.loc["c1", "reason"] == "has_usable_edge"
    assert diagnostics.loc["c2", "reason"] == "outside_run_cluster_subset" and diagnostics.loc["c2", "reason_class"] == "run_scope"
    assert diagnostics.scope.eq("national_panel_run_cluster_subset").all()


# ---------------------------------------------------------------------------------------------------------------
# Contract bounds reported next to the main result
# ---------------------------------------------------------------------------------------------------------------
def test_suite_summary_puts_the_contract_bound_cells_next_to_the_main_result():
    from smr_dc_learning.integrated.suite import contract_bounds

    heads = pd.DataFrame([
        dict(task_id="policies/P0_48e", family="policies", policy_case="P0_48e", run_status="completed", gwe_ordered=10.0),
        dict(task_id="policies/P1_no_support", family="policies", policy_case="P1_no_support", run_status="completed", gwe_ordered=4.0),
        dict(task_id="matrix/K_existing_contract_bounds/locked", family="matrix", policy_case="P0_48e", run_status="completed", gwe_ordered=10.0),
        dict(task_id="matrix/K_existing_contract_bounds/open", family="matrix", policy_case="P0_48e", run_status="completed", gwe_ordered=17.0),
        dict(task_id="matrix/J_macro_sources/high", family="matrix", policy_case="P0_48e", run_status="completed", gwe_ordered=12.0),
    ])
    out = contract_bounds(heads)
    assert out.contract_case.tolist() == ["main_result", "locked", "open"]
    assert out.set_index("contract_case").gwe_ordered.to_dict() == {"main_result": 10.0, "locked": 10.0, "open": 17.0}
    assert contract_bounds(heads[heads.family.eq("policies")]).empty


def test_market_report_keeps_class_level_tiers_when_unit_tiers_differ_by_market():
    from smr_dc_learning.integrated import demand_groups as dg

    # one ba_area unit outside a market (effective T2) and a territory group in PJM (effective T1|T2|T3)
    p, m, c, prices, cfg = _non_market_units("centroid", "ba", ba="SOCO")
    built = dg.build_demand_groups(p, m, c, cfg)
    result = dg.aggregate_grouped_demand(p, c, prices, built["mapping"], built["subloads"], built["groups"], cfg)
    market = result["market_by_evidence"].drop_duplicates("group_kind").set_index("group_kind")
    assert market.loc["ba_area", "smr_tiers_deterministic"] == dg.EVIDENCE_CLASSES["ba_area"]["deterministic"]
    assert market.loc["territory_proxy", "smr_tiers_deterministic"] == dg.EVIDENCE_CLASSES["territory_proxy"]["deterministic"]
