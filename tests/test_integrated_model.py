"""Integrated model layer: policy instruments, learning state, evaluator and the central planner on a hand-checkable case.

Planner variants used by the tests: ``central`` (finance-feasible, the default), ``technical`` (participation constraints
off) and ``no_smr`` (the counterfactual baseline)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import candidates
from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated import priors as pr

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("gurobipy")


# ---------------------------------------------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------------------------------------------
def test_policy_cases_load_and_itc_ptc_exclusive():
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    p0 = cases["P0_48e"]
    assert p0.itc(2033) == 0.30 and p0.itc(2034) == 0.225 and p0.itc(2036) == 0.0
    assert p0.project_supported(2035) and not p0.project_supported(2036)
    assert cases["P2_itc_extended"].itc(2050) == 0.30
    assert cases["P3_ptc"].ptc_eligible(2032) and not cases["P3_ptc"].ptc_eligible(2036) and cases["P3_ptc"].itc(2032) == 0.0
    with pytest.raises(ValueError, match="ITC and PTC"):
        pol.PolicyCase("x", itc_schedule={2030: 0.3}, ptc_usd_per_mwh=31.0)
    g = cases["P6_loan_guarantee"]
    assert g.wacc(0.07, 2032) == pytest.approx(0.05) and g.wacc(0.07, 2040) == pytest.approx(0.07)


def test_policy_draw_shifts_sunset_and_scales_credit():
    p0 = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P0_48e"]
    d = p0.with_draw({"policy_sunset_shift_years": 2, "policy_credit_value_multiplier": 0.8})
    assert d.itc(2037) == pytest.approx(0.15 * 0.8) and d.itc(2035) == pytest.approx(0.30 * 0.8) and d.support_sunset_year == 2037


# ---------------------------------------------------------------------------------------------------------------
# learning
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "base")


def test_learning_tiers_come_from_the_single_workbook_set(sets):
    """The only learning cases are the workbook tiers; the paper's two-rate set and the Vanatta ablations are gone."""
    base = sets["ipwr77"]
    none = ls.apply_learning_case(base, "none")
    assert none.factory_cost(64) == pytest.approx(none.factory_cost(1)) and none.onsite_cost(8) == pytest.approx(none.onsite_cost(1))
    low, high = ls.apply_learning_case(base, "low"), ls.apply_learning_case(base, "high")
    assert low.effective_learning_rates()["factory"] <= base.effective_learning_rates()["factory"] <= high.effective_learning_rates()["factory"]
    assert low.factory_cost(64) >= base.factory_cost(64) >= high.factory_cost(64)
    esc = ls.apply_learning_case(base, "base", foak_escalation=0.5)
    assert esc.total_c1() == pytest.approx(1.5 * base.total_c1())
    half = ls.apply_learning_case(base, "base", factory_lr_multiplier=0.5)
    assert half.factory_cost(64) > base.factory_cost(64) and half.onsite_cost(8) == pytest.approx(base.onsite_cost(8))
    for case in ("paper", "factory_only", "onsite_only", "negative_onsite", "nonsense"):
        with pytest.raises(ValueError):
            ls.apply_learning_case(base, case)
    assert ls.LEARNING_CASES == ("none", "base", "low", "high")


def test_learning_state_advances_only_with_executed_orders(sets):
    st = ls.LearningState(sets, clock="order")
    c1 = st.factory_cost("ipwr77")
    st.record_orders(2030, {"ipwr77": 3}, {"ipwr77": 5})
    assert st.units("ipwr77") == 3 and st.factory_cost("ipwr77") < c1
    cod = ls.LearningState(sets, clock="cod")
    cod.record_orders(2030, {"ipwr77": 3}, {"ipwr77": 5})
    assert cod.units("ipwr77") == 0 and cod.factory_cost("ipwr77") == pytest.approx(c1)      # nothing commissioned yet
    cod.advance_to(2034)
    assert cod.units("ipwr77") == 0
    cod.advance_to(2035)
    assert cod.units("ipwr77") == 3


# ---------------------------------------------------------------------------------------------------------------
# tiny world: one cluster, two sites, one design, hand-checkable economics
# ---------------------------------------------------------------------------------------------------------------
def tiny_cfg(**model_overrides):
    cfg = yaml.safe_load(open(ROOT / "config/integrated/base.yaml"))
    m = cfg["model"]
    m.update(designs=["ipwr77"], first_commercial_year={"ipwr77": 2030}, start_year=2030, decision_years=3, lookahead_years=8, batch_years=1, allow_tx_upgrades=True,
             fuel_supply={"enabled": False}, national_manufacturing_cap_mwe_per_yr=None,
             evaluator_prescreen={"enabled": False}, solver={"name": "gurobi", "io": "python", "threads": 1, "mip_gap": 1e-6, "mip_gap_abs_usd": None,
                     "time_limit_s": 120})
    m["participation"] = {"enabled": True, "buyer_bill_constraint": True, "buyer_pooling": "individual", "project_npv_filter": True, "public_budget_usd": None, "manufacturer_min_batch": {}}
    m["firmness"] = {"critical_share": 1.0, "standby_usd_per_kw_yr": 0.0}
    m.update(model_overrides)
    return cfg


def tiny_tables(outside_price=120.0, demand_mw=600.0):
    years = range(2026, 2050)
    rows = []
    for y in years:
        rows.append(dict(cluster_id="c1", year=y, demand_existing_mw=demand_mw, demand_pipeline_nominal_mw=0.0, demand_pipeline_expected_mw=0.0,
                         demand_nominal_mw=demand_mw, demand_expected_mw=demand_mw, demand_fixed_mw=demand_mw, demand_flexible_mw=0.0,
                         demand_training_like_mw=0.0, status_mix="operating:1.00", service_year_central=0,
                         operator_class="hyperscale", hyperscale_share=1.0, clean_firm_willingness_score=0.5, clean_firm_requirement="none",
                         latency_class="mixed", migration_elasticity_case="none", evidence_tier="A:1.00", uncertainty_distribution_id="", state="VA", iso="PJM",
                         region="PJM", balancing_authority="PJM", utility="U", lat=39.0, lon=-77.4, outside_price_usd_per_mwh=outside_price,
                         retail_price_usd_per_mwh=np.nan, tier="W", fibre_access_score=0.9, x_albers=0.0, y_albers=0.0,
                         existing_load_base_mw=demand_mw, demand_flexible_expected_mw=0.0, grid_node_id="cluster-c1"))
    demand = pd.DataFrame(rows)
    mods = json.dumps({"ipwr77": 24})
    sites = pd.DataFrame([
        dict(site_id="s_good", site_type="existing_nuclear", name="good", lat=39.0, lon=-77.4, x_albers=0.0, y_albers=0.0, state="VA", county_fips=1, iso="PJM",
             balancing_authority="PJM", utility="U", siting_scenario_availability="S7", patch_area_ha=60.0, compact_core_ha_by_archetype="{}",
             max_modules_by_archetype=mods, capacity_count_basis=candidates.MODULE_CAPACITY_BASIS, dist_tx_ge230kv_m=100.0, dist_substation_ge230kv_m=100.0, dist_ix_facility_m=1000.0, dist_water_source_m=100.0,
             dist_datacenter_m=1000.0, state_gate=0, earliest_licensing_start_year=2028, earliest_order_year=2030, available_from_year=None, evidence_level="A",
             plant_mw_intertie=1000.0, nearest_cluster_id="c1", nearest_cluster_km=1.0, substation_max_kv=500.0, substation_lines=4.0, substation_km=0.1,
             state_gate_class=0, state_gate_blocked=False, grid_node_id="plant-s_good", site_class="main", area_basis="screened_patch_area"),
        dict(site_id="s_late", site_type="siting_patch", name="late", lat=39.1, lon=-77.5, x_albers=10_000.0, y_albers=0.0, state="VA", county_fips=1, iso="PJM",
             balancing_authority="PJM", utility="U", siting_scenario_availability="S2", patch_area_ha=60.0, compact_core_ha_by_archetype="{}",
             max_modules_by_archetype=mods, capacity_count_basis=candidates.MODULE_CAPACITY_BASIS, dist_tx_ge230kv_m=100.0, dist_substation_ge230kv_m=100.0, dist_ix_facility_m=1000.0, dist_water_source_m=100.0,
             dist_datacenter_m=1000.0, state_gate=0, earliest_licensing_start_year=2031, earliest_order_year=2033, available_from_year=None, evidence_level="C",
             plant_mw_intertie=0.0, nearest_cluster_id="c1", nearest_cluster_km=10.0, substation_max_kv=500.0, substation_lines=4.0, substation_km=0.1,
             state_gate_class=0, state_gate_blocked=False, grid_node_id="sub-1", site_class="main", area_basis="screened_patch_area"),
    ])
    edges = pd.DataFrame([
        dict(edge_id="s_good__c1", site_id="s_good", cluster_id="c1", delivery_tier="T1", mode="btm", delivery_asset="new_private_wire", same_utility=True,
             same_balancing_authority=True, same_iso=True, same_state=True, distance_km=1.0, dist_tx_ge230kv_m=100.0, dist_substation_ge230kv_m=100.0,
             grid_access_score=0.9, fibre_access_score=0.9, existing_tx_cap_mw_proxy=0.0, upgrade_cap_mw_max=2000.0, delivery_adder_usd_per_mwh=2.0,
             interconnection_lead_years=1.0, network_upgrade_cost_usd_per_kw=0.0, edge_capacity_mw=2000.0, deliverability_haircut=1.0, evidence_level="A/T1",
             eligible_main_case=True, site_type="existing_nuclear", site_node_id="plant-s_good", cluster_node_id="cluster-c1"),
        dict(edge_id="s_late__c1", site_id="s_late", cluster_id="c1", delivery_tier="T1", mode="btm", delivery_asset="new_private_wire", same_utility=True,
             same_balancing_authority=True, same_iso=True, same_state=True, distance_km=10.0, dist_tx_ge230kv_m=100.0, dist_substation_ge230kv_m=100.0,
             grid_access_score=0.9, fibre_access_score=0.9, existing_tx_cap_mw_proxy=0.0, upgrade_cap_mw_max=2000.0, delivery_adder_usd_per_mwh=2.0,
             interconnection_lead_years=1.0, network_upgrade_cost_usd_per_kw=0.0, edge_capacity_mw=2000.0, deliverability_haircut=1.0, evidence_level="C/T1",
             eligible_main_case=True, site_type="siting_patch", site_node_id="sub-1", cluster_node_id="cluster-c1"),
    ])
    return dict(demand=demand, sites=sites, edges=edges, _synthetic_panel=True,
                dir=ROOT / "data/processed/synthetic_test_panel")  # label only; no input directory exists for the synthetic panel


#: planner variants as model overrides
PLANNER_OVERRIDES = {"central": {}, "technical": {"participation": {"enabled": False}}, "no_smr": {"smr_allowed": False}}


def planner_overrides(mode: str, extra: dict | None = None) -> dict:
    import copy
    out = copy.deepcopy(PLANNER_OVERRIDES[mode])
    out.update(copy.deepcopy(extra or {}))
    return out


def coordinator(data, state, **kw):
    return co.Coordinator(data, state, smr_allowed=data.params.smr_allowed, **kw)


def build(cfg, tables, mode="central", policy="P1_no_support", **kw):
    from smr_dc_learning.integrated import runner
    return runner.build_run(cfg, tables, policy_id=policy, overrides=planner_overrides(mode, kw.pop("overrides", None)), **kw)


def test_evaluator_lcoe_matches_hand_calculation():
    cfg = tiny_cfg()
    tables = tiny_tables(demand_mw=143.22)
    data, _state = build(cfg, tables)
    p = data.params
    fac = {"ipwr77": 1500.0}; ons = {"ipwr77": 3500.0}
    cy = data.cluster_frame(2030, 1)
    proj = ev.evaluate_projects(tables["sites"], tables["edges"], cy, p, fac, ons, 2030)
    row = proj[(proj.site_id == "s_good")].iloc[0]
    d = p.designs["ipwr77"]
    w = 0.07
    ct, lt = d.construction_years, d.lifetime_years
    from smr_dc_learning.integrated import finance as fin
    spec = fin.BatchSpec(capex_usd_per_kw=5000.0, cap_mw=d.cap_mwe, construction_years=ct, lifetime_years=lt, wacc=w, capacity_factor=d.availability,
                         fom_usd_per_kw_yr=d.fom_usd_per_kwe_yr, vc_usd_per_mwh=d.vc_usd_per_mwh, adder_usd_per_mwh=2.0, tenor_years=20,
                         tail_price_usd_per_mwh=0.8 * row.outside_price_usd_per_mwh, upgrade_usd_per_kw=0.0)
    assert row.lcoe_delivered_usd_per_mwh == pytest.approx(spec.lcoe()["total"], rel=1e-9)
    assert row.ppa_cost_recovery_usd_per_mwh == pytest.approx(spec.cost_recovery_ppa(), rel=1e-9)
    assert spec.npv(row.ppa_cost_recovery_usd_per_mwh) == pytest.approx(0.0, abs=1e-3)
    assert row.packs == 2                                                      # 143.22 MW demand / (77 MW x 0.93) individual modules
    assert row.feasible and row.cod_year == 2030 + ct and row.delivery_year == 2030 + ct
    late = proj[proj.site_id == "s_late"].iloc[0]
    assert not late.feasible and "site_not_available" in late.reason_codes


def test_no_smr_baseline_serves_everything_from_the_outside_option():
    cfg = tiny_cfg()
    tables = tiny_tables()
    data, state = build(cfg, tables, "no_smr")
    rec = coordinator(data, state).run()
    led = lg.build_ledgers(rec, data, "no_smr")
    assert led["deployment_by_site_design_year"].empty
    ad = led["anchor_demand_by_cluster_year"]
    assert (ad.demand_realized_smr_mw == 0).all() and (ad.demand_outside_mw == 600.0).all()
    assert led["buyer_bill_ledger"].bill_delta_usd.abs().max() < 1e-6


@pytest.mark.parametrize("mode", ["technical", "central"])
def test_cheap_smr_is_built_and_expensive_one_is_not(mode):
    tables = tiny_tables(outside_price=200.0, demand_mw=143.22)  # exactly two available 77 MW modules
    cfg = tiny_cfg()
    data, state = build(cfg, tables, mode)
    rec = coordinator(data, state).run()
    led = lg.build_ledgers(rec, data, mode)
    dep = led["deployment_by_site_design_year"]
    assert dep.modules.sum() == 2 and set(dep.site_id) == {"s_good"}
    assert dep.mwe.sum() == pytest.approx(154.0)
    assert dep.order_year.min() == 2030
    ad = led["anchor_demand_by_cluster_year"].set_index("year")
    assert ad.loc[2030, "demand_realized_smr_mw"] == 0.0
    assert len(led["contracts"]) >= 1 and (led["contracts"].price_usd_per_mwh > 0).all()
    expensive = tiny_tables(outside_price=40.0)
    data2, state2 = build(cfg, expensive, mode)
    rec2 = coordinator(data2, state2).run()
    assert lg.build_ledgers(rec2, data2, mode)["deployment_by_site_design_year"].empty


def test_participation_constraints_block_what_the_technical_optimum_would_build():
    """The finance-feasible planner is the technical optimum plus participation constraints on the same objective:
    it never orders more modules than the technical optimum."""
    cfg = tiny_cfg()
    cfg["model"]["wtp"] = {"cfe_premium_usd_per_mwh_by_tier": {"default": 0.0}, "speed_premium_usd_per_mwh": 0.0}
    blocked = False
    for price in (150.0, 160.0):
        tables = tiny_tables(outside_price=price)
        d2, s2 = build(cfg, tables, "technical")
        dep2 = lg.build_ledgers(coordinator(d2, s2).run(), d2, "technical")["deployment_by_site_design_year"]
        d3, s3 = build(cfg, tables, "central")
        dep3 = lg.build_ledgers(coordinator(d3, s3).run(), d3, "central")["deployment_by_site_design_year"]
        assert dep3.modules.sum() <= dep2.modules.sum()
        blocked |= dep3.modules.sum() < dep2.modules.sum()
    assert blocked, "the fixture must exercise a binding finance constraint"


def test_manufacturing_cap_binds_and_learning_never_rewrites_frozen_costs():
    tables = tiny_tables(outside_price=200.0, demand_mw=1200.0)
    cfg = tiny_cfg(manufacturing_limits={"ipwr77": 1})
    data, state = build(cfg, tables, "technical")
    rec = coordinator(data, state).run()
    led = lg.build_ledgers(rec, data, "cap")
    dep = led["deployment_by_site_design_year"].sort_values("order_year")
    assert dep.modules.tolist() == [1, 1, 1] and dep.order_year.tolist() == [2030, 2031, 2032]
    costs = dep.capex_factory_usd_per_kwe.tolist()
    assert costs[0] > costs[1] > costs[2]                                          # factory learning with the order clock
    first = rec.commitments[0]
    assert first.capex_factory_usd_per_kwe == pytest.approx(costs[0])           # frozen at the terms it was ordered with
    # onsite learning follows completed modules (COD milestone): three modules ordered in consecutive years, none completed
    # before the third order, so all three carry the first-module onsite cost
    assert dep.capex_onsite_usd_per_kwe.nunique() == 1
    ob = led["manufacturer_orderbook"]
    assert (ob.ordered_modules <= ob.cap_modules).all()


def test_policy_ledger_does_not_double_count_itc_and_ptc():
    tables = tiny_tables(outside_price=200.0)
    cfg = tiny_cfg()
    for pid in ("P0_48e", "P3_ptc"):
        data, state = build(cfg, tables, "technical", policy=pid)
        led = lg.build_ledgers(coordinator(data, state).run(), data, pid)
        pl = led["policy_ledger"]
        if pid == "P0_48e":      # ITC cash arrives at placed-in-service (beyond a 3-year run); the obligation is booked at order
            assert pl.itc_obligation_pv_usd.sum() > 0 and pl.itc_committed_beyond_horizon_pv_usd.iloc[0] > 0
            assert pl.ptc_value_usd.sum() == 0 and pl.ptc_obligation_pv_usd.sum() == 0
        else:
            assert pl.itc_value_usd.sum() == 0 and pl.itc_obligation_pv_usd.sum() == 0 and pl.ptc_obligation_pv_usd.sum() > 0
        assert (pl.public_support_usd == pl.itc_value_usd + pl.ptc_value_usd + pl.grant_value_usd).all()   # guarantee saving is reported apart


def test_common_random_numbers_and_seeded_draws():
    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    a = table.sample(8, seed=3)
    b = table.sample(8, seed=3)
    pd.testing.assert_frame_equal(a, b)        # the same draw table serves every policy case
    assert a.draw_kind.iloc[0] == "prior_median_reference"
