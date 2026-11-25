"""Regression tests for planner invariants: finance eligibility, buyer value, delivery timing and shared resources, window
screening, record-level demand draws, priors, frozen contracts, T4 and the dollar basis. Each test states the physical or
financial invariant that a counterexample would violate."""
import copy
from pathlib import Path

import pandas as pd
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import params as pp
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated import priors as pr
from tests.test_integrated_model import coordinator, planner_overrides, tiny_cfg, tiny_tables

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("gurobipy")
CASES = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
MIGRATION = pp.load_yaml(ROOT / "config/integrated/migration_cases.yaml")


@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def build(tables, sets, mode="central", policy="P1_no_support", draw=None, policy_obj=None, **overrides):
    cfg = tiny_cfg(learning_case="none", **overrides)
    pp._deep_update(cfg["model"], planner_overrides(mode))
    params = pp.build_params(ROOT, cfg, policy_obj or CASES[policy], draw=draw, migration_cases=MIGRATION)
    data = co.ModelData(demand=tables["demand"].copy(), sites=tables["sites"].copy(), edges=tables["edges"].copy(), params=params)
    return data, ls.LearningState(copy.deepcopy(sets))


def evaluate(data, state, year=2030):
    f = data.params.deflator(state.dollar_year)
    return ev.evaluate_projects(data.sites, data.edges, data.cluster_frame(year, 1), data.params, {d: state.factory_cost(d) * f for d in state.sets},
                                {d: state.onsite_cost(d, 1) * f for d in state.sets}, year)


def solve(tables, sets, mode="central", **kwargs):
    data, state = build(tables, sets, mode=mode, **kwargs)
    records = coordinator(data, state).run()
    return records, lg.build_ledgers(records, data, "test"), data


def one_site(tables):
    tables["sites"] = tables["sites"].query("site_id == 's_good'").copy()
    tables["edges"] = tables["edges"].query("site_id == 's_good'").copy()
    return tables


# ---- finance eligibility is a batch NPV test, not a price screen -----------------------------------------------
def test_f01_negative_npv_at_cap_is_not_finance_eligible_and_c3_does_not_order(sets):
    for price in (150.0, 160.0, 170.0):
        tables = one_site(tiny_tables(outside_price=price))
        data, state = build(tables, sets)
        row = evaluate(data, state).iloc[0]
        assert row.finance_eligible == (row.npv_at_cap_usd_per_pack >= 0)
        assert row.price_eligible == (row.lcoe_delivered_usd_per_mwh <= row.buyer_cap_usd_per_mwh)
        records, _, _ = solve(tables, sets, decision_years=1)
        if not row.finance_eligible:
            assert sum(c.packs for c in records.commitments) == 0
    # the frozen contract price is the cost-recovery PPA, never above the buyer cap when ordered
    tables = one_site(tiny_tables(outside_price=300.0))
    records, _led, _ = solve(tables, sets, decision_years=1)
    assert len(records.contracts) >= 1
    for k in records.contracts:
        assert k.price_usd_per_mwh <= 300.0 + 1e-6


# ---- buyer value enters the planner objective explicitly; a policy premium does not ----------------------------
def test_f02_service_value_drives_the_planner_but_a_buyer_premium_does_not(sets):
    tables = one_site(tiny_tables(outside_price=100.0))
    tables["demand"]["tier"] = "H"                                    # hyperscale tier carries the CFE value
    cfg_wtp = {"cfe_premium_usd_per_mwh_by_tier": {"H": 80.0, "default": 0.0}, "speed_premium_usd_per_mwh": 0.0}
    # Isolate SMR versus ordinary grid. A clean grid alternative must receive
    # the same value and can correctly win this comparison when it is present.
    outside = {"grid": {"available_from_year": 2026, "clean_firm": False, "adder_usd_per_mwh": 0.}}
    # (a) incremental clean-firm value (outside option is plain grid): C2 counts it in the resource objective
    _, led_v, _ = solve(tables, sets, mode="technical", decision_years=1, wtp=cfg_wtp, outside_options=outside)
    # (b) no value: outside 100 is cheaper than the IPWR77 supply cost -> nothing
    _, led_0, _ = solve(tables, sets, mode="technical", decision_years=1, outside_options=outside, wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 0.0}, "speed_premium_usd_per_mwh": 0.0})
    assert led_0["deployment_by_site_design_year"].empty
    assert led_v["deployment_by_site_design_year"].packs.sum() >= 1
    # (c) a mandated buyer premium raises the buyer cap (projects become finance-eligible) but is a transfer:
    #     the resource objective ignores it, so the planner still orders nothing
    prem = pol.PolicyCase("premium", clean_firm_premium_usd_per_mwh=100.0)
    data3, s3 = build(tables, sets, policy_obj=prem, decision_years=1, wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 0.0}, "speed_premium_usd_per_mwh": 0.0})
    planner = coordinator(data3, s3)
    factory, onsite = planner._costs(2030)
    assert planner._projects(2030, factory, onsite, window_years=1, demand_basis="window").finance_eligible.any()
    r3 = planner.run()
    assert sum(c.packs for c in r3.commitments) == 0
    assert data3.params.objective == "resource_net_of_service_value" and data3.service_value("c1", 2035) == 0.0
    # under the private-cost objective the premium is still an internal transfer: the planner stays at zero
    data3p, s3p = build(tables, sets, policy_obj=prem, decision_years=1, objective="private_cost", wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 0.0}, "speed_premium_usd_per_mwh": 0.0})
    assert sum(c.packs for c in coordinator(data3p, s3p).run().commitments) == 0


# ---- delivery timing, deliverability, cumulative upgrades, shared nodes -----------------------------------------
def test_f03_delivery_waits_for_the_interconnection_lead_time(sets):
    tables = one_site(tiny_tables(outside_price=300.0))
    tables["edges"]["interconnection_lead_years"] = 10.0
    records, _led, data = solve(tables, sets, decision_years=12, lookahead_years=20)
    assert records.commitments, "a cheap SMR should be ordered once the window covers its delivery years"
    first_delivery = min(c.delivery_start_year for c in records.commitments)
    assert first_delivery == min(c.order_year for c in records.commitments) + 10
    assert not any(f["year"] < first_delivery for f in records.flows)
    assert evaluate(data, ls.LearningState(copy.deepcopy(sets))).iloc[0].delivery_year == 2040


def test_f03_delivered_energy_is_generation_times_deliverability(sets):
    tables = one_site(tiny_tables(outside_price=400.0))
    tables["edges"]["deliverability_haircut"] = 0.5
    records, _led, _ = solve(tables, sets, decision_years=7)
    years = sorted({f["year"] for f in records.flows})
    assert years
    y = years[0]
    packs = sum(c.packs for c in records.commitments if c.delivery_start_year <= y)
    delivered = sum(f["mw"] for f in records.flows if f["year"] == y)
    generated = sum(f["mw_generated"] for f in records.flows if f["year"] == y)
    assert delivered <= packs * 77.0 * 0.93 * 0.5 + 1e-6 and abs(delivered - 0.5 * generated) < 1e-6


def test_f03_private_wire_upgrades_are_cumulative_within_the_cap(sets):
    tables = one_site(tiny_tables(outside_price=400.0, demand_mw=1200.0))
    tables["edges"]["upgrade_cap_mw_max"] = 300.0
    tables["edges"]["network_upgrade_cost_usd_per_kw"] = 150.0
    records, _, _ = solve(tables, sets, decision_years=8, allow_tx_upgrades=True)
    assert sum(u["mw"] for u in records.upgrades) <= 300.0 + 1e-6
    for y in sorted({f["year"] for f in records.flows}):
        assert sum(f["mw_generated"] for f in records.flows if f["year"] == y) <= 300.0 + 1e-6


def test_f03_grid_node_capacity_is_shared_by_all_edges_of_the_node(sets):
    tables = one_site(tiny_tables(outside_price=400.0, demand_mw=900.0))
    second = tables["demand"].assign(cluster_id="c2", grid_node_id="cluster-c2")
    tables["demand"] = pd.concat([tables["demand"], second], ignore_index=True)
    e = tables["edges"].copy()
    e["delivery_asset"] = "grid_access"; e["delivery_tier"] = "T2"; e["existing_tx_cap_mw_proxy"] = 300.0; e["upgrade_cap_mw_max"] = 0.0
    tables["edges"] = pd.concat([e, e.assign(cluster_id="c2", edge_id="s_good__c2", cluster_node_id="cluster-c2")], ignore_index=True)
    records, _, _ = solve(tables, sets, decision_years=7, allow_tx_upgrades=False)
    for y in sorted({f["year"] for f in records.flows}):
        assert sum(f["mw_generated"] for f in records.flows if f["year"] == y) <= 300.0 + 1e-6   # one node, one proxy pool


def test_f03_evaluator_ignores_upgrade_room_when_upgrades_are_off(sets):
    tables = one_site(tiny_tables(outside_price=300.0))
    tables["edges"]["upgrade_cap_mw_max"] = 300.0
    data, state = build(tables, sets, allow_tx_upgrades=False)
    row = evaluate(data, state).iloc[0]
    assert row.edge_cap_mw_effective == 0.0 and not row.feasible and "edge_cap_below_pack" in row.reason_codes


# ---- the planner checks resources across clusters and respects the public budget ---------------------------------
def test_f04_planner_cannot_exceed_the_site_slots_across_clusters_or_the_budget(sets):
    tables = one_site(tiny_tables(outside_price=300.0, demand_mw=1200.0))
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 4}'
    second = tables["demand"].assign(cluster_id="c2", grid_node_id="cluster-c2")
    tables["demand"] = pd.concat([tables["demand"], second], ignore_index=True)
    tables["edges"] = pd.concat([tables["edges"], tables["edges"].assign(cluster_id="c2", edge_id="s_good__c2", cluster_node_id="cluster-c2")], ignore_index=True)
    records, _, _ = solve(tables, sets, decision_years=1, manufacturing_limits={"ipwr77": 20})
    assert sum(c.packs for c in records.commitments) <= 4
    tables = one_site(tiny_tables(outside_price=300.0))
    grant = pol.PolicyCase("budget", grant_usd_per_kw=1500.0, public_budget_usd=1.0)
    data, state = build(tables, sets, policy_obj=grant, decision_years=1)
    records = coordinator(data, state).run()
    assert sum(c.packs * 77000.0 * c.grant_usd_per_kw for c in records.commitments) <= 1.0


# ---- candidates are screened against the window demand, so future load can be built ahead -----------------------
def test_f05_future_demand_is_visible_to_the_planner(sets):
    tables = one_site(tiny_tables(outside_price=300.0, demand_mw=1.0))
    new_load = tables["demand"].year >= 2035
    for col in ("demand_nominal_mw", "demand_expected_mw", "demand_fixed_mw"):
        tables["demand"].loc[new_load, col] = 600.0
    tables["demand"].loc[new_load, "demand_pipeline_nominal_mw"] = 599.0
    tables["demand"].loc[new_load, "demand_pipeline_expected_mw"] = 599.0
    records, _, _ = solve(tables, sets, decision_years=1, lookahead_years=12)
    assert sum(c.packs for c in records.commitments) >= 1 and records.commitments[0].order_year == 2030


# ---- demand draws propagate at the record level; migration caps hold --------------------------------------------
def _records_for(cluster_id="c1"):
    return pd.DataFrame([
        dict(row_id="r1", cluster_id=cluster_id, status_group="under_construction", realization_category="under_construction", realization_probability=0.9,
             avg_load_uncalibrated_mw=100.0, calibration_factor=1.0, avg_load_nominal_mw=100.0, avg_load_expected_mw=90.0, service_year_low=2028, service_year_central=2029,
             service_year_high=2031, latency_class="mixed", flexible_class=True, training_like=False, capacity_known=True, operator_class="hyperscale"),
        dict(row_id="r2", cluster_id=cluster_id, status_group="planned", realization_category="planned", realization_probability=0.5,
             avg_load_uncalibrated_mw=200.0, calibration_factor=1.0, avg_load_nominal_mw=200.0, avg_load_expected_mw=100.0, service_year_low=2030, service_year_central=2032,
             service_year_high=2036, latency_class="ai_training", flexible_class=True, training_like=True, capacity_known=True, operator_class="ai_campus"),
    ])


def _national_panel(tables, cfg, records, draw=None):
    """Run real national projection before ModelData, as runner.build_run does."""
    from smr_dc_learning.integrated.demand_projection import project_demand

    years = sorted(tables["demand"].year.unique())
    clusters = pd.DataFrame(dict(site_id=["c1", "future"], avg_load_mw=[100., 0.], future_weight=[0., 1.]))
    macro = pd.DataFrame(dict(year=years, total_avg_mw=[100.] + [1000.] * (len(years) - 1)))
    dcfg = copy.deepcopy(cfg["demand"])
    dcfg["projection"] = dict(ramp_years=3, ramp_method="annual_integral", reconciliation="strict", realization_mode="expected")
    panel = project_demand(records, clusters, macro, dcfg, draw)["panel"]
    panel = panel[panel.cluster_id.eq("c1")]
    old = tables["demand"].drop_duplicates("cluster_id")
    attrs = [c for c in old if c not in panel and c != "existing_load_base_mw"]
    panel = panel.merge(old[["cluster_id", *attrs]], on="cluster_id", validate="many_to_one")
    panel["existing_load_base_mw"] = 100.
    return panel


def test_f06_screening_and_full_share_one_record_level_demand_path(sets):
    tables = one_site(tiny_tables(outside_price=100.0, demand_mw=0.0))
    tables["demand"]["existing_load_base_mw"] = 0.0
    rec = _records_for()
    low = {"demand_realization_under_construction": 0.9, "demand_realization_planned": 0.0, "demand_realization_gw_scale": 0.0}
    cfg = tiny_cfg(learning_case="none")
    params = pp.build_params(ROOT, cfg, CASES["P1_no_support"], draw=low, migration_cases=MIGRATION)
    data = co.ModelData(demand=_national_panel(tables, cfg, rec, low), sites=tables["sites"], edges=tables["edges"], params=params)
    assert data.D[("c1", 2035)] == pytest.approx(190.0)  # 100 stock + 90 commissioned load
    high = dict(low, demand_realization_planned=1.0, service_year_shift_years=3.0)
    params2 = pp.build_params(ROOT, cfg, CASES["P1_no_support"], draw=high, migration_cases=MIGRATION)
    data2 = co.ModelData(demand=_national_panel(tables, cfg, rec, high), sites=tables["sites"], edges=tables["edges"], params=params2)
    assert data2.D[("c1", 2034)] == pytest.approx(175.0)
    assert data2.D[("c1", 2035)] == pytest.approx(223.3333333333)  # 100 stock + 90 UC + first ramp year 200/6
    assert data2.cluster_frame(2035, 1).demand_mw.iloc[0] == pytest.approx(data2.D["c1", 2035])


def test_f06_migration_caps_follow_the_case_and_the_realised_flexible_load():
    tables = one_site(tiny_tables(outside_price=100.0, demand_mw=0.0))
    tables["demand"]["existing_load_base_mw"] = 0.0
    rec = _records_for()
    cfg = tiny_cfg(migration_case="M1")
    params = pp.build_params(ROOT, cfg, CASES["P1_no_support"], draw={"training_flexible_share": 0.6}, migration_cases=MIGRATION)
    panel = _national_panel(tables, cfg, rec)
    data = co.ModelData(demand=panel, sites=tables["sites"], edges=tables["edges"], params=params)
    assert data.Dflex[("c1", 2035)] == pytest.approx(0.1 * (90.0 + 100.0))
    params3 = pp.build_params(ROOT, tiny_cfg(migration_case="M3"), CASES["P1_no_support"], draw={"training_flexible_share": 0.2}, migration_cases=MIGRATION)
    data3 = co.ModelData(demand=panel, sites=tables["sites"], edges=tables["edges"], params=params3)
    assert data3.Dflex[("c1", 2035)] == pytest.approx(20.0)


# ---- bounded priors (covered in test_integrated_tables) and the activity notion ---------------------------------
def test_f07_prior_median_reference_differs_from_deterministic_reference():
    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    ref = table.central()
    assert ref["foak_escalation"] > 0.0 and ref["construction_delay_years"] > 0.0    # prior medians are not the deterministic base


# ---- frozen contracts, PTC in the private cost, NA outside the simulated years -----------------------------------
def test_f08_contract_prices_are_frozen_and_ptc_reaches_the_private_cost(sets):
    tables = one_site(tiny_tables(outside_price=300.0))
    records, led, data = solve(tables, sets, policy="P3_ptc", decision_years=7)
    assert records.contracts
    k = records.contracts[0]
    prices = {f["year"]: f["ppa_price_usd_per_mwh"] for f in records.flows if f["site_id"] == "s_good"}
    for y, price in prices.items():
        assert price == pytest.approx(k.price_in(y))                  # every flow year uses the frozen contract price
    cl = led["coalition_ledger"].set_index("year")
    ptc_years = led["policy_ledger"].set_index("year").ptc_value_usd
    assert ptc_years.sum() > 0
    y = ptc_years[ptc_years > 0].index[0]
    assert cl.loc[y, "private_cost_usd"] < cl.loc[y, "resource_cost_usd"] - 1.0      # PTC and WACC view separate the two costs
    head = lg.headline(led, data)
    assert head["realized_anchor_demand_gw_2040"] is None and head["simulated_years"] == [2030, 2036]
    assert head["fresh_unsupported_orders_2040_2049_gwe"] is None and head["commercialization_success_no_project_support"] is None


# ---- T4 is a financial match, never physical anchor demand --------------------------------------------------------
def test_f09_t4_edges_count_as_contract_matches_not_physical_supply(sets):
    tables = one_site(tiny_tables(outside_price=300.0))
    tables["edges"]["delivery_tier"] = "T4"; tables["edges"]["delivery_asset"] = "financial"; tables["edges"]["eligible_main_case"] = False
    data, state = build(tables, sets, allowed_tiers=["T1", "T2", "T3", "T4"], decision_years=7)
    row = evaluate(data, state).iloc[0]
    assert row.feasible and row.delivery_asset == "financial"
    records = coordinator(data, state).run()
    led = lg.build_ledgers(records, data, "t4")
    assert not records.flows and (led["anchor_demand_by_cluster_year"].demand_realized_smr_mw == 0).all()
    if records.contract_matched:
        assert (led["anchor_demand_by_cluster_year"].contract_matched_mw > 0).any()
    data0, _ = build(tables, sets, decision_years=1)
    assert not evaluate(data0, ls.LearningState(copy.deepcopy(sets))).iloc[0].feasible      # without T4 in allowed_tiers it stays ineligible


# ---- dollar basis and carbon price per outside option ------------------------------------------------------------
def test_f10_carbon_price_applies_to_each_option_through_its_own_emissions(sets):
    tables = one_site(tiny_tables(outside_price=100.0))
    data, _ = build(tables, sets)
    carbon = pol.PolicyCase("carbon", carbon_price_usd_per_t=190.0)
    data.params.policy = carbon
    opts = {o.option_id: o for o in data.params.outside_options(100.0, "none")}
    assert opts["grid"].price_usd_per_mwh == pytest.approx(100.0 + 190.0 * 0.35)
    assert opts["grid_cfe_247"].price_usd_per_mwh == pytest.approx(100.0 + 25.0 + 190.0 * 0.05)
    assert data.params.outside_option(100.0, "none").option_id == "grid_cfe_247"           # the clean option wins under the carbon price
    # dollar basis: the P3 PTC is stated in 2026 dollars and reaches the model in 2024 dollars
    cfg = tiny_cfg()
    p3 = pp.build_params(ROOT, cfg, CASES["P3_ptc"], migration_cases=MIGRATION)
    idx = cfg["price_index"]
    assert p3.policy.ptc_usd_per_mwh == pytest.approx(31.0 * idx[2024] / idx[2026]) and p3.policy.dollar_year == 2024
    assert p3.deflator(2022) == pytest.approx(idx[2024] / idx[2022])
    # O&M and fuel are stated in 2022 USD (learning/designs.py om_dollar_year) and reach the model in 2024 USD
    d = p3.designs["ipwr77"]
    assert d.dollar_year == 2024
    assert (d.fom_usd_per_kwe_yr, d.vom_usd_per_mwh, d.fuel_usd_per_mwh) == pytest.approx(
        tuple(v * idx[2024] / idx[2022] for v in (136.0, 2.6, 11.0)))
    # the P7 pool keeps its own dollar year (Vanatta et al. 2025, 2020 USD); the grant is stated in 2024 USD
    p7 = pp.build_params(ROOT, cfg, CASES["P7_grant_pool"], migration_cases=MIGRATION)
    assert p7.policy.public_budget_usd == pytest.approx(10e9 * idx[2024] / idx[2020])
    assert p7.policy.grant_usd_per_kw == pytest.approx(1500.0)
