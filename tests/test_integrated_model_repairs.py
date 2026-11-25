"""Acceptance invariants of the central planner and its ledgers."""
import copy
import json

import pandas as pd
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import policy as pol
from tests.test_integrated_model import ROOT, coordinator, tiny_cfg, tiny_tables
from tests.test_integrated_review_regressions import _national_panel, _records_for, build, one_site


@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def run(tables, sets, mode="central", **kwargs):
    kwargs.setdefault("solver", {"name": "gurobi", "io": "python", "threads": 1, "mip_gap": 1e-6, "mip_gap_abs_usd": None,
                                  "time_limit_s": 60})
    data, state = build(tables, copy.deepcopy(sets), mode=mode, **kwargs)
    planner = coordinator(data, state)
    records = planner.run()
    return records, lg.build_ledgers(records, data, "repairs"), data, planner


def test_window_boundary_never_provides_free_capital(sets):
    records, _, _, _ = run(one_site(tiny_tables(outside_price=80.0)), sets, mode="technical",
                           decision_years=1, lookahead_years=5, objective="resource_cost")
    assert not records.commitments


def test_stored_contract_volume_is_the_selected_delivery_volume(sets):
    records, ledgers, _, _ = run(one_site(tiny_tables(outside_price=300.0, demand_mw=200.0)),
                                 sets, decision_years=6, lookahead_years=8)
    assert records.contracts and records.flows
    assert records.contracts[0].volume_mwh_per_year == pytest.approx(200.0 * 8760.0)
    assert "project_finance_ledger" in ledgers
    assert (ledgers["project_finance_ledger"].npv_usd >= -1.0).all()


def test_committed_site_cannot_bypass_new_order_finance(sets):
    policy = pol.PolicyCase("one_year", itc_schedule={2030: 0.5})
    records, _, _, _ = run(one_site(tiny_tables(outside_price=120.0)), sets, policy_obj=policy,
                           decision_years=2, lookahead_years=5, manufacturing_limits={"ipwr77": 1})
    assert not any(c.order_year > 2030 and c.ppa_price_usd_per_mwh > 120.0 + 1e-6 for c in records.commitments)


def test_multiple_contract_vintages_keep_their_own_flow_prices(sets):
    records, _, _, _ = run(one_site(tiny_tables(outside_price=300.0)), sets,
                           manufacturing_limits={"ipwr77": 1}, decision_years=7, lookahead_years=12)
    assert len(records.contracts) >= 2
    contracts = {c.contract_id: c for c in records.contracts}
    for flow in records.flows:
        assert flow["contract_id"] in contracts
        assert flow["ppa_price_usd_per_mwh"] == pytest.approx(contracts[flow["contract_id"]].price_in(flow["year"]))


def test_planner_enforces_existing_load_turnover(sets):
    records, _, _, _ = run(one_site(tiny_tables(outside_price=300.0)), sets,
                           decision_years=1, existing_load_turnover={"case": "new_only"})
    assert not records.commitments


def test_planner_can_contract_future_load_before_its_service_year(sets):
    tables = one_site(tiny_tables(outside_price=300.0, demand_mw=1.0))
    later = tables["demand"].year >= 2035
    for col in ("demand_nominal_mw", "demand_expected_mw", "demand_fixed_mw"):
        tables["demand"].loc[later, col] = 600.0
    for col in ("demand_pipeline_nominal_mw", "demand_pipeline_expected_mw"):
        tables["demand"].loc[later, col] = 599.0
    records, _, _, _ = run(tables, sets, decision_years=1, lookahead_years=12)
    assert sum(c.packs for c in records.commitments) >= 1


def test_planner_keeps_edges_for_joint_small_loads(sets):
    tables = one_site(tiny_tables(outside_price=1500.0, demand_mw=10.0))
    tables["demand"] = pd.concat([tables["demand"], tables["demand"].assign(cluster_id="c2", grid_node_id="cluster-c2")], ignore_index=True)
    tables["edges"] = pd.concat([tables["edges"], tables["edges"].assign(cluster_id="c2", edge_id="s_good__c2")], ignore_index=True)
    records, _, _, _ = run(tables, sets, mode="technical", decision_years=1, lookahead_years=12)
    assert sum(c.packs for c in records.commitments) >= 1


def test_outside_power_cannot_arrive_before_available_year(sets):
    options = {"grid": {"adder_usd_per_mwh": 0.0, "clean_firm": False,
                        "emission_t_per_mwh": 0.35, "available_from_year": 2040}}
    records, _, _, _ = run(one_site(tiny_tables(outside_price=100.0)), sets,
                           decision_years=1, outside_options=options)
    assert sum(r["mw"] for r in records.outside if r["year"] == 2030) == pytest.approx(0.0)


def test_backup_limit_is_shared_by_sites_serving_one_cluster(sets):
    tables = tiny_tables(outside_price=400.0)
    tables["sites"]["max_modules_by_archetype"] = json.dumps({"ipwr77": 1})
    tables["sites"]["earliest_order_year"] = 2030
    records, _, _, _ = run(tables, sets, decision_years=6, lookahead_years=20,
                           adequacy_states={"backup_cap_mw_per_cluster": 100.0},
                           firmness={"critical_share": 1.0, "standby_usd_per_kw_yr": 50.0})
    backup = sum(r["mw"] for r in records.backup if r["year"] == 2035)
    assert 0.0 < backup <= 100.0 + 1e-6


def test_m3_only_uses_realized_training_load_at_each_year(sets):
    tables = one_site(tiny_tables(outside_price=100.0, demand_mw=0.0))
    data, _ = build(tables, sets, migration_case="M3", draw={"training_flexible_share": 0.2})
    panel = _national_panel(tables, tiny_cfg(), _records_for())
    data = co.ModelData(panel, tables["sites"], tables["edges"], data.params)
    assert data.Dflex[("c1", 2030)] == pytest.approx(0.0)
    assert data.Dflex[("c1", 2032)] == pytest.approx(100.0 / 6 * 0.2)
    assert data.Dflex[("c1", 2033)] == pytest.approx(100.0 / 2 * 0.2)
    assert data.Dflex[("c1", 2035)] == pytest.approx(20.0)


def test_public_support_budget_includes_ptc_commitments(sets):
    policy = pol.PolicyCase("ptc_budget", ptc_usd_per_mwh=30.0, public_budget_usd=1.0)
    records, ledgers, _, _ = run(one_site(tiny_tables(outside_price=300.0)), sets,
                                 policy_obj=policy, decision_years=1)
    assert not records.commitments
    assert ledgers["policy_ledger"].ptc_obligation_pv_usd.sum() <= 1.0 + 1e-6


def test_positive_t4_generation_reaches_financial_and_policy_ledgers(sets):
    tables = one_site(tiny_tables(outside_price=500.0))
    tables["edges"]["delivery_tier"] = "T4"
    tables["edges"]["delivery_asset"] = "financial"
    tables["edges"]["eligible_main_case"] = False
    records, ledgers, _, _ = run(tables, sets, policy="P3_ptc", objective="private_cost",
                                 allowed_tiers=["T4"], decision_years=7, lookahead_years=20)
    assert records.contract_matched and not records.flows
    assert ledgers["policy_ledger"].ptc_value_usd.sum() > 0
    assert ledgers["coalition_ledger"].export_net_revenue_usd.sum() > 0
    assert ledgers["anchor_demand_by_cluster_year"].demand_realized_smr_mw.sum() == 0.0


def test_shared_receiving_node_cannot_be_spent_twice(sets):
    tables = one_site(tiny_tables(outside_price=50.0, demand_mw=80.0))
    tables["demand"] = pd.concat([tables["demand"], tables["demand"].assign(cluster_id="c2")], ignore_index=True)
    tables["demand"]["grid_node_id"] = "shared_receiver"
    tables["demand"]["receiving_node_capacity_mw"] = 100.0
    records, _, _, _ = run(tables, sets, mode="no_smr", decision_years=1)
    assert sum(r["mw"] for r in records.outside) <= 100.0 + 1e-6
    assert sum(r["mw"] for r in records.unserved) >= 60.0 - 1e-6


def test_peak_state_changes_feasibility_not_just_reported_cost(sets):
    tables = one_site(tiny_tables(outside_price=50.0, demand_mw=100.0))
    records, _, _, _ = run(tables, sets, mode="no_smr", decision_years=1,
                           adequacy_states={"seasonal_peak_factor": 1.5, "outside_capacity_mw_per_cluster": 110.0})
    assert sum(r["peak_shortfall_mw"] for r in records.states) == pytest.approx(40.0)


def test_zero_capacity_or_network_receiver_cannot_accept_workload(sets):
    tables = one_site(tiny_tables(outside_price=100.0, demand_mw=100.0))
    receiver = tables["demand"].assign(cluster_id="c2", demand_existing_mw=0.0,
                                      demand_pipeline_expected_mw=0.0, demand_pipeline_nominal_mw=0.0,
                                      demand_expected_mw=0.0, demand_nominal_mw=0.0, fibre_access_score=0.0)
    tables["demand"] = pd.concat([tables["demand"], receiver], ignore_index=True)
    data, _ = build(tables, sets, migration_case="M2")
    assert data.receiving_capacity("c2", 2035) == 0.0


def test_existing_ptc_survives_when_no_new_batches_fit(sets):
    tables = one_site(tiny_tables(outside_price=500.0))
    tables["sites"]["max_modules_by_archetype"] = json.dumps({"ipwr77": 2})
    records, ledgers, _, _ = run(tables, sets, policy="P3_ptc", objective="private_cost",
                                 decision_years=7, lookahead_years=8)
    assert records.commitments
    policy = ledgers["policy_ledger"].set_index("year")
    assert policy.loc[2036, "ptc_value_usd"] > 0.0
    audit = ledgers["objective_audit"]
    assert audit.residual_usd.abs().max() < 1.0


@pytest.mark.parametrize("mode", ["technical", "central"])
@pytest.mark.parametrize("objective", ["private_cost", "resource_net_of_service_value"])
def test_executed_window_costs_reconcile_with_independent_ledgers(sets, mode, objective):
    tables = one_site(tiny_tables(outside_price=300.0, demand_mw=200.0))
    tables["edges"]["network_upgrade_cost_usd_per_kw"] = 200.0
    records, ledgers, _, _ = run(tables, sets, mode=mode, policy="P3_ptc", objective=objective,
                                 decision_years=7, lookahead_years=8,
                                 firmness={"critical_share": 1.0, "standby_usd_per_kw_yr": 50.0})
    assert records.commitments
    executed = pd.DataFrame(records.window_costs).query("executed").set_index("year")
    coalition = ledgers["coalition_ledger"].set_index("year")
    assert executed.forecast_objective_pv_usd.to_numpy() == pytest.approx(coalition.objective_pv_usd.to_numpy(), abs=1.0)
