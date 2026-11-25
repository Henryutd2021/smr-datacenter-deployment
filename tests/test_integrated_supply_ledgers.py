"""Executed supply cash, frozen buyer cohorts, and point-in-time state totals."""
from copy import deepcopy

import pandas as pd
import pytest

from smr_dc_learning.integrated import ledgers as lg
from tests.test_integrated_ledger_repairs import add_contract, energy, fixture, ledger_row


def supply_fixture(*, years=4):
    records, data = fixture(years=years, ptc=0)
    for name in ("bridge_investments", "bridge_dispatch", "bridge_exits", "cohort_conversions", "buyer_counterfactual"):
        setattr(records, name, [])
    data.params.buyer_discount_rate = 0.25
    data.params.supply_paths_enabled = True
    data.cluster_attr = pd.DataFrame({"cluster_id": ["a", "b"], "state": ["VA", "VA"]}).set_index("cluster_id")
    return records, data


def bridge_records(records):
    records.bridge_investments = [
        dict(asset_id="gas", cluster_id="a", technology="gas", kind="onsite", mw=2.0,
             year_started=2031, year_available=2031, retire_year=2035, sunk=False,
             capex_usd_per_kw=0.5, capital_cost_usd=1000.0),
        dict(asset_id="old", cluster_id="a", technology="grid", kind="grid", mw=1.0,
             year_started=2030, year_available=2030, retire_year=2035, sunk=True,
             capex_usd_per_kw=999, capital_cost_usd=0.0),
    ]
    records.bridge_dispatch = [dict(asset_id="gas", cluster_id="a", technology="gas", kind="onsite",
        year=2031, mw=2.0, capacity_mw=3.0, firm_capacity_mw=2.4, price=10.0,
        variable_cost_usd=175200.0, fixed_om_cost_usd=60.0, lease_cost_usd=90.0)]
    records.outside = [dict(asset_id="gas", cluster_id="a", option="gas", kind="onsite", year=2031,
                            mw=2.0, price=10.0)]
    records.bridge_exits = [dict(asset_id="gas", cluster_id="a", technology="gas", kind="onsite", year=2032,
        mw=1.0, cost_usd=100.0, early_exit_cost_usd=50.0, lease_buyout_usd=60.0,
        retirement_cost_usd=10.0, residual_value_usd=20.0)]
    records.cohort_conversions = [dict(cohort_id="old-grid", cluster_id="a", contract_id="existing",
        batch_id="batch", order_year=2030, year=2032, retire_year=2050, mw=1.0, current_supply="grid",
        switching_cost_usd=300.0, conversion_cost_usd=200.0, exit_cost_usd=100.0,
        evidence_status="source", contract_case="evidence")]
    # Keep unrelated unmet-load penalties out of this cash-flow fixture.
    records.unserved = [dict(cluster_id=c, year=y, mw=0.0)
                        for c in ["a", "b"] for y in range(2030, 2034)]


def test_existing_cohort_flow_is_not_relabelled_as_new_demand():
    records, data = supply_fixture()
    contract = add_contract(records, edge="physical", mw=3)
    contract.load_kind, contract.cohort_id = "existing", "old-grid"
    records.flows = [energy(contract)]
    result = lg.build_ledgers(records, data, "cohort")
    row = ledger_row(result["anchor_demand_by_cluster_year"])
    assert row.new_load_anchored_mw == 0
    assert row.existing_load_replaced_mw == 3
    assert row.load_split_basis == "frozen_contract"
    assert result["flows"].load_kind.tolist() == ["existing"]
    assert result["flows"].cohort_id.tolist() == ["old-grid"]
    assert result["contracts"].load_kind.tolist() == ["existing"]
    assert result["contracts"].cohort_id.tolist() == ["old-grid"]


def test_new_existing_and_financial_contracts_keep_disjoint_volume():
    records, data = supply_fixture()
    for cid, kind, mw, edge in [("new", "new", 1, "physical"), ("old", "existing", 2, "physical"),
                               ("vppa", "financial", 10, "financial")]:
        contract = add_contract(records, contract_id=cid, edge=edge, mw=mw)
        contract.load_kind = kind
        contract.cohort_id = "old-grid" if kind == "existing" else None
        target = records.contract_matched if kind == "financial" else records.flows
        target.append(energy(contract))
    result = lg.build_ledgers(records, data, "split")
    row = ledger_row(result["anchor_demand_by_cluster_year"])
    assert row.demand_realized_smr_mw == 3
    assert row.new_load_anchored_mw == 1
    assert row.existing_load_replaced_mw == 2
    assert row.contract_matched_mw == 10


def test_flow_cannot_contradict_its_frozen_contract_cohort():
    records, data = supply_fixture()
    contract = add_contract(records, edge="physical")
    contract.load_kind, contract.cohort_id = "existing", "old-grid"
    records.flows = [dict(energy(contract), load_kind="new")]
    with pytest.raises(ValueError, match="load_kind"):
        lg.build_ledgers(records, data, "conflict")


def test_unlabelled_modern_flow_remains_unclassified_instead_of_new_first():
    records, data = supply_fixture()
    records.flows = [dict(edge_id="physical", site_id="s", design="d", cluster_id="a",
        year=2030, mw=3.0, mw_generated=6.0, ppa_price_usd_per_mwh=100.0, contract_id="")]
    result = lg.build_ledgers(records, data, "unclassified")
    row = ledger_row(result["anchor_demand_by_cluster_year"], year=2030)
    assert row.new_load_anchored_mw == 0
    assert row.existing_load_replaced_mw == 0
    assert row.unclassified_smr_mw == 3
    state = result["state_supply_snapshots"].query("state == 'VA' and year == 2030").iloc[0]
    assert state.unclassified_smr_mw == 3


def test_bridge_costs_are_in_both_ledgers_once_with_correct_pv_timing():
    records, data = supply_fixture()
    bridge_records(records)
    before = deepcopy(vars(records))
    result = lg.build_ledgers(records, data, "bridge")
    buyer = result["buyer_bill_ledger"].query("cluster_id == 'a'").set_index("year")
    resource = result["coalition_ledger"].set_index("year")
    assert buyer.loc[2031, "outside_cost_usd"] == 175200
    assert buyer.loc[2031, "bill_usd"] == 176350
    assert buyer.loc[2031, "bridge_capital_cost_usd"] == 1000
    assert buyer.loc[2031, "bridge_fixed_om_cost_usd"] == 60
    assert buyer.loc[2031, "bridge_lease_cost_usd"] == 90
    assert buyer.loc[2032, "bill_usd"] == 400
    assert buyer.loc[2032, "bridge_exit_net_cost_usd"] == 100
    assert buyer.loc[2032, "bridge_residual_value_usd"] == 20
    assert buyer.loc[2032, "cohort_switching_cost_usd"] == 300
    assert buyer.loc[2031, "bill_pv_usd"] == pytest.approx(1000 / 1.25 + 175350 / 1.25**2)
    assert buyer.loc[2032, "bill_pv_usd"] == pytest.approx(400 / 1.25**2)
    assert resource.loc[2031, "resource_cost_usd"] == 176350
    assert resource.loc[2032, "resource_cost_usd"] == 400
    assert resource.loc[2031, "objective_pv_usd"] == pytest.approx(1000 / 1.1 + 175350 / 1.1**2)
    assert resource.loc[2032, "resource_cost_pv_usd"] == pytest.approx(400 / 1.1**2)
    assert resource.loc[2032, "objective_pv_usd"] == pytest.approx(400 / 1.1**2)
    assert resource.bridge_capital_cost_usd.sum() == 1000
    assert resource.cohort_switching_cost_usd.sum() == 300
    assert result["bridge_dispatch"].variable_cost_usd.sum() == 175200
    assert result["bridge_exits"].residual_value_usd.sum() == 20
    assert result["cohort_conversions"].switching_cost_usd.sum() == 300
    assert vars(records) == before


def test_idle_bridge_capacity_still_pays_lease_and_fixed_om():
    records, data = supply_fixture()
    bridge_records(records)
    records.bridge_dispatch[0].update(mw=0.0, variable_cost_usd=0.0)
    records.outside[0]["mw"] = 0.0
    result = lg.build_ledgers(records, data, "idle")
    assert ledger_row(result["buyer_bill_ledger"], year=2031).bill_usd == 1150


def test_exact_executed_buyer_counterfactual_replaces_scalar_grid_baseline():
    records, data = supply_fixture()
    bridge_records(records)
    records.buyer_counterfactual = [
        dict(cluster_id="a", year=2031, decision_year=2030, executed=False,
             start_year_cost_usd=999999, end_year_cost_usd=999999),
        dict(cluster_id="a", year=2031, decision_year=2031, executed=True,
             start_year_cost_usd=2000, end_year_cost_usd=300000),
    ]
    result = lg.build_ledgers(records, data, "baseline")
    bill = ledger_row(result["buyer_bill_ledger"], year=2031)
    assert bill.counterfactual_available
    assert bill.counterfactual_bill_usd == 302000
    assert bill.counterfactual_bill_pv_usd == pytest.approx(2000 / 1.25 + 300000 / 1.25**2)
    assert bill.bill_delta_usd == -125650
    assert bill.bill_delta_pv_usd == pytest.approx(-1000 / 1.25 - 124650 / 1.25**2)
    assert len(result["buyer_counterfactual"]) == 2  # Retain forecast rows in the audit only.


def test_bridge_run_without_recorded_baseline_does_not_invent_one():
    records, data = supply_fixture()
    bridge_records(records)
    result = lg.build_ledgers(records, data, "missing_baseline")
    bill = ledger_row(result["buyer_bill_ledger"], year=2031)
    assert not bill.counterfactual_available
    assert pd.isna(bill.counterfactual_bill_usd)
    assert pd.isna(bill.bill_delta_usd)
    assert pd.isna(lg.headline(result, data)["buyer_bill_delta_busd"])


def test_state_snapshots_are_mw_at_each_year_and_changes_between_snapshots():
    records, data = supply_fixture(years=21)
    for year, cluster, kind, mw in [(2030, "a", "existing", 1), (2035, "a", "existing", 2),
                                   (2035, "a", "new", 1), (2035, "b", "new", 2)]:
        records.flows.append(dict(edge_id="physical", site_id="s", design="d", cluster_id=cluster,
            year=year, mw=mw, mw_generated=mw * 2, ppa_price_usd_per_mwh=100, contract_id="",
            load_kind=kind, cohort_id="old-grid" if kind == "existing" else None))
    for year, cluster, kind, mw in [(2030, "a", "grid", 5), (2030, "b", "grid", 6),
                                   (2035, "a", "grid", 2), (2035, "a", "onsite", 1),
                                   (2035, "b", "grid", 3), (2035, "b", "onsite", 1)]:
        records.outside.append(dict(cluster_id=cluster, year=year, kind=kind, option=kind, mw=mw, price=100))
    result = lg.build_ledgers(records, data, "snapshots")
    table = result["state_supply_snapshots"].set_index(["state", "year"])
    assert set(table.index.get_level_values("year")) == {2030, 2035, 2040, 2045, 2050}
    row = table.loc[("VA", 2035)]
    assert row.demand_effective_mw == 12
    assert row.new_load_anchored_mw == 3
    assert row.existing_load_replaced_mw == 2
    assert row.grid_supply_mw == 5
    assert row.onsite_supply_mw == 2
    assert row.total_supply_mw == 12
    assert row.net_change_smr_mw == 4
    assert row.net_change_grid_mw == -6
    assert row.net_change_onsite_mw == 2
    assert row.net_change_demand_mw == 0
    assert pd.isna(table.loc[("VA", 2030), "net_change_smr_mw"])


def test_snapshot_years_outside_execution_remain_unobserved():
    records, data = supply_fixture(years=6)
    result = lg.build_ledgers(records, data, "short")
    table = result["state_supply_snapshots"].set_index(["state", "year"])
    assert table.loc[("VA", 2035), "observed"]
    assert not table.loc[("VA", 2040), "observed"]
    assert pd.isna(table.loc[("VA", 2040), "demand_effective_mw"])
    assert pd.isna(table.loc[("VA", 2040), "net_change_smr_mw"])


@pytest.mark.parametrize("new", [False, True])
def test_real_gurobi_supply_records_reconcile_frozen_cohorts_and_bridge_cash(new):
    from smr_dc_learning.integrated.learning_state import build_component_sets
    from tests.test_integrated_supply_paths import ROOT, cohort, setup, technology

    components = build_component_sets(ROOT, ["ipwr77"], "none")
    tech = technology("onsite", fuel_usd_per_mwh=500., lifetime_years=6,
                      fixed_om_usd_per_kw_yr=40., lease_usd_per_kw_yr=10., residual_value_fraction=0.2)
    cohorts = [] if new else [cohort(current_supply="onsite", conversion_cost_usd_per_kw=50.)]
    coordinator = setup(components, new=new, cohorts=cohorts, bridge=True, techs={"onsite": tech})
    records = coordinator.run()
    assert records.contracts
    result = lg.build_ledgers(records, coordinator.data, "real_supply")
    annual = result["anchor_demand_by_cluster_year"].set_index(["cluster_id", "year"])
    for year in range(2030, 2037):
        row = annual.loc[("c1", year)]
        physical = sum(r["mw"] for r in records.flows if r["year"] == year)
        assert row.new_load_anchored_mw == pytest.approx(physical if new else 0.)
        assert row.existing_load_replaced_mw == pytest.approx(0. if new else physical)
        assert row.onsite_supply_mw + physical + row.demand_unserved_mw == pytest.approx(200.)
    resource = result["coalition_ledger"]
    assert resource.outside_cost_usd.sum() == pytest.approx(sum(r["variable_cost_usd"] for r in records.bridge_dispatch))
    assert resource.bridge_capital_cost_usd.sum() == pytest.approx(sum(r["capital_cost_usd"] for r in records.bridge_investments))
    assert resource.bridge_exit_net_cost_usd.sum() == pytest.approx(sum(r["cost_usd"] for r in records.bridge_exits))
    assert resource.bridge_lease_cost_usd.sum() == pytest.approx(sum(r["lease_cost_usd"] for r in records.bridge_dispatch))
    assert resource.cohort_switching_cost_usd.sum() == pytest.approx(sum(r["switching_cost_usd"] for r in records.cohort_conversions))
