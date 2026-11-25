"""Regression checks for the executed cost ledger and comparable headline metrics."""

from dataclasses import replace

import pytest

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated.summaries import policy_summary
from tests.test_integrated_ledger_repairs import (
    add_batch,
    add_contract,
    energy,
    fixture,
    ledger_row,
)


def test_resource_capital_uses_social_rate_without_changing_private_finance():
    records, data = fixture()
    add_batch(records)
    result = lg.build_ledgers(records, data, "social")
    row = ledger_row(result["coalition_ledger"])
    expected = 2 * 10 * 1000 * 50 * 1.1 / fin.annuity(0.1, 4)
    assert row.smr_capital_resource_usd == pytest.approx(expected)
    assert row.smr_capital_private_usd == pytest.approx(2 * 10 * 1000 * 50 * 1.05 / fin.annuity(0.05, 4))


@pytest.mark.parametrize("explicit_delivered", [False, True])
def test_backup_reservation_is_charged_on_delivered_mw_once(explicit_delivered):
    records, data = fixture()
    add_batch(records)
    contract = add_contract(records, edge="physical")
    records.flows = [energy(contract, generated=4)]
    row = dict(batch_id="batch", contract_id=contract.contract_id, site_id="s", year=2032, mw=3.)
    if explicit_delivered:
        row["mw_delivered"] = 1.5
    records.backup = [row]
    result = lg.build_ledgers(records, data, "backup")
    assert ledger_row(result["project_operating_ledger"]).backup_cost_usd == pytest.approx(1.5 * 7000)
    assert ledger_row(result["coalition_ledger"]).backup_cost_usd == pytest.approx(1.5 * 7000)
    assert ledger_row(result["anchor_demand_by_cluster_year"]).backup_mw == pytest.approx(1.5)
    buyer = ledger_row(result["buyer_bill_ledger"])
    assert buyer.backup_cost_usd == 0  # Already recovered by the project through its PPA.
    assert buyer.bill_usd == pytest.approx(contract.volume_mwh_per_year * contract.price_usd_per_mwh)


def test_legacy_backup_rows_can_share_a_table_with_identified_batch_rows():
    records, data = fixture()
    add_batch(records)
    contract = add_contract(records, edge="physical")
    records.backup = [
        dict(batch_id="batch", contract_id=contract.contract_id, site_id="s", year=2032, mw=3.),
        dict(site_id="s", year=2033, mw=3.),
    ]
    result = lg.build_ledgers(records, data, "mixed_legacy")
    assert ledger_row(result["coalition_ledger"], year=2033).backup_cost_usd == pytest.approx(1.5 * 7000)


def test_calendar_success_windows_use_the_same_years_for_different_policy_sunsets():
    # Isolate calendar placement; active support makes an unsupported-order
    # event structurally inapplicable, which is covered separately.
    records, data = fixture(ptc=0., premium=0.)
    data.params.cfg["success_windows"] = {"calendar_years": [[2030, 2031], [2032, 2033]], "min_gwe": .1}
    result = lg.build_ledgers(records, data, "windows")
    result["policy_ledger"]["orders_no_project_level_support_mwe"] = 100.
    result["policy_ledger"]["orders_no_policy_dependence_mwe"] = 100.
    result["policy_ledger"]["orders_mwe"] = 100.
    for sunset in (2029, 2050):
        data.params.policy = replace(data.params.policy, support_sunset_year=sunset)
        head = lg.headline(result, data)
        assert set(head["success_windows"]) == {"2030_2031", "2032_2033"}
        assert head["success_window_basis"] == "calendar_years"
        assert head["success_windows_observed"] is True
        assert head["commercialization_success_no_project_support"] is True
    data.params.cfg["success_windows"]["calendar_years"] = [[2035, 2037]]
    head = lg.headline(result, data)
    assert head["success_windows_observed"] is False
    assert head["commercialization_success_no_project_support"] is None


def test_calendar_and_post_sunset_success_are_reported_separately():
    records, data = fixture(years=21, premium=0.)
    data.params.cfg["success_windows"] = {
        "calendar_years": [[2040, 2044], [2045, 2049]],
        "offsets_after_sunset": [[5, 9], [10, 14]], "min_gwe": .1,
    }
    data.params.policy = replace(data.params.policy, support_sunset_year=2040)
    result = lg.build_ledgers(records, data, "extended_support")
    result["policy_ledger"]["orders_mwe"] = 100.
    result["policy_ledger"]["orders_no_project_level_support_mwe"] = 0.
    result["policy_ledger"]["orders_no_policy_dependence_mwe"] = 0.
    head = lg.headline(result, data)
    assert head["success_windows_observed"] is True
    assert head["commercialization_success_no_project_support"] is False
    assert head["commercialization_success_no_policy_dependence"] is False
    assert set(head["post_sunset_success_windows"]) == {"2045_2049", "2050_2054"}
    assert head["post_sunset_success_windows_observed"] is False
    assert head["post_sunset_commercialization_success_no_project_support"] is None
    assert head["post_sunset_commercialization_success_no_policy_dependence"] is None
    data.params.cfg["success_windows"]["calendar_years"] = None
    head = lg.headline(result, data)
    assert head["success_window_basis"] == "offsets_after_sunset"
    assert head["success_windows"] == head["post_sunset_success_windows"]
    assert head["commercialization_success_no_project_support"] is None


def test_headline_reports_candidate_screening_and_mixed_period_cost_scope():
    records, data = fixture()
    records.solves = [dict(year=2030, n_feasible_before_prescreen=10,
                          n_feasible_after_prescreen=6, n_prescreen_excluded=4,
                          optimization_scope="heuristically_screened_candidates")]
    head = lg.headline(lg.build_ledgers(records, data, "screened"), data)
    assert head["prescreen_truncated_any"] is True
    assert head["optimization_scope"] == "heuristically_screened_candidates"
    assert head["resource_cost_includes_penalties"] is True
    assert head["cost_accounting_basis"] == "SMR_capital_annuity_plus_bridge_and_network_start_year_cash"
    records.solves[0].update(n_feasible_after_prescreen=10, n_prescreen_excluded=0,
                             optimization_scope="all_supplied_feasible_candidates")
    head = lg.headline(lg.build_ledgers(records, data, "complete_candidates"), data)
    assert head["prescreen_truncated_any"] is False
    assert head["optimization_scope"] == "all_supplied_feasible_candidates"


def test_policy_table_preserves_cost_scope_penalties_and_both_success_windows():
    records, data = fixture(years=21)
    data.params.cfg["success_windows"] = {
        "calendar_years": [[2040, 2044], [2045, 2049]],
        "offsets_after_sunset": [[5, 9], [10, 14]],
    }
    data.params.policy = replace(data.params.policy, support_sunset_year=2040)
    records.unserved = [dict(cluster_id="a", year=2030, mw=2., reason="unavailable")]
    records.solves = [dict(year=2030, n_prescreen_excluded=4)]
    result = lg.build_ledgers(records, data, "table")
    head = lg.headline(result, data)
    table = policy_summary([dict(result, summary=head, run_id="table", meta={})])
    row = table.iloc[0]
    fields = (
        "supply_resource_cost_excluding_penalties_busd", "supply_resource_cost_excluding_penalties_pv_busd",
        "unserved_energy_penalty_busd", "unserved_energy_penalty_pv_busd",
        "peak_shortfall_penalty_busd", "peak_shortfall_penalty_pv_busd",
        "migration_penalty_busd", "migration_penalty_pv_busd", "cost_scope", "cost_years", "cost_pv_base_year",
        "cost_accounting_basis", "resource_cost_includes_penalties", "success_windows", "success_window_basis",
        "success_windows_observed", "post_sunset_success_windows", "post_sunset_success_windows_observed",
        "post_sunset_commercialization_success_no_project_support",
        "post_sunset_commercialization_success_no_policy_dependence",
        "cap_bound_years_observed", "cap_bound_basis", "prescreen_truncated_any", "prescreen_observed", "optimization_scope",
        "buyer_counterfactual_complete", "buyer_counterfactual_service_complete",
        "buyer_bill_delta_net_of_service_value_busd", "resource_cost_net_of_service_value_busd",
    )
    for field in fields:
        assert row[field] == head[field], field
    assert row.success_no_project_support == head["commercialization_success_no_project_support"]
    assert row.resource_cost_busd == head["resource_cost_busd"]


def test_capacity_saturation_uses_recorded_constraints_not_requested_minus_selected():
    records, data = fixture()
    add_batch(records)
    records.annual = [dict(year=2030, design="d", cap_packs=2, requested_packs=2, deployed_packs=2,
                           cumulative_packs=2, capex_factory_usd_per_kwe=20.,
                           manufacturing_cap_bound=True, national_cap_bound=False)]
    head = lg.headline(lg.build_ledgers(records, data, "saturation"), data)
    assert head["cap_bound_years"] == 1
    assert head["cap_bound_years_observed"] is True
    assert head["cap_bound_basis"] == "capacity_saturated_not_shadow_price"
    del records.annual[0]["manufacturing_cap_bound"]
    del records.annual[0]["national_cap_bound"]
    head = lg.headline(lg.build_ledgers(records, data, "historical"), data)
    assert head["cap_bound_years"] is None
    assert head["cap_bound_years_observed"] is False


def test_supply_cost_is_separated_from_shortfall_and_migration_penalties():
    records, data = fixture(years=1)
    records.outside = [dict(cluster_id="a", year=2030, mw=1., price=100., option="grid")]
    records.unserved = [dict(cluster_id="a", year=2030, mw=2., reason="unavailable")]
    records.states = [dict(cluster_id="a", year=2030, seasonal_peak_backup_mw=0., peak_shortfall_mw=3.)]
    records.migration = [dict(from_cluster="a", to_cluster="b", year=2030, mw=1.)]
    result = lg.build_ledgers(records, data, "separate")
    head = lg.headline(result, data)
    assert head["supply_resource_cost_excluding_penalties_busd"] == pytest.approx(8760 * 100 / 1e9)
    assert head["unserved_energy_penalty_busd"] == pytest.approx(2 * 8760 * 10000 / 1e9)
    assert head["peak_shortfall_penalty_busd"] == pytest.approx(3 * 1e7 / 1e9)
    assert head["migration_penalty_busd"] == pytest.approx(8760 / 1e9)
    assert head["resource_cost_busd"] == pytest.approx(sum(head[k] for k in (
        "supply_resource_cost_excluding_penalties_busd", "unserved_energy_penalty_busd",
        "peak_shortfall_penalty_busd", "migration_penalty_busd")))
    assert head["supply_resource_cost_excluding_penalties_pv_busd"] == pytest.approx(8760 * 100 / 1.1 / 1e9)
    assert head["cost_scope"] == "executed_simulation_period"
    assert head["cost_years"] == [2030, 2030]


def test_clean_service_is_symmetric_and_buyer_delta_deducts_baseline_clean_service():
    records, data = fixture()
    data.clean_service_value = lambda c: 15.
    data.smr_service_value = lambda c, y: 18.
    data.params.supply_paths_enabled = True
    add_batch(records)
    contract = add_contract(records, edge="physical", mw=2.)
    records.flows = [energy(contract, generated=4.)]
    records.outside = [
        dict(cluster_id="a", year=2032, mw=3., price=110., option="grid_cfe_247", clean_firm=True),
        dict(cluster_id="a", year=2032, mw=1., price=100., option="grid", clean_firm=False),
    ]
    records.buyer_counterfactual = [dict(cluster_id="a", year=2032, start_year_cost_usd=0.,
                                        end_year_cost_usd=6 * 8760 * 110., service_value_usd=6 * 8760 * 15.)]
    result = lg.build_ledgers(records, data, "clean")
    actual = (2 * 18 + 3 * 15) * 8760
    baseline = 6 * 15 * 8760
    assert ledger_row(result["coalition_ledger"]).service_value_usd == pytest.approx(actual)
    buyer = ledger_row(result["buyer_bill_ledger"])
    assert buyer.actual_service_value_usd == pytest.approx(actual)
    assert buyer.counterfactual_service_value_usd == pytest.approx(baseline)
    assert buyer.service_value_usd == pytest.approx(actual - baseline)
    assert buyer.bill_delta_net_of_service_value_usd == pytest.approx(-21 * 8760)
    del records.buyer_counterfactual[0]["service_value_usd"]
    historical = lg.build_ledgers(records, data, "missing_baseline_service")
    buyer = ledger_row(historical["buyer_bill_ledger"])
    assert buyer.counterfactual_available
    assert not buyer.counterfactual_service_available
    assert buyer.counterfactual_service_basis == "missing_recorded_service_value"
    assert buyer.bill_delta_net_of_service_value_usd != buyer.bill_delta_net_of_service_value_usd
