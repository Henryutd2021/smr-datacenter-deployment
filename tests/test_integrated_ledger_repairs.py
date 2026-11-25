"""Hand-checked batch, buyer, VPPA, and public-support ledger regressions."""

from types import SimpleNamespace

import pandas as pd
import pytest

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated.policy import PolicyCase

HOURS = 8760.0


def fixture(*, years=6, start=2030, premium=13.0, ptc=10.0):
    design = SimpleNamespace(
        cap_mwe=10.0, availability=0.8, construction_years=1, lifetime_years=4,
        fom_usd_per_kwe_yr=3.0, vc_usd_per_mwh=4.0,
    )
    policy = PolicyCase(
        "test", ptc_usd_per_mwh=ptc, ptc_years=3, ptc_order_years=(2030, 2031),
        clean_firm_premium_usd_per_mwh=premium, allow_itc_and_ptc=True,
    )
    params = SimpleNamespace(
        start_year=start, decision_years=years, designs={"d": design}, policy=policy,
        wacc=0.05, social_rate=0.1, cost_basis_year=2024, objective="private_cost",
        cfg={"firmness": {"standby_usd_per_kw_yr": 7.0}, "export_price_factor": 0.8,
             "participation": {}, "migration_penalty_usd_per_mwh": 1.0},
        deflator=lambda year: 1.0,
    )
    outside = SimpleNamespace(price_usd_per_mwh=100.0, option_id="grid", available_from_year=2030)
    edge = dict(site_id="s", cluster_id="a", lead_years=2, existing_mw=100,
                upgrade_cap_mw=0, site_node="node", adder_usd_per_mwh=0.0)
    edges = {
        "financial": SimpleNamespace(**edge, edge_id="financial", tier="T4", asset="financial", haircut=1.0),
        "physical": SimpleNamespace(**edge, edge_id="physical", tier="T2", asset="grid", haircut=0.5),
    }
    keys = [(c, y) for c in ["a", "b"] for y in range(start, start + years)]
    data = SimpleNamespace(
        params=params, clusters=["a", "b"], outside={"a": outside, "b": outside},
        sites=pd.DataFrame([{"site_id": "s", "nearest_cluster_id": "a"}]), edge_attr=edges,
        D={key: 6.0 for key in keys}, D_new={key: 2.0 for key in keys},
        D_exist={key: 4.0 for key in keys}, service_value=lambda c, y: 5.0,
    )
    records = SimpleNamespace(**{name: [] for name in (
        "commitments", "contracts", "flows", "contract_matched", "outside", "backup", "export",
        "migration", "upgrades", "annual", "solves", "eligibility", "learning", "states",
        "project_finance", "unserved", "objective_audit",
    )})
    return records, data


def add_batch(records, *, batch_id="batch", order=2030, cod=2031, delivery=2032,
              retire=2035, packs=2, itc=0.0, grant=0.0):
    batch = SimpleNamespace(
        batch_id=batch_id, site_id="s", design="d", order_year=order, packs=packs,
        cod_year=cod, delivery_start_year=delivery, retire_year=retire,
        capex_factory_usd_per_kwe=20.0, capex_onsite_usd_per_kwe=30.0,
        itc=itc, grant_usd_per_kw=grant, wacc=0.05, national_unit_index=1,
        supported=True, policy_dependent=True, contract_id="", ppa_price_usd_per_mwh=0.0,
        cluster_id=None, contracted_mw=0.0,
    )
    records.commitments.append(batch)
    return batch


def add_contract(records, *, contract_id="k1", batch_id="batch", cluster="a", edge="financial",
                 order=2030, delivery=2032, retire=2035, price=100.0, mw=2.0):
    contract = SimpleNamespace(
        contract_id=contract_id, batch_id=batch_id, site_id="s", design="d", cluster_id=cluster,
        edge_id=edge, order_year=order, delivery_start_year=delivery, tenor_years=2,
        end_year=delivery + 2, price_usd_per_mwh=price, tail_price_usd_per_mwh=60.0,
        volume_mwh_per_year=mw * HOURS, packs=2, retire_year=retire,
        backup_mw=3.0, network_cost_usd=1000.0,
    )
    records.contracts.append(contract)
    return contract


def energy(contract, *, year=2032, mw=None, generated=None):
    mw = contract.volume_mwh_per_year / HOURS if mw is None else mw
    return dict(batch_id=contract.batch_id, contract_id=contract.contract_id, edge_id=contract.edge_id,
                site_id=contract.site_id, cluster_id=contract.cluster_id, design=contract.design,
                year=year, mw=mw, mw_generated=mw if generated is None else generated,
                ppa_price_usd_per_mwh=contract.price_usd_per_mwh)


def ledger_row(table, *, year=2032, cluster="a"):
    subset = table[table.year == year]
    if "cluster_id" in table:
        subset = subset[subset.cluster_id == cluster]
    assert len(subset) == 1
    return subset.iloc[0]


@pytest.mark.parametrize("price", [100.0, 60.0])
def test_t4_vppa_cash_conservation_and_grid_supply_unchanged(price):
    records, data = fixture()
    add_batch(records)
    contract = add_contract(records, price=price)
    records.contract_matched.append(energy(contract))
    records.outside.append(dict(cluster_id="a", year=2032, mw=6.0, price=100.0, option="grid"))
    records.backup.append(dict(batch_id="batch", site_id="s", year=2032, mw=3.0))
    led = lg.build_ledgers(records, data, "vppa")
    bill = ledger_row(led["buyer_bill_ledger"])
    assert bill.bill_usd == pytest.approx(6 * HOURS * 100 + (price - 80) * 2 * HOURS)
    assert bill.smr_mwh == 0
    assert bill.outside_mwh == 6 * HOURS
    assert bill.vppa_settlement_usd == pytest.approx((price - 80) * 2 * HOURS)
    assert bill.backup_cost_usd == 0
    assert bill.clean_firm_premium_usd == 0
    project = ledger_row(led["project_operating_ledger"])
    assert project.vppa_market_revenue_usd == pytest.approx(80 * 2 * HOURS)
    assert project.vppa_settlement_usd == bill.vppa_settlement_usd
    assert project.revenue_usd == pytest.approx(price * 2 * HOURS)
    assert project.revenue_usd == pytest.approx(project.vppa_market_revenue_usd + bill.vppa_settlement_usd)
    coalition = ledger_row(led["coalition_ledger"])
    assert coalition.export_net_revenue_usd == pytest.approx((80 - 4) * 2 * HOURS)
    assert coalition.ptc_received_usd == pytest.approx(10 * 2 * HOURS)
    assert ledger_row(led["anchor_demand_by_cluster_year"]).demand_realized_smr_mw == 0


def test_physical_multiple_contracts_use_actual_frozen_payments_without_extra_fees():
    records, data = fixture()
    add_batch(records)
    first = add_contract(records, contract_id="k1", edge="physical", price=100, mw=1)
    second = add_contract(records, contract_id="k2", cluster="b", edge="physical", price=150, mw=0.5)
    records.flows = [energy(first, generated=2), energy(second, generated=1)]
    records.backup = [dict(batch_id="batch", site_id="s", year=2032, mw=3.0)]
    led = lg.build_ledgers(records, data, "physical")
    a = ledger_row(led["buyer_bill_ledger"])
    b = ledger_row(led["buyer_bill_ledger"], cluster="b")
    assert a.bill_usd == pytest.approx(100 * HOURS)
    assert b.bill_usd == pytest.approx(150 * 0.5 * HOURS)
    assert a.backup_cost_usd == b.backup_cost_usd == 0
    assert a.clean_firm_premium_usd == b.clean_firm_premium_usd == 0
    assert set(led["contracts"].contract_id) == {"k1", "k2"}
    assert set(led["contracts"].batch_id) == {"batch"}
    assert led["contracts"].volume_mwh_per_year.sum() == 1.5 * HOURS
    project = ledger_row(led["project_operating_ledger"])
    assert project.revenue_usd == pytest.approx(a.bill_usd + b.bill_usd)
    assert project.generated_mwh == pytest.approx(3 * HOURS)


def test_ptc_uses_actual_batch_generation_including_t4_and_export_without_vintage_averaging():
    records, data = fixture()
    add_batch(records, batch_id="eligible")
    add_batch(records, batch_id="expired", order=2025, cod=2026, delivery=2026, retire=2035)
    eligible = add_contract(records, batch_id="eligible", contract_id="k1", mw=2)
    expired = add_contract(records, batch_id="expired", contract_id="k2", edge="physical", mw=4)
    records.contract_matched = [energy(eligible)]
    records.flows = [energy(expired, generated=8)]
    records.export = [dict(batch_id="eligible", site_id="s", design="d", year=2032, mw=1, price=70)]
    led = lg.build_ledgers(records, data, "actual")
    assert ledger_row(led["coalition_ledger"]).ptc_received_usd == pytest.approx(3 * HOURS * 10)
    assert ledger_row(led["policy_ledger"], year=2033).ptc_value_usd == pytest.approx(3 * HOURS * 10)
    assert ledger_row(led["policy_ledger"], year=2032).ptc_value_usd == 0
    project = led["project_operating_ledger"].set_index(["batch_id", "year"])
    assert project.loc[("eligible", 2032), "generated_mwh"] == 3 * HOURS
    assert project.loc[("expired", 2032), "ptc_earned_usd"] == 0


def test_delayed_delivery_does_not_restart_ptc_window_and_obligations_use_contract_volume():
    records, data = fixture(years=7)
    add_batch(records, delivery=2033, retire=2036)
    contract = add_contract(records, delivery=2033, retire=2036, mw=1)
    records.contract_matched = [energy(contract, year=y) for y in (2033, 2034, 2035)]
    led = lg.build_ledgers(records, data, "delay")
    policy = led["policy_ledger"].set_index("year")
    assert policy.ptc_value_usd.sum() == pytest.approx(HOURS * 10)
    assert policy.loc[2034, "ptc_value_usd"] == pytest.approx(HOURS * 10)
    assert policy.loc[2030, "ptc_obligation_pv_usd"] == pytest.approx(HOURS * 10 / 1.1**4)
    assert policy.loc[2035, "ptc_value_usd"] == 0


def test_actual_curtailment_changes_payments_and_credits_without_rewriting_frozen_obligations():
    records, data = fixture()
    add_batch(records)
    contract = add_contract(records, edge="physical", mw=2, price=100)
    records.flows = [energy(contract, mw=0.5, generated=1)]
    led = lg.build_ledgers(records, data, "curtailed")
    assert ledger_row(led["buyer_bill_ledger"]).smr_ppa_cost_usd == 0.5 * HOURS * 100
    assert ledger_row(led["policy_ledger"], year=2033).ptc_value_usd == HOURS * 10
    expected_commitment = 4 * HOURS * 10 * (1 / 1.1**3 + 1 / 1.1**4)
    assert ledger_row(led["policy_ledger"], year=2030).ptc_obligation_pv_usd == pytest.approx(expected_commitment)


def test_merchant_export_forecast_is_included_once_in_frozen_fiscal_obligations():
    records, data = fixture(years=2)
    add_batch(records)
    add_contract(records, mw=2)
    generation = [HOURS, 3 * HOURS, 3 * HOURS, 3 * HOURS]
    expected_ptc = 10 * HOURS * (1 / 1.1**2 + 3 / 1.1**3 + 3 / 1.1**4)
    records.project_finance = [dict(batch_id="batch", order_year=2030, export_mw=1.0,
                                    generation_mwh_by_operating_year=generation,
                                    budget_commitment_pv_usd=expected_ptc)]
    led = lg.build_ledgers(records, data, "forecast")
    row = ledger_row(led["policy_ledger"], year=2030)
    assert row.ptc_obligation_pv_usd == pytest.approx(expected_ptc)
    assert row.finance_budget_residual_usd == pytest.approx(0, abs=1e-7)
    assert led["policy_ledger"].ptc_value_usd.sum() == 0


def test_t4_does_not_receive_physical_service_value_in_core_objective():
    records, data = fixture()
    data.params.objective = "resource_net_of_service_value"
    add_batch(records)
    contract = add_contract(records)
    records.contract_matched = [energy(contract)]
    led = lg.build_ledgers(records, data, "financial_only")
    coalition = ledger_row(led["coalition_ledger"])
    assert coalition.service_value_usd == 0
    assert coalition.resource_cost_net_of_service_value_usd == coalition.resource_cost_usd
    assert ledger_row(led["buyer_bill_ledger"]).service_value_usd == 0


def test_contract_tail_price_is_used_if_legacy_record_omits_price():
    records, data = fixture()
    add_batch(records)
    contract = add_contract(records, edge="physical", mw=1, price=100)
    row = energy(contract, year=2034, generated=2)
    del row["ppa_price_usd_per_mwh"]
    records.flows = [row]
    led = lg.build_ledgers(records, data, "tail")
    assert ledger_row(led["buyer_bill_ledger"], year=2034).smr_ppa_cost_usd == 60 * HOURS


@pytest.mark.parametrize("basis", ["grant_only", "annual_cash"])
def test_explicit_budget_bases_do_not_disguise_other_public_support(basis):
    records, data = fixture()
    data.params.cfg["participation"]["public_budget_basis"] = basis
    add_batch(records, itc=0.2, grant=2)
    contract = add_contract(records)
    records.contract_matched = [energy(contract)]
    led = lg.build_ledgers(records, data, basis)
    policy = led["policy_ledger"]
    assert policy.itc_obligation_pv_usd.sum() > 0
    assert policy.ptc_obligation_pv_usd.sum() > 0
    if basis == "grant_only":
        assert policy.public_budget_charge_usd.sum() == 40000
        assert policy.public_budget_used_usd.iloc[-1] == 40000
    else:
        assert policy.public_budget_charge_usd.tolist() == policy.public_support_usd.tolist()
        assert policy.public_budget_used_usd.tolist() == policy.public_support_usd.tolist()


def test_budget_itc_ptc_grant_commitments_share_start_year_pv_and_match_finance_records():
    records, data = fixture(years=2)
    add_batch(records, order=2031, cod=2032, delivery=2033, retire=2036, itc=0.2, grant=2)
    add_contract(records, order=2031, delivery=2033, retire=2036, mw=2)
    expected_itc = 200000 / 1.1**2
    expected_grant = 40000 / 1.1
    expected_ptc = 2 * HOURS * 10 * (1 / 1.1**4 + 1 / 1.1**5)
    expected = expected_itc + expected_grant + expected_ptc
    records.project_finance = [dict(batch_id="batch", order_year=2031, npv_at_contract_usd=42,
                                    budget_commitment_pv_usd=expected)]
    led = lg.build_ledgers(records, data, "budget")
    row = ledger_row(led["policy_ledger"], year=2031)
    assert row.itc_obligation_pv_usd == pytest.approx(expected_itc)
    assert row.grant_obligation_pv_usd == pytest.approx(expected_grant)
    assert row.ptc_obligation_pv_usd == pytest.approx(expected_ptc)
    assert row.public_budget_charge_usd == pytest.approx(expected)
    assert row.public_budget_used_usd == pytest.approx(expected)
    assert row.finance_budget_residual_usd == pytest.approx(0)
    assert led["project_finance_ledger"].npv_at_contract_usd.tolist() == [42]
    schedule = led["public_support_schedule"]
    assert set(schedule.pv_base_year) == {2030}
    assert schedule.pv_total.sum() == pytest.approx(expected)
    assert led["policy_ledger"].ptc_committed_beyond_horizon_pv_usd.iloc[0] == pytest.approx(expected_ptc)


def test_loan_guarantee_saving_is_separate_from_public_cash_and_budget():
    records, data = fixture(ptc=0)
    batch = add_batch(records)
    batch.wacc = 0.03
    add_contract(records)
    led = lg.build_ledgers(records, data, "guarantee")
    policy = led["policy_ledger"]
    assert policy.loan_guarantee_borrower_saving_usd.sum() > 0
    assert policy.loan_guarantee_exposure_usd.sum() > 0
    assert policy.public_support_usd.sum() == 0
    assert policy.public_budget_charge_usd.sum() == 0


def test_migration_split_uses_effective_new_demand_and_outside_bills_use_actual_prices():
    records, data = fixture()
    records.migration = [dict(from_cluster="a", to_cluster="b", year=2032, mw=1)]
    records.flows = [dict(edge_id="physical", site_id="s", design="d", cluster_id=c,
                          year=2032, mw=3, mw_generated=6, ppa_price_usd_per_mwh=100, contract_id="")
                     for c in ["a", "b"]]
    records.outside = [dict(cluster_id="a", year=2032, mw=2, price=120, option="alternate")]
    led = lg.build_ledgers(records, data, "migration")
    a = ledger_row(led["anchor_demand_by_cluster_year"])
    b = ledger_row(led["anchor_demand_by_cluster_year"], cluster="b")
    assert a.new_load_anchored_mw == 1
    assert a.existing_load_replaced_mw == 2
    assert b.new_load_anchored_mw == 3
    assert b.existing_load_replaced_mw == 0
    bill = ledger_row(led["buyer_bill_ledger"])
    assert bill.outside_cost_usd == pytest.approx(2 * HOURS * 120)
    assert bill.counterfactual_bill_usd == pytest.approx(5 * HOURS * 100)


def test_buyer_baseline_uses_the_available_year_specific_outside_option():
    records, data = fixture(years=1)
    available = SimpleNamespace(price_usd_per_mwh=140, option_id="available", available_from_year=2030)
    data.outside_at = lambda cluster, year: available if cluster == "a" else None
    records.outside = [dict(cluster_id="a", year=2030, mw=6, price=140, option="available")]
    led = lg.build_ledgers(records, data, "available")
    bill = ledger_row(led["buyer_bill_ledger"], year=2030)
    assert bill.bill_delta_usd == pytest.approx(0)
    assert bill.counterfactual_bill_usd == pytest.approx(6 * HOURS * 140)
    assert pd.isna(ledger_row(led["buyer_bill_ledger"], year=2030, cluster="b").counterfactual_bill_usd)
    assert ledger_row(led["unserved_or_latent_demand"], year=2030, cluster="b").reason == "outside_unavailable"


def test_unavailable_outside_reports_explicit_unmet_not_fully_served():
    records, data = fixture(years=1)
    data.outside["a"].available_from_year = 2040
    records.unserved = [dict(cluster_id="a", year=2030, mw=6, reason="outside_unavailable")]
    led = lg.build_ledgers(records, data, "unserved")
    row = ledger_row(led["unserved_or_latent_demand"], year=2030)
    assert row.unserved_mw == 6
    assert row.reason == "outside_unavailable"
    assert ledger_row(led["anchor_demand_by_cluster_year"], year=2030).demand_unserved_mw == 6
    assert len(led["unserved"]) == 1


def test_recorded_unserved_and_peak_shortfalls_match_core_objective_penalties():
    records, data = fixture(years=1)
    records.unserved = [dict(cluster_id="a", year=2030, mw=2)]
    records.states = [dict(cluster_id="a", year=2030, seasonal_peak_backup_mw=0,
                           peak_shortfall_mw=3, backup_reserved_mw=1)]
    data.params.cfg["unserved_energy_usd_per_mwh"] = 5000.0
    data.params.cfg["peak_shortfall_usd_per_mw_yr"] = 2000.0
    led = lg.build_ledgers(records, data, "shortfall")
    coalition = ledger_row(led["coalition_ledger"], year=2030)
    expected = 2 * HOURS * 5000 + 3 * 2000
    assert coalition.private_cost_usd == expected
    assert coalition.objective_pv_usd == pytest.approx(expected / 1.1)


def test_capital_starts_at_cod_counts_every_pack_and_discounts_at_operating_year_end():
    records, data = fixture(ptc=0)
    add_batch(records)
    led = lg.build_ledgers(records, data, "timing")
    annual = fin.BatchSpec(
        capex_usd_per_kw=50, cap_mw=10, construction_years=1, lifetime_years=4,
        wacc=0.05, capacity_factor=0.8, fom_usd_per_kw_yr=3, vc_usd_per_mwh=4,
    ).equivalent_annual_capital()
    cod = ledger_row(led["coalition_ledger"], year=2031)
    assert cod.smr_capital_private_usd == pytest.approx(2 * annual)
    assert cod.smr_fom_usd == pytest.approx(2 * 10 * 1000 * 3)
    assert cod.discount_factor == pytest.approx(1 / 1.1**2)
    assert cod.objective_pv_usd == pytest.approx(cod.private_cost_usd / 1.1**2)
    assert ledger_row(led["coalition_ledger"], year=2030).smr_capital_private_usd == 0
    assert ledger_row(led["coalition_ledger"], year=2035).smr_capital_private_usd == 0


def test_owned_network_upgrade_is_paid_once_at_order_without_an_annuity():
    records, data = fixture(ptc=0)
    add_batch(records)
    add_contract(records)
    records.upgrades = [dict(batch_id="batch", asset="node", key="node", year_started=2030,
                             year_available=2032, mw=2.0, cost_usd_per_kw=0.5)]
    led = lg.build_ledgers(records, data, "network")
    coalition = led["coalition_ledger"].set_index("year")
    assert coalition.loc[2030, "network_upgrade_usd"] == 1000.0
    assert coalition.network_upgrade_usd.sum() == 1000.0
    assert coalition.loc[2030, "network_upgrade_pv_usd"] == 1000.0
    assert coalition.loc[2032, "network_upgrade_usd"] == 0
    assert led["upgrades"].batch_id.tolist() == ["batch"]


def test_flat_contracts_use_real_record_dataclasses_and_do_not_mutate_inputs():
    from dataclasses import asdict

    from smr_dc_learning.integrated.coordination import Commitment, Contract, RunRecords

    records, data = fixture()
    batch = add_batch(records)
    contract = add_contract(records)
    records.contract_matched = [energy(contract)]
    records.commitments = [Commitment(**vars(batch))]
    attrs = {key: value for key, value in vars(contract).items() if key != "end_year"}
    records.contracts = [Contract(**attrs)]
    typed = RunRecords(**vars(records))
    before = asdict(typed)
    led = lg.build_ledgers(typed, data, "typed")
    assert asdict(typed) == before
    assert ledger_row(led["project_operating_ledger"]).revenue_usd == 100 * 2 * HOURS


def test_new_audit_records_are_preserved_and_legacy_manually_constructed_records_work():
    records, data = fixture(years=1, ptc=0)
    records.objective_audit = [dict(year=2030, full_lifetime_objective_usd=1234, residual_usd=0)]
    led = lg.build_ledgers(records, data, "audit")
    assert led["objective_audit"].full_lifetime_objective_usd.tolist() == [1234]
    del records.project_finance
    del records.objective_audit
    del records.unserved
    batch = add_batch(records, cod=2030, delivery=2030, retire=2034, packs=1)
    batch.contract_id = "legacy"
    del batch.batch_id
    contract = add_contract(records, contract_id="legacy", delivery=2030, retire=2034)
    del contract.batch_id
    del contract.backup_mw
    del contract.network_cost_usd
    records.flows = [dict(contract_id="legacy", edge_id="physical", site_id="s", design="d",
                          cluster_id="a", year=2030, mw=1, mw_generated=2, ppa_price_usd_per_mwh=100)]
    legacy = lg.build_ledgers(records, data, "legacy")
    assert ledger_row(legacy["buyer_bill_ledger"], year=2030).smr_ppa_cost_usd == 100 * HOURS
    assert legacy["project_finance_ledger"].empty


@pytest.mark.parametrize("has_orders", [False, True])
@pytest.mark.parametrize(
    ("final_year", "observed", "operating_gwe"),
    [(2029, False, None), (2030, True, 0.0), (2031, True, 0.02),
     (2032, False, None), (2050, False, None)],
)
def test_headline_operating_capacity_requires_an_observed_final_year(
    has_orders, final_year, observed, operating_gwe
):
    records, data = fixture(years=2, ptc=0)
    if has_orders:
        add_batch(records)
    led = lg.build_ledgers(records, data, "observation")
    headline = lg.headline(led, data, final_year=final_year)
    assert headline["final_year_observed"] is observed
    if observed:
        assert headline["gwe_operating_final"] == pytest.approx(operating_gwe if has_orders else 0.0)
    else:
        assert headline["gwe_operating_final"] is None


@pytest.mark.parametrize("has_window_costs", [False, True])
def test_window_costs_preserve_forecast_and_execution_fields_with_legacy_fallback(has_window_costs):
    records, data = fixture(years=1, ptc=0)
    if has_window_costs:
        records.window_costs = [
            dict(decision_year=2030, year=year, forecast_operating_cost_usd=100.0,
                 forecast_network_cost_usd=20.0, forecast_objective_pv_usd=pv, executed=executed)
            for year, pv, executed in [(2030, 110.0, True), (2031, 99.0, False)]
        ]
    table = lg.build_ledgers(records, data, "window_audit")["window_costs"]
    if has_window_costs:
        assert table.run_id.tolist() == ["window_audit", "window_audit"]
        assert table.decision_year.tolist() == [2030, 2030]
        assert table.year.tolist() == [2030, 2031]
        assert table.forecast_operating_cost_usd.tolist() == [100.0, 100.0]
        assert table.forecast_network_cost_usd.tolist() == [20.0, 20.0]
        assert table.forecast_objective_pv_usd.tolist() == [110.0, 99.0]
        assert table.executed.tolist() == [True, False]
    else:
        assert table.empty
