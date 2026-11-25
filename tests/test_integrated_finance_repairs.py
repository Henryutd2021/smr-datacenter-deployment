"""Cash-flow invariants and independent selected-contract finance reconciliation."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated.policy import PolicyCase


def batch(**changes):
    base = fin.BatchSpec(
        capex_usd_per_kw=5000.0, cap_mw=300.0, construction_years=5,
        lifetime_years=30, wacc=0.07, capacity_factor=0.93,
        fom_usd_per_kw_yr=100.0, vc_usd_per_mwh=10.0,
        adder_usd_per_mwh=2.0, ptc_usd_per_mwh=30.0, ptc_years=10,
        tenor_years=20, tail_price_usd_per_mwh=80.0,
    )
    return replace(base, **changes)


@pytest.mark.parametrize("delay", [0, 5, 10, 35])
def test_ptc_expires_from_cod_even_when_delivery_is_delayed(delay):
    spec = batch(delivery_delay_years=delay)
    payment_offsets = list(range(6 + delay, 16)) if delay < 10 else []
    expected = 30.0 * 300.0 * 0.93 * 8760 * sum(1.07 ** -t for t in payment_offsets)
    assert spec.pv_ptc() == pytest.approx(expected, abs=1e-6)
    table = spec.cash_flow_table(100.0)
    assert table.loc[table.ptc > 0, "year_offset"].tolist() == payment_offsets
    assert (table.ptc * table.discount_factor).sum() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("profile", ["level", "front", "back"])
@pytest.mark.parametrize("rate,delay,construction", [(0.0, 5, 5), (0.07, 5, 5), (0.07, 0, 0)])
def test_closed_form_matches_complete_cash_schedule(profile, rate, delay, construction):
    spec = batch(wacc=rate, delivery_delay_years=delay, construction_years=construction,
                 itc=0.2, grant_usd_per_kw=100.0, upgrade_usd_per_kw=200.0, spend_profile=profile)
    table = spec.cash_flow_table(123.0)
    assert table.pv_net.sum() == pytest.approx(spec.npv(123.0), abs=1e-5)
    assert -table.capex.sum() == pytest.approx(5200.0 * 300000.0)
    charge = spec.equivalent_annual_capital()
    annual_pv = sum(charge * (1 + rate) ** -(construction + i + 1) for i in range(30))
    assert annual_pv == pytest.approx(spec.pv_capex() - spec.pv_itc() - spec.pv_grant())


def small_batch():
    return batch(capex_usd_per_kw=100.0, cap_mw=1.0, construction_years=2,
                 lifetime_years=4, wacc=0.0, fom_usd_per_kw_yr=10.0,
                 vc_usd_per_mwh=3.0, adder_usd_per_mwh=2.0, haircut=0.5,
                 itc=0.2, grant_usd_per_kw=5.0, ptc_usd_per_mwh=7.0,
                 ptc_years=2, delivery_delay_years=1, tenor_years=2,
                 tail_price_usd_per_mwh=11.0)


def actual_schedule():
    return dict(
        generation_mwh=[100.0, 200.0, 0.0, 300.0],
        delivery_mwh=[0.0, 100.0, 0.0, 150.0],
        ppa_volume_mwh=[0.0, 120.0, 50.0, 0.0],
        backup_cost_usd=[10.0, 20.0, 30.0, 40.0],
        merchant_revenue_usd=[1000.0, 0.0, 0.0, 50.0],
    )


def test_actual_energy_billing_backup_and_fixed_costs_match_hand_cash_flows():
    spec = small_batch()
    table = spec.cash_flow_table(20.0, **actual_schedule())
    # Order grant, two construction payments, COD ITC, then four operating cash payments.
    assert table.net.tolist() == pytest.approx([-45000, -50000, 20000, -8610, -7220, -9030, -9840])
    assert table.ppa_revenue.sum() == 3400.0
    assert table.tail_revenue.sum() == 1650.0
    assert table.merchant_revenue.sum() == 1050.0
    assert table.fom.sum() == -40000.0
    assert table.ptc.sum() == 2100.0  # Includes generation sold before buyer delivery starts.
    assert table.backup.sum() == -100.0
    assert spec.npv(20.0, **actual_schedule()) == pytest.approx(-109700.0)
    assert table.operating_year_offset.dropna().tolist() == [2, 3, 4, 5]


def test_partial_utilization_can_recover_fixed_costs_at_an_explicit_higher_ppa():
    spec = batch(ptc_usd_per_mwh=0.0)
    full_quote = spec.cost_recovery_ppa()
    options = dict(generation_mwh=np.full(30, 200.0 * 8760),
                   delivery_mwh=np.full(30, 200.0 * 8760), backup_cost_usd=10000.0)
    assert spec.npv(full_quote, **options) < 0.0
    quote = spec.cost_recovery_ppa(**options)
    assert np.isfinite(quote) and quote > full_quote
    assert spec.npv(quote, **options) == pytest.approx(0.0, abs=1e-5)
    table = spec.cash_flow_table(quote, **options)
    assert -table.fom.sum() == 30 * 100.0 * 300000.0
    with pytest.raises(FrozenInstanceError):
        spec.capacity_factor = 200.0 / 300.0


def test_zero_contract_volume_reports_infinite_recovery_price():
    spec = small_batch()
    assert spec.cost_recovery_ppa(generation_mwh=0.0, delivery_mwh=0.0) == float("inf")


def test_batch_pack_scaling_does_not_rescale_explicit_total_volumes_twice():
    spec = small_batch()
    options = actual_schedule()
    doubled = {name: np.array(values) * 2 for name, values in options.items()}
    one = spec.cash_flow_table(20.0, **options)
    two = spec.cash_flow_table(20.0, packs=2, **doubled)
    assert two.net.tolist() == pytest.approx((2 * one.net).tolist())
    assert spec.npv(20.0, packs=2, **doubled) == pytest.approx(2 * spec.npv(20.0, **options))


@pytest.mark.parametrize("rate", [0.0, 0.07])
def test_affine_coefficients_reconcile_whole_batch_and_actual_schedule(rate):
    spec = small_batch()
    options = actual_schedule()
    coefficients = spec.pv_coefficients(20.0, discount_rate=rate)
    sent = np.array(options["delivery_mwh"]) / 0.5
    affine = coefficients.fixed_usd
    for values, name in (
        (options["generation_mwh"], "generation_usd_per_mwh"),
        (options["delivery_mwh"], "delivery_usd_per_mwh"),
        (options["ppa_volume_mwh"], "ppa_volume_usd_per_mwh"),
        (sent, "delivery_generation_usd_per_mwh"),
        (options["backup_cost_usd"], "backup_usd_per_usd"),
        (options["merchant_revenue_usd"], "merchant_revenue_usd_per_usd"),
    ):
        affine += np.dot(values, getattr(coefficients, name))
    expected = sum(v / (1 + rate) ** t for t, v in enumerate(
        [-45000, -50000, 20000, -8610, -7220, -9030, -9840]))
    assert affine == pytest.approx(expected)
    table = spec.cash_flow_table(20.0, discount_rate=rate, **options)
    assert table.pv_net.sum() == pytest.approx(expected)
    assert coefficients.operating_payment_offsets == (3, 4, 5, 6)


@pytest.mark.parametrize("price", [float("inf"), float("nan")])
def test_affine_coefficients_reject_nonfinite_prices(price):
    with pytest.raises(ValueError, match="finite"):
        small_batch().pv_coefficients(price)


def test_explicit_delivery_generation_excludes_export_from_delivery_adders():
    spec = small_batch()
    options = actual_schedule()
    table = spec.cash_flow_table(20.0, delivery_generation_mwh=[0, 200, 0, 300], **options)
    assert table.vc_and_delivery.sum() == -(600 * 3 + 500 * 2)


@pytest.mark.parametrize("option,value,match", [
    ("generation_mwh", [100.0], "length"),
    ("generation_mwh", [-1.0, 200.0, 0.0, 300.0], "nonnegative"),
    ("backup_cost_usd", [float("nan"), 0.0, 0.0, 0.0], "finite"),
    ("delivery_mwh", [1.0, 100.0, 0.0, 150.0], "delivery"),
    ("delivery_mwh", [0.0, 101.0, 0.0, 150.0], "generation"),
    ("ppa_volume_mwh", [0.0, 120.0, 50.0, 1.0], "tenor"),
])
def test_invalid_schedules_fail_explicitly(option, value, match):
    options = actual_schedule()
    options[option] = value
    with pytest.raises(ValueError, match=match):
        small_batch().cash_flow_table(20.0, **options)


def test_public_fiscal_schedule_separates_operating_and_cash_years():
    spec = small_batch()
    table = spec.public_support_schedule(
        generation_mwh=[100.0, 200.0, 0.0, 300.0], discount_rate=0.1,
        order_year=2030, pv_base_year=2028,
    )
    assert table.order_year.unique().tolist() == [2030]
    assert table.pv_base_year.unique().tolist() == [2028]
    assert table.discount_rate.unique().tolist() == [0.1]
    cash = table.set_index("cash_year")
    assert cash.loc[2030, "grant"] == 5000.0
    assert cash.loc[2032, "itc"] == 20000.0
    assert cash.loc[2033, "ptc"] == 700.0
    assert cash.loc[2034, "ptc"] == 1400.0
    assert cash.loc[2035:, "ptc"].sum() == 0.0
    expected = 5000 / 1.1**2 + 20000 / 1.1**4 + 700 / 1.1**5 + 1400 / 1.1**6
    assert fin.public_budget_charge(table, basis="commitment_pv") == pytest.approx(expected)
    assert fin.public_budget_charge(table, basis="grant_only") == 5000.0
    assert fin.public_budget_charge(table, basis="annual_cash", cash_year=2033) == 700.0
    with pytest.raises(ValueError, match="cash_year"):
        fin.public_budget_charge(table, basis="annual_cash")
    with pytest.raises(ValueError, match="basis"):
        fin.public_budget_charge(table, basis="undefined")


def test_explicit_public_support_helper_agrees_with_batch_and_truncates_at_retirement():
    spec = small_batch()
    kwargs = dict(generation_mwh=[100.0, 200.0, 0.0, 300.0], discount_rate=0.07)
    direct = fin.public_support_schedule(itc_usd=20000.0, grant_usd=5000.0,
                                        ptc_usd_per_mwh=7.0, cod_offset=2, ptc_years=2, **kwargs)
    assert direct.total.tolist() == spec.public_support_schedule(**kwargs).total.tolist()
    short = batch(lifetime_years=2)
    support = short.public_support_schedule(discount_rate=0.07)
    assert support.ptc.sum() == pytest.approx(2 * short.mwh_generated * 30)


def test_policy_ptc_rate_uses_order_eligibility_and_cod_expiry():
    policy = PolicyCase("ptc", ptc_usd_per_mwh=30.0, ptc_years=10,
                        ptc_order_years=(2030, 2035), support_sunset_year=2035)
    assert policy.ptc_rate(2030, cod_year=2035, operating_year=2034) == 0.0
    assert policy.ptc_rate(2030, cod_year=2035, operating_year=2044) == 30.0
    assert policy.ptc_rate(2030, cod_year=2035, operating_year=2045) == 0.0
    assert policy.ptc_rate(2036, cod_year=2041, operating_year=2042) == 0.0


@pytest.mark.parametrize("rate", [0.0, 0.07])
def test_flat_mw_coefficients_match_full_life_cash_with_independent_backup_mw(rate):
    spec = small_batch()
    coefficients = spec.flat_pv_coefficients(20.0, backup_usd_per_mw_yr=1000.0, discount_rate=rate)
    assert coefficients.generation_usd_per_mw == pytest.approx(
        105120 / (1 + rate)**4 + 43800 / (1 + rate)**5 + 4380 / (1 + rate)**6)
    assert coefficients.backup_usd_per_mw == pytest.approx(
        -1000 * sum((1 + rate)**-t for t in (4, 5, 6)))
    q_mw, backup_mw = 0.02, 0.01
    affine = coefficients.fixed_usd + q_mw * coefficients.generation_usd_per_mw
    affine += backup_mw * coefficients.backup_usd_per_mw
    cash = spec.cash_flow_table(20.0, generation_mwh=[0.0, q_mw * 8760, q_mw * 8760, q_mw * 8760],
                                backup_cost_usd=[0.0, 10.0, 10.0, 10.0], discount_rate=rate)
    assert affine == pytest.approx(cash.pv_net.sum())


def test_multiple_flat_edges_charge_batch_capital_and_fom_once():
    first = small_batch()
    second = replace(first, delivery_delay_years=0, haircut=0.8, adder_usd_per_mwh=3.0,
                     tenor_years=1, tail_price_usd_per_mwh=13.0)
    a = first.flat_pv_coefficients(20.0)
    b = second.flat_pv_coefficients(30.0)
    assert a.fixed_usd == b.fixed_usd == -115000.0
    actual = a.fixed_usd + 0.01 * a.generation_usd_per_mw + 0.02 * b.generation_usd_per_mw
    expected = -115000 + 0.01 * (105120 + 43800 + 4380)
    expected += 0.02 * (219000 + 99864 + 38544 + 38544)
    assert actual == pytest.approx(expected)


def test_flat_public_commitment_coefficients_use_common_base_year_and_actual_mw():
    spec = small_batch()
    coefficients = spec.flat_public_support_coefficients(discount_rate=0.1, order_year=2030, pv_base_year=2028)
    assert coefficients.fixed_usd == pytest.approx(5000 / 1.1**2 + 20000 / 1.1**4)
    # Delivery starts in the second operating year; just that year remains PTC eligible.
    assert coefficients.generation_usd_per_mw == pytest.approx(7 * 8760 / 1.1**6)
    assert coefficients.backup_usd_per_mw == 0.0
    table = spec.public_support_schedule(generation_mwh=[0, 175.2, 175.2, 175.2],
                                         discount_rate=0.1, order_year=2030, pv_base_year=2028)
    assert coefficients.fixed_usd + 0.02 * coefficients.generation_usd_per_mw == pytest.approx(
        fin.public_budget_charge(table, basis="commitment_pv"))


def test_flat_output_after_retirement_adds_no_revenue_or_ptc():
    spec = small_batch()
    delayed = replace(spec, delivery_delay_years=10)
    base = spec.flat_pv_coefficients(20.0)
    coeff = delayed.flat_pv_coefficients(20.0, backup_usd_per_mw_yr=1000.0)
    assert coeff.fixed_usd == base.fixed_usd
    assert coeff.generation_usd_per_mw == coeff.backup_usd_per_mw == 0.0
    assert delayed.flat_public_support_coefficients(discount_rate=0.07).generation_usd_per_mw == 0.0


@pytest.fixture(scope="module", params=["itc", "ptc"])
def selected_two_edge_batch(request):
    """A flat-volume lifetime forecast, not an observation of lifetime dispatch."""
    import pandas as pd

    from smr_dc_learning.integrated import coordination as co
    from smr_dc_learning.integrated import learning_state as ls
    from smr_dc_learning.integrated.batch_window import BatchWindow
    from tests.test_integrated_model import ROOT, tiny_tables
    from tests.test_integrated_review_regressions import build, one_site

    tables = one_site(tiny_tables(outside_price=500.0, demand_mw=40.0))
    second = tables["demand"].assign(cluster_id="c2", grid_node_id="cluster-c2", outside_price_usd_per_mwh=650.0)
    for name in ("demand_existing_mw", "existing_load_base_mw", "demand_nominal_mw",
                 "demand_expected_mw", "demand_fixed_mw"):
        second[name] = 20.0
    tables["demand"] = pd.concat([tables["demand"], second], ignore_index=True)
    first_edge = tables["edges"].assign(network_upgrade_cost_usd_per_kw=100.0)
    second_edge = first_edge.assign(cluster_id="c2", cluster_node_id="cluster-c2", edge_id="s_good__c2",
                                    interconnection_lead_years=7.0, deliverability_haircut=0.8,
                                    delivery_adder_usd_per_mwh=4.0, network_upgrade_cost_usd_per_kw=150.0)
    tables["edges"] = pd.concat([first_edge, second_edge], ignore_index=True)
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 1}'
    tables["sites"]["earliest_order_year"] = 2031
    policy = PolicyCase("independent_cash", itc_schedule={2031: 0.2} if request.param == "itc" else {},
                        ptc_usd_per_mwh=30.0 if request.param == "ptc" else 0.0,
                        ptc_order_years=(2031, 2031), grant_usd_per_kw=100.0,
                        wacc_reduction=0.01, support_sunset_year=2031)
    sets = ls.build_component_sets(ROOT, ["ipwr77"], "none")
    data, state = build(tables, sets, policy_obj=policy, decision_years=2, lookahead_years=0,
                        spend_profile="level", objective="private_cost", allow_export=False,
                        firmness={"critical_share": 1.0, "standby_usd_per_kw_yr": 50.0},
                        solver={"name": "gurobi", "threads": 1, "mip_gap": 1e-6, "time_limit_s": 30})
    coordinator = co.Coordinator(data, state)
    factory, onsite = coordinator._costs(2031)
    projects = coordinator._projects(2031, factory, onsite, window_years=1, demand_basis="window")
    window = BatchWindow(coordinator, 2031, projects, factory, onsite, 1).solve()
    window.commit_orders({2031})
    return window, coordinator.records


def independent_selected_cash(window, records):
    """Rebuild payments directly; do not reuse BatchSpec or optimizer NPV terms.

    Contract MW is assumed flat until retirement, including the explicit tail.
    Generation starts at each frozen delivery/export date, not automatically at COD.
    Capital is level-spent from order, network owner cost is paid at order, ITC
    at COD, grants at order, and all operating cash at year-end. FOM is paid on
    every pack throughout its operating lifetime regardless of utilization.
    """
    p = window.p
    commitments = records.commitments
    assert len(commitments) == len(records.project_finance) == 1
    frozen = commitments[0]
    design = p.designs[frozen.design]
    ct, lt = design.construction_years, design.lifetime_years
    order, cod = frozen.order_year, frozen.cod_year
    assert p.spend_profile == "level" and p.policy.manufacturing_grant_usd_per_kw == 0.0
    cash = np.zeros(ct + lt + 1)
    cap_cash = np.zeros_like(cash)
    fiscal = {name: np.zeros_like(cash) for name in ("itc", "grant", "ptc")}
    merchant = records.project_finance[0]
    kw = frozen.packs * design.cap_mwe * 1000.0
    capital = kw * (frozen.capex_factory_usd_per_kwe + frozen.capex_onsite_usd_per_kwe)
    cash[:ct] -= capital / ct
    fiscal["itc"][ct] = capital * frozen.itc
    fiscal["grant"][0] = kw * frozen.grant_usd_per_kw
    network = sum(u["mw"] * u["cost_usd_per_kw"] * 1000.0 for u in records.upgrades)
    cash[0] -= network
    standby_cfg = p.cfg["firmness"]
    standby = standby_cfg["standby_usd_per_kw_yr"] * 1000 * p.deflator(
        int(standby_cfg.get("standby_dollar_year", p.cost_basis_year)))
    generated = []
    for year in range(cod, cod + lt):
        offset = year - order + 1
        cash[offset] -= kw * design.fom_usd_per_kwe_yr
        generation = 0.0
        for contract in records.contracts:
            if not contract.delivery_start_year <= year < contract.retire_year:
                continue
            edge = window.ea[contract.edge_id]
            mwh = contract.volume_mwh_per_year
            gen = mwh / edge.haircut
            generation += gen
            in_tenor = year < contract.delivery_start_year + contract.tenor_years
            price = contract.price_usd_per_mwh if in_tenor else contract.tail_price_usd_per_mwh
            cap = window.data.buyer_cap(contract.cluster_id, contract.delivery_start_year)
            cash[offset] += price * mwh - gen * (design.vc_usd_per_mwh + edge.adder_usd_per_mwh)
            # The physical reserve supplied to the buyer is the generator-side
            # equivalent times delivery haircut; the tariff is per receiving kW.
            cash[offset] -= standby * contract.backup_mw * edge.haircut
            if in_tenor:
                cap_cash[offset] += (cap - price) * mwh
        if merchant.get("export_start_year", cod) <= year and merchant["export_mw"] > 0:
            exported = merchant["export_mw"] * 8760.0
            generation += exported
            cash[offset] += exported * (merchant["export_price_usd_per_mwh"] - design.vc_usd_per_mwh)
        generated.append(generation)
        if p.policy.ptc_eligible(order) and year < cod + p.policy.ptc_years:
            fiscal["ptc"][offset] = generation * p.policy.ptc_usd_per_mwh
    cash += sum(fiscal.values())
    investor_df = (1.0 + frozen.wacc) ** -np.arange(len(cash), dtype=float)
    public_df = (1.0 + p.social_rate) ** -(np.arange(len(cash), dtype=float) + order - p.start_year)
    return dict(npv=float(cash @ investor_df), npv_at_cap=float((cash + cap_cash) @ investor_df),
                fiscal={name: float(values @ public_df) for name, values in fiscal.items()},
                generation=generated, network=network)


def test_selected_multiple_edge_partial_volumes_reconcile_independent_full_life_cash(selected_two_edge_batch):
    window, records = selected_two_edge_batch
    assert len(records.contracts) == 2
    contracts = {c.cluster_id: c for c in records.contracts}
    assert contracts["c1"].volume_mwh_per_year == pytest.approx(40.0 * 8760)
    assert contracts["c2"].volume_mwh_per_year == pytest.approx(20.0 * 8760)
    assert contracts["c2"].delivery_start_year - contracts["c1"].delivery_start_year == 2
    assert contracts["c1"].price_usd_per_mwh != contracts["c2"].price_usd_per_mwh
    assert sum(c.backup_mw for c in records.contracts) > 0.0
    independent = independent_selected_cash(window, records)
    recorded = records.project_finance[0]
    assert recorded["export_mw"] == 0.0
    assert independent["generation"] == pytest.approx(recorded["generation_mwh_by_operating_year"])
    assert max(independent["generation"]) < 77 * 0.93 * 8760
    assert independent["network"] == pytest.approx(recorded["network_cost_usd"])
    assert sum(c.network_cost_usd for c in records.contracts) == pytest.approx(independent["network"])
    assert independent["npv_at_cap"] == pytest.approx(recorded["npv_at_buyer_cap_usd"], abs=1e-4)
    assert independent["npv"] == pytest.approx(recorded["npv_at_contract_usd"], abs=1e-4)
    assert independent["npv"] >= -1e-4
    for name, value in independent["fiscal"].items():
        assert value == pytest.approx(recorded[f"{name}_obligation_pv_usd"], abs=1e-4)
    assert sum(independent["fiscal"].values()) == pytest.approx(recorded["budget_commitment_pv_usd"], abs=1e-4)
    key = next(iter(window.batches))
    assert window.value(window.financial[key][1]) == pytest.approx(recorded["budget_commitment_pv_usd"], abs=1e-4)


@pytest.mark.parametrize("pure_merchant,lead", [(False, 1), (False, 7), (True, 1)])
def test_committed_exports_preserve_cash_flows_objective_and_lifetime(pure_merchant, lead):
    import pandas as pd

    from smr_dc_learning.integrated import coordination as co
    from smr_dc_learning.integrated import learning_state as ls
    from smr_dc_learning.integrated.batch_window import BatchWindow
    from tests.test_integrated_model import ROOT, tiny_tables
    from tests.test_integrated_review_regressions import build, one_site

    tables = one_site(tiny_tables(outside_price=500.0, demand_mw=50.0))
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 1}'
    tables["edges"]["delivery_asset"] = "grid_access"
    tables["edges"]["delivery_tier"] = "T2"
    tables["edges"]["interconnection_lead_years"] = lead
    tables["edges"]["network_upgrade_cost_usd_per_kw"] = 100.0
    sets = ls.build_component_sets(ROOT, ["ipwr77"], "none")
    extra = {"existing_load_turnover": {"case": "new_only"}} if pure_merchant else {}
    data, state = build(tables, sets, policy="P3_ptc", decision_years=7, lookahead_years=0,
                        allow_export=True, objective="private_cost",
                        solver={"name": "gurobi", "threads": 1, "mip_gap": 1e-6, "time_limit_s": 30}, **extra)
    coordinator = co.Coordinator(data, state)
    factory, onsite = coordinator._costs(2030)
    projects = coordinator._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    selected = BatchWindow(coordinator, 2030, projects, factory, onsite, 1).solve()
    selected.commit_orders({2030})
    records = coordinator.records
    frozen = records.project_finance[0]
    assert frozen["export_mw"] == pytest.approx(77 * .93 if pure_merchant else 77 * .93 - 50)
    assert len(records.contracts) == (0 if pure_merchant else 1)
    independent = independent_selected_cash(selected, records)
    assert independent["npv"] == pytest.approx(frozen["npv_at_contract_usd"], abs=1e-4)
    assert independent["npv_at_cap"] == pytest.approx(frozen["npv_at_buyer_cap_usd"], abs=1e-4)
    assert independent["generation"] == pytest.approx(frozen["generation_mwh_by_operating_year"])
    assert independent["network"] == pytest.approx(frozen["network_cost_usd"])
    assert sum(independent["fiscal"].values()) == pytest.approx(frozen["budget_commitment_pv_usd"], abs=1e-4)
    committed = BatchWindow(coordinator, 2031, pd.DataFrame(), {}, {}, 1, no_new_orders=True).solve()
    assert committed.years[-1] == selected.years[-1] == records.commitments[0].retire_year - 1
    for year in committed.years:
        assert committed.value(committed.annual_objective[year]) == pytest.approx(
            selected.value(selected.annual_objective[year]), abs=1e-4)
