"""Resource accounting and bounded candidate ranking use the chosen economic view."""

from dataclasses import replace

import pandas as pd
import pytest

from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import params as pp
from smr_dc_learning.integrated.policy import PolicyCase
from tests.test_integrated_model import ROOT, tiny_cfg, tiny_tables


def evaluate_small_project(wacc, *, guarantee=0.0):
    cfg = tiny_cfg(wacc=wacc, discount_rate_social=0.0)
    params = pp.build_params(ROOT, cfg, PolicyCase("test", wacc_reduction=guarantee))
    params.designs["ipwr77"] = replace(
        params.designs["ipwr77"], construction_years=2, lifetime_years=4,
        availability=1.0, fom_usd_per_kwe_yr=10.0,
        vom_usd_per_mwh=1.0, fuel_usd_per_mwh=2.0,
    )
    tables = tiny_tables(demand_mw=154.0)
    cluster = ev.cluster_year_frame(tables["demand"], 2030, params)
    projects = ev.evaluate_projects(
        tables["sites"], tables["edges"], cluster, params,
        {"ipwr77": 40.0}, {"ipwr77": 60.0}, 2030,
    )
    return projects.loc[projects.site_id == "s_good"].iloc[0]


def test_resource_lcoe_uses_social_cash_cost_while_private_quote_responds_to_wacc():
    low = evaluate_small_project(0.03)
    high = evaluate_small_project(0.10)
    # Zero social discount: 100 USD/kW over four output years, 10 USD/kW/yr
    # FOM, 3 USD/MWh generation cost and 2 USD/MWh delivery cost.
    expected = (100.0 / 4 + 10.0) / 8.76 + 3.0 + 2.0
    assert low.resource_lcoe_delivered_usd_per_mwh == pytest.approx(expected)
    assert high.resource_lcoe_delivered_usd_per_mwh == pytest.approx(expected)
    assert high.lcoe_delivered_usd_per_mwh > low.lcoe_delivered_usd_per_mwh
    assert high.ppa_cost_recovery_usd_per_mwh > low.ppa_cost_recovery_usd_per_mwh


def test_resource_capital_recovers_actual_social_pv_without_project_support():
    private = fin.BatchSpec(
        capex_usd_per_kw=100.0, cap_mw=1.0, construction_years=2,
        lifetime_years=4, wacc=0.10, capacity_factor=1.0,
        fom_usd_per_kw_yr=10.0, vc_usd_per_mwh=3.0,
        itc=0.3, grant_usd_per_kw=5.0, ptc_usd_per_mwh=2.0,
    )
    resource = private.resource_view(social_rate=0.04)
    actual_construction_pv = 50000.0 + 50000.0 / 1.04
    recovered_pv = sum(resource.equivalent_annual_capital() / 1.04 ** t for t in range(3, 7))
    assert recovered_pv == pytest.approx(actual_construction_pv)
    assert resource.pv_itc() + resource.pv_grant() + resource.pv_ptc() == 0.0
    assert private.wacc == 0.10 and private.itc == 0.3


def test_reported_loan_guarantee_saving_is_positive_annual_capital_reduction():
    supported = evaluate_small_project(0.07, guarantee=0.02)
    unsupported = evaluate_small_project(0.07)

    def annual_capital(rate):
        construction_pv = 77000 * 100.0 * (0.5 + 0.5 / (1 + rate))
        operating_pv = sum((1 + rate) ** -t for t in range(3, 7))
        return construction_pv / operating_pv

    saving = annual_capital(0.07) - annual_capital(0.05)
    assert saving > 0.0
    assert supported.loan_guarantee_saving_usd_per_pack_yr == pytest.approx(saving)
    assert supported.lcoe_delivered_usd_per_mwh < unsupported.lcoe_delivered_usd_per_mwh


def ranking_projects():
    return pd.DataFrame([
        dict(edge_id="subsidized", site_id="a", cluster_id="c", design="ipwr77",
             feasible=True, delivery_asset="grid_access", outside_price_usd_per_mwh=100.0,
             resource_lcoe_delivered_usd_per_mwh=80.0, lcoe_delivered_usd_per_mwh=30.0,
             service_value_usd_per_mwh=0.0, buyer_margin_usd_per_mwh=110.0),
        dict(edge_id="resource", site_id="b", cluster_id="c", design="ipwr77",
             feasible=True, delivery_asset="grid_access", outside_price_usd_per_mwh=100.0,
             resource_lcoe_delivered_usd_per_mwh=60.0, lcoe_delivered_usd_per_mwh=60.0,
             service_value_usd_per_mwh=0.0, buyer_margin_usd_per_mwh=40.0),
        dict(edge_id="service", site_id="d", cluster_id="c", design="ipwr77",
             feasible=True, delivery_asset="grid_access", outside_price_usd_per_mwh=100.0,
             resource_lcoe_delivered_usd_per_mwh=70.0, lcoe_delivered_usd_per_mwh=70.0,
             service_value_usd_per_mwh=20.0, buyer_margin_usd_per_mwh=50.0),
    ])


@pytest.mark.parametrize("objective,winner,score", [
    ("resource_cost", "resource", 40.0),
    ("resource_net_of_service_value", "service", 50.0),
    ("private_cost", "subsidized", 70.0),
])
def test_prescreen_keeps_candidate_with_best_selected_objective_not_largest_buyer_cap(objective, winner, score):
    result = ev.prescreen(ranking_projects(), 1, 1, objective=objective)
    assert result.edge_id.tolist() == [winner]
    assert result.prescreen_score_usd_per_mwh.iloc[0] == pytest.approx(score)
    assert result.prescreen_objective.iloc[0] == objective


def test_financial_edge_ranking_counts_merchant_sale_without_physical_service():
    projects = ranking_projects().iloc[[1]].copy()
    financial = projects.iloc[0].to_dict()
    financial.update(edge_id="financial", site_id="f", delivery_asset="financial",
                     resource_lcoe_delivered_usd_per_mwh=10.0,
                     service_value_usd_per_mwh=1000.0, buyer_margin_usd_per_mwh=2000.0)
    projects = pd.concat([projects, pd.DataFrame([financial])], ignore_index=True)
    result = ev.prescreen(projects, 1, 1, objective="resource_net_of_service_value", export_price_factor=0.2)
    # Physical: 100 - 60 = 40; financial: 100 * 0.2 - 10 = 10.
    assert result.edge_id.tolist() == ["resource"]


def test_prescreen_keeps_existing_size_limits_and_handles_no_feasible_projects():
    projects = ranking_projects()
    extra = projects.copy().assign(edge_id=lambda p: p.edge_id + "_extra", cluster_id="other")
    projects = pd.concat([projects, extra], ignore_index=True)
    selected = ev.prescreen(projects, 1, 2, objective="resource_cost")
    # The per-cluster cap always holds; cluster "other" lost every edge in the per-site stage (its rows tie with
    # the "c" rows and sort behind them) and is rescued with its best two rows, which is the only way a site may
    # exceed its own cap.
    assert selected.groupby(["cluster_id", "design"]).size().max() <= 2
    assert set(selected.cluster_id) == {"c", "other"}
    assert selected[selected.cluster_id == "c"].groupby(["site_id", "design"]).size().max() <= 1
    empty = ev.prescreen(projects.assign(feasible=False), 1, 2, objective="resource_cost")
    assert empty.empty


@pytest.mark.parametrize("objective,tier,option,price", [
    ("resource_net_of_service_value", "H", "clean", 110.),
    ("resource_net_of_service_value", "W", "grid", 100.),
    ("resource_cost", "H", "grid", 100.),
    ("private_cost", "H", "grid", 100.),
])
def test_standalone_outside_reference_respects_objective_and_buyer_tier(objective, tier, option, price):
    cfg = tiny_cfg(
        objective=objective,
        wtp={"cfe_premium_usd_per_mwh_by_tier": {"H": 15., "default": 0.},
             "speed_premium_usd_per_mwh": 0.},
        outside_options={"grid": {"adder_usd_per_mwh": 0., "clean_firm": False},
                         "clean": {"adder_usd_per_mwh": 10., "clean_firm": True}},
    )
    params = pp.build_params(ROOT, cfg, PolicyCase("test"))
    demand = tiny_tables(outside_price=100.)["demand"].assign(tier=tier)
    row = ev.cluster_year_frame(demand, 2030, params).iloc[0]
    assert row.outside_option_id == option
    # The selected option retains its actual cash price, not its utility-net score.
    assert row.outside_price == price


def test_standalone_reference_does_not_prefer_clean_supply_before_it_is_available():
    cfg = tiny_cfg(
        wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 15.},
             "speed_premium_usd_per_mwh": 0.},
        outside_options={"grid": {"adder_usd_per_mwh": 0., "clean_firm": False},
                         "clean": {"adder_usd_per_mwh": -10., "clean_firm": True,
                                   "available_from_year": 2040}},
    )
    params = pp.build_params(ROOT, cfg, PolicyCase("test"))
    demand = tiny_tables(outside_price=100.)["demand"]
    assert ev.cluster_year_frame(demand, 2030, params).outside_option_id.tolist() == ["grid"]
    assert ev.cluster_year_frame(demand, 2040, params).outside_option_id.tolist() == ["clean"]
