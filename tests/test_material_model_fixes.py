"""Small counterexamples for the material model audit fixes."""

from dataclasses import replace

import pandas as pd
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import monte_carlo as mc
from smr_dc_learning.integrated import policy as pol
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_ledger_repairs import fixture, add_batch, add_contract, HOURS
from tests.test_integrated_mc_repairs import prior_subset
from tests.test_integrated_model import ROOT, tiny_tables
from tests.test_integrated_review_regressions import build, one_site


@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def network_window(sets, engine, *, mixed):
    tables = one_site(tiny_tables(outside_price=1000., demand_mw=600.))
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 8}'
    edges = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T3", mode="grid",
        upgrade_cap_mw_max=100., existing_tx_cap_mw_proxy=0., network_upgrade_cost_usd_per_kw=500.,
        interconnection_lead_years=4.)
    if mixed:
        tables["demand"] = pd.concat([tables["demand"], tables["demand"].assign(cluster_id="c2")], ignore_index=True)
        edges = pd.concat([edges, edges.assign(edge_id="s_good__c2", cluster_id="c2", delivery_tier="T2",
            upgrade_cap_mw_max=1500., network_upgrade_cost_usd_per_kw=300., interconnection_lead_years=1.)], ignore_index=True)
    tables["edges"] = edges
    data, state = build(tables, sets, mode="technical", engine=engine, decision_years=1, lookahead_years=0)
    data.params.designs["ipwr77"] = replace(data.params.designs["ipwr77"], lifetime_years=10)
    coord = co.Coordinator(data, state)
    fac, onsite = coord._costs(2030)
    projects = coord._projects(2030, fac, onsite, window_years=1, demand_basis="window")
    return coord, fac, onsite, projects


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
def test_d409_node_parameters_do_not_depend_on_prescreened_edges(sets, engine):
    coord, fac, onsite, projects = network_window(sets, engine, mixed=True)
    full = BatchWindow(coord, 2030, projects, fac, onsite, 1)
    retained = projects[projects.delivery_tier.eq("T2")]
    assert len(retained) == 1
    screened = BatchWindow(coord, 2030, retained, fac, onsite, 1)
    node = ("node", "plant-s_good")
    assert full.asset_attr[node]["cost"] == 500.
    assert full.asset_attr[node]["lead"] == 4
    assert screened.asset_attr[node] == full.asset_attr[node]


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
def test_d409_grid_edge_keeps_its_own_upgrade_ceiling(sets, engine):
    coord, fac, onsite, projects = network_window(sets, engine, mixed=False)
    window = BatchWindow(coord, 2030, projects, fac, onsite, 1).solve()
    flow = sum(window.value(window.H[key]) for key in window.H)
    assert flow > 0
    assert flow <= 100. + 1e-6
    assert window.asset_attr[("node", "plant-s_good")]["cap"] == 1500.


def success_head(policy):
    records, data = fixture(start=2040, years=10, ptc=0.)
    data.params.policy = policy
    data.params.cfg["success_windows"] = dict(calendar_years=[[2040, 2044], [2045, 2049]], min_gwe=0.)
    return lg.headline(lg.build_ledgers(records, data, "applicability"), data)


def test_d610_supported_calendar_window_is_not_an_economic_failure():
    policy = pol.PolicyCase("extended", itc_schedule={y: .3 for y in range(2030, 2051)}, support_sunset_year=2050)
    head = success_head(policy)
    metric = "commercialization_success_no_project_support"
    assert head["success_windows_observed"] is True
    assert head[metric] is None
    assert head[metric + "_applicable"] is False
    assert head[metric + "_status"] == "structurally_not_applicable"
    assert head["post_sunset_success_windows_observed"] is False


def test_d610_project_support_and_market_policy_have_distinct_applicability():
    head = success_head(pol.PolicyCase("carbon", carbon_price_usd_per_t=190., support_sunset_year=2035))
    project = "commercialization_success_no_project_support"
    policy = "commercialization_success_no_policy_dependence"
    assert head[project] is False
    assert head[project + "_applicable"] is True
    assert head[policy] is None
    assert head[policy + "_applicable"] is False


def test_d610_mc_separates_inapplicable_from_unobserved_and_preserves_planned_count():
    table = prior_subset("wacc")
    draws = table.sample(4, 7)
    metric = mc.SUCCESS_DEFAULT
    results = pd.DataFrame(dict(draw_id=[1, 2, 3, 4], policy_case="A", run_status="completed",
        **{metric: [True, False, None, None], metric + "_applicable": [True, True, False, True],
           metric + "_status": ["observed", "observed", "structurally_not_applicable", "unobserved"]}))
    summary = mc.summarize(results, draws, dict(stage="full"), [], table)
    row = summary["policy_success_probability"].iloc[0]
    assert row.n_draws == 4
    assert row.n_not_applicable == 1
    assert row.n_unobserved == 1
    assert row.n_applicable_draws == 3
    assert row.success_probability == .5
    assert pd.isna(row.all_draws_probability_lower_bound)
    assert row.applicable_draws_probability_lower_bound == pytest.approx(1 / 3)
    assert row.applicable_draws_probability_upper_bound == pytest.approx(2 / 3)
    assert row.probability_denominator == "draws_not_known_inapplicable"
    assert metric + "_applicable" not in set(summary["metric_classification"].metric)


def test_d615_headline_accounts_for_all_order_commitments_and_late_itc():
    records, data = fixture(years=2)
    add_batch(records, order=2031, cod=2032, delivery=2033, retire=2036, itc=.2, grant=2.)
    add_contract(records, order=2031, delivery=2033, retire=2036, mw=2.)
    head = lg.headline(lg.build_ledgers(records, data, "late_support"), data)
    itc = 200000. / 1.1**2
    grant = 40000. / 1.1
    ptc = 2 * HOURS * 10 * (1 / 1.1**4 + 1 / 1.1**5)
    assert head["public_support_cash_busd"] == pytest.approx(40000. / 1e9)
    assert head["itc_committed_beyond_horizon_pv_busd"] == pytest.approx(itc / 1e9)
    assert head["public_support_commitment_pv_busd"] == pytest.approx((itc + ptc + grant) / 1e9)
    assert head["public_support_commitment_usd_per_kw_ordered"] == pytest.approx((itc + ptc + grant) / 20000.)
    assert head["public_support_cash_usd_per_kw_ordered"] == head["public_support_usd_per_kw_ordered"] == 2.
    assert head["grant_committed_beyond_horizon_pv_busd"] == 0.
    assert head["public_support_committed_beyond_horizon_cash_busd"] == pytest.approx((200000. + 2 * HOURS * 10 * 2) / 1e9)


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
def test_d1045_common_nonservice_cost_cannot_enlarge_actual_buyer_contract_cap(sets, monkeypatch, engine):
    from smr_dc_learning.integrated import supply_paths as sp
    from tests.test_integrated_supply_paths import setup, technology

    original = sp.CohortAllocation.add_bridge_buyer_limits
    fee = 0.

    def common_pre_delivery_fee(self, baseline):
        for c in self.w.data.clusters:
            baseline.bridge.cash[c, self.w.year] += fee
            self.w.bridge.cash[c, self.w.year] += fee
        return original(self, baseline)

    monkeypatch.setattr(sp.CohortAllocation, "add_bridge_buyer_limits", common_pre_delivery_fee)
    outcomes = []
    for fee in (0., 1e9):
        coord = setup(sets, bridge=True, new=True, price=1000., engine=engine, techs={"grid": technology(
            existing_capacity_mw=200., max_new_capacity_mw=0., fixed_om_usd_per_kw_yr=0., early_exit_cost_usd_per_kw=0.)})
        fac, onsite = coord._costs(2030)
        projects = coord._projects(2030, fac, onsite, window_years=1, demand_basis="window")
        window = BatchWindow(coord, 2030, projects, fac, onsite, 1).solve()
        active = [key for key in window.allocation.rows if window.value(window.allocation.cohort_h[key]) > 1e-6]
        assert len(active) == 1
        key = active[0]
        assert window.batches[key[:3]].starts[key[3]] > 2030
        row = window.allocation.rows[key]
        mw = window.value(window.allocation.cohort_h[key])
        cost, allowance = window.allocation.buyer_limits["c1"]
        outcomes.append(dict(modules=sum(window.value(window.N[k]) for k in window.N), mw=mw,
            payment=window.value(window.allocation.payment[key]) / (mw * row["tenor"]),
            contract_cap=window.allocation.contract_cap(key), lifecycle_cap=row["lifecycle_cap"]))
        assert window.value(cost) <= window.value(allowance) + 1.
    assert outcomes[1]["lifecycle_cap"] > outcomes[0]["lifecycle_cap"]  # an optimistic proportional bound
    assert outcomes[0]["contract_cap"] == pytest.approx(1000.)
    for name in ("modules", "mw", "payment", "contract_cap"):
        assert outcomes[1][name] == pytest.approx(outcomes[0][name])


def test_d610_every_inapplicable_draw_has_no_success_probability_or_imputed_bounds():
    table = prior_subset("wacc")
    draws = table.sample(2, 7)
    metric = mc.SUCCESS_DEFAULT
    results = pd.DataFrame(dict(draw_id=[1, 2], policy_case="A", run_status="completed",
        **{metric: [None, None], metric + "_applicable": [False, False]}))
    row = mc.summarize(results, draws, dict(stage="full"), [], table)["policy_success_probability"].iloc[0]
    assert row.n_draws == row.n_not_applicable == 2
    assert row.n_observed == row.n_unobserved == row.n_applicable_draws == 0
    assert row.estimate_basis == "structurally_not_applicable"
    assert pd.isna(row.success_probability) and pd.isna(row.applicable_draws_probability_upper_bound)


def test_d610_partial_support_window_can_still_observe_a_real_failure():
    head = success_head(pol.PolicyCase("short", itc_schedule={2040: .3, 2041: .3}, support_sunset_year=2041))
    assert head[mc.SUCCESS_DEFAULT + "_applicable"] is True
    assert head[mc.SUCCESS_DEFAULT + "_status"] == "observed"
    assert head[mc.SUCCESS_DEFAULT] is False
