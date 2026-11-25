"""Small real MILPs for cohort contracts and committed bridge supply assets."""
import copy
from dataclasses import replace

import pandas as pd
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import params as pp
from smr_dc_learning.integrated import policy as pol
from tests.test_integrated_model import ROOT, planner_overrides, tiny_cfg, tiny_tables
from tests.test_integrated_review_regressions import one_site


@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def cohort(**changes):
    row = dict(cluster_id="c1", cohort_id="operating", load_mw=200.,
               available_from_year=2026, contract_end_year=2030,
               current_supply="grid", exit_cost_usd_per_kw=0.,
               conversion_cost_usd_per_kw=0., evidence_status="synthetic_test")
    row.update(changes)
    return row


def technology(kind="grid", **changes):
    result = dict(kind=kind, available_from_year=2030, connection_start_year=2030,
                  lead_years=0, lifetime_years=30, existing_capacity_mw=0.,
                  max_new_capacity_mw=300., capex_usd_per_kw=100.,
                  lease_usd_per_kw_yr=0., fixed_om_usd_per_kw_yr=1.,
                  variable_om_usd_per_mwh=0., fuel_usd_per_mwh=0.,
                  early_exit_cost_usd_per_kw=20., retirement_cost_usd_per_kw=0.,
                  residual_value_fraction=0., firm_capacity_fraction=1.,
                  clean_firm=False, emission_t_per_mwh=0.)
    result.update(changes)
    return result


def setup(sets, *, price=300., cohorts=None, paths=None, bridge=False,
          new=False, mode="central", techs=None, wtp=None, **overrides):
    """``wtp`` replaces the zero WTP table; parameters are fixed once ModelData is built (its memo reads them)."""
    tables = one_site(tiny_tables(outside_price=price, demand_mw=200.))
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 3}'
    if new:
        tables["demand"]["demand_existing_mw"] = 0.
        tables["demand"]["demand_pipeline_expected_mw"] = 200.
        tables["demand"]["demand_pipeline_nominal_mw"] = 200.
    cfg = tiny_cfg(decision_years=7, lookahead_years=5,
                   existing_load_turnover={"case": "cohort"},
                   outside_options={"grid": {"available_from_year": 2026,
                       "clean_firm": False, "adder_usd_per_mwh": 0.}},
                   adequacy_states={"pack_outage": False, "seasonal_peak_factor": 1.},
                   wtp=wtp if wtp is not None else {"cfe_premium_usd_per_mwh_by_tier": {"default": 0.},
                                                    "speed_premium_usd_per_mwh": 0.},
                   solver={"name": "gurobi", "threads": 1, "mip_gap": 1e-6, "time_limit_s": 30},
                   supply_paths={"enabled": bridge,
                       "price_path_extrapolation": "hold_last",
                       "technologies": techs or {"grid": technology()}},
                   **overrides)
    pp._deep_update(cfg["model"], planner_overrides(mode))
    p = pp.build_params(ROOT, cfg, pol.PolicyCase("test"))
    p.designs["ipwr77"] = replace(p.designs["ipwr77"], lifetime_years=10)
    data = co.ModelData(tables["demand"], tables["sites"], tables["edges"], p,
                        supply_cohorts=pd.DataFrame(cohorts if cohorts is not None else ([] if new else [cohort()])),
                        outside_price_paths=paths)
    return co.Coordinator(data, ls.LearningState(copy.deepcopy(sets)), smr_allowed=p.smr_allowed)


def test_national_panel_includes_unannounced_in_model_demand(sets):
    coord = setup(sets)
    d = coord.data
    demand = d.demand.assign(demand_unannounced_mw=17., demand_projection_version="national_v1")
    rebuilt = co.ModelData(demand, d.sites, d.edges, d.params,
                           supply_cohorts=d.supply_cohorts)
    assert rebuilt.D_new["c1", 2030] == 17.
    assert rebuilt.D["c1", 2030] == 217.


def test_unknown_contract_needs_explicit_structural_case(sets):
    with pytest.raises(ValueError, match=r"(?i)(unknown|structural|contract)"):
        setup(sets, cohorts=[cohort(contract_end_year=None, evidence_status="unknown")])
    for case, expected in (("open", 200.), ("locked", 0.), ("turnover", 0.)):
        coord = setup(sets, cohorts=[cohort(contract_end_year=None, evidence_status="unknown",
                                          contract_case=case, turnover_years=10)])
        assert coord.data.convertible_existing("c1", 2035) == expected


def test_contract_lock_delays_conversion_until_expiry(sets):
    coord = setup(sets, price=400., cohorts=[cohort(contract_end_year=2037)])
    records = coord.run()
    assert records.contracts
    assert min(c.delivery_start_year for c in records.contracts) >= 2037
    assert sum(r["mw"] for r in records.cohort_conversions) == pytest.approx(200.)
    assert len(records.cohort_conversions) == 1


@pytest.mark.parametrize("price,conversion,adopts", [(400., 50., True), (20., 0., False), (400., 100000., False)])
def test_conversion_depends_on_lifecycle_savings(sets, price, conversion, adopts):
    coord = setup(sets, price=price, cohorts=[cohort(conversion_cost_usd_per_kw=conversion)])
    records = coord.run()
    assert bool(records.commitments) is adopts
    if adopts:
        assert len(records.cohort_conversions) == 1
        assert records.cohort_conversions[0]["conversion_cost_usd"] == pytest.approx(10_000_000.)
        assert all(f["buyer_cap_compliant"] and f["npv_at_contract_usd"] >= -1. for f in records.project_finance)


def test_annual_price_trajectory_changes_adoption(sets):
    paths = pd.DataFrame([dict(region="PJM", option_id="grid", year=y,
                               price_usd_per_mwh=300. if y < 2035 else 20.) for y in range(2030, 2055)])
    cheap_future = setup(sets, price=300., paths=paths).run()
    expensive_future = setup(sets, price=20., paths=paths.assign(price_usd_per_mwh=400.)).run()
    assert not cheap_future.commitments
    assert expensive_future.commitments


@pytest.mark.parametrize("mode", ["technical", "central"])
@pytest.mark.parametrize("fixed_om,retires", [(10., False), (40., True)])
def test_bridge_to_smr_2035_dispatch_and_economic_retirement(sets, mode, fixed_om, retires):
    records = setup(sets, new=True, bridge=True, price=400., mode=mode,
                    techs={"grid": technology(fixed_om_usd_per_kw_yr=fixed_om)}).run()
    assert records.commitments[0].order_year == 2030
    assert records.contracts[0].delivery_start_year == 2035
    built = [r for r in records.bridge_investments if not r["sunk"]]
    assert built[0]["year_started"] == 2030
    assert built[0]["mw"] == pytest.approx(200.)
    assert built[0]["capital_cost_usd"] == pytest.approx(20_000_000.)
    early = [r for r in records.bridge_exits if r["year"] == 2035]
    assert sum(r["mw"] for r in early) == pytest.approx(200. if retires else 0.)
    assert sum(r["early_exit_cost_usd"] for r in early) == pytest.approx(4_000_000. if retires else 0.)
    # Cheap idle capacity can be retained for demand after SMR retirement.
    idle = [r for r in records.bridge_dispatch if r["year"] == 2035]
    assert sum(r["capacity_mw"] for r in idle) == pytest.approx(0. if retires else 200.)
    assert sum(r["fixed_om_cost_usd"] for r in idle) == pytest.approx(0. if retires else 2_000_000.)
    for y in range(2030, 2037):
        smr = sum(r["mw"] for r in records.flows if r["year"] == y)
        bridge = sum(r["mw"] for r in records.bridge_dispatch if r["year"] == y)
        shed = sum(r["mw"] for r in records.unserved if r["year"] == y)
        assert smr + bridge + shed == pytest.approx(200.)
        assert bridge == pytest.approx(200. if y < 2035 else 0.)


def test_explicit_onsite_capacity_and_connection_delay_leave_visible_unserved(sets):
    techs = {"onsite": technology("onsite", available_from_year=2032,
                                  max_new_capacity_mw=80., fuel_usd_per_mwh=90.)}
    coord = setup(sets, mode="no_smr", new=True, bridge=True, techs=techs)
    coord.data.params.cfg["supply_paths"]["national_active_new_capacity_mw_by_kind"] = {"onsite": 80.}
    records = coord.run()
    dispatch = pd.DataFrame(records.bridge_dispatch)
    assert dispatch.loc[dispatch.year < 2032, "mw"].sum() == 0.
    assert dispatch.loc[dispatch.year == 2032, "mw"].sum() == pytest.approx(80.)
    assert sum(r["mw"] for r in records.unserved if r["year"] == 2032) == pytest.approx(120.)


def test_existing_capacity_is_sunk_and_cohorts_do_not_count_as_new(sets):
    records = setup(sets, bridge=True, mode="no_smr", techs={"grid": technology(
        existing_capacity_mw=200., max_new_capacity_mw=0., capex_usd_per_kw=90000.)}).run()
    assert all(r["capital_cost_usd"] == 0. for r in records.bridge_investments)
    assert sum(r["mw"] for r in records.bridge_dispatch if r["year"] == 2030) == pytest.approx(200.)
    assert not records.cohort_conversions


def test_two_cohorts_only_eligible_capacity_can_be_assigned(sets):
    records = setup(sets, price=600., cohorts=[cohort(load_mw=150.), cohort(cohort_id="locked", load_mw=50.,
                      contract_end_year=2080)]).run()
    assert records.contracts
    assert sum(c.volume_mwh_per_year for c in records.contracts) <= 150. * 8760. + 1e-3
    assert {r["cohort_id"] for r in records.cohort_conversions} == {"operating"}


def test_base_year_cohorts_scale_with_draw_stock_but_preserve_contract_lock(sets):
    coord = setup(sets, cohorts=[cohort(load_mw=120., base_load_year=2026),
                              cohort(cohort_id="locked", load_mw=80., contract_end_year=2040, base_load_year=2026)])
    data = coord.data
    panel = data.demand.copy()
    panel.loc[panel.year >= 2030, "demand_existing_mw"] = 300.
    panel.loc[panel.year >= 2038, "demand_existing_mw"] = 100.
    rebuilt = co.ModelData(panel, data.sites, data.edges, data.params, supply_cohorts=data.supply_cohorts)
    assert rebuilt.convertible_existing("c1", 2035) == pytest.approx(180.)
    assert rebuilt.convertible_existing("c1", 2038) == pytest.approx(60.)
    assert rebuilt.convertible_existing("c1", 2040) == pytest.approx(100.)


def test_cluster_price_paths_override_region_and_add_option_premium_once(sets):
    coord = setup(sets)
    d = coord.data
    d.params.cfg["outside_options"]["grid_cfe_247"] = dict(adder_usd_per_mwh=25., clean_firm=True)
    paths = pd.DataFrame([dict(cluster_id=c, region="PJM", option_id="grid", year=2030,
                               price_usd_per_mwh=price) for c, price in [(None, 80.), ("c1", 120.), ("c2", 150.)]])
    updated = co.ModelData(d.demand, d.sites, d.edges, d.params, supply_cohorts=d.supply_cohorts,
                          outside_price_paths=paths)
    options = {o.option_id: o.price_usd_per_mwh for o in updated.supply.options("c1", 2030)}
    assert options == {"grid": 120., "grid_cfe_247": 145.}


def test_switch_cost_reduces_buyer_cap_and_forced_order_fails_finance(sets):
    from smr_dc_learning.integrated import solver
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, price=400., cohorts=[cohort(conversion_cost_usd_per_kw=100000.)])
    f, o = coord._costs(2030)
    projects = coord._projects(2030, f, o, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, f, o, 1)
    window.N.fix(("s_good", "ipwr77", 2030), 3)
    result = (solver.solve_matrix(window.m, threads=1) if window.model is None
              else solver.solve_pyomo(window.model, threads=1))
    assert result.status == "infeasible"
    assert result.n_solutions == 0


def test_onsite_bridge_can_retire_into_smr_with_frozen_lease_buyout(sets):
    tech = technology("onsite", fuel_usd_per_mwh=500., lifetime_years=6,
                       fixed_om_usd_per_kw_yr=40., lease_usd_per_kw_yr=10.)
    records = setup(sets, new=True, bridge=True, techs={"onsite": tech}).run()
    assert records.contracts[0].delivery_start_year == 2035
    assert sum(r["mw"] for r in records.bridge_dispatch if r["year"] == 2030 and r["kind"] == "onsite") == pytest.approx(200.)
    exits = [r for r in records.bridge_exits if r["year"] == 2035]
    assert sum(r["lease_buyout_usd"] for r in exits) == pytest.approx(2_000_000.)
    assert sum(r["early_exit_cost_usd"] for r in exits) == pytest.approx(4_000_000.)


def test_bridge_backup_reserves_built_capacity_not_an_unlimited_grid(sets):
    tech = technology(existing_capacity_mw=200., max_new_capacity_mw=0.)
    coord = setup(sets, bridge=True, price=600., techs={"grid": tech})
    coord.data.params.cfg["adequacy_states"]["pack_outage"] = True
    records = coord.run()
    for year in range(2030, 2037):
        grid = sum(r["mw"] for r in records.outside if r["year"] == year)
        backup = sum(r["mw"] for r in records.backup if r["year"] == year)
        capacity = sum(r["firm_capacity_mw"] for r in records.bridge_dispatch if r["year"] == year)
        assert grid + backup <= capacity + 1e-5
        assert capacity <= 200. + 1e-5


def test_natural_bridge_retirement_is_recorded_without_early_exit_fee(sets):
    records = setup(sets, new=True, bridge=True, mode="no_smr", techs={"grid": technology(
        lifetime_years=2, early_exit_cost_usd_per_kw=1000., retirement_cost_usd_per_kw=3.)}).run()
    exits = [r for r in records.bridge_exits if r["year"] == 2032]
    assert sum(r["mw"] for r in exits) == pytest.approx(200.)
    assert sum(r["early_exit_cost_usd"] for r in exits) == 0.
    assert sum(r["retirement_cost_usd"] for r in exits) == pytest.approx(600000.)


def test_supply_overlay_runs_with_unknown_contracts_locked(sets):
    coord = setup(sets, cohorts=[cohort(contract_end_year=None, contract_case="locked", evidence_status="unknown")])
    data = coord.data
    pp._deep_update(data.params.cfg, pp.load_yaml(ROOT / "config/integrated/supply_paths.yaml")["model"])
    rebuilt = co.ModelData(data.demand, data.sites, data.edges, data.params, supply_cohorts=data.supply_cohorts)
    records = co.Coordinator(rebuilt, coord.learning).run()
    assert not records.cohort_conversions
    assert records.bridge_dispatch
    assert all(r["capital_cost_usd"] == 0. for r in records.bridge_investments if r["sunk"])


def test_no_conversion_or_bridge_cost_recharged_in_later_windows(sets):
    coord = setup(sets, bridge=True, price=500., cohorts=[cohort(conversion_cost_usd_per_kw=50.)],
                  techs={"grid": technology(existing_capacity_mw=200., fixed_om_usd_per_kw_yr=10.)})
    records = coord.run()
    conversions = pd.DataFrame(records.cohort_conversions)
    assert conversions.switching_cost_usd.sum() == pytest.approx(10_000_000.)
    assert not conversions.duplicated(["contract_id", "cohort_id"]).any()
    assert len({r["asset_id"] for r in records.bridge_investments}) == len(records.bridge_investments)
    assert max(abs(r["residual_usd"]) for r in records.objective_audit) < 1.


def test_bridge_exit_obligation_is_in_buyer_constraint_not_only_objective(sets):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, new=True, bridge=True, price=500., techs={"grid": technology(
        existing_capacity_mw=200., max_new_capacity_mw=0., early_exit_cost_usd_per_kw=100000.)})
    f, o = coord._costs(2030)
    projects = coord._projects(2030, f, o, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, f, o, 1)
    window.N.fix(("s_good", "ipwr77", 2030), 3)
    window.add(window.bridge.retire["incumbent:c1:grid", 2035] == 200.)
    with pytest.raises(RuntimeError, match="no valid solution"):
        window.solve()


def test_developer_guarantee_does_not_change_buyers_switching_cost_cap(sets):
    coord = setup(sets, price=500., cohorts=[cohort(conversion_cost_usd_per_kw=1000.)])
    baseline = coord.run()
    guaranteed = setup(sets, price=500., cohorts=[cohort(conversion_cost_usd_per_kw=1000.)])
    guaranteed.data.params.policy = pol.PolicyCase("guarantee", wacc_reduction=0.03)
    supported = guaranteed.run()
    assert baseline.contracts and supported.contracts
    assert baseline.contracts[0].buyer_cap_usd_per_mwh == pytest.approx(supported.contracts[0].buyer_cap_usd_per_mwh)


def test_cluster_initial_capacity_overrides_cohort_proxy_and_is_available_now(sets):
    tech = technology(existing_capacity_from_cohorts=True,
                      existing_capacity_mw_by_cluster={"c1": 300.}, lead_years=4)
    coord = setup(sets, bridge=True, mode="no_smr", techs={"grid": tech})
    assert coord.data.outside_at("c1", 2030) is not None
    records = coord.run()
    incumbents = [r for r in records.bridge_investments if r["sunk"]]
    assert sum(r["mw"] for r in incumbents) == pytest.approx(300.)
    assert sum(r["capital_cost_usd"] for r in incumbents) == 0.
    assert sum(r["mw"] for r in records.unserved if r["year"] == 2030) == 0.


def test_new_grid_connection_respects_four_year_lead(sets):
    records = setup(sets, bridge=True, mode="no_smr", new=True, techs={"grid": technology(lead_years=4)}).run()
    assert min(r["year_available"] for r in records.bridge_investments) == 2034
    assert sum(r["mw"] for r in records.outside if r["year"] < 2034) == 0.
    assert sum(r["mw"] for r in records.unserved if r["year"] == 2033) == pytest.approx(200.)
    assert sum(r["mw"] for r in records.outside if r["year"] == 2034) == pytest.approx(200.)


def test_incumbent_availability_does_not_advance_new_connection_date(sets):
    records = setup(sets, bridge=True, mode="no_smr", techs={"grid": technology(
        existing_capacity_mw=80., available_from_year=2038, lead_years=4)}).run()
    assert all(sum(r["mw"] for r in records.outside if r["year"] == year) == pytest.approx(80.)
               for year in range(2030, 2037))


def test_bridge_terminal_obligations_include_fixed_om_when_exit_is_costly(sets):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, bridge=True, mode="no_smr", new=True, price=0., techs={"grid": technology(
        existing_capacity_mw=200., max_new_capacity_mw=0., lifetime_years=24,
        fixed_om_usd_per_kw_yr=20., early_exit_cost_usd_per_kw=1000.)})
    coord.data.params.cfg["discount_rate_social"] = 0.
    window = BatchWindow(coord, 2030, pd.DataFrame(), {}, {}, 1, no_new_orders=True).solve()
    # The incumbent has four idle years after the common 2049 endpoint.
    # At zero discount, holding for 80 USD/kW is cheaper than a 1000 USD/kW exit.
    assert window.years[-1] == 2049
    assert window.value(window.bridge.operating["c1", 2030]) == pytest.approx(4_000_000.)
    assert window.value(window.bridge.terminal["c1", 2049]) == pytest.approx(16_000_000.)
    assert window.value(window.bridge.operating["c1", 2049]) == pytest.approx(20_000_000.)


def test_grid_options_share_one_connection_budget(sets):
    tech = technology(max_new_capacity_mw=100.)
    coord = setup(sets, new=True, bridge=True, mode="no_smr", techs={
        "grid": tech, "grid_cfe_247": dict(tech, clean_firm=True)})
    records = coord.run()
    assert sum(r["mw"] for r in records.outside if r["year"] == 2030) == pytest.approx(100.)
    assert sum(r["mw"] for r in records.unserved if r["year"] == 2030) == pytest.approx(100.)


def test_national_new_bridge_limit_does_not_multiply_with_cluster_count(sets):
    coord = setup(sets, new=True, bridge=True, mode="no_smr")
    data = coord.data
    data.params.cfg["supply_paths"]["national_new_capacity_mw_by_kind"] = {"grid": 150.}
    second = data.demand.assign(cluster_id="c2", grid_node_id="cluster-c2")
    demand = pd.concat([data.demand, second], ignore_index=True)
    rebuilt = co.ModelData(demand, data.sites, data.edges, data.params, supply_cohorts=pd.DataFrame())
    records = co.Coordinator(rebuilt, coord.learning, smr_allowed=False).run()
    for year in range(2030, 2037):
        served = min((year - 2029) * 150., 400.)
        assert sum(r["mw"] for r in records.outside if r["year"] == year) == pytest.approx(served)
        assert sum(r["mw"] for r in records.unserved if r["year"] == year) == pytest.approx(400. - served)
        assert sum(r["mw"] for r in records.bridge_investments if r["year_started"] == year and not r["sunk"]) <= 150. + 1e-5


def test_shared_receiving_node_has_explicit_annual_grid_connection_cap(sets):
    coord = setup(sets, new=True, bridge=True, mode="no_smr")
    data = coord.data
    data.params.cfg["supply_paths"]["grid_connection_capacity_mw_by_node"] = {
        "cluster-c1": {2030: 100., 2032: 250.}}
    demand = pd.concat([data.demand, data.demand.assign(cluster_id="c2")], ignore_index=True)
    rebuilt = co.ModelData(demand, data.sites, data.edges, data.params, supply_cohorts=pd.DataFrame())
    records = co.Coordinator(rebuilt, coord.learning, smr_allowed=False).run()
    assert sum(r["mw"] for r in records.outside if r["year"] == 2030) == pytest.approx(100.)
    assert sum(r["mw"] for r in records.outside if r["year"] == 2032) == pytest.approx(250.)


def test_explicit_start_year_counterfactual_initializes_all_load_once(sets):
    coord = setup(sets, new=True, bridge=True, mode="no_smr")
    data = coord.data
    data.params.cfg["supply_paths"]["initial_capacity_basis"] = "start_year_demand_no_smr_counterfactual"
    rebuilt = co.ModelData(data.demand, data.sites, data.edges, data.params, supply_cohorts=pd.DataFrame())
    records = co.Coordinator(rebuilt, coord.learning, smr_allowed=False).run()
    first = [r for r in records.bridge_investments if r["year_started"] == 2030]
    assert sum(r["mw"] for r in first) == pytest.approx(200.)
    assert all(r["sunk"] and r["capital_cost_usd"] == 0. for r in first)
    assert all(r["initial_capacity_basis"] == "start_year_demand_no_smr_counterfactual" for r in first)


def test_buyer_lifecycle_comparison_includes_avoidable_outside_fixed_cost(sets):
    records = setup(sets, new=True, bridge=True, techs={"onsite": technology("onsite",
        fuel_usd_per_mwh=40., existing_capacity_mw=200., max_new_capacity_mw=200.,
        fixed_om_usd_per_kw_yr=4000., early_exit_cost_usd_per_kw=0.)}).run()
    assert records.contracts
    assert records.contracts[0].price_usd_per_mwh > 40.
    assert all(r["buyer_cap_compliant"] and r["npv_at_contract_usd"] >= -1. for r in records.project_finance)


def test_counterfactual_keeps_independent_outside_assets_after_smr_conversion(sets):
    c3 = setup(sets, new=True, bridge=True, price=500.).run()
    c0 = setup(sets, new=True, bridge=True, price=500., mode="no_smr").run()
    actual = pd.DataFrame(c3.buyer_counterfactual).set_index(["cluster_id", "year"])
    expected = pd.DataFrame(c0.buyer_counterfactual).set_index(["cluster_id", "year"])
    assert actual.start_year_cost_usd.to_numpy() == pytest.approx(expected.start_year_cost_usd.to_numpy())
    assert actual.end_year_cost_usd.to_numpy() == pytest.approx(expected.end_year_cost_usd.to_numpy())
    assert actual.loc[("c1", 2030), "start_year_cost_usd"] == pytest.approx(20_000_000.)
    assert actual.loc[("c1", 2035), "end_year_cost_usd"] == pytest.approx(876_200_000.)


@pytest.mark.parametrize("mode", ["central", "technical"])
def test_zero_smr_supply_cash_matches_the_baseline_with_same_annual_assessment(sets, mode):
    from smr_dc_learning.integrated import ledgers

    coord = setup(sets, bridge=True, mode=mode, price=20.,
                  cohorts=[cohort(contract_end_year=None, contract_case="locked")],
                  techs={"grid": technology(existing_capacity_mw=200., lead_years=2,
                                            max_new_capacity_mw=200.)})
    d = coord.data
    d.params.cfg.update(batch_years=1, decision_years=4, lookahead_years=0)
    demand = d.demand.copy()
    demand.loc[demand.year >= 2032, "demand_existing_mw"] = 400.
    data = co.ModelData(demand, d.sites, d.edges, d.params, supply_cohorts=d.supply_cohorts)
    actual = co.Coordinator(data, ls.LearningState(copy.deepcopy(sets))).run()
    baseline = co.Coordinator(data, ls.LearningState(copy.deepcopy(sets)), smr_allowed=False).run()
    assert not actual.commitments
    bills = ledgers.build_ledgers(actual, data, "zero_smr")["buyer_bill_ledger"]
    cf_bills = ledgers.build_ledgers(baseline, data, "outside_only")["buyer_bill_ledger"]
    assert bills.bill_usd.to_numpy() == pytest.approx(cf_bills.bill_usd.to_numpy(), abs=1.)
    assert bills.bill_delta_usd.to_numpy() == pytest.approx([0.] * 4, abs=1.)
    assert bills.unserved_mwh.sum() == pytest.approx(0., abs=1e-5)
    assert sum(r["mw"] for r in baseline.bridge_investments
               if not r["sunk"] and r["year_started"] == 2030) == pytest.approx(200.)
    tail = max(design.construction_years + design.lifetime_years for design in data.params.designs.values())
    for records in (actual, baseline):
        for solve in records.solves:
            last_order = solve["year"]
            assert solve["assessment_last_year"] == last_order + tail - 1
    assert len(baseline.solves) == 4


def test_prescreen_cluster_frame_uses_requested_year_price(sets):
    paths = pd.DataFrame([dict(cluster_id="c1", region="PJM", option_id="grid", year=year,
                               price_usd_per_mwh=price) for year, price in [(2030, 116.145), (2040, 123.614)]])
    data = setup(sets, paths=paths).data
    assert data.cluster_frame(2030).iloc[0].outside_price == pytest.approx(116.145)
    assert data.cluster_frame(2040).iloc[0].outside_price == pytest.approx(123.614)


@pytest.mark.parametrize("grid_capacity", [0., 40.])
def test_locked_supplies_cannot_reuse_the_same_unserved_load(sets, grid_capacity):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    techs = {
        "grid": technology(existing_capacity_mw=grid_capacity, max_new_capacity_mw=0.),
        "onsite": technology("onsite", max_new_capacity_mw=0., fuel_usd_per_mwh=100.),
        "other": technology("onsite", existing_capacity_mw=100., max_new_capacity_mw=0., fuel_usd_per_mwh=100.),
    }
    coord = setup(sets, bridge=True, mode="no_smr", techs=techs, cohorts=[
        cohort(load_mw=100., contract_end_year=2032),
        cohort(cohort_id="onsite_locked", current_supply="onsite", load_mw=100., contract_end_year=2032)])
    window = BatchWindow(coord, 2030, pd.DataFrame(), {}, {}, 1, no_new_orders=True).solve()
    assert window.value(window.Shed["c1", 2030]) == pytest.approx(200. - grid_capacity)
    assert window.value(sum(window.bridge.dispatch_by_technology["c1", "other", 2030])) == pytest.approx(0.)
    assert window.value(sum(window.bridge.dispatch_by_technology["c1", "grid", 2030])) == pytest.approx(grid_capacity)
    assert window.value(sum(window.bridge.dispatch_by_technology["c1", "other", 2032])) == pytest.approx(100.)
    assert window.value(window.Shed["c1", 2032]) == pytest.approx(100. - grid_capacity)


def test_avoided_bridge_capital_can_fund_a_developer_feasible_contract(sets):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, bridge=True, new=True, price=20., techs={"grid": technology(
        capex_usd_per_kw=100000., fixed_om_usd_per_kw_yr=1000., lifetime_years=2,
        early_exit_cost_usd_per_kw=0.)})
    factory, onsite = coord._costs(2030)
    projects = coord._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, factory, onsite, 1).solve()
    window.commit_orders({2030})
    assert coord.records.contracts
    assert coord.records.contracts[0].price_usd_per_mwh > 20.
    assert all(r["npv_at_contract_usd"] >= -1. and r["buyer_cap_compliant"] for r in coord.records.project_finance)
    for cost, allowance in window.allocation.buyer_limits.values():
        assert window.value(cost) <= window.value(allowance) + 1.


def test_zero_volume_cohort_cannot_finance_an_order(sets):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, bridge=True, price=500., techs={"grid": technology(existing_capacity_mw=200.)})
    factory, onsite = coord._costs(2030)
    projects = coord._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, factory, onsite, 1)
    window.N.fix(("s_good", "ipwr77", 2030), 3)
    for key in window.allocation.rows:
        if key[-1] != "__new__":
            window.allocation.payment.fix(key, 0.)
    # New demand is zero. Its unconstrained payment cannot fund existing-load supply.
    with pytest.raises(RuntimeError, match="no valid solution"):
        window.solve()


@pytest.mark.parametrize("tenor,tiny_new", [(7, False), (20, False), (20, True)])
def test_frozen_nonzero_contracts_recover_the_selected_developer_revenue(sets, tmp_path, tenor, tiny_new):
    from smr_dc_learning.integrated import ledgers
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, bridge=True, price=500., ppa_tenor_years=tenor,
                  techs={"grid": technology(existing_capacity_mw=200.)})
    if tiny_new:
        d = coord.data
        coord.data = co.ModelData(d.demand.assign(demand_pipeline_expected_mw=1.), d.sites, d.edges,
                                 d.params, supply_cohorts=d.supply_cohorts)
    factory, onsite = coord._costs(2030)
    projects = coord._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, factory, onsite, 1)
    if tiny_new:
        for key in window.allocation.rows:
            if key[-1] == "__new__":
                window.allocation.cohort_h.fix(key, 5e-7)
                window.allocation.payment.fix(key, 10.)
    window.solve()
    window.commit_orders({2030})
    assert coord.records.contracts
    for key in window.allocation.rows:
        if window.value(window.allocation.cohort_h[key]) <= 0.:
            assert window.value(window.allocation.payment[key]) == pytest.approx(0., abs=1.)
    window.record_dispatch(coord.years)
    tables = ledgers.build_ledgers(coord.records, coord.data, "funding_roundtrip")
    persisted = {}
    for name in ("contracts", "deployment_batches", "project_finance_ledger"):
        path = tmp_path / f"{name}.csv"
        tables[name].to_csv(path, index=False)
        persisted[name] = pd.read_csv(path)
    if tiny_new:
        new_contracts = persisted["contracts"].query("load_kind == 'new'")
        assert len(new_contracts) == 1
        assert new_contracts.volume_mwh_per_year.iloc[0] == pytest.approx(5e-7 * co.HOURS)
    for key, batch in window.batches.items():
        if window.value(window.N[key]) < 0.5:
            continue
        selected = sum(window.value(window.allocation.revenue(key, edge)) for edge in batch.edges)
        frame = persisted["contracts"]
        contracts = frame[(frame.site_id == key[0]) & (frame.design == key[1]) & (frame.order_year == key[2])]
        bid = contracts.batch_id.iloc[0]
        finance = persisted["project_finance_ledger"].set_index("batch_id").loc[bid]
        deployment = persisted["deployment_batches"].query("batch_id == @bid")
        assert deployment.modules.sum() == finance.modules
        npv = 0.
        for module in deployment.itertuples(index=False):
            capital = ledgers._capital_spec(module, coord.data)
            npv += (capital.pv_itc() + capital.pv_grant() - capital.pv_capex()
                    - capital.fom_usd_per_kw_yr * 1000. * capital.cap_mw * capital.pv_operating()) * module.modules
        npv -= finance.network_cost_usd
        assert finance.export_mw == 0. and coord.data.params.policy.ptc_usd_per_mwh == 0.
        frozen = 0.
        for contract in contracts.itertuples():
            edge = coord.data.edge_attr[contract.edge_id]
            for year in range(contract.delivery_start_year, contract.retire_year):
                df = (1. + capital.wacc) ** -(year - contract.order_year + 1)
                price = contract.price_usd_per_mwh if year < contract.end_year else contract.tail_price_usd_per_mwh
                receipt = price * contract.volume_mwh_per_year * df
                npv += receipt - (contract.volume_mwh_per_year / edge.haircut
                    * (capital.vc_usd_per_mwh + edge.adder_usd_per_mwh) + contract.backup_mw * window.standby) * df
                if year < contract.end_year:
                    frozen += receipt
        assert npv >= -1.
        assert npv == pytest.approx(finance.npv_at_contract_usd, abs=1.)
        assert npv == pytest.approx(window.value(window.financial[key][0]) - selected + frozen, abs=1.)


def test_tiny_volume_cannot_carry_arbitrary_lifecycle_payment(sets):
    from smr_dc_learning.integrated.batch_window import BatchWindow

    coord = setup(sets, bridge=True, price=500., techs={"grid": technology(existing_capacity_mw=200.)})
    d = coord.data
    coord.data = co.ModelData(d.demand.assign(demand_pipeline_expected_mw=1.), d.sites, d.edges,
                             d.params, supply_cohorts=d.supply_cohorts)
    factory, onsite = coord._costs(2030)
    projects = coord._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    window = BatchWindow(coord, 2030, projects, factory, onsite, 1)
    for key in window.allocation.rows:
        if key[-1] == "__new__":
            window.allocation.cohort_h.fix(key, 1e-7)
            window.allocation.payment.fix(key, 1000.)
    with pytest.raises(RuntimeError, match="no valid solution"):
        window.solve()
