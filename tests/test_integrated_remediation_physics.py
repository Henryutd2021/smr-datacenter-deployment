"""Regression cases for receiving capacity, technology-neutral utility and standby billing."""
import copy

import numpy as np
import pandas as pd
import pyomo.environ as pe
import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import coordinator, tiny_tables
from tests.test_integrated_review_regressions import build, one_site
from tests.test_integrated_supply_paths import setup, technology


@pytest.fixture(scope="module")
def sets():
    from tests.test_integrated_model import ROOT
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def shared_window(sets, capacities=None, missing_nodes=False):
    coord = setup(sets, bridge=True, new=True, mode="no_smr",
                  techs={"grid": technology(existing_capacity_mw=200., max_new_capacity_mw=0.)})
    original = coord.data
    panels = []
    for i in range(3):
        panel = original.demand.assign(cluster_id=f"c{i + 1}", receiving_node_id=None if missing_nodes else "shared")
        if capacities is not None:
            panel["receiving_node_capacity_mw"] = capacities[i]
        panels.append(panel)
    data = co.ModelData(pd.concat(panels, ignore_index=True), original.sites, original.edges,
                        original.params, supply_cohorts=pd.DataFrame())
    coord = co.Coordinator(data, ls.LearningState(copy.deepcopy(sets)), smr_allowed=False)
    return BatchWindow(coord, 2030, pd.DataFrame(), {}, {}, 1, no_new_orders=True)


@pytest.mark.parametrize("missing_nodes", [False, True])
def test_shared_receiving_proxy_does_not_destroy_incumbent_supply(sets, missing_nodes):
    w = shared_window(sets, missing_nodes=missing_nodes).solve()
    assert sum(w.value(w.Shed[c, 2030]) for c in w.data.clusters) == pytest.approx(0.)
    assert sum(w.value(w.Grid[c, 2030]) for c in w.data.clusters) == pytest.approx(600.)


@pytest.mark.parametrize("capacities", [[500., 500., 500.], [500., None, None]])
def test_explicit_shared_receiving_limit_is_not_added_per_cluster(sets, capacities):
    w = shared_window(sets, capacities).solve()
    assert sum(w.value(w.Shed[c, 2030]) for c in w.data.clusters) == pytest.approx(100.)


def test_contradictory_explicit_shared_limits_fail_before_solving(sets):
    with pytest.raises(ValueError, match=r"receiving.*capacity"):
        shared_window(sets, [500., 600., 500.])


@pytest.mark.parametrize("objective,clean_mw", [("resource_net_of_service_value", 200.),
                                              ("resource_cost", 0.), ("private_cost", 0.)])
def test_clean_grid_receives_the_same_service_value_as_smr(sets, objective, clean_mw):
    techs = {"grid": technology(existing_capacity_mw=200., max_new_capacity_mw=0.),
             "clean": technology(existing_capacity_mw=200., max_new_capacity_mw=0.,
                                 clean_firm=True, variable_om_usd_per_mwh=10.)}
    coord = setup(sets, price=100., new=True, bridge=True, mode="no_smr", techs=techs,
                  objective=objective, wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": 15.},
                                            "speed_premium_usd_per_mwh": 0.})
    w = BatchWindow(coord, 2030, pd.DataFrame(), {}, {}, 1, no_new_orders=True).solve()
    dispatch = sum(w.value(q) for q in w.bridge.dispatch_by_technology["c1", "clean", 2030])
    assert dispatch == pytest.approx(clean_mw)
    w.record_dispatch([2030])
    baseline = coord.records.buyer_counterfactual[0]
    assert baseline["service_value_usd"] == pytest.approx(clean_mw * 8760. * 15.)


def load_values(w, values):
    """A synthetic solution that w.value() reads: every window variable at 0 except ``values``
    ((variable, value) pairs). The pyomo engine takes variable values, the matrix engine a loaded
    solution vector."""
    if w.model is None:
        x = np.zeros(w.m.nvariables())
        for variable, value in values:
            (column,), _, _ = variable.view()
            x[column] = value
        w.m.load_solution(x)
    else:
        for variable in w.model.component_data_objects(pe.Var):
            variable.set_value(0., skip_validation=True)
        for variable, value in values:
            variable.set_value(value)


@pytest.mark.parametrize("engine", ["pyomo", "matrix"])
def test_standby_finance_and_objective_charge_delivered_reserved_capacity(sets, engine):
    tables = one_site(tiny_tables(outside_price=500.))
    tables["sites"]["max_modules_by_archetype"] = '{"ipwr77": 1}'
    tables["edges"] = tables["edges"].assign(delivery_tier="T3", delivery_asset="grid_access",
        deliverability_haircut=.85, existing_tx_cap_mw_proxy=1000.)
    data, state = build(tables, sets, mode="technical", decision_years=1,
                        firmness={"critical_share": 1., "standby_usd_per_kw_yr": 50., "standby_dollar_year": 2024},
                        allowed_delivery_tiers=["T1", "T2", "T3"], engine=engine)
    coord = coordinator(data, state)
    fac, onsite = coord._costs(2030)
    projects = coord._projects(2030, fac, onsite, window_years=1, demand_basis="window")
    w = BatchWindow(coord, 2030, projects, fac, onsite, 1)
    k, b = next(iter(w.batches.items()))
    e = b.edges[0]
    assert w.ea[e].haircut == .85
    load_values(w, [(w.B[(*k, e)], 60.)])
    assert w.value(w.financial[k][5]) / b.spec.pv_delivering() == pytest.approx(51. * 50_000.)
    assert w.value(w.annual_objective[b.starts[e]]) == pytest.approx(51. * 50_000.)


@pytest.mark.parametrize("national,ordered,design_cap,expected", [(None, 1, 1, True),
    (None, 1, 3, False), (100., 1, 3, True), (154., 1, 3, False), (0., 0, 0, False)])
def test_manufacturing_saturation_uses_usable_module_capacity(sets, national, ordered, design_cap, expected):
    tables = one_site(tiny_tables())
    data, state = build(tables, sets, decision_years=1)
    data.params.caps["ipwr77"][2030] = design_cap
    data.params.national_cap_mwe = {2030: national} if national is not None else {}
    coord = coordinator(data, state)
    coord._finish_year(2030, {"ipwr77": ordered}, {"ipwr77": 1000.})
    row = coord.records.annual[0]
    assert (row["manufacturing_cap_bound"] or row["national_cap_bound"]) is expected
