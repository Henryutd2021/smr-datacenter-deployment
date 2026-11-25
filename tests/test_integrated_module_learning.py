"""Executed modules must earn unique national experience and preserve frozen cash flows."""
import copy
import json

import pytest

from smr_dc_learning.integrated import coordination as co
from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated import params, policy
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT, tiny_cfg, tiny_tables


@pytest.fixture(scope="module")
def ipwr_components():
    return ls.build_component_sets(ROOT, ["ipwr77"], "base")


def world(sets, *, sites=1, years=1, lookahead=0, clock="order", participation=False, policy_id="P1_no_support"):
    cfg = tiny_cfg(designs=["ipwr77"], decision_years=years, lookahead_years=lookahead,
                   batch_years=1, manufacturing_limits={"ipwr77": 12}, manufacturing_growth=0.,
                   learning_clock=clock, onsite_learning_milestone="cod")
    cfg["model"]["participation"]["enabled"] = participation
    tables = tiny_tables(outside_price=500., demand_mw=1000.)
    tables["sites"] = tables["sites"].iloc[:sites].copy()
    tables["sites"]["earliest_order_year"] = 2030
    tables["sites"]["capacity_count_basis"] = "ipwr77_modules_v2"
    tables["sites"]["max_modules_by_archetype"] = json.dumps({"ipwr77": 6})
    tables["edges"] = tables["edges"][tables["edges"].site_id.isin(tables["sites"].site_id)].copy()
    tables["edges"]["interconnection_lead_years"] = 1.
    cases = policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    p = params.build_params(ROOT, cfg, cases[policy_id])
    data = co.ModelData(tables["demand"], tables["sites"], tables["edges"], p)
    return co.Coordinator(data, ls.LearningState(copy.deepcopy(sets), clock=clock))


def window(planner, year):
    planner.learning.advance_to(year)
    fac, onsite = planner._costs(year)
    projects = planner._projects(year, fac, onsite, window_years=1, demand_basis="window")
    return BatchWindow(planner, year, projects, fac, onsite, 1)


def component_names(w):
    """The window model's component names, whichever engine built it."""
    return set(w.model.component_map()) if w.model is not None else set(w.m._names)


def test_ipwr77_is_one_module_and_manufacturing_counts_modules():
    d = ls.design_params(["ipwr77"], .93)["ipwr77"]
    assert d.cap_mwe == 77.
    assert d.cap_mwe * d.first_core_thm_per_mwe == pytest.approx(9.24)
    assert d.cap_mwe * d.reload_thm_per_mwe_yr == pytest.approx(1.694)
    assert ls.manufacturing_caps(["ipwr77"], 2030, 0., range(2030, 2031))["ipwr77"][2030] == 12


@pytest.mark.parametrize("count", [3, 4])
def test_modules_use_distinct_factory_prices(ipwr_components, count):
    planner = world(ipwr_components)
    w = window(planner, 2030)
    key = next(iter(w.batches))
    w.N.fix(key, count)
    w.solve().commit_orders({2030})
    cs = sorted(planner.records.commitments, key=lambda c: c.national_unit_index)
    assert len(cs) == count and sum(c.packs * 77 for c in cs) == 77 * count
    assert [c.national_unit_index for c in cs] == list(range(1, count + 1))
    assert [c.capex_factory_usd_per_kwe for c in cs] == pytest.approx([
        ipwr_components["ipwr77"].factory_cost(j) * planner.cost_deflator for j in range(1, count + 1)])
    assert len({c.capex_onsite_usd_per_kwe for c in cs}) == 1
    assert planner.learning.ordered["ipwr77"] == count
    names = component_names(w)
    assert "N" in names and "Design" not in names


def test_two_sites_cannot_reuse_or_skip_national_factory_indices(ipwr_components):
    planner = world(ipwr_components, sites=2)
    w = window(planner, 2030)
    for key in w.batches:
        w.N.fix(key, 2)
    w.solve().commit_orders({2030})
    cs = planner.records.commitments
    assert sorted(c.national_unit_index for c in cs) == [1, 2, 3, 4]
    actual = sum(c.capex_factory_usd_per_kwe * 77000 for c in cs)
    expected = sum(ipwr_components["ipwr77"].factory_cost(j) for j in range(1, 5)) * planner.cost_deflator * 77000
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("initial,expansion", [(3, 2), (4, 1)])
def test_expansion_uses_new_factory_experience_but_only_completed_site_experience(ipwr_components, initial, expansion):
    planner = world(ipwr_components, years=7)
    first = window(planner, 2030)
    first.N.fix(next(iter(first.batches)), initial)
    first.solve().commit_orders({2030})
    original = [(c.capex_factory_usd_per_kwe, c.capex_onsite_usd_per_kwe) for c in planner.records.commitments]
    second = window(planner, 2031)
    second.N.fix(next(iter(second.batches)), expansion)
    second.solve().commit_orders({2031})
    extra = sorted(planner.records.commitments[initial:], key=lambda c: c.national_unit_index)
    assert [c.national_unit_index for c in extra] == list(range(initial + 1, initial + expansion + 1))
    assert all(c.capex_onsite_usd_per_kwe == original[0][1] for c in extra)
    assert [(c.capex_factory_usd_per_kwe, c.capex_onsite_usd_per_kwe) for c in planner.records.commitments[:initial]] == original
    _, onsite = planner._costs(2035)
    sid = extra[0].site_id
    assert onsite[sid]["ipwr77"] == pytest.approx(ipwr_components["ipwr77"].onsite_cost(initial + 1) * planner.cost_deflator)


def test_annual_planner_chooses_three_then_two_modules_without_fixed_orders(ipwr_components):
    planner = world(ipwr_components, years=9, lookahead=4, participation=True)
    data, p = planner.data, planner.data.params
    p.caps["ipwr77"] = dict.fromkeys(p.caps["ipwr77"], 3)
    demand = data.demand.copy()
    for column in ["demand_existing_mw", "demand_nominal_mw", "demand_expected_mw", "demand_fixed_mw", "existing_load_base_mw"]:
        demand[column] = demand.year.map(lambda year: (3 if year < 2037 else 5) * 77 * .93)
    sites = data.sites.copy()
    sites["max_modules_by_archetype"] = json.dumps({"ipwr77": 5})
    planner = co.Coordinator(co.ModelData(demand, sites, data.edges, p), planner.learning)
    records = planner.run()
    orders = {}
    for module in records.commitments:
        orders[module.order_year] = orders.get(module.order_year, 0) + module.packs
    assert orders == {2030: 3, 2032: 2}
    assert [row["year"] for row in records.learning] == list(range(2030, 2039))
    assert all(row["status"] == "optimal" for row in records.solves)


def test_factory_cod_clock_does_not_learn_from_unfinished_siblings(ipwr_components):
    planner = world(ipwr_components, clock="cod")
    w = window(planner, 2030)
    w.N.fix(next(iter(w.batches)), 3)
    w.solve().commit_orders({2030})
    cs = planner.records.commitments
    assert len(cs) == 3
    assert len({c.capex_factory_usd_per_kwe for c in cs}) == 1
    assert planner.learning.units("ipwr77") == 0


def test_factory_and_site_cod_clocks_share_one_cutoff(ipwr_components):
    """A module is in service from the start of its COD year: both clocks count it from that year."""
    planner = world(ipwr_components, clock="cod")
    w = window(planner, 2030)
    w.N.fix(next(iter(w.batches)), 3)
    w.solve().commit_orders({2030})
    first = planner.records.commitments[0]
    for year, completed in ((first.cod_year - 1, 0), (first.cod_year, 3)):
        planner.learning.advance_to(year)
        assert planner.learning.units("ipwr77") == completed
        assert planner._site_onsite_index(first.site_id, year) == completed + 1

    seen = []

    def spy(year):
        seen.append(year)
        raise StopIteration

    planner.learning.advance_to = spy
    with pytest.raises(StopIteration):
        planner._decision_batch([2031], window_years=1)
    assert seen == [2031]


def test_module_itc_obligation_matches_executed_capital(ipwr_components):
    planner = world(ipwr_components, policy_id="P0_48e", participation=True)
    w = window(planner, 2030)
    key = next(iter(w.batches))
    w.N.fix(key, 3)
    w.solve()
    optimized_support = w.value(w.financial[key][1])
    w.commit_orders({2030})
    capital = sum((c.capex_factory_usd_per_kwe + c.capex_onsite_usd_per_kwe) * 77000 for c in planner.records.commitments)
    expected = .30 * capital / 1.07 ** 5
    assert optimized_support == pytest.approx(expected)
    assert planner.budget_used == pytest.approx(expected)
    assert min(f["npv_at_contract_usd"] for f in planner.records.project_finance) >= -1.
