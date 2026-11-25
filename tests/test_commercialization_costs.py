import math

import numpy as np
import pytest

from smr_dc_learning.commercialization import ROOT, costs
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.costs import (
    NOAK_SCALE_FACTOR,
    build_cost_curve,
    cumulative_cost_usd,
    learning_cost_function,
    plant_average_cost,
)
from smr_dc_learning.integrated import learning_state as ls

PI = {2022: 118.023, 2024: 125.428}
DELTA = 125.428 / 118.023
FOAK = 10000.0 * DELTA
REACH = 3030   # breakpoint range of these tests: the default manufacturing reach in modules


def comp_set(case="base"):
    return costs.component_set(ROOT, "ipwr77", case)


def curve_with(**learning):
    return build_cost_curve(ROOT, load_config(overrides={"cost": {"learning": learning}} if learning else None), PI)


def unit(curve, i):
    return float(curve.unit_cost(np.array([i]))[0])


@pytest.mark.parametrize("learning", [
    {}, {"onsite_clock": "module"}, {"onsite_transfer": 0.0}, {"contingency_follows_learning": True},
    {"indirect_learning_rate": 0.03}, {"noak_premium_learning_rate": 0.095}, {"form": "two_bucket"},
    {"form": "system_lr"}, {"form": "system_lr", "system_lr": {"clock": "plant"}}, {"case": "high", "onsite_index_cap": 4},
])
def test_first_plant_average_equals_the_anchor(learning):
    c = curve_with(**learning)
    assert c.foak_usd_per_kw == pytest.approx(FOAK)
    assert plant_average_cost(c, 1) == pytest.approx(FOAK, rel=1e-12)
    assert plant_average_cost(c, 50) < plant_average_cost(c, 2) <= FOAK * (1 + 1e-12)


@pytest.mark.parametrize("case", ["base", "high"])
def test_component_structure(case):
    c, cs = curve_with(case=case), comp_set(case)
    kappa = cs.factory_cost(1) / np.mean([cs.factory_cost(i) for i in range(1, 7)])
    for i in (1, 6, 7, 600):
        j = math.ceil(i / 6)
        assert unit(c, i) == pytest.approx((kappa * cs.factory_cost(i) + cs.onsite_cost(j)) * DELTA, rel=1e-12)


def test_constant_items_inside_a_learning_group_are_never_scaled():
    c, cs = curve_with(case="low"), comp_set("low")
    assert any(x.k >= 1.0 and x.clock == "factory" for x in cs.components)   # the workbook's low tier keeps constant factory items
    assert plant_average_cost(c, 1) == pytest.approx(FOAK, rel=1e-12)
    assert c.asymptote_usd_per_kw == pytest.approx(sum(x.c1 for x in cs.components if x.k >= 1.0) * DELTA, rel=1e-12)
    constant = sum(x.c1 for x in cs.components if x.k >= 1.0)
    premium = curve_with(case="low", noak_premium_learning_rate=0.095)   # their FOAK premium learns away like any constant item's
    deposit = sum(c.c1 for c in cs.components if c.gn == 54)
    assert premium.asymptote_usd_per_kw == pytest.approx(((constant - deposit) / NOAK_SCALE_FACTOR + deposit) * DELTA, rel=1e-12)


def test_no_onsite_transfer_freezes_the_onsite_bucket():
    c, cs = curve_with(onsite_transfer=0.0), comp_set()
    kappa = cs.factory_cost(1) / np.mean([cs.factory_cost(i) for i in range(1, 7)])
    assert unit(c, 600) == pytest.approx((kappa * cs.factory_cost(600) + cs.onsite_cost(1)) * DELTA, rel=1e-12)


def test_tier_multiplier_scales_every_unit():
    low = build_cost_curve(ROOT, load_config(overrides={"cost": {"tier": "low"}}), PI)
    n = np.array([1, 10, 1000])
    assert np.allclose(low.unit_cost(n), 0.75 * curve_with().unit_cost(n))


def test_indirect_learning_on_the_plant_clock():
    cs = comp_set()
    ind = sum(c.c1 for c in cs.components if c.gn in (31, 32, 35, 36) and c.clock == "none" and c.name.endswith(".account"))
    assert unit(curve_with(), 7) - unit(curve_with(indirect_learning_rate=0.03), 7) == pytest.approx(ind * 0.03 * DELTA, rel=1e-9)


def test_asymptotes():
    cs = comp_set()
    constant = sum(c.c1 for c in cs.components if c.k >= 1.0)
    assert curve_with().asymptote_usd_per_kw == pytest.approx(constant * DELTA)
    deposit = sum(c.c1 for c in cs.components if c.gn == 54)
    assert curve_with(noak_premium_learning_rate=0.095).asymptote_usd_per_kw == pytest.approx(((constant - deposit) / NOAK_SCALE_FACTOR + deposit) * DELTA)
    frozen = sum(c.c1 for c in cs.components if c.clock != "factory")
    assert curve_with(onsite_transfer=0.0).asymptote_usd_per_kw == pytest.approx(frozen * DELTA)
    assert curve_with(form="system_lr").asymptote_usd_per_kw == pytest.approx(FOAK * 0.2)
    assert curve_with(form="system_lr", system_lr={"learning_rate": 0.15}).asymptote_usd_per_kw == pytest.approx(FOAK * 0.2)
    flat = curve_with(form="system_lr", system_lr={"learning_rate": 0.0})        # no learning: the cost stays at FOAK
    assert flat.asymptote_usd_per_kw == pytest.approx(FOAK) and plant_average_cost(flat, 1000) == pytest.approx(FOAK)


@pytest.mark.parametrize("clock", ["module", "plant"])
def test_system_form_cost_falls_with_the_learning_rate(clock):
    costs = [plant_average_cost(curve_with(form="system_lr", system_lr={"learning_rate": lr, "clock": clock}), 109)
             for lr in (0.05, 0.1, 0.2, 0.4, 0.6)]
    assert np.all(np.diff(costs) < 0)


def test_learning_cost_function_accuracy_concavity_and_background():
    cfg = load_config()
    c = build_cost_curve(ROOT, cfg, PI)
    N, G = learning_cost_function(c, cfg, max_modules=REACH)
    assert N[-1] == REACH and N[0] == 0 and G[0] == 0 and np.all(np.diff(N) > 0) and np.all(N % 6 == 0)
    assert G[1] == pytest.approx(6 * 77_000.0 * FOAK)                   # the first plant costs exactly the anchor
    grid = np.arange(0, int(N[-1]) + 1, 6)
    exact = cumulative_cost_usd(c, int(grid[-1]), 77.0)[grid]
    assert np.max(np.abs(np.interp(grid, N, G) - exact) / np.maximum(exact, 1.0)) <= 1e-3
    slopes = np.diff(G) / np.diff(N)
    assert np.all(np.diff(slopes) <= 1e-6 * slopes[0])
    cfg_b = load_config(overrides={"cost": {"learning": {"background_multiplier": 1.0}}})
    Nb, Gb = learning_cost_function(build_cost_curve(ROOT, cfg_b, PI), cfg_b, max_modules=REACH)
    assert np.interp(6, Nb, Gb) == pytest.approx(cumulative_cost_usd(c, 12, 77.0)[12] / 2.0)
    Ns, Gs = learning_cost_function(c, cfg, max_modules=60)
    assert Ns[-1] == 60 and len(Ns) == 11 and Gs[-1] == pytest.approx(cumulative_cost_usd(c, 60, 77.0)[60])


@pytest.mark.parametrize("learning", [{}, {"form": "system_lr", "system_lr": {"learning_rate": 0.20}}])
def test_learning_cost_function_bounds_every_plant_increment(learning):
    cfg = load_config(overrides={"cost": {"learning": learning}} if learning else None)
    c = build_cost_curve(ROOT, cfg, PI)
    N, G = learning_cost_function(c, cfg, max_modules=REACH)
    grid = np.arange(0, int(N[-1]) + 1, 6)
    exact = cumulative_cost_usd(c, int(grid[-1]), 77.0)[grid]
    bp = cfg["cost"]["learning"]["breakpoints"]
    pwl = np.interp(grid, N, G)
    assert np.max(np.abs(pwl - exact) / np.maximum(exact, 1.0)) <= float(bp["max_relative_error"])
    assert np.max(np.abs(np.diff(pwl) - np.diff(exact)) / np.diff(exact)) <= float(bp["max_increment_error"])  # priced per cohort
    assert 40 < len(N) < 200                                                       # far coarser than one point per plant


def component_override(rates, **learning):
    cfg = load_config()
    cfg['cost']['learning'].update(learning, component_rates=rates)
    return build_cost_curve(ROOT, cfg, PI)


def test_component_rates_preserve_foak_and_do_not_mutate_cached_components():
    from smr_dc_learning.commercialization.costs import component_set

    cached = component_set(ROOT, 'ipwr77', 'base')
    before = cached.get('22.factory_manufacturing')
    baseline = curve_with()
    changed = component_override({'22.factory_manufacturing': 0.14})
    assert plant_average_cost(changed, 1) == pytest.approx(FOAK, rel=1e-12)
    assert plant_average_cost(baseline, 217) - plant_average_cost(changed, 217) == pytest.approx(238.4254, abs=0.01)
    assert component_set(ROOT, 'ipwr77', 'base').get(before.name) is before
    assert plant_average_cost(curve_with(), 217) == pytest.approx(plant_average_cost(baseline, 217), rel=1e-12)


def test_component_override_is_absolute_after_multipliers_and_uses_high_clock_for_material():
    from smr_dc_learning.commercialization.costs import component_set

    c1 = component_set(ROOT, 'ipwr77', 'base').get('21.site_material').c1 * DELTA
    baseline, changed = curve_with(), component_override({'21.site_material': 0.02})
    assert plant_average_cost(changed, 1) == pytest.approx(FOAK, rel=1e-12)
    assert plant_average_cost(baseline, 217) - plant_average_cost(changed, 217) == pytest.approx(c1 * (1 - 217 ** math.log2(.98)))
    assert changed.asymptote_usd_per_kw == pytest.approx(baseline.asymptote_usd_per_kw - c1)
    a = component_override({'21.site_labor': .08}, onsite_lr_multiplier=0.)
    b = component_override({}, onsite_lr_multiplier=0.)
    labor = component_set(ROOT, 'ipwr77', 'base').get('21.site_labor').c1 * DELTA
    assert plant_average_cost(b, 217) - plant_average_cost(a, 217) == pytest.approx(labor * (1 - 217 ** math.log2(.92)))


@pytest.mark.parametrize('rates', [{'missing': .1}, {'29.account': .03}, {'22.factory_manufacturing': -0.1},
                                  {'22.factory_manufacturing': 1.0}, {'22.factory_manufacturing': float('nan')}])
def test_component_override_rejects_unknown_names_unmapped_clocks_and_invalid_rates(rates):
    with pytest.raises(ValueError, match='component'):
        component_override(rates)


def test_component_rates_are_not_silently_ignored_by_other_forms():
    with pytest.raises(ValueError, match='component'):
        component_override({'22.factory_manufacturing': .14}, form='two_bucket')


@pytest.mark.parametrize('case', ['none', 'low', 'base', 'high'])
def test_decommissioning_trust_deposit_is_constant_with_original_priors_and_costs(case):
    source = ls.build_component_sets(ROOT, ['ipwr77'], case, factory_lr_multiplier=2., onsite_lr_multiplier=3.)['ipwr77']
    corrected = costs.component_set(ROOT, 'ipwr77', case, 2., 3.)
    assert corrected.total_c1() == source.total_c1()
    for c in corrected.components:
        original = source.get(c.name)
        assert (c.c1, c.lr_low, c.lr_base, c.lr_high) == (original.c1, original.lr_low, original.lr_base, original.lr_high)
        if c.gn == 54:
            assert c.k == 1. and c.clock == 'none'
            evidence = corrected.meta['cost_boundary_corrections'][c.name]
            assert 'Backend!S47' in evidence['source']
            assert evidence['original_k'] == original.k and evidence['original_clock'] == original.clock
        else:
            assert c == original
    assert plant_average_cost(curve_with(case=case), 1) == pytest.approx(FOAK, rel=1e-12)


def test_decommissioning_correction_copies_upstream_components_and_metadata(monkeypatch):
    from copy import deepcopy

    source = ls.build_component_sets(ROOT, ['ipwr77'], 'base')['ipwr77']
    before = deepcopy(source)
    monkeypatch.setattr(ls, 'build_component_sets', lambda *args, **kwargs: {'ipwr77': source})
    corrected = costs._component_set.__wrapped__(str(ROOT), 'ipwr77', 'base', 1., 1.)
    assert source == before
    assert corrected is not source and corrected.meta is not source.meta
    assert corrected.get('54.dismantling_labor') is not source.get('54.dismantling_labor')


@pytest.mark.parametrize('name', ['54.dismantling_labor', '54.waste_conditioning', '54.transport_disposal'])
def test_decommissioning_trust_deposit_cannot_be_reactivated_by_an_override(name):
    with pytest.raises(ValueError, match='component'):
        component_override({name: .05})
    assert np.allclose(component_override({name: 0.}).unit_cost([1, 600, 1302]), curve_with().unit_cost([1, 600, 1302]))


def test_decommissioning_trust_deposit_is_excluded_from_premium_learning():
    cs = comp_set()
    deposit = sum(c.c1 for c in cs.components if c.gn == 54)
    other_constants = sum(c.c1 for c in cs.components if c.k == 1. and c.gn != 54)
    premium = curve_with(noak_premium_learning_rate=.095)
    assert premium.asymptote_usd_per_kw == pytest.approx((deposit + other_constants / NOAK_SCALE_FACTOR) * DELTA)
    assert plant_average_cost(premium, 1) == pytest.approx(FOAK, rel=1e-12)


@pytest.mark.parametrize('form', ['two_bucket', 'system_lr'])
def test_decommissioning_correction_does_not_change_alternative_forms(form, monkeypatch):
    corrected = curve_with(form=form)
    source = ls.build_component_sets(ROOT, ['ipwr77'], 'base')['ipwr77']
    monkeypatch.setattr(costs, 'component_set', lambda *args, **kwargs: source)
    original = curve_with(form=form)
    assert np.array_equal(corrected.unit_cost([1, 6, 12, 1302]), original.unit_cost([1, 6, 12, 1302]))
    assert corrected.asymptote_usd_per_kw == original.asymptote_usd_per_kw
