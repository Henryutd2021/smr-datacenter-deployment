"""Exact bridge reformulations keep tiny-window solutions and recorded exits unchanged."""

from collections import defaultdict

import pandas as pd
import pytest

from smr_dc_learning.integrated import learning_state
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT
from tests.test_integrated_supply_paths import setup, technology


@pytest.fixture(scope="module")
def sets():
    return learning_state.build_component_sets(ROOT, ["ipwr77"], "none")


def _window(sets, flags, *, techs=None):
    coord = setup(sets, bridge=True, engine="matrix", techs=techs or {
        "grid": technology(existing_capacity_mw=50., existing_remaining_lifetime_years=1) },
        reformulations={"retire_elimination": False, "aggregate_dispatch": False,
                        "drop_redundant_rows": False, **flags})
    return BatchWindow(coord, coord.data.params.start_year, pd.DataFrame(), {}, {}, 3,
                       no_new_orders=True)


def _exit_totals(window):
    window.bridge.record(window.years)
    totals = defaultdict(float)
    for row in window.co.records.bridge_exits:
        totals[row["cluster_id"], row["year"], row["kind"]] += row["mw"]
    return dict(totals)


def test_retire_elimination_preserves_optimum_and_recorded_exits(sets):
    plain = _window(sets, {}).solve()
    reduced = _window(sets, {"retire_elimination": True}).solve()
    assert reduced.m.nvariables() < plain.m.nvariables()
    assert reduced.co.records.solves[-1]["objective_usd"] == pytest.approx(
        plain.co.records.solves[-1]["objective_usd"], rel=1e-9)
    before, after = _exit_totals(plain), _exit_totals(reduced)
    assert before and before.keys() == after.keys()
    for key in before:
        assert after[key] == pytest.approx(before[key], abs=1e-6)


def test_redundant_row_flag_preserves_optimum_with_one_cluster(sets):
    plain = _window(sets, {}).solve()
    reduced = _window(sets, {"drop_redundant_rows": True}).solve()
    assert reduced.m.nconstraints() < plain.m.nconstraints()
    assert reduced.co.records.solves[-1]["objective_usd"] == pytest.approx(
        plain.co.records.solves[-1]["objective_usd"], rel=1e-9)


def test_aggregate_dispatch_preserves_optimum_and_technology_year_totals(sets):
    plain = _window(sets, {}).solve()
    reduced = _window(sets, {"aggregate_dispatch": True}).solve()
    assert reduced.m.nvariables() < plain.m.nvariables()
    assert reduced.co.records.solves[-1]["objective_usd"] == pytest.approx(
        plain.co.records.solves[-1]["objective_usd"], rel=1e-9)
    totals = []
    for window in (plain, reduced):
        window.bridge.record(window.years)
        by_group = defaultdict(float)
        for row in window.co.records.bridge_dispatch:
            by_group[row["cluster_id"], row["technology"], row["year"]] += row["mw"]
        totals.append(dict(by_group))
    assert totals[0] and totals[0].keys() == totals[1].keys()
    for key in totals[0]:
        assert totals[1][key] == pytest.approx(totals[0][key], abs=1e-6)


def test_aggregate_dispatch_respects_heterogeneous_vintage_capacities(sets):
    techs = {"grid": technology(firm_capacity_fraction=0.85, fixed_om_usd_per_kw_yr=1.)}

    def window(aggregate):
        coord = setup(sets, bridge=True, engine="matrix", techs=techs,
                      reformulations={"aggregate_dispatch": aggregate})
        coord.records.bridge_investments.append(dict(
            asset_id="older_grid", cluster_id="c1", technology="grid", kind="grid",
            year_started=2028, year_available=2028, retire_year=2034, mw=40., sunk=False,
            capital_cost_usd=4000., capex_usd_per_kw=100., lease_usd_per_kw_yr=2.,
            fixed_om_usd_per_kw_yr=8., early_exit_cost_usd_per_kw=30.,
            retirement_cost_usd_per_kw=3., residual_value_fraction=0.1,
            firm_capacity_fraction=0.4))
        return BatchWindow(coord, coord.data.params.start_year, pd.DataFrame(), {}, {}, 3,
                           no_new_orders=True).solve()

    plain, reduced = window(False), window(True)
    assert reduced.co.records.solves[-1]["objective_usd"] == pytest.approx(
        plain.co.records.solves[-1]["objective_usd"], rel=1e-9)
    totals = []
    for item in (plain, reduced):
        item.bridge.record(item.years)
        by_group = defaultdict(float)
        for row in item.co.records.bridge_dispatch:
            by_group[row["cluster_id"], row["technology"], row["year"]] += row["mw"]
            assert row["mw"] <= row["firm_capacity_mw"] + 1e-6
        totals.append(dict(by_group))
    assert totals[0].keys() == totals[1].keys()
    for key in totals[0]:
        assert totals[1][key] == pytest.approx(totals[0][key], abs=1e-6)


def test_reference_fixture_disables_reformulations_explicitly(sets):
    plain = _window(sets, {})
    omitted = _window(sets, {"retire_elimination": False, "drop_redundant_rows": False})
    assert plain.m.nvariables() == omitted.m.nvariables()
    assert plain.m.nconstraints() == omitted.m.nconstraints()
