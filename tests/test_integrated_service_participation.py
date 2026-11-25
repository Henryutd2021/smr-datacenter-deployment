"""Buyer utility compares matching service years when outside supply is already clean."""

from dataclasses import replace

import pandas as pd
import pytest

from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated.batch_window import BatchWindow
from tests.test_integrated_model import ROOT
from tests.test_integrated_supply_paths import setup, technology


@pytest.fixture(scope="module")
def sets():
    return ls.build_component_sets(ROOT, ["ipwr77"], "none")


def project_window(sets, *, clean, utility, price):
    tech = technology(
        existing_capacity_mw=200., max_new_capacity_mw=0., clean_firm=clean,
        capex_usd_per_kw=0., fixed_om_usd_per_kw_yr=0., early_exit_cost_usd_per_kw=0.,
    )
    coord = setup(sets, price=price, new=True, bridge=True, techs={"grid": tech},
                  wtp={"cfe_premium_usd_per_mwh_by_tier": {"default": utility}, "speed_premium_usd_per_mwh": 0.})
    p = coord.data.params
    p.designs["ipwr77"] = replace(
        p.designs["ipwr77"], fom_usd_per_kwe_yr=0., vom_usd_per_mwh=0., fuel_usd_per_mwh=0.,
    )
    coord.data.edge_attr = {k: replace(v, adder_usd_per_mwh=0.) for k, v in coord.data.edge_attr.items()}
    factory, onsite = {"ipwr77": 0.}, {"s_good": {"ipwr77": 0.}}
    projects = coord._projects(2030, factory, onsite, window_years=1, demand_basis="window")
    return BatchWindow(coord, 2030, projects, factory, onsite, 1)


def lifecycle_cap(window):
    baseline = BatchWindow(window.co, 2030, pd.DataFrame(), {}, {}, 1, no_new_orders=True).solve()
    window.allocation.add_bridge_buyer_limits(baseline)
    return next(iter(window.allocation.rows.values()))["lifecycle_cap"]


def test_free_smr_can_replace_free_clean_grid_without_losing_pre_cod_or_post_retirement_utility(sets):
    window = project_window(sets, clean=True, utility=15., price=0.)
    key = next(iter(window.batches))
    window.N.fix(key, 1)
    window.solve()
    # Both supplies provide the same clean service. Retained grid before COD
    # and after SMR retirement contributes equally on both sides of the comparison.
    assert next(iter(window.allocation.rows.values()))["lifecycle_cap"] == pytest.approx(0., abs=1e-9)
    assert window.value(window.N[key]) == 1
    assert sum(window.value(window.H[(*key, e)]) for e in window.batches[key].edges) > 0.


def test_clean_grid_replacement_has_no_incremental_clean_utility_in_buyer_cap(sets):
    no_utility = lifecycle_cap(project_window(sets, clean=True, utility=0., price=100.))
    valued_clean = lifecycle_cap(project_window(sets, clean=True, utility=15., price=100.))
    assert valued_clean == pytest.approx(no_utility)


def test_dirty_grid_replacement_adds_clean_utility_once_to_buyer_cap(sets):
    no_utility = lifecycle_cap(project_window(sets, clean=False, utility=0., price=100.))
    valued_clean = lifecycle_cap(project_window(sets, clean=False, utility=15., price=100.))
    # The ten-year SMR life is entirely inside the PPA tenor, so the complete
    # incremental service allowance is exactly 15 USD per contracted MWh.
    assert valued_clean - no_utility == pytest.approx(15.)
