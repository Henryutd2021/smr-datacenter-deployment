"""Explicit mixed national quotas preserve both legacy endpoints and total budgets."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import ROOT, runner, supply_paths as sp
from smr_dc_learning.integrated.demand import load_config
from tests.test_integrated_model import tiny_cfg, tiny_tables
from tests.test_integrated_supply_paths import cohort, technology

LEVEL = "national_2050_demand_shares"
GROWTH = "national_demand_growth_shares"
BLEND = "national_level_growth_blend"


def panel():
    return pd.DataFrame([
        dict(cluster_id=c, year=y, demand_expected_mw=value)
        for c, start, end in [("stock", 1000., 1000.), ("growth", 100., 600.), ("declining", 300., 200.)]
        for y, value in [(2030, start), (2050, end)]
    ])


def weights(demand, method, **kwargs):
    return sp.budget_allocation_weights(demand, method, start_year=2030, reference_year=2050, **kwargs)


@pytest.mark.parametrize("method", [LEVEL, GROWTH])
@pytest.mark.parametrize("zero_growth", [False, True])
def test_old_methods_remain_numerically_and_byte_identical(method, zero_growth):
    demand = panel()
    if zero_growth:
        demand.loc[demand.year.eq(2030), "demand_expected_mw"] *= 10.
    # Frozen pre-change arithmetic, including the index/name/dtype and CSV formatting.
    level = demand[demand.year.eq(2050)].set_index("cluster_id").demand_expected_mw.astype(float)
    old = level
    if method == GROWTH:
        start = demand[demand.year.eq(2030)].set_index("cluster_id").demand_expected_mw.astype(float)
        old = (level - start.reindex(level.index).fillna(0.)).clip(lower=0.)
        if old.sum() <= 0:
            old = level
    old = old / float(old.sum())
    actual = weights(demand, method)
    pd.testing.assert_series_equal(actual, old, check_exact=True)
    assert actual.to_csv().encode() == old.to_csv().encode()


@pytest.mark.parametrize("alpha,method", [(0., GROWTH), (1., LEVEL)])
def test_blend_endpoints_are_exactly_the_legacy_methods(alpha, method):
    pd.testing.assert_series_equal(weights(panel(), BLEND, level_weight=alpha),
                                   weights(panel(), method), check_exact=True)


def test_blend_normalizes_each_basis_before_combining():
    result = weights(panel(), BLEND, level_weight=.5)
    # Mixing raw MW first would give stock 1000/2300, which is a different rule.
    assert result.to_dict() == pytest.approx({"stock": .5*1000/1800, "growth": .5*600/1800+.5,
                                            "declining": .5*200/1800})
    assert result.sum() == pytest.approx(1.)


@pytest.mark.parametrize("alpha", [0., .37, 1.])
def test_no_positive_growth_falls_back_to_exact_level_shares(alpha):
    demand = panel()
    demand.loc[demand.year.eq(2030), "demand_expected_mw"] *= 10.
    pd.testing.assert_series_equal(weights(demand, BLEND, level_weight=alpha),
                                   weights(demand, LEVEL), check_exact=True)


@pytest.mark.parametrize("alpha", [None, -0.01, 1.01, np.nan, np.inf, -np.inf, True, False, "0.5"])
def test_blend_requires_an_explicit_finite_numeric_unit_interval_weight(alpha):
    with pytest.raises(ValueError, match="level_weight"):
        weights(panel(), BLEND, level_weight=alpha)


@pytest.mark.parametrize("method", [LEVEL, GROWTH])
def test_weight_on_nonblend_method_is_not_silently_ignored(method):
    with pytest.raises(ValueError, match="level_weight"):
        weights(panel(), method, level_weight=.5)


def small_run_config_and_tables():
    tables = tiny_tables(demand_mw=200.)
    original = tables["demand"]
    frames = []
    for cid, start, end in [("c1", 1000., 1000.), ("c2", 100., 600.), ("c3", 300., 200.)]:
        frame = original.copy().assign(cluster_id=cid)
        values = np.interp(frame.year, [2030, 2049], [start, end])
        for column in ("demand_existing_mw", "demand_expected_mw", "demand_nominal_mw"):
            frame[column] = values
        frame["existing_load_base_mw"] = start
        frames.append(frame)
    tables["demand"] = pd.concat(frames, ignore_index=True)
    tables["supply_cohorts"] = pd.DataFrame([cohort(cluster_id=c, load_mw=load)
                                            for c,load in [("c1",1000.),("c2",100.),("c3",300.)]])
    cfg = tiny_cfg(decision_years=2, existing_load_turnover={"case":"cohort"},
                   supply_paths={"enabled":True, "price_path_extrapolation":"hold_last",
                       "capacity_allocation":BLEND, "capacity_allocation_level_weight":.5,
                       "national_new_capacity_mw_by_kind":{"grid":{2030:20000.,2031:21000.}, "onsite":10000.},
                       "new_capacity_mw_by_cluster_by_kind":{"grid":{},"onsite":{}},
                       "technologies":{"grid":technology(), "grid_cfe_247":technology(clean_firm=True),
                                       "onsite":technology(kind="onsite")}})
    return cfg, tables


def test_runner_conserves_each_national_year_and_does_not_redistribute_after_subset():
    cfg, tables = small_run_config_and_tables()
    before = deepcopy(cfg)
    full, _ = runner.build_run(cfg, tables, policy_id="P0_48e")
    subset, _ = runner.build_run(cfg, tables, policy_id="P0_48e", clusters=["c2"])
    top, _ = runner.build_run(cfg, tables, policy_id="P0_48e", max_clusters=1)
    assert cfg == before
    assert subset.clusters == ["c2"] and top.clusters == ["c1"]
    for kind, schedule in cfg["model"]["supply_paths"]["national_new_capacity_mw_by_kind"].items():
        for year in [2030,2031]:
            total = schedule[year] if isinstance(schedule,dict) else schedule
            assert sum(full.supply.new_kind_limit(c,kind,year) for c in full.clusters) == pytest.approx(total)
            for selected in (subset,top):
                cid = selected.clusters[0]
                assert selected.supply.new_kind_limit(cid,kind,year) == full.supply.new_kind_limit(cid,kind,year)
                assert selected.supply.new_kind_limit(cid,kind,year) < total
            for name,values in full.supply.technologies.items():
                if values["kind"] == kind:
                    assert full.supply.annual_limit(full.supply.setting("c2",name,"max_new_capacity_mw"),year) == full.supply.new_kind_limit("c2",kind,year)


def test_default_remains_level_and_explicit_scenario_only_changes_allocation():
    from smr_dc_learning.integrated.input_provenance import stage_contract

    default = load_config(ROOT/"config/integrated/national_demand.yaml")
    explicit = load_config(ROOT/"config/integrated/supply_allocation_blend.yaml")
    assert default["model"]["supply_paths"]["capacity_allocation"] == LEVEL
    expected = deepcopy(default)
    expected["model"]["supply_paths"].update(capacity_allocation=BLEND,capacity_allocation_level_weight=.5)
    assert explicit == expected
    for stage in ("demand", "sites", "edges", "priors"):
        assert stage_contract(stage,explicit) == stage_contract(stage,default)
