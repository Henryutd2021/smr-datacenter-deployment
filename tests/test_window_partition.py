"""Exact graph and capacity certificates, using the real supply-limit semantics."""
from types import SimpleNamespace

import pandas as pd
import pytest

from smr_dc_learning.integrated.supply_paths import SupplyInputs
from smr_dc_learning.integrated.window_partition import budget_certificate, partition_subloads


def data_for(clusters=("a", "b", "c"), *, nodes=None, edges=("a",)):
    cfg = {
        "technologies": {"grid": {"kind": "grid", "max_new_capacity_mw": 10}},
        "new_capacity_mw_by_cluster_by_kind": {"grid": {c: 2 for c in clusters}},
        "national_new_capacity_mw_by_kind": {"grid": 10},
    }
    params = SimpleNamespace(supply_paths_enabled=True, start_year=2030,
                             decision_years=2, horizon=range(2030, 2034), migration={},
                             supply_assessment_last_year=lambda year: 2035)
    supply = SupplyInputs.__new__(SupplyInputs)
    supply.cfg, supply.technologies = cfg, cfg["technologies"]
    supply.attrs = {c: {"receiving_node_id": (nodes or {}).get(c, c), "iso": "X"} for c in clusters}
    return SimpleNamespace(params=params, supply=supply, clusters=list(clusters),
                           edges=pd.DataFrame({"cluster_id": list(edges)}), attrs=supply.attrs,
                           Dflex={(c, y): 0 for c in clusters for y in range(2030, 2036)},
                           receiving_capacity=lambda c, y: 0)


def test_smaller_selected_budget_is_redundant_and_shared_nodes_stay_together():
    data = data_for(nodes={"b": "shared", "c": "shared"})
    result = partition_subloads(data)
    assert result.budget_redundant
    assert result.coupled == ["a"]
    assert result.separable_groups == [["b", "c"]]


def test_migration_closure_reaches_shared_node_neighbor_and_smr():
    data = data_for(("a", "b", "c", "d"), nodes={"b": "shared", "c": "shared"})
    # Migration appears only in the assessment tail, beyond params.horizon.
    data.Dflex["a", 2035] = 1
    data.receiving_capacity = lambda c, y: int(c == "b" and y == 2035)
    result = partition_subloads(data)
    assert result.coupled == ["a", "b", "c"]
    assert result.separable_groups == [["d"]]


def test_migration_component_without_smr_is_one_independent_block():
    data = data_for()
    data.Dflex["b", 2034] = 1
    data.receiving_capacity = lambda c, y: int(c == "c")
    result = partition_subloads(data)
    assert result.coupled == ["a"]
    assert result.separable_groups == [["b", "c"]]


@pytest.mark.parametrize("rule", ["same_iso", "same_region"])
def test_migration_unknown_or_different_regions_do_not_join(rule):
    data = data_for()
    data.params.migration = {"allowed_pairs": rule}
    col = "iso" if rule == "same_iso" else "region"
    data.attrs["a"][col], data.attrs["b"][col], data.attrs["c"][col] = "unknown", "B", "C"
    data.Dflex["a", 2030] = 1
    data.Dflex["b", 2030] = 1
    data.receiving_capacity = lambda c, y: 1
    assert partition_subloads(data).separable_groups == [["b"], ["c"]]


@pytest.mark.parametrize("bad_limit", [5, {2030: 10, 2035: 5}, float("inf"), float("nan")])
def test_unproved_annual_budget_falls_back_including_tail(bad_limit):
    data = data_for()
    data.supply.cfg["national_new_capacity_mw_by_kind"]["grid"] = bad_limit
    result = partition_subloads(data)
    assert not result.budget_redundant
    assert result.separable_groups == []
    assert result.coupled == data.clusters


def test_local_fallback_technology_limits_are_certified_as_enforced():
    data = data_for()
    del data.supply.cfg["new_capacity_mw_by_cluster_by_kind"]
    assert not partition_subloads(data).budget_redundant
    data.supply.technologies["grid"]["max_new_capacity_mw"] = 2
    assert partition_subloads(data).budget_redundant


def test_numerical_roundoff_is_not_a_capacity_relaxation():
    data = data_for()
    data.supply.cfg["national_new_capacity_mw_by_kind"]["grid"] = 6 - 1e-7
    assert not partition_subloads(data).budget_redundant


def test_national_active_cap_needs_a_separate_proof():
    data = data_for()
    data.supply.cfg["national_active_new_capacity_mw_by_kind"] = {"grid": 10}
    result = partition_subloads(data)
    assert not result.budget_redundant
    assert "active" in result.reason
    data.supply.cfg["active_new_capacity_mw_by_cluster_by_kind"] = {"grid": {c: 3 for c in data.clusters}}
    assert partition_subloads(data).budget_redundant


def test_cumulative_local_build_caps_can_prove_active_redundancy():
    data = data_for()
    data.supply.cfg["national_active_new_capacity_mw_by_kind"] = {"grid": 36}
    assert partition_subloads(data).budget_redundant
    data.supply.cfg["national_active_new_capacity_mw_by_kind"]["grid"] = {2030: 36, 2035: 35}
    assert not partition_subloads(data).budget_redundant


def test_disabled_supply_and_incomplete_horizon_fall_back():
    data = data_for()
    data.params.supply_paths_enabled = False
    assert partition_subloads(data).separable_groups == []
    data.params.supply_paths_enabled = True
    del data.Dflex["b", 2035]
    result = partition_subloads(data)
    assert result.separable_groups == []
    assert "horizon" in result.reason


def test_certificate_records_annual_build_and_active_slack_and_excludes_sunk():
    rows = [dict(asset_id="new", kind="grid", year_started=2030, year_available=2031,
                 retire_year=2034, mw=8, sunk=False),
            dict(asset_id="old", kind="grid", year_started=2030, year_available=2030,
                 retire_year=2040, mw=100, sunk=True)]
    records = SimpleNamespace(bridge_investments=rows,
                              bridge_exits=[dict(asset_id="new", year=2032, mw=3)])
    cfg = {"national_new_capacity_mw_by_kind": {"grid": {2030: 7, 2031: 10}},
           "national_active_new_capacity_mw_by_kind": {"grid": 9}}
    frame = budget_certificate(records, cfg, range(2030, 2035)).set_index(["constraint", "kind", "year"]).sort_index()
    assert frame.loc[("annual_new", "grid", 2030), "slack_mw"] == -1
    assert frame.loc[("annual_new", "grid", 2031), "used_mw"] == 0
    assert list(frame.xs(("active_new", "grid"))["used_mw"]) == [0, 8, 5, 5, 0]
