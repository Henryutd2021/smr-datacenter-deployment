"""Disaggregation must respect source-specific reach and shared demand capacity."""

import pandas as pd
import pytest

from smr_dc_learning.integrated.group_validation import (
    disaggregate_fixed_deliveries,
    synthetic_price_comparison,
)


def source_data():
    demand = pd.DataFrame(
        [
            dict(
                source_cluster_id="east",
                year=2050,
                demand_pipeline_expected_mw=20.0,
                demand_existing_mw=500.0,
                existing_unlocked_mw=0.0,
            ),
            dict(
                source_cluster_id="west",
                year=2050,
                demand_pipeline_expected_mw=80.0,
                demand_existing_mw=500.0,
                existing_unlocked_mw=0.0,
            ),
        ]
    )
    mapping = pd.DataFrame(dict(source_cluster_id=["east", "west"], cluster_id=["group", "group"]))
    return demand, mapping


def test_eastern_only_edge_cannot_serve_western_or_locked_existing_load():
    demand, mapping = source_data()
    deliveries = pd.DataFrame([dict(edge_id="e", cluster_id="group", year=2050, delivery_mw=75.0)])
    support = pd.DataFrame(dict(edge_id=["e"], source_cluster_id=["east"]))
    result = disaggregate_fixed_deliveries(deliveries, demand, mapping, support)
    assert not result["feasible"]
    assert result["shortfall_mw"] == pytest.approx(55.0)
    assert result["allocations"].allocation_mw.sum() == pytest.approx(20.0)


def test_two_edges_cannot_double_count_a_members_available_demand():
    demand, mapping = source_data()
    deliveries = pd.DataFrame(
        [dict(edge_id=edge, cluster_id="group", year=2050, delivery_mw=15.0) for edge in ["a", "b"]]
    )
    support = pd.DataFrame(dict(edge_id=["a", "b"], source_cluster_id=["east", "east"]))
    result = disaggregate_fixed_deliveries(deliveries, demand, mapping, support)
    assert not result["feasible"]
    assert result["shortfall_mw"] == pytest.approx(10.0)
    assert result["allocations"].allocation_mw.sum() == pytest.approx(20.0)


def test_member_complete_support_can_disaggregate_fixed_group_supply():
    demand, mapping = source_data()
    deliveries = pd.DataFrame([dict(edge_id="e", cluster_id="group", year=2050, delivery_mw=75.0)])
    support = pd.DataFrame(dict(edge_id=["e", "e"], source_cluster_id=["east", "west"]))
    result = disaggregate_fixed_deliveries(deliveries, demand, mapping, support)
    assert result["feasible"] and result["status"] == "optimal"
    assert result["backend"] == "gurobi"
    assert result["shortfall_mw"] == pytest.approx(0.0)
    assert result["allocations"].allocation_mw.sum() == pytest.approx(75.0)
    assert result["max_source_overload_mw"] <= 1e-8


def test_explicit_unlocked_stock_is_available_but_unannounced_load_is_not():
    demand, mapping = source_data()
    demand.loc[demand.source_cluster_id.eq("east"), "existing_unlocked_mw"] = 10.0
    demand["demand_unannounced_mw"] = 1000.0
    deliveries = pd.DataFrame([dict(edge_id="e", cluster_id="group", year=2050, delivery_mw=40.0)])
    support = pd.DataFrame(dict(edge_id=["e"], source_cluster_id=["east"]))
    result = disaggregate_fixed_deliveries(deliveries, demand, mapping, support)
    assert result["shortfall_mw"] == pytest.approx(10.0)


def test_support_cannot_reach_a_different_subload():
    demand, mapping = source_data()
    mapping.loc[mapping.source_cluster_id.eq("west"), "cluster_id"] = "other"
    deliveries = pd.DataFrame([dict(edge_id="e", cluster_id="group", year=2050, delivery_mw=75.0)])
    support = pd.DataFrame(dict(edge_id=["e", "e"], source_cluster_id=["east", "west"]))
    result = disaggregate_fixed_deliveries(deliveries, demand, mapping, support)
    assert result["shortfall_mw"] == pytest.approx(55.0)


def test_duplicate_source_mapping_is_rejected():
    demand, mapping = source_data()
    with pytest.raises(ValueError, match="unique"):
        disaggregate_fixed_deliveries(
            pd.DataFrame(), demand, pd.concat([mapping, mapping]), pd.DataFrame()
        )


def test_price_subloads_preserve_assignment_economics_where_average_price_does_not():
    result = synthetic_price_comparison()
    assert result["detail_grid_cost_usd_per_hour"] == pytest.approx(3200.0)
    assert result["subload_grid_cost_usd_per_hour"] == pytest.approx(3200.0)
    assert result["weighted_price_grid_cost_usd_per_hour"] == pytest.approx(4160.0)
    assert result["scope"] == "synthetic_fixed_supply_static_assignment"
