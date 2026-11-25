"""Fail-closed delivery identity checks and separation of BA versus ISO eligibility."""

import numpy as np
import pandas as pd
import pytest
from test_integrated_national_integration import ROOT, edge_fixture

from smr_dc_learning.integrated import edges


@pytest.mark.parametrize("missing", [
    None, pd.NA, np.nan, "", "  ", " N/A ", "na", "NULL", "<NA>", "<null>",
    "NaN", "None", "NaT", "unknown", "not available", "not applicable", "not provided",
    "missing", "undefined", "unspecified", "nil", "(null)", "-", "--", "#N/A", "#NA",
    "#N/A N/A", "1.#IND", "-1.#IND", "1.#QNAN", "-1.#QNAN", "-NaN",
])
def test_missing_electrical_tokens_cannot_create_physical_grid_edges(tmp_path, missing):
    sites, clusters, cfg = edge_fixture()
    sites[["utility", "balancing_authority", "iso"]] = missing
    clusters[["utility", "balancing_authority", "iso"]] = missing
    edge = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert not edge.same_utility
    assert not edge.same_balancing_authority
    assert not edge.same_iso
    assert edge.delivery_tier == "T4"
    assert not edge.eligible_main_case


@pytest.mark.parametrize("distance_km,want_tier", [(35, "T2"), (150, "T4")])
def test_same_ba_noniso_only_qualifies_within_t2_radius(tmp_path, distance_km, want_tier):
    sites, clusters, cfg = edge_fixture()
    sites["iso"] = clusters["iso"] = "NONISO_SE"
    sites["balancing_authority"] = "TVA"
    clusters["balancing_authority"] = " tva "
    sites["utility"] = "UTILITY A"
    clusters["utility"] = "UTILITY B"
    clusters["member_radius_km"] = 0.
    clusters["x_albers"] = distance_km * 1000.
    edge = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert edge.same_balancing_authority
    assert not edge.same_iso
    assert edge.delivery_tier == want_tier
    assert bool(edge.eligible_main_case) == (want_tier == "T2")


def test_same_organised_iso_remains_t3_even_with_different_ba(tmp_path):
    sites, clusters, cfg = edge_fixture()
    sites["balancing_authority"] = "BA A"
    clusters["balancing_authority"] = "BA B"
    clusters["iso"] = " pjm "
    clusters["member_radius_km"] = 0.
    clusters["x_albers"] = 150_000.
    edge = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert edge.same_iso and not edge.same_balancing_authority
    assert edge.delivery_tier == "T3" and edge.eligible_main_case


@pytest.mark.parametrize("table,column", [
    ("sites", "site_id"), ("clusters", "cluster_id"),
    ("sites", "grid_node_id"), ("clusters", "receiving_node_id"),
    ("clusters", "grid_node_id"), ("sites", "receiving_node_id"),
])
@pytest.mark.parametrize("missing", [None, pd.NA, np.nan, "  ", "NULL", "<NA>", "N/A", 123])
def test_invalid_endpoint_ids_fail_before_output_even_outside_radius(tmp_path, table, column, missing):
    sites, clusters, cfg = edge_fixture()
    frame = sites if table == "sites" else clusters
    frame[column] = missing
    clusters["x_albers"] = 2_000_000.
    out = tmp_path / "not-written"
    with pytest.raises(ValueError, match=column):
        edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, out)
    assert not out.exists()


@pytest.mark.parametrize("table,column", [("sites", "site_id"), ("clusters", "cluster_id")])
def test_endpoint_primary_ids_are_required_and_unique(tmp_path, table, column):
    sites, clusters, cfg = edge_fixture()
    frame = sites if table == "sites" else clusters
    for invalid in (frame.drop(columns=[column]), pd.concat([frame, frame], ignore_index=True)):
        left, right = (invalid, clusters) if table == "sites" else (sites, invalid)
        with pytest.raises(ValueError, match=column):
            edges.build_delivery_edges(left, right, cfg, None, ROOT, tmp_path)


def test_shared_grid_nodes_are_valid_and_optional_node_fallback_is_preserved(tmp_path):
    sites, clusters, cfg = edge_fixture()
    sites = pd.concat([sites, sites.assign(site_id="second")], ignore_index=True)
    result = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path / "shared")["edges"]
    assert len(result) == 2
    assert result.site_node_id.eq("sub").all()
    assert result.cluster_node_id.eq("cluster-c").all()
    without_nodes = sites.drop(columns=["grid_node_id"])
    result = edges.build_delivery_edges(without_nodes, clusters, cfg, None, ROOT, tmp_path / "fallback")["edges"]
    assert result.site_node_id.tolist() == result.site_id.tolist()
