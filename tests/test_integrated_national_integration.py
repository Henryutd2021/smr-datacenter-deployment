from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import demand, edges

ROOT = Path(__file__).resolve().parents[1]


def test_config_inheritance_resolves_relative_paths_without_mutating_base(tmp_path):
    (tmp_path / "base.yaml").write_text("demand:\n  years: [2026, 2070]\n  inventory: {radius_km: 50}\n", encoding="utf-8")
    (tmp_path / "new.yaml").write_text("extends: base.yaml\ndemand:\n  inventory: {radius_km: 100}\n", encoding="utf-8")
    cfg = demand.load_config(tmp_path / "new.yaml")
    assert cfg["demand"]["years"] == [2026, 2070]
    assert cfg["demand"]["inventory"]["radius_km"] == 100
    assert demand.load_config(tmp_path / "base.yaml")["demand"]["inventory"]["radius_km"] == 50


def test_config_inheritance_cycles_are_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        demand.load_config(tmp_path / "a.yaml")


def edge_fixture():
    sites = pd.DataFrame([dict(site_id="s", grid_node_id="sub", x_albers=0., y_albers=0.,
        utility="U", balancing_authority="PJM", iso="PJM", state="VA", dist_tx_ge230kv_m=500.,
        dist_substation_ge230kv_m=800., plant_mw_intertie=1000., substation_max_kv=345.,
        substation_lines=4., evidence_level="A", state_gate_blocked=False, site_type="existing_nuclear")])
    clusters = pd.DataFrame([dict(cluster_id="c", x_albers=5000., y_albers=0., utility="U",
        balancing_authority="PJM", iso="PJM", state="VA", fibre_access_score=.9,
        member_radius_km=30., geographic_evidence="source_point", model_eligible=True)])
    cfg = yaml.safe_load((ROOT / "config/integrated/base.yaml").read_text())
    return sites, clusters, cfg


def test_delivery_distance_covers_members_not_only_centroid(tmp_path):
    sites, clusters, cfg = edge_fixture()
    e = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert e.delivery_tier == "T2"
    assert e.distance_km == pytest.approx(35.)
    assert e.center_distance_km == pytest.approx(5.)


def test_synthetic_locations_do_not_create_private_wires(tmp_path):
    sites, clusters, cfg = edge_fixture()
    clusters["member_radius_km"] = 0.
    clusters["geographic_evidence"] = "regional_proxy"
    e = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert e.delivery_tier != "T1"


def test_missing_electrical_identities_never_match(tmp_path):
    sites, clusters, cfg = edge_fixture()
    sites[["utility", "balancing_authority", "iso"]] = np.nan
    clusters[["utility", "balancing_authority", "iso"]] = np.nan
    e = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert not e.same_utility and not e.same_balancing_authority and not e.same_iso
    assert not e.eligible_main_case


def test_out_of_scope_nodes_do_not_receive_physical_smr_supply(tmp_path):
    sites, clusters, cfg = edge_fixture()
    clusters["model_eligible"] = False
    e = edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].iloc[0]
    assert not e.eligible_main_case


def test_physical_only_build_drops_financial_edges_explicitly(tmp_path):
    sites, clusters, cfg = edge_fixture()
    clusters["model_eligible"] = False
    cfg["edges"]["retained_tiers"] = ["T1", "T2", "T3"]
    assert edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].empty


def test_financial_distance_bound_includes_member_extent(tmp_path):
    sites, clusters, cfg = edge_fixture()
    clusters["x_albers"] = 1_490_000.
    assert edges.build_delivery_edges(sites, clusters, cfg, None, ROOT, tmp_path)["edges"].empty


def test_multiple_config_overlays_and_disabled_experiment_cells(tmp_path):
    from smr_dc_learning.integrated.experiments import load_experiments
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    assert cfg["model"]["supply_paths"]["enabled"]
    assert cfg["demand"]["inventory"]["source"] == "national"
    experiments = load_experiments(ROOT / "config/integrated/experiments_national.yaml")
    assert "T4_included" not in experiments["experiments"]["E_delivery_tiers"]["cells"]
    assert "K_existing_contract_bounds" in experiments["experiments"]


def test_saved_50km_inventory_cannot_be_relabelled_100km_without_rebuild():
    from smr_dc_learning.integrated.input_provenance import stage_contract
    built = {"demand": {"inventory": {"source": "national", "radius_km": 50}}}
    changed = {"demand": {"inventory": {"source": "national", "radius_km": 100}}}
    assert stage_contract("demand", changed) != stage_contract("demand", built)
    runtime = {"demand": dict(built["demand"], macro={"scenario": "high"}, years=[2026, 2060])}
    assert stage_contract("demand", runtime) == stage_contract("demand", built)
