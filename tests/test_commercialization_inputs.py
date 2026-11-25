import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.inputs import (
    T1_EDGE_COLUMNS,
    check_anchor,
    load_inputs,
    region_key,
)

DATA = ROOT / "data/processed/integrated_grouped_2026-09-25d"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="frozen inputs not present")


@pytest.mark.parametrize("iso,ba,expected", [
    ("PJM", "PJM", "PJM"), ("ERCOT", None, "ERCOT"), ("NONISO_SE", "SOCO", "NONISO_SE:SOCO"),
    ("NONISO_W", None, "NONISO_W:UNKNOWN"), ("NONISO_W", "None", "NONISO_W:UNKNOWN"),
    ("NONISO_W", "NOT AVAILABLE", "NONISO_W:UNKNOWN"), ("NONISO_W", float("nan"), "NONISO_W:UNKNOWN"),
])
def test_region_key(iso, ba, expected):
    assert region_key(iso, ba) == expected


def test_check_anchor_needs_price_paths_an_iso_for_load_and_cluster_constant_gates():
    gates = dict(model_eligible=True, evidence_class_allowed=True, is_smr_candidate=False, candidate_tier="t")
    load = dict(demand_existing_mw=0.0, demand_pipeline_expected_mw=5.0, demand_unannounced_mw=0.0)
    anchor = pd.DataFrame([dict(cluster_id=c, year=y, iso="PJM", **gates, **load) for c in ("a", "b") for y in (2030, 2031)])
    paths = pd.DataFrame(dict(cluster_id=["a", "b"], year=2030, price_usd_per_mwh=50.0))
    check_anchor(anchor, paths)
    with pytest.raises(ValueError, match="price path"):
        check_anchor(anchor, paths.iloc[:1])
    anchor.loc[anchor.cluster_id == "b", "iso"] = None
    with pytest.raises(ValueError, match="no ISO"):
        check_anchor(anchor, paths)
    anchor.loc[anchor.cluster_id == "b", "demand_pipeline_expected_mw"] = 0.0      # no load: a missing ISO places nothing
    check_anchor(anchor, paths)
    anchor.loc[3, "model_eligible"] = False
    with pytest.raises(ValueError, match="constant"):
        check_anchor(anchor, paths)


@needs_data
def test_load_inputs_reads_frozen_tables():
    cfg = load_config()
    inp = load_inputs(ROOT, cfg)
    assert len(inp.anchor_demand) == 53280
    assert set(inp.price_paths.columns) >= {"cluster_id", "year", "price_usd_per_mwh"}
    assert inp.price_paths.year.min() == 2026 and inp.price_paths.year.max() == 2070
    assert "region" in inp.sites.columns and "region" in inp.anchor_demand.columns
    assert inp.price_index[2024] == pytest.approx(125.428)
    # colo-eligible clusters: every cluster with a usable T1 edge (<= 15 km) to a usable site
    assert len(inp.t1_clusters) == 219
    assert all(len(h) == 64 for h in inp.hashes.values())
    assert set(inp.lead_times.delivery_tier) == {"T1", "T2", "T3"}
    us = inp.usable_sites
    assert 8200 <= len(us) <= 8249 and "region" in us.columns
    assert (us.site_type != "siting_patch").sum() == 35 and us.earliest_order_year.min() == 2030
    # usable T1 edges (<= 15 km) of usable sites, with the cluster they reach: 1,289 edges, 759 sites, 219 clusters
    e = inp.t1_edges
    assert list(e.columns) == T1_EDGE_COLUMNS and len(e) == 1289 and e.site_id.nunique() == 759 and e.cluster_id.nunique() == 219
    assert set(e.site_id) <= set(us.site_id) and e.distance_km.max() < 15.0 and e.interconnection_lead_years.notna().all()
    assert not e.duplicated(["site_id", "cluster_id"]).any()
    assert set(e.cluster_id) == set(inp.t1_clusters)                             # the colo-eligible set is defined by these edges


def test_stale_input_provenance_is_rejected_before_loading_parquet(monkeypatch, tmp_path):
    from smr_dc_learning.integrated import demand, input_provenance
    cfg = load_config(overrides={"inputs": {"processed_dir": "."}})
    for name in ("anchor_demand", "outside_price_paths", "smr_candidate_sites", "delivery_edges"):
        (tmp_path / f"{name}.parquet").touch()
    (tmp_path / "build_meta.json").write_text("{}")      # a build with stage records is checked against its upstream sources
    monkeypatch.setattr(demand, "load_config", lambda p: {})

    def stale(*args, **kwargs):
        raise ValueError("stale frozen input")

    monkeypatch.setattr(input_provenance, "validate_integrated_inputs", stale)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("parquet loaded before provenance was checked"))
    with pytest.raises(ValueError, match="stale frozen input"):
        load_inputs(tmp_path, cfg)


def test_approved_snapshot_rejects_replaced_bytes_and_another_build(tmp_path):
    import yaml

    from smr_dc_learning.commercialization.provenance import file_hash, validate_snapshot

    data = tmp_path / "input.parquet"
    data.write_bytes(b"approved")
    manifest = tmp_path / "frozen.yaml"
    manifest.write_text(yaml.safe_dump({"processed_dir": ".", "sha256": {data.name: file_hash(data)}}))
    cfg = load_config(overrides={"inputs": {"processed_dir": ".", "frozen_manifest": "frozen.yaml"}})
    validate_snapshot(tmp_path, cfg)
    data.write_bytes(b"rebuilt")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        validate_snapshot(tmp_path, cfg)
    cfg["inputs"]["processed_dir"] = "variant"
    with pytest.raises(ValueError, match="does not describe"):
        validate_snapshot(tmp_path, cfg)
    cfg["inputs"]["frozen_manifest"] = None
    validate_snapshot(tmp_path, cfg)  # explicit non-paper build; the upstream build contract is still checked by load_inputs
