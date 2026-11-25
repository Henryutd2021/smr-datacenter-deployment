#!/usr/bin/env python
"""Build the four integrated derived tables: anchor-demand envelope, SMR candidate sites, delivery edges and
uncertainty priors, under the configured output.processed_dir (or --out-dir) with build metadata
(build_meta*.json).

    .venv/bin/python scripts/build_integrated_inputs.py [--config config/integrated/national_demand.yaml] [--only demand,sites,edges,priors]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from smr_dc_learning.integrated import candidates, demand, edges, priors, schema
from smr_dc_learning.integrated.input_provenance import STAGE_METADATA, validate_integrated_inputs

ROOT = Path(__file__).resolve().parents[1]


def cluster_attributes(panel: pd.DataFrame) -> pd.DataFrame:
    cols = ["cluster_id", "x_albers", "y_albers", "lat", "lon", "state", "iso", "region", "balancing_authority", "utility", "fibre_access_score",
            "outside_price_usd_per_mwh", "tier", "clean_firm_requirement"]
    cols += [c for c in ("member_radius_km", "geographic_evidence", "model_eligible", "receiving_node_id", "spatial_cluster_id",
                         "demand_group_id", "is_smr_candidate", "candidate_tier", "nominal_watchlist", "group_class", "group_kind",
                         "is_synthetic", "smr_tiers_deterministic", "smr_tiers_scenario", "location_precision", "identity_level",
                         "identity_candidates", "candidate_balancing_authorities", "candidate_isos") if c in panel]
    return panel.drop_duplicates("cluster_id")[cols].reset_index(drop=True)


def site_anchor_clusters(clusters: pd.DataFrame, groups: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Units around which candidate sites are shortlisted.

    Every territory-proxy group anchors sites (as before). Other located units
    anchor only when their sustained nominal or expected load reaches the
    background threshold, so tiny single facilities do not multiply the site
    universe; they still receive edges to sites shortlisted for other anchors.
    Regional residual units never anchor sites: their points are allocation
    scenarios, and their edges come from state membership at run time.
    """
    if groups is None or "demand_group_id" not in clusters or "group_kind" not in groups:
        return clusters[clusters.model_eligible.fillna(False).astype(bool)] if "model_eligible" in clusters else clusters
    threshold = float(cfg.get("demand", {}).get("grouping", {}).get("background_below_avg_mw", 50.0))
    eligible = groups.model_eligible.astype(bool) & groups.group_kind.ne("regional_residual")
    strong = groups.group_kind.eq("territory_proxy") | groups.is_smr_candidate.astype(bool)
    strong |= groups.sustained_nominal_mw.ge(threshold) | groups.sustained_expected_mw.ge(threshold)
    anchors = set(groups.loc[eligible & strong, "demand_group_id"])
    return clusters[clusters.demand_group_id.isin(anchors)]


def write_reach_diagnostics(cfg: dict, panel: pd.DataFrame, sites: pd.DataFrame, edges: pd.DataFrame, out: Path) -> dict[str, str]:
    """SMR-reachable demand of the configured central case (run siting scenario, evidence gate, plant land rule) with
    the planner's own site and edge filters (runner.usable_edges): the build-time counterpart of the run tables."""
    from types import SimpleNamespace

    from smr_dc_learning.integrated import runner
    from smr_dc_learning.integrated.demand_groups import eligibility_options
    from smr_dc_learning.integrated.smr_reach import candidate_edge_diagnostics, reachable_waterfall

    model = cfg.get("model", {})
    params = SimpleNamespace(cfg=model, designs={design: None for design in model.get("designs", ["ipwr77"])})
    positive = panel.groupby("cluster_id")[["demand_expected_mw", "demand_nominal_mw"]].max().gt(0).any(axis=1)
    demand = panel[panel.cluster_id.isin(positive.index[positive])]
    _, usable, _ = runner.usable_edges(cfg, params, demand, sites, edges)
    year = min(int(cfg["demand"]["grouping"].get("screening_end_year", 2050)), int(panel.year.max()))
    share = eligibility_options({"model": model})["regional_residual_share"]
    names = {"smr_reach_waterfall": "smr_reach_waterfall_build.csv", "candidate_edge_diagnostics": "candidate_edge_diagnostics_build.csv"}
    reachable_waterfall(panel, usable, year=year, residual_share=share).to_csv(out / names["smr_reach_waterfall"], index=False)
    candidate_edge_diagnostics(panel, usable, year=year).to_csv(out / names["candidate_edge_diagnostics"], index=False)
    return {key: str(out / name) for key, name in names.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/integrated/national_demand.yaml")
    ap.add_argument("--only", default="demand,sites,edges,priors")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    cfg = demand.load_config(ROOT / a.config)
    out = Path(a.out_dir) if a.out_dir else ROOT / cfg["output"]["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    steps = set(a.only.split(","))
    unknown = steps - {"demand", "sites", "edges", "priors"}
    if unknown:
        ap.error(f"unknown build stages: {sorted(unknown)}")
    t0 = time.time()
    summary = {}
    reach_outputs = {}
    if steps & {"demand", "sites", "edges"}:
        if "demand" in steps or not (out / "anchor_demand.parquet").exists():
            res = demand.build_anchor_demand(ROOT, cfg, out)
            panel = res["panel"]
            print(f"anchor_demand: {len(panel)} rows, {panel.cluster_id.nunique()} clusters, pipeline records {len(res['pipeline'])} ({time.time() - t0:.0f}s)")
            print(res["waterfall"].to_string(index=False))
            summary["anchor_demand"] = res["meta"].row_counts
        else:
            validate_integrated_inputs(ROOT, cfg, out, stages=("demand",))
            panel = pd.read_parquet(out / "anchor_demand.parquet")
        clusters = cluster_attributes(panel)
    if "sites" in steps or ("edges" in steps and not (out / "smr_candidate_sites.parquet").exists()):
        # Retain the graph for every supported unit that could cross the demand
        # threshold under a future Monte Carlo draw; see site_anchor_clusters.
        groups = pd.read_parquet(out / "demand_groups.parquet") if (out / "demand_groups.parquet").exists() else None
        physical = site_anchor_clusters(clusters, groups, cfg)
        print(f"site anchors: {len(physical)} of {len(clusters)} units")
        res = candidates.build_candidate_sites(ROOT, cfg, physical, out)
        sites = res["sites"]
        print(f"smr_candidate_sites: {len(sites)} rows by type {sites.site_type.value_counts().to_dict()} ({time.time() - t0:.0f}s)")
        summary["smr_candidate_sites"] = res["meta"].row_counts
    elif "edges" in steps:
        validate_integrated_inputs(ROOT, cfg, out, stages=("sites",))
        sites = pd.read_parquet(out / "smr_candidate_sites.parquet")
    if "edges" in steps:
        wb = ROOT / cfg["inputs"]["lbnl_queue_workbook"]
        lead = edges.lbnl_lead_time_priors(wb, int(cfg["edges"]["interconnection_lead_years"]["lbnl_min_queue_year"])) if wb.exists() else None
        # Grouped inventories carry their located members: the delivery distance is then the exact
        # farthest-member distance for precisely located subloads (edges.build_delivery_edges).
        members_path = out / "demand_group_members.parquet"
        members = pd.read_parquet(members_path, columns=["cluster_id", "lat", "lon"]) if members_path.exists() else None
        res = edges.build_delivery_edges(sites, clusters, cfg, lead, ROOT, out, members=members)
        e = res["edges"]
        print(f"delivery_edges: {len(e)} rows, tiers {e.delivery_tier.value_counts().to_dict()}, eligible {int(e.eligible_main_case.sum())}, "
              f"distance basis {e.distance_basis.value_counts().to_dict()} ({time.time() - t0:.0f}s)")
        summary["delivery_edges"] = res["meta"].row_counts
        if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
            reach_outputs = write_reach_diagnostics(cfg, panel, sites, e, out)
            print(pd.read_csv(out / "smr_reach_waterfall_build.csv")[["stage", "mw"]].round(0).to_string(index=False))
    if "priors" in steps:
        res = priors.build_uncertainty_priors(ROOT, cfg, out_dir=out)
        print(f"uncertainty_priors: {len(res['priors'].priors)} priors, {len(res['data_gaps'])} data gaps")
        summary["uncertainty_priors"] = res["meta"].row_counts
    resolved_cfg = dict(cfg, output=dict(cfg["output"], processed_dir=str(out.resolve())))
    (out / "build_config.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False))
    meta = schema.BuildMeta("integrated_inputs", inputs={"config": a.config}, row_counts={k: v for d in summary.values() for k, v in d.items()},
                            parameters=dict(steps=sorted(steps), release_date=cfg.get("release_date")),
                            source_files=["scripts/build_integrated_inputs.py"],
                            dependencies={name: str(out / filename) for name, filename in STAGE_METADATA.items() if (out / filename).exists()},
                            outputs={"resolved_config": str(out / "build_config.yaml"), **reach_outputs},
                            rebuild_command=f".venv/bin/python scripts/build_integrated_inputs.py --config {out / 'build_config.yaml'}")
    meta.write(out / "build_meta.json", ROOT)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
