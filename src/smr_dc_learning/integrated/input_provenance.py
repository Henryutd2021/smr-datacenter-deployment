"""Dependency contracts for the one national inventory-to-planner input path.

Materialized inventory, prices, receiving nodes and project records must match
their builders. Grouped inventories also bind the reference projection used to
pool members and shortlist sites. Runtime draws still project onto that fixed
reference structure; changing a draw does not claim to rebuild membership.
"""
from __future__ import annotations

from pathlib import Path

from smr_dc_learning.integrated import schema


STAGE_METADATA = {
    "demand": "build_meta_anchor_demand.json",
    "sites": "build_meta_smr_candidate_sites.json",
    "edges": "build_meta_delivery_edges.json",
    "priors": "build_meta_uncertainty_priors.json",
}
GROUPING_TABLES = (
    "full_demand_ledger", "full_supply_cohorts", "full_outside_price_paths",
    "demand_group_mapping", "demand_groups", "demand_group_members", "demand_subloads",
    "demand_group_years", "demand_group_reconciliation",
)
DEMAND_BUILD_FIELDS = (
    "inventory", "data_vintage_year", "pipeline_statuses", "service_year_lag_years",
    "pipeline_calibration_factor", "unknown_capacity_imputation", "gw_scale_threshold_mw",
    "latency_class_by_operator_class", "realization_probability", "clean_firm_willingness",
    "future_allocation", "history", "grouping",
)
DEMAND_INPUT_FIELDS = (
    "national_dir", "capacity_dir", "production_sites", "price_contract", "scenario_base",
    "siting_dir", "geo_dir", "eia861_zip", "supply_cohorts",
)


def _pick(mapping, keys):
    return {key: mapping.get(key) for key in keys}


def stage_contract(stage: str, cfg: dict) -> dict:
    """Resolved settings that change saved tables, excluding run-only choices."""
    inputs, edges = cfg.get("inputs", {}), cfg.get("edges", {})
    if stage == "demand":
        grouping = cfg.get("demand", {}).get("grouping", {})
        patches = cfg.get("candidates", {}).get("patches", {})
        # The merge reachability universe (demand_groups.load_reachability_universe) is defined by the
        # candidate patch selection; those settings become part of the demand contract only when it is on.
        reachability = (dict(_pick(patches, ("scenario", "min_feasible_archetypes", "max_dist_tx_ge230kv_km")),
                             footprint_scenario=cfg.get("candidates", {}).get("footprint_scenario"),
                             plants=cfg.get("candidates", {}).get("plants"),
                             plant_land_scenario=cfg.get("candidates", {}).get("plant_land_scenario"),
                             plant_self_infrastructure_rules=cfg.get("candidates", {}).get("plant_self_infrastructure_rules"))
                        if float(grouping.get("merge_reachability_km", 0) or 0) > 0 else None)
        # Outside price levels are materialized in cost-basis dollars converted with the price index.
        dollar_basis = dict(price_index=cfg.get("price_index"), cost_basis_year=cfg.get("model", {}).get("cost_basis_year"))
        return dict(inputs=_pick(inputs, DEMAND_INPUT_FIELDS),
                    demand=_pick(cfg.get("demand", {}), DEMAND_BUILD_FIELDS),
                    fibre_access_score=edges.get("fibre_access_score"),
                    dollar_basis=dollar_basis,
                    **({"grouped_reference_projection": _pick(cfg.get("demand", {}),
                         ("years", "macro", "projection"))} if grouping.get("enabled", False) else {}),
                    **({"reachability_universe": reachability} if reachability else {}))
    if stage == "sites":
        return dict(inputs=_pick(inputs, ("siting_dir", "geo_dir")), candidates=cfg.get("candidates", {}),
                    substation_search_km=edges.get("proxy_capacity", {}).get("substation_search_km"),
                    evidence_level=edges.get("evidence_level"))
    if stage == "edges":
        return dict(lbnl_queue_workbook=inputs.get("lbnl_queue_workbook"),
                    edges=_pick(edges, ("tiers", "retained_tiers", "distance_adder_usd_per_mwh_per_100km",
                                      "proxy_capacity", "grid_access_score", "interconnection_lead_years")))
    if stage == "priors":
        uncertainty = cfg.get("uncertainty", {})
        return dict(_pick(uncertainty, ("additional_priors", "additional_gaps", "correlation_groups")),
                    priors_config=uncertainty.get("priors_config", "config/integrated/priors.yaml"))
    raise ValueError(f"unknown input stage: {stage}")


def upstream_metadata(root: Path, cfg: dict) -> dict[str, str]:
    inputs = cfg["inputs"]
    return {
        "pnnl_capacity": str(root / inputs["capacity_dir"] / "build_meta.json"),
        "national_capacity": str(root / inputs["national_dir"] / "build_meta.json"),
        "production_sites": str((root / inputs["production_sites"]).parent / "build_meta_site_inputs.json"),
    }


def validate_upstream_inputs(root: Path, cfg: dict) -> None:
    checked, hashes = set(), {}
    commands = dict(pnnl_capacity=".venv/bin/python scripts/dc_build_pnnl_capacity.py",
                    national_capacity=".venv/bin/python scripts/dc_build_national_table.py",
                    production_sites=".venv/bin/python scripts/build_inputs.py")
    for label, path in upstream_metadata(root, cfg).items():
        schema.validate_build_meta(path, root, rebuild_command=commands[label], _checked=checked, _hashes=hashes)


def validate_integrated_inputs(root: Path | str, cfg: dict, directory: Path | str,
                               stages=("demand", "sites", "edges")) -> dict:
    """Reject stale stages before any parquet load, sharing streamed hash work."""
    root, directory = Path(root), Path(directory)
    checked, hashes, result = set(), {}, {}
    if cfg.get("demand", {}).get("grouping", {}).get("enabled", False) and "demand" in stages:
        missing = [name for name in GROUPING_TABLES if not (directory / f"{name}.parquet").is_file()]
        if missing:
            raise ValueError(f"grouped demand inputs missing {missing}; rebuild with scripts/build_integrated_inputs.py --only demand")
    for stage in stages:
        result[stage] = schema.validate_build_meta(
            directory / STAGE_METADATA[stage], root, config_contract=stage_contract(stage, cfg),
            rebuild_command=f".venv/bin/python scripts/build_integrated_inputs.py --only {stage} --out-dir {directory}",
            _checked=checked, _hashes=hashes,
        )
    return result


def geographic_inputs(root: Path, geo_dir: str) -> dict[str, str]:
    """Include every shapefile sidecar actually needed by polygon readers."""
    folder = root / geo_dir
    files = {name: str(folder / name) for name in (
        "hifld_electric_retail_service_territories.gpkg", "ercot_load_zones_icf.geojson", "nyiso_zones_nypa.geojson",
    )}
    # bind_stage_provenance also records the directory listing, since a newly
    # added shapefile can change next(glob('*.shp')).
    for path in sorted((folder / "epa_ipm_v6_regions").glob("*")):
        if path.is_file():
            files[f"ipm/{path.name}"] = str(path)
    return files


def bind_stage_provenance(meta: schema.BuildMeta, stage: str, root: Path, cfg: dict, out: Path,
                          *, output_names: list[str] | None = None) -> None:
    """Attach explicit file dependencies after a stage has written its outputs."""
    root, out = Path(root), Path(out)
    inputs = cfg.get("inputs", {})
    package = "src/smr_dc_learning/"
    shared = ["integrated/schema.py", "integrated/input_provenance.py"]
    sources = {
        "demand": ["integrated/demand.py", "integrated/demand_inventory.py", "integrated/ba_identity.py", "integrated/national_inputs.py",
                   "integrated/demand_groups.py", "integrated/group_geometry.py",
                   "integrated/demand_history.py", "integrated/project_history.py", "integrated/geo.py",
                   "integrated/price_stack.py", "data/atlas.py", "data/dc_load.py", "data/site_inputs.py",
                   "data/eia861.py", "data/lmp.py", "data/price_mapping.py", "data/zone_mapping.py",
                   "datacenters/analysis.py", "datacenters/geo.py", "datacenters/matching.py",
                   "datacenters/text.py", "siting/grid.py", "integrated/candidates.py", "siting/scenarios.py"],
        "sites": ["integrated/candidates.py", "integrated/ba_identity.py", "integrated/geo.py", "data/zone_mapping.py", "siting/grid.py",
                  "learning/designs.py", "data/atlas.py", "datacenters/geo.py", "siting/scenarios.py"],
        "edges": ["integrated/edges.py", "integrated/geo.py", "datacenters/geo.py", "siting/grid.py"],
        "priors": ["integrated/priors.py"],
    }
    meta.source_files = [package + value for value in shared + sources[stage]]
    if stage in {"sites", "edges"}:
        meta.source_files.append("scripts/build_integrated_inputs.py")
    meta.config_contract = stage_contract(stage, cfg)
    meta.rebuild_command = f".venv/bin/python scripts/build_integrated_inputs.py --config {out / 'build_config.yaml'} --only {stage}"
    if stage == "demand":
        meta.dependencies = upstream_metadata(root, cfg)
        meta.inputs.update(geographic_inputs(root, inputs.get("geo_dir", "data/raw/geo")))
        meta.inputs["load_tiers"] = "config/data_layer.yaml"
        if inputs.get("supply_cohorts"):
            meta.inputs["supply_cohorts"] = inputs["supply_cohorts"]
        if cfg["demand"].get("history", {}).get("snapshots"):
            meta.inputs["project_history"] = cfg["demand"]["history"]["snapshots"]
        projection_sources = [package + name for name in
                              ("integrated/demand_projection.py", "integrated/macro_demand.py")]
        if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
            # Pool membership and the downstream site-anchor shortlist use this
            # reference projection. Preserve its actual build dependencies.
            meta.source_files.extend(projection_sources)
        else:
            for label in ("forecasts_config", "forecast_manifest", "electricity_price_index"):
                if label in meta.inputs:
                    meta.runtime_inputs[label] = meta.inputs.pop(label)
            meta.runtime_source_files = projection_sources
    elif stage == "sites":
        from smr_dc_learning.integrated.candidates import POINT_LAYERS
        meta.dependencies = {"demand": str(out / STAGE_METADATA["demand"])}
        meta.inputs["demand_nodes"] = str(out / "demand_clusters.parquet")
        if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
            meta.inputs.update(grouped_demand=str(out / "anchor_demand.parquet"),
                               demand_groups=str(out / "demand_groups.parquet"),
                               demand_subloads=str(out / "demand_subloads.parquet"))
        meta.inputs.update(geographic_inputs(root, inputs["geo_dir"]))
        for layer in POINT_LAYERS:
            meta.inputs[f"raster_{layer}"] = f"{inputs['siting_dir']}/layers/{layer}.tif"
    elif stage == "edges":
        meta.dependencies = {name: str(out / STAGE_METADATA[name]) for name in ("demand", "sites")}
        meta.inputs.update(demand_nodes=str(out / "demand_clusters.parquet"),
                           candidate_sites=str(out / "smr_candidate_sites.parquet"))
        if cfg.get("demand", {}).get("grouping", {}).get("enabled", False):
            meta.inputs.update(grouped_demand=str(out / "anchor_demand.parquet"),
                               demand_group_members=str(out / "demand_group_members.parquet"),
                               demand_group_mapping=str(out / "demand_group_mapping.parquet"),
                               demand_subloads=str(out / "demand_subloads.parquet"))
    if stage in {"demand", "sites"}:
        meta.input_globs["ipm_polygon_parts"] = str(root / inputs.get("geo_dir", "data/raw/geo") / "epa_ipm_v6_regions/*")
    if output_names is not None:
        meta.outputs = {name: str(out / name) for name in output_names}
