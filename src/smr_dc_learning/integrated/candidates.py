"""SMR candidate site / energy-park table builder.

Four site classes: existing nuclear plants, retired coal plants and coal plants with a planned retirement
(EIA-860 2024, siting layer copy) and screened siting patches of the chosen scenario, down-selected per data-center
cluster so that the set stays tractable. Every site carries the siting-scenario availability at its point, the
grid / water / network distances of the 90 m layers, the EIA plant balancing authority where available
(otherwise the HIFLD retail territory), the retail utility, footprint-limited module counts and earliest year an order
could be placed. Nothing here is a licensing determination (candidate / screened suitable only).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.data import zone_mapping
from smr_dc_learning.integrated import geo, schema
from smr_dc_learning.learning import designs

POINT_LAYERS = ["dist_tx_ge230kv", "dist_substation_ge230kv", "dist_ix_facility", "dist_datacenter", "dist_cooling_source_smr",
                "state_gate", "state_fips", "county_fips"]
PATCH_COLUMNS = ["label", "area_ha", "x", "y", "state_fips", "county_fips", "dist_tx_ge230kv", "dist_datacenter", "dist_river_q1000cfs",
                 "dist_lake_ge1km2", "dist_coast", "dist_plant_nuclear", "dist_plant_coal_retired", "state_gate", "mask_tribal", "pop_r16093"]
MODULE_CAPACITY_BASIS = "ipwr77_modules_v2"
#: Default EIA-861 archive (inputs.eia861_zip overrides it), the same default the demand inventory reads.
EIA861_ZIP = "data/raw/eia861/f8612024.zip"


def _capacity_basis(value) -> str:
    if value is None or pd.isna(value) or value != MODULE_CAPACITY_BASIS:
        raise ValueError(f"capacity_count_basis must be {MODULE_CAPACITY_BASIS!r}, got {value!r}; rebuild candidate sites and delivery edges")
    return value


def _capacity_counts(value, basis: str) -> dict:
    _capacity_basis(basis)
    counts = json.loads(value) if isinstance(value, str) else dict(value or {})
    out = {}
    for design, count in counts.items():
        number = float(count)
        if not np.isfinite(number) or number < 0 or not number.is_integer():
            raise ValueError(f"invalid site capacity for {design}: {count!r}; expected a nonnegative integer")
        out[design] = int(number)
    return out


def normalize_module_capacities(sites: pd.DataFrame) -> pd.DataFrame:
    """Validate individual-module units and normalize their JSON representation.

    Both rows and scenario records require ``ipwr77_modules_v2``. Untagged or
    historical cached capacities must be rebuilt from physical land evidence.
    """
    out = sites.copy()
    top_counts, payloads = [], []
    for row in out.to_dict("records"):
        basis = _capacity_basis(row.get("capacity_count_basis"))
        top_counts.append(json.dumps(_capacity_counts(row.get("max_modules_by_archetype", {}), basis)))
        if "scenario_land_attributes" in out.columns:
            payload = row.get("scenario_land_attributes")
            payload = json.loads(payload) if isinstance(payload, str) else payload
            records = {}
            for scenario, record in (payload.items() if isinstance(payload, dict) else []):
                normalized = dict(record)
                record_basis = _capacity_basis(record.get("capacity_count_basis"))
                normalized["max_modules_by_archetype"] = _capacity_counts(record.get("max_modules_by_archetype", {}), record_basis)
                normalized["capacity_count_basis"] = MODULE_CAPACITY_BASIS
                records[scenario] = normalized
            payloads.append(json.dumps(records))
    out["max_modules_by_archetype"] = top_counts
    out["capacity_count_basis"] = MODULE_CAPACITY_BASIS
    if "scenario_land_attributes" in out.columns:
        out["scenario_land_attributes"] = payloads
    return out


def footprint_kernel(ha: float, res: float = 90.0) -> int:
    return max(1, math.ceil(math.sqrt(ha * 1e4) / res))


def load_archetypes(root: Path) -> dict:
    return yaml.safe_load(open(root / "siting/config/archetypes.yaml"))["archetypes"]


def modules_from_core(core_ha: float, footprint_ha: float) -> int:
    return int(math.floor(max(core_ha, 0.0) / footprint_ha)) if footprint_ha > 0 else 0


def _module_cap(design: str, ccfg: dict) -> int:
    if "max_packs_per_site" in ccfg:
        raise ValueError("max_packs_per_site was removed; specify max_modules_per_site in individual modules")
    if design in ccfg.get("max_modules_per_site", {}):
        return _capacity_counts({design: ccfg["max_modules_per_site"][design]}, MODULE_CAPACITY_BASIS)[design]
    return int(designs.ARCHETYPES[design].ops["max_modules"])


def plant_sites(plants: pd.DataFrame, ccfg: dict) -> pd.DataFrame:
    """One physical EIA plant, with class precedence nuclear / retired coal / retiring coal.

    Classes are attributes, not independent land or switchyard budgets. The
    representative class supplies its intertie and timing; proxies are not summed.
    """
    p = plants.dropna(subset=["Latitude", "Longitude"]).copy()
    rows = []
    pc = ccfg["plants"]
    nuc = p[p.op_mw_nuclear >= float(pc["existing_nuclear"]["min_op_mw_nuclear"])]
    for r in nuc.itertuples(index=False):
        rows.append(dict(site_id=f"nuc-{int(r._0)}", site_type="existing_nuclear", plant_code=int(r._0), name=r._1, state=r.State,
                         county_name=r.County, lat=float(r.Latitude), lon=float(r.Longitude), plant_ba=r._6,
                         plant_grid_kv=pd.to_numeric(r._9, errors="coerce"), op_mw_total=float(r.op_mw_total), retired_mw_total=float(r.retired_mw_total),
                         plant_mw_intertie=float(r.retired_mw_total) + 0.25 * float(r.op_mw_total), available_from_year=None))
    coal = p[(p.retired_mw_coal >= float(pc["retired_coal"]["min_retired_mw_coal"])) & (p.op_mw_coal <= 0)]
    for r in coal.itertuples(index=False):
        rows.append(dict(site_id=f"coal-{int(r._0)}", site_type="retired_coal", plant_code=int(r._0), name=r._1, state=r.State,
                         county_name=r.County, lat=float(r.Latitude), lon=float(r.Longitude), plant_ba=r._6,
                         plant_grid_kv=pd.to_numeric(r._9, errors="coerce"), op_mw_total=float(r.op_mw_total), retired_mw_total=float(r.retired_mw_total),
                         plant_mw_intertie=float(r.retired_mw_total), available_from_year=None))
    ret = p[(p.op_mw_coal >= float(pc["operating_coal_retiring"]["min_op_mw_coal"]))]
    if pc["operating_coal_retiring"].get("requires_planned_retirement", True):
        ret = ret[ret.coal_planned_retirement_year.notna()]
    for r in ret.itertuples(index=False):
        rows.append(dict(site_id=f"coalr-{int(r._0)}", site_type="operating_coal_retiring", plant_code=int(r._0), name=r._1, state=r.State,
                         county_name=r.County, lat=float(r.Latitude), lon=float(r.Longitude), plant_ba=r._6,
                         plant_grid_kv=pd.to_numeric(r._9, errors="coerce"), op_mw_total=float(r.op_mw_total), retired_mw_total=float(r.retired_mw_total),
                         plant_mw_intertie=float(r.op_mw_coal) + float(r.retired_mw_total),
                         available_from_year=int(r.coal_planned_retirement_year) if r.coal_planned_retirement_year == r.coal_planned_retirement_year else None))
    df = pd.DataFrame(rows)
    uses = df.groupby("plant_code").site_type.agg(lambda s: json.dumps(sorted(set(s))))
    df = df.drop_duplicates("plant_code", keep="first").copy()
    df["plant_use_classes"] = df.plant_code.map(uses)
    df["site_id"] = "plant-" + df.plant_code.astype(str)
    df["physical_site_id"] = "eia-" + df.plant_code.astype(str)
    df["x_albers"], df["y_albers"] = geo.to_albers(df.lon.values, df.lat.values)
    return df.reset_index(drop=True)


def scenario_land_at_points(sites: pd.DataFrame, siting_dir: Path, scenario: str, ccfg: dict, archetypes: dict) -> list[dict]:
    """Read each point's target-scenario connected patch, never its source patch.

    Missing raster/table/label/core metadata has zero capacity. A known small or
    excluded patch is never enlarged by the plant default-area assumptions.
    """
    import rasterio

    amap = ccfg["archetype_map"]
    fs = ccfg["footprint_scenario"]
    footprints = {a: float(archetypes[a]["footprint_ha"][fs]) for a in amap.values()}
    kernels = {a: footprint_kernel(ha) for a, ha in footprints.items()}
    folder = Path(siting_dir) / "patches"
    labels_path = folder / f"labels_{scenario}.tif"
    table_path = folder / f"patches_{scenario}.parquet"
    labels = np.full(len(sites), -1, dtype=int)
    table = pd.DataFrame()
    if labels_path.exists() and table_path.exists():
        with rasterio.open(labels_path) as source:
            coords = zip(sites.x_albers.values, sites.y_albers.values, strict=True)
            labels = np.array([int(v[0]) for v in source.sample(coords)])
        cols = ["label", "area_ha", *sorted({f"core_k{k}_ha" for k in kernels.values()})]
        table = pd.read_parquet(table_path, columns=cols).set_index("label")
        if not table.index.is_unique:
            raise ValueError(f"duplicate patch labels in {table_path}")
    rows = []
    for label in labels:
        label = int(label)
        area = 0.0
        core = {a: 0.0 for a in amap.values()}
        known = False
        basis = "excluded_by_scenario" if label == 0 else "missing_patch_metadata"
        if label > 0 and label in table.index:
            patch = table.loc[label]
            values = [float(patch.area_ha), *(float(patch[f"core_k{k}_ha"]) for k in kernels.values())]
            known = all(np.isfinite(v) and v >= 0 for v in values)
            if known:
                area = float(patch.area_ha)
                core = {a: min(float(patch[f"core_k{k}_ha"]), area) for a, k in kernels.items()}
                basis = "screened_connected_patch"
        # Keep the certified geometry: a six-module footprint grants six module
        # slots, but construction may choose any integer count within that limit.
        # A future explicit single-module archetype is handled by modules=1.
        # The compact core is the part of the patch covered by a k x k-cell square that fits entirely on available
        # land (k = ceil(sqrt(footprint) / 90 m): 6 cells, 540 m x 540 m = 29.16 ha, for the 26 ha six-pack), a
        # conservative shape test; floor(core / footprint) x 6 is an area-derived module capacity, not a verified layout.
        capacities = {d: min(modules_from_core(core[a], footprints[a])
                             * (int(archetypes[a].get("modules", 6)) if d == "ipwr77" else 1),
                             _module_cap(d, ccfg)) for d, a in amap.items()}
        rows.append(dict(patch_label=label if label > 0 else None,
                         physical_land_id=f"patch-{scenario}-{label}" if label > 0 else None,
                         patch_area_ha=area, compact_core_ha_by_archetype=core, max_modules_by_archetype=capacities,
                         capacity_count_basis=MODULE_CAPACITY_BASIS,
                         available=bool(known and any(capacities.values())), area_known=known, area_assumed=False, area_basis=basis))
    return rows


#: Siting scenario whose connected patch supplies the land of plant candidates (existing nuclear, retired and retiring
#: coal). A plant's own 90 m cell is developed land, so every greenfield screen excludes it by construction; the
#: brownfield-redevelopment scenario is the land basis that describes reusing such a site.
PLANT_LAND_SCENARIO = "S7_brownfield_redevelopment"


def brownfield_relaxed_rules(plant_land_scenario: str, scenarios_path: Path) -> list[str]:
    """Exclusion rules the brownfield scenario removes from its parent screen (``remove`` in siting/config/scenarios.yaml):
    built-up cover, developed share, building cell, residence setback and the dam rule."""
    raw = yaml.safe_load(Path(scenarios_path).read_text())["scenarios"]
    if plant_land_scenario not in raw:
        raise ValueError(f"plant_land_scenario {plant_land_scenario!r} is not a siting scenario")
    return list(raw[plant_land_scenario].get("remove", []))


def plant_relaxed_rules(plant_land_scenario: str, scenarios_path: Path, ccfg: dict) -> list[str]:
    """Rules a plant cell may fail and still use the brownfield land record: the built-land rules the brownfield
    scenario removes (``brownfield_relaxed_rules``) plus the plant's own infrastructure
    (``candidates.plant_self_infrastructure_rules``: the switchyard transmission right-of-way and the helipad a
    plant cell lies on). Every listed rule must be a siting exclusion rule; a misspelt name would relax nothing."""
    rules = brownfield_relaxed_rules(plant_land_scenario, scenarios_path)
    extra = [str(rule) for rule in (ccfg.get("plant_self_infrastructure_rules") or [])]
    if extra:
        from smr_dc_learning.siting.scenarios import load_scenarios

        known = {rule for spec in load_scenarios(Path(scenarios_path)).values() for rule in spec.get("exclusions", [])}
        unknown = sorted(set(extra) - known)
        if unknown:
            raise ValueError(f"candidates.plant_self_infrastructure_rules names unknown siting rules: {unknown}")
    return rules + [rule for rule in extra if rule not in rules]


def brownfield_only_exclusion(sites: pd.DataFrame, siting_dir: Path, scenario: str, relaxed: list[str],
                              scenario_rules: dict) -> np.ndarray:
    """True where a point's cell is excluded in ``scenario`` by nothing but ``relaxed`` rules, i.e. the site fails that
    screen only because it is already built on. Read from the scenario's status and exclusion-bit rasters (bit order =
    the scenario's exclusion list); a missing raster gives False (fail closed)."""
    import rasterio

    out = np.zeros(len(sites), dtype=bool)
    excl = scenario_rules.get(scenario, {}).get("exclusions", [])
    mask = sum(1 << i for i, rule in enumerate(excl) if rule in set(relaxed))
    folder = Path(siting_dir) / "scenarios"
    status_path, bits_path = folder / f"status_{scenario}.tif", folder / f"exclbits_{scenario}.tif"
    if not len(sites) or not mask or not (status_path.exists() and bits_path.exists()):
        return out
    coords = list(zip(sites.x_albers.values, sites.y_albers.values, strict=True))
    with rasterio.open(status_path) as src:
        status = [int(v[0]) for v in src.sample(coords)]
    with rasterio.open(bits_path) as src:
        bits = [int(v[0]) for v in src.sample(coords)]
    return np.array([s == 1 and b != 0 and (b & ~mask) == 0 for s, b in zip(status, bits, strict=True)], dtype=bool)


def resolve_scenario_land(sites: pd.DataFrame, scenario: str, plant_land_scenario: str | None = PLANT_LAND_SCENARIO,
                          require_brownfield_flag: bool = True) -> pd.DataFrame:
    """Materialize all land fields for one scenario, retaining zero-capacity audit rows.

    Greenfield patches use ``scenario``. A plant site uses its own ``scenario`` record when that is available. When the
    plant's cell is excluded in ``scenario`` only by the built-land rules that ``plant_land_scenario`` removes (flag
    ``brownfield_only_exclusion``, written by the candidate build from the scenario's exclusion bits), the plant takes
    the land area of its ``plant_land_scenario`` record and is its own land unit (``brownfield-<physical_site_id>``):
    every other rule of the run scenario (population, hazards, airports, state gates) still applies at the plant's own
    cell, while the patch area is measured under ``plant_land_scenario``'s rules. A plant-specific land unit keeps
    plants on one very large brownfield patch (up to millions of hectares) apart. Without that flag the plant fails
    closed (zero capacity). The flag's rule set is ``plant_relaxed_rules`` (built land plus the
    plant's own transmission right-of-way and helipad). ``require_brownfield_flag=False`` is the full brownfield
    scenario rule of the ``plant_land_rule: brownfield_scenario`` experiment cell: an unavailable plant takes its
    ``plant_land_scenario`` record whenever that record is available, whatever else the run scenario excludes."""
    out = normalize_module_capacities(sites)
    payloads = [json.loads(v) if isinstance(v, str) else v for v in out.scenario_land_attributes]
    is_plant = (out.site_type != "siting_patch").to_numpy() if "site_type" in out else np.zeros(len(out), dtype=bool)
    # The key only names a brownfield plant's own land unit; a table without site ids (no plants) needs none.
    ids = next((out[c] for c in ("physical_site_id", "site_id") if c in out), pd.Series(out.index, index=out.index))
    keys = ids.astype(str).tolist()
    records, land_scenarios = [], []
    for plant, payload, key in zip(is_plant, payloads, keys, strict=True):
        if not isinstance(payload, dict):
            records.append({}); land_scenarios.append(scenario); continue
        own = payload.get(scenario, {})
        brown = payload.get(plant_land_scenario, {}) if plant_land_scenario else {}
        if (plant and not own.get("available") and (own.get("brownfield_only_exclusion") or not require_brownfield_flag)
                and brown.get("available") and brown.get("area_known")):
            records.append(dict(brown, area_basis=f"brownfield_{plant_land_scenario}", physical_land_id=f"brownfield-{key}"))
            land_scenarios.append(plant_land_scenario)
        else:
            records.append(own); land_scenarios.append(scenario)
    out["land_scenario"] = land_scenarios
    out["land_available"] = [bool(r.get("available", False) and r.get("area_known", False)
                                  and r.get("physical_land_id") and r.get("max_modules_by_archetype")) for r in records]
    out["label"] = [r.get("patch_label") for r in records]
    out["physical_land_id"] = [r.get("physical_land_id") for r in records]
    out["patch_area_ha"] = [float(r.get("patch_area_ha", 0.0)) for r in records]
    out["compact_core_ha_by_archetype"] = [json.dumps(r.get("compact_core_ha_by_archetype", {})) for r in records]
    out["max_modules_by_archetype"] = [json.dumps(r.get("max_modules_by_archetype", {})) for r in records]
    for col, default in (("area_known", False), ("area_assumed", False), ("area_basis", "missing_patch_metadata")):
        out[col] = [r.get(col, default) for r in records]
    out["n_patches"] = out.area_known.astype(int)
    out["area_source"] = [f"{s}_connected_patch" for s in land_scenarios]
    out["selected_siting_scenario"] = scenario
    out["site_class"] = ["micro" if any(v > 0 for k, v in r.get("max_modules_by_archetype", {}).items() if k.startswith("micro"))
                         and not any(v > 0 for k, v in r.get("max_modules_by_archetype", {}).items() if not k.startswith("micro"))
                         else "main" for r in records]
    return out


def select_patches(siting_dir: Path, ccfg: dict, clusters_xy: np.ndarray, cluster_ids: np.ndarray, archetypes: dict, scenario: str | None = None,
                   site_class: str = "main") -> pd.DataFrame:
    """Down-select one scenario's patches to a tractable set: feasible for a main archetype (``site_class`` main) or only
    for a micro archetype (``micro``), close to >= 230 kV transmission, within reach of a cluster, then per cluster the
    best-scoring patch per lattice cell up to top_k (plus a near-cluster pool)."""
    pc = ccfg["patches"]
    fs = ccfg["footprint_scenario"]
    scenario = scenario or pc["scenario"]
    main_cols = [f"feasible__{a}__{fs}" for a in pc["min_feasible_archetypes"]]
    micro_cols = [f"feasible__{a}__{fs}" for a in pc.get("micro_feasible_archetypes", [])]
    kernels = {a: footprint_kernel(archetypes[a]["footprint_ha"][fs]) for a in ccfg["archetype_map"].values()}
    core_cols = sorted({f"core_k{k}_ha" for k in kernels.values()})
    df = pd.read_parquet(siting_dir / "patches" / f"patches_{scenario}.parquet", columns=PATCH_COLUMNS + sorted(set(main_cols + micro_cols)) + core_cols)
    if site_class == "main":
        df = df[df[main_cols].any(axis=1)]
    else:
        df = df[(~df[main_cols].any(axis=1)) & df[micro_cols].any(axis=1)] if micro_cols else df.iloc[:0]
        pc = dict(pc, top_k_per_cluster=int(pc.get("micro_top_k_per_cluster", 5)), near_k_per_cluster=0)
    df = df[df.dist_tx_ge230kv <= float(pc["max_dist_tx_ge230kv_km"]) * 1000.0]
    df["source_scenario"] = scenario
    df["site_class"] = site_class
    pxy = df[["x", "y"]].values
    d, i = geo.nearest(pxy, clusters_xy)
    df = df.assign(nearest_cluster_km=d[:, 0] / 1000.0, nearest_cluster_id=cluster_ids[i[:, 0]])
    df = df[df.nearest_cluster_km <= float(pc["max_distance_to_cluster_km"])]
    df["dist_water_source_m"] = df[["dist_river_q1000cfs", "dist_lake_ge1km2", "dist_coast"]].min(axis=1)
    w = pc["rank_weights"]
    # preliminary score without the substation distance (sampled later for the shortlisted rows only)
    df["score_pre"] = (w["distance_km"] * df.nearest_cluster_km + w["dist_tx_km"] * df.dist_tx_ge230kv / 1000.0
                       + w["log_area_ha"] * np.log(df.area_ha.clip(lower=1.0)) + w["dist_water_km"] * df.dist_water_source_m.fillna(1e5) / 1000.0)
    df["lattice"] = geo.lattice_key(df.x.values, df.y.values, float(pc["lattice_km"]))
    per_cluster = int(pc["top_k_per_cluster"])
    near_k = int(pc.get("near_k_per_cluster") or 0)
    near_km = float(pc.get("near_distance_km", 0.0))
    df_xy = df[["x", "y"]].values

    def pick(radius_km: float, k_keep: int) -> dict[int, dict]:
        """Best-scoring patches per cluster within ``radius_km`` (one per lattice cell, shortlist 3 k per cluster)."""
        within = geo.within_radius(clusters_xy, df_xy, radius_km * 1000.0)
        picks: dict[int, dict] = {}
        for cix, ix in enumerate(within):
            if not len(ix):
                continue
            sub = df.iloc[ix].copy()
            cxy = clusters_xy[cix]
            sub["d_km"] = np.hypot(sub.x - cxy[0], sub.y - cxy[1]) / 1000.0
            sub["score"] = sub.score_pre - w["distance_km"] * sub.nearest_cluster_km + w["distance_km"] * sub.d_km
            sub = sub.sort_values("score").drop_duplicates("lattice").head(k_keep * 3)
            for r in sub.itertuples():
                prev = picks.get(int(r.label))
                if prev is None or r.score < prev["score"]:
                    picks[int(r.label)] = dict(index=r.Index, score=float(r.score), cluster=cluster_ids[cix])
        return picks

    general = pick(float(pc["max_distance_to_cluster_km"]), per_cluster)
    near = pick(near_km, near_k) if near_k > 0 and near_km > 0 else {}
    chosen = dict(general)
    for lab, v in near.items():          # the near pool is additive: it never displaces a general pick
        chosen.setdefault(lab, v)
    short = df.loc[[v["index"] for v in chosen.values()]].copy()
    short["shortlist_cluster_id"] = [v["cluster"] for v in chosen.values()]
    short["in_general_pool"] = [lab in general for lab in chosen]
    short["in_near_pool"] = [lab in near for lab in chosen]
    short["near_cluster_id"] = [near[lab]["cluster"] if lab in near else None for lab in chosen]
    # refine with the substation distance, then keep top_k per cluster
    sub_d = geo.sample_layers(siting_dir, ["dist_substation_ge230kv", "dist_ix_facility", "dist_cooling_source_smr"], short.x.values, short.y.values)
    short["dist_substation_ge230kv_m"] = sub_d.dist_substation_ge230kv.values
    short["dist_ix_facility_m"] = sub_d.dist_ix_facility.values
    short["dist_cooling_source_smr_m"] = sub_d.dist_cooling_source_smr.values
    short["score"] = [chosen[int(lab)]["score"] for lab in short.label] + w["dist_substation_km"] * short.dist_substation_ge230kv_m.fillna(1e5) / 1000.0
    keep = []
    for _cid, g in short[short.in_general_pool].groupby("shortlist_cluster_id"):
        keep.append(g.sort_values("score").head(per_cluster))
    for _cid, g in short[short.in_near_pool].groupby("near_cluster_id"):
        keep.append(g.sort_values("score").head(near_k))
    out = pd.concat(keep) if keep else short.iloc[:0]
    out = out[~out.index.duplicated()]
    for arch, k in kernels.items():
        out[f"core__{arch}"] = out[f"core_k{k}_ha"]
    return out.reset_index(drop=True)


def site_regions(df: pd.DataFrame, geo_dir: Path) -> pd.Series:
    """Coarse ISO region (PJM, MISO, ..., SOUTHEAST, WEST) of every site from the ISO-region layer, as the demand
    inventory does; ``UNKNOWN`` where the layer is missing or the point lies outside every region."""
    import geopandas as gpd
    from smr_dc_learning.data import atlas
    from smr_dc_learning.datacenters import geo as dgeo

    path = Path(geo_dir).parent / "iso_regions/dc_demand_by_region_iso_layer.geojson"
    region = pd.Series(["UNKNOWN"] * len(df), index=df.index, dtype=object)
    if not path.exists() or not len(df):
        return region
    layer = gpd.read_file(path).to_crs(4326)
    layer["region"] = layer.NAME.map(atlas.REGION_BY_NAME)
    values = dgeo.assign_polygon_attribute(df.lat.to_numpy(float), df.lon.to_numpy(float), layer, "region", max_distance_km=None)
    return pd.Series([v if isinstance(v, str) and v else "UNKNOWN" for v in values], index=df.index, dtype=object)


def assign_zones(df: pd.DataFrame, geo_dir: Path, identity=None) -> pd.DataFrame:
    """Assign retail utility; prefer EIA plant BA over the overlapping retail BA for the plant market.

    The coarse ISO region of each site feeds the ISO fallback for balancing authorities outside the organised
    markets; without it every such site was left with iso = UNKNOWN and could never receive a T3 edge.
    ``identity`` (``ba_identity.BaIdentity``) completes the territories whose HIFLD BA is missing or lists several
    BAs, from which the zone crosswalk kept only the first; the demand inventory applies the same resolution."""
    from smr_dc_learning.integrated.ba_identity import complete_zone_bas

    layers = zone_mapping.GeoLayers.load(geo_dir)
    tmp = pd.DataFrame(dict(site_id=df.site_id.values, state_abb=df.state.values, county=df.get("county_name", pd.Series([""] * len(df))).values,
                            region=site_regions(df, geo_dir).values, lon=df.lon.values, lat=df.lat.values))
    z = zone_mapping.assign_zones(tmp, layers)
    if identity is not None:
        z = complete_zone_bas(z, identity, states=tmp.state_abb.values, regions=tmp.region.values)
    z = z[["site_id", "cntrl_area", "utility_name", "holding_co", "iso", "iso_method", "series_primary", "is_proxy"]].rename(
        columns={"cntrl_area": "balancing_authority", "utility_name": "utility", "series_primary": "proxy_price_series"})
    z = z.assign(region=tmp.region.values)
    z["territory_balancing_authority"] = z.balancing_authority
    z["balancing_authority_source"] = "retail_territory"
    z["plant_ba_conflict"] = False
    plant_ba = df.get("plant_ba", pd.Series(None, index=df.index, dtype=object))
    plant_ba = plant_ba.fillna("").astype(str).str.strip().str.upper().to_numpy()
    known_plant = ~np.isin(plant_ba, ["", "NOT AVAILABLE", "N/A", "NA", "NAN"])
    if known_plant.any():
        old = z.loc[known_plant, "balancing_authority"].fillna("").astype(str).str.strip().str.upper()
        z.loc[known_plant, "plant_ba_conflict"] = (
            ~old.isin(["", "NOT AVAILABLE", "N/A", "NA", "NAN"]) & old.ne(plant_ba[known_plant])
        )
        old_iso = z.loc[known_plant, "iso"].copy()
        z.loc[known_plant, "balancing_authority"] = plant_ba[known_plant]
        z.loc[known_plant, "balancing_authority_source"] = "eia860_plant"
        resolved = [zone_mapping.iso_for_ba(ba, region) for ba, region in
                    zip(plant_ba[known_plant], z.loc[known_plant, "region"], strict=True)]
        z.loc[known_plant, "iso"] = [iso for iso, _ in resolved]
        z.loc[known_plant, "iso_method"] = [f"plant_ba_{method}" for _, method in resolved]
        changed_market = z.loc[known_plant, "iso"].ne(old_iso)
        changed_index = changed_market.index[changed_market]
        # The retail-side proxy is no longer evidence for this plant's market.
        z.loc[changed_index, "proxy_price_series"] = None
        z.loc[changed_index, "is_proxy"] = True
    return z


def nearest_substation(sites_xy: np.ndarray, substations: pd.DataFrame, min_kv: float, search_km: float) -> pd.DataFrame:
    s = substations[(substations.max_kv >= min_kv) & (substations.STATUS == "IN SERVICE")]
    d, i = geo.nearest(sites_xy, s[["gx", "gy"]].values)
    km = d[:, 0] / 1000.0
    ok = km <= search_km
    ids = s.ID.values[i[:, 0]] if "ID" in s.columns else s.index.values[i[:, 0]]
    return pd.DataFrame(dict(substation_km=km, substation_max_kv=np.where(ok, s.max_kv.values[i[:, 0]], np.nan),
                             substation_lines=np.where(ok, s.lines.values[i[:, 0]].clip(min=1), np.nan),
                             substation_id=np.where(ok, ids.astype(str), None)))


def build_candidate_sites(root: Path | str, cfg: dict, clusters: pd.DataFrame, out_dir: Path | str | None = None) -> dict:
    """``clusters``: one row per cluster with ``cluster_id``, ``x_albers``, ``y_albers`` (from the anchor-demand build)."""
    root = Path(root)
    icfg, ccfg = cfg["inputs"], cfg["candidates"]
    out_dir = Path(out_dir) if out_dir else root / cfg["output"]["processed_dir"]
    siting_dir = root / icfg["siting_dir"]
    meta = schema.BuildMeta("smr_candidate_sites")
    archetypes = load_archetypes(root)
    amap = ccfg["archetype_map"]
    fs = ccfg["footprint_scenario"]
    kernels = {a: footprint_kernel(archetypes[a]["footprint_ha"][fs]) for a in amap.values()}
    cl_xy = clusters[["x_albers", "y_albers"]].values
    cl_ids = clusters.cluster_id.values

    plants = pd.read_csv(siting_dir / "layers" / "plants_eia860_2024.csv")
    pl = plant_sites(plants, ccfg)
    pl_xy = pl[["x_albers", "y_albers"]].values
    samp = geo.sample_layers(siting_dir, POINT_LAYERS, pl.x_albers.values, pl.y_albers.values)
    pl["dist_tx_ge230kv_m"] = samp.dist_tx_ge230kv.values
    pl["dist_substation_ge230kv_m"] = samp.dist_substation_ge230kv.values
    pl["dist_ix_facility_m"] = samp.dist_ix_facility.values
    pl["dist_datacenter_m"] = samp.dist_datacenter.values
    pl["dist_water_source_m"] = samp.dist_cooling_source_smr.values
    pl["state_gate"] = samp.state_gate.fillna(0).values
    pl["county_fips"] = samp.county_fips.values
    d, i = geo.nearest(pl_xy, cl_xy)
    pl["nearest_cluster_km"] = d[:, 0] / 1000.0
    pl["nearest_cluster_id"] = cl_ids[i[:, 0]]

    # candidate universe = union over scenarios: each scenario's own patch labelling, de-duplicated by the
    # 90 m cell of the representative point; optional historical patch classes remain input-compatible.
    scenarios = list(ccfg["patches"].get("union_scenarios") or [ccfg["patches"]["scenario"]])
    parts = []
    for scen in scenarios:
        parts.append(select_patches(siting_dir, ccfg, cl_xy, cl_ids, archetypes, scenario=scen, site_class="main"))
        if ccfg["patches"].get("micro_feasible_archetypes"):
            parts.append(select_patches(siting_dir, ccfg, cl_xy, cl_ids, archetypes, scenario=scen, site_class="micro"))
    pa = pd.concat([q for q in parts if len(q)], ignore_index=True) if any(len(q) for q in parts) else parts[0]
    pa["cell_key"] = geo.lattice_key(pa.x.values, pa.y.values, 0.09)
    pa = pa.sort_values(["site_class", "score"]).drop_duplicates("cell_key", keep="first").reset_index(drop=True)
    pa = pa.rename(columns={"x": "x_albers", "y": "y_albers", "area_ha": "patch_area_ha", "dist_tx_ge230kv": "dist_tx_ge230kv_m",
                            "dist_datacenter": "dist_datacenter_m"})
    pa["site_id"] = [f"patch-{str(sc).split('_')[0]}-{int(lab)}" for sc, lab in zip(pa.source_scenario, pa.label, strict=True)]
    pa["physical_site_id"] = "cell-" + pa.cell_key.astype(str)
    pa["site_type"] = "siting_patch"
    pa["name"] = pa.site_id
    pa["lon"], pa["lat"] = geo.to_wgs84(pa.x_albers.values, pa.y_albers.values)
    pa["state"] = pa.state_fips.map(lambda v: geo.STATE_ABB.get(int(v), "??") if v == v else "??")
    pa["plant_mw_intertie"] = 0.0
    pa["available_from_year"] = None
    pa["source_patch_area_ha"] = pa.patch_area_ha
    pa["dist_water_source_m"] = pa.dist_cooling_source_smr_m.fillna(pa.dist_water_source_m)
    pl["site_class"] = "main"
    common = ["site_id", "physical_site_id", "site_type", "site_class", "name", "lat", "lon", "x_albers", "y_albers", "state", "county_fips",
              "dist_tx_ge230kv_m", "dist_substation_ge230kv_m", "dist_ix_facility_m", "dist_water_source_m", "dist_datacenter_m",
              "state_gate", "plant_mw_intertie", "available_from_year", "nearest_cluster_id", "nearest_cluster_km"]
    extra_pl = ["plant_code", "plant_use_classes", "county_name", "plant_ba", "plant_grid_kv", "op_mw_total", "retired_mw_total"]
    extra_pa = ["label", "source_patch_area_ha", "mask_tribal", "pop_r16093", "source_scenario"]
    all_cols = common + extra_pl + extra_pa
    for col in extra_pa:
        pl[col] = pd.Series([None] * len(pl), dtype=object)
    for col in extra_pl:
        pa[col] = pd.Series([None] * len(pa), dtype=object)
    sites = pd.concat([pl[all_cols], pa[all_cols]], ignore_index=True)
    sites["plant_code"] = pd.to_numeric(sites.plant_code, errors="coerce").astype("Int64")
    sites["source_patch_label"] = sites.label
    scen_names = list(dict.fromkeys([*scenarios, *ccfg["patches"]["availability_scenarios"]]))
    plant_land = ccfg.get("plant_land_scenario", PLANT_LAND_SCENARIO)
    if plant_land and plant_land not in scen_names:
        raise ValueError(f"candidates.plant_land_scenario {plant_land!r} must be one of the availability scenarios {scen_names}")
    scenario_config = root / "siting/config/scenarios.yaml"
    if plant_land:
        from smr_dc_learning.siting.scenarios import load_scenarios

        relaxed = plant_relaxed_rules(plant_land, scenario_config, ccfg)
        scenario_rules = load_scenarios(scenario_config)
        is_plant = (sites.site_type != "siting_patch").to_numpy()
    land_records = [{} for _ in range(len(sites))]
    for scen in scen_names:
        records = scenario_land_at_points(sites, siting_dir, scen, ccfg, archetypes)
        # Plants excluded only because they are built on may use the brownfield land record (resolve_scenario_land).
        brownfield = np.zeros(len(sites), dtype=bool)
        if plant_land:
            brownfield[is_plant] = brownfield_only_exclusion(sites[is_plant], siting_dir, scen, relaxed, scenario_rules)
        for target, record, flag in zip(land_records, records, brownfield, strict=True):
            target[scen] = dict(record, brownfield_only_exclusion=bool(flag))
        sites[f"available__{scen}"] = [r["available"] for r in records]
    sites["scenario_land_attributes"] = [json.dumps(r) for r in land_records]
    sites["siting_scenario_availability"] = ["|".join(s for s in scen_names if r[s]["available"]) for r in land_records]
    # These rows and every scenario payload were just built in module units.
    sites["capacity_count_basis"] = MODULE_CAPACITY_BASIS
    sites = resolve_scenario_land(sites, ccfg["patches"]["scenario"], plant_land)
    # utility / BA / ISO from the HIFLD retail service territory; substation proxy
    from smr_dc_learning.integrated.ba_identity import BaIdentity, load_territory_attributes

    identity = BaIdentity.load(load_territory_attributes(root / icfg["geo_dir"] / "hifld_electric_retail_service_territories.gpkg"),
                               root / icfg.get("eia861_zip", EIA861_ZIP))
    z = assign_zones(sites, root / icfg["geo_dir"], identity)
    sites = sites.merge(z, on="site_id", how="left")
    subs = pd.read_csv(siting_dir / "layers" / "substations_hifld_copy.csv", usecols=["ID", "gx", "gy", "max_kv", "lines", "STATUS"])
    sites = pd.concat([sites.reset_index(drop=True), nearest_substation(sites[["x_albers", "y_albers"]].values, subs, 230.0,
                                                                       float(cfg["edges"]["proxy_capacity"]["substation_search_km"]))], axis=1)
    # The same substation proxy must not become separate pools through plant/patch aliases.
    sites["grid_node_id"] = np.where(sites.substation_id.notna(), "sub-" + sites.substation_id.astype(str),
                                     np.where(sites.site_type == "siting_patch", "site-" + sites.site_id, sites.site_id))
    sites["footprint_scenario"] = fs
    # timing: licensing start by class, state-gate delay, licensing-to-order lag, coal retirement
    gate_delay = {int(k): int(v) for k, v in ccfg["state_gate_delay_years"].items()}
    start = sites.site_type.map(lambda t: int(ccfg["earliest_licensing_start_year"][t]))
    sites["state_gate_class"] = sites.state_gate.fillna(0).astype(int)
    sites["earliest_licensing_start_year"] = start + sites.state_gate_class.map(lambda c: gate_delay.get(c, 0))
    order = sites.earliest_licensing_start_year + int(ccfg["licensing_to_order_years"])
    avail_year = pd.to_numeric(sites.available_from_year, errors="coerce")
    sites["earliest_order_year"] = np.where(avail_year.notna(), np.maximum(order, avail_year), order).astype(int)
    sites["state_gate_blocked"] = (sites.state_gate_class == 1) & bool(ccfg.get("state_gate_class1_blocked", False))
    sites["evidence_level"] = sites.site_type.map(cfg["edges"]["evidence_level"])
    sites = sites.drop(columns=[c for c in sites.columns if c.startswith("core__")])
    sites = schema.CANDIDATE_SITES.validate(sites)
    out_dir.mkdir(parents=True, exist_ok=True)
    sites.to_csv(out_dir / "smr_candidate_sites.csv", index=False)
    sites.to_parquet(out_dir / "smr_candidate_sites.parquet", index=False)
    meta.inputs = {"plants": f"{icfg['siting_dir']}/layers/plants_eia860_2024.csv", "substations": f"{icfg['siting_dir']}/layers/substations_hifld_copy.csv",
                   "archetypes": "siting/config/archetypes.yaml", "hifld_territories": f"{icfg['geo_dir']}/hifld_electric_retail_service_territories.gpkg",
                   "eia861_ba_codes": icfg.get("eia861_zip", EIA861_ZIP)}
    for scen in scen_names:
        for stem, extension in (("patches", "parquet"), ("labels", "tif")):
            meta.inputs[f"{stem}_{scen}"] = f"{icfg['siting_dir']}/patches/{stem}_{scen}.{extension}"
        if plant_land:  # brownfield-only exclusion flags of plant sites read these
            for stem in ("status", "exclbits"):
                meta.inputs[f"{stem}_{scen}"] = f"{icfg['siting_dir']}/scenarios/{stem}_{scen}.tif"
    if plant_land:
        meta.inputs["siting_scenarios"] = "siting/config/scenarios.yaml"
    # ISO region of sites whose balancing authority is not a market
    meta.inputs["iso_regions"] = str((Path(icfg["geo_dir"]).parent / "iso_regions/dc_demand_by_region_iso_layer.geojson").as_posix())
    meta.row_counts = dict(sites=len(sites), **{t: int((sites.site_type == t).sum()) for t in sites.site_type.unique()})
    meta.parameters = dict(candidates=ccfg, kernels=kernels)
    meta.assumptions = [
        "existing nuclear intertie proxy = retired MW + 25 % of operating MW (assumed switchyard spare); coal = retired (+ retiring) MW",
        "one canonical plant-<EIA code> candidate; class precedence nuclear / retired coal / retiring coal chooses one intertie/timing proxy, never sums class budgets",
        "area/core/capacity for greenfield candidates come from the target-scenario connected patch; missing label metadata fails closed",
        f"plant candidates (existing nuclear, retired and retiring coal) use the run scenario's own record; when their cell is excluded in that scenario "
        f"only by the built-land rules {plant_land or 'a brownfield scenario'} removes, they take area/core/capacity from its connected patch and are their "
        "own land unit (brownfield-<physical_site_id>); every other rule of the run scenario still applies; otherwise they fail closed",
        "known small/zero screened areas are never floored; no default acreage is used without explicitly unknown land and evidence flags (this build assigns no such allowances)",
        "patch sites: union of the configured siting scenarios (each with its availability flags), feasible for configured archetypes, <= max_dist_tx to >= 230 kV lines, top_k per cluster with one patch per lattice cell; de-duplicated by 90 m cell",
        "grid_node_id pools the nearest known >= 230 kV substation across plant and patch candidates; canonical plant code is the fallback when no substation is known",
        "raw table is a scenario union, not a decision set: runner.select_sites resolves all scenario land fields and keeps one representative per connected patch, including plant/patch overlap",
        "land representative order: earliest order year, plant before patch, native-scenario point before other sources, then lexical site_id; conservative spatial truncation rather than additive land capacity",
        "IPWR77 capacity counts individual 77 MWe modules: floor(compact core area / certified footprint) times footprint module count, capped by max_modules_per_site; a six-module footprint remains a conservative land-admission condition, not a construction block",
        "capacity_count_basis=ipwr77_modules_v2 is required on each row and scenario record; physical footprint slots are translated to individual module limits during this build",
        "earliest order year = class licensing start + state-gate delay + licensing-to-order lag, not before a coal plant's planned retirement",
        "utility / BA / ISO from the HIFLD retail service territory polygon (EIA-860 BA as fallback); a territory whose HIFLD BA is "
        "missing or lists several BAs takes the BA EIA-861 reports for the site's state, or no BA when EIA-861 reports several or none "
        "(ba_identity; the first listed BA is no longer adopted)",
    ]
    from smr_dc_learning.integrated.input_provenance import bind_stage_provenance
    bind_stage_provenance(meta, "sites", root, cfg, out_dir,
                          output_names=["smr_candidate_sites.csv", "smr_candidate_sites.parquet"])
    meta.write(out_dir / "build_meta_smr_candidate_sites.json", root)
    return dict(sites=sites, meta=meta)
