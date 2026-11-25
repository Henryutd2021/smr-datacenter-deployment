"""Evidence-labelled compression AFTER detailed national demand projection.

Groups describe space/evidence; cluster_id remains an economically homogeneous
subload consumed by the existing planner. Three relations are kept apart:

* accounting: every source node maps to exactly one group or pool, and the
  annual demand components are conserved nationally, by state and by state/ISO;
* physical grouping: only nodes with a complete utility + BA identity and
  service-territory evidence merge into territory-proxy groups; nodes that share
  a balancing authority but not a utility merge into weaker BA-proxy groups;
  every other located node stays a single-facility unit;
* SMR supply eligibility: each evidence class (``EVIDENCE_CLASSES``) opens only
  the delivery tiers its evidence supports. Deterministic tiers hold under every
  candidate identity of the unit; scenario tiers exist only under one sampled
  candidate identity. Which classes may carry SMR edges, whether identity
  scenarios are sampled and what share of the unannounced regional residual may
  be SMR-served are run-time choices in ``model.smr_eligibility``.

Unknown electrical identities are pooled for accounting only, never asserted to
share a physical connection. Project events, macro reconciliation and input
cleaning remain upstream.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from smr_dc_learning.datacenters.geo import haversine_km
from smr_dc_learning.integrated.geo import to_albers
from smr_dc_learning.integrated.group_geometry import constrained_groups, enclosing_geometry

DEFAULTS = dict(core_radius_km=50., max_radius_km=100., max_pairwise_km=200.,
                screening_start_year=2035, screening_end_year=2050, sustained_years=5,
                background_below_avg_mw=50., watchlist_min_avg_mw=75.,
                explicit_min_avg_mw=100., standalone_min_avg_mw=150.,
                priority_min_avg_mw=300., large_group_audit_mw=900.,
                pool_single_units_below_nominal_mw=0.,   # national_demand.yaml sets 50; 0 = no size pooling
                merge_reachability_km=0.)                # national_demand.yaml sets 100 (T2 reach); 0 = geometry-only merging
# Exact identities, not rounded price tolerances or weighted average economics.
ECONOMIC_COLUMNS = ["state", "iso", "region", "tier", "series_id", "outside_price_usd_per_mwh",
                    "outside_price_basis", "outside_price_dollar_year", "clean_firm_requirement",
                    "retail_industrial_usd_per_mwh", "latency_class", "migration_elasticity_case"]
# Evidence class -> SMR supply paths. ``deterministic`` tiers hold under every candidate identity
# of the unit (intersection); ``scenario`` tiers hold only under one sampled candidate identity
# (union, activated by model.smr_eligibility.identity_scenarios: sample in nonzero MC draws).
# Regional residual units carry a state x BA identity and open T2/T3 by state membership only
# for the configured regional_residual_share; they never open a private wire (T1).
EVIDENCE_CLASSES = {
    "territory_proxy": dict(deterministic="T1|T2|T3", scenario="", prefix="DG-", tier="medium_territory_proxy",
                            interpretation="conditional_common_service_territory_not_verified_connection"),
    "ba_proxy": dict(deterministic="T1|T2|T3", scenario="", prefix="BG-", tier="low_common_balancing_authority_proxy",
                     interpretation="shared_balancing_authority_utility_unresolved_no_common_connection_claim"),
    "iso_proxy": dict(deterministic="T1|T3", scenario="T2", prefix="SU-", tier="low_common_iso_proxy",
                      interpretation="single_facility_precise_location_candidates_share_one_iso_which_only_occurs_outside_organised_markets_so_effectively_T1"),
    "location_only": dict(deterministic="T1", scenario="T2|T3", prefix="SU-", tier="location_only_precise_point",
                          interpretation="single_facility_precise_location_electrical_identity_ambiguous"),
    "ba_area": dict(deterministic="T2|T3", scenario="", prefix="SU-", tier="low_common_balancing_authority_area_proxy",
                    interpretation="city_centroid_plausible_area_shares_one_ba_no_private_wire_small_units_may_merge_as_multi_buyer_group"),
    "iso_area": dict(deterministic="T3", scenario="T2", prefix="SU-", tier="low_common_iso_area_proxy",
                     interpretation="city_centroid_plausible_area_shares_one_iso_which_only_occurs_outside_organised_markets_so_no_deterministic_tier"),
    "area_scenario": dict(deterministic="", scenario="T2|T3", prefix="SU-", tier="location_and_identity_ambiguous",
                          interpretation="city_centroid_plausible_area_multiple_ba_and_iso_identity_scenario_only"),
    "regional_residual": dict(deterministic="T2|T3", scenario="", prefix="RR-", tier="regional_allocation_scenario",
                              interpretation="unannounced_residual_state_ba_unit_scenario_share_only_no_private_wire"),
    "background_pool": dict(deterministic="", scenario="", prefix="BP-", tier="below_screening_reach",
                            interpretation="single_units_whose_nominal_envelope_cannot_reach_the_standalone_screen_pooled_for_accounting_only"),
    "unresolved": dict(deterministic="", scenario="", prefix="POOL-", tier="low_or_unknown",
                       interpretation="accounting_only_no_common_delivery_claim"),
}
DEFAULT_EVIDENCE_CLASSES = ("territory_proxy", "ba_proxy", "iso_proxy", "location_only", "ba_area", "iso_area")
ACCOUNTING_KINDS = ("unresolved", "background_pool")
GEOMETRIC_KINDS = ("territory_proxy", "ba_proxy", "iso_proxy", "location_only")
AREA_KINDS = ("ba_area", "iso_area", "area_scenario")
SINGLE_KINDS = ("iso_proxy", "location_only", "ba_area", "iso_area", "area_scenario")
#: Multi-buyer aggregation: small city-centroid units that the size floor alone would pool merge, when they
#: share a BA, into one grid-delivered (T2/T3) buyer group; units that clear the floor keep their own single-unit groups.
BUYER_AREA_KINDS = ("ba_area",)
MULTI_BUYER_REASON = "small_city_centroid_units_sharing_one_ba_merged_as_multi_buyer_group"
BA_KINDS = ("territory_proxy", "ba_proxy", "ba_area", "regional_residual")
ASSIGNMENT_REASONS = {
    "territory_proxy": "same_territory_identity_bounded_member_support",
    "ba_proxy": "shared_balancing_authority_bounded_member_support_utility_unresolved",
    "iso_proxy": "single_facility_precise_location_candidates_share_one_iso",
    "location_only": "single_facility_precise_location_identity_ambiguous",
    "ba_area": "single_facility_city_centroid_plausible_area_shares_one_ba",
    "iso_area": "single_facility_city_centroid_plausible_area_shares_one_iso",
    "area_scenario": "single_facility_city_centroid_plausible_area_identity_ambiguous",
    "regional_residual": "separate_hypothetical_regional_residual",
    "background_pool": "single_unit_nominal_envelope_below_screening_reach_pooled_for_accounting",
    "unresolved": "missing_or_ambiguous_electrical_evidence_accounting_only",
}

#: Organised markets: the only places where the same-ISO tier (T3) exists (edges.build_delivery_edges).
ORGANISED_MARKETS = frozenset({"PJM", "MISO", "ERCOT", "CAISO", "SPP", "NYISO", "ISONE"})


def effective_tiers(tiers, markets) -> str:
    """The tiers of an evidence class that a unit can actually hold.

    T3 (same-ISO sleeved PPA) exists only inside an organised market. Every organised market is one balancing
    authority, so an ISO-level identity (candidates that differ in BA but share an ISO) only arises in the non-market
    regions: the class-level T3 of iso_proxy / iso_area, and of any other unit outside a market, is not a path.
    ``markets``: the unit's ISO for deterministic tiers, its candidate ISOs for identity-scenario tiers."""
    kept = [tier for tier in str(tiers or "").split("|") if tier]
    if "T3" in kept and not {m for m in markets if isinstance(m, str)} & ORGANISED_MARKETS:
        kept.remove("T3")
    return "|".join(kept)


def _options(cfg):
    opt = dict(DEFAULTS, **cfg.get("demand", {}).get("grouping", {}))
    if not 0 < float(opt["core_radius_km"]) <= float(opt["max_radius_km"]) <= 100:
        raise ValueError("grouping requires 0 < core_radius_km <= max_radius_km <= 100; 150 km needs additional electrical evidence")
    if not 0 < float(opt["max_pairwise_km"]) <= 2 * float(opt["max_radius_km"]):
        raise ValueError("grouping max_pairwise_km must be positive and <= twice max_radius_km")
    if int(opt["sustained_years"]) < 1 or int(opt["screening_end_year"]) < int(opt["screening_start_year"]):
        raise ValueError("invalid grouping screening years")
    for key in ("explicit_min_avg_mw", "standalone_min_avg_mw", "watchlist_min_avg_mw", "background_below_avg_mw",
                "pool_single_units_below_nominal_mw"):
        if not np.isfinite(opt[key]) or opt[key] < 0:
            raise ValueError(f"invalid grouping {key}")
    if float(opt["pool_single_units_below_nominal_mw"]) > float(opt["standalone_min_avg_mw"]):
        raise ValueError("pool_single_units_below_nominal_mw must not exceed the standalone screening threshold")
    if not np.isfinite(opt["merge_reachability_km"]) or float(opt["merge_reachability_km"]) < 0:
        raise ValueError("grouping merge_reachability_km must be finite and nonnegative (0 disables the check)")
    return opt


class ReachabilityUniverse:
    """Candidate supply points (siting patch centroids and plant sites) for the merge reachability check.

    ``reachable(lat, lon)`` is true when at least one universe point lies within ``reach_km`` (great-circle)
    of every listed member, i.e. one supply point could serve the whole group at the T2 distance. Any such
    point is within ``reach_km`` of the members' enclosing center (distance to a fixed point is convex), so
    the planar search around that center (with slack) is a superset and the exact haversine check decides.
    The universe is the same patch set the candidate build shortlists from, not a claim of siting feasibility.
    """

    def __init__(self, lat, lon, reach_km: float, inputs: dict[str, str] | None = None):
        from scipy.spatial import cKDTree
        self.lat, self.lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        self.reach_km = float(reach_km)
        if not np.isfinite(self.reach_km) or self.reach_km <= 0:
            raise ValueError("reach_km must be finite and positive")
        if not len(self.lat) or len(self.lat) != len(self.lon):
            raise ValueError("reachability universe needs matching nonempty coordinates")
        x, y = to_albers(self.lon, self.lat)
        self._tree = cKDTree(np.column_stack([x, y]))
        self.inputs = dict(inputs or {})

    def __len__(self):
        return len(self.lat)

    def __call__(self, lat, lon) -> bool:
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        shape = enclosing_geometry(lat, lon)
        if shape["enclosing_radius_km"] > self.reach_km + 1e-6:
            return False
        cx, cy = to_albers([shape["center_lon"]], [shape["center_lat"]])
        index = self._tree.query_ball_point([float(cx[0]), float(cy[0])], r=self.reach_km * 1000.0 * 1.05)
        if not len(index):
            return False
        index = np.asarray(index, dtype=int)
        d = haversine_km(self.lat[index][:, None], self.lon[index][:, None], lat[None, :], lon[None, :])
        return bool((np.asarray(d).max(axis=1) <= self.reach_km + 1e-6).any())


def load_reachability_universe(root, cfg) -> ReachabilityUniverse | None:
    """Universe for ``grouping.merge_reachability_km``: the supply points of the central siting scenario
    (``candidates.patches.scenario``): its patches feasible for the main archetype footprint within the transmission
    distance the candidate build applies, plus the plant sites that scenario admits, either directly or because their
    cell is excluded only as built-on land (the plant-land rule of ``candidates.resolve_scenario_land``). Other siting
    scenarios are not protected: a merge reachable in the central scenario may not be in a stricter one.
    Returns None when the check is disabled."""
    from pathlib import Path

    import rasterio

    from smr_dc_learning.integrated import candidates
    from smr_dc_learning.integrated.geo import to_wgs84
    from smr_dc_learning.siting.scenarios import load_scenarios

    reach_km = float(_options(cfg)["merge_reachability_km"])
    if reach_km <= 0:
        return None
    root = Path(root)
    ccfg = cfg["candidates"]
    pc, fs = ccfg["patches"], ccfg["footprint_scenario"]
    scenario = pc["scenario"]
    siting_dir = cfg["inputs"]["siting_dir"]
    feasible = [f"feasible__{a}__{fs}" for a in pc["min_feasible_archetypes"]]
    inputs = {}
    path = f"{siting_dir}/patches/patches_{scenario}.parquet"
    df = pd.read_parquet(root / path, columns=["x", "y", "dist_tx_ge230kv", *feasible])
    df = df[df[feasible].any(axis=1) & (df.dist_tx_ge230kv <= float(pc["max_dist_tx_ge230kv_km"]) * 1000.0)]
    inputs[f"reachability_patches_{scenario}"] = path
    plants_path = f"{siting_dir}/layers/plants_eia860_2024.csv"
    plants = candidates.plant_sites(pd.read_csv(root / plants_path), ccfg)
    inputs["reachability_plants"] = plants_path
    status_path = f"{siting_dir}/scenarios/status_{scenario}.tif"
    with rasterio.open(root / status_path) as src:
        status = np.array([int(v[0]) for v in src.sample(list(zip(plants.x_albers, plants.y_albers, strict=True)))])
    inputs[f"reachability_status_{scenario}"] = status_path
    admitted = status == 0
    plant_land = ccfg.get("plant_land_scenario", candidates.PLANT_LAND_SCENARIO)
    if plant_land:
        config = root / "siting/config/scenarios.yaml"
        admitted |= candidates.brownfield_only_exclusion(
            plants, root / siting_dir, scenario, candidates.plant_relaxed_rules(plant_land, config, ccfg), load_scenarios(config))
        inputs[f"reachability_exclbits_{scenario}"] = f"{siting_dir}/scenarios/exclbits_{scenario}.tif"
        inputs["reachability_siting_scenarios"] = "siting/config/scenarios.yaml"
    xs = np.concatenate([df.x.to_numpy(dtype=float), plants.x_albers.to_numpy(dtype=float)[admitted]])
    ys = np.concatenate([df.y.to_numpy(dtype=float), plants.y_albers.to_numpy(dtype=float)[admitted]])
    xy = np.unique(np.column_stack([xs, ys]), axis=0)
    lon, lat = to_wgs84(xy[:, 0], xy[:, 1])
    return ReachabilityUniverse(lat, lon, reach_km, inputs=inputs)


def _token(value):
    return None if pd.isna(value) else (value.item() if isinstance(value, np.generic) else value)


def _id(prefix, values):
    return prefix + hashlib.sha256(json.dumps([_token(v) for v in values], sort_keys=True).encode()).hexdigest()[:16]


def _present(value):
    return pd.notna(value) and str(value).strip().lower() not in {"", "unknown", "none", "nan", "not available", "n/a", "null"}


def _physical(row):
    evidence = set(str(row.get("geographic_evidence", "")).split("|"))
    return (bool(row.get("model_eligible", False)) and not bool(row.get("is_synthetic", False))
            and evidence <= {"facility_polygon", "production_identity_match"}
            and all(_present(row.get(c)) for c in ("utility", "balancing_authority", "receiving_node_id")))


def eligibility_options(cfg):
    """Run-time SMR eligibility choices (model.smr_eligibility), validated once for build and run."""
    raw = cfg.get("model", {}).get("smr_eligibility", {}) or {}
    classes = list(raw.get("evidence_classes", DEFAULT_EVIDENCE_CLASSES))
    unknown = set(classes) - set(EVIDENCE_CLASSES)
    if unknown or set(classes) & set(ACCOUNTING_KINDS) or not classes:
        raise ValueError(f"smr_eligibility.evidence_classes must be a nonempty subset of {sorted(set(EVIDENCE_CLASSES) - set(ACCOUNTING_KINDS))}; got {classes}")
    share = float(raw.get("regional_residual_share", 0.0))
    if not np.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("smr_eligibility.regional_residual_share must lie in [0, 1]")
    mode = str(raw.get("identity_scenarios", "none"))
    if mode not in {"none", "sample"}:
        raise ValueError("smr_eligibility.identity_scenarios must be none or sample")
    return dict(classes=set(classes), regional_residual_share=share, identity_scenarios=mode)


def _location_precision(row):
    value = row.get("location_precision")
    if _present(value):
        return str(value)
    evidence = set(str(row.get("geographic_evidence", "")).split("|"))
    if bool(row.get("is_synthetic", False)) or "regional_proxy" in evidence:
        return "regional"
    if "centroid_only" in evidence:
        return "centroid"
    return "precise" if pd.notna(row.get("lat")) and pd.notna(row.get("lon")) else "none"


def _identity_level(row):
    value = row.get("identity_level")
    if _present(value):
        return str(value)
    if _present(row.get("utility")) and _present(row.get("balancing_authority")):
        return "utility_ba"
    if _present(row.get("balancing_authority")):
        return "ba"
    return "utility" if _present(row.get("utility")) else "none"


def classify_evidence(row):
    """Evidence class of one source node; the only place a node's SMR paths are decided."""
    if bool(row.get("is_synthetic", False)):
        return "regional_residual"
    if not bool(row.get("model_eligible", False)):
        return "unresolved"
    if _physical(row):
        return "territory_proxy"
    precision, level = _location_precision(row), _identity_level(row)
    if precision == "precise":
        return {"ba": "ba_proxy", "iso": "iso_proxy"}.get(level, "location_only")
    if precision == "centroid":
        return {"ba": "ba_area", "iso": "iso_area"}.get(level, "area_scenario")
    return "unresolved"


def _tokens(values):
    return sorted({token for value in values if _present(value) for token in str(value).split("|") if token})


def build_demand_groups(panel, members, cohorts, cfg, reach=None):
    """Build fixed group/subload membership; never aggregate uncertain project events.

    ``reach``: a :class:`ReachabilityUniverse` (``load_reachability_universe``) when
    ``grouping.merge_reachability_km`` is positive; merges that would leave a group
    without any supply point within that distance of all its members are refused."""
    opt = _options(cfg)
    reach_km = float(opt["merge_reachability_km"])
    if reach_km > 0 and reach is None:
        raise ValueError("grouping.merge_reachability_km is positive: pass the reachability universe (load_reachability_universe)")
    if reach is not None and abs(float(reach.reach_km) - reach_km) > 1e-9:
        raise ValueError("reachability universe reach_km differs from grouping.merge_reachability_km")
    reachable = reach if reach_km > 0 else None
    area_radius = float(cfg.get("demand", {}).get("inventory", {}).get("identity_candidates", {}).get("centroid_area_radius_km", 25.0))
    attrs = panel.sort_values(["cluster_id", "year"]).drop_duplicates("cluster_id").set_index("cluster_id")
    if attrs.index.hasnans or not members.facility_id.is_unique:
        raise ValueError("group mapping requires unique facility and nonmissing cluster identities")
    supports = {}
    for cid, a in attrs.iterrows():
        part = members[members.cluster_id.eq(cid)]
        part = part[part.lat.notna() & part.lon.notna()]
        supports[cid] = (part.lat.to_numpy(float), part.lon.to_numpy(float)) if len(part) else (
            np.array([float(a.lat)]), np.array([float(a.lon)]))
    kinds = attrs.apply(classify_evidence, axis=1)
    source_kinds = kinds.copy()
    # Single-facility units whose sustained nominal envelope (stock + full announced load + residual)
    # cannot reach the standalone screen under any contract case are pooled for accounting only.
    # This is a size compression, not an evidence judgement; the unit's class is kept in the mapping.
    floor = float(opt["pool_single_units_below_nominal_mw"])
    if floor > 0:
        single = attrs.index[kinds.isin(SINGLE_KINDS)]
        envelope = panel[panel.cluster_id.isin(single)].groupby("cluster_id")
        small = [cid for cid, part in envelope if _sustained(part.year, part.demand_nominal_mw, opt)[0] < floor]
        kinds.loc[small] = "background_pool"
    batches = []
    # Receiving IDs already carry state, ISO, utility and BA. Repeat attributes
    # in the partition to fail closed on externally supplied identity collisions.
    partition = ["receiving_node_id", "state", "iso", "utility", "balancing_authority"]
    for _, part in attrs[kinds.eq("territory_proxy")].groupby(partition, dropna=False, sort=True):
        for ids in constrained_groups({cid: supports[cid] for cid in part.index},
                                     max_radius_km=float(opt["max_radius_km"]),
                                     max_pairwise_km=float(opt["max_pairwise_km"]),
                                     core_radius_km=float(opt["core_radius_km"]), reachable=reachable):
            batches.append(("territory_proxy", sorted(ids)))
    # Shared balancing authority without a utility: a weaker, separately labelled proxy group.
    # These never merge with territory-proxy groups, so the strict groups stay reproducible.
    for _, part in attrs[kinds.eq("ba_proxy")].groupby(["state", "iso", "balancing_authority"], dropna=False, sort=True):
        for ids in constrained_groups({cid: supports[cid] for cid in part.index},
                                     max_radius_km=float(opt["max_radius_km"]),
                                     max_pairwise_km=float(opt["max_pairwise_km"]),
                                     core_radius_km=float(opt["core_radius_km"]), reachable=reachable):
            batches.append(("ba_proxy", sorted(ids)))
    # Multi-buyer aggregation: the small city-centroid units the size floor pools may, when they share a
    # balancing authority, buy SMR power together through the grid (T2/T3, never a private wire). Only pooled units
    # merge, and only with each other: a unit that clears the floor keeps its own group and every site it reaches on
    # its own. They merge under the caps of the physical groups on their centroids; the reachability guard subtracts the
    # plausible-location radius the T2 bound of a centroid adds. A merged group that still cannot clear the floor, or a
    # unit without a partner, stays pooled.
    buyers = set()
    if floor > 0:
        area_reach = (ReachabilityUniverse(reach.lat, reach.lon, reach_km - area_radius, inputs=reach.inputs)
                      if reachable is not None and reach_km > area_radius else None)
        pooled = attrs[source_kinds.isin(BUYER_AREA_KINDS) & kinds.eq("background_pool")]
        for _, part in pooled.groupby(["state", "iso", "balancing_authority"], dropna=False, sort=True):
            for ids in constrained_groups({cid: supports[cid] for cid in part.index},
                                         max_radius_km=float(opt["max_radius_km"]),
                                         max_pairwise_km=float(opt["max_pairwise_km"]),
                                         core_radius_km=float(opt["core_radius_km"]), reachable=area_reach):
                ids = sorted(ids)
                envelope = panel[panel.cluster_id.isin(ids)].groupby("year").demand_nominal_mw.sum()
                if len(ids) < 2 or _sustained(envelope.index, envelope.to_numpy(), opt)[0] < floor:
                    continue
                kinds.loc[ids] = "multi_buyer"        # out of the pool; not a single unit either
                buyers.update(ids)
                batches.append(("ba_area", ids))
    # Single-facility supply units: no merging without a shared identity or a precise location.
    for kind in SINGLE_KINDS:
        batches.extend((kind, [cid]) for cid in attrs.index[kinds.eq(kind)])
    # These are accounting regions, NOT geographic circles or electrical cells.
    for kind in ACCOUNTING_KINDS:
        for _key, part in attrs[kinds.eq(kind)].groupby(["state", "iso", "region"], dropna=False, sort=True):
            batches.append((kind, sorted(part.index)))
    # One residual unit per state x BA (or per state when no BA split was built).
    for _key, part in attrs[kinds.eq("regional_residual")].groupby(["state", "iso", "region", "balancing_authority"], dropna=False, sort=True):
        batches.append(("regional_residual", sorted(part.index)))
    if sum(len(ids) for _kind, ids in batches) != len(attrs):
        raise ValueError("every source node must belong to exactly one evidence batch")
    group_rows, maps, subloads = [], [], []
    for kind, ids in sorted(batches, key=lambda pair: (pair[0], pair[1])):
        part = attrs.loc[ids]
        first = part.iloc[0]
        spec = EVIDENCE_CLASSES[kind]
        gid = _id(spec["prefix"], ids)
        located = members[members.cluster_id.isin(ids)]
        eligible = kind not in ACCOUNTING_KINDS
        if kind in GEOMETRIC_KINDS:
            lat = np.concatenate([supports[cid][0] for cid in ids])
            lon = np.concatenate([supports[cid][1] for cid in ids])
            geometry = enclosing_geometry(lat, lon)
            radius = geometry["enclosing_radius_km"]
            radius_tier = "core" if radius <= float(opt["core_radius_km"]) + 1e-7 else "normal"
        elif kind in BUYER_AREA_KINDS and len(ids) > 1:
            # A multi-buyer group: city centroids are not facility points, so the member bound is the enclosing circle
            # of the centroids widened by the plausible-location radius.
            lat = np.concatenate([supports[cid][0] for cid in ids])
            lon = np.concatenate([supports[cid][1] for cid in ids])
            shape = enclosing_geometry(lat, lon)
            geometry = dict(shape, enclosing_radius_km=shape["enclosing_radius_km"] + area_radius,
                            representative_radius_km=shape["representative_radius_km"] + area_radius,
                            max_pairwise_distance_km=shape["max_pairwise_distance_km"] + 2 * area_radius)
            radius, radius_tier = geometry["enclosing_radius_km"], "plausible_area"
        elif kind in AREA_KINDS:
            # A city centroid is not a facility point: the plausible-location circle is the member bound.
            geometry = dict(center_lat=float(first.lat), center_lon=float(first.lon), enclosing_radius_km=area_radius,
                            representative_lat=float(first.lat), representative_lon=float(first.lon),
                            representative_radius_km=area_radius, max_pairwise_distance_km=np.nan)
            radius, radius_tier = area_radius, "plausible_area"
        else:
            geometry = dict(center_lat=float(first.lat), center_lon=float(first.lon),
                            enclosing_radius_km=np.nan, representative_lat=float(first.lat),
                            representative_lon=float(first.lon), representative_radius_km=np.nan,
                            max_pairwise_distance_km=np.nan)
            radius, radius_tier = 0., "not_applicable"
        ba = _token(first.get("balancing_authority")) if kind in BA_KINDS and _present(first.get("balancing_authority")) else None
        if kind == "territory_proxy":
            cell = first.receiving_node_id
        elif kind in ("ba_proxy", "ba_area"):
            cell = f"BA:{first.state}:{first.iso}:{ba}"
        elif kind in ("iso_proxy", "iso_area"):
            cell = f"ISO:{first.state}:{first.iso}"
        elif kind == "regional_residual":
            cell = f"RR:{first.state}:{ba or first.iso}"
        else:
            cell = None
        node_id = cell if kind == "territory_proxy" else ("ACCOUNTING:" + gid if kind in ACCOUNTING_KINDS else gid)
        candidates = _tokens(part.get("identity_candidates", pd.Series(dtype=object)))
        candidate_isos = _tokens(part.get("candidate_isos", pd.Series(dtype=object)))
        row = dict(demand_group_id=gid, group_kind=kind, electrical_cell_id=cell,
                   electrical_evidence_tier=spec["tier"], evidence_interpretation=spec["interpretation"],
                   smr_tiers_deterministic=effective_tiers(spec["deterministic"], {first.iso}),
                   smr_tiers_scenario=effective_tiers(spec["scenario"], set(candidate_isos)),
                   location_precision=_location_precision(first), identity_level=_identity_level(first),
                   identity_candidates="|".join(candidates) or None,
                   candidate_balancing_authorities="|".join(_tokens(part.get("candidate_balancing_authorities", pd.Series(dtype=object)))) or None,
                   candidate_isos="|".join(candidate_isos) or None,
                   n_identity_candidates=len(candidates),
                   source_evidence_classes="|".join(sorted(set(source_kinds.loc[ids]))),
                   model_eligible=eligible, n_source_nodes=len(ids), n_members=len(located),
                   n_eligible_members=int((~located.excluded.astype(bool)).sum()) if "excluded" in located else len(located),
                   state=first.state, iso=first.iso, region=first.region,
                   utility=first.get("utility") if kind == "territory_proxy" else None,
                   balancing_authority=ba, radius_tier=radius_tier, **geometry)
        group_rows.append(row)
        economic = [c for c in ECONOMIC_COLUMNS if c in part]
        for _key, sub in part.groupby(economic, dropna=False, sort=True):
            source_ids = sorted(sub.index)
            sid = _id(gid + "-L", source_ids)
            a = sub.iloc[0].to_dict()
            for k in list(a):
                if k == "year" or (k.endswith("_mw") and (k.startswith("demand_") or k == "existing_load_base_mw")):
                    del a[k]
            for column in ("operator", "operator_class", "evidence_tier", "status_mix"):
                if column in sub:
                    a[column] = "|".join(sorted(set(sub[column].dropna().astype(str))))
            for column in ("first_service_year",):
                if column in sub:
                    a[column] = sub[column].min()
            if "last_full_load_year" in sub:
                a["last_full_load_year"] = sub.last_full_load_year.max()
            if "median_service_year" in sub:
                a["median_service_year"] = float(sub.median_service_year.median()) if sub.median_service_year.notna().any() else np.nan
            if kind == "territory_proxy":
                evidence = "facility_polygon|production_identity_match"
            elif kind in ACCOUNTING_KINDS:
                evidence = "accounting_pool"
            elif kind == "regional_residual":
                evidence = "regional_proxy"
            else:
                evidence = "|".join(_tokens(sub.get("geographic_evidence", pd.Series(dtype=object)))) or "unknown"
            a.update(cluster_id=sid, demand_group_id=gid, group_kind=kind,
                     electrical_cell_id=cell, electrical_evidence_tier=spec["tier"],
                     smr_tiers_deterministic=effective_tiers(spec["deterministic"], {a.get("iso")}),
                     smr_tiers_scenario=row["smr_tiers_scenario"],
                     location_precision=row["location_precision"], identity_level=row["identity_level"],
                     identity_candidates=row["identity_candidates"],
                     candidate_balancing_authorities=row["candidate_balancing_authorities"],
                     candidate_isos=row["candidate_isos"], n_identity_candidates=row["n_identity_candidates"],
                     model_eligible=eligible, is_synthetic=kind == "regional_residual",
                     utility=row["utility"], balancing_authority=ba,
                     receiving_node_id=node_id, grid_node_id=node_id,
                     spatial_cluster_id=gid, lat=geometry["center_lat"], lon=geometry["center_lon"],
                     member_radius_km=radius, geographic_evidence=evidence,
                     fibre_access_score=float(sub.fibre_access_score.min()) if eligible and "fibre_access_score" in sub else 0.,
                     n_source_nodes=len(sub), n_members=int(members.cluster_id.isin(source_ids).sum()))
            a["x_albers"], a["y_albers"] = (float(v) for v in to_albers(a["lon"], a["lat"]))
            subloads.append(a)
            maps.extend(dict(source_cluster_id=cid, cluster_id=sid, demand_group_id=gid,
                             source_evidence_class=source_kinds.loc[cid]) for cid in source_ids)
    mapping = pd.DataFrame(maps).sort_values("source_cluster_id").reset_index(drop=True)
    groups = pd.DataFrame(group_rows).sort_values("demand_group_id").reset_index(drop=True)
    subs = pd.DataFrame(subloads).sort_values("cluster_id").reset_index(drop=True)
    audited = members.rename(columns={"cluster_id": "source_cluster_id"}).merge(mapping, on="source_cluster_id", how="left", validate="many_to_one")
    audited = audited.merge(groups[["demand_group_id", "electrical_cell_id", "electrical_evidence_tier", "group_kind",
                                   "smr_tiers_deterministic", "smr_tiers_scenario",
                                   "center_lat", "center_lon", "enclosing_radius_km", "max_pairwise_distance_km", "radius_tier"]],
                            on="demand_group_id", how="left", validate="many_to_one")
    audited["assigned_group_id"] = audited.demand_group_id
    audited["distance_to_group_center_km"] = haversine_km(audited.lat, audited.lon, audited.center_lat, audited.center_lon)
    audited["assignment_reason"] = audited.group_kind.map(ASSIGNMENT_REASONS).where(audited.demand_group_id.notna(), "unlocated_retained_in_source_coverage")
    audited.loc[audited.source_cluster_id.isin(buyers), "assignment_reason"] = MULTI_BUYER_REASON
    # Nearest alternative is diagnostic, not a claim that greedy merging is optimal.
    alternatives = groups[groups.group_kind.isin(["territory_proxy", "ba_proxy"])]
    alt_by_source = {}
    index = groups.set_index("demand_group_id")
    for r in mapping.itertuples():
        a = attrs.loc[r.source_cluster_id]
        others = alternatives[alternatives.demand_group_id.ne(r.demand_group_id)]
        if others.empty:
            alt_by_source[r.source_cluster_id] = (None, "no_other_physical_group")
            continue
        distances = np.asarray(haversine_km(float(a.lat), float(a.lon), others.center_lat, others.center_lon))
        near = others.iloc[int(np.argmin(distances))]
        own = index.loc[r.demand_group_id]
        if own.group_kind in ACCOUNTING_KINDS:
            reason = "electrical_evidence_unresolved" if own.group_kind == "unresolved" else "below_screening_reach_pooled"
        elif own.group_kind in ("territory_proxy", "ba_proxy"):
            reason = "different_electrical_cell" if own.electrical_cell_id != near.electrical_cell_id else "bounded_agglomeration_partition"
        else:
            reason = "single_facility_unit_" + str(own.group_kind)
        alt_by_source[r.source_cluster_id] = (near.demand_group_id, reason)
    audited["nearest_rejected_group_id"] = audited.source_cluster_id.map(lambda cid: alt_by_source.get(cid, (None, None))[0])
    audited["rejection_reason"] = audited.source_cluster_id.map(lambda cid: alt_by_source.get(cid, (None, "unlocated"))[1])
    return dict(mapping=mapping, groups=groups, members=audited, subloads=subs)


def _unlocked_existing(panel, cohorts, cfg):
    t = cfg.get("model", {}).get("existing_load_turnover", {})
    case = t.get("case", "open")
    start = int(cfg.get("model", {}).get("start_year", 2030))
    if case in {"open", "new_only", "gradual"}:
        fraction = 1. if case == "open" else 0. if case == "new_only" else np.clip((panel.year - start + 1) / max(int(t.get("turnover_years", 10)), 1), 0, 1)
        return panel.demand_existing_mw * fraction
    if case not in {"cohort", "evidence"}:
        raise ValueError(f"unknown existing_load_turnover case {case}")
    result = pd.Series(0., index=panel.index)
    if cohorts is None or cohorts.empty:
        if panel.demand_existing_mw.max() > 1e-6:
            raise ValueError("group candidate screening requires stock supply cohorts")
        return result
    for cid, part in cohorts.groupby("cluster_id"):
        mask = panel.cluster_id.eq(cid)
        total = float(part.load_mw.sum())
        for q in part.to_dict("records"):
            available = int(q["available_from_year"])
            if pd.notna(q["contract_end_year"]):
                unlock = max(available, int(q["contract_end_year"]))
            else:
                contract = q.get("contract_case")
                if not _present(contract):
                    contract = t.get("unknown_contract_case")
                if contract == "open":
                    unlock = available
                elif contract == "locked":
                    unlock = 10**9
                elif contract == "turnover":
                    n = q.get("turnover_years", t.get("turnover_years"))
                    if n is None or not np.isfinite(n) or n <= 0:
                        raise ValueError("turnover screening requires positive turnover_years")
                    unlock = max(available, start) + int(n)
                else:
                    raise ValueError("unknown contract requires explicit locked/open/turnover case")
            if total > 0:
                result.loc[mask] += panel.loc[mask, "demand_existing_mw"] * (float(q["load_mw"]) / total) * panel.loc[mask, "year"].ge(unlock)
    return result


def _sustained(years, values, opt):
    series = pd.Series(np.asarray(values), index=np.asarray(years, dtype=int))
    full = series.reindex(range(int(opt["screening_start_year"]), int(opt["screening_end_year"]) + 1))
    rolling = full.rolling(int(opt["sustained_years"]), min_periods=int(opt["sustained_years"])).min()
    if not rolling.notna().any():
        return 0., None
    end = int(rolling.idxmax())
    return float(rolling.loc[end]), end - int(opt["sustained_years"]) + 1


def _aggregate_cohorts(cohorts, lookup):
    if cohorts is None:
        return None
    out = cohorts.copy()
    out["cluster_id"] = out.cluster_id.map(lookup)
    if out.cluster_id.isna().any():
        raise ValueError("cohort source missing in group mapping")
    keys = [c for c in out if c not in {"cohort_id", "load_mw"}]
    out = out.groupby(keys, dropna=False, as_index=False).load_mw.sum()
    out["cohort_id"] = [_id("COHORT-", row) for row in out[keys].itertuples(index=False, name=None)]
    return out


def validate_group_model_overrides(model, ledger, subloads):
    """Never silently discard constraints keyed by detailed IDs after compression."""
    removed = set(ledger.cluster_id) - set(subloads.cluster_id)
    if "receiving_node_id" in ledger:
        removed |= set(ledger.receiving_node_id.dropna()) - set(subloads.receiving_node_id.dropna())

    def check(value, path):
        if not isinstance(value, dict):
            return
        invalid = removed.intersection(value)
        if invalid:
            raise ValueError(f"grouped demand cannot discard source-specific model overrides at {path}: {sorted(invalid)[:3]}; remap constraints explicitly to group/subload IDs or disable grouping")
        for key, child in value.items():
            check(child, f"{path}.{key}")

    check(model, "model")
    supply = model.get("supply_paths", {})
    from smr_dc_learning.integrated.supply_paths import CAPACITY_ALLOCATIONS
    if supply.get("enabled") and supply.get("capacity_allocation") not in CAPACITY_ALLOCATIONS:
        raise ValueError(f"grouped supply_paths requires a national capacity_allocation ({', '.join(CAPACITY_ALLOCATIONS)}); "
                         "scalar per-source build caps need explicit additive remapping")
    for name, technology in supply.get("technologies", {}).items():
        if float(technology.get("existing_capacity_mw", 0)) != 0:
            raise ValueError(f"grouped demand requires explicit additive remapping of {name}.existing_capacity_mw")
    adequacy = model.get("adequacy_states", {})
    for key in ("backup_cap_mw_per_cluster", "outside_capacity_mw_per_cluster"):
        if adequacy.get(key) is not None:
            raise ValueError(f"grouped demand requires explicit additive remapping of {key}; use demand-proportional capacity factors")
    for key in ("receiving_node_capacity_mw", "receiving_spare_capacity_mw", "receiving_available_year"):
        if key in ledger and ledger[key].notna().any():
            raise ValueError(f"grouped demand requires explicit member constraints for {key}")


def _validate_stock_profiles(detail):
    """Cohort shares can be summed only when source stock survival paths agree."""
    positive = detail[detail.demand_existing_mw.gt(0)]
    if positive.empty:
        return
    base = positive.sort_values("year").drop_duplicates("source_cluster_id").set_index("source_cluster_id").demand_existing_mw
    stock = detail[detail.source_cluster_id.isin(base.index)].copy()
    stock["_profile"] = stock.demand_existing_mw / stock.source_cluster_id.map(base)
    ranges = stock.groupby(["cluster_id", "year"])._profile.agg(["min", "max"])
    if ((ranges["max"] - ranges["min"]).abs() > 1e-10).any():
        raise ValueError("heterogeneous stock survival profiles within grouped subload; preserve source cohorts with finer subloads")


def aggregate_grouped_demand(panel, cohorts, prices, mapping, subloads, groups, cfg):
    """Reapply fixed membership after a national baseline or project-event draw.

    ``model.smr_eligibility`` decides which evidence classes may become SMR
    candidates and what share of the unannounced residual counts as serviceable
    (the same share ModelData applies to SMR-servable new load). Accounting
    demand is never changed by these choices.
    """
    opt = _options(cfg)
    elig = eligibility_options(cfg)
    if mapping.source_cluster_id.duplicated().any() or set(panel.cluster_id) != set(mapping.source_cluster_id):
        raise ValueError("group mapping must cover every source cluster exactly once")
    if panel.duplicated(["cluster_id", "year"]).any():
        raise ValueError("duplicate source cluster/year in demand ledger")
    lookup = mapping.set_index("source_cluster_id").cluster_id
    original = panel.copy()
    original["existing_unlocked_mw"] = _unlocked_existing(original, cohorts, cfg)
    # Unannounced demand never certifies a located physical receiving group by
    # itself; only the explicit regional_residual_share scenario counts it as
    # serviceable, and the class gate below decides where that share may bind.
    original["residual_serviceable_mw"] = elig["regional_residual_share"] * original.get("demand_unannounced_mw", 0.0)
    original["serviceable_expected_mw"] = original.demand_pipeline_expected_mw + original.existing_unlocked_mw + original.residual_serviceable_mw
    original["serviceable_nominal_mw"] = original.demand_pipeline_nominal_mw + original.existing_unlocked_mw + original.residual_serviceable_mw
    detail = original.rename(columns={"cluster_id": "source_cluster_id"}).merge(mapping, on="source_cluster_id", validate="many_to_one")
    _validate_stock_profiles(detail)
    additive = [c for c in original if c.startswith("demand_") and c.endswith("_mw")]
    additive += [c for c in ("n_pipeline_unknown_capacity", "existing_load_base_mw", "existing_unlocked_mw", "residual_serviceable_mw", "serviceable_expected_mw", "serviceable_nominal_mw") if c in original]
    summed = detail.groupby(["cluster_id", "year"], as_index=False)[additive].sum()
    # The model consumes attributes only when economically homogeneous. Preserve
    # provenance/timing summaries without summing probabilities or prices.
    carry = [c for c in original if c not in summed and c not in subloads and c != "cluster_id"]
    if carry:
        summaries = detail.groupby(["cluster_id", "year"], as_index=False)[carry].first()
        summed = summed.merge(summaries, on=["cluster_id", "year"], validate="one_to_one")
    attrs = subloads.drop(columns=[c for c in subloads if c in summed and c != "cluster_id"])
    result = summed.merge(attrs, on="cluster_id", validate="many_to_one")
    gycols = [c for c in additive if c != "existing_load_base_mw"]
    gy = detail.groupby(["demand_group_id", "year"], as_index=False)[gycols].sum()
    classified = groups.drop(columns=[c for c in ("is_smr_candidate", "candidate_tier", "nominal_watchlist", "sustained_expected_mw", "sustained_nominal_mw", "qualifying_window_start", "large_group_audit_flag", "candidate_threshold_mw", "evidence_class_allowed", "effective_delivery_tier") if c in groups]).copy()
    if "group_kind" not in classified:
        raise ValueError("demand groups lack group_kind; rebuild national demand inputs")
    measures = []
    for gid, part in gy.groupby("demand_group_id", sort=True):
        expected, ey = _sustained(part.year, part.serviceable_expected_mw, opt)
        nominal, ny = _sustained(part.year, part.serviceable_nominal_mw, opt)
        measures.append(dict(demand_group_id=gid, sustained_expected_mw=expected, sustained_nominal_mw=nominal,
                             qualifying_window_start=ey if cfg.get("model", {}).get("demand_basis", "expected") == "expected" else ny))
    classified = classified.merge(pd.DataFrame(measures), on="demand_group_id", validate="one_to_one")
    classified["candidate_threshold_mw"] = np.where(classified.get("n_eligible_members", classified.n_members) > 1, float(opt["explicit_min_avg_mw"]), float(opt["standalone_min_avg_mw"]))
    use = classified.sustained_expected_mw if cfg.get("model", {}).get("demand_basis", "expected") == "expected" else classified.sustained_nominal_mw
    allowed = classified.group_kind.isin(elig["classes"]) & classified.model_eligible.astype(bool)
    classified["evidence_class_allowed"] = allowed
    # A candidate needs a delivery tier it can actually hold (effective_tiers): a deterministic one, or an identity-
    # scenario one when identities are sampled. Admitting a class whose units hold no path would only inflate counts.
    has_tier = classified.smr_tiers_deterministic.fillna("").astype(str).ne("")
    if elig["identity_scenarios"] == "sample":
        has_tier |= classified.smr_tiers_scenario.fillna("").astype(str).ne("")
    classified["effective_delivery_tier"] = has_tier
    servable = allowed & has_tier
    classified["is_smr_candidate"] = servable & use.ge(classified.candidate_threshold_mw)
    classified["nominal_watchlist"] = servable & ~classified.is_smr_candidate & classified.sustained_nominal_mw.ge(classified.candidate_threshold_mw)
    classified["large_group_audit_flag"] = classified.sustained_expected_mw.ge(float(opt["large_group_audit_mw"]))
    regional = classified.group_kind.eq("regional_residual")
    classified["candidate_tier"] = np.select([
        classified.group_kind.eq("unresolved"), classified.group_kind.eq("background_pool"),
        regional & ~classified.is_smr_candidate, ~allowed, ~has_tier,
        classified.is_smr_candidate & regional,
        classified.is_smr_candidate & use.ge(float(opt["priority_min_avg_mw"])), classified.is_smr_candidate,
        use.ge(float(opt["watchlist_min_avg_mw"])), use.ge(float(opt["background_below_avg_mw"]))],
        ["unresolved_electrical_evidence", "background_pool", "regional_residual_uncertain", "evidence_class_excluded",
         "no_effective_delivery_tier", "regional_scenario_candidate", "priority_candidate", "explicit_candidate", "portfolio_watchlist", "boundary_watchlist"],
        default="background_or_locked")
    flags = ["demand_group_id", "is_smr_candidate", "candidate_tier", "nominal_watchlist", "large_group_audit_flag", "evidence_class_allowed"]
    result = result.drop(columns=[c for c in flags[1:] if c in result]).merge(classified[flags], on="demand_group_id", validate="many_to_one")
    gy = gy.merge(classified[flags], on="demand_group_id", validate="many_to_one")
    price_result = prices.copy()
    price_result["cluster_id"] = price_result.cluster_id.map(lookup)
    if price_result.cluster_id.isna().any():
        raise ValueError("price source missing in group mapping")
    price_keys = ["cluster_id", "option_id", "year"]
    if (price_result.groupby(price_keys).price_usd_per_mwh.nunique(dropna=False) > 1).any():
        raise ValueError("heterogeneous annual prices in one subload; rebuild finer economic subloads")
    price_result = price_result.drop_duplicates(price_keys).reset_index(drop=True)
    audit = []
    for dimension in ([], ["state"], ["state", "iso"]):
        keys = ["year", *dimension]
        if not set(keys) <= set(original):
            continue
        before = original.groupby(keys, dropna=False)[additive].sum()
        after = result.groupby(keys, dropna=False)[additive].sum().reindex(before.index)
        for col in additive:
            diff = (after[col] - before[col]).abs()
            if diff.isna().any() or (diff > 1e-6).any():
                raise ValueError(f"group demand conservation failed: {dimension} {col}")
            for index, error in diff.items():
                values = index if isinstance(index, tuple) else (index,)
                audit.append(dict(scope="national" if not dimension else "+".join(dimension), year=int(values[0]),
                                  location="|".join(map(str, values[1:])), component=col, absolute_error_mw=float(error)))
    return dict(panel=result.sort_values(["cluster_id", "year"]).reset_index(drop=True),
                supply_cohorts=_aggregate_cohorts(cohorts, lookup), outside_price_paths=price_result,
                group_years=gy, reconciliation=pd.DataFrame(audit), groups=classified,
                market_by_evidence=market_by_evidence(gy, classified))


DEFERRAL_BINS = ("not_deferred", "deferred_1_to_5_years", "deferred_over_5_years", "cancelled_by_deferral_cap")


def candidate_deferral_summary(projects, mapping, groups, year):
    """Announced expected load in ``year`` by how far sequential deferral moved each record, nationally and inside
    the SMR candidate groups. A deferral-dependence diagnostic: it shows how much of the candidate market rests on
    announcements the macro path has pushed years past their stated dates. Cancelled records (projection
    ``max_deferral_years``) carry no load; they are counted, not summed."""
    from smr_dc_learning.integrated.demand_projection import ramp_fraction

    p = projects.copy()
    nominal = p.nominal_mw_used if "nominal_mw_used" in p else p.avg_load_nominal_mw
    cancelled = p.deferral_cancelled.fillna(False).astype(bool) if "deferral_cancelled" in p else pd.Series(False, index=p.index)
    fraction = np.zeros(len(p))
    for method, index in p.groupby(p.get("ramp_method", pd.Series("annual_integral", index=p.index))).groups.items():
        rows = p.loc[index]
        fraction[p.index.get_indexer(index)] = ramp_fraction([int(year)], rows.service_year_used.to_numpy(dtype=float),
                                                             rows.ramp_years_used.to_numpy(dtype=float), method)[:, 0]
    p["mw"] = np.where(cancelled, 0.0, nominal.to_numpy(dtype=float) * p.realized_share.to_numpy(dtype=float) * fraction)
    deferral = p.deferral_years.fillna(0).astype(int)
    p["deferral"] = np.select([cancelled, deferral.eq(0), deferral.le(5)], list(DEFERRAL_BINS[3:4] + DEFERRAL_BINS[:2]),
                              default=DEFERRAL_BINS[2])
    group = p.cluster_id.map(mapping.set_index("source_cluster_id").demand_group_id)
    candidate = group.map(groups.set_index("demand_group_id").is_smr_candidate).fillna(False).astype(bool)
    rows = []
    for scope, mask in (("national", pd.Series(True, index=p.index)), ("smr_candidates", candidate)):
        part = p[mask]
        total = float(part.mw.sum())
        for name in DEFERRAL_BINS:
            sub = part[part.deferral.eq(name)]
            rows.append(dict(year=int(year), scope=scope, deferral=name, records=int(len(sub)), mw=float(sub.mw.sum()),
                             share=float(sub.mw.sum() / total) if total > 0 else 0.0))
    return pd.DataFrame(rows)


def market_by_evidence(group_years, groups):
    """Year x evidence-class accounting, serviceable load and candidate coverage.

    Reports the SMR-addressable market by evidence class instead of one number:
    accounting demand (all classes), serviceable load (announced pipeline plus
    unlocked stock plus the scenario residual share) and the part inside groups
    that pass the screening under the active class gate.
    """
    columns = ["demand_group_id", "group_kind", "smr_tiers_deterministic", "smr_tiers_scenario",
               "evidence_class_allowed", "is_smr_candidate"]
    gy = group_years.drop(columns=[c for c in columns[1:] if c in group_years]).merge(
        groups[columns], on="demand_group_id", validate="many_to_one")
    measures = [c for c in ("demand_existing_mw", "demand_pipeline_expected_mw", "demand_pipeline_nominal_mw",
                            "demand_unannounced_mw", "demand_expected_mw", "existing_unlocked_mw",
                            "residual_serviceable_mw", "serviceable_expected_mw", "serviceable_nominal_mw") if c in gy]
    keys = ["year", "group_kind"]
    total = gy.groupby(keys)[measures].sum()
    candidate = gy[gy.is_smr_candidate.astype(bool)].groupby(keys)[["serviceable_expected_mw", "demand_pipeline_expected_mw"]].sum()
    candidate.columns = ["candidate_serviceable_expected_mw", "candidate_pipeline_expected_mw"]
    counts = gy.groupby(keys).agg(n_groups=("demand_group_id", "nunique"),
                                  n_candidate_groups=("is_smr_candidate", lambda s: int(s.astype(bool).sum())),
                                  evidence_class_allowed=("evidence_class_allowed", "first"))
    out = total.join(candidate).join(counts).reset_index()
    # Class-level tiers: the tiers a unit can hold also depend on its market (effective_tiers), so one unit's value
    # would not describe the class; the per-unit tiers stay in demand_groups.
    out["smr_tiers_deterministic"] = out.group_kind.map(lambda kind: EVIDENCE_CLASSES[kind]["deterministic"])
    out["smr_tiers_scenario"] = out.group_kind.map(lambda kind: EVIDENCE_CLASSES[kind]["scenario"])
    out[["candidate_serviceable_expected_mw", "candidate_pipeline_expected_mw"]] = out[["candidate_serviceable_expected_mw", "candidate_pipeline_expected_mw"]].fillna(0.0)
    national = out.groupby("year").demand_expected_mw.transform("sum")
    out["share_of_national_expected"] = np.where(national > 0, out.demand_expected_mw / national, 0.0)
    return out.sort_values(keys).reset_index(drop=True)
