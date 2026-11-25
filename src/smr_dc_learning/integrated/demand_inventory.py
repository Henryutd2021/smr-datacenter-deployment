"""Uncalibrated facility inventory and exclusive geographic demand nodes.

``build_inventory`` returns DataFrames: ``clusters`` (demand.py-compatible nodes),
``members`` (one row per selected facility, including unlocated facilities),
``national`` (the master evidence plus selected pipeline units, fixed membership), ``coverage`` (one
disposition per original source record), ``spatial_summary`` (radius-cover groups),
and ``excluded_geography`` (the geographic exclusions from coverage).

National capacity takes precedence. PNNL supplies evidence, capacity only where
the master is missing it, and independent unmatched units. Ambiguous identity
matches are audited and withheld from supplements. A campus link covers its
member units; the existing PNNL analysis loader removes overlapping load units.
Unresolved possible overlaps are evidence gaps, not verified disjoint facilities.

Status follows the selected inventory source for both stock and pipeline. In
national mode the clean master wins over linked PNNL status; unmatched supplements
use PNNL status. In pnnl mode independent PNNL units supply both categories, and
master rows remain as evidence-only rows, with original_row_role/status intact.
Coverage and members retain national_status_group, pnnl_status_group,
status_conflict, status_precedence and inventory_status_group. This is a source
scenario precedence, not a claim that conflicting status evidence is resolved.

Raw unknown load stays NaN. Node sums are known lower bounds with unknown counts;
there is no operating-capacity cutoff, macro calibration, or synthetic future
load. ``avg_mw_base`` / ``avg_mw`` include only eligible operating capacity, while
``avg_mw_raw`` retains uncalibrated capacity-derived load for every status.

Physical eligibility is CONUS-only even with geography='us'. Non-CONUS nodes use
local retail evidence where available. Their series_id is an explicitly flagged
reference for the existing price API, not a physical connection to that market.
Parent edge construction must respect model_eligible and geographic_evidence.

Electrical identity is recorded as a candidate set, never guessed. Every located
member carries the joint ``utility::balancing_authority::iso`` records of the
service territories it may lie in (the polygons containing a precise point, or
the polygons intersecting a plausible-location circle around a city centroid).
``identity_level`` is ``utility_ba`` (unique polygon or production match), ``ba``
(all candidates share one known balancing authority), ``iso`` (all candidates
share one known ISO) or ``none``. A shared BA or ISO is adopted from the set; a
utility never is. ``location_precision`` separates precise points from centroids.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from smr_dc_learning.data import atlas, dc_load, eia861, price_mapping, zone_mapping
from smr_dc_learning.datacenters import analysis, geo, matching, text
from smr_dc_learning.data.dc_load import CLASS_TO_TIER
from smr_dc_learning.data.site_inputs import production_site_id
from smr_dc_learning.integrated.ba_identity import BaIdentity

US_STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"}
#: Organised markets with their own price series; a member in one of them must price on that market's series.
LMP_ISOS = ("PJM", "MISO", "ERCOT", "CAISO", "SPP", "NYISO", "ISONE")
#: Series-id prefixes that differ from the ISO token used in ``iso`` / ``region``.
_SERIES_PREFIX_TO_ISO = {"ISO-NE": "ISONE"}


def series_iso(series_id) -> str | None:
    """ISO token of a ``"<ISO>:<location>"`` series id (``ISO-NE`` maps to ``ISONE``)."""
    if not isinstance(series_id, str) or ":" not in series_id:
        return None
    prefix = series_id.split(":", 1)[0]
    return _SERIES_PREFIX_TO_ISO.get(prefix, prefix)


def reselect_iso_series(members: pd.DataFrame, available: set[str]) -> pd.DataFrame:
    """Re-map the price series of members whose series belongs to another ISO than the member's resolved ISO.

    The series comes from the first HIFLD polygon a point falls in, while the ISO can come from the coarse
    region layer or from the shared candidate identities; for ambiguous or multi-BA polygons the two disagree
    (e.g. ERCOT members priced on CAISO SP15, MISO members on SPP or ERCOT). Members whose
    ISO is one of the organised markets are re-mapped with the hub rules of that ISO and flagged as proxies;
    non-ISO members keep their flagged regional proxy. Returns a copy with ``series_iso_reselected``."""
    m = members.copy()
    m["series_iso_reselected"] = False
    if not len(m):
        return m
    iso = m.iso.map(lambda v: v if isinstance(v, str) else None)
    current = m.series_id.map(series_iso)
    mismatch = iso.isin(LMP_ISOS) & current.notna() & (current != iso)
    if not mismatch.any():
        return m
    sites = m.loc[mismatch, ["row_id", "state_abb", "lat", "lon"]].assign(
        site_id=m.loc[mismatch, "row_id"], region=iso[mismatch],
        county=m.loc[mismatch, "county"] if "county" in m else "")
    remapped = price_mapping.assign_price_series(sites, available).set_index("site_id")
    for index in m.index[mismatch]:
        m.at[index, "series_id"] = remapped.at[m.at[index, "row_id"], "series_id"]
        m.at[index, "is_proxy"] = True
        m.at[index, "series_iso_reselected"] = True
    return m
CONUS_STATES = US_STATES - {"AK", "HI"}
GRID_COLUMNS = ["state_abb", "iso", "region", "utility_name", "balancing_authority"]
IDENTITY_COLUMNS = ["identity_level", "location_precision", "identity_candidates",
                    "candidate_balancing_authorities", "candidate_isos", "n_identity_candidates"]
IDENTITY_LEVELS = ("utility_ba", "utility", "ba", "iso", "none")
LOCATION_PRECISIONS = ("precise", "centroid", "none", "regional")
CLUSTER_COLUMNS = [
    "site_id", "spatial_cluster_id", "receiving_node_id", "state_abb", "iso", "region",
    "utility_name", "balancing_authority", "lat_load_weighted", "lon_load_weighted",
    "tier", "operator_class", "operator", "hyperscale_share", "series_id", "is_proxy",
    "retail_industrial_usd_per_mwh", "retail_match", "avg_load_mw", "evidence_tier",
    "member_radius_km", "geographic_evidence", "model_eligible", "n_members",
    "n_operating", "n_pipeline", "n_unknown_capacity", "n_operating_unknown_capacity",
    "capacity_mw_operating", "capacity_mw_pipeline", "it_mw_operating", "avg_mw",
    "avg_mw_raw", "avg_mw_base", "capacity_complete", "lat", "lon", "radius_km",
    "name", "county", "inventory_source", "is_synthetic", "future_weight",
    "future_weight_method", "price_evidence", *IDENTITY_COLUMNS,
]


def _col(table, name, default=None):
    return table[name] if name in table else pd.Series(default, index=table.index)


def _value(value):
    if pd.isna(value) or str(value).strip().lower() in {"", "nan", "none", "not available", "unknown"}:
        return None
    return str(value).strip()


def _keys(value):
    return [s.strip() for s in str(value).split("|") if _value(s)] if _value(value) else []


def _valid_xy(table):
    return table.lat.between(-90, 90) & table.lon.between(-180, 180)


def _unique(table, column):
    if table[column].isna().any() or not table[column].is_unique:
        raise ValueError(f"{column} must be nonmissing and unique")


def _identity(a, b):
    if matching.operator_relation(a.operator_canon, b.operator_canon) == "conflict":
        return False
    ca, cb = text.extract_codes(a["name"]), text.extract_codes(b["name"])
    if ca and cb and not ca.intersection(cb):
        return False
    name = text.normalize_name(a["name"])
    distinctive = text.core_tokens(a["name"], a.operator_canon)
    return bool((name and distinctive and name == text.normalize_name(b["name"])) or
                (ca.intersection(cb) and matching.operator_relation(a.operator_canon, b.operator_canon) == "same"))


def _link_pnnl(national, capacity, links):
    """Explicit source links first, then unique identity matches within 300 metres."""
    owners = {key: set() for key in capacity.key}
    evidence = {key: "unmatched" for key in capacity.key}
    valid_rows = set(national.row_id)
    for row in national.itertuples():
        for key in _keys(getattr(row, "pnnl_keys", None)):
            if key in owners:
                owners[key].add(row.row_id)
                evidence[key] = "clean_table_link"
    if not links.empty:
        for row in links[links.source.eq("pnnl")].itertuples():
            if row.obs_id in owners and row.row_id in valid_rows:
                owners[row.obs_id].add(row.row_id)
                evidence[row.obs_id] = "clean_table_link:" + str(row.rule)
    campuses = capacity[capacity.layer.eq("campus")].set_index("group_id").key.to_dict()
    for row in capacity.itertuples():
        parent = _value(getattr(row, "parent_key", None))
        if not parent and row.group_role in {"member_building", "member_point"}:
            parent = campuses.get(row.group_id)
        if not owners[row.key] and parent in owners and owners[parent]:
            owners[row.key] = owners[parent].copy()
            evidence[row.key] = "linked_parent_campus"
    facilities = national[national.row_role.eq("facility_row") & _valid_xy(national)]
    pending = capacity[~capacity.key.map(lambda k: bool(owners[k])) & _valid_xy(capacity)]
    if len(facilities) and len(pending):
        tree = BallTree(np.radians(facilities[["lat", "lon"]]), metric="haversine")
        neighbours = tree.query_radius(np.radians(pending[["lat", "lon"]]), r=0.3 / geo.EARTH_RADIUS_KM)
        proposed = {}
        for (_, row), hits in zip(pending.iterrows(), neighbours, strict=True):
            candidates = []
            for hit in hits:
                other = facilities.iloc[hit]
                if _value(row.state_abb) and _value(other.state) and row.state_abb != other.state:
                    continue
                if other.coordinate_precision == "centroid_only":
                    continue
                if _identity(row, other):
                    candidates.append(other.row_id)
            if candidates:
                proposed[row.key] = set(candidates)
            elif len(hits):
                evidence[row.key] = "nearby_identity_unverified"
        counts = pd.Series([next(iter(v)) for v in proposed.values() if len(v) == 1]).value_counts()
        for key, candidates in proposed.items():
            owners[key] = candidates
            evidence[key] = ("proximity_identity" if len(candidates) == 1 and
                             counts[next(iter(candidates))] == 1 else "ambiguous_proximity_identity")
    for key, values in owners.items():
        if len(values) > 1:
            evidence[key] = "ambiguous_" + evidence[key]
    return owners, evidence


def _source_members(national, capacity, owners, evidence, source, supplement):
    units = analysis.pnnl_sites(capacity) if len(capacity) else pd.DataFrame(columns=["site_id"])
    unit_keys = set(units.site_id)
    cap = capacity.set_index("key")
    by_national = {row_id: [] for row_id in national.row_id}
    for key, targets in owners.items():
        if len(targets) == 1 and "ambiguous" not in evidence[key]:
            by_national[next(iter(targets))].append(key)
    rows = []
    if source == "national":
        for row in national[national.row_role.eq("facility_row")].to_dict("records"):
            pkeys = sorted(by_national[row["row_id"]])
            it, facility = row["it_mw_harmonised"], row["facility_mw_harmonised"]
            tier, cap_source = "B_national_reported", "national"
            own_units = [k for k in pkeys if k in unit_keys]
            if (row.get("capacity_source") != "curated_invalid_scope" and pd.isna(it)
                    and own_units and cap.loc[own_units, "it_mw_harmonised"].notna().all()):
                it = cap.loc[own_units, "it_mw_harmonised"].sum()
                facility = cap.loc[own_units, "facility_mw_harmonised"].sum(min_count=1)
                tier = "|".join(sorted(set(cap.loc[own_units, "capacity_tier"].dropna())))
                cap_source = "pnnl_linked_capacity"
            rows.append(dict(row, facility_id=row["row_id"], source="national",
                             source_record_id=row["row_id"], source_lineage="national|pnnl" if pkeys else "national",
                             pnnl_key="|".join(pkeys) or None, match_evidence="|".join(sorted({evidence[k] for k in pkeys})) or "national_master",
                             operator=row.get("operator_canon"), state_abb=row.get("state"),
                             facility_mw=facility, it_mw=it, capacity_tier=tier if pd.notna(it) else "unknown",
                             inventory_capacity_source=cap_source, capacity_was_missing=pd.isna(row["it_mw_harmonised"])))
    for unit in units.itertuples():
        if source == "national" and (not supplement or owners[unit.site_id]):
            continue
        row = cap.loc[unit.site_id]
        row_id = "PNNL:" + unit.site_id
        rows.append(dict(row_id=row_id, facility_id=row_id, source="pnnl", source_record_id=unit.site_id,
                         source_lineage="pnnl|national" if owners[unit.site_id] else "pnnl", pnnl_key=unit.site_id,
                         match_evidence=evidence[unit.site_id], name=unit.name, operator=unit.operator,
                         operator_canon=unit.operator, operator_class=unit.operator_class, state=unit.state,
                         state_abb=unit.state, county=unit.county, iso=unit.iso, lat=unit.lat, lon=unit.lon,
                         status_group=unit.status_group, status_raw=unit.status_raw, coordinate_precision="atlas_geometry",
                         facility_mw=unit.capacity_mw, it_mw=row.it_mw_harmonised, capacity_tier=row.capacity_tier,
                         inventory_capacity_source="pnnl", capacity_was_missing=pd.isna(row.it_mw_harmonised)))
    columns = ["row_id", "facility_id", "source", "source_record_id", "source_lineage", "pnnl_key", "match_evidence",
               "name", "operator", "operator_canon", "operator_class", "state", "state_abb", "county", "iso", "lat", "lon",
               "status_group", "coordinate_precision", "facility_mw", "it_mw", "capacity_tier", "inventory_capacity_source", "capacity_was_missing"]
    result = pd.DataFrame(rows).reindex(columns=list(dict.fromkeys(columns + list(national.columns))))
    return result, unit_keys, by_national


def _status_evidence(national, capacity, owners, by_national, source):
    national_status = national.set_index("row_id").status_group.to_dict()
    units = analysis.pnnl_sites(capacity) if len(capacity) else pd.DataFrame(columns=["site_id", "status_group"])
    pnnl_status = units.set_index("site_id").status_group.to_dict()
    result = {}
    for which, keys in [("national", national.row_id), ("pnnl", capacity.key)]:
        for key in keys:
            nkeys = [key] if which == "national" else owners[key]
            pkeys = by_national[key] if which == "national" else [key]
            ns = {national_status[k] for k in nkeys if pd.notna(national_status.get(k))}
            ps = {pnnl_status[k] for k in pkeys if pd.notna(pnnl_status.get(k))}
            precedence = "national" if source == "national" and ns else "pnnl"
            selected = ns if precedence == "national" else ps
            result[which, key] = dict(national_status_group="|".join(sorted(ns)) or None,
                pnnl_status_group="|".join(sorted(ps)) or None, status_conflict=bool(ns and ps and ns != ps),
                status_precedence=precedence, inventory_status_group="|".join(sorted(selected)) or None)
    return result


def _load_polygon(path, columns):
    if path is not None and path.exists():
        return gpd.read_file(path).to_crs(4326).reindex(columns=[*columns, "geometry"])
    return gpd.GeoDataFrame(columns=[*columns, "geometry"], geometry="geometry", crs=4326)


def _geography(members, root):
    members = members.copy()
    good = _valid_xy(members)
    path = root / "data/raw/geo/cb_2023_us_state_5m.zip"
    if path.exists() and good.any():
        states = _load_polygon(path, ["STUSPS"])
        state = geo.assign_polygon_attribute(members.loc[good, "lat"], members.loc[good, "lon"], states, "STUSPS", max_distance_km=None)
        missing = members.loc[good, "state_abb"].isna()
        members.loc[members.index[good][missing], "state_abb"] = state[missing]
    states = members.state_abb
    conus_box = members.lat.between(24, 50) & members.lon.between(-125, -66)
    members["in_conus"] = states.isin(CONUS_STATES) | (states.isna() & conus_box)
    members["in_us"] = states.isin(US_STATES) | members.in_conus
    members["model_eligible"] = members.in_conus & good
    return members


def _iso_of_ba(ba):
    """ISO implied by a balancing authority through the shared zone crosswalk; None when unknown."""
    value = _value(ba)
    if value is None:
        return None
    if value in zone_mapping.CNTRL_TO_ISO:
        return zone_mapping.CNTRL_TO_ISO[value]
    if value in zone_mapping.SE_BAS:
        return "NONISO_SE"
    if value in zone_mapping.W_BAS:
        return "NONISO_W"
    return None


def _joint_record(utility, ba, iso):
    return "::".join("" if v is None else str(v) for v in (utility, ba, iso))


def _complete_resolved_bas(m, identity, layer_region):
    """BA of production-matched and single-polygon members whose territory has a missing or multi-valued HIFLD
    BA (``ba_identity``): the BA resolved for the member's state, or no BA with every candidate kept in
    ``_candidate_bas`` when it stays ambiguous. The market follows a resolved BA; an ambiguous member takes the
    market its candidates share, else the market of the coarse region layer (never the first listed BA's)."""
    m["_candidate_bas"] = pd.Series(None, index=m.index, dtype=object)
    resolved = m.geographic_evidence.isin(["production_identity_match", "facility_polygon"])
    for index in m.index[resolved.to_numpy(dtype=bool)]:
        utility = _value(m.at[index, "utility_name"])
        if utility not in identity.territories:
            continue
        bas = identity.resolve(utility, m.at[index, "balancing_authority"], m.at[index, "state_abb"])
        known = tuple(b for b in bas if b)
        isos = {_iso_of_ba(b) for b in known}
        m.at[index, "balancing_authority"] = known[0] if len(bas) == 1 and known else None
        if len(bas) > 1:
            m.at[index, "_candidate_bas"] = "|".join(known)
        if known and len(isos) == 1 and None not in isos:
            iso = next(iter(isos))
            m.at[index, "iso"] = iso
            m.at[index, "region"] = {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(iso, iso)
        elif len(bas) > 1:
            region = layer_region.get(index)
            region = region if isinstance(region, str) and region else None
            m.at[index, "region"] = region
            m.at[index, "iso"] = {"SOUTHEAST": "NONISO_SE", "WEST": "NONISO_W"}.get(region, region)
    return m


def _assign_identity_candidates(m, good, hifld, options, identity=None):
    """Record every service territory a member may lie in and the identity level all candidates share.

    Precise points use the territories containing them; city-centroid records use the territories
    intersecting a circle of ``centroid_area_radius_km`` around the centroid (an explicit
    plausible-location assumption, not a facility footprint). A balancing authority or ISO is
    adopted only when every candidate reports the same known value; a utility is never adopted
    from an ambiguous set, so utility-level matching stays closed for these members. A territory
    whose HIFLD BA is missing or multi-valued contributes the BAs ``identity`` resolves for the
    member's state (one record per BA); without ``identity`` the first listed BA is used.
    """
    options = options or {}
    radius_km = float(options.get("centroid_area_radius_km", 25.0))
    if not np.isfinite(radius_km) or radius_km < 0:
        raise ValueError("identity_candidates.centroid_area_radius_km must be finite and nonnegative")
    good = np.asarray(good, dtype=bool)
    m["location_precision"] = np.select([~good, m.coordinate_precision.eq("centroid_only").to_numpy()],
                                        ["none", "centroid"], default="precise")
    resolved = (m.in_production_table | m.geographic_evidence.eq("facility_polygon")).to_numpy(dtype=bool)
    has_ba = m.balancing_authority.map(lambda v: _value(v) is not None).to_numpy(dtype=bool)
    has_utility = m.utility_name.map(lambda v: _value(v) is not None).to_numpy(dtype=bool)
    # A production match may carry a utility without a balancing authority: that is a utility-level
    # identity, which opens no BA/ISO path here and never merges into a territory-proxy group.
    m["identity_level"] = np.select([resolved & has_ba, resolved & has_utility], ["utility_ba", "utility"], default="none")
    for column in ("identity_candidates", "candidate_balancing_authorities", "candidate_isos"):
        m[column] = pd.Series(None, index=m.index, dtype=object)
    m["n_identity_candidates"] = 0
    records = {}
    candidate_bas = m["_candidate_bas"] if "_candidate_bas" in m else pd.Series(None, index=m.index, dtype=object)
    for index in m.index[resolved]:
        ba = _value(m.at[index, "balancing_authority"])
        ambiguous = candidate_bas.at[index]
        if isinstance(ambiguous, str) and ambiguous:
            records[index] = {(_value(m.at[index, "utility_name"]), b, _iso_of_ba(b)) for b in ambiguous.split("|")}
            continue
        records[index] = {(_value(m.at[index, "utility_name"]), ba, _value(m.at[index, "iso"]) or _iso_of_ba(ba))}
    pending = m.index[good & ~resolved]
    if len(pending) and len(hifld):
        layer = hifld[["NAME", "CNTRL_AREA", "geometry"]].rename(columns={"NAME": "_utility", "CNTRL_AREA": "_cntrl"})
        pts = gpd.GeoDataFrame(m.loc[pending, ["location_precision"]].assign(_index=pending),
                               geometry=gpd.points_from_xy(m.loc[pending, "lon"], m.loc[pending, "lat"]), crs=4326)
        parts = [gpd.sjoin(pts[pts.location_precision.eq("precise")], layer, predicate="within", how="inner")]
        centroid = pts[pts.location_precision.eq("centroid")]
        if len(centroid) and radius_km > 0:
            area = centroid.to_crs(5070)
            area["geometry"] = area.geometry.buffer(radius_km * 1000.0)
            parts.append(gpd.sjoin(area, layer.to_crs(5070), predicate="intersects", how="inner"))
        parts = [part[["_index", "_utility", "_cntrl"]] for part in parts if len(part)]
        hits = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["_index", "_utility", "_cntrl"])
        for index, part in hits.groupby("_index"):
            found = set()
            state = m.at[index, "state_abb"]
            for utility, cntrl in zip(part._utility, part._cntrl, strict=True):
                if identity is not None:
                    bas = identity.resolve(utility, cntrl, state)
                else:
                    bas = (zone_mapping._first_ba(cntrl if isinstance(cntrl, str) else None),)
                for ba in (_value(b) for b in bas):
                    found.add((_value(utility), ba, _iso_of_ba(ba)))
            records[index] = found
    for index, found in records.items():
        m.at[index, "identity_candidates"] = "|".join(sorted(_joint_record(*record) for record in found))
        m.at[index, "n_identity_candidates"] = len(found)
        bas = {record[1] for record in found}
        isos = {record[2] for record in found}
        m.at[index, "candidate_balancing_authorities"] = "|".join(sorted(b for b in bas if b)) or None
        m.at[index, "candidate_isos"] = "|".join(sorted(i for i in isos if i)) or None
        if m.at[index, "identity_level"] in ("utility_ba", "utility") or not found:
            continue
        if None not in bas and len(bas) == 1:
            m.at[index, "identity_level"] = "ba"
            m.at[index, "balancing_authority"] = next(iter(bas))
            if None not in isos and len(isos) == 1:
                m.at[index, "iso"] = next(iter(isos))
                m.at[index, "region"] = {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(next(iter(isos)), next(iter(isos)))
        elif None not in isos and len(isos) == 1:
            m.at[index, "identity_level"] = "iso"
            m.at[index, "iso"] = next(iter(isos))
            m.at[index, "region"] = {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(next(iter(isos)), next(iter(isos)))
    return m


def _available_series(production, root, inputs) -> set:
    """Price series ids with a complete model year: the price contract when present, else the production sites."""
    available = set(production.series_id.dropna()) if "series_id" in production else set()
    contract = root / inputs.get("price_contract", "data/processed/price_series_hourly.parquet")
    if contract.exists():
        available = set(pd.read_parquet(contract, columns=["series_id"]).series_id.dropna())
    return available


def _grid_attributes(members, capacity, production, root, inputs, identity_options=None):
    m = members.copy()
    for column in [*GRID_COLUMNS, "series_id", "retail_match", "production_site_id"]:
        if column not in m:
            m[column] = pd.Series(None, index=m.index, dtype=object)
        else:
            m[column] = m[column].astype(object)
    m["region"] = m.iso.map(lambda v: {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(v, v)).astype(object)
    m["iso"] = m.iso.map(lambda v: {"WEST": "NONISO_W", "SOUTHEAST": "NONISO_SE"}.get(v, v)).astype(object)
    m["retail_industrial_usd_per_mwh"] = np.nan
    m["is_proxy"] = True
    m["geographic_evidence"] = "unresolved_grid"
    m.loc[m.coordinate_precision.eq("centroid_only"), "geographic_evidence"] = "centroid_only"
    m["in_production_table"] = False
    campuses = capacity[capacity.layer.eq("campus")].set_index("group_id").key.to_dict()
    pids = {r.key: production_site_id(r.key, r.group_role, campuses, r.group_id) for r in capacity.itertuples()}
    prod = production.set_index("site_id")
    for index, row in m.iterrows():
        matches = sorted({pids[k] for k in _keys(row.pnnl_key) if k in pids and pids[k] in prod.index})
        if not matches or row.coordinate_precision == "centroid_only":
            continue
        candidates = prod.loc[matches]
        if _value(row.state_abb) and not candidates.state_abb.eq(row.state_abb).all():
            m.at[index, "geographic_evidence"] = "conflicting_production_state"
            continue
        if row.source == "national" and _valid_xy(m.loc[[index]]).item():
            distances = geo.haversine_km(row.lat, row.lon, candidates.lat, candidates.lon)
            candidates = candidates[np.asarray(distances) <= 2.0]
        if candidates.empty:
            continue
        # Multiple production objects may support one master row only if their grid identities agree.
        identities = ["state_abb", "iso", "utility_name", "cntrl_area", "series_id"]
        if any(candidates[c].nunique(dropna=False) > 1 for c in identities if c in candidates):
            m.at[index, "geographic_evidence"] = "conflicting_production_identity"
            continue
        p = candidates.iloc[0]
        for column in [*GRID_COLUMNS, "series_id", "retail_industrial_usd_per_mwh", "retail_match"]:
            value = p.get("cntrl_area" if column == "balancing_authority" else column)
            if pd.notna(value):
                m.at[index, column] = value
        m.at[index, "production_site_id"] = "|".join(candidates.index)
        m.at[index, "in_production_table"] = True
        m.at[index, "is_proxy"] = bool(p.get("is_proxy", True))
        m.at[index, "geographic_evidence"] = "production_identity_match"
    good = _valid_xy(m)
    iso_path = root / "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson"
    layer_region = pd.Series(dtype=object)
    if iso_path.exists() and good.any():
        regions = _load_polygon(iso_path, ["NAME"])
        regions["region"] = regions.NAME.map(atlas.REGION_BY_NAME)
        values = geo.assign_polygon_attribute(m.loc[good, "lat"], m.loc[good, "lon"], regions, "region", max_distance_km=None)
        missing = m.loc[good, "region"].isna()
        m.loc[m.index[good][missing], "region"] = values[missing]
        layer_region = pd.Series(np.asarray(values, dtype=object), index=m.index[good])
    geo_dir = root / inputs.get("geo_dir", "data/raw/geo")
    hifld = _load_polygon(geo_dir / "hifld_electric_retail_service_territories.gpkg", ["NAME", "STATE", "TYPE", "CNTRL_AREA", "HOLDING_CO", "ID"])
    identity = BaIdentity.load(hifld, root / inputs.get("eia861_zip", "data/raw/eia861/f8612024.zip"))
    located = m.loc[good].copy()
    if len(hifld) and len(located):
        ipm_path = next((geo_dir / "epa_ipm_v6_regions").glob("*.shp"), None)
        layers = zone_mapping.GeoLayers(hifld,
            _load_polygon(geo_dir / "ercot_load_zones_icf.geojson", ["NAME"]),
            _load_polygon(geo_dir / "nyiso_zones_nypa.geojson", ["Zone", "Title"]),
            _load_polygon(ipm_path, ["IPM_Region"]))
        located["site_id"] = located.row_id
        located = located.reset_index(drop=True)
        zones = zone_mapping.assign_zones(located, layers).set_index("site_id")
        pts = gpd.GeoDataFrame(located[["site_id"]], geometry=gpd.points_from_xy(located.lon, located.lat), crs=4326)
        hits = gpd.sjoin(pts, hifld, predicate="within", how="inner")
        identities = hits.groupby("site_id").apply(lambda g: len(g[["NAME", "CNTRL_AREA"]].drop_duplicates()), include_groups=False)
        for index in m.index[good]:
            row_id = m.at[index, "row_id"]
            if m.at[index, "in_production_table"]:
                continue
            z = zones.loc[row_id]
            precise = m.at[index, "coordinate_precision"] != "centroid_only"
            exact = identities.get(row_id, 0) == 1 and precise
            if exact:
                m.at[index, "utility_name"] = _value(z.utility_name)
                m.at[index, "balancing_authority"] = _value(z.cntrl_area)
                m.at[index, "iso"] = z.iso
                m.at[index, "geographic_evidence"] = "facility_polygon"
            elif not precise:
                m.at[index, "geographic_evidence"] = "centroid_only"
            elif identities.get(row_id, 0) > 1:
                m.at[index, "geographic_evidence"] = "ambiguous_facility_polygons"
            elif _value(z.cntrl_area):
                m.at[index, "geographic_evidence"] = "nearest_territory_proxy"
            m.at[index, "series_id"] = z.series_primary
            m.at[index, "is_proxy"] = bool(z.is_proxy or not exact)
    m = _complete_resolved_bas(m, identity, layer_region)
    m = _assign_identity_candidates(m, good, hifld, identity_options, identity).drop(columns=["_candidate_bas"])
    for state, region in [("AK", "ALASKA"), ("HI", "HAWAII")]:
        mask = m.state_abb.eq(state)
        m.loc[mask, "iso"] = "NONISO_" + state
        m.loc[mask, "region"] = region
        m.loc[mask, "is_proxy"] = True
    region_iso = m.region.map(lambda v: {"SOUTHEAST": "NONISO_SE", "WEST": "NONISO_W"}.get(v, v))
    m["iso"] = m.iso.where(m.iso.notna(), region_iso).astype(object)
    iso_region = m.iso.map(lambda v: {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(v, v))
    m["region"] = m.region.where(m.region.notna(), iso_region).astype(object)
    available = _available_series(production, root, inputs)
    if len(m) and not available:
        raise ValueError("no available price series in production_sites or price_contract")
    # The ISO is final here (production match, polygon, shared candidate identity, AK/HI, region fill);
    # a series from another market than the member's ISO is re-mapped before the availability fallback.
    m = reselect_iso_series(m, available)
    if len(m):
        fallback = price_mapping.assign_price_series(m.assign(site_id=m.row_id), available).set_index("site_id")
        for index, row in m.iterrows():
            if row.series_id not in available:
                m.at[index, "series_id"] = fallback.at[row.row_id, "series_id"]
                m.at[index, "is_proxy"] = True
    m["price_evidence"] = np.where(m.series_iso_reselected.to_numpy(dtype=bool), "mapped_series_iso_reselected", "mapped_series")
    eia_path = root / inputs.get("eia861_zip", "data/raw/eia861/f8612024.zip")
    prices = eia861.industrial_prices(eia_path) if eia_path.exists() else None
    state_prices = eia861.state_industrial_prices(prices) if prices is not None else {}
    for index, row in m.iterrows():
        if prices is not None:
            if row.state_abb in state_prices:
                price, how = eia861.price_for_utility(row.utility_name or "", row.state_abb, prices, state_prices)
                m.at[index, "retail_industrial_usd_per_mwh"] = price
                m.at[index, "retail_match"] = "eia861_" + how
        elif pd.isna(row.retail_industrial_usd_per_mwh):
            candidates = production[production.state_abb.eq(row.state_abb)]
            if _value(row.utility_name):
                candidates = candidates[candidates.utility_name.eq(row.utility_name)]
                how = "production_utility_reference"
            else:
                candidates = candidates[_col(candidates, "retail_match").eq("state")]
                how = "production_state_reference"
            values = _col(candidates, "retail_industrial_usd_per_mwh").dropna().unique()
            if len(values) == 1:
                m.at[index, "retail_industrial_usd_per_mwh"] = float(values[0])
                m.at[index, "retail_match"] = how
        if str(row.iso).startswith("NONISO"):
            m.at[index, "price_evidence"] = ("local_retail" if pd.notna(m.at[index, "retail_industrial_usd_per_mwh"]) else "unresolved_local_retail")
    return m


def _loads(members, tier_params):
    m = members.copy()
    m["tier"] = m.operator_class.map(lambda c: CLASS_TO_TIER.get(str(c), "W"))
    specs = m.tier.map(lambda t: tier_params.tiers.get(t, tier_params.tiers["W"]))
    m["excluded"] = specs.map(lambda t: bool(t.excluded)).astype(bool)
    m["it_mw"] = pd.to_numeric(m.it_mw, errors="coerce")
    m["facility_mw"] = pd.to_numeric(m.facility_mw, errors="coerce")
    if (m.it_mw < 0).any() or (m.facility_mw < 0).any():
        raise ValueError("inventory capacity must not be negative")
    m["capacity_known"] = m.it_mw.notna()
    factors = specs.map(lambda t: t.occupancy * t.utilization * t.pue).astype(float)
    m["avg_mw_raw"] = m.it_mw * factors
    m["avg_mw_base"] = m.avg_mw_raw.where(m.status_group.eq("operating") & ~m.excluded, 0.0)
    m["avg_mw"] = m.avg_mw_base
    m["capacity_kind"] = np.where(m.capacity_tier.str.startswith("C", na=False), "estimate",
                                  np.where(m.capacity_known, "reported_or_matched", "missing"))
    m["is_synthetic"] = False
    return m


def quarantine_future_operating(national: pd.DataFrame, vintage_year: int | None) -> pd.DataFrame:
    """Withhold contradictory stock, preserving the source year/status/capacity for review.

    A future 'operational' year does not establish a planned or construction phase.
    The explicit demand data vintage, never the wall clock or planning start, sets the cutoff.
    """
    out = national.copy()
    out["source_status_group_before_date_check"] = out.status_group
    year = pd.to_numeric(_col(out, "year_operational"), errors="coerce")
    conflict = out.status_group.eq("operating") & year.gt(vintage_year) if vintage_year is not None else pd.Series(False, index=out.index)
    out["future_operating_year_conflict"] = conflict
    out.loc[conflict, "status_group"] = "unknown"
    return out


def _node_key(row):
    identity = [_value(row.get(c)) for c in GRID_COLUMNS]
    if not identity[3] or not identity[4]:
        identity.append(row.row_id)
    return "RECV-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def _mode(series, weights):
    good = series.notna()
    if not good.any():
        return None
    return weights[good].groupby(series[good]).sum().idxmax()


def _cluster(members, source, radius):
    m = members.sort_values("row_id").reset_index(drop=True).copy()
    for column in ["cluster_id", "spatial_cluster_id", "receiving_node_id"]:
        m[column] = pd.Series(None, index=m.index, dtype=object)
    m["cluster_distance_km"] = np.nan
    m["member_radius_km"] = np.nan
    located = m[_valid_xy(m)].copy()
    if located.empty:
        return pd.DataFrame(columns=CLUSTER_COLUMNS), m, pd.DataFrame(columns=["spatial_cluster_id"])
    sites = located.assign(site_id=located.row_id, capacity_mw=located.facility_mw, state=located.state_abb)
    membership, spatial = analysis.clusters(sites, radius, method="radius_cover")
    prefix = source.upper() + "-"
    membership["cluster_id"] = prefix + membership.cluster_id
    spatial["cluster_id"] = prefix + spatial.cluster_id
    spatial = spatial.rename(columns={"cluster_id": "spatial_cluster_id"})
    spatial["inventory_source"] = source
    m.loc[located.index, "spatial_cluster_id"] = located.row_id.map(membership.set_index("site_id").cluster_id)
    m.loc[located.index, "receiving_node_id"] = located.apply(_node_key, axis=1)
    rows = []
    group_columns = ["spatial_cluster_id", "receiving_node_id", "series_id", "retail_industrial_usd_per_mwh"]
    for (spatial_id, receiving, _series, _retail), group in m[m.spatial_cluster_id.notna()].groupby(group_columns, dropna=False, sort=True):
        cid = f"{spatial_id}-N{len(rows):05d}"
        op = group[group.status_group.eq("operating") & ~group.excluded]
        pipe = group[group.status_group.isin(["under_construction", "planned", "on_hold"]) & ~group.excluded]
        weights = group.avg_mw_base.fillna(0).clip(lower=0)
        if weights.sum() == 0:
            weights = group.avg_mw_raw.where(~group.excluded, 0).fillna(0).clip(lower=0)
        if weights.sum() == 0:
            weights = pd.Series(1.0, index=group.index)
        lat = float(np.average(group.lat, weights=weights))
        lon = float(np.average(group.lon, weights=weights))
        distances = geo.haversine_km(lat, lon, group.lat, group.lon)
        bound = float(np.max(distances))
        m.loc[group.index, "cluster_id"] = cid
        m.loc[group.index, "cluster_distance_km"] = distances
        m.loc[group.index, "member_radius_km"] = bound
        first = group.iloc[0]
        cap_weights = group.facility_mw.fillna(0)
        letters = group.capacity_tier.fillna("unknown").str.split("|").str[0].str[0]
        shares = cap_weights.groupby(letters).sum()
        tier_evidence = "|".join(f"{k}:{v / shares.sum():.3f}" for k, v in shares.items()) if shares.sum() > 0 else "unknown"
        # Nodes with an incomplete identity are single facilities; complete identities agree within a node.
        joint = sorted({token for value in group.identity_candidates.dropna().astype(str) for token in value.split("|") if token})
        levels = set(group.identity_level.dropna())
        rows.append(dict(site_id=cid, spatial_cluster_id=spatial_id, receiving_node_id=receiving,
            identity_level=next(iter(levels)) if len(levels) == 1 else "none",
            location_precision="centroid" if group.location_precision.eq("centroid").any() else "precise",
            identity_candidates="|".join(joint) or None,
            candidate_balancing_authorities="|".join(sorted({token for value in group.candidate_balancing_authorities.dropna().astype(str) for token in value.split("|") if token})) or None,
            candidate_isos="|".join(sorted({token for value in group.candidate_isos.dropna().astype(str) for token in value.split("|") if token})) or None,
            n_identity_candidates=len(joint),
            **{col: first[col] for col in GRID_COLUMNS}, lat_load_weighted=lat, lon_load_weighted=lon,
            lat=lat, lon=lon, name=f"{first.state_abb}: {cid}", county=_mode(group.county, weights),
            tier=_mode(group.tier, weights), operator_class=_mode(group.operator_class, weights),
            operator=_mode(group.operator, weights), hyperscale_share=float(weights[group.operator_class.isin(["hyperscale", "ai_campus"])].sum() / weights.sum()),
            series_id=first.series_id, is_proxy=bool(group.is_proxy.any()),
            retail_industrial_usd_per_mwh=first.retail_industrial_usd_per_mwh,
            retail_match=_mode(group.retail_match, weights), avg_load_mw=float(op.avg_mw_base.sum()),
            avg_mw=float(op.avg_mw_base.sum()), avg_mw_raw=float(group.avg_mw_raw.sum()), avg_mw_base=float(op.avg_mw_base.sum()),
            evidence_tier=tier_evidence, member_radius_km=bound, radius_km=radius,
            geographic_evidence="|".join(sorted(set(group.geographic_evidence))), model_eligible=bool(group.model_eligible.all()),
            n_members=len(group), n_operating=len(op), n_pipeline=len(pipe), n_unknown_capacity=int((~group.capacity_known).sum()),
            n_operating_unknown_capacity=int((~op.capacity_known).sum()), capacity_complete=bool(group.capacity_known.all()),
            capacity_mw_operating=float(op.facility_mw.sum()), capacity_mw_pipeline=float(pipe.facility_mw.sum()),
            it_mw_operating=float(op.it_mw.sum()), inventory_source=source, is_synthetic=False,
            future_weight=0.0, future_weight_method="none_actual_inventory",
            price_evidence="|".join(sorted(set(group.price_evidence)))))
    spatial["n_demand_nodes"] = spatial.spatial_cluster_id.map(m.groupby("spatial_cluster_id").cluster_id.nunique())
    return pd.DataFrame(rows, columns=CLUSTER_COLUMNS), m, spatial


def build_inventory(root: Path, cfg: dict, tier_params: dc_load.TierParams) -> dict:
    """Build without writes/downloads; inventory options live in cfg.demand.inventory.

    source: national (default) or pnnl; radius_km: positive, normally 50 or 100;
    geography: conus (default) or us; include_pnnl_supplement: true (default).
    Input paths use the existing inputs national_dir, capacity_dir, production_sites,
    geo_dir and price_contract. Optional eia861_zip overrides the local 2024 archive.
    Missing-coordinate members have null cluster_id and remain in coverage. National
    pipeline membership is fixed only when the selected inventory identifies it.
    """
    root = Path(root)
    options = cfg.get("demand", {}).get("inventory", {})
    source = options.get("source", "national")
    radius = float(options.get("radius_km", 50))
    geography = options.get("geography", "conus")
    if source not in {"national", "pnnl"}:
        raise ValueError("source must be national or pnnl")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius_km must be finite and positive")
    if geography not in {"conus", "us"}:
        raise ValueError("geography must be conus or us")
    inputs = cfg["inputs"]
    national_dir = root / inputs["national_dir"]
    national = pd.read_csv(national_dir / "us_datacenters_clean.csv", dtype={"row_id": str})
    national = quarantine_future_operating(national, cfg.get("demand", {}).get("data_vintage_year"))
    capacity = pd.read_csv(root / inputs["capacity_dir"] / "pnnl_capacity.csv", dtype={"key": str})
    production_path = root / inputs["production_sites"]
    production = pd.read_parquet(production_path) if production_path.suffix == ".parquet" else pd.read_csv(production_path)
    _unique(national, "row_id")
    _unique(capacity, "key")
    _unique(production, "site_id")
    for table in [national, capacity]:
        for column in ["lat", "lon", "it_mw_harmonised", "facility_mw_harmonised"]:
            table[column] = pd.to_numeric(table[column], errors="coerce")
    links_path = national_dir / "national_links.csv"
    links = pd.read_csv(links_path) if links_path.exists() else pd.DataFrame()
    owners, evidence = _link_pnnl(national, capacity, links)
    members, unit_keys, by_national = _source_members(national, capacity, owners, evidence, source,
                                                    options.get("include_pnnl_supplement", True))
    status_evidence = _status_evidence(national, capacity, owners, by_national, source)
    for column in ["national_status_group", "pnnl_status_group", "status_conflict", "status_precedence", "inventory_status_group"]:
        members[column] = [status_evidence[r.source, r.source_record_id][column] for r in members.itertuples()]
    members = _geography(_loads(members, tier_params), root)
    all_members = members.copy()
    members = members[members.in_conus if geography == "conus" else members.in_us].copy()
    members = _grid_attributes(members, capacity, production, root, inputs, options.get("identity_candidates"))
    clusters, members, spatial = _cluster(members, source, radius)
    _unique(members, "facility_id")
    mx = members.set_index("row_id")
    selected = all_members.set_index("row_id")
    coverage = []
    for which, table in [("national", national), ("pnnl", capacity)]:
        for row in table.to_dict("records"):
            key = row["row_id" if which == "national" else "key"]
            direct_id = key if which == "national" else "PNNL:" + key
            canonical = direct_id if direct_id in selected.index else None
            if which == "pnnl" and owners[key] and source == "national":
                canonical = next(iter(owners[key])) if len(owners[key]) == 1 and "ambiguous" not in evidence[key] else None
            if which == "national" and source == "pnnl":
                matches = ["PNNL:" + k for k in by_national[key] if "PNNL:" + k in mx.index]
                node_ids = {mx.at[k, "cluster_id"] for k in matches if pd.notna(mx.at[k, "cluster_id"])}
                canonical = matches[0] if len(node_ids) == 1 else None
            member = mx.loc[canonical] if canonical in mx.index else None
            original = selected.loc[direct_id] if direct_id in selected.index else None
            state = row.get("state" if which == "national" else "state_abb")
            has_xy = bool(pd.notna(row["lat"]) and pd.notna(row["lon"]) and -90 <= row["lat"] <= 90 and -180 <= row["lon"] <= 180)
            outside = ((state in {"AK", "HI"} and geography == "conus") or
                       (_value(state) is not None and state not in US_STATES))
            if which == "national" and row["row_role"] != "facility_row":
                disposition = "duplicate_campus_row"
            elif which == "national" and row.get("future_operating_year_conflict", False):
                disposition = "unresolved_future_operating_year"
            elif which == "pnnl" and key not in unit_keys:
                disposition = "nonindependent_pnnl_object"
            elif outside:
                disposition = "outside_conus" if geography == "conus" else "outside_us"
            elif member is not None:
                disposition = "included" if direct_id == canonical else "linked_evidence"
                if not has_xy:
                    disposition = "missing_coordinates"
            elif which == "pnnl" and owners[key]:
                disposition = "unresolved_overlap" if "ambiguous" in evidence[key] else "linked_evidence_unlocated"
            elif not has_xy:
                disposition = "missing_coordinates"
            else:
                disposition = "not_selected_source" if source == "pnnl" else "supplement_disabled"
            it = row["it_mw_harmonised"]
            spec = tier_params.tiers.get(CLASS_TO_TIER.get(str(row.get("operator_class")), "W"), tier_params.tiers["W"])
            coverage.append(dict(source=which, source_record_id=key, canonical_row_id=canonical,
                state=state, status_group=row.get("status_group", row.get("status")),
                source_status_group_before_date_check=row.get("source_status_group_before_date_check"),
                year_operational=row.get("year_operational"),
                future_operating_year_conflict=bool(row.get("future_operating_year_conflict", False)),
                **status_evidence[which, key],
                coverage_status=disposition, match_evidence=evidence[key] if which == "pnnl" else "national_master",
                linked_row_ids="|".join(sorted(owners[key])) if which == "pnnl" else key,
                cluster_id=member.cluster_id if member is not None else None,
                it_mw=it, facility_mw=row["facility_mw_harmonised"], capacity_known=pd.notna(it),
                avg_mw_raw=float(it * spec.occupancy * spec.utilization * spec.pue),
                excluded=bool(spec.excluded), missing_coordinates=not has_xy,
                is_independent=(row["row_role"] == "facility_row" if which == "national" else key in unit_keys),
                model_eligible=bool(member.model_eligible) if member is not None else False,
                selected_inventory_record=original is not None))
    coverage = pd.DataFrame(coverage)
    mapping = coverage[coverage.source.eq("national")].set_index("source_record_id")
    national = national.copy()
    national["cluster_id"] = national.row_id.map(mapping.cluster_id)
    national["inventory_coverage_status"] = national.row_id.map(mapping.coverage_status)
    for column in ["national_status_group", "pnnl_status_group", "status_conflict", "status_precedence", "inventory_status_group", "linked_row_ids"]:
        national[column] = national.row_id.map(mapping[column])
    for column in ["spatial_cluster_id", "receiving_node_id", "cluster_distance_km", "model_eligible"]:
        national[column] = national.row_id.map(mapping.canonical_row_id).map(mx[column])
    if source == "national":
        for old, new in [("it_mw_harmonised", "it_mw"), ("facility_mw_harmonised", "facility_mw")]:
            national["original_" + old] = national[old]
            national[old] = national.row_id.map(mx[new]).combine_first(national[old])
    national["inventory_capacity_source"] = national.row_id.map(mx.inventory_capacity_source)
    national["pnnl_keys"] = national.row_id.map(lambda k: "|".join(sorted(by_national[k])) or None)
    national["in_pnnl"] = national.pnnl_keys.notna()
    national["original_row_role"] = national.row_role
    national["pipeline_record_basis"] = "national_master" if source == "national" else "national_evidence_only"
    if source == "pnnl":
        # Do not mix national announcements with PNNL stock, including mixed-status campuses.
        national.loc[national.row_role.eq("facility_row"), "row_role"] = "source_evidence_only"
    supplemental_pipeline = members[members.source.eq("pnnl") & members.status_group.isin(["planned", "under_construction", "on_hold"])]
    if source == "national":
        supplemental_pipeline = supplemental_pipeline[~supplemental_pipeline.pnnl_key.map(lambda k: bool(owners[k]))]
    supplemental_pipeline = supplemental_pipeline.copy()
    if len(supplemental_pipeline):
        supplemental_pipeline["row_role"] = "facility_row"
        supplemental_pipeline["original_row_role"] = "facility_row"
        supplemental_pipeline["pipeline_record_basis"] = "pnnl_selected_inventory" if source == "pnnl" else "pnnl_supplement"
        supplemental_pipeline["state"] = supplemental_pipeline.state_abb
        supplemental_pipeline["in_pnnl"] = True
        supplemental_pipeline["pnnl_keys"] = supplemental_pipeline.pnnl_key
        supplemental_pipeline["linked_row_ids"] = supplemental_pipeline.pnnl_key.map(lambda k: "|".join(sorted(owners[k])) or None)
        supplemental_pipeline["it_mw_harmonised"] = supplemental_pipeline.it_mw
        supplemental_pipeline["facility_mw_harmonised"] = supplemental_pipeline.facility_mw
        supplemental_pipeline["capacity_mw"] = supplemental_pipeline.facility_mw
        supplemental_pipeline["capacity_basis"] = "facility"
        supplemental_pipeline["inventory_coverage_status"] = "included" if source == "pnnl" else "pnnl_supplement"
        # Preserve ancillary master evidence only for an unambiguous identity link.
        parent = supplemental_pipeline.pnnl_key.map(lambda k: next(iter(owners[k])) if len(owners[k]) == 1 else None)
        master = national.set_index("row_id")
        for column in ["campus_id", "campus_capacity_mw", "year_expected"]:
            if column in master:
                supplemental_pipeline[column] = parent.map(master[column])
        national = pd.concat([national, supplemental_pipeline.reindex(columns=national.columns)], ignore_index=True)
    _unique(national, "row_id")
    excluded = coverage[coverage.coverage_status.isin(["outside_conus", "outside_us"])].copy()
    return dict(clusters=clusters, members=members, national=national, coverage=coverage,
                spatial_summary=spatial, excluded_geography=excluded)


def build_regional_nodes(root: Path, cfg: dict, tier_params: dc_load.TierParams,
                         members: pd.DataFrame | None = None) -> pd.DataFrame:
    """Independent zero-stock future nodes: highest-net-count PeeringDB point/state.

    Uses inputs.siting_dir/layers/peeringdb_facilities_us.csv and the local Census
    state polygons. CONUS gives 49 states/DC, us gives 51 including AK/HI. Weights
    are raw net_count, independent of inventory source/radius; actual nodes have
    future_weight=0. States with no positive-count located facility get a state
    representative point and the explicitly assumed ``regional_nodes`` option
    ``missing_state_weight`` (default 1), never a fabricated facility count.

    ``future_allocation.regional_units`` selects ``state`` (default: one unit per
    state) or ``state_ba``: the state weight is split across the balancing
    authorities of the state's located inventory members with a resolved BA
    (identity level utility_ba or ba) by their capacity-derived load, so that a
    residual unit carries one BA/ISO identity instead of the representative
    point's. A state without a resolved-BA member keeps one state unit. Unit
    points are load-weighted member centroids: allocation-scenario locations,
    never observed facilities, and never usable for private-wire distances.

    Return this frame separately from stock/members. geographic_evidence is always
    regional_proxy; regional_grid_evidence preserves the facility lookup evidence.
    Utility is never assigned to a residual unit. The caller selects this future
    allocation scenario and normalizes the weights.
    """
    root = Path(root)
    inputs = cfg["inputs"]
    inventory = cfg.get("demand", {}).get("inventory", {})
    geography = inventory.get("geography", "conus")
    if geography not in {"conus", "us"}:
        raise ValueError("geography must be conus or us")
    floor = float(inventory.get("regional_nodes", {}).get("missing_state_weight", 1.0))
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("regional_nodes.missing_state_weight must be finite and positive")
    units = str(cfg.get("demand", {}).get("future_allocation", {}).get("regional_units", "state"))
    if units not in {"state", "state_ba"}:
        raise ValueError("future_allocation.regional_units must be state or state_ba")
    if units == "state_ba" and members is None:
        raise ValueError("state_ba regional units require the inventory members")
    path = root / "data/raw/geo/cb_2023_us_state_5m.zip"
    if not path.exists():
        raise FileNotFoundError(f"regional nodes require local state polygons: {path}")
    states = _load_polygon(path, ["STUSPS"])
    requested = CONUS_STATES if geography == "conus" else US_STATES
    states = states[states.STUSPS.isin(requested)].dissolve(by="STUSPS").sort_index()
    if set(states.index) != requested:
        raise ValueError("state polygons do not cover the requested geography")
    facilities = pd.read_csv(root / inputs["siting_dir"] / "layers/peeringdb_facilities_us.csv")
    for column in ["lat", "lon", "net_count"]:
        facilities[column] = pd.to_numeric(facilities[column], errors="coerce")
    facilities = facilities[_valid_xy(facilities)].copy()
    facilities["state_abb"] = geo.assign_polygon_attribute(facilities.lat, facilities.lon, states.reset_index(), "STUSPS", max_distance_km=None)
    facilities = facilities[facilities.state_abb.isin(requested) & (facilities.net_count > 0)]
    facilities = facilities.sort_values(["net_count", "name", "lat", "lon"], ascending=[False, True, True, True]).drop_duplicates("state_abb").set_index("state_abb")
    shares: dict[str, list[dict]] = {}
    if units == "state_ba" and len(members):
        resolved = members[_valid_xy(members) & members.identity_level.isin(["utility_ba", "ba"])
                           & members.balancing_authority.map(lambda v: _value(v) is not None)
                           & ~_col(members, "excluded", False).astype(bool)]
        for state, part in resolved.groupby("state_abb"):
            weights = part.avg_mw_raw.fillna(0.0).clip(lower=0.0)
            if weights.sum() <= 0:
                continue
            for ba, sub in part.groupby(part.balancing_authority.map(_value)):
                w = weights.loc[sub.index]
                if w.sum() <= 0:
                    continue
                shares.setdefault(str(state), []).append(dict(
                    ba=str(ba), share=float(w.sum() / weights.sum()),
                    lat=float(np.average(sub.lat, weights=w)), lon=float(np.average(sub.lon, weights=w))))
    rows = []
    for state, polygon in states.iterrows():
        if state in facilities.index:
            facility = facilities.loc[state]
            lat, lon, count, name = facility.lat, facility.lon, float(facility.net_count), facility["name"]
            method, weight, precision = "peeringdb_max_net_count", count, "source_point"
        else:
            point = polygon.geometry.representative_point()
            lat, lon, count, name = point.y, point.x, 0.0, f"{state} regional proxy"
            method, weight, precision = "missing_state_floor", floor, "centroid_only"
        base = dict(pnnl_key=None, state_abb=state, state=state, county=None, iso=None,
                    operator=None, operator_class="unknown", status_group="planned",
                    facility_mw=0.0, it_mw=0.0, capacity_tier="regional_proxy", net_count=count)
        if state in shares:
            for unit in shares[state]:
                rows.append(dict(base, row_id=f"REGIONAL:{state}:{unit['ba']}", facility_id=None, source="regional_proxy",
                                 name=f"{name} | {unit['ba']} share", lat=unit["lat"], lon=unit["lon"],
                                 coordinate_precision="allocation_scenario_point", regional_ba=unit["ba"],
                                 future_weight=weight * unit["share"], future_weight_method=method + "_x_resolved_ba_load_share"))
        else:
            rows.append(dict(base, row_id=f"REGIONAL:{state}", facility_id=None, source="regional_proxy", name=name,
                             lat=lat, lon=lon, coordinate_precision=precision, regional_ba=None,
                             future_weight=weight, future_weight_method=method))
    proxy = _geography(_loads(pd.DataFrame(rows), tier_params), root)
    production_path = root / inputs["production_sites"]
    production = pd.read_parquet(production_path) if production_path.suffix == ".parquet" else pd.read_csv(production_path)
    capacity = pd.DataFrame(columns=["key", "layer", "group_id", "group_role"])
    proxy = _grid_attributes(proxy, capacity, production, root, inputs, {})
    frame, unit_members, _spatial = _cluster(proxy, "regional", 0.001)
    if len(frame) != len(proxy):
        raise ValueError("every regional residual unit must form its own node")
    owner = unit_members.set_index("cluster_id").row_id
    px = proxy.set_index("row_id")
    frame["site_id"] = frame.site_id.map(owner)
    frame["spatial_cluster_id"] = frame.site_id
    frame["receiving_node_id"] = frame.site_id
    frame["regional_grid_evidence"] = frame.geographic_evidence
    frame["geographic_evidence"] = "regional_proxy"
    frame["regional_source_name"] = frame.site_id.map(px.name)
    for column in ["net_count", "future_weight", "future_weight_method"]:
        frame[column] = frame.site_id.map(px[column])
    ba = frame.site_id.map(px.regional_ba)
    # A residual unit has at most a balancing-authority identity, never a utility.
    frame["utility_name"] = pd.Series(None, index=frame.index, dtype=object)
    frame["balancing_authority"] = ba.where(ba.notna(), None).astype(object)
    iso = ba.map(_iso_of_ba)
    frame["iso"] = iso.where(iso.notna(), frame.iso).astype(object)
    frame["region"] = frame.iso.map(lambda v: {"NONISO_SE": "SOUTHEAST", "NONISO_W": "WEST"}.get(v, v)).astype(object)
    # The unit's market now comes from its balancing authority, which can differ from the market of its representative
    # point: re-map a price series of another market to this market's hub, as _grid_attributes did for the point.
    reselected = reselect_iso_series(frame.assign(row_id=frame.site_id), _available_series(production, root, inputs))
    moved = reselected.series_iso_reselected.to_numpy(dtype=bool)
    frame["series_id"] = reselected.series_id.to_numpy()
    if "price_evidence" in frame:
        frame.loc[moved, "price_evidence"] = "mapped_series_iso_reselected"
    frame["identity_level"] = np.where(ba.notna(), "ba", "none")
    frame["location_precision"] = "regional"
    for column in ("identity_candidates", "candidate_balancing_authorities", "candidate_isos"):
        frame[column] = pd.Series(None, index=frame.index, dtype=object)
    frame["n_identity_candidates"] = 0
    frame["is_synthetic"] = True
    frame["is_proxy"] = True
    frame["capacity_complete"] = False
    frame["n_members"] = 0
    frame["n_pipeline"] = 0
    frame["member_radius_km"] = 0.0
    frame["evidence_tier"] = "regional_proxy"
    return frame.sort_values(["state_abb", "site_id"]).reset_index(drop=True)
