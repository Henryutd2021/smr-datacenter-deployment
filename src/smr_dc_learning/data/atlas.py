"""Build the data-center site inventory from the PNNL IM3 Open Source Data Center Atlas.

The atlas has three layers (``point``, ``building``, ``campus``) that overlap: 268 building
footprints lie inside campus polygons and a dozen points lie inside buildings or campuses. A *site*
is therefore a campus (with the buildings it contains folded in), a building outside any campus, or
a point outside any polygon. Each site is assigned a grid region from the ISO/non-ISO polygons and
an operator class used later by the power estimator.
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import pandas as pd

REGION_BY_NAME = {
    "PJM INTERCONNECTION, LLC": "PJM",
    "MIDCONTINENT INDEPENDENT TRANSMISSION SYSTEM OPERATOR, INC..": "MISO",
    "ELECTRIC RELIABILITY COUNCIL OF TEXAS, INC.": "ERCOT",
    "CALIFORNIA INDEPENDENT SYSTEM OPERATOR": "CAISO",
    "SOUTHWEST POWER POOL": "SPP",
    "NEW YORK INDEPENDENT SYSTEM OPERATOR": "NYISO",
    "ISO NEW ENGLAND INC.": "ISONE",
    "Southeast (non-ISO)": "SOUTHEAST",
    "West (non-ISO)": "WEST",
    "Alaska (non-ISO)": "ALASKA",
    "Hawaii (non-ISO)": "HAWAII",
}
MODELLED_REGIONS = ("PJM", "MISO", "ERCOT", "CAISO", "SPP", "NYISO", "ISONE", "SOUTHEAST", "WEST")

_HYPERSCALE = ("amazon", "aws", "google", "microsoft", "meta", "facebook", "apple", "oracle", "x.ai", "xai", "openai")
_COLOCATION = (
    "equinix", "digital realty", "qts", "quality technology", "flexential", "cyrusone", "ntt", "coresite", "switch",
    "stack", "iron mountain", "sabey", "aligned", "vantage", "compass", "databank", "cologix", "tierpoint", "evoque",
    "lumen", "centersquare", "cyxtera", "edgeconnex", "h5", "expedient", "element critical", "365", "novva", "prime",
    "edged", "t5", "corscale", "ascent", "dartpoints", "1547", "cologix", "netrality", "hivelocity", "colo", "data center",
    "datacenter", "internap", "inap", "rackspace", "cloudhq", "skybox", "yondr", "landmark", "us signal", "fibernet",
    "peak 10", "involta", "fifteenfortyseven", "tract", "quantum loophole", "green mountain", "pointone", "vapor",
    "atlantic metro", "digital fortress", "opus", "datasite", "serverfarm", "cyrus", "crown castle", "zayo", "verizon",
    "at&t", "comcast", "cox", "level 3", "windstream", "frontier", "sprint", "t-mobile", "centurylink",
)
_PUBLIC = (
    "national security agency", "nasa", "sandia", "oak ridge", "los alamos", "lawrence", "argonne", "idaho national",
    "national laboratory", "university", "college", "nist", "noaa", "usda", "irs", "state of", "county", "city of",
    "air force", "army", "navy", "ncar", "national center", "department of", "federal", "social security", "veterans",
    "fbi", "cia", "dhs", "nih", "cdc", "school", "institute", "supercomput", "hpc", "corporation for atmospheric",
)


def classify_operator(operator: str | None, name: str | None = None) -> str:
    text = " ".join(x for x in (operator, name) if x).lower()
    if not text.strip():
        return "unknown"
    if any(k in text for k in _HYPERSCALE):
        return "hyperscale"
    if any(k in text for k in _PUBLIC):
        return "public"
    if any(k in text for k in _COLOCATION):
        return "colocation"
    return "enterprise" if operator else "unknown"


def _dedupe(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop exact duplicate features (same id and geometry); give remaining repeated ids a suffix."""
    g = g.copy()
    g["_wkb"] = g.geometry.to_wkb()
    g = g.drop_duplicates(["id", "_wkb"]).drop(columns="_wkb")
    dup = g.groupby("id").cumcount()
    g["uid"] = g["id"].astype(str).where(dup == 0, g["id"].astype(str) + "-" + (dup + 1).astype(str))
    return g.reset_index(drop=True)


def _read_layers(gpkg: Path | str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    b = _dedupe(gpd.read_file(gpkg, layer="building"))
    c = _dedupe(gpd.read_file(gpkg, layer="campus"))
    p = _dedupe(gpd.read_file(gpkg, layer="point"))
    return b, c, p


def build_sites(gpkg: Path | str, iso_geojson: Path | str) -> gpd.GeoDataFrame:
    b, c, p = _read_layers(gpkg)
    # buildings inside campuses
    within = gpd.sjoin(b[["uid", "sqft", "geometry"]], c[["uid", "geometry"]].rename(columns={"uid": "campus_uid"}),
                       predicate="within", how="inner")
    within = within.drop_duplicates("uid")  # a building straddling two campus polygons counts once
    inside_ids = set(within.uid)
    per_campus = within.groupby("campus_uid").agg(n_buildings=("uid", "size"), building_sqft=("sqft", "sum"))

    campus = c.copy()
    campus["site_id"] = "c-" + campus["uid"]
    campus["layer"] = "campus"
    campus["campus_sqft"] = campus["sqft"]
    campus = campus.merge(per_campus, left_on="uid", right_index=True, how="left")
    campus["n_buildings"] = campus["n_buildings"].fillna(0).astype(int)

    bld = b[~b["uid"].isin(inside_ids)].copy()
    bld["site_id"] = "b-" + bld["uid"]
    bld["layer"] = "building"
    bld["building_sqft"] = bld["sqft"]
    bld["campus_sqft"] = float("nan")
    bld["n_buildings"] = 1

    polys = pd.concat([b[["geometry"]], c[["geometry"]]], ignore_index=True)
    polys = gpd.GeoDataFrame(polys, geometry="geometry", crs=b.crs)
    pin = gpd.sjoin(p[["uid", "geometry"]], polys, predicate="within", how="inner")
    pts = p[~p["uid"].isin(set(pin.uid))].copy()
    pts["site_id"] = "p-" + pts["uid"]
    pts["layer"] = "point"
    pts["building_sqft"] = float("nan")
    pts["campus_sqft"] = float("nan")
    pts["n_buildings"] = 0

    cols = ["site_id", "layer", "id", "name", "operator", "state", "state_abb", "county", "county_id",
            "building_sqft", "campus_sqft", "n_buildings", "geometry"]
    sites = pd.concat([campus[cols], bld[cols], pts[cols]], ignore_index=True)
    sites = gpd.GeoDataFrame(sites, geometry="geometry", crs=b.crs)
    rep = sites.geometry.representative_point()
    sites["lon"] = rep.x
    sites["lat"] = rep.y

    iso = gpd.read_file(iso_geojson)[["NAME", "geometry"]].to_crs(sites.crs)
    pts_gdf = gpd.GeoDataFrame(sites[["site_id"]], geometry=rep, crs=sites.crs)
    joined = gpd.sjoin(pts_gdf, iso, predicate="within", how="left").drop_duplicates("site_id")
    sites["region"] = joined.set_index("site_id").loc[sites.site_id, "NAME"].map(REGION_BY_NAME).values
    sites = sites[sites["region"].notna()].copy()
    sites["in_modelled_grid"] = sites["region"].isin(MODELLED_REGIONS)
    sites["operator_class"] = [classify_operator(o, n) for o, n in zip(sites["operator"], sites["name"])]
    return sites.reset_index(drop=True)


def sites_to_table(sites: gpd.GeoDataFrame) -> pd.DataFrame:
    return pd.DataFrame(sites.drop(columns="geometry"))
