"""Spatial analysis of the two capacity tables: neighbourhoods, clusters, aggregates, coverage gaps."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import geo

RADII = (10.0, 50.0, 100.0)
GW_SCALE_MW = 2000.0  # planned / under-construction records at or above this are flagged as GW-scale announcements
STATUS_GROUPS = ("operating", "under_construction", "planned", "on_hold", "unknown")
SITE_COLUMNS = [
    "site_id",
    "name",
    "operator",
    "operator_class",
    "state",
    "county",
    "iso",
    "lat",
    "lon",
    "status_group",
    "capacity_mw",
    "capacity_kind",
    "coordinate_precision",
]


# ---------------------------------------------------------------------------------------------
# analysis units
# ---------------------------------------------------------------------------------------------
def pnnl_sites(table: pd.DataFrame) -> pd.DataFrame:
    """One row per PNNL object that carries its own load: excluded duplicates and campus polygons whose
    members already carry capacity are dropped so nothing is counted twice."""
    t = table[~table["exclude_from_analysis"].astype(bool)].copy()
    member_cap = t[t["layer"] != "campus"].groupby("group_id")["facility_mw_harmonised"].sum()
    has_members = t["group_id"].map(member_cap).fillna(0) > 0
    t = t[~((t["layer"] == "campus") & has_members)]
    status = t["status"].map(
        lambda s: (
            s
            if s in STATUS_GROUPS
            else ("operating" if s == "existing_mapped_status_unverified" else "unknown")
        )
    )
    out = pd.DataFrame(
        {
            "site_id": t["key"],
            "name": t["name"],
            "operator": t["operator_canon"],
            "operator_class": t["operator_class"],
            "state": t["state_abb"],
            "county": t["county"],
            "iso": t["iso"],
            "lat": t["lat"],
            "lon": t["lon"],
            "status_group": status.values,
            "capacity_mw": t["facility_mw_harmonised"],
            "capacity_kind": np.where(
                t["capacity_tier"].str.startswith("C_"), "estimate", "matched"
            ),
            "coordinate_precision": "atlas_geometry",
            "status_raw": t["status"],
            "capacity_tier": t["capacity_tier"],
            "group_id": t["group_id"],
            "layer": t["layer"],
        }
    )
    return out.reset_index(drop=True)


def national_sites(table: pd.DataFrame) -> pd.DataFrame:
    t = table.dropna(subset=["lat", "lon"]).copy()
    if "row_role" in t.columns:
        t = t[t["row_role"] == "facility_row"]
    out = pd.DataFrame(
        {
            "site_id": t["row_id"],
            "name": t["name"],
            "operator": t["operator_canon"],
            "operator_class": t["operator_class"],
            "state": t["state"],
            "county": t["county"],
            "iso": t.get("iso"),
            "lat": t["lat"],
            "lon": t["lon"],
            "status_group": t["status_group"],
            "capacity_mw": t["facility_mw_harmonised"],
            "capacity_kind": np.where(t["capacity_mw"].notna(), "reported", "missing"),
            "coordinate_precision": t["coordinate_precision"],
            "campus_id": t["campus_id"],
            "in_pnnl": t["in_pnnl"],
            "city": t["city"],
        }
    )
    # announced GW-scale "energy campus" projects dominate pipeline sums; flag them so they can be set aside
    out["gw_scale_announcement"] = out["status_group"].isin(["planned", "under_construction"]) & (
        out["capacity_mw"] >= GW_SCALE_MW
    )
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def _metrics(sub: pd.DataFrame) -> dict:
    cap = sub["capacity_mw"].fillna(0.0)
    n = len(sub)
    st = sub["status_group"].fillna("unknown")
    ops = sub["operator"].dropna()
    m = {
        "n_sites": n,
        "capacity_mw_sum": float(cap.sum()),
        "n_with_capacity": int(sub["capacity_mw"].notna().sum()),
    }
    for s in STATUS_GROUPS:
        m[f"n_{s}"] = int((st == s).sum())
        m[f"capacity_mw_{s}"] = float(cap[st == s].sum())
    m["n_pipeline"] = m["n_under_construction"] + m["n_planned"]
    m["capacity_mw_pipeline"] = m["capacity_mw_under_construction"] + m["capacity_mw_planned"]
    m["pipeline_share_sites"] = m["n_pipeline"] / n if n else math.nan
    m["pipeline_share_capacity"] = (
        m["capacity_mw_pipeline"] / m["capacity_mw_sum"] if m["capacity_mw_sum"] > 0 else math.nan
    )
    m["n_operators_known"] = int(ops.nunique())
    m["n_operator_unknown"] = int(sub["operator"].isna().sum())
    if len(ops):
        by_op = cap[sub["operator"].notna()].groupby(ops).sum()
        by_n = ops.value_counts()
        m["top_operator_by_sites"] = by_n.index[0]
        m["top_operator_site_share"] = float(by_n.iloc[0] / len(ops))
        if by_op.sum() > 0:
            shares = by_op / by_op.sum()
            m["top_operator_by_capacity"] = shares.idxmax()
            m["top_operator_capacity_share"] = float(shares.max())
            m["hhi_capacity"] = float((shares**2).sum())
        else:
            m["top_operator_by_capacity"], m["top_operator_capacity_share"], m["hhi_capacity"] = (
                None,
                math.nan,
                math.nan,
            )
    else:
        m.update(
            top_operator_by_sites=None,
            top_operator_site_share=math.nan,
            top_operator_by_capacity=None,
            top_operator_capacity_share=math.nan,
            hhi_capacity=math.nan,
        )
    cls = sub["operator_class"].fillna("unknown")
    hyper = cls.isin(["hyperscale", "ai_campus"])
    m["hyperscale_site_share"] = float(hyper.mean()) if n else math.nan
    m["hyperscale_capacity_share"] = (
        float(cap[hyper].sum() / cap.sum()) if cap.sum() > 0 else math.nan
    )
    m["n_estimated_capacity"] = (
        int((sub["capacity_kind"] == "estimate").sum()) if "capacity_kind" in sub else 0
    )
    m["n_centroid_only_coordinates"] = (
        int((sub["coordinate_precision"] == "centroid_only").sum())
        if "coordinate_precision" in sub
        else 0
    )
    if "gw_scale_announcement" in sub:
        gw = sub["gw_scale_announcement"].fillna(False).astype(bool)
        m["n_gw_scale_announcements"] = int(gw.sum())
        m["capacity_mw_gw_scale_announcements"] = float(cap[gw].sum())
        m["capacity_mw_pipeline_excl_gw_scale"] = m["capacity_mw_pipeline"] - float(cap[gw].sum())
    return m


def neighbourhoods(sites: pd.DataFrame, radii=RADII) -> pd.DataFrame:
    """Full-circle statistics around every site (self included) for each radius."""
    lat, lon = sites["lat"].to_numpy(float), sites["lon"].to_numpy(float)
    rows = []
    for r in radii:
        nb = geo.neighbors_within(lat, lon, r, include_self=True)
        for i, idx in enumerate(nb):
            m = _metrics(sites.iloc[idx])
            m.update(site_id=sites.iloc[i]["site_id"], radius_km=r)
            rows.append(m)
    cols = ["site_id", "radius_km"] + [c for c in rows[0] if c not in ("site_id", "radius_km")]
    return pd.DataFrame(rows)[cols]


def clusters(
    sites: pd.DataFrame, radius_km: float, method: str = "radius_cover", min_samples: int = 3
):
    """Exclusive clusters; returns (membership, summary)."""
    lat, lon = sites["lat"].to_numpy(float), sites["lon"].to_numpy(float)
    if method == "radius_cover":
        labels, centers = geo.radius_cover(lat, lon, radius_km)
    elif method == "dbscan":
        labels = geo.dbscan_clusters(lat, lon, radius_km, min_samples)
        centers = None
    else:
        raise ValueError(method)
    mem = pd.DataFrame({"site_id": sites["site_id"], "cluster_id": labels})
    rows = []
    for k, idx in mem.groupby("cluster_id").indices.items():
        sub = sites.iloc[idx]
        if centers is not None:
            c = centers[k]
            clat, clon = lat[c], lon[c]
            center_id = sites.iloc[c]["site_id"]
        else:
            clat, clon = float(np.mean(lat[idx])), float(np.mean(lon[idx]))
            center_id = None
        d = geo.haversine_km(clat, clon, lat[idx], lon[idx])
        m = _metrics(sub)
        label = sub.iloc[int(np.argmin(d))]
        # place label: county of the centre site, else its city, else the nearest member with a county
        place = (
            label["county"]
            if isinstance(label["county"], str)
            else (label.get("city") if isinstance(label.get("city"), str) else None)
        )
        if place is None:
            with_county = sub[sub["county"].notna()]
            place = with_county.iloc[0]["county"] if len(with_county) else label["state"]
        m.update(
            cluster_id=f"{method[:2].upper()}{int(radius_km)}-{k:04d}",
            method=method,
            radius_km=radius_km,
            center_site_id=center_id,
            center_lat=clat,
            center_lon=clon,
            max_center_distance_km=float(np.max(d)) if len(idx) else 0.0,
            label_county=place,
            label_state=label["state"],
            label_iso=label.get("iso"),
            member_site_ids="|".join(sub["site_id"].astype(str)),
        )
        rows.append(m)
    summary = (
        pd.DataFrame(rows).sort_values("capacity_mw_sum", ascending=False).reset_index(drop=True)
    )
    mem["cluster_id"] = [f"{method[:2].upper()}{int(radius_km)}-{k:04d}" for k in labels]
    return mem, summary


def aggregate(sites: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, sub in sites.groupby(by, dropna=False):
        m = _metrics(sub)
        m[by] = key
        rows.append(m)
    return pd.DataFrame(rows).sort_values("capacity_mw_sum", ascending=False).reset_index(drop=True)


def operator_table(sites: pd.DataFrame, top: int = 30) -> pd.DataFrame:
    s = sites.copy()
    s["operator"] = s["operator"].fillna("Unknown / undisclosed")
    g = s.groupby("operator")
    out = g.agg(
        n_sites=("site_id", "size"),
        capacity_mw_sum=("capacity_mw", "sum"),
        n_states=("state", "nunique"),
        n_operating=("status_group", lambda x: int((x == "operating").sum())),
        n_under_construction=("status_group", lambda x: int((x == "under_construction").sum())),
        n_planned=("status_group", lambda x: int((x == "planned").sum())),
    )
    caps = s.pivot_table(
        index="operator", columns="status_group", values="capacity_mw", aggfunc="sum"
    ).fillna(0.0)
    caps.columns = [f"capacity_mw_{c}" for c in caps.columns]
    out = out.join(caps).sort_values("capacity_mw_sum", ascending=False)
    return out.head(top).reset_index()


def nearest_distance(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """For each row of ``a``, nearest row of ``b`` (site_id, km)."""
    tree = BallTree(np.radians(b[["lat", "lon"]].to_numpy(float)), metric="haversine")
    d, i = tree.query(np.radians(a[["lat", "lon"]].to_numpy(float)), k=1)
    return pd.DataFrame(
        {
            "site_id": a["site_id"].to_numpy(),
            "nearest_site_id": b["site_id"].to_numpy()[i[:, 0]],
            "nearest_km": d[:, 0] * geo.EARTH_RADIUS_KM,
        }
    )


def coverage_gap(national: pd.DataFrame, pnnl: pd.DataFrame, km: float = 2.0) -> pd.DataFrame:
    op = national[national["status_group"] == "operating"]
    nd = nearest_distance(op, pnnl)
    nd["pnnl_within_km"] = nd["nearest_km"] <= km
    return op.merge(nd, on="site_id")


def pipeline_around_pnnl(
    pnnl: pd.DataFrame, national: pd.DataFrame, radii=(10.0, 50.0)
) -> pd.DataFrame:
    """Planned / under-construction national capacity within radius of every PNNL site."""
    pipe = national[national["status_group"].isin(["under_construction", "planned"])]
    tree = BallTree(np.radians(pipe[["lat", "lon"]].to_numpy(float)), metric="haversine")
    out = pnnl[["site_id", "name", "operator", "state", "lat", "lon", "capacity_mw"]].copy()
    for r in radii:
        ind = tree.query_radius(
            np.radians(pnnl[["lat", "lon"]].to_numpy(float)), r=r / geo.EARTH_RADIUS_KM
        )
        out[f"pipeline_n_{int(r)}km"] = [len(i) for i in ind]
        cap = pipe["capacity_mw"].fillna(0.0).to_numpy()
        out[f"pipeline_mw_{int(r)}km"] = [float(cap[i].sum()) for i in ind]
    return out


def smr_hubs(cluster_summary: pd.DataFrame, min_operating_mw: float = 300.0) -> pd.DataFrame:
    return cluster_summary[cluster_summary["capacity_mw_operating"] >= min_operating_mw].copy()
