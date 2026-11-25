"""Private-wire (co-location) pools: connected components, per demand region, of the T1 edges (<= 15 km)
between usable sites and colo-flagged clusters, each with its own plant slots, earliest order year, lead time and
(segment, pool) cells; a colo plant also uses a plant slot of its pool's region."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from smr_dc_learning.commercialization.schema import COLO_CELL_COLUMNS, COLO_SLOT_COLUMNS
from smr_dc_learning.commercialization.supply import site_plants, slot_multiplier

POOL_COLUMNS = ["pool_id", "mode", "region", "n_clusters", "n_sites", "earliest_order_year", "lead_years", "max_plants", "colo_mw",
                "cap_mw"]
POOL_SITE_COLUMNS = ["pool_id", "site_id", "site_region", "plants", "earliest"]


@dataclass
class ColoPools:
    pools: pd.DataFrame        # POOL_COLUMNS, one row per pool (colo_mw: colo-flagged MW of its clusters; cap_mw: sum of its cells)
    clusters: pd.DataFrame     # pool_id, cluster_id, colo_mw
    sites: pd.DataFrame        # POOL_SITE_COLUMNS: each usable site in at most one pool
    cells: pd.DataFrame        # COLO_CELL_COLUMNS: sum_t x[s, mode, t] <= cap_mw
    slots: pd.DataFrame        # COLO_SLOT_COLUMNS: sum_{tau<=t} n[mode, tau] <= cum_plants
    unpooled_colo_mw: float    # colo-flagged MW of clusters without a usable T1 site: no private wire can serve them


def mode_of(pool_id: str) -> str:
    return f"colo:{pool_id}"


def components(edges: pd.DataFrame) -> dict:
    """cluster_id -> component root of the bipartite site-cluster graph (union-find over the edges)."""
    parent: dict = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s, c in zip(edges.site_id, edges.cluster_id, strict=True):
        ra, rb = find(("s", s)), find(("c", c))
        if ra != rb:
            parent[ra] = rb
    return {c: find(("c", c)) for c in set(edges.cluster_id)}


def build_pools(inp, cfg: dict, policy, segments: pd.DataFrame, members: pd.DataFrame) -> ColoPools:
    """Pools from ``inp.t1_edges``, the per-site plant rule of supply.py and the segment ``members`` (demand.MEMBER_COLUMNS,
    the third frame of demand.build_segments).

    Pool ids are ``<region>#<k>`` with k numbering the region's components by their smallest cluster id (``<region>#all``
    for the ``region`` pooling sensitivity, which merges a region's components into one pool). A site's plants serve one
    region: a site with T1 edges to clusters of its own region stays there, else it goes to its nearest cluster's region,
    so no site counts in two pools. Lead = median T1 lead of the pool's edges x the policy factor. Cells: cap = min(sum mw,
    demand.colocation_share_multiplier x sum colo_mw) over the pool's clusters in a segment (the multiplier lies in [0, 1])."""
    pooling, multiplier = cfg["delivery"]["colo"]["pooling"], float(cfg["demand"]["colocation_share_multiplier"])
    h = cfg["horizon"]
    years = range(int(h["first_order_year"]), int(h["last_order_year"]) + 1)
    sites = site_plants(inp, cfg)[["site_id", "region", "plants", "earliest"]].rename(columns={"region": "site_region"})
    m = pd.DataFrame(members).merge(segments[["segment_id", "region"]], on="segment_id", how="inner")
    cm = m[m.colo_mw > 0]
    colo_mw, cl_region = cm.groupby("cluster_id").colo_mw.sum(), cm.groupby("cluster_id").region.first()
    e = inp.t1_edges.merge(sites, on="site_id", how="inner")
    e = e[e.cluster_id.isin(cl_region.index)].assign(region=lambda d: d.cluster_id.map(cl_region))
    home = (e.assign(foreign=e.region != e.site_region).sort_values(["site_id", "foreign", "distance_km", "region"])
            .drop_duplicates("site_id").set_index("site_id").region)
    e = e[e.region == e.site_id.map(home)]
    factor = float(policy.lead_time_factor)
    pools, cl_rows, site_rows = [], [], []
    for region, er in e.groupby("region", sort=True):
        if pooling == "region":
            groups = {"all": sorted(set(er.cluster_id))}
        else:
            by_root = defaultdict(list)
            for c, root in components(er).items():
                by_root[root].append(c)
            parts = sorted((sorted(cs) for cs in by_root.values()), key=lambda cs: cs[0])
            groups = {str(k): cs for k, cs in enumerate(parts, start=1)}
        for k, cs in groups.items():
            pid = f"{region}#{k}"
            ep = er[er.cluster_id.isin(cs)]
            ps = ep.drop_duplicates("site_id").sort_values("site_id")
            med = ep.interconnection_lead_years.median()
            if pd.isna(med):
                raise ValueError(f"pool {pid} has no T1 lead")
            pools.append(dict(pool_id=pid, mode=mode_of(pid), region=region, n_clusters=len(cs), n_sites=len(ps),
                              earliest_order_year=int(ps.earliest.min()), lead_years=float(med) * factor,
                              max_plants=int(ps.plants.sum()), colo_mw=float(colo_mw.reindex(cs).sum())))
            cl_rows += [dict(pool_id=pid, cluster_id=c, colo_mw=float(colo_mw[c])) for c in cs]
            site_rows += [dict(pool_id=pid, site_id=s, site_region=r, plants=int(p), earliest=int(y))
                          for s, r, p, y in zip(ps.site_id, ps.site_region, ps.plants, ps.earliest, strict=True)]
    pools = pd.DataFrame(pools, columns=POOL_COLUMNS[:-1])
    clusters = pd.DataFrame(cl_rows, columns=["pool_id", "cluster_id", "colo_mw"])
    psites = pd.DataFrame(site_rows, columns=POOL_SITE_COLUMNS)
    g = m.merge(clusters[["pool_id", "cluster_id"]], on="cluster_id", how="inner")
    g = g.groupby(["segment_id", "pool_id"], sort=True).agg(mw=("mw", "sum"), colo_mw=("colo_mw", "sum")).reset_index()
    g["cap_mw"] = np.minimum(g.mw, multiplier * g.colo_mw)
    g = g[g.cap_mw > 0]
    cells = pd.DataFrame(dict(segment_id=g.segment_id, mode=g.pool_id.map(mode_of), cap_mw=g.cap_mw.astype(float)),
                         columns=COLO_CELL_COLUMNS).reset_index(drop=True)
    pools["cap_mw"] = pools.pool_id.map(g.groupby("pool_id").cap_mw.sum()).fillna(0.0)
    k = slot_multiplier(cfg)
    slots = [dict(mode=mode_of(pid), year=int(y), cum_plants=k * float(grp.plants[grp.earliest <= y].sum()))
             for pid, grp in psites.groupby("pool_id", sort=False) for y in years]
    unpooled = float(colo_mw[~colo_mw.index.isin(set(clusters.cluster_id))].sum())
    return ColoPools(pools, clusters, psites, cells, pd.DataFrame(slots, columns=COLO_SLOT_COLUMNS), unpooled)
