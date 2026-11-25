"""Geodesic distances, neighbourhoods, exclusive clustering and polygon lookups."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; broadcasts over numpy arrays."""
    la1, lo1, la2, lo2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(d) if np.ndim(d) == 0 else d


def _tree(lat, lon) -> BallTree:
    pts = np.radians(np.column_stack([np.asarray(lat, float), np.asarray(lon, float)]))
    return BallTree(pts, metric="haversine")


def neighbors_within(lat, lon, radius_km: float, include_self: bool = False) -> list[np.ndarray]:
    """Index arrays of the points within ``radius_km`` of each point."""
    tree = _tree(lat, lon)
    pts = np.radians(np.column_stack([np.asarray(lat, float), np.asarray(lon, float)]))
    ind = tree.query_radius(pts, r=radius_km / EARTH_RADIUS_KM)
    out = []
    for i, arr in enumerate(ind):
        arr = np.asarray(arr, dtype=int)
        if not include_self:
            arr = arr[arr != i]
        out.append(np.sort(arr))
    return out


def neighbourhood_counts(lat, lon, radius_km: float) -> np.ndarray:
    """Number of points (self included) within the radius of every point."""
    return np.array([a.size for a in neighbors_within(lat, lon, radius_km, include_self=True)])


def _adjacency(lat, lon, radius_km: float) -> csr_matrix:
    nb = neighbors_within(lat, lon, radius_km, include_self=True)
    n = len(nb)
    indptr = np.zeros(n + 1, dtype=int)
    indptr[1:] = np.cumsum([a.size for a in nb])
    indices = np.concatenate(nb) if n else np.array([], dtype=int)
    return csr_matrix((np.ones(indices.size), indices, indptr), shape=(n, n))


def radius_cover(lat, lon, radius_km: float, weights=None) -> tuple[np.ndarray, list[int]]:
    """Deterministic greedy partition: repeatedly pick the unassigned point whose radius ball holds the
    largest unassigned weight (ties → lowest index), assign every unassigned point in that ball to it.

    Returns (labels, centers) where ``centers[k]`` is the index of cluster k's centre. Every member lies
    within ``radius_km`` of its centre; balls of different clusters may overlap but members are exclusive.
    """
    n = len(lat)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels, []
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    adj = _adjacency(lat, lon, radius_km)
    unassigned = np.ones(n, dtype=bool)
    centers: list[int] = []
    k = 0
    while unassigned.any():
        score = adj @ (w * unassigned)
        score[~unassigned] = -np.inf
        c = int(np.argmax(score))  # argmax returns the first (lowest index) maximum
        members = adj.indices[adj.indptr[c] : adj.indptr[c + 1]]
        members = members[unassigned[members]]
        labels[members] = k
        unassigned[members] = False
        centers.append(c)
        k += 1
    return labels, centers


def dbscan_clusters(lat, lon, eps_km: float, min_samples: int) -> np.ndarray:
    """DBSCAN on haversine distance; noise points become singleton clusters with fresh ids."""
    pts = np.radians(np.column_stack([np.asarray(lat, float), np.asarray(lon, float)]))
    labels = (
        DBSCAN(
            eps=eps_km / EARTH_RADIUS_KM,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree",
        )
        .fit(pts)
        .labels_.copy()
    )
    nxt = labels.max() + 1 if labels.size else 0
    for i in np.where(labels == -1)[0]:
        labels[i] = nxt
        nxt += 1
    return labels


def link_components(lat, lon, radius_km: float, keys) -> np.ndarray:
    """Single-linkage components: two points are linked when within ``radius_km`` and ``keys`` equal."""
    keys = np.asarray(keys)
    nb = neighbors_within(lat, lon, radius_km, include_self=False)
    rows, cols = [], []
    for i, arr in enumerate(nb):
        same = arr[keys[arr] == keys[i]]
        rows.extend([i] * same.size)
        cols.extend(same.tolist())
    n = len(nb)
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    return comp


def assign_polygon_attribute(lat, lon, polygons, column: str, max_distance_km: float | None = 25.0):
    """Value of ``column`` of the polygon containing each point; nearest polygon within
    ``max_distance_km`` for points just outside every polygon (coastal geometry); None otherwise."""
    import geopandas as gpd
    from shapely.geometry import Point

    pts = gpd.GeoDataFrame(
        {"_i": np.arange(len(lat))},
        geometry=[Point(x, y) for x, y in zip(lon, lat, strict=False)],
        crs="EPSG:4326",
    )
    polys = polygons[[column, "geometry"]].to_crs("EPSG:4326")
    hit = gpd.sjoin(pts, polys, predicate="within", how="left").drop_duplicates("_i")
    values = hit.set_index("_i")[column].reindex(range(len(lat)))
    missing = values.isna().to_numpy()
    if max_distance_km and missing.any():
        near = gpd.sjoin_nearest(
            pts[missing].to_crs("EPSG:5070"),
            polys.to_crs("EPSG:5070"),
            how="left",
            max_distance=max_distance_km * 1000.0,
        ).drop_duplicates("_i")
        values.loc[near["_i"].to_numpy()] = near[column].to_numpy()
    return values.to_numpy(dtype=object)
