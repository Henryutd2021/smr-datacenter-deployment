"""Member-supported geometry and deterministic agglomeration within an electrical cell.

The minimum enclosing circle is exact in a local spherical azimuthal equidistant
projection, up to floating-point precision. Its inverse-projected center is then
checked against every member using haversine distance. That checked radius is an
enclosing bound on the sphere, not a claim of a globally optimal geodesic circle.
No mathematical-programming solver is used by these computational geometry routines.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

EARTH_RADIUS_KM = 6371.0088
_TOL_KM = 1e-7


def _members(latitudes, longitudes, weights=None):
    lat = np.asarray(latitudes, dtype=float)
    lon = np.asarray(longitudes, dtype=float)
    weight = np.ones_like(lat) if weights is None else np.asarray(weights, dtype=float)
    if lat.ndim != 1 or not len(lat) or lon.shape != lat.shape or weight.shape != lat.shape:
        raise ValueError("Member latitude, longitude and weights must be nonempty matching vectors")
    if not (np.isfinite(lat).all() and np.isfinite(lon).all() and np.isfinite(weight).all()):
        raise ValueError("Member geometry and weights must be finite")
    if (np.abs(lat) > 90).any() or (np.abs(lon) > 180).any():
        raise ValueError("Member latitude/longitude outside valid geographic bounds")
    if (weight < 0).any() or weight.sum() <= 0:
        raise ValueError("Member weights must be nonnegative with positive total")
    order = np.lexsort((weight, lon, lat))
    return lat[order], lon[order], weight[order]


def _distance(lat_a, lon_a, lat_b, lon_b):
    """Broadcasting great-circle distances on the mean-radius Earth sphere, in km."""
    a, b = np.radians(lat_a), np.radians(lat_b)
    dlon = np.radians(np.asarray(lon_b) - np.asarray(lon_a))
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _project(lat, lon):
    """Closed-form spherical azimuthal equidistant projection and inverse basis."""
    phi, lam = np.radians(lat), np.radians(lon)
    unit = np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))
    origin = unit.mean(axis=0)
    norm = np.linalg.norm(origin)
    if norm < 1e-10:
        raise ValueError("Member support is not a regional cluster; projection origin is ambiguous")
    origin /= norm
    center_lon = np.arctan2(origin[1], origin[0])
    east = np.array([-np.sin(center_lon), np.cos(center_lon), 0.0])
    north = np.cross(origin, east)
    xy = np.column_stack((unit @ east, unit @ north))
    sine = np.linalg.norm(xy, axis=1)
    angle = np.arctan2(sine, unit @ origin)
    if (angle > np.pi - 1e-8).any():
        raise ValueError("Member support contains the projection antipode")
    scale = np.ones_like(sine)
    np.divide(angle, sine, out=scale, where=sine > 1e-15)
    return xy * (scale * EARTH_RADIUS_KM)[:, None], (origin, east, north)


def _unproject(center, basis):
    origin, east, north = basis
    radius = float(np.linalg.norm(center))
    unit = origin if radius < 1e-12 else (
        np.cos(radius / EARTH_RADIUS_KM) * origin
        + np.sin(radius / EARTH_RADIUS_KM) * (center[0] * east + center[1] * north) / radius
    )
    return float(np.degrees(np.arctan2(unit[2], np.hypot(unit[0], unit[1])))), float(
        np.degrees(np.arctan2(unit[1], unit[0]))
    )


def _contains(circle, point):
    return np.linalg.norm(point - circle[0]) <= circle[1] + 1e-9


def _diameter(a, b):
    center = (a + b) / 2.0
    return center, float(np.linalg.norm(a - center))


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _circumcircle(a, b, c):
    ab, ac = b - a, c - a
    det = 2.0 * _cross(ab, ac)
    if abs(det) <= 1e-14 * max(1.0, np.linalg.norm(ab) * np.linalg.norm(ac)):
        return None
    ab2, ac2 = ab @ ab, ac @ ac
    center = a + np.array([ac[1] * ab2 - ab[1] * ac2, ab[0] * ac2 - ac[0] * ab2]) / det
    return center, float(np.linalg.norm(center - a))


def _with_two_boundary_points(points, a, b):
    diameter = _diameter(a, b)
    left = right = None
    ab = b - a
    for point in points:
        if _contains(diameter, point):
            continue
        side = _cross(ab, point - a)
        circle = _circumcircle(a, b, point)
        if circle is None:
            continue
        cross_center = _cross(ab, circle[0] - a)
        if side > 0 and (left is None or cross_center > _cross(ab, left[0] - a)):
            left = circle
        elif side < 0 and (right is None or cross_center < _cross(ab, right[0] - a)):
            right = circle
    if left is None and right is None:
        return diameter
    if left is None:
        return right
    if right is None:
        return left
    return left if left[1] <= right[1] else right


def _minimum_circle(points):
    # Canonical sorting plus a local fixed permutation keeps expected linear
    # incremental construction without depending on caller order or global RNG.
    points = np.unique(points, axis=0)
    points = points[np.random.default_rng(0).permutation(len(points))]
    circle = None
    for i, point in enumerate(points):
        if circle is not None and _contains(circle, point):
            continue
        circle = (point, 0.0)
        for j, other in enumerate(points[:i]):
            if not _contains(circle, other):
                circle = _diameter(point, other) if circle[1] == 0 else (
                    _with_two_boundary_points(points[:j + 1], point, other)
                )
    return circle


def enclosing_geometry(latitudes, longitudes, weights=None) -> dict[str, float]:
    """Return free enclosing center, weighted member medoid and independent radii.

    ``weights`` influence only the medoid (minimum weighted sum of member
    haversine distances). Every member, including zero-weight members, contributes
    to both radii and the pairwise diameter. Ties are resolved by coordinate order.
    Radii are measured, never rounded up to a policy minimum. Intended for regional
    demand groups rather than arbitrary globe-spanning point clouds.
    """
    lat, lon, weight = _members(latitudes, longitudes, weights)
    points, basis = _project(lat, lon)
    center, _ = _minimum_circle(points)
    center_lat, center_lon = _unproject(center, basis)
    distances = _distance(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    representative = int(np.argmin(distances @ (weight / weight.sum())))
    return {
        "center_lat": center_lat,
        "center_lon": center_lon,
        "enclosing_radius_km": float(np.max(_distance(center_lat, center_lon, lat, lon))),
        "representative_lat": float(lat[representative]),
        "representative_lon": float(lon[representative]),
        "representative_radius_km": float(distances[representative].max()),
        "max_pairwise_distance_km": float(distances.max()),
    }


def constrained_groups(
    nodes: dict[str, tuple[np.ndarray, np.ndarray]],
    max_radius_km: float = 100.0,
    max_pairwise_km: float = 200.0,
    core_radius_km: float = 50.0,
    reachable=None,
) -> list[list[str]]:
    """Merge nearest feasible groups, first at the core radius then the hard cap.

    Caller must prepartition nodes by electrical cell; this function deliberately
    has no electrical-boundary inference. Coordinates must be the actual member
    facilities of each old node, not just its centroid. All nodes appear exactly
    once. An old node violating the hard caps raises instead of escaping the
    constraints: the caller must split that node before using this interface.

    Nearest means distance between current free enclosing centers, with lexical
    node-ID tie-breaking. Every proposed union is checked against its full member
    radius and pairwise diameter, preventing single-link geographic chaining.
    This deterministic greedy hierarchy is not a minimum-number-of-groups solver.

    ``reachable(latitudes, longitudes) -> bool`` (optional) says whether one supply
    point can serve every listed member. A union that fails it while either part
    passes is rejected: merging must never remove delivery reachability that a part
    had on its own. Parts that are unreachable anyway may
    still merge on geometry alone.
    """
    caps = np.array([max_radius_km, max_pairwise_km, core_radius_km], dtype=float)
    if not np.isfinite(caps).all() or (caps[:2] <= 0).any() or caps[2] < 0:
        raise ValueError("Grouping caps must be finite and positive; core radius can be zero")
    if not nodes:
        return []
    members = {key: _members(*nodes[key])[:2] for key in sorted(nodes)}
    geometries = {}
    reach = {}

    def geometry(group):
        if group not in geometries:
            lat = np.concatenate([members[key][0] for key in group])
            lon = np.concatenate([members[key][1] for key in group])
            geometries[group] = enclosing_geometry(lat, lon)
        return geometries[group]

    def is_reachable(group):
        if group not in reach:
            lat = np.concatenate([members[key][0] for key in group])
            lon = np.concatenate([members[key][1] for key in group])
            reach[group] = bool(reachable(lat, lon))
        return reach[group]

    def loses_reachability(union, a, b):
        if reachable is None:
            return False
        return (is_reachable(a) or is_reachable(b)) and not is_reachable(union)

    groups = [(key,) for key in sorted(members)]
    for group in groups:
        shape = geometry(group)
        if (shape["enclosing_radius_km"] > max_radius_km + _TOL_KM
                or shape["max_pairwise_distance_km"] > max_pairwise_km + _TOL_KM):
            raise ValueError(f"Old demand node {group[0]!r} exceeds grouping geometry caps")

    for cap in sorted({min(core_radius_km, max_radius_km), max_radius_km}):
        rejected = set()
        while len(groups) > 1:
            candidates = []
            for a, b in combinations(groups, 2):
                union = tuple(sorted(a + b))
                if union in rejected:
                    continue
                ga, gb = geometry(a), geometry(b)
                distance = float(_distance(ga["center_lat"], ga["center_lon"],
                                           gb["center_lat"], gb["center_lon"]))
                candidates.append((distance, union, a, b))
            merged = False
            for _, union, a, b in sorted(candidates):
                shape = geometry(union)
                if (shape["enclosing_radius_km"] <= cap + _TOL_KM
                        and shape["max_pairwise_distance_km"] <= max_pairwise_km + _TOL_KM
                        and not loses_reachability(union, a, b)):
                    groups = sorted([g for g in groups if g != a and g != b] + [union])
                    merged = True
                    break
                rejected.add(union)
            if not merged:
                break
    return [list(group) for group in groups]
