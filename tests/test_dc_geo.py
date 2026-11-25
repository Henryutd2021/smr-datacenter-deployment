"""Geodesic helpers, neighbourhoods and clustering (datacenters.geo)."""

import numpy as np

from smr_dc_learning.datacenters import geo

# Washington DC, New York City, and three points within ~1 km of Ashburn VA
LAT = np.array([38.9072, 40.7128, 39.0438, 39.0500, 39.0400])
LON = np.array([-77.0369, -74.0060, -77.4874, -77.4900, -77.4800])


def test_haversine_known_distance():
    d = geo.haversine_km(38.9072, -77.0369, 40.7128, -74.0060)
    assert abs(d - 328.4) < 1.5
    assert geo.haversine_km(1.0, 2.0, 1.0, 2.0) == 0.0
    arr = geo.haversine_km(LAT[:1], LON[:1], LAT, LON)
    assert arr.shape == (5,) and arr[0] == 0.0


def test_neighbors_within_radius_exclude_self():
    nb = geo.neighbors_within(LAT, LON, radius_km=2.0)
    assert sorted(nb[2]) == [3, 4]
    assert nb[0].size == 0 and nb[1].size == 0


def test_radius_cover_partitions_and_respects_radius():
    labels, centers = geo.radius_cover(LAT, LON, radius_km=2.0)
    assert labels.shape == (5,)
    assert len(set(labels)) == 3
    # the Ashburn trio share one cluster whose centre is one of them
    assert labels[2] == labels[3] == labels[4]
    c = centers[labels[2]]
    assert c in (2, 3, 4)
    for i in range(5):
        assert (
            geo.haversine_km(LAT[i], LON[i], LAT[centers[labels[i]]], LON[centers[labels[i]]])
            <= 2.0
        )
    # deterministic: same input, same output
    labels2, centers2 = geo.radius_cover(LAT, LON, radius_km=2.0)
    assert (labels == labels2).all() and centers == centers2


def test_radius_cover_weights_pick_the_centre_with_most_weight():
    # four points on a line ~0.69 km apart: balls of 1 km are {A,B}, {A,B,C}, {B,C,D}, {C,D}
    lat = np.array([39.0, 39.0, 39.0, 39.0])
    lon = np.array([-77.500, -77.492, -77.484, -77.476])
    labels, centers = geo.radius_cover(lat, lon, radius_km=1.0)
    assert centers[0] == 1  # unweighted tie between B and C -> lowest index
    labels, centers = geo.radius_cover(
        lat, lon, radius_km=1.0, weights=np.array([1.0, 1.0, 1.0, 10.0])
    )
    assert centers[0] == 2  # D's weight makes C the first centre
    assert labels[3] == labels[2]


def test_dbscan_clusters_relabel_noise_as_singletons():
    labels = geo.dbscan_clusters(LAT, LON, eps_km=2.0, min_samples=2)
    assert labels[2] == labels[3] == labels[4]
    assert labels[0] != labels[1] and labels[0] != labels[2]
    assert (labels >= 0).all()


def test_neighbourhood_stats_count_self():
    stats = geo.neighbourhood_counts(LAT, LON, 10.0)
    assert stats[2] == 3 and stats[0] == 1
    stats = geo.neighbourhood_counts(LAT, LON, 50.0)  # Washington DC is ~42 km from Ashburn
    assert stats[0] == 4 and stats[1] == 1


def test_link_components_only_joins_equal_keys_within_radius():
    keys = np.array(["a", "a", "a", "b", "a"])
    comp = geo.link_components(LAT, LON, radius_km=2.0, keys=keys)
    assert comp[2] == comp[4] and comp[2] != comp[3]
    assert comp[0] != comp[2] and comp[0] != comp[1]
    assert len(set(comp)) == 4
