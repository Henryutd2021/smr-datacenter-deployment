"""Member geometry must bound every facility, independent of input order."""

import numpy as np
import pytest
from pyproj import Geod

from smr_dc_learning.integrated.group_geometry import constrained_groups, enclosing_geometry

SPHERE = Geod(a=6_371_008.8, b=6_371_008.8)


def test_enclosing_circle_uses_free_center_and_separate_member_representative():
    lon, lat, _ = SPHERE.fwd([-100.0] * 3, [35.0] * 3, [0.0, 120.0, 240.0], [90_000.0] * 3)
    result = enclosing_geometry(lat, lon, weights=[20.0, 1.0, 1.0])
    assert result["center_lat"] == pytest.approx(35.0, abs=1e-4)
    assert result["center_lon"] == pytest.approx(-100.0, abs=1e-4)
    assert result["enclosing_radius_km"] == pytest.approx(90.0, abs=0.01)
    assert result["representative_lat"] == lat[0]
    assert result["representative_lon"] == lon[0]
    assert 155.0 < result["representative_radius_km"] < 157.0
    assert 155.0 < result["max_pairwise_distance_km"] < 157.0


def test_small_group_radius_is_measured_without_a_minimum():
    result = enclosing_geometry([35.0], [-100.0])
    assert result["enclosing_radius_km"] == pytest.approx(0.0, abs=1e-8)
    assert result["representative_radius_km"] == 0.0
    assert result["max_pairwise_distance_km"] == 0.0
    assert constrained_groups({"only": ([35.0], [-100.0])}) == [["only"]]


def test_chain_cannot_bypass_maximum_radius_or_diameter():
    nodes = {f"n{i}": ([0.0], [float(i)]) for i in range(4)}
    groups = constrained_groups(nodes, max_radius_km=100.0, max_pairwise_km=200.0)
    assert sorted(n for group in groups for n in group) == sorted(nodes)
    assert len(groups) == 2
    assert all(len(group) == 2 for group in groups)


def test_grouping_checks_all_members_instead_of_old_node_centers():
    nodes = {
        "west": ([0.0, 0.0], [-1.0, 0.0]),
        "east": ([0.0, 0.0], [0.0, 1.0]),
    }
    assert constrained_groups(nodes, max_radius_km=100.0) == [["east"], ["west"]]


def test_radius_constraint_is_independent_of_pairwise_constraint():
    lon, lat, _ = SPHERE.fwd([-100.0] * 3, [35.0] * 3, [0.0, 120.0, 240.0], [110_000.0] * 3)
    nodes = {str(i): ([lat[i]], [lon[i]]) for i in range(3)}
    groups = constrained_groups(nodes, max_radius_km=100.0, max_pairwise_km=200.0)
    assert len(groups) == 2  # ~190 km sides fit, but the ~110 km circle does not.


def test_explicit_pairwise_cap_can_be_tighter_than_twice_radius():
    nodes = {"a": ([0.0], [0.0]), "b": ([0.0], [1.5])}
    assert constrained_groups(nodes, max_radius_km=100.0, max_pairwise_km=150.0) == [["a"], ["b"]]


def test_input_order_and_member_order_do_not_change_groups_or_geometry():
    nodes = {"d": ([35.0, 35.1], [-100.0, -100.1]), "a": ([35.0], [-99.0]),
             "c": ([35.0], [-97.5]), "b": ([35.0], [-98.0])}
    shuffled = {key: (lat[::-1], lon[::-1]) for key, (lat, lon) in reversed(nodes.items())}
    assert constrained_groups(nodes) == constrained_groups(shuffled)
    lat, lon, weights = [35.0, 35.2, 36.0], [-100.0, -99.0, -100.0], [1.0, 20.0, 2.0]
    assert enclosing_geometry(lat, lon, weights) == enclosing_geometry(lat[::-1], lon[::-1], weights[::-1])


def test_oversize_old_node_fails_instead_of_silently_violating_caps():
    with pytest.raises(ValueError, match="oversize"):
        constrained_groups({"oversize": ([0.0, 0.0], [0.0, 3.0])})


@pytest.mark.parametrize("lat,lon,weights", [([], [], None), ([np.nan], [0.0], None),
                                          ([91.0], [0.0], None), ([0.0], [0.0], [-1.0]),
                                          ([0.0], [0.0], [0.0])])
def test_invalid_member_geometry_is_rejected(lat, lon, weights):
    with pytest.raises(ValueError):
        enclosing_geometry(lat, lon, weights)
