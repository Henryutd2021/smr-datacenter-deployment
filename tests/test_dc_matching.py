"""Candidate scoring, tier decisions, assignment and group allocation (datacenters.matching)."""

import math

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.datacenters import matching


@pytest.mark.parametrize(
    "a, b, rel",
    [
        ("Amazon Web Services", "Amazon Web Services", "same"),
        (None, "Google", "unknown"),
        ("Google", None, "unknown"),
        ("Google", "Meta", "conflict"),
        ("Applied Digital / CoreWeave", "CoreWeave", "same"),
        ("Digital Realty", "Digital Realty", "same"),
    ],
)
def test_operator_relation(a, b, rel):
    assert matching.operator_relation(a, b) == rel


def test_allocate_group_total_prorates_by_footprint():
    alloc, note = matching.allocate_group_total(100.0, {"a": 1000.0, "b": 3000.0}, fixed={})
    assert alloc == {"a": 25.0, "b": 75.0} and note == "prorated_by_footprint"
    alloc, note = matching.allocate_group_total(
        100.0, {"a": 1000.0, "b": 3000.0}, fixed={"a": 40.0}
    )
    assert alloc["a"] == 40.0 and alloc["b"] == 60.0 and note == "remainder_prorated_by_footprint"
    alloc, note = matching.allocate_group_total(
        100.0, {"a": 1000.0, "b": 3000.0}, fixed={"a": 120.0}
    )
    assert alloc["a"] == 120.0 and alloc["b"] is None and note == "members_exceed_campus_value"
    alloc, note = matching.allocate_group_total(100.0, {"a": 0.0, "b": 0.0}, fixed={})
    assert alloc == {"a": 50.0, "b": 50.0} and note == "equal_split_no_footprint"


def test_decide_tier_rules():
    cfg = matching.MatchConfig()
    base = dict(
        code_match=False,
        name_sim=0.2,
        operator="same",
        distance_km=0.1,
        inside=False,
        same_state=True,
        layer="building",
        scope="building",
    )
    assert matching.decide_tier(dict(base, code_match=True)) == "A_code"
    assert matching.decide_tier(dict(base, name_sim=0.9, distance_km=3.0)) == "A_name"
    assert matching.decide_tier(dict(base, name_sim=0.5, distance_km=1.0)) == "B_geo"
    assert (
        matching.decide_tier(dict(base, operator="unknown", distance_km=0.1)) == "B_geo"
    )  # co-located
    assert matching.decide_tier(dict(base, operator="unknown", distance_km=1.0)) is None
    assert matching.decide_tier(dict(base, operator="conflict", code_match=True)) is None
    assert matching.decide_tier(dict(base, same_state=False, code_match=True)) is None
    assert (
        matching.decide_tier(dict(base, layer="campus", distance_km=2.5, name_sim=0.5)) == "B_geo"
    )
    assert matching.decide_tier(dict(base, layer="building", distance_km=2.5, name_sim=0.5)) is None
    # no coordinates on the observation side: only codes / names can match
    assert matching.decide_tier(dict(base, distance_km=math.nan, code_match=True)) == "A_code"
    assert matching.decide_tier(dict(base, distance_km=math.nan, name_sim=0.9)) == "A_name"
    assert matching.decide_tier(dict(base, distance_km=math.nan, name_sim=0.5)) is None
    assert cfg.building_km == 1.5
    # campus-scope record without coordinates, same operator, similar name -> B_name (group level only)
    assert (
        matching.decide_tier(dict(base, distance_km=math.nan, name_sim=0.6, scope="campus"))
        == "B_name"
    )
    assert (
        matching.decide_tier(dict(base, distance_km=math.nan, name_sim=0.6, scope="building"))
        is None
    )
    assert (
        matching.decide_tier(
            dict(base, distance_km=math.nan, name_sim=0.6, scope="campus", operator="unknown")
        )
        is None
    )


def _objects():
    return pd.DataFrame(
        {
            "key": ["building:1", "building:2", "campus:9"],
            "layer": ["building", "building", "campus"],
            "name": ["Amazon IAD147", "Amazon IAD148", "Meta Cedar Hollow Datacenter"],
            "name_norm": ["amazon iad147", "amazon iad148", "meta cedar hollow datacenter"],
            "operator_canon": ["Amazon Web Services", "Amazon Web Services", "Meta"],
            "codes": [["IAD147"], ["IAD148"], []],
            "state_abb": ["VA", "VA", "OR"],
            "lat": [39.000, 39.004, 44.300],
            "lon": [-77.500, -77.500, -120.900],
            "sqft": [100000.0, 300000.0, 17000000.0],
            "group_id": ["G1", "G1", "G2"],
            "group_role": ["linked_building", "linked_building", "campus"],
        }
    )


def _ledger():
    return pd.DataFrame(
        {
            "obs_id": ["cleanview:1", "cleanview:2", "computeatlas:3", "primary:4", "cleanview:5"],
            "source": ["cleanview", "cleanview", "computeatlas", "primary", "cleanview"],
            "name": [
                "AWS IAD-148 Some Road",
                "AWS IAD-147 Other Road",
                "Amazon Ashburn campus",
                "Cedar Hollow",
                "Google Something",
            ],
            "name_norm": [
                "aws iad 148 some road",
                "aws iad 147 other road",
                "amazon ashburn campus",
                "cedar hollow",
                "google something",
            ],
            "operator_canon": [None, None, "Amazon Web Services", "Meta", "Google"],
            "codes": ["IAD148", "IAD147", "", "", ""],
            "state": ["VA", "VA", "VA", "OR", "VA"],
            "lat": [39.0001, 39.0039, 39.002, np.nan, 39.0002],
            "lon": [-77.5001, -77.5001, -77.5005, np.nan, -77.5002],
            "coord_kind": ["source", "source", "source", "none", "source"],
            "capacity_mw": [60.0, 70.0, 400.0, 500.0, 30.0],
            "capacity_basis": ["unspecified"] * 3 + ["critical_it", "unspecified"],
            "capacity_bound": ["="] * 5,
            "status": ["operating"] * 5,
            "scope": ["building", "building", "campus", "campus", "building"],
            "priority": [5, 5, 4, 1, 5],
            "sqft": [np.nan] * 5,
            "url": ["u1", "u2", "u3", "u4", "u5"],
            "pnnl_keys": [None] * 5,
            "quality": ["tracker"] * 5,
        }
    )


def test_candidates_and_assignment_prefer_codes_over_distance():
    objs, led = _objects(), _ledger()
    cands = matching.generate_candidates(objs, led, matching.MatchConfig())
    assert set(cands.columns) >= {
        "key",
        "obs_id",
        "distance_km",
        "tier",
        "score",
        "name_sim",
        "code_match",
    }
    # the Google row conflicts with both AWS buildings: no tier
    assert cands[cands.obs_id == "cleanview:5"].tier.isna().all()
    assigned = matching.assign_object_matches(cands)
    got = dict(zip(assigned.key, assigned.obs_id, strict=False))
    assert got["building:1"] == "cleanview:2" and got["building:2"] == "cleanview:1"
    assert (assigned.tier == "A_code").all()
    assert assigned.obs_id.is_unique


def test_group_level_matches_attach_campus_scope_observations():
    objs, led = _objects(), _ledger()
    cands = matching.generate_candidates(objs, led, matching.MatchConfig())
    groups = matching.assign_group_matches(cands, objs, led)
    g = groups.set_index("group_id")
    assert g.loc["G1", "obs_id"] == "computeatlas:3" and g.loc["G1", "capacity_mw"] == 400.0
    assert g.loc["G2", "obs_id"] == "primary:4" and g.loc["G2", "tier"] == "A_name"


def test_run_matching_end_to_end_allocates_and_reconciles():
    objs, led = _objects(), _ledger()
    table, _groups, _cands = matching.run_matching(objs, led, matching.MatchConfig())
    t = table.set_index("key")
    assert t.loc["building:1", "capacity_mw"] == 70.0 and t.loc["building:2", "capacity_mw"] == 60.0
    assert t.loc["building:1", "group_capacity_mw"] == 400.0
    assert t.loc["building:1", "group_reconciliation"] == "campus_value_exceeds_member_sum"
    assert (
        t.loc["campus:9", "capacity_mw"] == 500.0 and t.loc["campus:9", "capacity_tier"] == "A_name"
    )
    assert t.loc["campus:9", "capacity_basis"] == "critical_it"
    assert set(table.columns) >= {
        "capacity_tier",
        "match_source",
        "match_record_id",
        "allocation_method",
        "group_capacity_mw",
        "source_url",
    }
