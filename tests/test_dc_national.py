"""Cleaning helpers and linking rules for the national table (datacenters.national)."""

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.datacenters import national


@pytest.mark.parametrize(
    "name, base",
    [
        ("Amazon Maple Ridge Tech Campus - Building 2", "amazon maple ridge tech"),
        ("Meta Cedar Hollow - Building 8", "meta cedar hollow"),
        ("Microsoft Juniper East - Building 4", "microsoft juniper east"),
        ("QTS Lakeview LKV2-DC1", "qts lakeview lkv2"),
        ("Yondr ALD2 - Building 1", "yondr ald2"),
        ("Stack XMP04D", "stack xmp04"),
        ("Digital Realty IAD58 (Building P)", "digital realty iad58"),
        ("Google Data Center", "google"),
        ("Project Blue Heron", "blue heron"),
        ("H5 Millbrook - Building 2 (Computing Coop)", "h5 millbrook"),
        ("Stargate Harbor Phase II", "stargate harbor"),
    ],
)
def test_campus_base_name(name, base):
    assert national.campus_base_name(name) == base


@pytest.mark.parametrize(
    "raw, operational, expected",
    [
        ("Year Operational: 2019", 2019, None),
        ("Expected Year: 2027", None, 2027),
        ("Expected Year: TBD", None, None),
        (None, None, None),
        (float("nan"), None, None),
    ],
)
def test_parse_year(raw, operational, expected):
    assert national.parse_year(raw) == (operational, expected)


def test_refine_status_prefers_finer_construction_state():
    assert national.refine_status("planned", ["under_construction"]) == ("under_construction", None)
    assert national.refine_status("planned", ["planned", "unknown"]) == ("planned", None)
    assert national.refine_status("operating", ["planned"]) == (
        "operating",
        "linked_source_says_planned",
    )
    assert national.refine_status("operating", []) == ("operating", None)
    assert national.refine_status("planned", ["operating"]) == (
        "planned",
        "linked_source_says_operating",
    )


def test_generation_only_detector():
    assert national.is_generation_only("Sunrise Solar Farm") is True
    assert national.is_generation_only("Homer City gas plant for data center campus") is False
    assert national.is_generation_only("Meta Bluestem Data Center") is False
    assert national.is_generation_only("Whitetail Wind Farm") is True


def _backbone():
    return pd.DataFrame(
        {
            "obs_id": ["cleanview:CV-1", "cleanview:CV-2", "cleanview:CV-3", "cleanview:CV-4"],
            "source_record_id": ["CV-1", "CV-2", "CV-3", "CV-4"],
            "name": [
                "Meta Cedar Hollow - Building 1",
                "Meta Cedar Hollow - Building 2",
                "Sunrise Solar Farm",
                "Meta Cedar Hollow - Building 1",
            ],
            "operator_canon": ["Meta", "Meta", None, None],
            "state": ["OR", "OR", "OR", "OR"],
            "lat": [44.30, 44.31, 44.9, 44.30],
            "lon": [-120.90, -120.91, -120.5, -120.90],
            "coord_kind": ["source"] * 4,
            "capacity_mw": [48.0, 48.0, 100.0, np.nan],
            "capacity_basis": ["unspecified"] * 4,
            "status": ["operating", "operating", "planned", "operating"],
            "scope": ["building", "building", "site", "building"],
            "year": ["Year Operational: 2014", None, None, None],
            "url": ["u1", "u2", "u3", "u4"],
            "notes": [""] * 4,
            "codes": [""] * 4,
        }
    )


def test_clean_backbone_removes_generation_and_merges_duplicates():
    kept, removed = national.clean_backbone(_backbone())
    assert set(kept.source_record_id) == {"CV-1", "CV-2"}
    reasons = dict(zip(removed.source_record_id, removed.removal_reason, strict=False))
    assert reasons["CV-3"].startswith("generation_only")
    assert reasons["CV-4"].startswith("duplicate_of:CV-1")
    assert kept.set_index("source_record_id").loc["CV-1", "merged_record_ids"] == "CV-4"


def test_campus_rollup_groups_buildings_within_3km():
    rows = pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "name": [
                "Meta Cedar Hollow - Building 1",
                "Meta Cedar Hollow - Building 2",
                "Meta Cedar Hollow - Building 9",
                "Meta Granite Peak - Building 1",
            ],
            "operator_canon": ["Meta", "Meta", "Meta", "Meta"],
            "state": ["OR", "OR", "OR", "UT"],
            "lat": [44.30, 44.31, 44.80, 40.30],
            "lon": [-120.90, -120.91, -120.90, -112.0],
            "capacity_mw": [48.0, 48.0, np.nan, 98.8],
            "status": ["operating", "operating", "planned", "operating"],
        }
    )
    out = national.campus_rollup(rows)
    r = out.set_index("row_id")
    assert r.loc["a", "campus_id"] == r.loc["b", "campus_id"] != r.loc["c", "campus_id"]
    assert r.loc["d", "campus_id"] != r.loc["a", "campus_id"]
    assert r.loc["a", "campus_name"] == "meta cedar hollow"
    assert r.loc["a", "campus_n_rows"] == 2 and r.loc["a", "campus_capacity_mw"] == 96.0
    assert r.loc["a", "campus_capacity_complete"] and not r.loc["c", "campus_capacity_complete"]


def _corrections(*rows, action="drop_duplicate"):
    return pd.DataFrame([dict(action=action, obs_id=o, duplicate_of=k, new_capacity_mw=np.nan, new_status=None) for o, k in rows])


def test_curated_corrections_drop_backbone_and_appended_duplicates():
    from test_audit_fixes_2026_09_23 import _small_ledger

    ledger, pnnl = _small_ledger()
    res = national.build_national(ledger, pnnl, _corrections(("cleanview:2", "3"), ("computeatlas:12", "3")))
    table, removed, suppressed = res["table"], res["removed"], res["suppressed"]
    assert set(table.row_id) == {"3"}
    assert removed.set_index("source_record_id").loc["2", "removal_reason"] == "curated_duplicate_of:3"
    curated = suppressed[suppressed.reason == "curated_duplicate"].set_index("obs_id").matched_record
    # The Server Country twin of the dropped Compute Atlas record leaves with it and points to the kept row.
    assert curated.to_dict() == {"computeatlas:12": "3", "servercountry:20": "3"}
    assert "computeatlas:11" not in set(res["links"].obs_id)          # linked to the dropped row, not appended either
    assert table.set_index("row_id").loc["3", "merged_record_ids"] == "2"
    checks = national.validate_national(res, n_cleanview=3)
    assert checks["passed"] and checks["curated_corrections_applied"] == 2


def test_curated_corrections_reject_stale_entries_and_missing_keepers():
    from test_audit_fixes_2026_09_23 import _small_ledger

    ledger, pnnl = _small_ledger()
    with pytest.raises(ValueError, match="no longer backbone or appended rows"):
        national.build_national(ledger, pnnl, _corrections(("computeatlas:99", "3")))
    with pytest.raises(ValueError, match="not facility rows"):
        national.build_national(ledger, pnnl, _corrections(("computeatlas:12", "no-such-row")))
    with pytest.raises(ValueError, match="edit rows that are not in the table"):
        edit = _corrections(("cleanview:2", None), action="set_capacity").assign(new_capacity_mw=500.0)
        national.build_national(ledger, pnnl, pd.concat([edit, _corrections(("cleanview:2", "3"))]).assign(obs_id=["cleanview:9", "cleanview:2"]))
    with pytest.raises(ValueError, match="use drop_cancelled"):
        national.curated_corrections(_corrections(("cleanview:3", None), action="set_status").assign(new_status="cancelled"))


def test_curated_corrections_drop_non_load_and_cancelled_rows_and_edit_fields():
    from test_audit_fixes_2026_09_23 import _small_ledger

    ledger, pnnl = _small_ledger()
    corrections = pd.concat([
        _corrections(("cleanview:2", None), action="drop_not_load"),
        _corrections(("computeatlas:12", None), action="drop_cancelled"),
        _corrections(("cleanview:3", None), action="set_capacity").assign(new_capacity_mw=75.0),
    ], ignore_index=True)
    res = national.build_national(ledger, pnnl, corrections)
    reasons = res["removed"].set_index("source_record_id").removal_reason
    assert reasons["2"] == "curated_not_load"
    assert res["suppressed"].set_index("obs_id").loc["computeatlas:12", "reason"] == "curated_cancelled"
    row = res["table"].set_index("row_id").loc["3"]
    assert row.capacity_mw == 75.0 and row.capacity_source == "curated" and row.notes.startswith("curated capacity 75 MW (was 60.0)")
    status = _corrections(("cleanview:3", None), action="set_status").assign(new_status="under_construction")
    assert national.build_national(ledger, pnnl, status)["table"].set_index("row_id").loc["3", "status"] == "under_construction"


def test_campus_scope_capacity_never_raises_a_backbone_row_of_any_scope():
    """A campus total linked to one row stays an alternative whatever the row's scope label; it may fill a missing figure."""
    from test_audit_fixes_2026_09_23 import _ledger_row, _small_ledger

    ledger, pnnl = _small_ledger()
    extra = pd.DataFrame([
        _ledger_row("cleanview", "4", "Summit Campus - Expansion", "MO", 39.09, -94.32, "planned", 400.0, scope="campus"),
        _ledger_row("primary", "P-1", "Summit Campus", "MO", 39.09, -94.32, "planned", 1200.0, scope="campus"),
        _ledger_row("cleanview", "5", "Harbor Point", "MD", 39.28, -76.60, "planned", np.nan, scope="site"),
        _ledger_row("primary", "P-2", "Harbor Point", "MD", 39.28, -76.60, "planned", 250.0, scope="campus"),
    ])
    # A row of unknown scope that shares its campus with another row is not filled with the campus figure either.
    peers = pd.DataFrame([
        _ledger_row("cleanview", "6", "Mesa Ridge 1", "AZ", 33.40, -111.80, "planned", np.nan, operator="Ridge", scope="site"),
        _ledger_row("cleanview", "7", "Mesa Ridge 2", "AZ", 33.405, -111.80, "planned", 50.0, operator="Ridge", scope="site"),
        _ledger_row("primary", "P-3", "Mesa Ridge 1", "AZ", 33.40, -111.80, "planned", 400.0, operator="Ridge", scope="campus"),
    ])
    res = national.build_national(pd.concat([ledger, extra, peers], ignore_index=True), pnnl)
    t = res["table"].set_index("row_id")
    assert t.loc["4", "capacity_mw"] == 400.0 and t.loc["4", "capacity_source"] == "cleanview"
    assert "primary:1200MW" in t.loc["4", "capacity_alternatives"]
    assert t.loc["5", "capacity_mw"] == 250.0 and t.loc["5", "capacity_source"] == "primary"
    assert np.isnan(t.loc["6", "capacity_mw"]) and "primary:400MW" in t.loc["6", "capacity_alternatives"]
