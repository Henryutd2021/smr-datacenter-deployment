"""Loaders build the expected PNNL objects, groups and ledger (uses the real input files)."""

import pandas as pd
import pytest

from smr_dc_learning.datacenters import sources

needs_atlas = pytest.mark.skipif(not sources.PNNL_GPKG.exists(), reason="needs the PNNL IM3 atlas in data/raw (not shipped)")


def needs(*paths):
    return pytest.mark.skipif(not all(p.exists() for p in paths),
                              reason="needs the facility-level inputs in data/inputs/datacenters and data/raw (not shipped)")


@pytest.fixture(scope="module")
def objects():
    return sources.build_pnnl_groups(sources.load_pnnl_objects())


@needs_atlas
def test_pnnl_objects_are_unique_and_complete(objects):
    assert len(objects) == 1474
    assert objects.key.is_unique
    assert objects.layer.value_counts().to_dict() == {"building": 1237, "campus": 132, "point": 105}
    # the cross-county duplicate keeps both counties
    dup = objects[objects.key == "building:00975064000"].iloc[0]
    assert "Douglas County" in dup.county and "Cobb County" in dup.county
    assert objects.lat.between(17, 50).all() and objects.lon.between(-125, -65).all()


@needs_atlas
def test_groups_fold_campus_members(objects):
    alluvion = objects[objects.name == "Project Alluvion"].iloc[0]
    members = objects[objects.group_id == alluvion.group_id]
    assert (members.layer == "building").sum() == 12
    assert set(members.group_role) == {"campus", "member_building"}
    assert alluvion.group_role == "campus"
    # a point inside a building joins that building's group
    pt = objects[objects.key == "point:12695496267"].iloc[0]  # a colocation point inside a larger building
    assert pt.group_role == "member_point"
    assert objects[objects.key == "building:00156520409"].iloc[0].group_id == pt.group_id


@needs_atlas
def test_free_buildings_link_only_same_operator(objects):
    free = objects[objects.group_role.isin(["linked_building", "standalone"])]
    per_group_ops = free.groupby("group_id")["operator_canon"].nunique(dropna=True)
    assert (per_group_ops <= 1).all()
    unknown = free[free.operator_canon.isna() & (free.layer == "building")]
    buildings_per_group = objects[objects.layer == "building"].groupby("group_id").size()
    assert (buildings_per_group.reindex(unknown.group_id).fillna(0) == 1).all()


@needs(*sources.ledger_input_paths(include_prior=True).values())
def test_ledger_covers_every_source():
    ledger = sources.load_ledger(include_prior=True)
    counts = ledger.source.value_counts().to_dict()
    assert counts["primary"] == 83 and counts["epoch"] == 75 and counts["cleanview"] == 3527  # 2026-09-24 snapshot
    assert (
        counts["computeatlas"] == 1124
        and counts["servercountry"] == 1048
        and counts["aterio"] == 6854
    )
    assert counts["prior_verified"] == 74
    assert ledger.obs_id.is_unique
    assert set(ledger.status.unique()) <= {
        "operating",
        "under_construction",
        "planned",
        "on_hold",
        "cancelled",
        "land_bank",
        "unknown",
    }
    # coordinates: Cleanview from source, Server Country from the gazetteer for most rows
    sc = ledger[ledger.source == "servercountry"]
    assert (sc.coord_kind == "city_centroid").mean() > 0.8
    pr = ledger[ledger.source == "primary"]
    assert pr.capacity_mw.notna().all() and (pr.coord_kind != "none").mean() > 0.85
    ep = ledger[ledger.source == "epoch"]
    assert ep.state.notna().mean() > 0.8
    cv = ledger[ledger.source == "cleanview"]
    assert (cv.loc[cv.capacity_mw.notna(), "capacity_basis"] == "facility_total").all()
    assert (ledger.loc[ledger.source == "aterio", "quality"] == "aterio_published").sum() == 128


@needs(*sources.ledger_input_paths(include_prior=False).values())
def test_state_and_scope_labels():
    ledger = sources.load_ledger(include_prior=False)
    cv = ledger[ledger.source == "cleanview"]
    assert cv.state.notna().mean() > 0.99
    assert set(cv.scope.unique()) <= {"building", "campus", "site"}
    assert (cv.scope == "building").sum() > 1000
    assert (cv.codes.fillna("") != "").sum() > 100  # facility codes are read from the record names


def test_state_label_far_from_the_point_is_replaced():
    """A source point far outside its labelled state corrects the label; a point near the border keeps it."""
    df = pd.DataFrame(dict(state=["TX", "MD", "NC"], county=["Dallas", "Charles", None], notes=[None, None, "x"],
                           coord_kind=["source", "source", "none"], lat=[35.77, 38.37, 35.77], lon=[-80.98, -77.25, -80.98]))
    out = sources._state_from_point(df.copy())
    assert out.state.tolist() == ["NC", "MD", "NC"] and out.county.tolist() == [None, "Charles", None]
    assert out.notes.iloc[0].startswith("state label TX replaced by NC")


@pytest.mark.parametrize(
    "basis_text, basis",
    [
        # a source that says the IT/gross basis is not given stays unspecified (ledger DI-L011)
        ("Power capacity; IT/gross basis unspecified", "unspecified"),
        ("Advertised capacity; critical/IT/gross basis unspecified", "unspecified"),
        ("Campus capacity; IT versus gross unspecified", "unspecified"),
        ("AI cluster capacity; IT versus facility power not expressly defined", "unspecified"),
        ("Data center campus capacity; IT/gross not explicitly stated", "unspecified"),
        ("Critical IT load", "critical_it"),
        ("GPU compute capacity; campus", "critical_it"),
        ("Critical power / critical campus capacity", "critical_power"),
        ("Utility power delivered to campus", "facility_total"),
    ],
)
def test_capacity_basis_from_source_text(basis_text, basis):
    assert sources._basis_from_text(basis_text) == basis


@needs(sources.INVENTORY_XLSX, sources.EVIDENCE_CSV)
def test_primary_sheet_crosswalk_evidence_keeps_the_primary_basis():
    """Evidence rows copied from the primary disclosure sheet carry that row's basis, not a re-reading of it."""
    primary = sources._sheet("一手容量")
    basis = {}
    for v in primary.itertuples(index=False):      # the load_primary rule: a stated IT MW makes an unspecified basis IT
        b = sources._basis_from_text(v[7])
        basis[str(v[0])] = "critical_it" if b == "unspecified" and pd.notna(v[8]) else b
    ev = pd.read_csv(sources.EVIDENCE_CSV, dtype=str)
    copied = ev[ev.evidence_id.str.startswith("EV-P-")]
    mismatch = {e: (b, basis[e[3:]]) for e, b in zip(copied.evidence_id, copied.capacity_basis) if b != basis[e[3:]]}
    assert not mismatch
