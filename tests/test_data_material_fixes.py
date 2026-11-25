"""Boundary regressions for evidence-preserving inventory and plant-identity fixes."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.datacenters import national, sources
from smr_dc_learning.integrated import candidates, demand_inventory
from test_audit_fixes_2026_09_23 import _ledger_row, _small_ledger
from test_integrated_demand_inventory import inventory  # noqa: F401

CORRECTIONS = (Path(__file__).resolve().parents[1]
               / "data/inputs/datacenters/evidence/national_table_corrections.csv")
needs_corrections = pytest.mark.skipif(not CORRECTIONS.exists(),
                                       reason="needs data/inputs/datacenters (not shipped)")


def test_finish_preserves_declared_nonpoint_coordinate_kind(monkeypatch):
    monkeypatch.setattr(sources, "_state_from_point", lambda frame: frame)
    rows = [sources._row(source_record_id=str(i), name="Acme", state="VA", lat=38., lon=-77.,
                        coord_kind=kind) for i, kind in enumerate(["county_centroid", "approximate", None])]
    result = sources._finish(rows, "computeatlas", None)
    assert result.coord_kind.tolist() == ["county_centroid", "approximate", "source"]


def test_computeatlas_precision_uses_full_source_description(monkeypatch):
    rows = [["ca1", "Acme Site", "VA", "Town", "Acme", "planned", np.nan, 100.,
             "2026-01-01", 38., -77., "source", "checked", "x" * 310 + "; Coordinates are approximate"],
            ["ca2", "Exact Site", "VA", "Town", "Acme", "planned", np.nan, 50.,
             "2026-01-01", 38., -77., "source", "checked", "Approximate power of 50 MW"]]
    monkeypatch.setattr(sources, "_sheet", lambda _: pd.DataFrame(rows))
    monkeypatch.setattr(sources, "_state_from_point", lambda frame: frame)
    result = sources.load_computeatlas()
    assert result.coord_kind.tolist() == ["approximate", "source"]


@pytest.mark.parametrize("note,expected", [
    ("Coordinates are an approximate geocode of the street address.", "approximate"),
    ("Coordinates are the Glendale area centroid.", "approximate"),
    ("Coordinates are Ellendale city centroid; exact site is northeast of the city.", "approximate"),
    ("Coordinates approximate for Calvert Cliffs area.", "approximate"),
    ("Location is a Tulsa centroid approximation only.", "approximate"),
    ("Coordinates are a nature-preserve-level approximation.", "approximate"),
    ("Coordinates corrected to Social Circle city centroid (33.6562 N).", "approximate"),
    ("Coordinates corrected: Abernathy is at approximately 33.84 N, 101.84 W.", "source"),
    ("Coordinates are precise. Approximate campus capacity is 100 MW.", "source"),
    ("Coordinates are not approximate.", "source"),
    ("Coordinates are exact, 5 km from the town centroid.", "source"),
])
def test_computeatlas_structures_explicit_coordinate_declarations(monkeypatch, note, expected):
    row = ["ca1", "Acme Site", "VA", "Town", "Acme", "planned", np.nan, 100.,
           "2026-01-01", 38., -77., "source", "checked", note]
    monkeypatch.setattr(sources, "_sheet", lambda _: pd.DataFrame([row]))
    monkeypatch.setattr(sources, "_state_from_point", lambda frame: frame)
    assert sources.load_computeatlas().coord_kind.iloc[0] == expected


def test_sources_consumed_by_curated_backbone_removal_remain_auditable():
    ledger, pnnl = _small_ledger()
    correction = pd.DataFrame([dict(action="drop_duplicate", obs_id="cleanview:2", duplicate_of="3",
                                    new_capacity_mw=None, new_status=None)])
    result = national.build_national(ledger, pnnl, correction)
    record = result["suppressed"].set_index("obs_id").loc["computeatlas:11"]
    assert record.reason == "curated_duplicate_via_backbone:2"
    assert record.matched_record == "3" and record.capacity_mw == 900.
    assert record.status == "planned"
    assert "CA:11" not in set(result["table"].row_id)
    assert result["table"].set_index("row_id").loc["3", "capacity_mw"] == 60.


def test_national_precision_follows_coordinates_not_source_brand():
    ledger, pnnl = _small_ledger()
    ledger.loc[ledger.obs_id.eq("cleanview:2"), "coord_kind"] = "county_centroid"
    ledger.loc[ledger.obs_id.eq("computeatlas:12"), "coord_kind"] = "approximate"
    result = national.build_national(ledger, pnnl)["table"].set_index("row_id")
    assert result.loc["2", "coordinate_precision"] == "centroid_only"
    assert result.loc["CA:12", "coordinate_precision"] == "centroid_only"
    assert result.loc["3", "coordinate_precision"] == "source_point"


def test_campus_totals_and_summary_exclude_demoted_parent_capacity():
    rows = pd.DataFrame({
        "row_id": ["b1", "b2", "parent"],
        "name": ["Acme Field Building 1", "Acme Field Building 2", "Acme Field Campus"],
        "operator_canon": ["Acme"] * 3, "state": ["VA"] * 3,
        "lat": [38., 38.001, 38.002], "lon": [-77.] * 3,
        "capacity_mw": [40., 60., 1000.],
        "row_role": ["facility_row", "facility_row", "campus_record_duplicating_backbone_buildings"],
        "status_group": ["operating", "planned", "planned"],
        "facility_mw_harmonised": [40., 60., 1000.], "in_pnnl": [False] * 3,
    })
    result = national.campus_rollup(rows)
    assert result.campus_capacity_mw.tolist() == [100., 100., 100.]
    assert result.campus_n_rows.tolist() == [2, 2, 2]
    campus = national._campus_table(result).iloc[0]
    assert campus.capacity_sum_mw == 100.
    assert campus.facility_mw_harmonised_sum == 100.
    assert campus.n_planned == 1 and campus.n_rows == 2
    assert set(campus.row_ids.split("|")) == {"b1", "b2"}


@pytest.mark.parametrize("operator,demoted", [("Acme", True), ("Other", False), (None, False)])
def test_final_campus_demotion_requires_operator_evidence_and_refreshes_totals(monkeypatch, operator, demoted):
    ledger, pnnl = _small_ledger()
    ledger = pd.concat([ledger, pd.DataFrame([
        _ledger_row("cleanview", "b1", "Acme Field Building 1", "VA", 38., -77., "operating", 40.),
        _ledger_row("cleanview", "b2", "Acme Field Building 2", "VA", 38.001, -77., "operating", 60.),
        _ledger_row("computeatlas", "parent", "Acme Field Campus", "VA", 38.002, -77., "planned", 1000.,
                    operator=operator, scope="campus"),
    ])], ignore_index=True)
    # Isolate the final campus classification from earlier source-record linking.
    def no_links(*args, **kwargs):
        return pd.DataFrame(columns=["row_id", "obs_id", "source", "rule", "score", "distance_km", "name_sim"])
    monkeypatch.setattr(national, "_link_by_geo", no_links)
    monkeypatch.setattr(national, "_link_by_name", no_links)
    result = national.build_national(ledger, pnnl)["table"].set_index("row_id")
    parent = result.loc["CA:parent"]
    assert (parent.row_role == "campus_record_duplicating_backbone_buildings") == demoted
    if demoted:
        assert parent.campus_capacity_mw == 100.
        assert parent.campus_n_rows == 2
        assert result.loc["b1", "campus_capacity_mw"] == 100.
    else:
        assert parent.capacity_mw == 1000.


def test_plant_ba_overrides_retail_identity_but_missing_plant_ba_does_not(monkeypatch):
    sites = pd.DataFrame({"site_id": ["plant", "missing", "patch"], "state": ["MI"] * 3,
                          "lat": [42.] * 3, "lon": [-83.] * 3,
                          "plant_ba": ["MISO", "NOT AVAILABLE", None]})
    zones = pd.DataFrame({"site_id": sites.site_id, "cntrl_area": ["PJM"] * 3,
                          "utility_name": ["Retail utility"] * 3, "holding_co": [None] * 3,
                          "iso": ["PJM"] * 3, "iso_method": ["hifld_ba"] * 3,
                          "series_primary": ["PJM:WESTERN HUB"] * 3, "is_proxy": [False] * 3})
    monkeypatch.setattr(candidates.zone_mapping.GeoLayers, "load", lambda _: None)
    monkeypatch.setattr(candidates.zone_mapping, "assign_zones", lambda *args: zones.copy())
    monkeypatch.setattr(candidates, "site_regions", lambda *args: pd.Series(["PJM"] * 3))
    result = candidates.assign_zones(sites, Path("unused"))
    assert result.balancing_authority.tolist() == ["MISO", "PJM", "PJM"]
    assert result.iso.tolist() == ["MISO", "PJM", "PJM"]
    assert result.utility.tolist() == ["Retail utility"] * 3
    assert result.territory_balancing_authority.tolist() == ["PJM"] * 3
    assert result.plant_ba_conflict.tolist() == [True, False, False]
    assert pd.isna(result.loc[0, "proxy_price_series"])


@needs_corrections
def test_tmi_source_record_has_a_specific_auditable_nonload_correction():
    path = Path(__file__).resolve().parents[1] / "data/inputs/datacenters/evidence/national_table_corrections.csv"
    table = pd.read_csv(path)
    row = table[table.obs_id.eq("servercountry:SC-0435")]
    assert len(row) == 1
    assert row.iloc[0].action == "drop_not_load"
    assert "sec.gov" in row.iloc[0].evidence_url
    ledger, pnnl = _small_ledger()
    ledger = pd.concat([ledger, pd.DataFrame([
        _ledger_row("servercountry", "SC-0435", "Microsoft Nuclear Plant Energy Supply",
                    "PA", 40.15, -76.72, "planned", 835., operator="Microsoft"),
        _ledger_row("servercountry", "other", "Homer City gas plant for data center campus",
                    "PA", 40.55, -79.13, "planned", 100., operator="Other"),
    ])], ignore_index=True)
    result = national.build_national(ledger, pnnl, row)
    assert "SC:SC-0435" not in set(result["table"].row_id)
    assert "SC:other" in set(result["table"].row_id)
    assert result["suppressed"].set_index("obs_id").loc["servercountry:SC-0435", "reason"] == "curated_not_load"


def test_future_operating_year_is_quarantined_without_guessing_project_stage():
    rows = pd.DataFrame({"row_id": ["future", "current", "past", "expansion"],
                         "status_group": ["operating"] * 4,
                         "year_operational": [2027., 2026., 2025., np.nan],
                         "capacity_mw": [100., 50., 25., 75.]})
    result = demand_inventory.quarantine_future_operating(rows, 2026)
    assert result.status_group.tolist() == ["unknown", "operating", "operating", "operating"]
    assert result.future_operating_year_conflict.tolist() == [True, False, False, False]
    assert result.source_status_group_before_date_check.tolist() == ["operating"] * 4
    pd.testing.assert_series_equal(result.capacity_mw, rows.capacity_mw)
    pd.testing.assert_series_equal(result.year_operational, rows.year_operational)
    assert rows.status_group.tolist() == ["operating"] * 4


def test_inventory_future_year_keeps_an_explicit_unresolved_record(inventory):
    from smr_dc_learning.data.dc_load import TierParams

    root, cfg = inventory
    cfg["demand"]["data_vintage_year"] = 2026
    path = root / "national/us_datacenters_clean.csv"
    rows = pd.read_csv(path)
    rows["year_operational"] = np.nan
    rows.loc[rows.row_id.eq("n1"), "year_operational"] = 2027
    rows.loc[rows.row_id.eq("n2"), "year_operational"] = 2025
    rows.to_csv(path, index=False)
    original_bytes = path.read_bytes()
    result = demand_inventory.build_inventory(root, cfg, TierParams.default())
    member = result["members"].set_index("row_id")
    assert member.loc["n1", "avg_mw_base"] == 0
    assert member.loc["n1", "avg_mw_raw"] > 0
    assert member.loc["n1", "facility_mw"] == 15
    assert member.loc["n1", "year_operational"] == 2027
    assert member.loc["n1", "source_status_group_before_date_check"] == "operating"
    assert member.loc["n2", "avg_mw_base"] > 0
    coverage = result["coverage"].query("source == 'national'").set_index("source_record_id")
    assert coverage.loc["n1", "coverage_status"] == "unresolved_future_operating_year"
    assert coverage.loc["n1", "future_operating_year_conflict"]
    assert coverage.loc["n1", "status_group"] == "unknown"
    assert result["national"].set_index("row_id").loc["n1", "status_group"] == "unknown"
    assert path.read_bytes() == original_bytes
