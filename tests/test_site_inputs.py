"""Current production tables carry grid metadata; national inventory owns demand."""
from pathlib import Path

import pandas as pd

from smr_dc_learning.data import atlas, site_inputs


ROOT = Path(__file__).resolve().parents[1]


def test_production_site_identity_preserves_parent_campus_mapping():
    campus = {"G1": "campus:1"}
    assert site_inputs.production_site_id("building:2", "member_building", campus, "G1") == "c-1"
    assert site_inputs.production_site_id("point:3", "member_point", campus, "G1") == "c-1"
    assert site_inputs.production_site_id("building:4", "standalone", campus, "G2") == "b-4"
    assert site_inputs.production_site_id("point:5", "standalone", campus, "G3") == "p-5"


def test_site_metadata_does_not_reintroduce_area_based_demand(monkeypatch):
    expected = pd.DataFrame({
        "site_id": ["b-1"], "operator_class": ["hyperscale"],
        "building_sqft": [100_000.], "region": ["PJM"], "iso": ["PJM"], "state_abb": ["VA"],
    })
    monkeypatch.setattr(atlas, "build_sites", lambda *args: expected)
    monkeypatch.setattr(atlas, "sites_to_table", lambda frame: frame.copy())
    actual = site_inputs.build_sites(site_inputs.InputPaths.default(ROOT))
    pd.testing.assert_frame_equal(actual, expected)
    assert not {"avg_load_mw", "avg_mw", "peak_mw", "grid_mw", "it_mw_design", "load_factor"} & set(actual)


def test_reference_price_source_is_project_local():
    paths = site_inputs.InputPaths.default(ROOT)
    assert paths.reference_lmp_parquet == ROOT / site_inputs.REFERENCE_LMP


def test_all_sites_keeps_grid_identity_and_uses_configured_price_year(tmp_path, monkeypatch):
    paths = site_inputs.InputPaths.default(ROOT, out_dir=tmp_path)
    sites = pd.DataFrame({"site_id": ["b-1"], "state_abb": ["VA"], "region": ["PJM"]})
    mapping = pd.DataFrame({
        "site_id": ["b-1"], "utility_name": ["Utility"], "cntrl_area": ["PJM"],
        "series_id": ["PJM:DOM"], "is_proxy": [False],
    })
    contract = pd.DataFrame({"series_id": ["PJM:DOM"], "year": [2024]})
    monkeypatch.setattr(site_inputs, "build_prices", lambda _: contract)
    monkeypatch.setattr(site_inputs, "build_sites", lambda _: sites)
    years = []

    def map_prices(sites, contract, *, geo_dir, price_year):
        years.append(price_year)
        return mapping

    monkeypatch.setattr(site_inputs, "build_price_mapping", map_prices)
    monkeypatch.setattr(site_inputs, "attach_retail_prices", lambda sites, _: sites.assign(
        retail_industrial_usd_per_mwh=75., retail_match="utility"
    ))
    monkeypatch.setattr(site_inputs, "build_design_table", lambda _: pd.DataFrame({"design": ["ipwr77"]}))
    monkeypatch.setattr(site_inputs, "_write_build_meta", lambda *args: None)
    result = site_inputs.build_all(paths)["sites"]
    assert years == [2024]
    assert result.loc[0, "cntrl_area"] == "PJM"
    assert result.loc[0, "utility_name"] == "Utility"
    assert result.loc[0, "series_id"] == "PJM:DOM"
    assert result.loc[0, "retail_industrial_usd_per_mwh"] == 75.
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "sites.parquet"), result)
