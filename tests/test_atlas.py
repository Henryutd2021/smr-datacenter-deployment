"""Tests for the PNNL IM3 data-center atlas site builder."""
from pathlib import Path

import pandas as pd
import pytest

from smr_dc_learning.data import atlas

ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "data/raw/pnnl_datacenter_atlas/github_74ab37d5/im3_us_data_center_locations.gpkg"
ISO = ROOT / "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson"
pytestmark = pytest.mark.skipif(not (GPKG.exists() and ISO.exists()),
                                reason="needs the PNNL atlas in data/raw (not shipped)")


@pytest.fixture(scope="module")
def sites():
    return atlas.build_sites(GPKG, ISO)


def _independent_counts():
    """Independent oracle: dedupe exact duplicate features, then count containment with a plain sjoin."""
    import geopandas as gpd

    def dd(layer):
        g = gpd.read_file(GPKG, layer=layer)
        g["wkb"] = g.geometry.to_wkb()
        return g.drop_duplicates(["id", "wkb"]).reset_index(drop=True)

    b, c, p = dd("building"), dd("campus"), dd("point")
    b["k"] = range(len(b))
    inside = gpd.sjoin(b[["k", "geometry"]], c[["geometry"]], predicate="within", how="inner").k.nunique()
    polys = gpd.GeoDataFrame(geometry=pd.concat([b.geometry, c.geometry], ignore_index=True), crs=b.crs)
    p["k"] = range(len(p))
    pin = gpd.sjoin(p[["k", "geometry"]], polys, predicate="within", how="inner").k.nunique()
    return len(b), len(c), len(p), inside, pin


def test_layers_are_merged_without_double_counting(sites):
    nb, nc, npnt, inside, pin = _independent_counts()
    counts = sites.layer.value_counts().to_dict()
    assert nb == 1237 and nc == 132 and npnt == 105  # the atlas carries 2 + 3 exact duplicate features
    assert counts["campus"] == nc
    # buildings inside a campus polygon fold into the campus; points inside a building or campus are
    # duplicates; one building and one point in Puerto Rico fall outside every grid polygon and are dropped
    assert counts["building"] == nb - inside - 1
    assert counts["point"] == npnt - pin - 1
    assert sites.site_id.is_unique


def test_campus_records_carry_their_buildings(sites):
    c = sites[sites.layer == "campus"]
    assert c.n_buildings.max() == 12
    assert c.n_buildings.sum() == _independent_counts()[3]
    assert (c.building_sqft.fillna(0) <= c.campus_sqft).all()


def test_every_site_gets_a_region_and_iso_code(sites):
    assert set(sites.region.unique()) >= {"PJM", "MISO", "ERCOT", "CAISO", "SPP", "NYISO", "ISONE", "SOUTHEAST", "WEST"}
    assert sites.region.isna().sum() == 0
    assert sites[sites.state_abb == "PR"].empty  # outside the modelled grid


def test_operator_classes_are_assigned(sites):
    assert set(sites.operator_class.unique()) <= {"hyperscale", "colocation", "enterprise", "public", "unknown"}
    aws = sites[sites.operator.fillna("").str.contains("Amazon")]
    assert (aws.operator_class == "hyperscale").all()
