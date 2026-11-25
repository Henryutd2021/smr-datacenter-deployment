"""Tests for HIFLD/polygon-based zone assignment."""
from pathlib import Path

import pandas as pd
import pytest

from smr_dc_learning.data import zone_mapping as zm

GEO = Path(__file__).resolve().parents[1] / "data/raw/geo"
pytestmark = pytest.mark.skipif(not (GEO / "hifld_electric_retail_service_territories.gpkg").exists(), reason="geo layers missing")


@pytest.fixture(scope="module")
def layers():
    return zm.GeoLayers.load(GEO)


def pts():
    return pd.DataFrame([
        dict(site_id="loudoun", state_abb="VA", county="Loudoun County", region="PJM", lat=39.02, lon=-77.45),
        dict(site_id="columbus", state_abb="OH", county="Franklin County", region="PJM", lat=39.98, lon=-82.99),
        dict(site_id="chicago", state_abb="IL", county="Cook County", region="PJM", lat=41.85, lon=-87.65),
        dict(site_id="dallas", state_abb="TX", county="Dallas County", region="ERCOT", lat=32.78, lon=-96.80),
        dict(site_id="austin", state_abb="TX", county="Travis County", region="ERCOT", lat=30.27, lon=-97.74),
        dict(site_id="santaclara", state_abb="CA", county="Santa Clara County", region="CAISO", lat=37.35, lon=-121.95),
        dict(site_id="la", state_abb="CA", county="Los Angeles County", region="CAISO", lat=34.05, lon=-118.25),
        dict(site_id="nyc", state_abb="NY", county="New York County", region="NYISO", lat=40.75, lon=-73.99),
        dict(site_id="boston", state_abb="MA", county="Suffolk County", region="ISONE", lat=42.36, lon=-71.06),
        dict(site_id="atlanta", state_abb="GA", county="Fulton County", region="SOUTHEAST", lat=33.75, lon=-84.39),
        dict(site_id="phoenix", state_abb="AZ", county="Maricopa County", region="WEST", lat=33.45, lon=-112.07),
        dict(site_id="quincy", state_abb="WA", county="Grant County", region="WEST", lat=47.23, lon=-119.85),
        dict(site_id="altoona", state_abb="IA", county="Polk County", region="MISO", lat=41.65, lon=-93.47),
    ])


def test_iso_and_zone_assignment(layers):
    m = zm.assign_zones(pts(), layers).set_index("site_id")
    assert m.loc["loudoun", "iso"] == "PJM" and m.loc["loudoun", "zone_code"] == "DOM"
    assert m.loc["columbus", "zone_code"] == "AEP"
    assert m.loc["chicago", "zone_code"] == "COMED"
    assert m.loc["dallas", "series_primary"] == "ERCOT:LZ_NORTH"
    assert m.loc["austin", "series_primary"] == "ERCOT:LZ_AEN"
    assert m.loc["santaclara", "series_primary"] == "CAISO:DLAP_PGAE-APND"
    assert m.loc["la", "iso"] == "NONISO_W" and m.loc["la", "cntrl_area"] == "LDWP" and m.loc["la", "is_proxy"]
    assert m.loc["nyc", "series_primary"] == "NYISO:N.Y.C."
    assert m.loc["boston", "series_primary"] == "ISO-NE:.Z.NEMASSBOST"
    assert m.loc["atlanta", "iso"] == "NONISO_SE" and m.loc["atlanta", "cntrl_area"] == "SOCO"
    assert m.loc["phoenix", "iso"] == "NONISO_W" and m.loc["phoenix", "series_primary"] == "CAISO:TH_SP15_GEN-APND"
    assert m.loc["quincy", "iso"] == "NONISO_W"
    assert m.loc["altoona", "series_primary"] == "MISO:MINN.HUB"


def test_resolve_series_uses_fallbacks_when_primary_missing(layers):
    m = zm.assign_zones(pts(), layers)
    available = {"PJM:DOMINION HUB", "PJM:WESTERN HUB", "ERCOT:HB_NORTH", "ERCOT:HB_HUBAVG", "CAISO:TH_NP15_GEN-APND",
                 "CAISO:TH_SP15_GEN-APND", "NYISO:N.Y.C.", "ISO-NE:.H.INTERNAL_HUB", "MISO:MINN.HUB", "MISO:INDIANA.HUB",
                 "MISO:LOUISIANA.HUB", "SPP:SPPNORTH_HUB"}
    r = zm.resolve_series(m, available).set_index("site_id")
    assert r.loc["loudoun", "series_id"] == "PJM:DOMINION HUB" and r.loc["loudoun", "is_proxy"]
    assert r.loc["dallas", "series_id"] == "ERCOT:HB_NORTH"
    assert r.loc["austin", "series_id"] == "ERCOT:HB_HUBAVG"
    assert r.loc["nyc", "series_id"] == "NYISO:N.Y.C." and not r.loc["nyc", "is_proxy"]
    assert set(r.series_id) <= available
