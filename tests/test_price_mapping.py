"""Tests for assigning each data-center site to an hourly price series."""
import pandas as pd

from smr_dc_learning.data import price_mapping as pm

AVAILABLE = {
    "PJM:DOMINION HUB", "PJM:WESTERN HUB", "MISO:INDIANA.HUB", "MISO:ILLINOIS.HUB", "MISO:MINN.HUB",
    "MISO:LOUISIANA.HUB", "MISO:ARKANSAS.HUB", "ERCOT:HB_NORTH", "ERCOT:HB_HOUSTON", "ERCOT:HB_SOUTH", "ERCOT:HB_WEST",
    "CAISO:TH_NP15_GEN-APND", "CAISO:TH_SP15_GEN-APND", "CAISO:TH_ZP26_GEN-APND", "SPP:SPPNORTH_HUB",
    "NYISO:N.Y.C.", "NYISO:HUD VL", "NYISO:WEST", "NYISO:NORTH", "ISO-NE:.H.INTERNAL_HUB", "ISO-NE:.Z.NEMASSBOST",
    "ISO-NE:.Z.CONNECTICUT", "ISO-NE:.Z.MAINE",
}


def sites():
    return pd.DataFrame([
        dict(site_id="va", region="PJM", state_abb="VA", lat=39.0, lon=-77.5, county="Loudoun County"),
        dict(site_id="oh", region="PJM", state_abb="OH", lat=40.0, lon=-83.0, county="Franklin County"),
        dict(site_id="tx-dal", region="ERCOT", state_abb="TX", lat=32.8, lon=-96.8, county="Dallas County"),
        dict(site_id="tx-hou", region="ERCOT", state_abb="TX", lat=29.8, lon=-95.4, county="Harris County"),
        dict(site_id="ca-n", region="CAISO", state_abb="CA", lat=37.4, lon=-121.9, county="Santa Clara County"),
        dict(site_id="ca-s", region="CAISO", state_abb="CA", lat=34.0, lon=-118.2, county="Los Angeles County"),
        dict(site_id="il", region="MISO", state_abb="IL", lat=41.8, lon=-87.6, county="Cook County"),
        dict(site_id="nyc", region="NYISO", state_abb="NY", lat=40.7, lon=-74.0, county="New York County"),
        dict(site_id="ma", region="ISONE", state_abb="MA", lat=42.4, lon=-71.1, county="Middlesex County"),
        dict(site_id="ks", region="SPP", state_abb="KS", lat=39.0, lon=-95.0, county="Douglas County"),
        dict(site_id="ga", region="SOUTHEAST", state_abb="GA", lat=33.7, lon=-84.4, county="Fulton County"),
        dict(site_id="az", region="WEST", state_abb="AZ", lat=33.4, lon=-112.0, county="Maricopa County"),
        dict(site_id="or", region="WEST", state_abb="OR", lat=45.6, lon=-121.2, county="Wasco County"),
    ])


def test_iso_sites_map_to_in_iso_series():
    out = pm.assign_price_series(sites(), AVAILABLE).set_index("site_id")
    assert out.loc["va", "series_id"] == "PJM:DOMINION HUB"
    assert out.loc["oh", "series_id"] == "PJM:WESTERN HUB"
    assert out.loc["tx-dal", "series_id"] == "ERCOT:HB_NORTH"
    assert out.loc["tx-hou", "series_id"] == "ERCOT:HB_HOUSTON"
    assert out.loc["ca-n", "series_id"] == "CAISO:TH_NP15_GEN-APND"
    assert out.loc["ca-s", "series_id"] == "CAISO:TH_SP15_GEN-APND"
    assert out.loc["il", "series_id"] == "MISO:ILLINOIS.HUB"
    assert out.loc["nyc", "series_id"] == "NYISO:N.Y.C."
    assert out.loc["ma", "series_id"] == "ISO-NE:.Z.NEMASSBOST"
    assert out.loc["ks", "series_id"] == "SPP:SPPNORTH_HUB"
    assert not out.loc[["va", "oh", "tx-dal", "ca-n", "il", "nyc", "ma", "ks"], "is_proxy"].any()


def test_non_iso_sites_get_flagged_proxies():
    out = pm.assign_price_series(sites(), AVAILABLE).set_index("site_id")
    assert out.loc["ga", "is_proxy"] and out.loc["az", "is_proxy"] and out.loc["or", "is_proxy"]
    assert out.loc["ga", "series_id"] in AVAILABLE
    assert out.loc["az", "series_id"] == "CAISO:TH_SP15_GEN-APND"
    assert out.loc["or", "series_id"] == "CAISO:TH_NP15_GEN-APND"


def test_every_assigned_series_is_available():
    out = pm.assign_price_series(sites(), AVAILABLE)
    assert set(out.series_id) <= AVAILABLE
    assert out.series_id.notna().all()
