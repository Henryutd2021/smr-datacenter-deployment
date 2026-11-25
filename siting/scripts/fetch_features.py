#!/usr/bin/env python3
"""Pull national ArcGIS feature layers listed here into data/raw/siting/<id>/ (resumable)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import RAW_DIR
from smr_dc_learning.siting.arcgis import fetch_layer

HIFLD = "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services"
FAA = "https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services"
NPS = "https://mapservices.nps.gov/arcgis/rest/services"
SOURCES = {
    "hifld_transmission": (f"{HIFLD}/US_Electric_Power_Transmission_Lines/FeatureServer/0", {}),
    "hifld_gas_pipelines": (f"{HIFLD}/Natural_Gas_Interstate_and_Intrastate_Pipelines_1/FeatureServer/0", {}),
    "hifld_crude_pipelines": (f"{HIFLD}/Crude_Oil_Trunk_Pipelines_1/FeatureServer/0", {}),
    "hifld_hgl_pipelines": (f"{HIFLD}/Hydrocarbon_Gas_Liquids_Pipelines_1/FeatureServer/0", {}),
    "hifld_product_pipelines": (f"{HIFLD}/Petroleum_Products_Pipelines_1/FeatureServer/0", {}),
    "faa_airports": (f"{FAA}/US_Airport/FeatureServer/0", {}),
    "faa_runways": (f"{FAA}/Runways/FeatureServer/0", {}),
    "nps_nrhp_polygons": (f"{NPS}/cultural_resources/nrhp_locations/MapServer/1", {"geometry_precision": 5}),
    "nps_nrhp_points": (f"{NPS}/cultural_resources/nrhp_locations/MapServer/0", {}),
    "bts_waterway_lines": ("https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/Waterway_Networks/FeatureServer/1", {}),
    "bts_waterway_nodes": ("https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/Waterway_Networks/FeatureServer/0", {}),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*", default=list(SOURCES))
    args = parser.parse_args()
    for key in args.sources:
        url, kw = SOURCES[key]
        try:
            m = fetch_layer(url, RAW_DIR / key, **kw)
            print(key, "done:", m["features_downloaded"], "/", m["count_reported"], flush=True)
        except Exception as exc:  # keep going with the other sources
            print(key, "FAILED:", exc, flush=True)


if __name__ == "__main__":
    main()
