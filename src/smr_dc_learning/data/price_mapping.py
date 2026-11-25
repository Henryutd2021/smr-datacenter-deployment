"""Assign each data-center site to an hourly price series id (``"<ISO>:<location>"``).

First-wave rules use the representative hub / zone series that exist on disk; sites in non-ISO
regions receive a flagged proxy. The zone-level refinement is ``zone_mapping``
(polygon-based zone assignment).
"""
from __future__ import annotations

import pandas as pd

DOMINION_STATES = {"VA", "MD", "DC", "NC", "WV", "DE"}
MISO_HUB_BY_STATE = {
    "IL": "MISO:ILLINOIS.HUB", "IN": "MISO:INDIANA.HUB", "MI": "MISO:INDIANA.HUB", "OH": "MISO:INDIANA.HUB",
    "KY": "MISO:INDIANA.HUB", "MN": "MISO:MINN.HUB", "WI": "MISO:MINN.HUB", "IA": "MISO:MINN.HUB", "ND": "MISO:MINN.HUB",
    "SD": "MISO:MINN.HUB", "MT": "MISO:MINN.HUB", "LA": "MISO:LOUISIANA.HUB", "MS": "MISO:LOUISIANA.HUB",
    "AR": "MISO:ARKANSAS.HUB", "TX": "MISO:ARKANSAS.HUB", "MO": "MISO:ARKANSAS.HUB",
}
NYC_COUNTIES = {"New York County", "Kings County", "Queens County", "Bronx County", "Richmond County",
                "Nassau County", "Suffolk County"}
HUDSON_COUNTIES = {"Westchester County", "Rockland County", "Putnam County", "Dutchess County", "Orange County",
                   "Ulster County", "Sullivan County", "Columbia County", "Greene County"}
SOUTHEAST_PROXY = {"AL": "MISO:LOUISIANA.HUB", "MS": "MISO:LOUISIANA.HUB"}
WEST_PROXY = {"AZ": "CAISO:TH_SP15_GEN-APND", "NV": "CAISO:TH_SP15_GEN-APND", "NM": "CAISO:TH_SP15_GEN-APND",
              "UT": "CAISO:TH_SP15_GEN-APND", "OR": "CAISO:TH_NP15_GEN-APND", "WA": "CAISO:TH_NP15_GEN-APND",
              "ID": "CAISO:TH_NP15_GEN-APND", "MT": "CAISO:TH_NP15_GEN-APND", "CO": "SPP:SPPNORTH_HUB",
              "WY": "SPP:SPPNORTH_HUB", "NE": "SPP:SPPNORTH_HUB"}


def _rule(region: str, state: str, lat: float, lon: float, county: str) -> tuple[str, str, bool]:
    if region == "PJM":
        return ("PJM:DOMINION HUB" if state in DOMINION_STATES else "PJM:WESTERN HUB"), "pjm_state", False
    if region == "MISO":
        return MISO_HUB_BY_STATE.get(state, "MISO:INDIANA.HUB"), "miso_state", False
    if region == "ERCOT":
        if lon < -100.0:
            return "ERCOT:HB_WEST", "ercot_lonlat", False
        if lat < 30.5 and lon > -96.5:
            return "ERCOT:HB_HOUSTON", "ercot_lonlat", False
        if lat < 30.5:
            return "ERCOT:HB_SOUTH", "ercot_lonlat", False
        return "ERCOT:HB_NORTH", "ercot_lonlat", False
    if region == "CAISO":
        if lat >= 37.0:
            return "CAISO:TH_NP15_GEN-APND", "caiso_lat", False
        if lat < 35.0:
            return "CAISO:TH_SP15_GEN-APND", "caiso_lat", False
        return "CAISO:TH_ZP26_GEN-APND", "caiso_lat", False
    if region == "SPP":
        return "SPP:SPPNORTH_HUB", "spp_single_hub", False
    if region == "NYISO":
        if county in NYC_COUNTIES:
            return "NYISO:N.Y.C.", "nyiso_county", county in {"Nassau County", "Suffolk County"}
        if county in HUDSON_COUNTIES:
            return "NYISO:HUD VL", "nyiso_county", False
        if lon < -76.0:
            return "NYISO:WEST", "nyiso_lonlat", False
        if lat > 43.5:
            return "NYISO:NORTH", "nyiso_lonlat", False
        return "NYISO:HUD VL", "nyiso_fallback", True
    if region == "ISONE":
        if state == "CT":
            return "ISO-NE:.Z.CONNECTICUT", "isone_state", False
        if state == "ME":
            return "ISO-NE:.Z.MAINE", "isone_state", False
        if state == "MA" and lon > -71.8:
            return "ISO-NE:.Z.NEMASSBOST", "isone_state_lon", False
        return "ISO-NE:.H.INTERNAL_HUB", "isone_hub", False
    if region == "SOUTHEAST":
        return SOUTHEAST_PROXY.get(state, "PJM:DOMINION HUB"), "southeast_proxy", True
    if region == "WEST":
        return WEST_PROXY.get(state, "CAISO:TH_NP15_GEN-APND"), "west_proxy", True
    return "PJM:WESTERN HUB", "unmapped_proxy", True


def assign_price_series(sites: pd.DataFrame, available: set[str]) -> pd.DataFrame:
    by_iso: dict[str, list[str]] = {}
    for s in sorted(available):
        by_iso.setdefault(s.split(":", 1)[0], []).append(s)
    rows = []
    for r in sites.itertuples(index=False):
        sid, rule, proxy = _rule(str(r.region), str(r.state_abb), float(r.lat), float(r.lon), str(getattr(r, "county", "")))
        if sid not in available:
            iso = sid.split(":", 1)[0]
            alt = by_iso.get(iso) or by_iso.get("PJM") or sorted(available)
            sid, rule, proxy = alt[0], rule + "_fallback", True
        rows.append(dict(site_id=r.site_id, series_id=sid, mapping_rule=rule, is_proxy=bool(proxy)))
    return pd.DataFrame(rows)
