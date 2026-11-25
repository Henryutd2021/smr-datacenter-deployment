"""Point -> balancing authority -> ISO -> pricing zone -> price series id.

Layers (all under data/raw/geo): HIFLD Electric Retail Service Territories (utility polygons with
``CNTRL_AREA``), ICF ERCOT load zones, NYPA NYISO zones (internal use only), EPA IPM v6 regions.
The result carries a primary series id plus ordered fallbacks; :func:`resolve_series` picks the first
one present in the price contract.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd

CNTRL_TO_ISO = {"PJM": "PJM", "MISO": "MISO", "SWPP": "SPP", "ERCO": "ERCOT", "CISO": "CAISO", "NYIS": "NYISO", "ISNE": "ISONE"}
SE_BAS = {"SOCO", "DUK", "CPLE", "TVA", "SCEG", "SC", "SEPA", "FPL", "FPC", "TEC", "JEA", "LGEE", "AECI", "GVL", "TAL",
          "SEC", "FMPP", "HST", "SPA", "NBSO"}
W_BAS = {"PACE", "PACW", "IPCO", "BPAT", "PGE", "PSEI", "AVA", "NWMT", "AZPS", "SRP", "TEPC", "NEVP", "PNM", "EPE", "PSCO",
         "WACM", "LDWP", "BANC", "IID", "CHPD", "DOPD", "GCPD", "SCL", "TPWR", "WALC", "WAUW", "TIDC", "AMPL"}
SE_PROXY = {"SOCO": "MISO:LOUISIANA.HUB", "GVL": "MISO:LOUISIANA.HUB", "TAL": "MISO:LOUISIANA.HUB", "SEPA": "MISO:LOUISIANA.HUB",
            "DUK": "PJM:DOMINION HUB", "CPLE": "PJM:DOMINION HUB", "SCEG": "PJM:DOMINION HUB", "SC": "PJM:DOMINION HUB",
            "TVA": "MISO:INDIANA.HUB", "LGEE": "MISO:INDIANA.HUB", "FPL": "MISO:LOUISIANA.HUB", "FPC": "MISO:LOUISIANA.HUB",
            "TEC": "MISO:LOUISIANA.HUB", "JEA": "MISO:LOUISIANA.HUB", "FMPP": "MISO:LOUISIANA.HUB", "SEC": "MISO:LOUISIANA.HUB",
            "HST": "MISO:LOUISIANA.HUB", "AECI": "SPP:SPPNORTH_HUB", "SPA": "SPP:SPPNORTH_HUB", "NBSO": "ISO-NE:.Z.MAINE"}
W_PROXY = {**{b: "CAISO:TH_NP15_GEN-APND" for b in ("BPAT", "PGE", "PSEI", "AVA", "CHPD", "DOPD", "GCPD", "SCL", "TPWR", "PACW",
                                                    "IPCO", "NWMT", "BANC", "TIDC", "AMPL")},
           **{b: "CAISO:TH_SP15_GEN-APND" for b in ("PACE", "NEVP", "AZPS", "SRP", "TEPC", "PNM", "EPE", "WALC", "IID", "LDWP")},
           **{b: "SPP:SPPNORTH_HUB" for b in ("PSCO", "WACM", "WAUW")}}

PJM_ZONE_PATTERNS = [
    ("AECO", r"ATLANTIC CITY"), ("AEP", r"APPALACHIAN POWER|OHIO POWER|INDIANA MICHIGAN|KENTUCKY POWER|KINGSPORT|WHEELING|AEP"),
    ("APS", r"MONONGAHELA|POTOMAC EDISON|WEST PENN"), ("ATSI", r"OHIO EDISON|CLEVELAND ELECTRIC|TOLEDO EDISON|PENNSYLVANIA POWER|PENN POWER"),
    ("BGE", r"BALTIMORE GAS"), ("COMED", r"COMMONWEALTH EDISON"), ("DAY", r"DAYTON POWER|AES OHIO"),
    ("DEOK", r"DUKE ENERGY OHIO|DUKE ENERGY KENTUCKY"), ("DOM", r"VIRGINIA ELECTRIC|DOMINION"), ("DPL", r"DELMARVA"),
    ("DUQ", r"DUQUESNE"), ("EKPC", r"EAST KENTUCKY"), ("JCPL", r"JERSEY CENTRAL"), ("METED", r"METROPOLITAN EDISON"),
    ("PECO", r"\bPECO\b"), ("PENELEC", r"PENNSYLVANIA ELECTRIC"), ("PEPCO", r"POTOMAC ELECTRIC"), ("PPL", r"\bPPL\b"),
    ("PSEG", r"PUBLIC SERVICE ELECTRIC"), ("RECO", r"ROCKLAND ELECTRIC"),
]
PJM_IPM_FALLBACK = {"PJM_Dom": "DOM", "PJM_COMD": "COMED", "PJM_ATSI": "ATSI", "PJM_AP": "APS", "PJM_PENE": "PENELEC",
                    "PJM_EMAC": "PSEG", "PJM_SMAC": "BGE", "PJM_WMAC": "PPL", "PJM_West": "AEP"}
PJM_HUB_BY_ZONE = {"DOM": "DOMINION HUB", "BGE": "DOMINION HUB", "PEPCO": "DOMINION HUB", "COMED": "N ILLINOIS HUB",
                   "PSEG": "EASTERN HUB", "JCPL": "EASTERN HUB", "PECO": "EASTERN HUB", "AECO": "EASTERN HUB", "DPL": "EASTERN HUB",
                   "RECO": "EASTERN HUB", "PPL": "EASTERN HUB", "METED": "EASTERN HUB", "AEP": "AEP-DAYTON HUB", "DAY": "AEP-DAYTON HUB",
                   "DEOK": "AEP-DAYTON HUB", "EKPC": "AEP-DAYTON HUB"}
MISO_HUB_BY_STATE = {"IL": "ILLINOIS.HUB", "IN": "INDIANA.HUB", "KY": "INDIANA.HUB", "MI": "MICHIGAN.HUB", "MN": "MINN.HUB",
                     "WI": "MINN.HUB", "IA": "MINN.HUB", "ND": "MINN.HUB", "SD": "MINN.HUB", "MT": "MINN.HUB", "MO": "ILLINOIS.HUB",
                     "LA": "LOUISIANA.HUB", "MS": "MS.HUB", "AR": "ARKANSAS.HUB", "TX": "TEXAS.HUB"}
MISO_HUB_FALLBACK = {"MICHIGAN.HUB": "INDIANA.HUB", "MS.HUB": "LOUISIANA.HUB", "TEXAS.HUB": "LOUISIANA.HUB"}
NYISO_ZONE_BY_TITLE = {"West": "WEST", "Genesee": "GENESE", "Central": "CENTRL", "North": "NORTH", "Mohawk Valley": "MHK VL",
                       "Capital": "CAPITL", "Hudson Valley": "HUD VL", "Millwood": "MILLWD", "Dunwoodie": "DUNWOD",
                       "N.Y.C.": "N.Y.C.", "Long Island": "LONGIL"}
ISONE_ZONE_BY_STATE = {"CT": ".Z.CONNECTICUT", "ME": ".Z.MAINE", "NH": ".Z.NEWHAMPSHIRE", "VT": ".Z.VERMONT", "RI": ".Z.RHODEISLAND"}
MA_ZONE_BY_COUNTY = {**{c: ".Z.NEMASSBOST" for c in ("Suffolk County", "Middlesex County", "Essex County", "Norfolk County")},
                     **{c: ".Z.SEMASS" for c in ("Plymouth County", "Bristol County", "Barnstable County", "Dukes County", "Nantucket County")},
                     **{c: ".Z.WCMASS" for c in ("Worcester County", "Hampden County", "Hampshire County", "Franklin County", "Berkshire County")}}
SPP_SOUTH_STATES = {"OK", "TX", "AR", "LA", "NM"}


@dataclass
class GeoLayers:
    hifld: gpd.GeoDataFrame
    ercot_zones: gpd.GeoDataFrame
    nyiso_zones: gpd.GeoDataFrame
    ipm: gpd.GeoDataFrame

    @classmethod
    def load(cls, geo_dir: Path | str) -> "GeoLayers":
        geo_dir = Path(geo_dir)
        return cls(
            hifld=gpd.read_file(geo_dir / "hifld_electric_retail_service_territories.gpkg")[["NAME", "STATE", "TYPE", "CNTRL_AREA", "HOLDING_CO", "geometry"]],
            ercot_zones=gpd.read_file(geo_dir / "ercot_load_zones_icf.geojson")[["NAME", "geometry"]],
            nyiso_zones=gpd.read_file(geo_dir / "nyiso_zones_nypa.geojson")[["Zone", "Title", "geometry"]],
            ipm=gpd.read_file(next((geo_dir / "epa_ipm_v6_regions").glob("*.shp")))[["IPM_Region", "geometry"]].to_crs("EPSG:4326"),
        )


def _first_ba(cntrl: str | None) -> str:
    if not isinstance(cntrl, str) or not cntrl.strip():
        return "NOT AVAILABLE"
    return cntrl.split(",")[0].strip()


def _pjm_zone(name: str, holding: str, ipm: str | None) -> tuple[str, str]:
    text = f"{name} | {holding}".upper()
    for zone, pat in PJM_ZONE_PATTERNS:
        if re.search(pat, text):
            return zone, "utility_crosswalk"
    if ipm in PJM_IPM_FALLBACK:
        return PJM_IPM_FALLBACK[ipm], "ipm_region"
    return "WESTERN HUB", "hub_fallback"


def _join_point(points: gpd.GeoDataFrame, layer: gpd.GeoDataFrame, cols: list[str]) -> pd.DataFrame:
    j = gpd.sjoin(points, layer[cols + ["geometry"]], predicate="within", how="left")
    j = j[~j.index.duplicated(keep="first")]
    return j[cols]


COARSE_REGION_TO_ISO = {"SOUTHEAST": "NONISO_SE", "WEST": "NONISO_W", "ALASKA": "AK", "HAWAII": "HI"}


def iso_for_ba(cntrl_area: str | None, region: str | None) -> tuple[str, str]:
    """ISO / non-ISO market of a balancing authority, with the coarse ISO-region layer as the fallback.

    Returns ``(iso, method)``; ``method`` is ``hifld_ba`` when the BA itself decides and ``coarse_iso_layer``
    when only the region layer does (an unknown BA and an unknown region give ``UNKNOWN``)."""
    ba = _first_ba(cntrl_area)
    iso = CNTRL_TO_ISO.get(ba)
    if iso is None:
        if ba in SE_BAS:
            iso = "NONISO_SE"
        elif ba in W_BAS:
            iso = "NONISO_W"
        elif ba == "CEA":
            iso = "AK"
        elif ba == "HECO":
            iso = "HI"
        else:
            return COARSE_REGION_TO_ISO.get(str(region), str(region)), "coarse_iso_layer"
    return iso, "hifld_ba"


def assign_zones(sites: pd.DataFrame, layers: GeoLayers) -> pd.DataFrame:
    pts = gpd.GeoDataFrame(sites[["site_id", "state_abb", "county", "region"]].copy(),
                           geometry=gpd.points_from_xy(sites.lon, sites.lat), crs="EPSG:4326")
    h = _join_point(pts, layers.hifld, ["NAME", "STATE", "CNTRL_AREA", "HOLDING_CO"])
    # sites outside every HIFLD polygon: nearest polygon within ~5 km
    missing = h["CNTRL_AREA"].isna()
    if missing.any():
        near = gpd.sjoin_nearest(pts[missing].to_crs("EPSG:5070"), layers.hifld.to_crs("EPSG:5070"), max_distance=5000, how="left")
        near = near[~near.index.duplicated(keep="first")]
        for col in ("NAME", "STATE", "CNTRL_AREA", "HOLDING_CO"):
            h.loc[missing, col] = near[col].values
    e = _join_point(pts, layers.ercot_zones, ["NAME"]).rename(columns={"NAME": "ercot_zone"})
    n = _join_point(pts, layers.nyiso_zones, ["Title"]).rename(columns={"Title": "nyiso_title"})
    i = _join_point(pts, layers.ipm, ["IPM_Region"])
    rows = []
    for k, r in enumerate(pts.itertuples(index=False)):
        name = str(h["NAME"].iloc[k] or ""); holding = str(h["HOLDING_CO"].iloc[k] or "")
        ba = _first_ba(h["CNTRL_AREA"].iloc[k]); ipm = i["IPM_Region"].iloc[k]
        state = str(r.state_abb); county = str(r.county or "")
        iso, method = iso_for_ba(h["CNTRL_AREA"].iloc[k], r.region)
        zone, zmethod, primary, fallbacks, proxy = None, method, None, [], False
        if iso == "PJM":
            zone, zmethod = _pjm_zone(name, holding, ipm)
            primary = f"PJM:{zone}"
            fallbacks = [f"PJM:{PJM_HUB_BY_ZONE.get(zone, 'WESTERN HUB')}", "PJM:WESTERN HUB"]
        elif iso == "MISO":
            zone = MISO_HUB_BY_STATE.get(state, "INDIANA.HUB"); zmethod = "state_hub"
            primary = f"MISO:{zone}"; fallbacks = [f"MISO:{MISO_HUB_FALLBACK.get(zone, 'INDIANA.HUB')}", "MISO:INDIANA.HUB"]
        elif iso == "ERCOT":
            up = f"{name} {holding}".upper()
            if "AUSTIN ENERGY" in up:
                zone, zmethod = "LZ_AEN", "noie_utility"
            elif "CPS ENERGY" in up or "SAN ANTONIO" in up:
                zone, zmethod = "LZ_CPS", "noie_utility"
            elif "LOWER COLORADO" in up or "LCRA" in up:
                zone, zmethod = "LZ_LCRA", "noie_utility"
            elif "RAYBURN" in up:
                zone, zmethod = "LZ_RAYBN", "noie_utility"
            elif isinstance(e["ercot_zone"].iloc[k], str):
                zone, zmethod = f"LZ_{e['ercot_zone'].iloc[k].upper()}", "polygon"
            else:
                zone, zmethod = "LZ_NORTH", "fallback"
            hub = zone.replace("LZ_", "HB_") if zone in ("LZ_HOUSTON", "LZ_NORTH", "LZ_SOUTH", "LZ_WEST") else "HB_HUBAVG"
            primary = f"ERCOT:{zone}"; fallbacks = [f"ERCOT:{hub}", "ERCOT:HB_HUBAVG"]
        elif iso == "CAISO":
            up = name.upper()
            if "PACIFIC GAS" in up:
                zone = "DLAP_PGAE-APND"
            elif "SOUTHERN CALIFORNIA EDISON" in up:
                zone = "DLAP_SCE-APND"
            elif "SAN DIEGO GAS" in up:
                zone = "DLAP_SDGE-APND"
            elif "VALLEY ELECTRIC" in up:
                zone = "DLAP_VEA-APND"
            else:
                zone = None
            hub = "TH_NP15_GEN-APND" if r.geometry.y >= 37.0 else ("TH_SP15_GEN-APND" if r.geometry.y < 35.0 else "TH_ZP26_GEN-APND")
            zmethod = "iou_dlap" if zone else "hub_latitude"
            primary = f"CAISO:{zone}" if zone else f"CAISO:{hub}"; fallbacks = [f"CAISO:{hub}", "CAISO:TH_SP15_GEN-APND"]
        elif iso == "SPP":
            zone = "SPPSOUTH_HUB" if state in SPP_SOUTH_STATES else "SPPNORTH_HUB"; zmethod = "state_hub"
            primary = f"SPP:{zone}"; fallbacks = ["SPP:SPPNORTH_HUB"]
        elif iso == "NYISO":
            t = n["nyiso_title"].iloc[k]
            zone = NYISO_ZONE_BY_TITLE.get(t) if isinstance(t, str) else None
            zmethod = "polygon" if zone else "fallback"
            zone = zone or "HUD VL"
            primary = f"NYISO:{zone}"; fallbacks = ["NYISO:HUD VL", "NYISO:N.Y.C."]
        elif iso == "ISONE":
            zone = ISONE_ZONE_BY_STATE.get(state) or MA_ZONE_BY_COUNTY.get(county, ".H.INTERNAL_HUB"); zmethod = "state_county"
            primary = f"ISO-NE:{zone}"; fallbacks = ["ISO-NE:.H.INTERNAL_HUB"]
        else:
            proxy = True
            anchor = SE_PROXY.get(ba) or W_PROXY.get(ba) or ("PJM:DOMINION HUB" if iso == "NONISO_SE" else "CAISO:TH_NP15_GEN-APND")
            zone, zmethod = ba, "proxy_ba"
            primary = anchor; fallbacks = ["PJM:WESTERN HUB"]
        rows.append(dict(site_id=r.site_id, cntrl_area=ba, utility_name=name, holding_co=holding, ipm_region=ipm,
                         iso=iso, iso_method=method, zone_code=zone, zone_method=zmethod, series_primary=primary,
                         series_fallbacks="|".join(fallbacks), is_proxy=proxy))
    return pd.DataFrame(rows)


def resolve_series(mapping: pd.DataFrame, available: set[str]) -> pd.DataFrame:
    out = []
    for r in mapping.itertuples(index=False):
        cands = [r.series_primary] + [x for x in str(r.series_fallbacks).split("|") if x]
        chosen = next((c for c in cands if c in available), None)
        rule = r.zone_method if chosen == r.series_primary else ("fallback" if chosen else "unavailable")
        if chosen is None:
            chosen = "PJM:WESTERN HUB" if "PJM:WESTERN HUB" in available else sorted(available)[0]
        out.append(dict(site_id=r.site_id, series_id=chosen, mapping_rule=f"{r.iso}:{rule}",
                        is_proxy=bool(r.is_proxy or chosen != r.series_primary)))
    return pd.DataFrame(out)
