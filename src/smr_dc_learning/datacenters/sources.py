"""Loaders: PNNL objects and groups, and the cross-source observation ledger.

Every source is normalised to the same ledger columns so that matching, cleaning and analysis never
touch source-specific spellings again. Nothing here changes a source value; it only re-labels.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import geo, text

ROOT = Path(__file__).resolve().parents[3]
PNNL_GPKG = (
    ROOT / "data/raw/pnnl_datacenter_atlas/github_74ab37d5/im3_us_data_center_locations.gpkg"
)
INVENTORY_XLSX = ROOT / "data/inputs/datacenters/US_data_center_capacity_inventory_2026-09-04.xlsx"
ATERIO_XLSX = ROOT / "data/inputs/datacenters/aterio/Aterio US Data Centers Dashboard.xlsx"
# Public Cleanview tracker snapshot written by scripts/dc_fetch_cleanview.py (the workbook's Cleanview sheet is superseded).
CLEANVIEW_CSV = ROOT / "data/inputs/datacenters/cleanview/cleanview_2026-09-24.csv"
GAZ_DIR = ROOT / "data/raw/geo/census_gazetteer_2024"
EVIDENCE_CSV = ROOT / "data/inputs/datacenters/evidence/manual_capacity_evidence_2026-09-09.csv"
PRIOR_REGISTRY_CSV = (
    ROOT / "data/inputs/datacenters/prior_release_2026-09-08/independent_facility_registry_v3.csv"
)
STATES_ZIP = ROOT / "data/raw/geo/cb_2023_us_state_5m.zip"
ISO_GEOJSON = ROOT / "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson"


def ledger_input_paths(*, include_prior: bool) -> dict[str, Path]:
    """Exact source files used by the observation ledger, for build provenance."""
    paths = {
        "capacity_inventory": INVENTORY_XLSX,
        "cleanview": CLEANVIEW_CSV,
        "aterio": ATERIO_XLSX,
        "manual_evidence": EVIDENCE_CSV,
    }
    for kind in ("place", "cousubs", "counties"):
        paths[f"gazetteer_{kind}"] = GAZ_DIR / f"2024_Gaz_{kind}_national.txt"
    if include_prior:
        paths["verified_registry_evidence"] = PRIOR_REGISTRY_CSV
    return paths


LEDGER_COLUMNS = [
    "obs_id",
    "source",
    "source_record_id",
    "name",
    "name_norm",
    "operator_raw",
    "operator_canon",
    "operator_class",
    "codes",
    "state",
    "county",
    "city",
    "lat",
    "lon",
    "coord_kind",
    "capacity_mw",
    "capacity_basis",
    "capacity_bound",
    "capacity_it_mw",
    "capacity_total_mw",
    "planned_capacity_mw",
    "status",
    "scope",
    "sqft",
    "sqft_kind",
    "year",
    "url",
    "notes",
    "quality",
    "priority",
    "pnnl_keys",
]
# lower is better
SOURCE_PRIORITY = {
    "manual_web": 0,
    "primary": 1,
    "prior_verified": 2,
    "epoch": 3,
    "computeatlas": 4,
    "cleanview": 5,
    "servercountry": 6,
    "aterio_published": 7,
    "aterio": 8,
}

STATUS_MAP = {
    "operating": "operating",
    "operational": "operating",
    "active": "operating",
    "expansion": "operating",
    "operating_with_expansion": "operating",
    "under construction": "under_construction",
    "under-construction": "under_construction",
    "under_construction": "under_construction",
    "construction": "under_construction",
    "planned": "planned",
    "proposed": "planned",
    "permitted": "planned",
    "announced": "planned",
    "announcement": "planned",
    "rumored": "planned",
    "on hold": "on_hold",
    "on-hold": "on_hold",
    "delayed": "on_hold",
    "canceled": "cancelled",
    "cancelled": "cancelled",
    "not approved/withdrawn": "cancelled",
    "withdrawn": "cancelled",
    "land bank": "land_bank",
}


def map_status(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    return STATUS_MAP.get(str(value).strip().lower(), "unknown")


# --------------------------------------------------------------------------------------------------
# PNNL objects and groups
# --------------------------------------------------------------------------------------------------
def brand_from_name(name) -> str | None:
    """Operator brand carried in a facility name ("Meta Lakeshore Data center" -> Meta)."""
    norm = text.normalize_name(name)
    if not norm:
        return None
    canon = text._match_alias(norm)
    if canon:
        return canon
    first = norm.split()[0]
    for label, spec in text.OPERATOR_ALIASES.items():
        if first in spec["exact"]:
            return label
    return None


def load_pnnl_objects() -> gpd.GeoDataFrame:
    """1,474 unique atlas objects with canonical operator, class, codes and representative point."""
    frames = []
    for layer in ("point", "building", "campus"):
        g = gpd.read_file(PNNL_GPKG, layer=layer)
        g["layer"] = layer
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=frames[0].crs)
    g["_wkb"] = g.geometry.to_wkb()
    # the five duplicates are the same feature listed under two counties: keep one, keep both counties
    counties = g.groupby(["layer", "id", "_wkb"])["county"].agg(
        lambda s: " | ".join(dict.fromkeys(x for x in s if isinstance(x, str)))
    )
    g = g.drop_duplicates(["layer", "id", "_wkb"]).copy()
    g["county"] = [
        counties.loc[(a, b, c)] for a, b, c in zip(g["layer"], g["id"], g["_wkb"], strict=False)
    ]
    g = g.drop(columns="_wkb").reset_index(drop=True)
    g["key"] = g["layer"] + ":" + g["id"].astype(str)
    rep = g.geometry.representative_point()
    g["lat"] = rep.y
    g["lon"] = rep.x
    g["area_kind"] = np.select(
        [g["layer"] == "building", g["layer"] == "campus"],
        ["building_footprint", "campus_land"],
        "none",
    )
    g["operator_canon"] = [
        text.canonical_operator(o) or brand_from_name(n)
        for o, n in zip(g["operator"], g["name"], strict=False)
    ]
    g["operator_class"] = [
        text.operator_class(o, n) for o, n in zip(g["operator_canon"], g["name"], strict=False)
    ]
    g["codes"] = [
        sorted(text.extract_codes(n) | text.extract_codes(r, strict=False))
        for n, r in zip(g["name"], g["ref"], strict=False)
    ]
    g["name_norm"] = g["name"].map(text.normalize_name)
    return g


def build_pnnl_groups(objects: gpd.GeoDataFrame, link_km: float = 0.6) -> gpd.GeoDataFrame:
    """Attach group ids: campus + contained buildings/points; same-operator buildings within
    ``link_km`` (single linkage); everything else a singleton."""
    g = objects.copy()
    b = g[g.layer == "building"]
    c = g[g.layer == "campus"]
    p = g[g.layer == "point"]
    parent = pd.Series(index=g.index, dtype=object)
    if len(c):
        w = gpd.sjoin(
            b[["key", "geometry"]],
            c[["key", "geometry"]].rename(columns={"key": "campus_key"}),
            predicate="within",
            how="inner",
        ).drop_duplicates("key")
        parent.loc[w.index] = w["campus_key"].to_numpy()
    polys = pd.concat([b[["key", "geometry"]], c[["key", "geometry"]]])
    polys = gpd.GeoDataFrame(polys, geometry="geometry", crs=g.crs).rename(
        columns={"key": "poly_key"}
    )
    if len(p):
        pin = gpd.sjoin(
            p[["key", "geometry"]], polys, predicate="within", how="inner"
        ).drop_duplicates("key")
        # a point inside a building that itself sits in a campus belongs to the campus group
        parent_of_key = dict(zip(g["key"], parent, strict=False))
        parent.loc[pin.index] = [
            parent_of_key.get(k) if isinstance(parent_of_key.get(k), str) else k
            for k in pin["poly_key"]
        ]
    g["parent_key"] = parent
    # single-linkage of free-standing buildings with the same operator
    free = g[(g.layer == "building") & g.parent_key.isna()]
    keys = np.array(
        [
            o if isinstance(o, str) else f"__unknown__{k}"
            for o, k in zip(free["operator_canon"], free["key"], strict=False)
        ]
    )
    comp = geo.link_components(free["lat"].to_numpy(), free["lon"].to_numpy(), link_km, keys)
    root = pd.Series(index=g.index, dtype=object)
    is_campus = g.layer == "campus"
    root.loc[is_campus] = g.loc[is_campus, "key"]
    in_campus = (g.layer == "building") & g.parent_key.notna()
    root.loc[in_campus] = g.loc[in_campus, "parent_key"]
    root.loc[free.index] = [f"L{c}" for c in comp]
    root_of_key = dict(zip(g["key"], root, strict=False))
    is_point = g.layer == "point"
    root.loc[is_point] = [
        root_of_key.get(pk, k) if isinstance(pk, str) else k
        for pk, k in zip(g.loc[is_point, "parent_key"], g.loc[is_point, "key"], strict=False)
    ]
    codes = {r: f"G{i:04d}" for i, r in enumerate(pd.unique(root))}
    g["group_id"] = root.map(codes)
    size = g.groupby("group_id")["key"].transform("size")
    g["group_n_objects"] = size
    role = np.where(
        g.layer == "campus",
        "campus",
        np.where(
            g.parent_key.notna(),
            np.where(g.layer == "point", "member_point", "member_building"),
            np.where(size > 1, "linked_building", "standalone"),
        ),
    )
    g["group_role"] = role
    # group name: campus name, else the most common non-null name, else operator
    names = {}
    for gid, sub in g.groupby("group_id"):
        camp = sub[sub.layer == "campus"]["name"].dropna()
        if len(camp):
            names[gid] = camp.iloc[0]
        else:
            nn = sub["name"].dropna()
            names[gid] = (
                nn.mode().iloc[0]
                if len(nn)
                else (
                    sub["operator_canon"].dropna().iloc[0]
                    if sub["operator_canon"].notna().any()
                    else ""
                )
            )
    g["group_name"] = g["group_id"].map(names)
    g["group_footprint_sqft"] = g["group_id"].map(
        g[g.layer == "building"].groupby("group_id")["sqft"].sum()
    )
    g["group_footprint_sqft"] = g["group_footprint_sqft"].fillna(0.0)
    return g


# --------------------------------------------------------------------------------------------------
# gazetteer
# --------------------------------------------------------------------------------------------------
_LSAD_WORDS = re.compile(
    r"\s+(city|town|village|borough|cdp|municipality|comunidad|zona urbana|"
    r"urban county|consolidated government|metropolitan government|metro government|"
    r"unified government|city and borough)$",
    re.IGNORECASE,
)


def _place_keys(name_norm: str) -> list[str]:
    """Alternative lookup keys for one gazetteer name ("boise city" -> boise; "butte silver bow" -> butte)."""
    keys = [name_norm]
    if name_norm.endswith(" city"):
        keys.append(name_norm[:-5])
    if name_norm.startswith("urban "):
        keys.append(name_norm[6:])
    keys.append(
        re.sub(
            r"\s+(balance|metropolitan government|metro government|consolidated government|"
            r"unified government|urban county)$",
            "",
            name_norm,
        )
    )
    if " " in name_norm and re.search(r"(silver bow|davidson|jefferson|fayette)$", keys[-1]):
        keys.append(
            keys[-1].split()[0]
        )  # butte-silver bow -> butte; nashville-davidson -> nashville
    return list(dict.fromkeys(k for k in keys if k))


def load_gazetteer() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Census 2024 places + county subdivisions (townships) -> (state, name) -> centroid; counties."""
    place = pd.read_csv(GAZ_DIR / "2024_Gaz_place_national.txt", sep="\t", dtype=str)
    place.columns = [c.strip() for c in place.columns]
    place["name_norm"] = (
        place["NAME"]
        .str.replace(r"\s*\(balance\)", "", regex=True)
        .str.replace(_LSAD_WORDS, "", regex=True)
        .map(text.normalize_name)
    )
    place["priority"] = 0
    cousub = pd.read_csv(GAZ_DIR / "2024_Gaz_cousubs_national.txt", sep="\t", dtype=str)
    cousub.columns = [c.strip() for c in cousub.columns]
    cousub["name_norm"] = (
        cousub["NAME"]
        .str.replace(
            r"\s+(township|town|borough|city|ccd|village|charter township|"
            r"plantation|gore|grant|location|purchase|reservation|"
            r"district \d+)$",
            "",
            regex=True,
            case=False,
        )
        .map(text.normalize_name)
    )
    cousub["priority"] = 1
    both = pd.concat([place, cousub], ignore_index=True)
    both["lat"] = both["INTPTLAT"].astype(float)
    both["lon"] = both["INTPTLONG"].astype(float)
    both["aland"] = both["ALAND"].astype(float)
    rows = []
    for st, n, la, lo, pr, al in both[
        ["USPS", "name_norm", "lat", "lon", "priority", "aland"]
    ].itertuples(index=False):
        for k in _place_keys(n):
            rows.append((st, k, la, lo, pr, al))
    places = pd.DataFrame(rows, columns=["USPS", "name_norm", "lat", "lon", "priority", "aland"])
    places = places.sort_values(["priority", "aland"], ascending=[True, False]).drop_duplicates(
        ["USPS", "name_norm"]
    )[["USPS", "name_norm", "lat", "lon"]]
    county = pd.read_csv(GAZ_DIR / "2024_Gaz_counties_national.txt", sep="\t", dtype=str)
    county.columns = [c.strip() for c in county.columns]
    county["name_norm"] = county["NAME"].map(text.normalize_name)
    county["name_core"] = county["name_norm"].str.replace(
        r"\s+(county|parish|borough|census area|municipality|city and borough|city)$",
        "",
        regex=True,
    )
    county["lat"] = county["INTPTLAT"].astype(float)
    county["lon"] = county["INTPTLONG"].astype(float)
    return places, county[["USPS", "name_norm", "name_core", "lat", "lon"]]


class Geocoder:
    """City / county centroid lookup from the Census gazetteers (no network)."""

    def __init__(self):
        self.place, self.county = load_gazetteer()
        self._place = {(s, n): (la, lo) for s, n, la, lo in self.place.itertuples(index=False)}
        self._county = {
            (s, n): (la, lo) for s, n, _c, la, lo in self.county.itertuples(index=False)
        }
        self._county_core = {
            (s, c): (la, lo) for s, _n, c, la, lo in self.county.itertuples(index=False)
        }

    def city(self, state, city) -> tuple[float, float] | None:
        st = text.state_to_abbr(state)
        if not st or city is None or (isinstance(city, float) and np.isnan(city)):
            return None
        raw = str(city)
        if re.search(r"\b(county|parish)\b", raw, re.I) and not re.search(r"\bcity\b", raw, re.I):
            hit = self.county_centroid(st, re.sub(r"\(.*?\)", "", raw).split("/")[0].split(",")[0])
            if hit is not None:
                return hit
        pieces = [raw, re.sub(r"\(.*?\)", "", raw)]
        for sep in (" / ", "/", " and ", " & ", ",", " - ", ";"):
            pieces += [p for p in raw.split(sep)]
        pieces.append(
            re.sub(
                r"\b(area|township|twp|metro|region|greater|near|downtown|north|south|east|west)\b",
                "",
                re.sub(r"\(.*?\)", "", raw),
                flags=re.I,
            )
        )
        for cand in pieces:
            n = text.normalize_name(cand)
            for key in (n, re.sub(r"\s+(city|township|twp|town|village|borough)$", "", n)):
                if key and (st, key) in self._place:
                    return self._place[(st, key)]
        # last resort: the city string is a county name without the word "County" (Stafford, VA)
        return self.county_centroid(st, re.sub(r"\(.*?\)", "", raw).split("/")[0].split(",")[0])

    def county_centroid(self, state, county) -> tuple[float, float] | None:
        st = text.state_to_abbr(state)
        if not st or county is None or (isinstance(county, float) and np.isnan(county)):
            return None
        n = text.normalize_name(str(county).split("|")[0])
        if (st, n) in self._county:
            return self._county[(st, n)]
        core = re.sub(r"\s+(county|parish|borough)$", "", n)
        return self._county_core.get((st, core))


# --------------------------------------------------------------------------------------------------
# source loaders -> ledger rows
# --------------------------------------------------------------------------------------------------
def _sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(INVENTORY_XLSX, sheet_name=name, header=3)


def _basis_from_text(value) -> str:
    s = text.normalize_name(value)
    if not s:
        return "unspecified"
    if re.search(r"\b(unspecified|not (explicitly|expressly) (stated|defined))\b", s):   # the source says the basis is not given
        return "unspecified"
    if (
        "it" in s.split()
        or "it load" in s
        or "critical it" in s
        or "it capacity" in s
        or "gpu" in s
        or "compute" in s
    ):
        return "critical_it"
    if "critical" in s or "ups" in s.split():
        return "critical_power"
    if any(
        k in s
        for k in (
            "utility",
            "grid",
            "substation",
            "delivered",
            "aggregate",
            "facility",
            "site power",
            "total power",
            "whole",
        )
    ):
        return "facility_total"
    return "unspecified"


_SCOPE_BUILDING = re.compile(
    r"\b(building|bldg|hall|dc\s?\d|phase\s?[ivx\d]+|data\s?center\s?\d+)\b", re.I
)
_SCOPE_CAMPUS = re.compile(
    r"\b(campus|park|corridor|megasite|mega site|project|cluster|complex|portfolio|region)\b", re.I
)


def infer_scope(name, source: str, capacity_mw=None, note: str | None = None) -> str:
    """building | campus | site — how much of a physical site a record describes."""
    s = str(name) if name is not None else ""
    if source in ("primary", "epoch"):
        return (
            "building"
            if re.search(r"\b(building|bldg|dc\s?\d)\b", s, re.I)
            and not re.search(r"campus", s, re.I)
            else "campus"
        )
    if re.search(r"\bcampus\b", s, re.I) or re.search(
        r"[A-Z]{2,4}\d{1,3}\s*[-–]\s*[A-Z]{2,4}\d{1,3}", s
    ):
        return "campus"  # "Equinix Harbor Campus (DC1–DC15)" describes the whole site
    if _SCOPE_BUILDING.search(s) or text.extract_codes(s):
        return "building"
    if _SCOPE_CAMPUS.search(s):
        return "campus"
    if (
        capacity_mw is not None
        and not (isinstance(capacity_mw, float) and np.isnan(capacity_mw))
        and float(capacity_mw) >= 200
    ):
        return "campus"
    return "site"


def _row(**kw) -> dict:
    d = {c: None for c in LEDGER_COLUMNS}
    d.update(kw)
    return d


def _finish(rows: list[dict], source: str, geocoder: Geocoder | None) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    df["source"] = source
    df["name_norm"] = df["name"].map(text.normalize_name)
    df["operator_canon"] = df["operator_raw"].map(text.canonical_operator)
    fill = df["operator_canon"].isna()
    df.loc[fill, "operator_canon"] = df.loc[fill, "name"].map(brand_from_name)
    df["operator_class"] = [
        text.operator_class(o, n) for o, n in zip(df["operator_canon"], df["name"], strict=False)
    ]
    df["codes"] = df["name"].map(lambda n: "|".join(sorted(text.extract_codes(n))))
    df["state"] = df["state"].map(text.state_to_abbr)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    located = df["lat"].notna() & df["lon"].notna()
    declared = df["coord_kind"].isin(["source", "city_centroid", "county_centroid", "approximate"])
    df["coord_kind"] = df["coord_kind"].where(located & declared, np.where(located, "source", "none"))
    if geocoder is not None:
        miss = df["coord_kind"] == "none"
        for i in df.index[miss]:
            hit = geocoder.city(df.at[i, "state"], df.at[i, "city"])
            kind = "city_centroid"
            if hit is None:
                hit = geocoder.county_centroid(df.at[i, "state"], df.at[i, "county"])
                kind = "county_centroid"
            if hit is not None:
                df.at[i, "lat"], df.at[i, "lon"], df.at[i, "coord_kind"] = hit[0], hit[1], kind
    for c in ("capacity_mw", "capacity_it_mw", "capacity_total_mw", "planned_capacity_mw", "sqft"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["priority"] = df["source"].map(SOURCE_PRIORITY)
    df["obs_id"] = [f"{source}:{rid}" for rid in df["source_record_id"].astype(str)]
    return _state_from_point(df)


#: A source point this far outside its labelled state means the label, not the point, is wrong
#: (tracker buildings labelled with one state but located hundreds of kilometres away in another).
STATE_LABEL_TOLERANCE_KM = 25.0


def _state_from_point(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the state (and county) of source-located records whose point lies more than
    ``STATE_LABEL_TOLERANCE_KM`` outside the labelled state; points near a border keep their label."""
    located = df["coord_kind"].eq("source") & df["state"].notna()
    if not located.any():
        return df
    states = _states_5070()
    pts = gpd.GeoSeries(gpd.points_from_xy(df.loc[located, "lon"], df.loc[located, "lat"]), index=df.index[located], crs=4326).to_crs(5070)
    inside = gpd.sjoin(gpd.GeoDataFrame(geometry=pts), states, predicate="within", how="inner")
    inside = inside[~inside.index.duplicated()]["STUSPS"]
    for i, point_state in inside.items():
        label = df.at[i, "state"]
        if point_state == label or label not in states.index:
            continue
        km = float(pts[i].distance(states.at[label, "geometry"])) / 1000.0
        if km > STATE_LABEL_TOLERANCE_KM:
            note = f"state label {label} replaced by {point_state} (point {km:.0f} km outside {label})"
            df.at[i, "notes"] = f"{note}; {df.at[i, 'notes']}" if isinstance(df.at[i, "notes"], str) else note
            df.at[i, "state"], df.at[i, "county"] = point_state, None
    return df


_STATES_5070: gpd.GeoDataFrame | None = None


def _states_5070() -> gpd.GeoDataFrame:
    global _STATES_5070
    if _STATES_5070 is None:
        states = load_states()[["STUSPS", "geometry"]].to_crs(5070)
        _STATES_5070 = states.set_axis(states["STUSPS"].to_numpy())
    return _STATES_5070


def load_primary(geocoder=None) -> pd.DataFrame:
    df = _sheet("一手容量")
    rows = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        vals = list(r)
        rec, name, op, st, city = vals[0], vals[1], vals[2], vals[3], vals[4]
        mw, bound, basis_txt, it_mw = vals[5], vals[6], vals[7], vals[8]
        scope_txt, status_txt, date = vals[12], vals[13], vals[15]
        url, note = vals[16], vals[19]
        basis = _basis_from_text(basis_txt)
        if pd.notna(it_mw):
            basis = "critical_it" if basis == "unspecified" else basis
        stat = (
            "operating"
            if re.search(r"operat", str(status_txt), re.I)
            and not re.search(r"projected|planned|under construction|future", str(status_txt), re.I)
            else "under_construction"
            if re.search(r"under construction|construction", str(status_txt), re.I)
            else "planned"
            if re.search(
                r"planned|projected|proposed|announced|future|target", str(status_txt), re.I
            )
            else "unknown"
        )
        rows.append(
            _row(
                source_record_id=rec,
                name=name,
                operator_raw=op,
                state=st,
                city=city,
                capacity_mw=mw,
                capacity_basis=basis,
                capacity_bound=bound,
                capacity_it_mw=it_mw,
                status=stat,
                scope=infer_scope(name, "primary"),
                year=str(date)[:10] if pd.notna(date) else None,
                url=url,
                notes=f"{basis_txt}; {scope_txt}; {status_txt}; {note}",
                quality="primary_disclosure",
            )
        )
        _ = d
    return _finish(rows, "primary", geocoder)


_ADDR_STATE = re.compile(r",?\s*([A-Za-z .]+?),?\s+([A-Z]{2})\s*(\d{5})?(?:,?\s*USA)?\s*$")


def _parse_address(addr: str) -> tuple[str | None, str | None]:
    if not isinstance(addr, str):
        return None, None
    m = _ADDR_STATE.search(addr.replace(", USA", ""))
    if m and text.state_to_abbr(m.group(2)):
        city = m.group(1).strip()
        return city, m.group(2)
    for full, ab in text.STATE_ABBR.items():
        if re.search(rf"\b{full}\b", addr, re.I):
            return None, ab
    return None, None


# Epoch rows whose address field is empty or not parseable: place from the project's public reporting
# (state + city/county only; the gazetteer centroid stands in for the site coordinate).
EPOCH_PLACE_OVERRIDES = {
    "Google Mesa": ("AZ", "Mesa"),
    "Google Kansas City East": ("MO", "Kansas City"),
    "AWS New Albany": ("OH", "New Albany"),
    "Google Storey County": ("NV", "Storey County"),
    "Stream Phoenix": ("AZ", "Goodyear"),
    "CoreWeave Dalton 1 & 2": ("GA", "Dalton"),
    "Anthropic Barber Lake": ("TX", "Mitchell County"),
    "OpenAI Stargate Michigan": ("MI", "Washtenaw County"),
    "OpenAI Stargate Milam": ("TX", "Milam County"),
    "OpenAI Stargate New Mexico": ("NM", "Dona Ana County"),
    "OpenAI Stargate Shackelford": ("TX", "Shackelford County"),
    "OpenAI Stargate Wisconsin": ("WI", "Port Washington"),
    "Amazon Madison Mega Site": ("MS", "Canton"),
    "Amazon Ridgeland": ("MS", "Ridgeland"),
    "Google Papillion": ("NE", "Papillion"),
    "Microsoft-Nebius New Jersey": ("NJ", "Vineland"),
    "Google Cedar Rapids": ("IA", "Cedar Rapids"),
    "Meta Hyperion": ("LA", "Richland Parish"),
    "Google Bristow": ("VA", "Prince William County"),
    "Meta Huntsville": ("AL", "Huntsville"),
    "Coreweave Helios": ("TX", "Dickens County"),
    "Google Pryor (North)": ("OK", "Pryor Creek"),
    "Meta Cheyenne": ("WY", "Cheyenne"),
    "Meta Montgomery": ("AL", "Montgomery"),
}


def load_epoch(geocoder=None) -> pd.DataFrame:
    df = _sheet("Epoch美国")
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        vals = list(r)
        name, op, addr = vals[0], vals[1], vals[2]
        hist_it, hist_tot, final_date, final_it, final_tot = (
            vals[4],
            vals[5],
            vals[6],
            vals[7],
            vals[8],
        )
        city, st = _parse_address(addr)
        if name in EPOCH_PLACE_OVERRIDES:
            st, city = EPOCH_PLACE_OVERRIDES[name]
        cur_tot = float(hist_tot) if pd.notna(hist_tot) else np.nan
        operating = cur_tot > 0
        rows.append(
            _row(
                source_record_id=f"EP-{i + 1:03d}",
                name=name,
                operator_raw=op,
                state=st,
                city=city,
                capacity_mw=cur_tot if operating else float(final_tot),
                capacity_basis="facility_total",
                capacity_bound="=",
                capacity_it_mw=float(hist_it) if operating else float(final_it),
                capacity_total_mw=cur_tot if operating else float(final_tot),
                planned_capacity_mw=float(final_tot),
                status="operating" if operating else "under_construction",
                scope="campus",
                year=str(final_date)[:10],
                url=vals[11],
                notes=f"address={addr}; current_it={hist_it}; final_it={final_it}; final_total={final_tot}",
                quality="research_estimate",
            )
        )
    return _finish(rows, "epoch", geocoder)


# Words that do not identify a developer ("Energy Capital Partners" is identified by "capital", not "energy").
_DEVELOPER_GENERIC = {"infrastructure", "digital", "technologies", "technology", "energy", "holdings", "group", "partners",
                      "capital", "development", "properties", "ventures", "investors", "company", "the"}


def developer_operator(developer, name) -> str | None:
    """Operator label of a tracker developer: a known operator, or a developer with a distinctive word in the facility
    name ("Northwind Volts" for "Northwind Volts Mesa Data Center", "Grey Fox DCX Properties" for "DCX Plains Data
    Center"). Other developers (land companies, project vehicles such as "Orion DC SPE" for "Project Larkspur") are
    not operators and would conflict with the operator other sources give the same facility."""
    known = text.known_operator(developer)
    if known or not isinstance(developer, str):
        return known
    core = {t for t in text.normalize_name(developer).split() if t not in text.GENERIC_WORDS and t not in _DEVELOPER_GENERIC}
    return developer if core & set(text.normalize_name(name).split()) else None


def load_cleanview(geocoder=None) -> pd.DataFrame:
    """Records of the Cleanview snapshot that the tracker still lists (sitemap or map).

    Capacity is the map marker or state-page value, i.e. total facility power. The developer shown on the record page
    is the operator when ``developer_operator`` accepts it, joined with the brand in the record name ("AWS STACK
    Ridge 3" -> STACK Infrastructure / Amazon Web Services); every developer is kept in the notes. Records that left
    the tracker stay in the snapshot file but are not loaded.
    """
    df = pd.read_csv(CLEANVIEW_CSV)
    df = df[df["in_sitemap"] | df["on_map"]]
    rows = []
    for r in df.itertuples(index=False):
        if pd.notna(r.operating_year):
            year = f"Year Operational: {int(r.operating_year)}"
        elif pd.notna(r.expected_year):
            year = f"Expected Year: {int(r.expected_year)}"
        else:
            year = None
        mw = float(r.capacity_mw) if pd.notna(r.capacity_mw) else np.nan
        labels = (text.canonical_operator(developer_operator(r.developer, r.name)), brand_from_name(r.name))
        parts = [p for label in labels if label for p in label.split(" / ")]
        cap_note = f"capacity from {r.capacity_source}" if pd.notna(mw) else "capacity not public"
        rows.append(
            _row(
                source_record_id=r.record_id,
                name=r.name,
                operator_raw=" / ".join(dict.fromkeys(parts)) or None,
                state=r.state,
                county=r.county if isinstance(r.county, str) else None,
                capacity_mw=mw,
                capacity_basis="facility_total" if pd.notna(mw) else None,
                capacity_bound="=",
                status=map_status(r.status),
                scope=infer_scope(r.name, "cleanview", mw),
                lat=r.lat,
                lon=r.lon,
                year=year,
                url=r.url,
                notes=f"cleanview snapshot; {cap_note}; developer {r.developer}" if isinstance(r.developer, str) else f"cleanview snapshot; {cap_note}",
                quality="tracker",
            )
        )
    return _finish(rows, "cleanview", geocoder)


def load_computeatlas(geocoder=None) -> pd.DataFrame:
    df = _sheet("ComputeAtlas")
    rows = []
    for r in df.itertuples(index=False):
        vals = list(r)
        rec, name, st, city, op, status, op_mw, plan_mw, upd, lat, lon, url, chk, desc = vals[:14]
        stat = map_status(status)
        cap = op_mw if pd.notna(op_mw) else (plan_mw if stat != "operating" else np.nan)
        # Read the full declaration before notes are shortened; approximate power is not a coordinate statement.
        coordinate_note = f"{chk} {desc}"
        declarations = re.findall(r"\b(?:coordinates?|location)\b([^.!?;\n]{0,160})", coordinate_note, re.IGNORECASE)
        approximate = any(
            (claim := re.search(r"\b(?:approximate|approximation|centroid)\b", declaration, re.IGNORECASE))
            and not re.search(r"\b(?:not|exact|precise|near|from)\b", declaration[:claim.start()], re.IGNORECASE)
            for declaration in declarations
        )
        rows.append(
            _row(
                source_record_id=rec,
                name=name,
                operator_raw=op,
                state=st,
                city=city,
                capacity_mw=cap,
                capacity_basis="unspecified",
                capacity_bound="=",
                planned_capacity_mw=plan_mw,
                status=stat,
                scope=infer_scope(name, "computeatlas", cap),
                lat=lat,
                lon=lon,
                coord_kind="approximate" if approximate else None,
                # Column 9 of the sheet is the record's update date, not an expected service date; the
                # ledger keeps no year for ComputeAtlas so that downstream service years fall back to the
                # status lag instead of reading a 2026 edit date as a 2026 commissioning.
                year=None,
                url=url,
                notes=f"updated={str(upd)[:10]}; operational_mw={op_mw}; planned_mw={plan_mw}; {chk} | {str(desc)[:300]}",
                quality="tracker",
            )
        )
    return _finish(rows, "computeatlas", geocoder)


def load_servercountry(geocoder=None) -> pd.DataFrame:
    df = _sheet("ServerCountry")
    rows = []
    for r in df.itertuples(index=False):
        vals = list(r)
        rec, name, st, city, op, status, pw, it, exp, act, _upd, url_db, url_ev, chk, desc = vals[
            :15
        ]
        basis = (
            "facility_total" if pd.notna(pw) else ("critical_it" if pd.notna(it) else "unspecified")
        )
        cap = pw if pd.notna(pw) else it
        rows.append(
            _row(
                source_record_id=rec,
                name=name,
                operator_raw=op,
                state=st,
                city=city,
                capacity_mw=cap,
                capacity_basis=basis,
                capacity_bound="=",
                capacity_it_mw=it,
                capacity_total_mw=pw,
                status=map_status(status),
                scope=infer_scope(name, "servercountry", cap),
                year=str(act)[:7] if pd.notna(act) else (str(exp)[:7] if pd.notna(exp) else None),
                url=url_ev if isinstance(url_ev, str) else url_db,
                notes=f"{chk} | expected={exp}; actual={act} | {str(desc)[:300]}",
                quality="tracker",
            )
        )
    return _finish(rows, "servercountry", geocoder)


def load_aterio(geocoder=None) -> pd.DataFrame:
    main = pd.read_excel(ATERIO_XLSX, sheet_name="US Data Centers Dataset").dropna(
        axis=1, how="all"
    )
    samp = pd.read_excel(ATERIO_XLSX, sheet_name="Data Sample")
    samp = samp.set_index("ATERIO_DATA_CENTER_UID")
    rows = []
    for r in main.itertuples(index=False):
        uid = r.ATERIO_DATACENTER_UNIQUE_ID
        s = samp.loc[uid] if uid in samp.index else None
        lat = lon = None
        city = county = None
        basis, quality, cap = "unspecified", "aterio_mixed", r.TOT_POWER_MW
        campus = None
        if s is not None:
            lat, lon = s.get("LOCATION_LATITUDE"), s.get("LOCATION_LONGITUDE")
            city, county, campus = (
                s.get("CITY_NAME"),
                s.get("COUNTY_NAME"),
                s.get("DATA_CENTER_CAMPUS_NAME"),
            )
            pub = s.get("PROV_PUB_TOT_POWER_CAPACITY_MW")
            if pd.notna(pub) and float(pub) > 0:
                cap, basis, quality = float(pub), "facility_total", "aterio_published"
            elif pd.notna(s.get("ATERIO_EST_TOT_POWER_CAPACITY_MW")):
                quality = "aterio_estimate"
        sqft = (
            r.TOT_DATACENTER_SPACE_SQFT
            if pd.notna(r.TOT_DATACENTER_SPACE_SQFT)
            else r.TOT_FACILITY_SPACE_SQFT
        )
        rows.append(
            _row(
                source_record_id=uid,
                name=r.DATA_CENTER_BUILDING_NAME,
                operator_raw=r.PROVIDER_NAME,
                state=r.STATE_CODE,
                city=city,
                county=county,
                lat=lat,
                lon=lon,
                capacity_mw=cap,
                capacity_basis=basis,
                capacity_bound="=",
                status=map_status(r.DATACENTER_STAGE),
                scope=infer_scope(r.DATA_CENTER_BUILDING_NAME, "aterio", cap),
                sqft=sqft,
                sqft_kind="aterio_dc_space_multi_floor",
                year=str(r.RECORD_UPDATED_DATE)[:10],
                url=None,
                notes=f"campus={campus}; facility_sqft={r.TOT_FACILITY_SPACE_SQFT}; dc_sqft={r.TOT_DATACENTER_SPACE_SQFT}",
                quality=quality,
            )
        )
    df = _finish(rows, "aterio", geocoder)
    df.loc[df["quality"] == "aterio_published", "priority"] = SOURCE_PRIORITY["aterio_published"]
    return df


def load_manual_evidence(geocoder=None) -> pd.DataFrame:
    if not EVIDENCE_CSV.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(EVIDENCE_CSV, dtype=str)
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            _row(
                source_record_id=r.evidence_id,
                name=r.facility_name,
                operator_raw=r.operator,
                state=r.state,
                city=getattr(r, "city", None),
                lat=getattr(r, "lat", None),
                lon=getattr(r, "lon", None),
                capacity_mw=r.capacity_mw,
                capacity_basis=r.capacity_basis,
                capacity_bound=r.bound or "=",
                status=r.status,
                scope=r.scope,
                year=r.source_date,
                url=r.source_url,
                notes=r.notes,
                quality="web_verified",
                pnnl_keys=r.pnnl_keys,
            )
        )
    return _finish(rows, "manual_web", geocoder)


def load_prior_verified(geocoder=None) -> pd.DataFrame:
    """The 74 strict-verified rows of the 2026-09-08 registry, as inherited evidence with PNNL keys."""
    if not PRIOR_REGISTRY_CSV.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(PRIOR_REGISTRY_CSV, low_memory=False)
    df = df[df["strict_verified"].astype(str).str.lower() == "true"]
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            _row(
                source_record_id=r.entity_id,
                name=r.facility_name,
                operator_raw=r.operator,
                state=r.state,
                city=r.city,
                lat=r.lat,
                lon=r.lon,
                capacity_mw=r.capacity_mw,
                capacity_basis=_basis_from_text(r.capacity_basis),
                capacity_bound=r.capacity_bound,
                status=map_status(str(r.capacity_status).split("_")[0])
                if isinstance(r.capacity_status, str)
                else "unknown",
                scope=str(r.facility_grain) if isinstance(r.facility_grain, str) else "site",
                year=str(r.capacity_evidence_date)[:10]
                if pd.notna(r.capacity_evidence_date)
                else None,
                url=r.capacity_source_url,
                notes=f"prior_registry basis={r.capacity_basis}; {r.scope_notes}",
                quality="prior_registry_verified",
                pnnl_keys=str(r.pnnl_feature_keys).replace(" | ", "|")
                if pd.notna(r.pnnl_feature_keys)
                else None,
            )
        )
    out = _finish(rows, "prior_verified", geocoder)
    out["scope"] = out["scope"].replace(
        {
            "facility_unverified": "site",
            "cluster": "campus",
            "tenant": "building",
            "point": "site",
            "phase_partial": "building",
            "phase_or_subfacility": "building",
            "multi_facility_group_scope_review": "campus",
        }
    )
    return out


def load_ledger(include_prior: bool = True) -> pd.DataFrame:
    gc = Geocoder()
    parts = [
        load_manual_evidence(gc),
        load_primary(gc),
        load_epoch(gc),
        load_computeatlas(gc),
        load_cleanview(gc),
        load_servercountry(gc),
        load_aterio(gc),
    ]
    if include_prior:
        parts.append(load_prior_verified(gc))
    ledger = pd.concat([p for p in parts if len(p)], ignore_index=True)
    ledger["obs_index"] = np.arange(len(ledger))
    return ledger


def load_states() -> gpd.GeoDataFrame:
    return gpd.read_file(f"zip://{STATES_ZIP}")


def load_iso() -> gpd.GeoDataFrame:
    from smr_dc_learning.data.atlas import REGION_BY_NAME

    iso = gpd.read_file(ISO_GEOJSON)[["NAME", "geometry"]]
    iso["iso"] = iso["NAME"].map(REGION_BY_NAME)
    return iso
