#!/usr/bin/env python3
"""Snapshot the public Cleanview data-center tracker into a dated CSV.

Reads the public pages only: the sitemap (current record list), the US map (markers with capacity and
coordinates), the state pages (largest operating / planned lists with capacity) and every record page
(status, county, developer, expected or operating year, acreage, coordinates, related records). Record
pages of ids in the previous snapshot that left the sitemap are fetched too (by the slug of their old name), so
removals can be reviewed. A record page renders its body only under the record's own slug; any other slug returns the
page shell with the title. Capacity is public only on the map and the state lists; record pages show it on paid plans only.

Writes data/inputs/datacenters/cleanview/cleanview_<date>.csv and cleanview_<date>_manifest.json; raw pages
are cached under data/raw/cleanview/<date>/ (gitignored) and reused on reruns.

    .venv/bin/python scripts/dc_fetch_cleanview.py [--date 2026-09-24] [--workers 3] [--delay 0.4]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smr_dc_learning.datacenters import sources, text

BASE = "https://cleanview.co"
HEADERS = {"User-Agent": "Mozilla/5.0 (research; SMR-DC-Learning data-center snapshot)"}
WORKBOOK = ROOT / "data/inputs/datacenters/US_data_center_capacity_inventory_2026-09-04.xlsx"
OUT_DIR = ROOT / "data/inputs/datacenters/cleanview"
CARD = re.compile(r'\["\$","div","(?P<label>[^"]+)",\{"className":"rounded-lg border[^"]*","children":\[\["\$","p",null,'
                  r'\{"className":"[^"]*","children":"(?P=label)"\}\],\["\$","p",null,\{"className":"[^"]*","children":"(?P<value>[^"]*)"\}\]')
DESCRIPTION = re.compile(r'"className":"text-base leading-relaxed text-muted-foreground","children":"(?P<d>[^"]*)"')
POINT = re.compile(r'\{"latitude":(?P<lat>-?[\d.]+),"longitude":(?P<lon>-?[\d.]+),"name":')
RELATED = re.compile(r'\["\$","\$L\w+","(?P<id>\d+)",\{"href":"/data-centers/[a-z-]+/(?P=id)/')
RECORD_URL = re.compile(r"https://(?:www\.)?cleanview\.co/data-centers/(?P<state>[a-z-]+)/(?P<id>\d+)/[^<\s]*")
STATE_SLUGS = {**{abbr: name.replace(" ", "-") for name, abbr in text.STATE_ABBR.items() if len(name) > 2}, "DC": "washington-dc"}


def _decode(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value


def slugify(name: str) -> str:
    """Cleanview's URL slug of a record name: ASCII lower case, punctuation dropped, each whitespace run -> "-"."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", "-", re.sub(r"[^a-z0-9\s-]", "", s))


def fetch(session: requests.Session, url: str, cache: Path, *, delay: float, retries: int = 4, valid=None) -> str:
    """Page text from the cache or the site (gzip cache; polite delay; retry with backoff).

    With ``valid`` a cached page that fails the check is fetched again (a record page cached under a wrong slug)."""
    if cache.exists():
        page = gzip.decompress(cache.read_bytes()).decode("utf-8", errors="replace")
        if valid is None or valid(page):
            return page
    for attempt in range(retries):
        time.sleep(delay)
        try:
            r = session.get(url, headers=HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(gzip.compress(r.content))
            return r.text
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        break
    return ""


def parse_record(page: str) -> dict:
    """Fields of one record page (empty dict for a page that renders no record)."""
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    flight = page.replace('\\"', '"')
    cards = {m["label"]: _decode(m["value"]) for m in CARD.finditer(flight)}
    if "Status" not in cards:
        return {}
    name = html.unescape(title.group(1)).rsplit(" — ", 1)[0].strip() if title else None
    desc = DESCRIPTION.search(flight)
    description = _decode(desc["d"]) if desc else ""
    point = POINT.search(flight)
    acres = re.search(r"sit on ([\d,]+(?:\.\d+)?) acres", description)
    expected = re.search(r"expected to become operational in (\d{4})", description)
    operating = re.search(r"became operational in (\d{4})", description)
    expected_card, operating_card = cards.get("Expected Year", ""), cards.get("Year Operational", "")
    return dict(
        name=name, status=cards.get("Status"), state_name=cards.get("State"), county=cards.get("County"),
        developer=cards.get("Developer"),
        expected_year=int(expected.group(1)) if expected else (int(expected_card) if expected_card.isdigit() else None),
        operating_year=int(operating.group(1)) if operating else (int(operating_card) if operating_card.isdigit() else None),
        acres=float(acres.group(1).replace(",", "")) if acres else None,
        lat=float(point["lat"]) if point else None, lon=float(point["lon"]) if point else None,
        related_ids="|".join(sorted({m["id"] for m in RELATED.finditer(flight)}, key=int)),
        description=description,
    )


def parse_markers(page: str) -> pd.DataFrame:
    flight = page.replace('\\"', '"')
    i = flight.find('{"markers":[')
    if i < 0:
        raise ValueError("map page carries no marker list")
    markers, _ = json.JSONDecoder().raw_decode(flight[i + len('{"markers":'):])
    return pd.DataFrame(markers)


def parse_state_lists(page: str) -> list[dict]:
    """(id, capacity MW) of each entry in the "Largest operating / planned" lists of a state or US page."""
    out = []
    for sec in re.finditer(r'<section id="(largest-[a-z-]+)".*?</section>', page, re.S):
        for a in re.finditer(r'href="/data-centers/[a-z-]+/(\d+)/[^"]*">(.*?)</a>', sec.group(0), re.S):
            mw = re.search(r'>([\d,]+(?:\.\d+)?) MW<', a.group(2))
            if mw:
                out.append(dict(cleanview_id=int(a.group(1)), capacity_mw=float(mw.group(1).replace(",", "")), list=sec.group(1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--delay", type=float, default=0.5, help="seconds each worker waits before a request")
    a = ap.parse_args()
    raw = ROOT / "data/raw/cleanview" / a.date
    session = requests.Session()

    sitemap = fetch(session, f"{BASE}/sitemap.xml", raw / "sitemap.xml.gz", delay=a.delay)
    current = {int(m["id"]): m.group(0) for m in RECORD_URL.finditer(sitemap)}
    markers = parse_markers(fetch(session, f"{BASE}/data-centers/us", raw / "map_us.html.gz", delay=a.delay))
    states = sorted(set(re.findall(r"<loc>https://(?:www\.)?cleanview\.co/data-centers/([a-z-]+)</loc>", sitemap)) | {"us"})
    state_caps = []
    for s in states:
        cache = raw / ("map_us.html.gz" if s == "us" else f"states/{s}.html.gz")
        state_caps += parse_state_lists(fetch(session, f"{BASE}/data-centers/{s}", cache, delay=a.delay))
    previous = pd.read_excel(WORKBOOK, sheet_name="Cleanview", header=3)
    previous = previous[previous["记录ID"].astype(str).str.fullmatch(r"CV-\d+")]
    previous_ids = {int(x[3:]) for x in previous["记录ID"]}
    # A record that left the sitemap is looked up under the slug of its old name (or its map name).
    old_names = {**{int(r["记录ID"][3:]): (r["项目 / 园区"], r["州或州名"] if isinstance(r["州或州名"], str) else str(r["地点"]).rsplit(",", 1)[-1])
                    for _, r in previous.iterrows()},
                 **{int(m.id): (m.name, str(m.detail).rsplit(",", 1)[-1]) for m in markers.itertuples(index=False)}}

    def record_url(rid: int) -> str:
        if rid in current:
            return current[rid]
        name, state = old_names.get(rid, ("record", "us"))
        abbr = text.state_to_abbr(str(state).strip())
        return f"{BASE}/data-centers/{STATE_SLUGS.get(abbr, 'us')}/{rid}/{slugify(name)}"

    ids = sorted(set(current) | set(markers["id"].astype(int)) | previous_ids)
    print(f"sitemap {len(current)} records, map {len(markers)} markers, previous snapshot {len(previous_ids)}, fetching {len(ids)} record pages")

    def one(rid: int) -> dict:
        page = fetch(session, record_url(rid), raw / f"records/{rid}.html.gz", delay=a.delay, valid=lambda p: bool(parse_record(p)))
        return dict(cleanview_id=rid, url=record_url(rid), **parse_record(page))

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, rid): rid for rid in ids}
        for n, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if n % 250 == 0:
                print(f"  {n}/{len(ids)} pages", flush=True)
    rec = pd.DataFrame(rows).sort_values("cleanview_id")
    mk = markers.rename(columns={"id": "cleanview_id", "name": "map_name", "latitude": "map_lat", "longitude": "map_lon",
                                 "status": "map_status", "capacityMw": "map_capacity_mw", "detail": "map_detail"})
    rec = rec.merge(mk, on="cleanview_id", how="left")
    sc = pd.DataFrame(state_caps, columns=["cleanview_id", "capacity_mw", "list"]).drop_duplicates("cleanview_id")
    rec = rec.merge(sc.rename(columns={"capacity_mw": "state_list_capacity_mw"})[["cleanview_id", "state_list_capacity_mw"]],
                    on="cleanview_id", how="left")
    rec["capacity_mw"] = rec["map_capacity_mw"].where(rec["map_capacity_mw"].fillna(0) > 0, rec["state_list_capacity_mw"])
    rec["capacity_source"] = (rec["map_capacity_mw"].fillna(0) > 0).map({True: "map", False: None})
    rec.loc[rec["capacity_source"].isna() & rec["state_list_capacity_mw"].notna(), "capacity_source"] = "state_list"
    rec["page_renders"] = rec["status"].notna()
    rec["lat"] = rec["map_lat"].combine_first(rec["lat"])
    rec["lon"] = rec["map_lon"].combine_first(rec["lon"])
    # A marker whose record page does not render keeps the marker's name and status.
    rec["name"] = rec["name"].combine_first(rec["map_name"])
    rec["status"] = rec["status"].combine_first(rec["map_status"])
    rec["state"] = [text.state_to_abbr(s) if isinstance(s, str) else text.state_to_abbr(str(old_names.get(i, ("", ""))[1]).strip())
                    for s, i in zip(rec["state_name"], rec["cleanview_id"], strict=True)]
    # Records without a state name get the state that contains their point.
    lost = rec["state"].isna() & rec["lat"].notna()
    if lost.any():
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(rec.loc[lost, "lon"], rec.loc[lost, "lat"]), index=rec.index[lost], crs=4326)
        hit = gpd.sjoin(pts, sources.load_states()[["STUSPS", "geometry"]].to_crs(4326), predicate="within", how="left")
        rec.loc[lost, "state"] = hit.loc[~hit.index.duplicated(), "STUSPS"]
    rec["in_sitemap"] = rec["cleanview_id"].isin(current)
    rec["on_map"] = rec["cleanview_id"].isin(markers["id"])
    rec["in_previous_snapshot"] = rec["cleanview_id"].isin(previous_ids)
    rec["record_id"] = "CV-" + rec["cleanview_id"].astype(str)
    cols = ["record_id", "cleanview_id", "name", "state", "county", "status", "map_status", "developer", "expected_year",
            "operating_year", "acres", "lat", "lon", "capacity_mw", "capacity_source", "in_sitemap", "on_map", "page_renders",
            "in_previous_snapshot", "related_ids", "url", "description"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"cleanview_{a.date}.csv"
    rec[cols].to_csv(out, index=False)
    manifest = dict(source="Cleanview public data-center tracker pages", base_url=BASE, retrieved=a.date,
                    sitemap_records=len(current), map_markers=len(markers), previous_snapshot_records=len(previous_ids),
                    record_pages=len(rec), pages_rendering_a_record=int(rec["page_renders"].sum()),
                    with_capacity=int(rec["capacity_mw"].notna().sum()), output=str(out.relative_to(ROOT)),
                    sha256=hashlib.sha256(out.read_bytes()).hexdigest(), raw_cache=str(raw.relative_to(ROOT)),
                    notes="capacity = map marker capacityMw (total facility power) or state-page largest-list value; "
                          "record pages show capacity on paid plans only")
    (OUT_DIR / f"cleanview_{a.date}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
