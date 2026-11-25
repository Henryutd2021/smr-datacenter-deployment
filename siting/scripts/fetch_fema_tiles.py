#!/usr/bin/env python3
"""Render FEMA NFHL flood-hazard zones (layer 28, SFHA_TF) server-side at 9 m and cache PNG tiles.

The NFHL MapServer only draws layer 28 at scales larger than 1:36,112, so the national layer is
retrieved as 4,050 x 4,050 px tiles at 9 m (36.45 km, = 405 analysis cells of 90 m) using a
two-class renderer (red = SFHA_TF 'T', blue = 'F'). Layer 0 (NFHL availability) is rendered at 90 m.
Tiles that contain no CONUS land are skipped. Resumable; a tile manifest records status.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import rasterio
import requests
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from smr_dc_learning.siting import RAW_DIR
from smr_dc_learning.siting.grid import analysis_grid

BASE = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/export"
OUT = RAW_DIR / "fema_nfhl"
PX = 4050
RENDERER = {"type": "uniqueValue", "field1": "SFHA_TF", "uniqueValueInfos": [
    {"value": "T", "symbol": {"type": "esriSFS", "style": "esriSFSSolid", "color": [255, 0, 0, 255],
                              "outline": {"type": "esriSLS", "style": "esriSLSNull", "color": [0, 0, 0, 0], "width": 0}}},
    {"value": "F", "symbol": {"type": "esriSFS", "style": "esriSFSSolid", "color": [0, 0, 255, 255],
                              "outline": {"type": "esriSLS", "style": "esriSLSNull", "color": [0, 0, 0, 0], "width": 0}}}]}
DYN = [{"id": 101, "source": {"type": "mapLayer", "mapLayerId": 28}, "drawingInfo": {"renderer": RENDERER, "transparency": 0}}]
HEADERS = {"User-Agent": "Mozilla/5.0 (research; SMR-DC-Learning siting)"}


def land_tiles(grid, cell_px: int, px: int):
    """Tile index (ti, tj) -> bbox for tiles intersecting CONUS states."""
    states = gpd.read_file(f"zip://{RAW_DIR}/tiger/tl_2024_us_state.zip")
    states = states[~states.STUSPS.isin(["AK", "HI", "PR", "VI", "GU", "MP", "AS"])].to_crs(grid.crs)
    land = states.geometry.union_all()
    tile_m = px * cell_px
    x0, ymin, xmax, y0 = grid.bounds
    tiles = {}
    j = 0
    y = y0
    while y > ymin:
        i = 0
        x = x0
        while x < xmax:
            b = box(x, y - tile_m, x + tile_m, y)
            if land.intersects(b):
                tiles[(j, i)] = (x, y - tile_m, x + tile_m, y)
            x += tile_m
            i += 1
        y -= tile_m
        j += 1
    return tiles


def fetch(bbox, px, extra, path: Path, retries=8):
    params = dict(bbox=",".join(f"{v:.3f}" for v in bbox), bboxSR=5070, imageSR=5070, size=f"{px},{px}",
                  format="png8", transparent="true", dpi=96, f="image")
    params.update(extra)
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=400)
            r.raise_for_status()
            if "image" not in r.headers.get("Content-Type", ""):
                raise ValueError(r.text[:200])
            with rasterio.open(io.BytesIO(r.content)) as s:
                assert s.width == px and s.height == px
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return "ok"
        except Exception as exc:
            err = f"{type(exc).__name__}: {str(exc)[:80]}"
            time.sleep(min(3 * 2 ** attempt, 90))
    return f"failed: {err}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--availability-only", action="store_true")
    args = parser.parse_args()
    grid = analysis_grid()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "renderer.json").write_text(json.dumps(DYN, indent=1))
    # 1) availability at 90 m (layer 0), 4050 px tiles of 364.5 km
    avail_dir = OUT / "availability_90m"
    avail_dir.mkdir(exist_ok=True)
    tiles90 = land_tiles(grid, 90, PX)
    for (j, i), bbox in tiles90.items():
        path = avail_dir / f"avail_{j:02d}_{i:02d}.png"
        if not path.exists():
            print("availability", j, i, fetch(bbox, PX, {"layers": "show:0"}, path), flush=True)
            path.with_suffix(".json").write_text(json.dumps({"bbox": bbox, "px": PX, "cell_m": 90}))
    if args.availability_only:
        return
    # 2) SFHA at 9 m (layer 28 via dynamic renderer)
    sfha_dir = OUT / "sfha_9m"
    sfha_dir.mkdir(exist_ok=True)
    tiles9 = land_tiles(grid, 9, PX)
    index_path = OUT / "sfha_tiles_index.json"
    index_path.write_text(json.dumps({f"{j}_{i}": b for (j, i), b in tiles9.items()}))
    todo = [(k, b) for k, b in tiles9.items() if not (sfha_dir / f"sfha_{k[0]:03d}_{k[1]:03d}.png").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"SFHA tiles: {len(tiles9)} over land, {len(todo)} to fetch", flush=True)
    status = {}
    extra = {"dynamicLayers": json.dumps(DYN), "layers": "show:101"}
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch, b, PX, extra, sfha_dir / f"sfha_{k[0]:03d}_{k[1]:03d}.png"): k for k, b in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            status[f"{k[0]}_{k[1]}"] = fut.result()
            if n % 25 == 0 or n == len(futs):
                done = sum(1 for v in status.values() if v == "ok")
                print(f"{n}/{len(futs)} fetched, {done} ok, {time.time() - start:.0f}s", flush=True)
                (OUT / "sfha_fetch_status.json").write_text(json.dumps(
                    {"generated_utc": datetime.now(timezone.utc).isoformat(), "px": PX, "cell_m": 9, "status": status}))
    (OUT / "sfha_fetch_status.json").write_text(json.dumps(
        {"generated_utc": datetime.now(timezone.utc).isoformat(), "px": PX, "cell_m": 9, "status": status}))


if __name__ == "__main__":
    main()
