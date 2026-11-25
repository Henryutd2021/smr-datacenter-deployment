#!/usr/bin/env python3
"""Download USGS 3DEP 1-arc-second DEM tiles (GeoTIFF) for CONUS from the TNM staged-products bucket.

Waits for tile_index.json (a listing of the TNM bucket's tiles, see siting/README.md), then downloads in parallel;
resumable (size check against the index). Writes manifest.json with per-tile sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

DIR = Path(__file__).resolve().parents[2] / "data/raw/siting/3dep"
BASE = "https://prd-tnm.s3.amazonaws.com/"


def get(name, meta):
    path = DIR / "tiles" / f"USGS_1_{name}.tif"
    if path.exists() and path.stat().st_size == meta["size"]:
        return name, "cached"
    for attempt in range(6):
        try:
            with requests.get(BASE + meta["key"], stream=True, timeout=300) as r:
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size != meta["size"]:
                raise OSError("size mismatch")
            tmp.replace(path)
            return name, "ok"
        except Exception as exc:
            err = str(exc)[:80]
            time.sleep(5 * (attempt + 1))
    return name, f"failed: {err}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    index = DIR / "tile_index.json"
    while not index.exists():
        time.sleep(30)
    tiles = json.loads(index.read_text())
    (DIR / "tiles").mkdir(exist_ok=True)
    print(len(tiles), "tiles", flush=True)
    status = {}
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(get, n, m) for n, m in tiles.items()]
        for i, fut in enumerate(as_completed(futs), 1):
            n, s = fut.result()
            status[n] = s
            if i % 50 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} {time.time() - start:.0f}s", flush=True)
    manifest = {"source": BASE + "StagedProducts/Elevation/1/TIFF/current/", "product": "USGS 3DEP 1 arc-second DEM",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "tiles": {}}
    for n, m in tiles.items():
        p = DIR / "tiles" / f"USGS_1_{n}.tif"
        manifest["tiles"][n] = {"status": status.get(n), "size": m["size"], "modified": m["modified"],
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None}
    (DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", sum(1 for v in status.values() if v in ("ok", "cached")), "/", len(tiles))


if __name__ == "__main__":
    main()
