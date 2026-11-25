"""Resumable paged downloads from ArcGIS REST feature layers (GeoJSON pages, gzip-cached)."""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (research; SMR-DC-Learning siting)"}


def get_json(url: str, params: dict, retries: int = 6, timeout: int = 180) -> dict:
    error = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=HEADERS)
            r.raise_for_status()
            data = json.loads(r.text, strict=False)
            if "error" in data:
                raise ValueError(str(data["error"])[:300])
            return data
        except (requests.RequestException, ValueError) as exc:
            error = exc
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"{url}: {error}")


def layer_info(layer_url: str) -> dict:
    return get_json(layer_url, {"f": "json"})


def fetch_layer(layer_url: str, out_dir: Path, where: str = "1=1", out_fields: str = "*",
                page: int | None = None, geometry_precision: int = 6, out_sr: int = 4326,
                return_geometry: bool = True) -> dict:
    """Download every feature of a layer into out_dir/pages/page_NNNN.geojson.gz; write manifest.json.

    Paging uses resultOffset ordered by the layer's object-id field. Existing complete pages are kept.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(exist_ok=True)
    info = layer_info(layer_url)
    (out_dir / "layer_info.json").write_text(json.dumps(info, indent=1))
    oid = info.get("objectIdField") or next(
        (f["name"] for f in info.get("fields", []) if f.get("type") == "esriFieldTypeOID"), "OBJECTID")
    page = page or min(int(info.get("maxRecordCount") or 1000), 2000)
    count = get_json(f"{layer_url}/query", {"where": where, "returnCountOnly": "true", "f": "json"})["count"]
    n_pages = (count + page - 1) // page
    got = 0
    for i in range(n_pages):
        path = pages_dir / f"page_{i:05d}.geojson.gz"
        if path.exists():
            try:
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    got += len(json.load(f)["features"])
                continue
            except (OSError, ValueError, KeyError):
                path.unlink()
        params = {"where": where, "outFields": out_fields, "returnGeometry": str(return_geometry).lower(),
                  "outSR": out_sr, "geometryPrecision": geometry_precision, "orderByFields": oid,
                  "resultOffset": i * page, "resultRecordCount": page, "f": "geojson"}
        data = get_json(f"{layer_url}/query", params)
        feats = data.get("features", [])
        got += len(feats)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        tmp.replace(path)
        print(f"{out_dir.name}: page {i + 1}/{n_pages} ({got}/{count})", flush=True)
    manifest = {"layer_url": layer_url, "where": where, "count_reported": count, "features_downloaded": got,
                "pages": n_pages, "page_size": page, "out_sr": out_sr, "geometry_precision": geometry_precision,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "layer_name": info.get("name"),
                "fields": [f["name"] for f in info.get("fields", [])]}
    digest = hashlib.sha256()
    for p in sorted(pages_dir.glob("page_*.geojson.gz")):
        digest.update(p.read_bytes())
    manifest["sha256_pages"] = digest.hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def read_layer(out_dir: Path):
    """Concatenate downloaded pages into a GeoDataFrame (EPSG of out_sr recorded in manifest)."""
    import geopandas as gpd
    from shapely.geometry import shape

    manifest = json.loads((out_dir / "manifest.json").read_text())
    rows, geoms = [], []
    for p in sorted((out_dir / "pages").glob("page_*.geojson.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for feat in json.load(f)["features"]:
                rows.append(feat.get("properties") or {})
                g = feat.get("geometry")
                geoms.append(shape(g) if g else None)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=f"EPSG:{manifest['out_sr']}")
