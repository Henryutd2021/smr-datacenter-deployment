#!/usr/bin/env python3
"""Write data/raw/siting/3dep/tile_index.json: the USGS 3DEP 1-arc-second tiles that cover the contiguous US.

For every 1-degree cell (24-50 N, 66-126 W) the script asks the National Map staged-products bucket for the current
GeoTIFF and records its key, size and modification time. fetch_3dep_tiles.py downloads the tiles listed here.
"""
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data/raw/siting/3dep/tile_index.json"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def main() -> None:
    tiles = {}
    for lat in range(24, 50):
        for lon in range(66, 126):
            name = f"n{lat + 1:02d}w{lon:03d}"
            url = (f"https://prd-tnm.s3.amazonaws.com/?prefix=StagedProducts/Elevation/1/TIFF/current/{name}/"
                   f"USGS_1_{name}.tif&max-keys=2")
            for attempt in range(3):
                try:
                    xml = urllib.request.urlopen(url, timeout=60).read()
                    break
                except Exception:
                    if attempt == 2:
                        raise
            root = ET.fromstring(xml)
            for c in root.findall("s:Contents", NS):
                tiles[name] = {"key": c.find("s:Key", NS).text, "size": int(c.find("s:Size", NS).text),
                               "modified": c.find("s:LastModified", NS).text}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(tiles, indent=1))
    print(len(tiles), "tiles", sum(t["size"] for t in tiles.values()) / 1e9, "GB")


if __name__ == "__main__":
    main()
