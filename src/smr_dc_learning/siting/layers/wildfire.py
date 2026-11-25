"""USFS Wildfire Hazard Potential 2023 (classified, 270 m) from the IIPP image service -> whp_class at 90 m.

Classes: 1 very low, 2 low, 3 moderate, 4 high, 5 very high, 6 non-burnable, 7 water; 255 = no data.
Tiles are exported once in EPSG:5070 at the native 270 m and cached under data/raw/siting/wildfire/.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

from ..grid import Grid
from . import LayerInfo

SERVICE = "https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/USFS_EDW_RMRS_WildfireHazardPotentialClassified/ImageServer"
RES = 270.0
TILE_PX = 4000  # 1,080 km per tile -> 5 x 3 tiles over CONUS
NODATA = 255


def fetch_tiles(grid: Grid, raw_dir: Path) -> list[Path]:
    """Export the service over the analysis-grid extent as 270 m GeoTIFF tiles (skips tiles already on disk)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    x0, y1 = grid.x0, grid.y0
    x1, y0 = grid.x0 + grid.cols * grid.res, grid.y0 - grid.rows * grid.res
    step = TILE_PX * RES
    paths = []
    ny = int(np.ceil((y1 - y0) / step))
    nx = int(np.ceil((x1 - x0) / step))
    for i in range(ny):
        for j in range(nx):
            bx0, by1 = x0 + j * step, y1 - i * step
            bx1, by0 = bx0 + step, by1 - step
            p = raw_dir / f"whp2023_5070_r{i}_c{j}.tif"
            paths.append(p)
            if p.exists() and p.stat().st_size > 1000:
                continue
            params = {"bbox": f"{bx0},{by0},{bx1},{by1}", "bboxSR": 5070, "imageSR": 5070, "size": f"{TILE_PX},{TILE_PX}",
                      "format": "tiff", "pixelType": "U8", "noData": NODATA, "interpolation": "RSP_NearestNeighbor", "f": "image"}
            for attempt in range(5):
                r = requests.get(f"{SERVICE}/exportImage", params=params, timeout=600)
                if r.ok and r.content[:2] in (b"II", b"MM"):
                    p.write_bytes(r.content)
                    break
            else:
                raise RuntimeError(f"WHP tile {p.name} failed: {r.status_code} {r.text[:200]}")
            print(f"WHP tile {i},{j} fetched ({len(r.content) / 1e6:.1f} MB)", flush=True)
    return paths


def _window(args):
    vrt_path, window, grid_dict = args
    grid = Grid(**grid_dict)
    r0, c0, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
    transform = Affine(grid.res, 0, grid.x0 + c0 * grid.res, 0, -grid.res, grid.y0 - r0 * grid.res)
    with rasterio.open(vrt_path) as src, WarpedVRT(src, crs=grid.crs, transform=transform, width=w, height=h,
                                                   resampling=Resampling.nearest, nodata=NODATA) as vrt:
        a = vrt.read(1)
    return window, a.astype(np.uint8)


def build(grid: Grid, raw_root: Path, out_dir: Path, workers: int = 32) -> list[LayerInfo]:
    from rasterio.merge import merge

    raw_dir = raw_root / "wildfire"
    tiles = fetch_tiles(grid, raw_dir)
    vrt_path = raw_dir / "whp2023_5070_mosaic.tif"
    if not vrt_path.exists():
        srcs = [rasterio.open(t) for t in tiles]
        mosaic, transform = merge(srcs, nodata=NODATA)
        prof = srcs[0].profile | {"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform, "nodata": NODATA,
                                  "compress": "deflate", "tiled": True}
        for s_ in srcs:
            s_.close()
        with rasterio.open(vrt_path, "w", **prof) as dst:
            dst.write(mosaic)
        del mosaic
    grid_dict = {"crs_wkt": grid.crs_wkt, "x0": grid.x0, "y0": grid.y0, "res": grid.res, "rows": grid.rows, "cols": grid.cols}
    hist = np.zeros(256, dtype=np.int64)
    with rasterio.open(out_dir / "whp_class.tif", "w", **grid.profile("uint8", NODATA)) as dst, ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_window, (str(vrt_path), w, grid_dict)) for w in grid.windows(2048)]
        for fut in as_completed(futs):
            window, arr = fut.result()
            dst.write(arr, 1, window=window)
            hist += np.bincount(arr.ravel(), minlength=256)
    return [LayerInfo("whp_class", f"{out_dir}/whp_class.tif", "uint8", "class", NODATA, ["usfs_whp"],
                      "USFS Wildfire Hazard Potential 2023 class (1 very low ... 5 very high, 6 non-burnable, 7 water), 270 m nearest to 90 m",
                      codes={str(k): v for k, v in {1: "very low", 2: "low", 3: "moderate", 4: "high", 5: "very high", 6: "non-burnable", 7: "water"}.items()},
                      stats={f"cells_class_{k}": int(hist[k]) for k in range(1, 8)} | {"cells_nodata": int(hist[NODATA])})]
