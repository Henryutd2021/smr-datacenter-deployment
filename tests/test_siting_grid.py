"""Grid math, window halos, coarse-layer reads, tiled distances and NLCD aggregation (siting)."""

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage

from smr_dc_learning.siting import grid as g
from smr_dc_learning.siting.distance import DIST_SCALE, decode_distance, distance_layer
from smr_dc_learning.siting.layers import landcover
from smr_dc_learning.siting.vectors import read_window, write_array


def small_grid(rows=60, cols=80, res=90.0):
    return g.Grid(g.NLCD_WKT, 0.0, rows * res, res, rows, cols)


def test_analysis_grid_covers_nlcd():
    ag = g.analysis_grid()
    assert ag.shape == (35000, 53334)
    assert ag.cols * 3 >= g.NLCD_SHAPE[1] and ag.rows * 3 >= g.NLCD_SHAPE[0]
    assert abs(ag.cell_area_km2 - 0.0081) < 1e-12
    row, col = ag.xy_to_rc(np.array([g.NLCD_ORIGIN[0] + 100.0]), np.array([g.NLCD_ORIGIN[1] - 100.0]))
    assert row[0] == 1 and col[0] == 1


def test_windows_and_halo():
    gr = small_grid()
    ws = gr.windows(32)
    assert sum(int(w.width * w.height) for w in ws) == gr.rows * gr.cols
    big, inner = gr.window_with_halo(Window(32, 32, 32, 28), 10)
    assert (big.col_off, big.row_off, big.width, big.height) == (22, 22, 52, 38)
    assert inner == (10, 10, 28, 32)


def test_read_window_upsamples_coarse_layer(tmp_path):
    fine = small_grid(60, 80)
    coarse = fine.coarsen(5)
    arr = np.arange(coarse.rows * coarse.cols, dtype=np.uint16).reshape(coarse.shape)
    path = write_array(tmp_path / "c.tif", arr, coarse)
    w = Window(7, 3, 20, 10)
    out = read_window(path, w, fine)
    assert out.shape == (10, 20)
    assert out[0, 0] == arr[0, 1] and out[-1, -1] == arr[2, 5]


def test_tiled_distance_matches_scipy(tmp_path):
    gr = small_grid(90, 120)
    mask = np.zeros(gr.shape, dtype=np.uint8)
    rng = np.random.default_rng(1)
    mask[rng.integers(0, 90, 15), rng.integers(0, 120, 15)] = 1
    mpath = write_array(tmp_path / "m.tif", mask, gr)
    out = distance_layer(mpath, tmp_path / "d.tif", gr, max_m=2000.0, workers=2, window_size=32)
    with rasterio.open(out) as src:
        got = decode_distance(src.read(1))
    ref = np.minimum(ndimage.distance_transform_edt(mask == 0, sampling=gr.res), 2000.0)
    assert np.nanmax(np.abs(got - ref)) <= DIST_SCALE / 2 + 1e-6


def test_landcover_aggregation(tmp_path):
    # 30 m synthetic NLCD: 6 x 6 cells -> 2 x 2 at 90 m
    fine = np.array([
        [11, 11, 11, 21, 22, 23],
        [11, 11, 41, 21, 22, 24],
        [11, 41, 41, 21, 250, 24],
        [82, 82, 82, 90, 90, 95],
        [82, 82, 82, 90, 90, 95],
        [82, 81, 82, 90, 95, 95],
    ], dtype=np.uint8)
    profile = {"driver": "GTiff", "dtype": "uint8", "count": 1, "width": 6, "height": 6, "nodata": 250,
               "crs": rasterio.crs.CRS.from_wkt(g.NLCD_WKT),
               "transform": rasterio.transform.from_origin(0.0, 180.0, 30.0, 30.0)}
    p = tmp_path / "nlcd.tif"
    with rasterio.open(p, "w", **profile) as dst:
        dst.write(fine, 1)
    gr = g.Grid(g.NLCD_WKT, 0.0, 180.0, 90.0, 2, 2)
    _window, out = landcover._aggregate((str(p), Window(0, 0, 2, 2), 3))
    assert out["nlcd_class"].tolist() == [[11, 21], [82, 90]]
    assert out["nlcd_valid_n"].tolist() == [[9, 8], [9, 9]]
    assert out["frac_water"][0, 0] == 67 and out["frac_forest"][0, 0] == 33
    assert out["frac_developed"][0, 1] == 100 and out["frac_developed_mh"][0, 1] == 38  # 3/8
    assert out["frac_agriculture"][1, 0] == 100 and out["frac_wetland"][1, 1] == 100
    infos = landcover.build(gr, p, tmp_path / "out", workers=1)
    assert {i.name for i in infos} >= {"nlcd_class", "frac_wetland"}
    with rasterio.open(tmp_path / "out" / "frac_developed_mh.tif") as src:
        assert src.read(1)[0, 1] == 38
