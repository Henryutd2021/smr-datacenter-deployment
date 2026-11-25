"""State-level policy gate class raster from siting/config/state_gates.yaml and the state_fips layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import yaml

from ..grid import Grid
from ..vectors import write_array
from . import LayerInfo


def build(grid: Grid, layer_dir: Path, config: Path) -> list[LayerInfo]:
    cfg = yaml.safe_load(config.read_text())
    lut = np.zeros(256, dtype=np.uint8)
    codes = {}
    for entry in cfg["states"]:
        lut[int(entry["fips"])] = int(entry["gate_class"])
        codes[entry["state"]] = entry
    with rasterio.open(layer_dir / "state_fips.tif") as src:
        st = src.read(1)
    arr = lut[st]
    del st
    write_array(layer_dir / "state_gate.tif", arr, grid)
    hist = {str(k): int(v) for k, v in zip(*np.unique(arr, return_counts=True), strict=False)}
    return [LayerInfo("state_gate", f"{layer_dir}/state_gate.tif", "uint8", "class", None, ["registry_2026-09-09"],
                      "State policy gate class: 0 none recorded; 1 statewide legislative / referendum / waste-disposal precondition; "
                      "2 partial or owner/area-specific gate; 3 recently lifted restriction (informational)",
                      codes={"classes": cfg["classes"], "states": codes}, stats={"cells_by_class": hist})]
