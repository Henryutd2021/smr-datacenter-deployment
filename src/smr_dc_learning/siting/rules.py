"""Rule registry and evaluation against grid layers.

A rule names one layer, an operator and a threshold; evaluating it on a window gives three boolean
arrays: hit (condition true), unknown (layer nodata), and — for the scenario engine — the rule's role
(exclude or flag). Population-density rules give the density and radius; the engine converts them to a
count threshold on the matching pop_r<radius> layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .distance import DIST_NODATA, DIST_SCALE
from .grid import Grid
from .vectors import read_window

OPS = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal, "<": np.less, "==": np.equal, "!=": np.not_equal,
       "in": None}


@dataclass
class Rule:
    id: str
    rule_type: str
    layer: str
    operator: str
    value: float | list | None = None
    unit: str = ""
    jurisdiction: str = "federal"
    registry_ids: list[str] = field(default_factory=list)
    applies_to: dict = field(default_factory=dict)
    legal_status: str = ""
    verification_level: str = ""
    measurement_geometry: str = ""
    exceptions: str = ""
    label: str = ""
    density_per_km2: float | None = None
    radius_m: float | None = None
    sources: list[str] = field(default_factory=list)
    notes: str = ""

    def threshold(self) -> float | list:
        if self.density_per_km2 is not None:
            radius_m = self.radius_m or float(self.layer.split("pop_r")[-1])
            return self.density_per_km2 * math.pi * (radius_m / 1000.0) ** 2
        return self.value


def load_rules(path: Path) -> dict[str, Rule]:
    raw = yaml.safe_load(path.read_text())
    rules = {}
    for r in raw["rules"]:
        rule = Rule(**r)
        if rule.operator not in OPS:
            raise ValueError(f"rule {rule.id}: unknown operator {rule.operator}")
        rules[rule.id] = rule
    return rules


def layer_values(name: str, manifest: dict, window, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Return (values as float32 in natural units, nodata mask) for a layer window."""
    info = manifest[name]
    arr = read_window(Path(info["path"]), window, grid)
    nodata = info.get("nodata")
    if name.startswith("dist_"):
        unknown = arr == DIST_NODATA
        vals = arr.astype(np.float32) * DIST_SCALE
    elif name.startswith("pga_"):
        unknown = arr == 255
        vals = arr.astype(np.float32) / 100.0  # centi-g -> g
    else:
        unknown = (arr == nodata) if nodata is not None else np.zeros(arr.shape, dtype=bool)
        vals = arr.astype(np.float32)
    return vals, unknown


def evaluate(rule: Rule, manifest: dict, window, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(hit, unknown) boolean arrays for one rule on one window."""
    if rule.layer not in manifest:
        shape = (int(window.height), int(window.width))
        return np.zeros(shape, dtype=bool), np.ones(shape, dtype=bool)
    vals, unknown = layer_values(rule.layer, manifest, window, grid)
    thr = rule.threshold()
    if rule.operator == "in":
        hit = np.isin(vals, np.asarray(thr, dtype=np.float32))
    else:
        hit = OPS[rule.operator](vals, np.float32(thr))
    hit &= ~unknown
    return hit, unknown
