"""Capacity-to-average-load parameters for the national demand inventory.

The capacity builders establish IT MW from source evidence. The demand inventory
and announced-project pipeline apply IT MW × occupancy × utilization × operating
PUE. National stock calibration belongs exclusively to ``demand_projection``.
"""
from __future__ import annotations

from dataclasses import dataclass


CLASS_TO_TIER = {
    "hyperscale": "H", "ai_campus": "H-AI", "wholesale": "W", "retail_colo": "R",
    "enterprise": "E", "public": "E", "unknown": "W", "crypto": "C",
}


@dataclass(frozen=True)
class TierSpec:
    occupancy: float
    utilization: float
    pue: float
    excluded: bool = False


@dataclass(frozen=True)
class TierParams:
    tiers: dict[str, TierSpec]

    @classmethod
    def default(cls) -> "TierParams":
        """Central capacity-to-load assumptions; identical to data_layer.yaml."""
        return cls(tiers={
            "H-AI": TierSpec(0.9, 0.70, 1.15),
            "H": TierSpec(0.9, 0.65, 1.15),
            "W": TierSpec(0.9, 0.55, 1.35),
            "R": TierSpec(0.8, 0.50, 1.50),
            "E": TierSpec(0.6, 0.35, 1.65),
            "C": TierSpec(0.9, 0.80, 1.10, excluded=True),
        })

    @classmethod
    def from_dict(cls, d: dict) -> "TierParams":
        unknown = set(d) - {"tiers"}
        if unknown:
            raise ValueError(f"unsupported load_tiers parameters: {sorted(unknown)}")
        return cls(tiers={k: TierSpec(**v) for k, v in d["tiers"].items()})
