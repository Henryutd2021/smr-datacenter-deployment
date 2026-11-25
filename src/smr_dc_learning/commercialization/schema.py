"""Shared data structures of the commercialization model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEGMENT_COLUMNS = ["segment_id", "region", "buyer_class", "price_bin", "arrival_year", "kind", "volume_mw", "wholesale_usd_per_mwh",
                   "price_level_usd_per_mwh"]
COLO_CELL_COLUMNS = ["segment_id", "mode", "cap_mw"]
COLO_SLOT_COLUMNS = ["mode", "year", "cum_plants"]


def base_mode(mode: str) -> str:
    """Delivery mode of a plant or contract row: "grid", or "colo" for a private-wire pool "colo:<pool>"."""
    return "colo" if str(mode).startswith("colo") else "grid"


def is_colo(mode: str) -> bool:
    return base_mode(mode) == "colo"
PLANT_COLUMNS = ["region", "mode", "year", "delivery_year", "fixed_pv_usd", "merchant_pv_usd_per_mw", "project_supported"]
CONTRACT_COLUMNS = ["segment_id", "region", "mode", "year", "delivery_year", "window", "coef_pv_usd_per_mw", "haircut"]


@dataclass(frozen=True)
class CriterionSpec:
    line_modules_per_year: float
    consecutive_years: int
    sunset_year: int | None          # last order year with project-specific support; None = never supported


@dataclass
class ModelData:
    years: list[int]                               # order years, ascending
    base_year: int
    modules_per_plant: int
    plant_output_mw: float                         # availability x modules_per_plant x module_mwe (average MW)
    plants: pd.DataFrame                           # PLANT_COLUMNS; one row per (region, mode, year)
    contracts: pd.DataFrame                        # CONTRACT_COLUMNS; one row per eligible (segment, mode, year)
    segments: pd.DataFrame                         # SEGMENT_COLUMNS
    region_slots: pd.DataFrame                     # region, year, cum_plants (cumulative plant slots open by year, every mode)
    manufacturing_cap_modules: dict[int, float]    # year -> modules
    capex_pv_factor: dict[int, float]              # year -> PV at base year of 1 USD overnight capex, net of ITC
    learning_modules: np.ndarray                   # breakpoints N (platform cumulative modules), starts at 0
    learning_cost_usd: np.ndarray                  # G(N), cumulative overnight USD (2024) paid by the platform
    criterion: CriterionSpec
    merchant_share_max: float = 1.0                # uncontracted MW <= share x (contracted + uncontracted) generated MW
    min_fill: float = 0.0                          # each built plant row: delivered + merchant MW >= min_fill x output x plants
    # private wires: colo rows use mode "colo:<pool>", one pool per T1-connected neighbourhood of sites and clusters
    colo_cells: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COLO_CELL_COLUMNS))  # sum_t x[s, mode, t] <= cap_mw
    colo_slots: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COLO_SLOT_COLUMNS))  # sum_{tau<=t} n[mode] <= cum_plants
    meta: dict = field(default_factory=dict)


@dataclass
class Solution:
    lens: str
    status: str                                    # optimal | time_limit | infeasible | error
    objective_usd: float | None                    # platform NPV (PV at base year)
    bound_usd: float | None
    mip_gap: float | None
    wall_s: float
    plants: pd.DataFrame                           # region, mode, year, n_plants
    contracts: pd.DataFrame                        # segment_id, region, mode, year, mw
    merchant: pd.DataFrame                         # region, mode, year, mw
    learning: pd.DataFrame                         # year, cum_modules, cum_cost_usd, capex_increment_usd
    cohorts: pd.DataFrame                          # year, revenue_pv_usd, fixed_pv_usd, capex_pv_usd, npv_pv_usd
    meta: dict = field(default_factory=dict)
