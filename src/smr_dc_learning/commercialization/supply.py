"""Regional plant slots, lead times and manufacturing caps."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from smr_dc_learning.commercialization.inputs import run_regions


def _interp_cap(anchors: dict, year: int) -> float:
    pts = sorted((int(k), float(v)) for k, v in anchors.items())
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return float(np.interp(year, xs, ys, left=ys[0], right=ys[-1]))


def manufacturing_cap_modules(cfg: dict, years) -> dict[int, float]:
    m, p = cfg["manufacturing"], cfg["plant"]
    first = int(cfg["horizon"]["first_order_year"])
    out = {}
    for y in years:
        design = math.floor(float(m["modules_per_year_first"]) * (1.0 + float(m["growth"])) ** (int(y) - first) + 1e-9)
        national = math.floor(_interp_cap(m["national_cap_mwe_per_yr"], int(y)) / float(p["module_mwe"]) + 1e-9)
        out[int(y)] = float(min(design, national))
    return out


def site_plants(inp, cfg: dict) -> pd.DataFrame:
    """Usable sites holding at least one plant, in the run's regions (inputs.run_regions): ``plants`` = the site's design
    modules // modules_per_plant and ``earliest`` = the site's earliest order year plus the siting shift (shared by the
    regional and private-wire pools)."""
    design, P = cfg["plant"]["design"], int(cfg["plant"]["modules_per_plant"])
    usable = inp.usable_sites.copy()
    usable["region"] = run_regions(usable.region, cfg)
    usable["plants"] = [int(json.loads(v).get(design, 0)) // P for v in usable.max_modules_by_archetype]
    usable = usable[usable.plants > 0].copy()
    usable["earliest"] = usable.earliest_order_year.astype(int) + int(cfg["siting"]["earliest_order_year_shift"])
    return usable


def slot_multiplier(cfg: dict) -> float:
    """siting.slot_multiplier (1 by default): scales every cumulative plant-slot cap, regional and private-wire, keeping
    the usable sites and the year each opens (a sensitivity on space, not on access)."""
    return float(cfg["siting"].get("slot_multiplier", 1.0))


def build_supply(inp, cfg: dict, policy) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = site_plants(inp, cfg)
    lead = inp.lead_times.merge(usable[["site_id", "region"]], on="site_id", how="inner")
    national = inp.lead_times.groupby("delivery_tier").interconnection_lead_years.median()
    by_region = lead.groupby(["region", "delivery_tier"]).interconnection_lead_years.median()
    fallback = float(cfg["delivery"]["fallback_lead_years"])
    factor = float(policy.lead_time_factor)

    def lead_for(region: str, tier: str) -> float:
        if (region, tier) in by_region.index:
            return float(by_region[(region, tier)]) * factor
        return float(national.get(tier, fallback)) * factor

    tier = cfg["delivery"]["grid"]["lead_tier"]
    regions = pd.DataFrame([dict(region=r, lead_grid=lead_for(r, tier)) for r in sorted(set(usable.region))], columns=["region", "lead_grid"])
    h = cfg["horizon"]
    years = range(int(h["first_order_year"]), int(h["last_order_year"]) + 1)
    k = slot_multiplier(cfg)
    slots = [dict(region=r, year=y, cum_plants=k * float(grp.plants[grp.earliest <= y].sum()))
             for r, grp in usable.groupby("region") for y in years]
    return regions, pd.DataFrame(slots, columns=["region", "year", "cum_plants"])
