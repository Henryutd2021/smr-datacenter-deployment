"""Assemble ModelData and the reporting context from configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from smr_dc_learning.commercialization import economics
from smr_dc_learning.commercialization.colo import ColoPools, build_pools
from smr_dc_learning.commercialization.costs import CostCurve, build_cost_curve, learning_cost_function
from smr_dc_learning.commercialization.demand import build_segments
from smr_dc_learning.commercialization.inputs import Inputs, load_inputs
from smr_dc_learning.commercialization.policy import PolicyEffects, check_l3_policy, load_policy
from smr_dc_learning.commercialization.schema import CriterionSpec, ModelData
from smr_dc_learning.commercialization.supply import build_supply, manufacturing_cap_modules
from smr_dc_learning.commercialization.wtp import wtp_table
from smr_dc_learning.integrated import learning_state as ls


@dataclass
class Context:
    cfg: dict
    inputs: Inputs
    policy: PolicyEffects
    segments: pd.DataFrame
    segment_prices: pd.DataFrame
    wtp: pd.DataFrame
    regions: pd.DataFrame
    curve: CostCurve
    design: object
    supported: dict
    colo: ColoPools                 # private-wire pools (pools, clusters, sites, cells, slots) for reporting
    members: pd.DataFrame           # demand.MEMBER_COLUMNS: each cluster's MW and colo-flagged MW per segment
    demand_tally: dict              # demand.build_segments: gross increments before the gates and the MW dropped at each gate


def order_years(cfg: dict) -> list[int]:
    h = cfg["horizon"]
    return list(range(int(h["first_order_year"]), int(h["last_order_year"]) + 1))


def build(root: Path, cfg: dict, inputs: Inputs | None = None) -> tuple[ModelData, Context]:
    years = order_years(cfg)
    if cfg["lens"] == "public_min_support":
        check_l3_policy(root, cfg)                  # config.validate's check, kept here before the inputs are read
    inp = inputs if inputs is not None else load_inputs(root, cfg)
    pol = load_policy(root, cfg, inp.price_index, years)
    if cfg["lens"] == "public_min_support":
        sunset = int(cfg["public_support"]["sunset_year"])
        supported = {y: y <= sunset for y in years}
    else:
        supported = dict(pol.supported)
    sunset_year = max((y for y, s in supported.items() if s), default=None)
    p = cfg["plant"]
    segments, prices, members, tally = build_segments(inp, cfg)
    wtp = wtp_table(segments, prices, cfg, pol)
    regions, slots = build_supply(inp, cfg, pol)
    colo = build_pools(inp, cfg, pol, segments, members)
    design = ls.design_params([p["design"]], float(p["availability"]), int(p["construction_delay_years"]),
                              price_index=inp.price_index, basis_year=2024)[p["design"]]
    plants, contracts, capex = economics.build_tables(segments, wtp, regions, cfg, pol, design, years, inp.price_index,
                                                      pools=colo.pools, cells=colo.cells)
    curve = build_cost_curve(root, cfg, inp.price_index)
    P = int(p["modules_per_plant"])
    caps = manufacturing_cap_modules(cfg, years)
    reach = P * sum(int(c // P) for c in caps.values())          # N can never exceed what the lines can build
    n_pts, g_pts = learning_cost_function(curve, cfg, max_modules=max(P, reach))
    data = ModelData(
        years=years, base_year=int(cfg["horizon"]["base_year"]), modules_per_plant=P,
        plant_output_mw=float(p["availability"]) * P * float(p["module_mwe"]),
        plants=plants, contracts=contracts, segments=segments, region_slots=slots,
        colo_cells=colo.cells, colo_slots=colo.slots,
        manufacturing_cap_modules=caps, capex_pv_factor=capex,
        learning_modules=n_pts, learning_cost_usd=g_pts,
        criterion=CriterionSpec(float(cfg["criterion"]["line_modules_per_year"]), int(cfg["criterion"]["consecutive_years"]), sunset_year),
        merchant_share_max=float(cfg["finance"]["max_merchant_share"]), min_fill=float(p["min_fill"]),
        meta=dict(policy=pol.case_id, lens=cfg["lens"], module_mwe=float(p["module_mwe"])))
    ctx = Context(cfg, inp, pol, segments, prices, wtp, regions, curve, design, supported, colo, members, tally)
    return data, ctx
