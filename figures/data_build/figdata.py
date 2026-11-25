"""Data layer for the article's figures.

Reads the 25d paper batch (<results>/rerun_25d_2026-10-22) and, for the map, the frozen 25d inputs through the
commercialization package. <results> is $SMR_RESULTS_DIR, by default the repository's results/ folder. Everything is
read-only: nothing is solved and nothing in the repository is written. Each loader returns plain pandas objects with
English labels; the figure cells draw them.
"""
from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]                      # repository root
R = Path(os.environ.get("SMR_RESULTS_DIR", ROOT / "results")) / "rerun_25d_2026-10-22"

MODULE_MW = 77.0
PLANT_MW = 462.0
CONTRACT_MW_PER_PLANT = 429.66      # 6 x 77 MWe x availability 0.93
CONSTRUCTION_YEARS = 5
B1_T = (84.375, 85.546875)          # B1 P0 platform threshold bracket (frontier_oat-0000)

REGION_LABEL = {"PJM": "PJM", "MISO": "MISO", "ERCOT": "ERCOT", "SPP": "SPP", "NONISO_W": "Non-ISO West",
                "NONISO_SE": "Non-ISO Southeast", "NYISO": "NYISO", "CAISO": "CAISO", "ISONE": "ISO-NE"}
REGION_ORDER = ["PJM", "NONISO_W", "MISO", "ERCOT", "NONISO_SE", "SPP", "NYISO", "CAISO", "ISONE"]

POLICY_LABEL = {"P1_no_support": "No support", "P0_48e": "ITC (reference)", "P2_itc_extended": "ITC to 2050",
                "P3_ptc": "PTC", "P4_carbon190": "Carbon price", "P4b_48e_plus_carbon190": "ITC + carbon price",
                "P6_loan_guarantee": "ITC + loan guarantee"}
POLICY_ORDER = ["P1_no_support", "P0_48e", "P2_itc_extended", "P3_ptc", "P4_carbon190", "P4b_48e_plus_carbon190",
                "P6_loan_guarantee"]

LEARNING_LABEL = {
    "L0_component_base": "Component, reference rates",
    "L1_rates_low": "Component, rates ×0.5 / 0",
    "L1_rates_high": "Component, rates ×2 / ×3",
    "S_onsite_module_clock": "Onsite experience counted per module",
    "S_no_onsite_transfer": "Onsite experience not shared",
    "L2a_contingency_follows": "Contingency scales with cost",
    "L2b_contingency_and_indirects": "Contingency + indirects learn",
    "L3_noak_premium_learns": "FOAK premium learns",
    "L4_two_bucket_per_site": "Two buckets, onsite per site",
    "L4_two_bucket_fleet": "Two buckets, fleet-wide",
    "L5_system_10pct": "System learning 10%",
    "L5_system_15pct": "System learning 15%",
    "L5_system_20pct": "System learning 20%",
}

HEAT_LEARNING_LABEL = {"Component base": "Component, reference", "Component high": "Component, high priors",
                       "Component base + FOAK premium 9.5%": "Component + FOAK premium learns",
                       "System learning 10%": "System 10%", "System learning 15%": "System 15%",
                       "System learning 20%": "System 20%"}
HEAT_LEARNING_ORDER = list(HEAT_LEARNING_LABEL)

OAT_LABEL = {
    ("finance.contract_years", "10"): ("Contract term", "10-yr contract"),
    ("finance.contract_years", "30"): ("Contract term", "30-yr contract"),
    ("wtp.window.lock_years", "5"): ("Procurement timing", "Lock-in 5 yr"),
    ("wtp.window.lock_years", "10"): ("Procurement timing", "Lock-in 10 yr"),
    ("wtp.window.lock_years", "20"): ("Procurement timing", "Lock-in 20 yr"),
    ("wtp.window.lock_years", "99"): ("Procurement timing", "No re-signing"),
    ("wtp.window.recontract", "open"): ("Procurement timing", "Re-signing always open"),
    ("demand.unannounced_share", "0.5"): ("Demand volume", "Half of unannounced load"),
    ("demand.unannounced_share", "1.0"): ("Demand volume", "All unannounced load"),
    ("demand.existing_turnover_per_year", "0.05"): ("Demand volume", "Existing load turnover 5% a year"),
    ("demand.eligibility", "smr_candidate"): ("Demand volume", "Strict eligibility"),
    ("siting.earliest_order_year_shift", "-3"): ("Site access", "Sites open 3 yr earlier"),
    ("siting.earliest_order_year_shift", "3"): ("Site access", "Sites open 3 yr later"),
    ("wtp.clean_value_usd_per_mwh.clean_buyer", "0.0"): ("Buyer value", "No clean-power value"),
    ("wtp.clean_value_usd_per_mwh.clean_buyer", "30.0"): ("Buyer value", "Clean value doubled"),
    ("wtp.speed_value_usd_per_mwh", "50.0"): ("Buyer value", "Speed-to-power value 50"),
    ("demand.capacity_value_mode", "uniform"): ("Buyer value", "Uniform capacity value"),
    ("demand.reference_price_basis", "as_built"): ("Buyer value", "As-built reference price"),
    ("finance.wacc", "0.05"): ("Finance", "WACC 5%"),
    ("finance.wacc", "0.09"): ("Finance", "WACC 9%"),
    ("delivery.grid.haircut", "0.85"): ("Delivery", "Grid revenue haircut 15%"),
    ("delivery.grid.adder_usd_per_mwh", "12.0"): ("Delivery", "Grid adder 12"),
}


OAT_LABEL_EXTRA = {
    ("finance.max_merchant_share", "0.0"): ("Finance", "No merchant sales"),
    ("finance.max_merchant_share", "0.5"): ("Finance", "Merchant sales up to 50%"),
    ("cost.tier", "very_low"): ("Cost and learning", "Very low FOAK cost (\u00d70.6)"),
    ("cost.learning.background_multiplier", "1.0"): ("Cost and learning", "Background learning \u00d71"),
    ("cost.learning.background_multiplier", "3.0"): ("Cost and learning", "Background learning \u00d73"),
    ("cost.learning.onsite_transfer", "0.0"): ("Cost and learning", "Onsite experience not shared"),
    ("cost.learning.contingency_follows_learning", "True"): ("Cost and learning", "Contingency follows learning"),
    ("demand.reference_price_basis", "retail"): ("Buyer value", "Retail reference price"),
    ("demand.unknown_ba", "exclude"): ("Demand volume", "Exclude loads without a balancing authority"),
    ("delivery.grid.noniso_pooling", "macro"): ("Delivery", "Non-ISO regions pooled"),
    ("delivery.grid.upgrade_usd_per_kw", "150.0"): ("Delivery", "Connection cost 150 USD per kW"),
    ("delivery.grid.upgrade_usd_per_kw", "450.0"): ("Delivery", "Connection cost 450 USD per kW"),
    ("delivery.colo.pooling", "region"): ("Delivery", "Private-wire pools by region"),
    ("delivery.colo.bypass_value_usd_per_mwh", "20.0"): ("Delivery", "Private-wire bypass value 20"),
    ("plant.min_fill", "0.0"): ("Plant", "No minimum contract fill"),
    ("wtp.cfe.premium_usd_per_mwh", "10.0"): ("Buyer value", "Clean substitute premium 10"),
}


def jload(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------------------------------------ plan readers
@lru_cache(None)
def last_plant_cost(d: Path) -> float:
    """Overnight cost (USD/kW) of the last plant a saved plan orders, on the run's own cost curve (its saved config).
    The annual capital increments in learning.csv come from the piecewise-linear G and average a whole cohort."""
    from smr_dc_learning.commercialization import costs
    from smr_dc_learning.commercialization.inputs import price_index

    d = Path(d)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    P = int(cfg["plant"]["modules_per_plant"])
    modules = int(round(float(jload(d / "summary.json").get("total_modules") or 0.0)))
    if modules == 0:
        return np.nan
    assert modules % P == 0, (d, modules)
    return costs.plant_average_cost(costs.build_cost_curve(ROOT, cfg, price_index(ROOT, cfg)), modules // P)


def read_plan(d: Path) -> dict:
    """One saved plan directory (plants.csv, learning.csv, funnel.csv, summary.json)."""
    d = Path(d)
    s = jload(d / "summary.json")
    plants = pd.read_csv(d / "plants.csv")
    learn = pd.read_csv(d / "learning.csv")
    fun = pd.read_csv(d / "funnel.csv").set_index("stage").mw
    learn["new_modules"] = learn.cum_modules.diff().fillna(learn.cum_modules)
    learn["ordered_gw"] = learn.new_modules * MODULE_MW / 1000
    learn["cum_gw"] = learn.cum_modules * MODULE_MW / 1000
    learn["unit_cost"] = [c / (m * MODULE_MW * 1000) if m > 0 else np.nan
                          for c, m in zip(learn.capex_increment_usd, learn.new_modules)]
    cum = dict(zip(learn.year, learn.cum_gw))
    learn["inservice_gw"] = [cum.get(y - CONSTRUCTION_YEARS, 0.0) for y in learn.year]
    # the in-service clock (ordered by y - 5) must reproduce the values the run recorded
    for y, v in s.get("inservice_gwe_by_year", {}).items():
        got = float(learn.loc[learn.year == int(y), "inservice_gw"].iloc[0])
        assert abs(got - float(v)) < 1e-6, (d, y, got, v)
    w = plants.n_plants
    pos = learn[learn.new_modules > 0]
    out = dict(dir=d, summary=s, plants=plants, learning=learn, funnel=fun.to_dict(),
               gw=float(s.get("total_modules") or 0.0) * MODULE_MW / 1000,
               contracted_gw=float(fun.get("contracted", 0.0)) / 1000, contractable_gw=float(fun["contractable"]) / 1000,
               npv=float(s["objective_usd"]) / 1e9 if s.get("objective_usd") is not None else np.nan,
               bound=float(s["bound_usd"]) / 1e9 if s.get("bound_usd") is not None else np.nan,
               status=s.get("status"), gap=s.get("mip_gap"),
               mean_year=float((plants.year * w).sum() / w.sum()) if w.sum() > 0 else np.nan,
               final_cost=float(pos.unit_cost.iloc[-1]) if len(pos) else np.nan, last_plant=last_plant_cost(d))
    out["share"] = out["contracted_gw"] / out["contractable_gw"]
    return out


# ------------------------------------------------------------------------------------------------ Fig. 2
@lru_cache(None)
def demand() -> dict:
    """Demand funnel (GW), annual procurement windows and the conversion curve."""
    base = R / "stage2_fixed/fixed_b1_threshold_plus20-0000"
    f = pd.read_csv(base / "funnel.csv").set_index("stage").mw / 1000
    F = dict(national=f["national_expected_2050"], existing=f["national_expected_2050"] - f["national_new_2050"],
             unannounced=f["unannounced_not_contractable"],
             other=f["dropped_non_conus"] + f["dropped_ineligible"] + f["dropped_unassigned_ba"] + f["dropped_small_segments"],
             pool=f["contractable"], green=f["green_window_eligible"], recontract=f["recontract_only"],
             no_supply=f["no_supply_region"])
    assert abs(F["national"] - F["existing"] - F["unannounced"] - F["other"] - F["pool"]) < 1e-6
    assert abs(F["green"] + F["recontract"] + F["no_supply"] - F["pool"]) < 1e-6
    timing = pd.read_csv(base / "timing.csv")
    timing["cap_gw"] = timing.cap_plants * CONTRACT_MW_PER_PLANT / 1000
    curve = pd.read_csv(R / "analysis/new_cases/delta_curve.csv")
    curve["time_limit"] = curve.status.eq("time_limit")
    s4 = R / "stage4_fixed"
    window = {}
    for up, rid_a, rid_ext in [(105.546875, "new_a_window_open-0000", "new_a2_window_extend-0000"),
                               (150.0, "new_a_window_open-0001", "new_a2_window_extend-0001")]:
        pa = read_plan(R / "stage2_fixed" / rid_a)
        pe = read_plan(s4 / rid_ext)
        window[up] = dict(open=pa["share"], open_tl=pa["status"] == "time_limit",
                          extend=pe["share"], extend_tl=pe["status"] == "time_limit")
    return dict(funnel=F, timing=timing, curve=curve, window=window)


@lru_cache(None)
def oat(full: bool = False) -> pd.DataFrame:
    """One-at-a-time threshold shifts relative to each background's reference bracket (USD/MWh); full=True adds every
    condition of the main design (finance, delivery, cost and learning)."""
    o = pd.read_csv(R / "analysis/main_analysis/oat.csv")
    o = o[o.run_id.str.startswith("frontier_oat")].copy()
    o["oat_level"] = o.oat_level.astype(str)
    labels = {**OAT_LABEL, **OAT_LABEL_EXTRA} if full else OAT_LABEL
    rows = []
    for r in o.itertuples(index=False):
        key = (r.oat_key, r.oat_level)
        if key not in labels:
            continue
        group, label = labels[key]
        lo = 0.0 if pd.isna(r.uplift_below) else float(r.uplift_below)
        rows.append(dict(background=r.family, group=group, label=label, lower=lo, upper=float(r.required_uplift),
                         d_lo=float(r.vs_baseline_change_lower_bound), d_hi=float(r.vs_baseline_change_upper_bound),
                         zero_entry=pd.isna(r.uplift_below), proven=bool(r.bracket_proven), run_id=r.run_id))
    w = pd.read_csv(R / "analysis/main_analysis/windows.csv")
    for r in w.itertuples(index=False):
        wait = int(getattr(r, "_21"))
        if wait == 1:
            continue
        rows.append(dict(background=r.family, group="Procurement timing", label=f"Buyer waits up to {wait} yr",
                         lower=float(r.uplift_below), upper=float(r.required_uplift),
                         d_lo=float(r.vs_baseline_change_lower_bound), d_hi=float(r.vs_baseline_change_upper_bound),
                         zero_entry=False, proven=bool(r.bracket_proven), run_id=r.run_id))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Fig. 3
@lru_cache(None)
def spatial() -> dict:
    """Sites, demand clusters, regional supply and private-wire pools in EPSG:5070 (metres)."""
    import zipfile

    import geopandas as gpd
    from pyproj import Transformer

    warnings.filterwarnings("ignore")
    from smr_dc_learning.commercialization.config import load_config
    from smr_dc_learning.commercialization.demand import build_segments
    from smr_dc_learning.commercialization.inputs import load_inputs
    from smr_dc_learning.commercialization.supply import site_plants

    cfg = load_config()
    assert cfg["inputs"]["processed_dir"].endswith("2026-09-25d"), cfg["inputs"]["processed_dir"]
    inp = load_inputs(ROOT, cfg)
    seg, _prices, members, _tally = build_segments(inp, cfg)
    sp = site_plants(inp, cfg)
    tr = Transformer.from_crs(4326, 5070, always_xy=True)

    zpath = ROOT / "data/raw/geo/cb_2023_us_state_5m.zip"
    with zipfile.ZipFile(zpath) as z:
        shp = [n for n in z.namelist() if n.endswith(".shp")][0]
    states = gpd.read_file(f"zip://{zpath}!{shp}")
    states = states[~states.STUSPS.isin(["AK", "HI", "PR", "VI", "GU", "MP", "AS"])].to_crs(5070)

    cand = pd.DataFrame({"lon": inp.sites.lon.values, "lat": inp.sites.lat.values})
    cand["x"], cand["y"] = tr.transform(cand.lon.values, cand.lat.values)
    use = sp[["site_id", "lon", "lat", "region", "plants", "earliest"]].copy()
    use["x"], use["y"] = tr.transform(use.lon.values, use.lat.values)
    use["group"] = use.region.str.split(":").str[0]

    pools = pd.read_csv(R / "stage2_fixed/fixed_b1_threshold_plus20-0000/colo_pools.csv")
    pools["group"] = pools.region.str.split(":").str[0]
    colo_sites = pd.read_csv(R / "stage2_fixed/fixed_b1_delta150-0000/colo_sites.csv")
    use["private_wire"] = use.site_id.isin(colo_sites.site_id)

    a = inp.anchor_demand.drop_duplicates("cluster_id")[["cluster_id", "lat", "lon"]]
    clu = members.groupby("cluster_id").agg(mw=("mw", "sum")).reset_index().merge(a, on="cluster_id", how="left")
    clu = clu.dropna(subset=["lat", "lon"])
    clu = clu[clu.mw >= 1.0].copy()
    clu["x"], clu["y"] = tr.transform(clu.lon.values, clu.lat.values)

    seg["group"] = seg.region.str.split(":").str[0]
    colo = pools.groupby("group").colo_mw.sum()
    rows = []
    for g in REGION_ORDER:
        s = use[use.group == g]
        dmw = float(seg.loc[seg.group == g, "volume_mw"].sum())
        rows.append(dict(group=g, label=REGION_LABEL[g], demand_gw=dmw / 1000, sites=int(len(s)),
                         slots=int(s.plants.sum()), slot_gw=float(s.plants.sum()) * PLANT_MW / 1000,
                         ratio=float(s.plants.sum()) * PLANT_MW / dmw if dmw else np.nan,
                         earliest=int(s.earliest.min()) if len(s) else np.nan,
                         private_wire_share=float(colo.get(g, 0.0)) / dmw if dmw else 0.0))
    regions = pd.DataFrame(rows)
    meta = dict(n_candidate=int(len(cand)), n_usable=int(len(use)), n_slots=int(use.plants.sum()),
                n_pools=int(len(pools)), n_pool_sites=int(colo_sites.site_id.nunique()),
                pool_gw=float(pools.colo_mw.sum()) / 1000, segments_gw=float(seg.volume_mw.sum()) / 1000,
                n_segments=int(len(seg)))
    return dict(states=states, candidates=cand, usable=use, clusters=clu, regions=regions, pools=pools,
                colo_sites=colo_sites, meta=meta)


@lru_cache(None)
def regional_orders() -> pd.DataFrame:
    """Plants ordered by region group in the B1 plans at delta 105.55 and 150 (grid and private wire)."""
    out = []
    for up, rid in [(105.546875, "fixed_b1_threshold_plus20-0000"), (150.0, "fixed_b1_delta150-0000")]:
        p = pd.read_csv(R / "stage2_fixed" / rid / "plants.csv")
        p["group"] = p.region.str.split(":").str[0]
        p["delivery"] = np.where(p["mode"] == "grid", "grid", "private wire")
        g = p.groupby(["group", "delivery"]).n_plants.sum().reset_index()
        g["uplift"] = up
        out.append(g)
    return pd.concat(out, ignore_index=True)


@lru_cache(None)
def space_perturbations() -> pd.DataFrame:
    """Change in ordered GW and objective (USD bn) for siting S8 and plant-slot x100 / x0.5 at two fixed deltas."""
    s2 = pd.read_csv(R / "stage2_fixed/summary.csv").set_index("run_id")
    base = {105.546875: "fixed_b1_threshold_plus20-0000", 150.0: "fixed_b1_delta150-0000"}
    conds = [("Strictest siting (S8)", {105.546875: ("s2", "new_b_siting_s8-0000"), 150.0: ("s2", "new_b_siting_s8-0001")}),
             ("Plant slots x100", {105.546875: ("s4", "new_b2_slots_relaxed-0000"), 150.0: ("s4", "new_b2_slots_relaxed-0001")}),
             ("Plant slots x0.5", {105.546875: ("s4", "new_b3_slots_halved-0000"), 150.0: ("s4", "new_b3_slots_halved-0001")})]

    def get(src, rid):
        if src == "s2":
            r = s2.loc[rid]
            return dict(gw=r.total_modules * MODULE_MW / 1000, obj=r.objective_usd / 1e9, bound=r.bound_usd / 1e9,
                        status=r.status, first=r.first_order_year)
        p = read_plan(R / "stage4_fixed" / rid)
        return dict(gw=p["gw"], obj=p["npv"], bound=p["bound"], status=p["status"], first=p["summary"].get("first_order_year"))

    rows = []
    for label, m in conds:
        for up in (105.546875, 150.0):
            b = get("s2", base[up])
            src, rid = m[up]
            c = get(src, rid)
            rows.append(dict(condition=label, uplift=up, base_gw=b["gw"], gw=c["gw"], d_gw=c["gw"] - b["gw"],
                             d_npv_lo=c["obj"] - b["bound"], d_npv_hi=c["bound"] - b["obj"],
                             first=c["first"], base_first=b["first"],
                             time_limit=(c["status"] == "time_limit") or (b["status"] == "time_limit"), run_id=rid))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Fig. 4
@lru_cache(None)
def learning() -> dict:
    d = jload(R / "report/data.json")["queries"]
    L = R / "analysis/learning"
    curves = pd.DataFrame(d["learning_curves"]["rows"])
    points = pd.DataFrame(d["learning_cost_points"]["rows"]).rename(
        columns={"new_plant_cost_100gw_usd_per_kw": "cost_100gw", "cost_floor_usd_per_kw": "floor"})[["case", "cost_100gw", "floor"]]
    # the 20% system learning rate of B2, at the same mid-tier first-plant cost, from the model's cost curve
    from smr_dc_learning.commercialization import costs
    foak = float(pd.DataFrame(d["learning_curves"]["rows"]).query("case == 'L0_component_base' and plant == 1").plant_cost_usd_per_kw.iloc[0])
    sys20 = costs.system_lr_curve(foak, 0.20, 0.20, 6, "module")
    points = pd.concat([points, pd.DataFrame([dict(case="L5_system_20pct", cost_100gw=costs.plant_average_cost(sys20, 217),
                                                   floor=sys20.asymptote_usd_per_kw)])], ignore_index=True)
    points["label"] = points.case.map(LEARNING_LABEL)
    eff = pd.read_csv(L / "effective_learning_rates.csv")
    ranked = pd.read_csv(L / "ranked_sensitivities.csv")
    decomp = pd.read_csv(L / "decomposition.csv")
    cases = pd.read_csv(R / "report/cases.csv")
    heat = cases[cases.family == "frontier_platform_deploy"][["id", "policy", "cost_tier", "learning", "lower", "upper", "bracket_proven"]]
    return dict(curves=curves, points=points, eff=eff, ranked=ranked, decomp=decomp, heat=heat)


PLAN_RUNS = {"85.55": "stage1_main/frontier_policy-0001/threshold_plan", "95.55": "stage2_fixed/new_f_delta_curve_b1-0000",
             "105.55": "stage2_fixed/fixed_b1_threshold_plus20-0000", "115.55": "stage2_fixed/new_f_delta_curve_b1-0001",
             "125.55": "stage2_fixed/new_f_delta_curve_b1-0002", "135.55": "stage2_fixed/new_f_delta_curve_b1-0003",
             "150": "stage2_fixed/fixed_b1_delta150-0000"}


@lru_cache(None)
def plans() -> dict:
    """B1 plans along the delta path (threshold plan to 150), checked against the delta-curve table."""
    P = {k: read_plan(R / v) for k, v in PLAN_RUNS.items()}
    cur = pd.read_csv(R / "analysis/new_cases/delta_curve.csv").set_index("run_id")
    for key, rel in PLAN_RUNS.items():
        c = cur.loc[rel.split("/", 1)[1]]
        assert abs(P[key]["gw"] - c.ordered_gw) < 1e-9
        assert abs(P[key]["final_cost"] - c.final_unit_cost_usd_per_kw) < 1e-6
        assert abs(P[key]["mean_year"] - c.mean_order_year) < 1e-9
        P[key]["time_limit"] = c.status == "time_limit"
    return P


@lru_cache(None)
def cost_stack(max_gw: float = 260.0) -> pd.DataFrame:
    """New-plant overnight cost of the B1 reference (mid FOAK, component learning) split into the factory learning
    group, the onsite learning group and the cost that does not learn, by plant number (read from the model's cost
    curve; nothing is solved)."""
    import math
    from smr_dc_learning.commercialization import costs
    from smr_dc_learning.commercialization.config import load_config
    from smr_dc_learning.commercialization.inputs import price_index

    cfg = load_config()
    lc = cfg["cost"]["learning"]
    assert cfg["cost"]["tier"] == "mid" and lc["form"] == "component" and lc["case"] == "base"
    P = int(cfg["plant"]["modules_per_plant"])
    pi = price_index(ROOT, cfg)
    cs = costs.component_set(ROOT, cfg["plant"]["design"], lc["case"], float(lc["factory_lr_multiplier"]),
                             float(lc["onsite_lr_multiplier"]))
    scale = costs.cost_scale(cfg, cs, pi)
    groups, constant, factor = costs._component_groups(cs, lc, lambda i: costs._site_index(i, P, lc), math.inf)
    kap = [costs._calibration(c1, e, idx, P) for c1, e, idx, _ in groups]
    curve = costs.build_cost_curve(ROOT, cfg, pi)
    n_max = int(max_gw * 1000 / PLANT_MW) + 1
    plants = np.unique(np.r_[np.arange(1, 40), np.geomspace(40, n_max, 160).astype(int)])
    rows = []
    for n in plants:
        i = np.arange((n - 1) * P + 1, n * P + 1, dtype=float)
        g = [float(np.mean(k * (c1[:, None] * idx(i)[None, :] ** e[:, None]).sum(axis=0))) * factor * scale
             for (c1, e, idx, _), k in zip(groups, kap)]
        total = sum(g) + constant * factor * scale
        assert abs(total - costs.plant_average_cost(curve, int(n))) < 1e-6
        rows.append(dict(plant=int(n), cum_gw=n * PLANT_MW / 1000, factory=g[0], onsite=g[1], fixed=constant * factor * scale,
                         total=total))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Fig. 5
@lru_cache(None)
def manufacturing() -> pd.DataFrame:
    man = pd.read_csv(R / "analysis/fixed_manufacturing/manufacturing_summary.csv")
    rows = []
    for r in man.itertuples(index=False):
        p = pd.read_csv(R / "stage2_fixed" / r.run_id / "plants.csv")
        wy = float((p.year * p.n_plants).sum() / p.n_plants.sum())
        rows.append(dict(run_id=r.run_id, base=r.base, band=r.price_band, delta=r.delta_usd_per_mwh, growth=r.growth,
                         cap=r.national_cap_multiplier, gw=r.total_ordered_gwe, wyear=wy, status=r.status))
    m = pd.DataFrame(rows)
    tc = pd.read_csv(R / "analysis/fixed_manufacturing/timing_comparison.csv")
    a = m.set_index("run_id")
    for t in tc.itertuples(index=False):
        assert abs(a.loc[t.reference_run_id, "wyear"] - t.reference_module_weighted_order_year) < 1e-9
        assert abs(a.loc[t.candidate_run_id, "wyear"] - t.candidate_module_weighted_order_year) < 1e-9
    out = []
    for (base, band), g in m.groupby(["base", "band"]):
        ref = g.set_index(["growth", "cap"]).loc[(0.2, 1.0)]
        for r in g.itertuples(index=False):
            if (r.growth, r.cap) == (0.2, 1.0):
                continue
            out.append(dict(base=base, band=band, delta=r.delta, growth=r.growth, cap=r.cap,
                            advance_years=ref.wyear - r.wyear, capacity_change=r.gw / ref.gw - 1, gw=r.gw, ref_gw=ref.gw,
                            proven=(r.status == "optimal") and (ref.status == "optimal")))
    return pd.DataFrame(out)


@lru_cache(None)
def learning_pairs() -> pd.DataFrame:
    pairs = pd.read_csv(R / "analysis/new_cases/new_pairs.csv").set_index("run_id")
    cur = pd.read_csv(R / "analysis/new_cases/delta_curve.csv").set_index("run_id")
    sets = {105.546875: [("Reference learning", "fixed_b1_threshold_plus20-0000"), ("Faster learning", "new_c_learning-0000"),
                         ("Broader learning", "new_c_learning-0001")],
            150.0: [("Reference learning", "fixed_b1_delta150-0000"), ("Faster learning", "new_c_learning-0002"),
                    ("Broader learning", "new_c_learning-0003")]}
    rows = []
    for up, items in sets.items():
        for label, rid in items:
            src = pairs.loc[rid] if rid in pairs.index else cur.loc[rid]
            status = cur.loc[rid].status if rid in cur.index else ("time_limit" if src.mip_gap > 1e-3 else "optimal")
            d = next(R / base / rid for base in ("stage2_fixed", "stage4_fixed") if (R / base / rid).exists())
            rows.append(dict(uplift=up, setting=label, gw=float(src.ordered_gw), cost=float(src.final_unit_cost_usd_per_kw),
                             last_plant=last_plant_cost(d), npv=float(src.npv_billion), run_id=rid, status=status))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Fig. 6
@lru_cache(None)
def policy() -> dict:
    pol = pd.read_csv(R / "analysis/main_analysis/policy_frontiers.csv")
    sub = pd.read_csv(R / "analysis/main_analysis/substitute_timing.csv")
    cases = pd.read_csv(R / "report/cases.csv").set_index("id")
    pairs = pd.read_csv(R / "analysis/new_cases/new_pairs.csv").set_index("run_id")
    cur = pd.read_csv(R / "analysis/new_cases/delta_curve.csv").set_index("run_id")
    sets = {105.546875: [("P1_no_support", "new_e_policy_equal_delta-0000"), ("P0_48e", "fixed_b1_threshold_plus20-0000"),
                         ("P4_carbon190", "new_e_policy_equal_delta-0001"), ("P4b_48e_plus_carbon190", "new_e_policy_equal_delta-0002")],
            150.0: [("P1_no_support", "new_e_policy_equal_delta-0003"), ("P0_48e", "fixed_b1_delta150-0000"),
                    ("P4_carbon190", "new_e_policy_equal_delta-0004"), ("P4b_48e_plus_carbon190", "new_e_policy_equal_delta-0005")]}
    rows = []
    for up, items in sets.items():
        for p, rid in items:
            c = cases.loc[rid]
            my = float(pairs.loc[rid].mean_order_year) if rid in pairs.index else float(cur.loc[rid].mean_order_year)
            rows.append(dict(uplift=up, policy=p, label=POLICY_LABEL[p], gw=float(c.ordered_gw), npv=float(c.npv_billion),
                             mean_year=my, joint=bool(c.joint_passed),
                             joint_start=c.joint_start, joint_end=c.joint_end, first_failure=c.first_later_failure,
                             time_limit=c.plan_status == "time_limit", run_id=rid))
    equal = pd.DataFrame(rows)
    return dict(frontiers=pol, substitute=sub, equal=equal)


@lru_cache(None)
def support() -> dict:
    d = jload(R / "report/data.json")["queries"]
    S = pd.DataFrame(d["support"]["rows"]).set_index("case")
    A = pd.DataFrame(d["annual_orders"]["rows"])
    s3 = pd.read_csv(R / "stage3_l3/summary.csv").set_index("run_id")
    long = {}
    for run in sorted((R / "stage4_l3").glob("*")):
        if (run / "summary.json").exists():
            long[run.name] = jload(run / "summary.json")
    cases = [("low20_s2035", "l3_min_support-0000", "Low FOAK, system 20%, to 2035"),
             ("low15_s2035", "l3_min_support-0002", "Low FOAK, system 15%, to 2035"),
             ("s2040", "l3_min_support-0001", "Low FOAK, system 20%, to 2040"),
             ("high20_s2035", "l3_min_support-0003", "High FOAK, system 20%, to 2035")]
    paths = []
    for case, rid, label in cases:
        s = S.loc[case]
        a = A[A.id == rid].set_index("year").modules.reindex(range(2030, 2061), fill_value=0)
        lg = long.get(f"l3_min_support_long-{rid[-4:]}")
        win_start, win_end = int(s.joint_first_window_start), int(s.joint_first_window_end)
        failure = None if pd.isna(s.joint_first_failure_after_first_window) else int(s.joint_first_failure_after_first_window)
        if lg:
            # orders, window and first later year below two plants all from the long solve whose support bounds are reported
            pl = pd.read_csv(R / "stage4_l3" / f"l3_min_support_long-{rid[-4:]}" / "plants.csv")
            a = (pl.groupby("year").n_plants.sum() * 6).reindex(range(2030, 2061), fill_value=0)
            if lg.get("first_window_start"):
                win_start = int(lg["first_window_start"])
                win_end = win_start + 4
                after = [y for y in range(win_end + 1, 2061) if a[y] < 12]
                failure = after[0] if after else None
        paths.append(dict(case=case, run_id=rid, label=label, orders=a, delta=float(s.delta_usd_per_mwh),
                          sunset=int(s.sunset_year_original), win_start=win_start, win_end=win_end, failure=failure,
                          mip_gap=(lg or {}).get("mip_gap"),
                          obs_years=int(s.observation_years_after_first_joint_window),
                          net_lo=(lg["support_lower_bound_usd"] if lg else s.support_lower_bound_usd) / 1e9,
                          net_hi=(lg["support_at_incumbent_usd"] if lg else s.support_at_incumbent_usd) / 1e9))
    ten = [("Low FOAK, system 20%", "l3_min_support-0000", "l3_min_support_long-0000", "new_d_l3_ten_year-0000", None),
           ("Low FOAK, system 15%", "l3_min_support-0002", "l3_min_support_long-0002", "new_d_l3_ten_year-0001", "new_d_l3_ten_year_long-0000")]
    rows = []
    for label, r5, r5l, r10, r10l in ten:
        for years, rid, rlong in [(5, r5, r5l), (10, r10, r10l)]:
            r = s3.loc[rid]
            lo, hi = r.support_lower_bound_usd / 1e9, r.support_at_incumbent_usd / 1e9
            if rlong and rlong in long:
                L = long[rlong]
                lo, hi = max(lo, L["support_lower_bound_usd"] / 1e9), min(hi, L["support_at_incumbent_usd"] / 1e9)
            rows.append(dict(background=label, years=years, lo=lo, hi=hi, run_id=rid, long=rlong))
    return dict(paths=paths, five_ten=pd.DataFrame(rows))


@lru_cache(None)
def l3_matrix() -> pd.DataFrame:
    cases = pd.read_csv(R / "report/cases.csv")
    x = cases[cases.family == "frontier_l3"].copy()
    out = []
    for r in x.itertuples(index=False):
        lo, hi, proven, refined = r.lower, r.upper, bool(r.bracket_proven), False
        b = R / "refine_l3" / r.id / "bracket.json"
        if b.exists():
            j = jload(b)
            if j.get("status") == "completed":
                lo, hi, proven, refined = j["uplift_below_usd_per_mwh"], j["required_uplift_usd_per_mwh"], bool(j["bracket_proven"]), True
        out.append(dict(id=r.id, learning=r.learning, tier=r.cost_tier, sunset=int(r.support_sunset), lower=lo, upper=hi,
                        proven=proven, refined=refined))
    return pd.DataFrame(out)
