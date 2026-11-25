"""Write the figure data for every figure from the frozen 25d results, and the key numbers the article cites.

Reads <results>/rerun_25d_2026-10-22 and the 25d inputs through figdata.py (read-only, with its consistency asserts).
Output: figures/data/source_data/*.csv (English column names, no internal case identifiers) and
figures/data/numbers.json (the key numbers, each with its source).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figdata as F  # noqa: E402

R = F.R
OUT = HERE.parent / "data/source_data"
OUT.mkdir(parents=True, exist_ok=True)
NUM: dict = {}
LOW, HIGH = 105.546875, 150.0
ITC_REF = {2030: 0.30, 2031: 0.30, 2032: 0.30, 2033: 0.30, 2034: 0.225, 2035: 0.15}
YEARS = list(range(2030, 2061))


def put(name, df):
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")


def num(key, value, source):
    NUM[key] = dict(value=value if not isinstance(value, (np.floating, np.integer)) else value.item(), source=source)


def annual(plan_dir: Path) -> pd.Series:
    p = pd.read_csv(plan_dir / "plants.csv")
    return p.groupby("year").n_plants.sum().reindex(YEARS, fill_value=0)


def summ(plan_dir: Path) -> dict:
    return json.loads((plan_dir / "summary.json").read_text())


# ------------------------------------------------------------------------------------------ Fig. 2 national order book
def fig2():
    sp = F.spatial()
    d = F.demand()
    fu = d["funnel"]
    put("Fig2a_states", pd.DataFrame())  # placeholder replaced below by GeoJSON
    sp["states"][["STUSPS", "geometry"]].simplify(2000).to_file(OUT / "Fig2a_states.geojson", driver="GeoJSON")
    (OUT / "Fig2a_states.csv").unlink()
    c = sp["candidates"][["x", "y"]].rename(columns={"x": "x_m", "y": "y_m"})
    put("Fig2a_candidate_points", c.round(0))
    u = sp["usable"].drop(columns=["region"]).rename(columns={"x": "x_m", "y": "y_m", "plants": "plant_positions", "earliest": "earliest_order_year",
                                     "group": "region"})
    u["region"] = u.region.map(F.REGION_LABEL)
    put("Fig2a_usable_sites", u[["x_m", "y_m", "region", "plant_positions", "earliest_order_year", "private_wire"]].round(0))
    cl = sp["clusters"].rename(columns={"x": "x_m", "y": "y_m"})
    put("Fig2a_demand_clusters", cl[["x_m", "y_m", "mw"]].rename(columns={"mw": "candidate_load_mw"}).round(1))
    reg = sp["regions"][["label", "demand_gw", "sites", "slots", "ratio", "earliest", "private_wire_share"]].rename(
        columns={"label": "region", "demand_gw": "candidate_load_gw", "sites": "usable_sites", "slots": "plant_positions",
                 "ratio": "position_capacity_to_load", "earliest": "earliest_order_year"})
    put("Fig2b_regions", reg)
    funnel = pd.DataFrame([
        ("National expected load, 2050", fu["national"]), ("Operating load", -fu["existing"]),
        ("Unannounced load", -fu["unannounced"]), ("Outside study scope", -fu["other"]),
        ("Candidate load", fu["pool"]), ("Reachable in first-purchase window", fu["green"]),
        ("Reachable only at renewal", fu["recontract"]), ("No supply region", fu["no_supply"])],
        columns=["stage", "gw"])
    put("Fig2c_demand_flow", funnel)
    m = sp["meta"]
    n_early = int((sp["usable"].earliest < 2033).sum())
    pos_early = int(sp["usable"].loc[sp["usable"].earliest < 2033, "plants"].sum())
    open_sched = sp["usable"].groupby("earliest").plants.sum().rename("plant_positions").reset_index().rename(
        columns={"earliest": "earliest_order_year"})
    put("Fig4a_site_openings", open_sched)
    siting = pd.DataFrame([("Candidate points", m["n_candidate"]), ("Usable sites", m["n_usable"]),
                           ("Plant positions (six-module plants)", m["n_slots"])], columns=["stage", "count"])
    put("Fig2d_siting_flow", siting)
    for k, v in [("national_gw", fu["national"]), ("existing_gw", fu["existing"]), ("unannounced_gw", fu["unannounced"]),
                 ("other_gw", fu["other"]), ("candidate_gw", fu["pool"]), ("first_purchase_gw", fu["green"]),
                 ("renewal_only_gw", fu["recontract"]), ("renewal_only_share", fu["recontract"] / fu["pool"])]:
        num(k, v, "funnel.csv (fixed revenue plan)")
    num("segments", m["n_segments"], "build_segments")
    for k in ("n_candidate", "n_usable", "n_slots", "n_pools", "pool_gw"):
        num(k, m[k], "site_plants / colo_pools")
    num("min_position_ratio", float(sp["regions"].ratio.min()), "regions")
    num("min_position_ratio_region", sp["regions"].loc[sp["regions"].ratio.idxmin(), "label"], "regions")
    num("early_sites", n_early, "usable sites with earliest order year < 2033")
    num("early_positions", pos_early, "plant positions at those sites")


# ------------------------------------------------------------------------------------------ Fig. 3 learning and the gap
def fig3():
    L = F.learning()
    pc = pd.read_csv(R / "analysis/learning/price_curves.csv")
    keep = pc[(pc.basis == "plant_bus") & (pc.case.isin(["L0_component_base", "L5_system_10pct"]))]
    lab = {"wacc7_20y_tail": "No investment credit", "wacc7_20y_tail_itc30": "30% investment credit",
           "wacc5_30y_itc30": "Credit, 5% capital cost, 30-year contract", "wacc5_30y": "5% capital cost, 30-year contract"}
    keep = keep.assign(learning=keep.case.map({"L0_component_base": "Component learning",
                                               "L5_system_10pct": "System learning 10%"}),
                       condition=keep.variant.map(lab))
    put("Fig3a_breakeven_price", keep[["learning", "condition", "plant", "cum_gwe", "plant_cost_usd_per_kw",
                                       "price_usd_per_mwh"]])
    ps = pd.read_csv(R / "analysis/learning/prices_at_scale.csv")
    ps = ps[(ps.basis == "plant_bus") & (ps.case.isin(["L0_component_base", "L5_system_10pct"]))]
    ps = ps.assign(learning=ps.case.map({"L0_component_base": "Component learning", "L5_system_10pct": "System learning 10%"}),
                   condition=ps.variant.map(lab))
    put("Fig3a_limits", ps[["learning", "condition", "price_foak", "price_at_100_gwe", "limit_price_infinite_volume"]])
    meta = json.loads((R / "analysis/learning/run_meta.json").read_text())
    p50, p90 = meta["wtp_levels"]["DC p50 at arrival"], meta["wtp_levels"]["DC p90 at arrival"]
    put("Fig3a_buyer_price", pd.DataFrame([dict(statistic="median", usd_per_mwh=p50), dict(statistic="90th percentile", usd_per_mwh=p90)]))
    base = ps[ps.case == "L0_component_base"].set_index("variant")
    for v, k in [("wacc7_20y_tail", "noitc"), ("wacc7_20y_tail_itc30", "itc"), ("wacc5_30y_itc30", "itc_cheap")]:
        num(f"price_foak_{k}", base.loc[v, "price_foak"], "prices_at_scale.csv")
        num(f"price_100_{k}", base.loc[v, "price_at_100_gwe"], "prices_at_scale.csv")
        num(f"price_inf_{k}", base.loc[v, "limit_price_infinite_volume"], "prices_at_scale.csv")
    s10 = ps[ps.case == "L5_system_10pct"].set_index("variant")
    num("price_100_itc_sys10", s10.loc["wacc7_20y_tail_itc30", "price_at_100_gwe"], "prices_at_scale.csv")
    num("buyer_p50", p50, "run_meta.json")
    num("buyer_p90", p90, "run_meta.json")
    # cost composition of the first plant
    dc = L["decomp"]
    put("Fig3b_cost_composition", dc)
    # effective learning rate
    eff = L["eff"]
    e0 = eff[eff.case == "L0_component_base"][["actual_cumulative_gwe", "forward_doubling_lr", "average_since_foak_lr",
                                               "plant_cost_usd_per_kw", "reduction_since_foak"]]
    put("Fig3c_effective_learning_rate", e0)
    num("eff_lr_first", float(e0.forward_doubling_lr.iloc[0]), "effective_learning_rates.csv")
    near = e0.iloc[(e0.actual_cumulative_gwe - 100).abs().argmin()]
    num("eff_lr_100", float(near.forward_doubling_lr), "effective_learning_rates.csv")
    num("eff_lr_avg_100", float(near.average_since_foak_lr), "effective_learning_rates.csv")
    num("cost_reduction_100", float(near.reduction_since_foak), "effective_learning_rates.csv")
    # learning representations: cost at 100 GW and floor
    pts = L["points"].copy()
    foak = float(L["curves"].query("case == 'L0_component_base' and plant == 1").plant_cost_usd_per_kw.iloc[0])
    pts["reduction_at_100gw"] = 1 - pts.cost_100gw / foak
    pts["family"] = np.where(pts.case.str.startswith("L5"), "System learning", "Component-based")
    put("Fig3d_learning_representations", pts[["label", "family", "cost_100gw", "floor", "reduction_at_100gw"]].rename(
        columns={"label": "representation", "cost_100gw": "new_plant_cost_100gw_usd_per_kw", "floor": "cost_floor_usd_per_kw"}))
    num("foak_usd_per_kw", foak, "learning curves")
    bu = pts[pts.family == "Component-based"]
    num("bottom_up_reduction_range", [float(bu.reduction_at_100gw.min()), float(bu.reduction_at_100gw.max())], "learning points")
    for c in ["L0_component_base", "L1_rates_high", "L2b_contingency_and_indirects", "L5_system_10pct", "L5_system_15pct",
              "L5_system_20pct", "L4_two_bucket_fleet"]:
        r = pts.set_index("case").loc[c]
        num(f"cost100_{c}", float(r.cost_100gw), "learning points")
        num(f"floor_{c}", float(r.floor), "learning points")
    rl = pd.read_csv(R / "analysis/learning/required_learning_rates.csv")
    r85 = rl[(rl.variant == "wacc7_20y_tail") & (rl.target_price == 85.0) & (rl.cumulative_gwe == 100.0)].required_lr.iloc[0]
    num("required_system_lr_85_at_100", float(r85), "required_learning_rates.csv (system curve, floor share 0.2)")
    # what moves the entry requirement (mid cost, component learning, ITC, coordinated deployment)
    o = F.oat(full=True)
    o = o[o.background.str.contains("B1|b1|frontier_oat", regex=True) | True]
    put("Fig3e_entry_levers_raw", o)
    heat = L["heat"].copy()
    heat["learning"] = heat.learning.map(F.HEAT_LEARNING_LABEL)
    put("ED_entry_cost_learning_policy", heat.drop(columns=["id"]))
    ranked = L["ranked"]
    put("ED_component_ranking", ranked)


# ------------------------------------------------------------------------------------------ Fig. 4 two clocks and paths
def fig4():
    d = F.demand()
    t = d["timing"].copy()
    t["itc_rate"] = t.year.map(ITC_REF).fillna(0.0)
    put("Fig4a_procurement_and_factory", t.rename(columns={"green_mw": "first_purchase_mw", "recontract_mw": "renewal_mw",
                                                           "cap_plants": "factory_plants", "cap_gw": "factory_contract_gw"}))
    P = F.plans()
    rows, path = [], []
    for k, p in P.items():
        a = annual(p["dir"])
        lv = float(F.DELTA_SHOW[k]) if hasattr(F, "DELTA_SHOW") else float(k[:-1] if k.endswith(".55") else k)
        for y, n in a.items():
            rows.append(dict(additional_revenue=lv, order_year=y, plants=int(n), time_limited=p["time_limit"]))
        lr = p["learning"]
        for r in lr[lr.new_modules > 0].itertuples():
            path.append(dict(additional_revenue=lv, order_year=r.year, cumulative_gw=r.cum_gw, new_plant_cost=r.unit_cost,
                             in_service_gw=r.inservice_gw))
    orders = pd.DataFrame(rows)
    put("Fig4b_order_paths", orders)
    foak = float(F.learning()["curves"].query("case == 'L0_component_base' and plant == 1").plant_cost_usd_per_kw.iloc[0])
    floor = float(F.learning()["points"].set_index("case").loc["L0_component_base", "floor"])
    lp = []
    for k, p in P.items():
        lv = float(F.DELTA_SHOW[k]) if hasattr(F, "DELTA_SHOW") else float(k[:-1] if k.endswith(".55") else k)
        lp.append(dict(additional_revenue=lv, plants=int(round(p["gw"] / 0.462)), cumulative_gw=p["gw"], last_plant_cost=p["last_plant"],
                       realized_share=(foak - p["last_plant"]) / (foak - floor)))
    lpd = pd.DataFrame(lp)
    put("Fig4c_last_plant", lpd)
    for r in lpd.itertuples():
        num(f"realized_share|{r.additional_revenue}", r.realized_share, "last-plant cost on the reference curve")
    put("Fig4c_path_cost", pd.DataFrame(path))
    tot = orders.groupby("additional_revenue").plants.sum()
    pre = orders[orders.order_year < 2035].groupby("additional_revenue").plants.sum()
    late = orders[orders.order_year >= 2039].groupby("additional_revenue").plants.sum()
    num("plants_by_level", {str(k): int(v) for k, v in tot.items()}, "plants.csv along the revenue path")
    num("pre2035_by_level", {str(k): int(v) for k, v in pre.items()}, "plants.csv")
    num("post2039_by_level", {str(k): int(v) for k, v in late.items()}, "plants.csv")
    hi = P["150"]
    num("inservice_2040_high", float(hi["learning"].set_index("year").inservice_gw.get(2040, np.nan)), "learning.csv")
    num("mean_year_high", hi["mean_year"], "plants.csv")
    num("gw_high", hi["gw"], "summary"); num("gw_low", P["105.55"]["gw"], "summary")
    num("contracted_share_high", hi["share"], "funnel")
    num("last_plant_cost_low", P["105.55"]["last_plant"], "cost curve"); num("last_plant_cost_high", hi["last_plant"], "cost curve")
    # first-purchase opportunity vs factory
    tt = t.set_index("year")
    num("arrive_by_2033_gw", None, "see ED demand arrival")
    num("fp_2030_gw", float(tt.loc[2030, "green_mw"]) / 1000, "timing.csv")
    num("factory_2030_plants", int(tt.loc[2030, "cap_plants"]), "timing.csv")
    num("fp_2037_gw", float(tt.loc[2037, "green_mw"]) / 1000, "timing.csv")
    num("factory_2037_plants", int(tt.loc[2037, "cap_plants"]), "timing.csv")
    num("factory_2030_2034", [int(tt.loc[y, "cap_plants"]) for y in range(2030, 2035)], "timing.csv")


# ------------------------------------------------------------------------------------------ Fig. 5 policy
def fig5():
    sets = {"Reference ITC": "stage2_fixed/fixed_b1_threshold_plus20-0000", "Extended ITC": "stage5_anchors/new_g_policy_p2_equal_delta-0000",
            "Carbon price": "stage2_fixed/new_e_policy_equal_delta-0001", "No support": "stage2_fixed/new_e_policy_equal_delta-0000"}
    rows, info = [], []
    for lab, rel in sets.items():
        d = R / rel
        if not d.exists():
            d = R / rel.replace("stage2_fixed", "stage4_fixed")
        a = annual(d)
        s = summ(d)
        for y, n in a.items():
            rows.append(dict(policy=lab, order_year=y, plants=int(n)))
        info.append(dict(policy=lab, plants=int(a.sum()), ordered_gw=float(s["total_modules"]) * F.MODULE_MW / 1000,
                         public_support_pv_billion=float(s.get("public_support_pv_usd") or 0) / 1e9, status=s["status"],
                         mip_gap=s.get("mip_gap")))
    put("Fig5a_policy_paths", pd.DataFrame(rows))
    inf = pd.DataFrame(info)
    inf["support_pv_per_gw_billion"] = inf.public_support_pv_billion / inf.ordered_gw.replace(0, np.nan)
    put("Fig5a_policy_summary", inf)
    for r in inf.itertuples():
        num(f"policy_{r.policy}", dict(plants=r.plants, gw=r.ordered_gw, support_pv_bn=r.public_support_pv_billion,
                                      per_gw=r.support_pv_per_gw_billion), "summary.json")
    itc = pd.DataFrame([dict(policy="Reference ITC", order_year=y, itc_rate=ITC_REF.get(y, 0.0)) for y in YEARS] +
                       [dict(policy="Extended ITC", order_year=y, itc_rate=0.30 if y <= 2050 else 0.0) for y in YEARS])
    put("Fig5a_itc_schedule", itc)
    pol = F.policy()
    put("Fig5b_policy_entry", pol["frontiers"])
    put("ED_substitute_timing", pol["substitute"])
    S = F.support()
    rows = []
    for p in S["paths"]:
        for y, m in p["orders"].items():
            rows.append(dict(path=p["label"], additional_revenue=p["delta"], order_year=y, plants=m / 6, sunset=p["sunset"],
                             window_start=p["win_start"],
                             window_end=p["win_end"], first_lapse=p["failure"], net_support_low_bn=p["net_lo"],
                             net_support_high_bn=p["net_hi"], relative_gap=p.get("mip_gap")))
    put("Fig5c_minimum_support_paths", pd.DataFrame(rows))
    put("Fig5d_five_vs_ten_years", S["five_ten"].drop(columns=["run_id", "long"]))
    num("lapse_years", [p["failure"] for p in S["paths"]], "support paths")
    ft = S["five_ten"]
    inc = []
    for b, g in ft.groupby("background"):
        g = g.set_index("years")
        inc.append((g.loc[10, "lo"] / g.loc[5, "hi"] - 1, g.loc[10, "hi"] / g.loc[5, "lo"] - 1))
    num("ten_year_increase", inc, "five vs ten")


# ------------------------------------------------------------------------------------------ Fig. 6 what adds orders
def fig6():
    s2, s4, s5 = R / "stage2_fixed", R / "stage4_fixed", R / "stage5_anchors"
    su = R.parent / "supplement_unannounced_2026-11-24/plans"   # unannounced-load plans (same code as the 25d batch)
    levers = [
        ("Demand and land", "Half of unannounced load", su / "u_plans-0000", su / "u_plans-0001"),
        ("Demand and land", "All unannounced load", su / "u_plans-0002", su / "u_plans-0003"),
        ("Demand and land", "Renewal always open", s2 / "new_a_window_open-0000", s2 / "new_a_window_open-0001"),
        ("Demand and land", "Purchase windows 2 years longer", s4 / "new_a2_window_extend-0000", s4 / "new_a2_window_extend-0001"),
        ("Demand and land", "Plant positions x100", s4 / "new_b2_slots_relaxed-0000", s4 / "new_b2_slots_relaxed-0001"),
        ("Demand and land", "Plant positions halved", s4 / "new_b3_slots_halved-0000", s4 / "new_b3_slots_halved-0001"),
        ("Timing and supply", "Strict siting screen", s2 / "new_b_siting_s8-0000", s2 / "new_b_siting_s8-0001"),
        ("Timing and supply", "Sites ready 3 years later", s5 / "new_h_site_shift3-0000", s5 / "new_h_site_shift3-0001"),
        ("Timing and supply", "Faster manufacturing ramp", s2 / "fixed_b1_threshold_plus20-0005", s2 / "fixed_b1_delta150-0005"),
        ("Learning", "Faster learning", s2 / "new_c_learning-0000", s2 / "new_c_learning-0002"),
        ("Learning", "Broader learning coverage", s2 / "new_c_learning-0001", s2 / "new_c_learning-0003"),
        ("Policy", "No support", s2 / "new_e_policy_equal_delta-0000", s2 / "new_e_policy_equal_delta-0003"),
        ("Policy", "Extended ITC", s5 / "new_g_policy_p2_equal_delta-0000", s5 / "new_g_policy_p2_equal_delta-0001"),
        ("Policy", "Carbon price instead of ITC", s2 / "new_e_policy_equal_delta-0001", s2 / "new_e_policy_equal_delta-0004"),
        ("Policy", "ITC plus carbon price", s2 / "new_e_policy_equal_delta-0002", s2 / "new_e_policy_equal_delta-0005"),
    ]
    base = {LOW: s2 / "fixed_b1_threshold_plus20-0000", HIGH: s2 / "fixed_b1_delta150-0000"}
    rows = []
    for lev, (lo, hi) in [("Reference", (base[LOW], base[HIGH]))] + [(x[1], (x[2], x[3])) for x in levers]:
        grp = "Reference" if lev == "Reference" else next(x[0] for x in levers if x[1] == lev)
        for level, d in [(LOW, lo), (HIGH, hi)]:
            if not d.exists():
                d = Path(str(d).replace("stage2_fixed", "stage4_fixed"))
            s = summ(d)
            gw = float(s["total_modules"] or 0) * F.MODULE_MW / 1000
            p = pd.read_csv(d / "plants.csv")
            pre = int(p.loc[p.year < 2035, "n_plants"].sum())
            rows.append(dict(group=grp, change=lev, additional_revenue=round(level, 1), ordered_gw=gw,
                             plants=int(p.n_plants.sum()), plants_before_2035=pre,
                             time_limited=s["status"] == "time_limit", mip_gap=s.get("mip_gap")))
    df = pd.DataFrame(rows)
    put("Fig6_single_changes", df)
    for r in df.itertuples():
        num(f"lever|{r.change}|{r.additional_revenue}", dict(gw=r.ordered_gw, plants=r.plants, pre2035=r.plants_before_2035,
                                                             tl=r.time_limited), "summary.json")


# ------------------------------------------------------------------------------------------ Extended Data extras
def ed():
    import warnings
    warnings.filterwarnings("ignore")
    from smr_dc_learning.commercialization.config import load_config
    from smr_dc_learning.commercialization.demand import build_segments
    from smr_dc_learning.commercialization.inputs import load_inputs
    cfg = load_config()
    inp = load_inputs(F.ROOT, cfg)
    seg, _p, _m, _t = build_segments(inp, cfg)
    seg["region"] = seg.region.str.split(":").str[0].map(F.REGION_LABEL)
    seg["buyer"] = seg.buyer_class.map({"clean_buyer": "Clean-energy buyer", "standard": "Other buyer"}).fillna(seg.buyer_class)
    arr = seg.groupby(["arrival_year", "region"]).volume_mw.sum().reset_index()
    put("ED1_arrival_by_region", arr.rename(columns={"volume_mw": "candidate_load_mw"}))
    pr = seg[["region", "buyer", "arrival_year", "volume_mw", "price_level_usd_per_mwh"]]
    put("ED1_segments", pr.rename(columns={"volume_mw": "candidate_load_mw", "price_level_usd_per_mwh": "price_bin_usd_per_mwh"}))
    num("arrive_by_2033_gw", float(seg.loc[seg.arrival_year <= 2033, "volume_mw"].sum()) / 1000, "segments")
    num("candidate_gw_segments", float(seg.volume_mw.sum()) / 1000, "segments")
    num("buyer_classes", sorted(seg.buyer_class.unique().tolist()), "segments")
    s = pd.read_parquet(F.ROOT / "data/processed/integrated_grouped_2026-09-25d/smr_candidate_sites.parquet")
    keep = s[["x_albers", "y_albers", "site_class", "available__S2_screen_strict", "available__S8_all_constraints",
              "earliest_order_year", "state_gate_class"]].rename(columns={
        "x_albers": "x_m", "y_albers": "y_m", "available__S2_screen_strict": "reference_screen",
        "available__S8_all_constraints": "strict_screen"})
    # A screen keeps a point when the production land rule makes its land available (integrated.candidates.
    # resolve_scenario_land, as in runner.select_sites). The available__ flags cover only a point's own record, so they
    # miss the brownfield plants a screen keeps on their brownfield (S7) land record: 35 under the reference screen.
    from smr_dc_learning.integrated.candidates import resolve_scenario_land
    keep["reference_screen"] = resolve_scenario_land(s, "S2_screen_strict").land_available.to_numpy()
    keep["strict_screen"] = resolve_scenario_land(s, "S8_all_constraints").land_available.to_numpy()
    put("ED2_candidate_points_screens", keep)
    num("reference_screen_points", int(keep.reference_screen.sum()), "candidate sites")
    num("strict_screen_points", int(keep.strict_screen.sum()), "candidate sites")
    num("site_classes", keep.groupby("site_class").size().to_dict(), "candidate sites")
    put("ED3_regional_orders", F.regional_orders())
    put("ED9_manufacturing", F.manufacturing())
    put("ED10_continuity_matrix", F.l3_matrix())
    cv = F.learning()["curves"].copy()
    cv["representation"] = cv.case.map(F.LEARNING_LABEL)
    from smr_dc_learning.commercialization import costs
    foak = float(cv.query("case == 'L0_component_base' and plant == 1").plant_cost_usd_per_kw.iloc[0])
    sys20 = costs.system_lr_curve(foak, 0.20, 0.20, 6, "module")
    ref = cv[(cv.case == "L0_component_base") & (cv.variant == "wacc7_20y_tail")]
    add = pd.DataFrame(dict(basis="plant_bus", variant="wacc7_20y_tail", plant=ref.plant.values, cum_gwe=ref.cum_gwe.values,
                            plant_cost_usd_per_kw=[costs.plant_average_cost(sys20, int(n)) for n in ref.plant.values],
                            price_usd_per_mwh=np.nan, case_label="System learning 20%", representation="System learning 20%"))
    cv = pd.concat([cv.drop(columns=["case"]), add], ignore_index=True)
    put("ED4_learning_curves", cv.drop(columns=["case_label"]))
    # baseline price in each segment's arrival year (the quantity behind the median and 90th percentile in Fig. 3a)
    from smr_dc_learning.commercialization.assemble import order_years
    from smr_dc_learning.commercialization.policy import load_policy
    from smr_dc_learning.commercialization.wtp import wtp_table
    seg2, prices2 = build_segments(inp, cfg)[:2]
    w = wtp_table(seg2, prices2, cfg, load_policy(F.ROOT, cfg, inp.price_index, order_years(cfg)))
    w = w.merge(seg2[["segment_id", "arrival_year", "volume_mw"]], on="segment_id")
    at = w[w.year == w.arrival_year.clip(lower=int(w.year.min()))]
    put("ED1_baseline_price_at_arrival", at[["arrival_year", "volume_mw", "wtp_full"]].rename(
        columns={"volume_mw": "candidate_load_mw", "wtp_full": "baseline_price_usd_per_mwh"}))


# ------------------------------------------------------------------------------------------ public names, no internal IDs
BG = {"B1": "Mid-cost component learning", "B2": "Low-cost 20% system learning"}
LENS = {"platform": "Coordinated deployment", "market": "Sequential entry"}
POL = {"P1_no_support": "No support", "P0_48e": "Reference ITC", "P2_itc_extended": "Extended ITC", "P3_ptc": "PTC",
       "P4_carbon190": "Carbon price", "P4b_48e_plus_carbon190": "ITC + carbon price", "P6_loan_guarantee": "ITC + loan guarantee",
       "P5_clean_firm_premium": "Clean-firm premium"}
TIER = {"low": "Low-cost", "mid": "Mid-cost", "high": "High-cost", "very_low": "Very-low-cost"}


def sanitise():
    def rd(n):
        return pd.read_csv(OUT / f"{n}.csv")

    def frontier(df):
        out = pd.DataFrame({"background": df.family.map(BG), "decision_perspective": df.lens.map(LENS),
                            "policy": df.policy.map(POL), "entry_lower_usd_per_mwh": df.uplift_below,
                            "entry_upper_usd_per_mwh": df.required_uplift, "bracket_closed": df.bracket_proven})
        return out
    pe = rd("Fig5b_policy_entry")
    put("Fig5b_policy_entry", frontier(pe))
    st = rd("ED_substitute_timing")
    o = frontier(st)
    o["competing_clean_supply_year"] = st["wtp.cfe.available_year"]
    put("ED_substitute_timing", o)
    le = rd("Fig3e_entry_levers_raw")
    le = le.assign(background=le.background.map(BG).fillna(le.background)).drop(columns=["run_id", "zero_entry"])
    le = le.rename(columns={"lower": "entry_lower_usd_per_mwh", "upper": "entry_upper_usd_per_mwh",
                            "d_lo": "change_lower_usd_per_mwh", "d_hi": "change_upper_usd_per_mwh", "proven": "bracket_closed",
                            "label": "change", "group": "category"})
    put("Fig3e_entry_levers", le)
    (OUT / "Fig3e_entry_levers_raw.csv").unlink()
    h = rd("ED_entry_cost_learning_policy")
    h = h.assign(policy=h.policy.map(POL), cost_tier=h.cost_tier.map(TIER)).rename(
        columns={"lower": "entry_lower_usd_per_mwh", "upper": "entry_upper_usd_per_mwh", "bracket_proven": "bracket_closed"})
    put("ED_entry_cost_learning_policy", h)
    cr = rd("ED_component_ranking")
    cr = cr[["intervention_type", "component", "baseline_lr", "scenario_lr", "target_gwe", "saving_usd_per_kw",
             "infinite_volume_saving_usd_per_kw", "rank_within_intervention_type"]]
    put("ED_component_ranking", cr)
    m = rd("ED9_manufacturing")
    m = m.assign(base=m.base.map(BG), band=m.band.map({"threshold_plus20": "Near entry (entry + 20)", "delta150": "High revenue (150)"}))
    put("ED9_manufacturing", m.rename(columns={"base": "background", "band": "revenue_level", "delta": "additional_revenue",
                                                "growth": "factory_growth", "cap": "national_cap_multiplier",
                                                "proven": "both_solved_to_optimality"}))
    c = rd("ED10_continuity_matrix").drop(columns=["id"])
    c["learning"] = c.learning.map(F.HEAT_LEARNING_LABEL).fillna(c.learning)
    c["tier"] = c.tier.map(TIER)
    c = c.rename(columns={"tier": "first_plant_cost", "sunset": "support_ends", "lower": "lower_usd_per_mwh",
                          "upper": "upper_usd_per_mwh", "proven": "bracket_closed", "refined": "refined_search"})
    put("ED10_continuity_matrix", c)
    ro = rd("ED3_regional_orders")
    ro = ro.assign(group=ro.group.map(F.REGION_LABEL)).rename(columns={"group": "region", "n_plants": "plants",
                                                                         "uplift": "additional_revenue"})
    put("ED3_regional_orders", ro)
    # one name for one concept: "first-plant cost" everywhere, never FOAK
    ren = [("Re-signing always open", "Renewal always open"), ("No re-signing", "No renewal"), ("contractable_mw", "open_to_orders_mw"),
           ("Low FOAK, ", "Low first-plant cost, "), ("High FOAK, ", "High first-plant cost, "),
           ("Very low FOAK cost", "Very low first-plant cost"), ("FOAK premium", "first-plant premium")]
    for f in OUT.glob("*.csv"):
        txt = f.read_text()
        new = txt
        for o, n in ren:
            new = new.replace(o, n)
        if new != txt:
            f.write_text(new)
    # final guard: no internal identifiers anywhere in the public tables
    import re
    bad = r"FOAK|[Rr]e-sign|contractable|run_id|\bB[12]\b|\bP[0-6]b?_|frontier_|fixed_b|new_[a-h][0-9]?_|/home/|stage[1-5]|uplift|L[0-5]_|S[0-8]_"
    for f in OUT.glob("*.csv"):
        txt = f.read_text()
        hits = sorted(set(re.findall(bad, txt)))
        assert not hits, (f.name, hits)


if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6, ed, sanitise):
        f()
        print("done", f.__name__, flush=True)
    (HERE.parent / "data/numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(len(NUM), "numbers")
