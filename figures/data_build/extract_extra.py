"""Source Data for the panels added by the figure system (run after extract.py).

Fig3b_cost_stack_by_experience  new-plant cost by cost category along the reference component curve
Fig6a_plan_positions            each plan of Fig. 6 placed on its own cost curve (last-plant cost)
Fig6a_cost_curves               the cost curves drawn behind those plans
Fig2a_site_hexbin               plant positions of usable sites binned on a hexagonal grid (the map layer)

Read-only, like extract.py: costs come from the model's cost-curve functions through figdata.py, plans from the
frozen 25d results. Every derived value is checked against an independent number already in the Source Data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import extract as X
import figdata as F

R, OUT = X.R, X.OUT
LOW, HIGH = X.LOW, X.HIGH
NUM: dict = {}


def sd(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


def fig3b_stack():
    st = F.cost_stack()
    comp = sd("Fig3b_cost_composition")
    v = {(r.bucket, r.category): r.usd_per_kw for r in comp.itertuples()}
    first = st.iloc[0]
    assert int(first.plant) == 1
    # the learning groups at the first plant reproduce the first-plant composition
    assert abs(first.factory - v[("factory", "learning")]) < 0.05, (first.factory, v[("factory", "learning")])
    assert abs(first.onsite - v[("onsite", "learning")]) < 0.05, (first.onsite, v[("onsite", "learning")])
    fixed_parts = {"contingency": v[("onsite", "contingency")], "indirect_services": v[("onsite", "indirect")],
                   "other_recurring": v[("onsite", "constant")]}
    assert abs(first.fixed - sum(fixed_parts.values())) < 0.05, (first.fixed, sum(fixed_parts.values()))
    # the items that do not learn cost the same on every plant
    assert st.fixed.max() - st.fixed.min() < 1e-6
    df = pd.DataFrame({"plant": st.plant, "cum_gw": st.cum_gw, "factory_learning": st.factory, "site_learning": st.onsite})
    for k, val in fixed_parts.items():
        df[k] = val
    df["total"] = st.total
    assert np.allclose(df[["factory_learning", "site_learning", *fixed_parts]].sum(axis=1), df.total, atol=0.05)
    # cross-check against the published curve at 100 GW (plant 217)
    c100 = float(sd("Fig3d_learning_representations").set_index("representation")
                 .loc["Component, reference rates", "new_plant_cost_100gw_usd_per_kw"])
    p217 = df.set_index("plant").total.get(217)
    if p217 is not None:
        assert abs(p217 - c100) < 0.5, (p217, c100)
    X.put("Fig3b_cost_stack_by_experience", df)
    NUM["stack_first_plant"] = float(df.total.iloc[0])
    NUM["stack_nonlearning_share_first"] = sum(fixed_parts.values()) / float(df.total.iloc[0])


LEVERS = [  # the same runs as extract.fig6
    ("Demand and land", "Half of unannounced load", "../supplement_unannounced_2026-11-24/plans/u_plans-0000",
     "../supplement_unannounced_2026-11-24/plans/u_plans-0001", "reference"),
    ("Demand and land", "All unannounced load", "../supplement_unannounced_2026-11-24/plans/u_plans-0002",
     "../supplement_unannounced_2026-11-24/plans/u_plans-0003", "reference"),
    ("Demand and land", "Renewal always open", "stage2_fixed/new_a_window_open-0000", "stage2_fixed/new_a_window_open-0001", "reference"),
    ("Demand and land", "Purchase windows 2 years longer", "stage4_fixed/new_a2_window_extend-0000", "stage4_fixed/new_a2_window_extend-0001", "reference"),
    ("Demand and land", "Plant positions x100", "stage4_fixed/new_b2_slots_relaxed-0000", "stage4_fixed/new_b2_slots_relaxed-0001", "reference"),
    ("Demand and land", "Plant positions halved", "stage4_fixed/new_b3_slots_halved-0000", "stage4_fixed/new_b3_slots_halved-0001", "reference"),
    ("Timing and supply", "Strict siting screen", "stage2_fixed/new_b_siting_s8-0000", "stage2_fixed/new_b_siting_s8-0001", "reference"),
    ("Timing and supply", "Sites ready 3 years later", "stage5_anchors/new_h_site_shift3-0000", "stage5_anchors/new_h_site_shift3-0001", "reference"),
    ("Timing and supply", "Faster manufacturing ramp", "stage2_fixed/fixed_b1_threshold_plus20-0005", "stage2_fixed/fixed_b1_delta150-0005", "reference"),
    ("Learning", "Faster learning", "stage2_fixed/new_c_learning-0000", "stage2_fixed/new_c_learning-0002", "faster"),
    ("Learning", "Broader learning coverage", "stage2_fixed/new_c_learning-0001", "stage2_fixed/new_c_learning-0003", "broader"),
    ("Policy", "No support", "stage2_fixed/new_e_policy_equal_delta-0000", "stage2_fixed/new_e_policy_equal_delta-0003", "reference"),
    ("Policy", "Extended ITC", "stage5_anchors/new_g_policy_p2_equal_delta-0000", "stage5_anchors/new_g_policy_p2_equal_delta-0001", "reference"),
    ("Policy", "Carbon price instead of ITC", "stage2_fixed/new_e_policy_equal_delta-0001", "stage2_fixed/new_e_policy_equal_delta-0004", "reference"),
    ("Policy", "ITC plus carbon price", "stage2_fixed/new_e_policy_equal_delta-0002", "stage2_fixed/new_e_policy_equal_delta-0005", "reference"),
]
REF = ("Reference", "Reference", "stage2_fixed/fixed_b1_threshold_plus20-0000", "stage2_fixed/fixed_b1_delta150-0000", "reference")
CURVES = {"reference": "Component, reference rates", "faster": "Component, rates ×2 / ×3",
          "broader": "Contingency + indirects learn", "system_10": "System learning 10%"}


def _dir(rel: str) -> Path:
    d = R / rel
    if not d.exists():
        d = Path(str(d).replace("stage2_fixed", "stage4_fixed"))
    assert d.exists(), d
    return d


def fig6a():
    single = sd("Fig6_single_changes")
    rows = []
    for grp, change, lo, hi, curve in [REF] + LEVERS:
        for level, rel in ((LOW, lo), (HIGH, hi)):
            d = _dir(rel)
            s = X.summ(d)
            gw = float(s["total_modules"] or 0) * F.MODULE_MW / 1000
            plants = int(round(gw / (F.PLANT_MW / 1000)))
            last = F.last_plant_cost(d) if plants > 0 else np.nan
            chk = single[(single.change == change) & (single.additional_revenue == round(level, 1))]
            assert len(chk) == 1 and abs(float(chk.ordered_gw.iloc[0]) - gw) < 1e-6, (change, level)
            rows.append(dict(group=grp, change=change, additional_revenue=round(level, 1), plants=plants, ordered_gw=gw,
                             last_plant_cost_usd_per_kw=last, curve=curve, time_limited=s["status"] == "time_limit"))
    # the reference revenue ladder of Fig. 4 (component learning, reference ITC)
    for r in sd("Fig4c_last_plant").itertuples():
        rows.append(dict(group="Revenue ladder", change=f"Additional revenue {r.additional_revenue:g}",
                         additional_revenue=r.additional_revenue, plants=int(r.plants), ordered_gw=r.cumulative_gw,
                         last_plant_cost_usd_per_kw=r.last_plant_cost, curve="reference",
                         time_limited=r.additional_revenue == 150.0))
    df = pd.DataFrame(rows)
    # plans on the reference curve: the last-plant cost must equal the reference ladder's cost at the same plant count
    ladder = df[df.group == "Revenue ladder"].set_index("plants").last_plant_cost_usd_per_kw
    for r in df[(df.curve == "reference") & (df.group != "Revenue ladder")].itertuples():
        if r.plants in ladder.index:
            assert abs(ladder[r.plants] - r.last_plant_cost_usd_per_kw) < 0.01, (r.change, r.plants)
    X.put("Fig6a_plan_positions", df)
    cur = sd("ED4_learning_curves")
    out = []
    for key, rep in CURVES.items():
        c = cur[cur.representation == rep].sort_values("plant")
        assert len(c) > 10, rep
        out.append(pd.DataFrame({"curve": key, "plant": c.plant, "cum_gw": c.cum_gwe, "plant_cost_usd_per_kw": c.plant_cost_usd_per_kw}))
    curves = pd.concat(out, ignore_index=True)
    X.put("Fig6a_cost_curves", curves)
    foak = float(curves[(curves.curve == "reference") & (curves.plant == 1)].plant_cost_usd_per_kw.iloc[0])
    NUM["fig6a_reduction_by_plan"] = {f"{r.change}|{r.additional_revenue}": 1 - r.last_plant_cost_usd_per_kw / foak
                                      for r in df.itertuples() if r.plants > 0}


def fig2a_hex(size_m: float = 27_000.0):
    """Pointy-top hexagons of circumradius size_m on the Albers grid; plant positions and sites summed per hexagon."""
    u = sd("Fig2a_usable_sites")
    x, y = u.x_m.to_numpy(), u.y_m.to_numpy()
    q = (np.sqrt(3) / 3 * x - y / 3) / size_m
    r = (2 / 3 * y) / size_m
    # cube rounding
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_y = ~fix_x & (dy > dz)
    rx = np.where(fix_x, -ry - rz, rx)
    ry = np.where(fix_y, -rx - rz, ry)
    rz = np.where(~fix_x & ~fix_y, -rx - ry, rz)
    u = u.assign(q=rx.astype(int), r=rz.astype(int))
    g = u.groupby(["q", "r"]).agg(plant_positions=("plant_positions", "sum"), usable_sites=("plant_positions", "size")).reset_index()
    g["x_m"] = size_m * np.sqrt(3) * (g.q + g.r / 2)
    g["y_m"] = size_m * 1.5 * g.r
    g["hex_radius_m"] = size_m
    assert int(g.plant_positions.sum()) == int(u.plant_positions.sum()) == 26596
    assert int(g.usable_sites.sum()) == 8249
    X.put("Fig2a_site_hexbin", g[["x_m", "y_m", "hex_radius_m", "usable_sites", "plant_positions"]])
    NUM["hex_count"] = len(g)


if __name__ == "__main__":
    for f in (fig3b_stack, fig6a, fig2a_hex):
        f()
        print("done", f.__name__, flush=True)
    (OUT.parent / "numbers_extra.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(len(NUM), "extra numbers")
