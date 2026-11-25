"""Figure data for Fig. 2a and Extended Data Fig. 3c (run after extract.py).

Fig2a_demand_locations   candidate load merged by map location: 549 demand clusters sit on 452 distinct
                         coordinates (56 locations stack several clusters and hold 44 % of the load), so the map draws
                         one circle per location instead of concentric rings
ED3c_private_wire_gw     candidate load within private-wire reach by region, in GW (share x candidate load), so the
                         small regions show their absolute base

Read-only, like extract.py; every derived table is checked against the Source Data it comes from.
"""
from __future__ import annotations

import pandas as pd

import extract as X

OUT = X.OUT
CANDIDATE_GW = 92.7934
PRIVATE_WIRE_GW = 18.0                          # as the article reports: private wires within 15 km could serve 18.0 GW


def sd(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


def fig2a_locations():
    clu = sd("Fig2a_demand_clusters")
    g = (clu.groupby(["x_m", "y_m"]).candidate_load_mw.agg(candidate_load_mw="sum", demand_clusters="size")
         .reset_index().sort_values("candidate_load_mw", ascending=False))
    assert len(clu) == 549 and len(g) == 452, (len(clu), len(g))
    assert abs(g.candidate_load_mw.sum() / 1000 - CANDIDATE_GW) < 0.05
    X.put("Fig2a_demand_locations", g)


def ed3c_private_wire():
    reg = sd("Fig2b_regions")
    df = pd.DataFrame({"region": reg.region, "candidate_load_gw": reg.candidate_load_gw,
                       "private_wire_gw": reg.private_wire_share * reg.candidate_load_gw,
                       "private_wire_share": reg.private_wire_share})
    assert abs(round(df.private_wire_gw.sum(), 1) - PRIVATE_WIRE_GW) < 0.05, df.private_wire_gw.sum()
    X.put("ED3c_private_wire_gw", df)


if __name__ == "__main__":
    for f in (fig2a_locations, ed3c_private_wire):
        f()
        print("done", f.__name__, flush=True)
