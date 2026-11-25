"""Demand segments: region x buyer class x price bin x arrival year x kind."""
from __future__ import annotations

import numpy as np
import pandas as pd

from smr_dc_learning.commercialization.inputs import NON_CONUS, run_regions
from smr_dc_learning.commercialization.schema import SEGMENT_COLUMNS

ISO_REGION = {"ERCO": "ERCOT", "PJM": "PJM", "CISO": "CAISO", "MISO": "MISO", "SWPP": "SPP", "NYIS": "NYISO", "ISNE": "ISONE"}
GATES = {"all": [], "model_eligible": ["model_eligible"], "evidence_allowed": ["model_eligible", "evidence_class_allowed"],
         "smr_candidate": ["is_smr_candidate"]}
DROPS = ("non_conus_mw", "ineligible_mw", "unassigned_ba_mw", "small_segments_mw")
INCREMENT_COLUMNS = ["cluster_id", "region", "buyer_class", "kind", "year", "mw", "base_price", "outside_price", "colo_flag", "wholesale"]
MEMBER_COLUMNS = ["segment_id", "cluster_id", "mw", "colo_mw"]


def _eligible(df: pd.DataFrame, rule: str) -> pd.Series:
    return df[GATES[rule]].fillna(False).astype(bool).all(axis=1)


def _most(regions, count):
    """The region with the most usable sites under ``count`` (ties by name); None when none has a site."""
    ranked = sorted((-count(r), r) for r in set(regions) if count(r) > 0)
    return ranked[0][1] if ranked else None


def _assign_unknown_ba(df: pd.DataFrame, usable: pd.DataFrame, rule: str) -> pd.Series:
    """Region of every row; a non-ISO ``:UNKNOWN`` row gets a BA region, or None when the rule cannot place it.

    assign_candidates tries the row's input-build candidate BAs: the same-prefix candidate with the most usable sites in the row's state,
    then anywhere (BA pools are national keys, so El Paso load reaches the New Mexico sites of EPE), then an ISO candidate as its
    ISO region; it falls back to the same-prefix BA with the most usable sites in the state. exclude places none."""
    unknown = df.region.str.endswith(":UNKNOWN")
    if rule == "exclude" or not unknown.any():
        return df.region.where(~unknown, None)
    us = usable[~usable.region.str.endswith(":UNKNOWN")]
    n_state, n_all = us.groupby(["region", "state"]).size().to_dict(), us.region.value_counts().to_dict()

    def place(region: str, state: str, candidates: str):
        prefix = region.split(":")[0]
        in_state, anywhere = (lambda r: n_state.get((r, state), 0)), (lambda r: n_all.get(r, 0))
        cands = [c for c in candidates.split("|") if c]
        own, iso = [f"{prefix}:{c}" for c in cands], [ISO_REGION[c] for c in cands if c in ISO_REGION]
        return (_most(own, in_state) or _most(own, anywhere) or _most(iso, in_state) or _most(iso, anywhere)
                or _most([r for r in n_all if r.startswith(prefix + ":")], in_state))

    keys = list(zip(df.region[unknown], df.state[unknown].fillna(""), df.candidate_balancing_authorities[unknown].fillna("")))
    placed = {k: place(*k) for k in set(keys)}
    out = df.region.copy()
    out[unknown] = [placed[k] for k in keys]
    return out


def increments(anchor: pd.DataFrame, usable_sites: pd.DataFrame, t1_clusters, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Persistent load increments of the kept rows, and their tally: the gross increments of every row before the gates
    (announced_mw, unannounced_mw of the whole residual before demand.unannounced_share, existing_turnover_mw) and the MW of
    the kept-kind increments dropped at each gate (DROPS)."""
    d = cfg["demand"]
    df = anchor.copy()
    df["region"] = run_regions(df.region, cfg)
    conus = ~df.region.str.startswith(NON_CONUS)
    df.loc[conus, "region"] = _assign_unknown_ba(df[conus], usable_sites, d["unknown_ba"])
    df["drop"] = np.select([~conus, ~_eligible(df, d["eligibility"]), df.region.isna()], list(DROPS[:3]), "")
    df["buyer_class"] = np.where(df.tier.isin(d["clean_buyer_tiers"]), "clean_buyer", "other")
    # prices of every placed CONUS row, so that the eligibility gate does not move the LMP fills of the rows it keeps; non-ISO
    # LMPs are the input build's neighbouring ISO hub series: filled from the row's series, then its region, ISO area and the nation
    lmp = df.lmp_mean_usd_per_mwh.astype(float).where(conus & df.region.notna())
    prefix = df.region.str.split(":").str[0]
    lmp = (lmp.fillna(lmp.groupby(df.series_id).transform("first")).fillna(lmp.groupby(df.region).transform("median"))
           .fillna(lmp.groupby(prefix).transform("median")).fillna(lmp.median()))
    iso = df.outside_price_basis.eq("lmp_plus_adders")
    if d["capacity_value_mode"] == "uniform":   # sensitivity: one avoided capacity value in every region, ISO or not
        capacity = np.full(len(df), float(d["noniso_capacity_value_usd_per_mwh"]))
    else:   # as_built: the input build's ISO adders (PJM 13.8, ISONE 4.1, the other ISOs 0); its retail-basis rows carry none
        capacity = np.where(iso, df.capacity_adder_usd_per_mwh.astype(float).fillna(0.0), float(d["noniso_capacity_value_usd_per_mwh"]))
    # the buyer's own grid delivery cost: the input row value (every ISO row: 8, or 8.23 in ERCOT), else a fixed value; it does not
    # follow delivery.grid.adder_usd_per_mwh, the seller-side cost of an SMR delivering over the grid
    delivery = df.delivery_adder_usd_per_mwh.astype(float)
    delivery = delivery.where(delivery > 0, float(d["reference_delivery_adder_usd_per_mwh"]))
    reference = lmp + delivery + capacity
    df["outside_price"] = df.outside_price_usd_per_mwh.astype(float)
    # as_built: the input build's price; its ISO rows (LMP + delivery + capacity adder) follow capacity_value_mode like the wholesale basis
    own = reference.where(iso, df.outside_price)
    df["base_price"] = {"wholesale_plus_adders": reference, "as_built": own,
                        "retail": df.retail_industrial_usd_per_mwh.astype(float).fillna(own)}[d["reference_price_basis"]]
    df["wholesale"] = lmp + capacity
    df = df.sort_values(["cluster_id", "year"])
    first = int(d["arrival_first_year"])
    out, tally = [], {}
    for kind, level, share in (("announced", df.demand_pipeline_expected_mw.astype(float).clip(lower=0.0), 1.0),
                               ("unannounced", df.demand_unannounced_mw.astype(float), float(d["unannounced_share"]))):
        # count load only once it persists: lower envelope of this and all later years (df is sorted by cluster, year)
        persistent = level.iloc[::-1].groupby(df.cluster_id.iloc[::-1]).cummin().iloc[::-1]
        inc = persistent.groupby(df.cluster_id).diff().clip(lower=0.0).fillna(0.0)
        tally[f"{kind}_mw"] = float(inc[df.year >= first].sum())
        part = df.assign(mw=inc.values * share, kind=kind)
        out.append(part[(part.year >= first) & (part.mw > 0)])
    rate, tally["existing_turnover_mw"] = float(d["existing_turnover_per_year"]), 0.0
    if rate > 0:
        stock = df.sort_values("year").groupby("cluster_id").first()
        start = int(d["existing_turnover_start_year"])
        years = [y for y in sorted(df.year.unique()) if y >= start]
        ex = []
        for k, y in enumerate(years):
            share = min(rate, 1.0 - rate * k)
            if share <= 1e-12:
                break
            ex.append(stock.assign(year=y, mw=stock.demand_existing_mw * share, kind="existing").reset_index())
        if ex:
            ex = pd.concat(ex)
            ex = ex[ex.mw > 0]
            tally["existing_turnover_mw"] = float(ex.mw.sum())
            out.append(ex)
    res = pd.concat(out, ignore_index=True)
    res["colo_flag"] = res.cluster_id.isin(t1_clusters) & (res.kind == "announced")
    dropped = res.groupby("drop").mw.sum()
    tally.update({k: float(dropped.get(k, 0.0)) for k in DROPS[:3]})
    return res.loc[res["drop"] == "", INCREMENT_COLUMNS].reset_index(drop=True), tally


def build_segments(inp, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Segments, their price paths, their members (MEMBER_COLUMNS: each cluster's increment MW and colo-flagged MW per
    segment, which colo.build_pools needs) and the demand tally of increments (increments, plus small_segments_mw), in
    the unit of volume_mw."""
    d, h = cfg["demand"], cfg["horizon"]
    inc, tally = increments(inp.anchor_demand, inp.usable_sites, inp.t1_clusters, cfg)
    w = float(d["price_bin_usd_per_mwh"])
    inc["price_bin"] = np.floor(inc.base_price / w) * w
    inc["arrival_year"] = inc.year              # annual arrival: the early/wait window test is exact only per year
    keys = ["region", "buyer_class", "price_bin", "arrival_year", "kind"]
    inc["mw_colo"] = inc.mw * inc.colo_flag
    inc["mw_wh"] = inc.mw * inc.wholesale
    g = inc.groupby(keys).agg(volume_mw=("mw", "sum"), mw_wh=("mw_wh", "sum")).reset_index()
    g["wholesale_usd_per_mwh"] = g.mw_wh / g.volume_mw
    small = g.volume_mw < float(d["min_segment_mw"])
    tally["small_segments_mw"] = float(g.volume_mw[small].sum())
    g = g[~small].copy()
    g["segment_id"] = [f"{r}|{c}|{p:g}|{a}|{k}" for r, c, p, a, k in zip(g.region, g.buyer_class, g.price_bin, g.arrival_year, g.kind)]
    inc = inc.merge(g[[*keys, "segment_id"]], on=keys, how="inner")
    members = inc.groupby(["segment_id", "cluster_id"]).agg(mw=("mw", "sum"), colo_mw=("mw_colo", "sum"), base=("base_price", "first"),
                                                            outside=("outside_price", "first")).reset_index()
    # price paths: each cluster's input-build path (its outside price x a national index) rescaled to its reference price, MW-weighted;
    # the price level (MW-weighted reference price, the level at index 1) is taken over the same members, so path / level = index
    level = (members.mw * members.base).groupby(members.segment_id).sum() / members.mw.groupby(members.segment_id).sum()
    g["price_level_usd_per_mwh"] = g.segment_id.map(level)
    pp = inp.price_paths.merge(members, on="cluster_id", how="inner")
    pp["wp"] = pp.mw * pp.price_usd_per_mwh * (pp.base / pp.outside)
    path = pp.groupby(["segment_id", "year"]).agg(wp=("wp", "sum"), w=("mw", "sum")).reset_index()
    path["price_usd_per_mwh"] = path.wp / path.w
    years = range(int(h["base_year"]), int(h["last_demand_year"]) + 1)
    full = (path.pivot(index="year", columns="segment_id", values="price_usd_per_mwh")
            .reindex(sorted(set(path.year) | set(years))).ffill().bfill().loc[list(years)])
    prices = full.reset_index().melt(id_vars="year", var_name="segment_id", value_name="price_usd_per_mwh")
    return (g[SEGMENT_COLUMNS].reset_index(drop=True), prices[["segment_id", "year", "price_usd_per_mwh"]].reset_index(drop=True),
            members[MEMBER_COLUMNS].reset_index(drop=True), tally)
