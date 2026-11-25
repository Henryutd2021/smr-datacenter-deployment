"""Delivery-edge table builder.

An edge joins a candidate SMR site to a data-center cluster with a delivery tier:

* T1 behind-the-meter / private wire (distance only),
* T2 same utility territory or same balancing authority (physical or contractual delivery inside one zone),
* T3 same ISO / RTO sleeved PPA or clean-transition tariff (deliverability haircut),
* T4 national VPPA / unbundled certificate (comparison only, never counted as SMR-powered).

Capacity, lead time and cost fields are *proxies* built from substation voltage class and line count, plant
intertie MW, BA / utility identity, the LBNL Queued Up regional lead-time statistics and tier assumptions; they
are documented as such in ``schema.PROXY_FIELDS`` and in the build metadata.

Eligibility is decided per tier from the cluster's evidence class (``smr_tiers_deterministic`` /
``smr_tiers_scenario`` from demand_groups), never from one all-or-nothing flag: a private wire needs a precise
location, a same-BA edge needs a balancing authority every candidate territory agrees on, a same-ISO edge needs
an ISO every candidate agrees on. Scenario edges (``identity_scenario``) hold only under one candidate identity
and record the site BA / ISO that supports them; the runner keeps them only when it samples that identity.
Regional residual units are matched by state membership plus BA / ISO instead of a distance to their
representative point, and never receive a private wire.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import geo, schema

ISO_TO_LBNL_REGION = {"PJM": "PJM", "MISO": "MISO", "ERCOT": "ERCOT", "CAISO": "CAISO", "SPP": "SPP", "NYISO": "NYISO", "ISONE": "ISO-NE",
                      "NONISO_SE": "Southeast", "NONISO_W": "West"}
MISSING_ID_TOKENS = frozenset({
    "", "N/A", "NA", "NULL", "<NA>", "<NULL>", "NAN", "NONE", "NAT", "UNKNOWN",
    "NOT AVAILABLE", "NOT APPLICABLE", "NOT PROVIDED", "MISSING", "UNDEFINED", "UNSPECIFIED",
    "NIL", "(NULL)", "-", "--", "#N/A", "#NA", "#N/A N/A", "1.#IND", "-1.#IND",
    "1.#QNAN", "-1.#QNAN", "-NAN",
})


def lbnl_lead_time_priors(workbook: Path, min_queue_year: int = 2015) -> pd.DataFrame:
    """Regional interconnection lead-time statistics (years from interconnection request to commercial operation of
    projects that reached operation, queued in or after ``min_queue_year``) and the active queue volume as a
    congestion proxy. Generation-side queue only, not load-interconnection data."""
    df = pd.read_excel(workbook, sheet_name="03. Complete Queue Data", skiprows=1)
    for c in ("q_date", "on_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    op = df[(df.q_status == "operational") & df.on_date.notna() & df.q_date.notna() & (df.q_year >= min_queue_year)].copy()
    op["years"] = (op.on_date - op.q_date).dt.days / 365.25
    op = op[op.years > 0]
    stats = op.groupby("region").years.agg(n="size", p25=lambda s: s.quantile(0.25), p50="median", p75=lambda s: s.quantile(0.75)).reset_index()
    active = df[df.q_status == "active"].groupby("region").mw_1.sum().rename("active_queue_mw").reset_index()
    out = stats.merge(active, on="region", how="outer")
    out["queue_congestion_score"] = (out.active_queue_mw / out.active_queue_mw.max()).round(3)
    return out.sort_values("region").reset_index(drop=True)


def _norm(s) -> str:
    value = "" if pd.isna(s) else str(s).strip().upper()
    return "" if value in MISSING_ID_TOKENS else value


def _tier_sets(clusters: pd.DataFrame, column: str) -> list[set[str]] | None:
    """Per-cluster tier permissions from a 'T1|T2' string column; None when the column is absent (legacy tables)."""
    if column not in clusters:
        return None
    return [set(str(v).split("|")) - {"", "nan", "None"} if pd.notna(v) else set() for v in clusters[column].values]


def _token_sets(clusters: pd.DataFrame, column: str) -> list[set[str]]:
    if column not in clusters:
        return [set() for _ in range(len(clusters))]
    return [{_norm(t) for t in str(v).split("|") if _norm(t)} if pd.notna(v) else set() for v in clusters[column].values]


def _validate_endpoint_ids(frame: pd.DataFrame, primary: str, label: str) -> None:
    if primary not in frame:
        raise ValueError(f"{label}.{primary} is required")
    for column in (primary, "grid_node_id", "receiving_node_id"):
        if column not in frame:
            continue
        valid = frame[column].map(lambda value: isinstance(value, str) and bool(_norm(value)))
        if not valid.all():
            raise ValueError(f"{label}.{column} must contain nonempty string identities, not missing-value tokens")
    if frame[primary].duplicated().any():
        raise ValueError(f"{label}.{primary} identities must be unique")


def kv_class_capacity(max_kv, lines, table: dict[int, float]) -> np.ndarray:
    """MW per line of the nearest voltage class at or below ``max_kv`` times the line count (a class proxy)."""
    kvs = np.array(sorted(table), dtype=float)
    mws = np.array([table[int(k)] for k in kvs], dtype=float)
    kv = np.asarray(pd.to_numeric(max_kv, errors="coerce"), dtype=float)
    ln = np.asarray(pd.to_numeric(lines, errors="coerce"), dtype=float)
    idx = np.searchsorted(kvs, np.nan_to_num(kv, nan=0.0), side="right") - 1
    per_line = np.where(idx >= 0, mws[np.clip(idx, 0, len(mws) - 1)], 0.0)
    return np.where(np.isnan(kv) | np.isnan(ln), 0.0, per_line * np.maximum(ln, 1.0))


def farthest_member_distances(sites: pd.DataFrame, clusters: pd.DataFrame, members: pd.DataFrame) -> np.ndarray:
    """|S| x |C| great-circle distance from every site to the farthest located member of every cluster.

    Columns of clusters without a located member are NaN. ``members`` needs ``cluster_id``, ``lat`` and ``lon``
    (the subload id of the grouped inventory, i.e. ``demand_group_members``)."""
    from smr_dc_learning.datacenters.geo import haversine_km
    if not {"cluster_id", "lat", "lon"}.issubset(members.columns):
        raise ValueError("members must carry cluster_id, lat and lon")
    out = np.full((len(sites), len(clusters)), np.nan)
    located = members[members.lat.notna() & members.lon.notna()]
    position = {cid: k for k, cid in enumerate(clusters.cluster_id.values)}
    slat, slon = sites.lat.to_numpy(dtype=float)[:, None], sites.lon.to_numpy(dtype=float)[:, None]
    for cid, part in located.groupby("cluster_id", sort=False):
        k = position.get(cid)
        if k is None:
            continue
        d = haversine_km(slat, slon, part.lat.to_numpy(dtype=float)[None, :], part.lon.to_numpy(dtype=float)[None, :])
        out[:, k] = np.asarray(d).max(axis=1)
    return out


def build_delivery_edges(sites: pd.DataFrame, clusters: pd.DataFrame, cfg: dict, lead_priors: pd.DataFrame | None,
                         root: Path | str, out_dir: Path | str | None = None, members: pd.DataFrame | None = None) -> dict:
    """``clusters``: one row per cluster with cluster_id, x_albers, y_albers, state, iso, balancing_authority, utility,
    fibre_access_score (anchor-demand attributes). ``members`` (optional): located facilities per cluster; with it the
    delivery distance of a precisely located cluster is the exact distance to its farthest member instead of the
    center distance plus the member radius."""
    root = Path(root)
    _validate_endpoint_ids(sites, "site_id", "sites")
    _validate_endpoint_ids(clusters, "cluster_id", "clusters")
    ecfg = cfg["edges"]
    tiers = ecfg["tiers"]
    retained_tiers = set(ecfg.get("retained_tiers", tiers))
    if not retained_tiers or not retained_tiers <= set(tiers):
        raise ValueError("retained_tiers must be a nonempty subset of configured delivery tiers")
    out_dir = Path(out_dir) if out_dir else root / cfg["output"]["processed_dir"]
    meta = schema.BuildMeta("delivery_edges")
    sxy = sites[["x_albers", "y_albers"]].values
    cxy = clusters[["x_albers", "y_albers"]].values
    dist = geo.pair_distances_km(sxy, cxy)                     # |S| x |C|
    if "member_radius_km" in clusters and {"lat", "lon"}.issubset(sites) and {"lat", "lon"}.issubset(clusters):
        from smr_dc_learning.datacenters.geo import haversine_km
        dist = haversine_km(sites.lat.to_numpy()[:, None], sites.lon.to_numpy()[:, None],
                            clusters.lat.to_numpy()[None, :], clusters.lon.to_numpy()[None, :])
    radii = pd.to_numeric(clusters.get("member_radius_km", pd.Series(0.0, index=clusters.index)), errors="raise").to_numpy()
    if not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("receiving-node member radii must be finite and nonnegative")
    pair_max = max(float(tiers[name]["max_distance_km"]) for name in retained_tiers)
    s = sites.set_index("site_id")
    c = clusters.set_index("cluster_id")
    # Regional residual units are state x BA allocation units without a facility point: candidate pairs
    # come from state membership, and the representative-point distance only prices the delivery adder.
    regional_c = (c.location_precision.fillna("").eq("regional").to_numpy() if "location_precision" in c
                  else np.zeros(len(c), dtype=bool))
    state_s = np.array([_norm(v) for v in s.state.values], dtype=object)
    state_c = np.array([_norm(v) for v in c.state.values], dtype=object)
    pairs = dist <= pair_max
    if regional_c.any():
        pairs |= regional_c[None, :] & (state_s[:, None] == state_c[None, :]) & (state_c[None, :] != "")
    si, ci = np.nonzero(pairs)
    bound = dist + radii[None, :]                              # center distance + member radius: all-members bound
    basis = np.full(len(clusters), "center_plus_radius", dtype=object)
    if members is not None and {"lat", "lon"}.issubset(sites) and "location_precision" in c:
        # Exact farthest-member distance for precisely located clusters; a city-centroid unit keeps its
        # plausible-area radius and a regional unit its representative point.
        exact = farthest_member_distances(sites, clusters, members)
        # Only units that may hold SMR edges: an accounting pool spans a whole state x ISO, its "centre" is just
        # its first member and its radius 0, so its members are not bounded by any circle.
        eligible = (c.model_eligible.fillna(False).to_numpy(dtype=bool) if "model_eligible" in c
                    else np.ones(len(c), dtype=bool))
        precise = c.location_precision.fillna("").eq("precise").to_numpy() & eligible
        use = precise[None, :] & np.isfinite(exact)
        if (exact[use] > bound[use] + 1e-3).any():
            raise ValueError("a member lies outside its cluster's enclosing circle: members and subloads disagree")
        bound = np.where(use, exact, bound)
        basis[precise & np.isfinite(exact).any(axis=0)] = "farthest_member"
    e = pd.DataFrame(dict(site_id=sites.site_id.values[si], cluster_id=clusters.cluster_id.values[ci],
                         center_distance_km=dist[si, ci], member_radius_km=radii[ci], distance_km=bound[si, ci],
                         distance_basis=basis[ci]))
    e["same_utility"] = np.array([_norm(a) == _norm(b) and _norm(a) != "" for a, b in zip(s.utility.values[si], c.utility.values[ci])], dtype=bool)
    e["same_balancing_authority"] = np.array([_norm(a) == _norm(b) and _norm(a) not in ("", "NOT AVAILABLE") for a, b in
                                              zip(s.balancing_authority.values[si], c.balancing_authority.values[ci])], dtype=bool)
    iso_s, iso_c = s.iso.values[si], c.iso.values[ci]
    organised = np.array([bool(_norm(v)) and not _norm(v).startswith("NONISO") for v in iso_c])
    e["same_iso"] = np.array([(_norm(a) == _norm(b)) and org for a, b, org in zip(iso_s, iso_c, organised)], dtype=bool)
    e["same_state"] = np.array([(_norm(a) == _norm(b)) and _norm(a) != "" for a, b in zip(s.state.values[si], c.state.values[ci])], dtype=bool)
    regional = regional_c[ci]
    deterministic = _tier_sets(c, "smr_tiers_deterministic")
    scenario_tiers = _tier_sets(c, "smr_tiers_scenario")
    if "location_precision" in c:
        precise_c = c.location_precision.fillna("").eq("precise").to_numpy()
    elif "geographic_evidence" in c:
        allowed = {"production_identity_match", "facility_polygon", "source_point", "atlas_geometry"}
        precise_c = c.geographic_evidence.fillna("unknown").map(
            lambda value: bool(str(value)) and set(str(value).split("|")) <= allowed).to_numpy(dtype=bool)
    else:
        precise_c = np.ones(len(c), dtype=bool)
    eligible_c = c.model_eligible.fillna(False).to_numpy(dtype=bool) if "model_eligible" in c else np.ones(len(c), dtype=bool)
    # tier: first tier whose distance limit, evidence-class permission and identity requirements hold
    tier = np.full(len(e), "T4", dtype=object)
    for name in ("T3", "T2", "T1"):                             # assign from loosest to strictest so the strictest wins
        t = tiers[name]
        within = e.distance_km.values <= float(t["max_distance_km"])
        ok = np.where(regional, e.same_state.to_numpy(dtype=bool), within).astype(bool) & eligible_c[ci]
        if deterministic is not None:
            ok &= np.array([name in deterministic[i] for i in ci], dtype=bool)
        if name == "T1":
            ok &= precise_c[ci] & ~regional                       # no private wire without a facility point
        for req in t.get("requires", []):
            if req == "same_utility_or_same_ba":
                ok &= (e.same_utility | e.same_balancing_authority).values
            elif req == "same_iso":
                ok &= e.same_iso.values
            else:
                raise ValueError(f"unknown edge requirement {req!r}")
        tier[ok] = name
    # Identity-scenario edges: the tier holds only under one candidate identity of the unit. They fill
    # pairs that no deterministic tier covers; the supporting site BA / ISO is recorded for sampling.
    scenario = np.zeros(len(e), dtype=bool)
    support_ba = np.full(len(e), None, dtype=object)
    support_iso = np.full(len(e), None, dtype=object)
    if scenario_tiers is not None:
        site_ba = np.array([_norm(v) for v in s.balancing_authority.values[si]], dtype=object)
        site_iso = np.array([_norm(v) for v in iso_s], dtype=object)
        cand_ba = _token_sets(c, "candidate_balancing_authorities")
        cand_iso = _token_sets(c, "candidate_isos")
        base = (tier == "T4") & eligible_c[ci] & ~regional
        ok3 = base & (e.distance_km.values <= float(tiers["T3"]["max_distance_km"]))
        ok3 &= np.array(["T3" in scenario_tiers[i] and iso != "" and not iso.startswith("NONISO") and iso in cand_iso[i]
                         for iso, i in zip(site_iso, ci)], dtype=bool)
        ok2 = base & (e.distance_km.values <= float(tiers["T2"]["max_distance_km"]))
        ok2 &= np.array(["T2" in scenario_tiers[i] and ba != "" and ba in cand_ba[i] for ba, i in zip(site_ba, ci)], dtype=bool)
        # One row per pair: the strictest scenario tier is recorded with the identity that supports it.
        # A run that samples a different candidate identity drops the edge rather than re-tiering it.
        tier[ok3] = "T3"
        tier[ok2] = "T2"
        scenario[ok3 | ok2] = True
        support_iso[ok3 & ~ok2] = site_iso[ok3 & ~ok2]
        support_ba[ok2] = site_ba[ok2]
    keep = np.isin(tier, list(retained_tiers)) & (regional | np.array([
        distance <= float(tiers[name]["max_distance_km"]) for name, distance in zip(tier, e.distance_km)
    ], dtype=bool))
    si, ci, tier, iso_c = si[keep], ci[keep], tier[keep], iso_c[keep]
    scenario, support_ba, support_iso, regional = scenario[keep], support_ba[keep], support_iso[keep], regional[keep]
    e = e.loc[keep].reset_index(drop=True)
    e["delivery_tier"] = tier
    e["evidence_basis"] = c.group_kind.fillna("unclassified").astype(str).to_numpy()[ci] if "group_kind" in c else "unclassified"
    e["identity_scenario"] = scenario
    e["identity_support_ba"] = support_ba
    e["identity_support_iso"] = support_iso
    e["regional_state_match"] = regional
    e["mode"] = e.delivery_tier.map(lambda t: tiers[t]["label"])
    e["dist_tx_ge230kv_m"] = s.dist_tx_ge230kv_m.values[si]
    e["dist_substation_ge230kv_m"] = s.dist_substation_ge230kv_m.values[si]
    ga = ecfg["grid_access_score"]
    d_tx = np.nan_to_num(e.dist_tx_ge230kv_m.values / 1000.0, nan=200.0)
    d_sub = np.nan_to_num(e.dist_substation_ge230kv_m.values / 1000.0, nan=200.0)
    w_ba = float(ga["same_ba_weight"])
    e["grid_access_score"] = ((1 - w_ba) * 0.5 * (np.exp(-d_tx / float(ga["dist_tx_km_scale"])) + np.exp(-d_sub / float(ga["dist_substation_km_scale"])))
                              + w_ba * e.same_balancing_authority.values.astype(float)).round(3)
    e["fibre_access_score"] = c.fibre_access_score.values[ci]
    # proxy capacity: max(plant intertie reuse, voltage-class capacity of the nearest >= 230 kV substation) x headroom x BA factor
    pc = ecfg["proxy_capacity"]
    headroom = float(pc["headroom_factor"][pc["headroom_case"]])
    sub_cap = kv_class_capacity(s.substation_max_kv.values[si], s.substation_lines.values[si], {int(k): float(v) for k, v in pc["kv_class_mw_per_line"].items()})
    plant_cap = np.nan_to_num(s.plant_mw_intertie.values[si].astype(float), nan=0.0) * float(pc["plant_intertie_reuse_share"])
    raw_cap = np.maximum(plant_cap, sub_cap) * headroom
    same_cap = np.maximum(raw_cap, float(pc["min_proxy_mw"]))
    base_cap = np.maximum(np.where(e.same_balancing_authority.values, raw_cap, raw_cap * float(pc["cross_ba_factor"])), float(pc["min_proxy_mw"]))
    e["delivery_asset"] = e.delivery_tier.map(lambda t: str(tiers[t].get("delivery_asset", {"T1": "new_private_wire", "T4": "financial"}.get(t, "grid_access"))))
    # a private wire (T1) has no existing capacity: it is a new asset with its own lead time and cost; the grid-access
    # proxy belongs to T2 / T3 edges through the site's grid node; T4 is financial only
    e["existing_tx_cap_mw_proxy"] = np.where(e.delivery_asset == "financial", 1e5, np.where(e.delivery_asset == "new_private_wire", 0.0, base_cap)).round(1)
    # The same proxy without the cross-BA factor. An identity-scenario edge has no single unit BA at build time, so
    # it carries the cross-BA value; the runner switches to this one when the sampled identity's BA is the site's.
    e["existing_tx_cap_mw_proxy_same_ba"] = np.where(e.delivery_asset == "financial", 1e5, np.where(e.delivery_asset == "new_private_wire", 0.0, same_cap)).round(1)
    e["upgrade_cap_mw_max"] = e.delivery_tier.map(lambda t: float(tiers[t]["upgrade_cap_mw_max"])).astype(float)
    e["site_node_id"] = s.grid_node_id.values[si] if "grid_node_id" in s.columns else e.site_id.values
    e["cluster_node_id"] = c.receiving_node_id.values[ci] if "receiving_node_id" in c else ("cluster-" + e.cluster_id).values
    e["edge_capacity_mw"] = (e.existing_tx_cap_mw_proxy + e.upgrade_cap_mw_max).round(1)
    e["delivery_adder_usd_per_mwh"] = (e.delivery_tier.map(lambda t: float(tiers[t]["adder_usd_per_mwh"])).astype(float)
                                       + np.where(e.delivery_tier == "T4", 0.0, e.distance_km * float(ecfg["distance_adder_usd_per_mwh_per_100km"]) / 100.0)).round(2)
    e["deliverability_haircut"] = e.delivery_tier.map(lambda t: float(tiers[t]["deliverability_haircut"]))
    e["network_upgrade_cost_usd_per_kw"] = e.delivery_tier.map(lambda t: float(tiers[t]["network_upgrade_cost_usd_per_kw"]))
    lcfg = ecfg["interconnection_lead_years"]
    region = pd.Series(iso_c).map(lambda v: ISO_TO_LBNL_REGION.get(_norm(v)))
    if lcfg.get("from_lbnl_queue", True) and lead_priors is not None and len(lead_priors):
        med = lead_priors.set_index("region").p50
        base_lead = region.map(med).fillna(float(lcfg["fallback_years"])).values
        cong = region.map(lead_priors.set_index("region").queue_congestion_score).fillna(0.5).values
        source = "lbnl_queued_up_2026_median_ir_to_cod"
    else:
        base_lead = np.full(len(e), float(lcfg["fallback_years"])); cong = np.full(len(e), np.nan); source = "fallback"
    e["interconnection_lead_years"] = (base_lead * e.delivery_tier.map(lambda t: float(lcfg["tier_factor"][t])).values).round(2)
    e["queue_congestion_score"] = cong
    e["lead_time_source"] = source
    e["evidence_level"] = [f"{lvl}/{t}" for lvl, t in zip(s.evidence_level.values[si], e.delivery_tier)]
    e["eligible_main_case"] = (e.delivery_tier.map(lambda t: bool(tiers[t]["eligible_main_case"])) & (~s.state_gate_blocked.values[si].astype(bool))
                               & ~e.identity_scenario.to_numpy(dtype=bool))
    if "model_eligible" in c:
        e["eligible_main_case"] &= c.model_eligible.fillna(False).to_numpy(dtype=bool)[ci]
    e["site_type"] = s.site_type.values[si]
    e["edge_id"] = e.site_id + "__" + e.cluster_id
    e = schema.DELIVERY_EDGES.validate(e)
    out_dir.mkdir(parents=True, exist_ok=True)
    e.to_csv(out_dir / "delivery_edges.csv", index=False)
    e.to_parquet(out_dir / "delivery_edges.parquet", index=False)
    if lead_priors is not None:
        lead_priors.to_csv(out_dir / "lbnl_queue_priors.csv", index=False)
    meta.inputs = {"lbnl_queue_workbook": cfg["inputs"]["lbnl_queue_workbook"]}
    meta.row_counts = dict(edges=len(e), **{f"tier_{t}": int((e.delivery_tier == t).sum()) for t in ("T1", "T2", "T3", "T4")},
                           eligible_main_case=int(e.eligible_main_case.sum()), identity_scenario=int(e.identity_scenario.sum()),
                           regional_state_match=int(e.regional_state_match.sum()),
                           **{f"basis_{k}": int(v) for k, v in e.evidence_basis.value_counts().items()})
    meta.parameters = dict(edges=ecfg)
    meta.assumptions = [
        "tiers by distance plus utility / BA / ISO identity of the HIFLD service territories; T4 is a financial comparison tier (contract matching, no physical delivery)",
        "missing-value identity tokens never establish electrical matches; same BA permits T2 but does not establish same ISO for T3",
        "site and cluster identities must be unique nonempty strings; provided grid/receiving-node identities must be nonempty, but may be shared across endpoints",
        "delivery assets: T1 = new private wire (no existing capacity, built with its own lead time and cost); T2 / T3 = existing grid access proxy at the site's grid node plus node upgrades shared by all edges of the node",
        "existing_tx_cap_mw_proxy = max(plant intertie x reuse share, kv-class MW per line x line count of the nearest >= 230 kV substation) x headroom x cross-BA factor: a proxy, not hosting capacity",
        "upgrade_cap_mw_max, delivery adders, network upgrade costs and deliverability haircuts are tier assumptions (priors.yaml scales them)",
        "interconnection lead years = LBNL Queued Up regional median IR-to-COD of operational projects (generation-side) x tier factor",
        "delivery adder adds 1 USD/MWh per 100 km of straight-line distance",
        "distance_km is the all-members bound: the exact great-circle distance to the farthest located member for precisely located clusters when a members table is supplied (distance_basis farthest_member), otherwise center distance plus member radius (center_plus_radius); a city-centroid unit keeps its plausible-area radius; regional proxies never create private wires",
        "tier permission comes from the cluster's evidence class (smr_tiers_deterministic): T1 needs a precise facility location, T2 a balancing authority shared by every candidate territory, T3 an ISO shared by every candidate; a utility is never adopted from an ambiguous set",
        "identity_scenario edges hold only under one candidate identity (identity_support_ba / identity_support_iso); they are not eligible_main_case and are used only when the runner samples that identity",
        "existing_tx_cap_mw_proxy_same_ba is the proxy without the cross-BA factor; identity-scenario edges carry the cross-BA value and the runner uses this column when the sampled BA equals the site BA",
        "regional residual units (location_precision=regional) pair with candidate sites by state membership plus BA/ISO identity; their representative-point distance prices the adder only and their city-centroid analogues use the plausible-area radius as the member bound",
    ]
    from smr_dc_learning.integrated.input_provenance import bind_stage_provenance
    output_names = ["delivery_edges.csv", "delivery_edges.parquet"]
    if lead_priors is not None:
        output_names.append("lbnl_queue_priors.csv")
    bind_stage_provenance(meta, "edges", root, cfg, out_dir, output_names=output_names)
    meta.write(out_dir / "build_meta_delivery_edges.json", root)
    return dict(edges=e, meta=meta)
