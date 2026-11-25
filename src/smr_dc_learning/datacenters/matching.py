"""Match PNNL objects to capacity observations: candidates, tiers, assignment, group reconciliation.

Tier vocabulary: A_code, A_name, B_geo (object-level, one observation per object),
B_campus_alloc (share of a group total), plus group-level evidence. Estimation tiers (C_*) are added by
``estimation.py``; this module leaves ``capacity_mw`` empty when no observation applies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import geo, text

TIER_RANK = {
    "A_primary": 0,
    "A_code": 1,
    "A_epoch": 1,
    "A_name": 2,
    "B_geo": 3,
    "B_name": 3,
    "B_campus_alloc": 4,
}


@dataclass(frozen=True)
class MatchConfig:
    block_km: float = 5.0  # candidate radius when both sides have coordinates
    building_km: float = 1.5  # B_geo distance for buildings and points
    campus_km: float = 3.0  # B_geo distance for campus polygons
    colocated_km: float = 0.3  # co-located observation with unknown operator
    name_exact: float = 0.85  # A_name threshold
    name_min_geo: float = 0.35  # minimum name similarity for B_geo (unless co-located)
    centroid_km: float = 40.0  # city/county-centroid observations must lie within this distance
    name_campus_nocoord: float = (
        0.5  # B_name: campus-scope record without coordinates, same operator
    )


# --------------------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------------------
def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def operator_relation(a, b) -> str:
    """same | unknown | conflict for two canonical operator labels (joint labels share parts)."""
    if _missing(a) or _missing(b) or not str(a).strip() or not str(b).strip():
        return "unknown"
    sa = {p.strip() for p in str(a).split(" / ")}
    sb = {p.strip() for p in str(b).split(" / ")}
    return "same" if sa & sb else "conflict"


def _strip_operator(name, operator) -> str:
    toks = [t for t in text.strip_generic(name).split()]
    drop = set()
    if not _missing(operator):
        for part in str(operator).split(" / "):
            drop |= text.tokens(part)
            spec = text.OPERATOR_ALIASES.get(part)
            if spec:
                for alias in spec["contains"] + spec["exact"]:
                    drop |= set(alias.split())
    return " ".join(t for t in toks if t not in drop)


def pair_name_sim(name_a, op_a, name_b, op_b) -> float:
    """Similarity of two facility names after removing operator words; falls back (capped at 0.5) to
    the full names when one side carries nothing but the operator."""
    a, b = _strip_operator(name_a, op_a), _strip_operator(name_b, op_b)
    if a and b:
        return text.name_similarity(a, b)
    full = text.name_similarity(name_a, name_b)
    return min(full, 0.5)


def decide_tier(f: dict) -> str | None:
    """Apply the tier rules to one candidate's features."""
    if not f.get("same_state", True) or f.get("operator") == "conflict":
        return None
    d = f.get("distance_km", math.nan)
    has_d = not _missing(d)
    inside = bool(f.get("inside", False))
    cfg = f.get("cfg") or MatchConfig()
    near_km = cfg.campus_km if f.get("layer") == "campus" else cfg.building_km
    within_block = (not has_d) or d <= cfg.block_km or inside
    if f.get("code_match") and within_block and (f.get("operator") == "same" or has_d or inside):
        return "A_code"
    if f.get("name_sim", 0.0) >= cfg.name_exact and within_block:
        return "A_name"
    if has_d or inside:
        if (
            (inside or d <= near_km)
            and f.get("operator") == "same"
            and f.get("name_sim", 0.0) >= cfg.name_min_geo
        ):
            return "B_geo"
        if (inside or d <= cfg.colocated_km) and f.get("operator") != "conflict":
            return "B_geo"
    elif (
        f.get("scope") == "campus"
        and f.get("operator") == "same"
        and f.get("name_sim", 0.0) >= cfg.name_campus_nocoord
    ):
        return (
            "B_name"  # campus-scope record without coordinates: same operator, similar campus name
        )
    return None


def _score(f: dict) -> float:
    op = {"same": 1.0, "unknown": 0.5, "conflict": 0.0}[f["operator"]]
    d = f["distance_km"]
    dist = 1.0 if f.get("inside") else (0.4 if _missing(d) else math.exp(-d / 1.5))
    return round(
        0.5 * (1.0 if f["code_match"] else 0.0) + 0.25 * f["name_sim"] + 0.15 * op + 0.10 * dist, 4
    )


# --------------------------------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------------------------------
def _obs_codes(v) -> set[str]:
    if _missing(v) or not str(v):
        return set()
    return set(str(v).split("|"))


def _obj_codes(v) -> set[str]:
    if isinstance(v, (list, tuple, set)):
        return set(v)
    return _obs_codes(v)


def generate_candidates(
    objects: pd.DataFrame, ledger: pd.DataFrame, cfg: MatchConfig
) -> pd.DataFrame:
    """Every (object, observation) pair that passes blocking, with features, score and tier."""
    obj = objects.reset_index(drop=True)
    led = ledger.reset_index(drop=True)
    obj_codes = [_obj_codes(c) for c in obj["codes"]]
    led_codes = [_obs_codes(c) for c in led["codes"]]
    has_geom = "geometry" in obj.columns
    rows: list[dict] = []

    def feat(i: int, j: int, d: float, inside: bool) -> dict:
        o, s = obj.iloc[i], led.iloc[j]
        same_state = (o["state_abb"] == s["state"]) if not _missing(s["state"]) else True
        rel = operator_relation(o["operator_canon"], s["operator_canon"])
        nsim = pair_name_sim(o["name"], o["operator_canon"], s["name"], s["operator_canon"])
        if _missing(o["name"]) and rel == "same":
            nsim = max(nsim, cfg.name_min_geo)  # nameless atlas building of the same operator
        f = dict(
            key=o["key"],
            obs_id=s["obs_id"],
            layer=o["layer"],
            group_id=o["group_id"],
            source=s["source"],
            scope=s["scope"],
            distance_km=d,
            inside=inside,
            same_state=same_state,
            operator=rel,
            code_match=bool(obj_codes[i] & led_codes[j]),
            name_sim=nsim,
            cfg=cfg,
        )
        f["tier"] = decide_tier(f)
        f["score"] = _score(f)
        f.pop("cfg")
        return f

    # observations with a source coordinate: radius blocking
    src = led[led["coord_kind"] == "source"].dropna(subset=["lat", "lon"])
    if len(src):
        tree = BallTree(np.radians(src[["lat", "lon"]].to_numpy(float)), metric="haversine")
        ind, dist = tree.query_radius(
            np.radians(obj[["lat", "lon"]].to_numpy(float)),
            r=cfg.block_km / geo.EARTH_RADIUS_KM,
            return_distance=True,
        )
        src_index = src.index.to_numpy()
        inside_pairs: set[tuple[int, int]] = set()
        if has_geom:
            import geopandas as gpd
            from shapely.geometry import Point

            polys = obj[obj["layer"] != "point"]
            if len(polys):
                pts = gpd.GeoDataFrame(
                    {"j": src_index},
                    geometry=[Point(x, y) for x, y in zip(src["lon"], src["lat"], strict=False)],
                    crs="EPSG:4326",
                )
                pg = gpd.GeoDataFrame(
                    {"i": polys.index}, geometry=polys["geometry"].values, crs="EPSG:4326"
                )
                hit = gpd.sjoin(pts, pg, predicate="within", how="inner")
                inside_pairs = set(zip(hit["i"], hit["j"], strict=False))
        for i in range(len(obj)):
            for jj, d in zip(ind[i], dist[i], strict=False):
                j = int(src_index[jj])
                rows.append(feat(i, j, float(d) * geo.EARTH_RADIUS_KM, (i, j) in inside_pairs))
    # observations without a source coordinate: state blocking + operator / code / name
    nosrc = led[led["coord_kind"] != "source"]
    for st, sub in nosrc.groupby("state", dropna=False):
        cand_obj = obj[obj["state_abb"] == st] if not _missing(st) else obj.iloc[0:0]
        if not len(cand_obj):
            continue
        for j in sub.index:
            s = led.iloc[j]
            for i in cand_obj.index:
                o = obj.iloc[i]
                rel = operator_relation(o["operator_canon"], s["operator_canon"])
                if rel == "conflict":
                    continue
                code = bool(obj_codes[i] & led_codes[j])
                if not code and rel != "same" and text.name_similarity(o["name"], s["name"]) < 0.3:
                    continue
                centroid_d = math.nan
                if not _missing(s["lat"]) and not _missing(s["lon"]):
                    centroid_d = geo.haversine_km(o["lat"], o["lon"], s["lat"], s["lon"])
                    if centroid_d > cfg.centroid_km and not code:
                        continue
                f = feat(i, j, math.nan, False)
                f["centroid_distance_km"] = centroid_d
                if f["tier"] is not None or code or f["name_sim"] >= 0.3:
                    rows.append(f)
    cands = pd.DataFrame(rows)
    if "centroid_distance_km" not in cands.columns:
        cands["centroid_distance_km"] = math.nan
    return cands


# --------------------------------------------------------------------------------------------------
# assignment
# --------------------------------------------------------------------------------------------------
def _rank_frame(c: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    prio = ledger.set_index("obs_id")["priority"]
    c = c.copy()
    c["tier_rank"] = c["tier"].map(TIER_RANK)
    c["priority"] = c["obs_id"].map(prio)
    c["_d"] = c["distance_km"].fillna(99.0)
    return c.sort_values(
        ["tier_rank", "priority", "score", "_d"], ascending=[True, True, False, True]
    )


def assign_object_matches(cands: pd.DataFrame, ledger: pd.DataFrame | None = None) -> pd.DataFrame:
    """One building/site-scope observation per building/point object, greedy by tier, priority, score."""
    c = cands[
        cands["tier"].notna()
        & cands["scope"].isin(["building", "site"])
        & (cands["layer"] != "campus")
    ]
    if ledger is None:
        c = c.assign(priority=5)
        c = c.assign(tier_rank=c["tier"].map(TIER_RANK), _d=c["distance_km"].fillna(99.0))
        c = c.sort_values(
            ["tier_rank", "priority", "score", "_d"], ascending=[True, True, False, True]
        )
    else:
        c = _rank_frame(c, ledger)
    used_obj, used_obs, keep = set(), set(), []
    for r in c.itertuples(index=False):
        if r.key in used_obj or r.obs_id in used_obs:
            continue
        used_obj.add(r.key)
        used_obs.add(r.obs_id)
        keep.append(r)
    out = pd.DataFrame(keep, columns=list(c.columns))
    return out.drop(columns=[x for x in ("tier_rank", "_d") if x in out.columns])


def assign_group_matches(
    cands: pd.DataFrame, objects: pd.DataFrame, ledger: pd.DataFrame
) -> pd.DataFrame:
    """Best campus-scope observation per group (all accepted campus-scope observations are returned in
    ``all_group_evidence`` order; the first row per group is the selected one)."""
    c = cands[cands["tier"].notna() & (cands["scope"] == "campus")].copy()
    if not len(c):
        return pd.DataFrame(
            columns=["group_id", "obs_id", "tier", "capacity_mw", "capacity_basis", "source"]
        )
    # best features per (group, obs) over the group's members
    agg = (
        c.groupby(["group_id", "obs_id"])
        .agg(
            tier=("tier", lambda s: min(s, key=lambda t: TIER_RANK[t])),
            score=("score", "max"),
            distance_km=("distance_km", "min"),
            name_sim=("name_sim", "max"),
            code_match=("code_match", "max"),
            inside=("inside", "max"),
            n_members_hit=("key", "nunique"),
        )
        .reset_index()
    )
    led = ledger.set_index("obs_id")
    agg["capacity_mw"] = agg["obs_id"].map(led["capacity_mw"])
    agg["capacity_basis"] = agg["obs_id"].map(led["capacity_basis"])
    agg["capacity_bound"] = agg["obs_id"].map(led["capacity_bound"])
    agg["capacity_it_mw"] = (
        agg["obs_id"].map(led["capacity_it_mw"]) if "capacity_it_mw" in led.columns else np.nan
    )
    agg["source"] = agg["obs_id"].map(led["source"])
    agg["priority"] = agg["obs_id"].map(led["priority"])
    agg["status"] = agg["obs_id"].map(led["status"])
    agg["url"] = agg["obs_id"].map(led["url"])
    agg["name"] = agg["obs_id"].map(led["name"])
    agg = agg[agg["capacity_mw"].notna() & (agg["capacity_mw"] > 0)]
    agg["tier_rank"] = agg["tier"].map(TIER_RANK)
    # evidence describing an operating site outranks planned / under-construction totals for existing objects
    agg["status_rank"] = agg["status"].map({"operating": 0, "unknown": 1}).fillna(2)
    agg = agg.sort_values(
        ["group_id", "status_rank", "tier_rank", "priority", "score"],
        ascending=[True, True, True, True, False],
    )
    # an observation describes one group only: keep it with the group where it ranks best
    agg = agg.drop_duplicates("obs_id", keep="first")
    agg["selected"] = ~agg.duplicated("group_id", keep="first")
    return agg.drop(columns="tier_rank").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# allocation and reconciliation
# --------------------------------------------------------------------------------------------------
def allocate_group_total(total_mw: float, footprints: dict[str, float], fixed: dict[str, float]):
    """Distribute a campus total to members. Members with a fixed (own) value keep it; the remainder is
    prorated over the other members by footprint (equal split when no footprint is known)."""
    fixed = {k: v for k, v in fixed.items() if v is not None and not _missing(v)}
    free = [k for k in footprints if k not in fixed]
    alloc: dict[str, float | None] = {k: float(v) for k, v in fixed.items()}
    remainder = total_mw - sum(fixed.values())
    if not free:
        return alloc, "members_fully_matched"
    if remainder <= 0:
        for k in free:
            alloc[k] = None
        return alloc, "members_exceed_campus_value"
    weights = {k: (footprints[k] if footprints[k] and footprints[k] > 0 else 0.0) for k in free}
    total_w = sum(weights.values())
    if total_w <= 0:
        for k in free:
            alloc[k] = round(remainder / len(free), 4)
        return (
            alloc,
            "equal_split_no_footprint" if not fixed else "remainder_equal_split_no_footprint",
        )
    for k in free:
        alloc[k] = round(remainder * weights[k] / total_w, 4)
    return alloc, "prorated_by_footprint" if not fixed else "remainder_prorated_by_footprint"


def run_matching(objects: pd.DataFrame, ledger: pd.DataFrame, cfg: MatchConfig | None = None):
    """Full object + group matching. Returns (object table, group table, candidates)."""
    cfg = cfg or MatchConfig()
    obj = objects.reset_index(drop=True).copy()
    led = ledger.reset_index(drop=True)
    ledx = led.set_index("obs_id")
    cands = generate_candidates(obj, led, cfg)

    # 0. direct evidence carrying PNNL keys (manual web evidence, inherited prior verification)
    direct_rows = []
    if "pnnl_keys" in led.columns:
        for r in led[led["pnnl_keys"].notna()].itertuples(index=False):
            keys = [k.strip() for k in str(r.pnnl_keys).split("|") if k.strip()]
            for k in keys:
                if k in set(obj["key"]):
                    direct_rows.append(
                        dict(
                            key=k,
                            obs_id=r.obs_id,
                            tier="A_primary",
                            scope=r.scope,
                            n_keys=len(keys),
                            source=r.source,
                            priority=r.priority,
                        )
                    )
    direct = pd.DataFrame(
        direct_rows, columns=["key", "obs_id", "tier", "scope", "n_keys", "source", "priority"]
    )

    obj_assign = assign_object_matches(cands, led)
    # a "site"-scope record (no building/campus wording) matched to one building of a multi-building
    # group describes the whole site: promote it to group-level evidence instead of a single building
    n_bld = obj.groupby("group_id")["layer"].apply(lambda s: int((s == "building").sum()))
    promote = obj_assign[(obj_assign["scope"] == "site") & (obj_assign["group_id"].map(n_bld) >= 2)]
    obj_assign = obj_assign.drop(promote.index)
    cands = cands.copy()
    cands.loc[cands["obs_id"].isin(promote["obs_id"]), "scope"] = "campus"
    cands.loc[cands["obs_id"].isin(promote["obs_id"]), "scope_promoted"] = (
        "site_record_promoted_to_group_scope"
    )
    grp_assign = assign_group_matches(cands, obj, led)

    table = obj.copy()
    for col in (
        "capacity_mw",
        "capacity_basis",
        "capacity_bound",
        "capacity_tier",
        "match_source",
        "match_record_id",
        "match_obs_id",
        "match_name",
        "match_score",
        "match_distance_km",
        "allocation_method",
        "status",
        "status_source",
        "source_url",
        "capacity_it_mw_source",
        "match_notes",
        "match_operator_relation",
        "match_name_sim",
        "match_scope",
    ):
        table[col] = None
    table = table.set_index("key")

    def _set(k, obs_id, tier, method, value=None, note=None):
        s = ledx.loc[obs_id]
        table.at[k, "capacity_mw"] = float(s["capacity_mw"]) if value is None else float(value)
        table.at[k, "capacity_basis"] = s["capacity_basis"]
        table.at[k, "capacity_bound"] = s["capacity_bound"]
        table.at[k, "capacity_tier"] = tier
        table.at[k, "match_source"] = s["source"]
        table.at[k, "match_record_id"] = (
            s["source_record_id"] if "source_record_id" in s.index else obs_id
        )
        table.at[k, "match_obs_id"] = obs_id
        table.at[k, "match_name"] = s["name"]
        table.at[k, "allocation_method"] = method
        table.at[k, "status"] = s["status"]
        table.at[k, "status_source"] = s["source"]
        table.at[k, "source_url"] = s["url"] if "url" in s.index else None
        table.at[k, "capacity_it_mw_source"] = s.get("capacity_it_mw")
        table.at[k, "match_notes"] = note

    # 1. direct evidence: single-key evidence sets the object; multi-key evidence becomes a group total
    direct_group_rows = []
    for r in direct.sort_values(["priority"]).itertuples(index=False):
        s = ledx.loc[r.obs_id]
        if _missing(s["capacity_mw"]):
            continue
        if (
            r.n_keys == 1
            and r.scope in ("building", "site")
            and table.at[r.key, "capacity_tier"] is None
        ):
            _set(r.key, r.obs_id, "A_primary", "direct_evidence")
        else:
            direct_group_rows.append(
                dict(
                    group_id=table.at[r.key, "group_id"],
                    obs_id=r.obs_id,
                    tier="A_primary",
                    capacity_mw=float(s["capacity_mw"]),
                    capacity_basis=s["capacity_basis"],
                    capacity_bound=s["capacity_bound"],
                    source=s["source"],
                    priority=r.priority,
                    status=s["status"],
                    url=s.get("url"),
                    name=s["name"],
                    score=1.0,
                    capacity_it_mw=s.get("capacity_it_mw"),
                    selected=True,
                    n_members_hit=r.n_keys,
                    distance_km=np.nan,
                    name_sim=np.nan,
                    code_match=True,
                    inside=False,
                )
            )
    if direct_group_rows:
        dg = pd.DataFrame(direct_group_rows).drop_duplicates(["group_id", "obs_id"])
        grp_assign = pd.concat([dg, grp_assign], ignore_index=True)
        grp_assign["tier_rank"] = grp_assign["tier"].map(TIER_RANK)
        grp_assign["status_rank"] = (
            grp_assign["status"].map({"operating": 0, "unknown": 1}).fillna(2)
        )
        grp_assign = grp_assign.sort_values(
            ["group_id", "status_rank", "tier_rank", "priority", "score"],
            ascending=[True, True, True, True, False],
        ).drop(columns="tier_rank")
        grp_assign["selected"] = ~grp_assign.duplicated("group_id", keep="first")

    # 2. object-level matches
    for r in obj_assign.itertuples(index=False):
        if table.at[r.key, "capacity_tier"] is None:
            s = ledx.loc[r.obs_id]
            if _missing(s["capacity_mw"]):
                continue
            _set(r.key, r.obs_id, r.tier, "matched_observation")
            table.at[r.key, "match_score"] = r.score
            table.at[r.key, "match_distance_km"] = r.distance_km
            table.at[r.key, "match_operator_relation"] = r.operator
            table.at[r.key, "match_name_sim"] = r.name_sim
            table.at[r.key, "match_scope"] = r.scope

    # 3. building-scope observations inside campus polygons that stayed unassigned: member evidence
    used = set(table["match_obs_id"].dropna())
    inside_ev = cands[
        (cands["inside"])
        & (cands["layer"] == "campus")
        & cands["scope"].isin(["building", "site"])
        & cands["tier"].notna()
        & ~cands["obs_id"].isin(used)
    ].copy()
    inside_ev["capacity_mw"] = inside_ev["obs_id"].map(ledx["capacity_mw"])
    inside_ev["status"] = inside_ev["obs_id"].map(ledx["status"])
    inside_ev = inside_ev[inside_ev["capacity_mw"].notna()].drop_duplicates("obs_id")
    inside_planned = inside_ev[inside_ev["status"].isin(["planned", "under_construction"])]
    inside_ev = inside_ev[~inside_ev["status"].isin(["planned", "under_construction"])]
    inside_sum = inside_ev.groupby("group_id")["capacity_mw"].agg(["sum", "size"])
    inside_planned_sum = inside_planned.groupby("group_id")["capacity_mw"].agg(["sum", "size"])

    # 4. group capacities and allocation
    groups = []
    sel = (
        grp_assign[grp_assign["selected"]].set_index("group_id")
        if len(grp_assign)
        else pd.DataFrame()
    )
    for gid, members in table.groupby("group_id"):
        member_keys = list(members.index)
        # points inside a polygon of the same group are duplicate references and carry no separate load
        own = {
            k: table.at[k, "capacity_mw"]
            for k in member_keys
            if table.at[k, "capacity_tier"] is not None
            and table.at[k, "layer"] != "campus"
            and table.at[k, "group_role"] != "member_point"
        }
        member_sum = float(sum(v for v in own.values() if v is not None)) if own else math.nan
        campus_value = (
            float(sel.at[gid, "capacity_mw"]) if len(sel) and gid in sel.index else math.nan
        )
        ins_sum = float(inside_sum.at[gid, "sum"]) if gid in inside_sum.index else math.nan
        ins_n = int(inside_sum.at[gid, "size"]) if gid in inside_sum.index else 0
        gstatus = sel.at[gid, "status"] if len(sel) and gid in sel.index else None
        planned_total = not math.isnan(campus_value) and gstatus in (
            "planned",
            "under_construction",
        )
        if not math.isnan(campus_value):
            group_cap, gsrc, gtier = campus_value, sel.at[gid, "source"], sel.at[gid, "tier"]
            gobs = sel.at[gid, "obs_id"]
            if own and member_sum > campus_value:
                recon = "members_exceed_campus_value"
            elif own and abs(member_sum - campus_value) <= 0.05 * campus_value:
                recon = "campus_value_matches_member_sum"
            elif own:
                recon = "campus_value_exceeds_member_sum"
            else:
                recon = "campus_value_only"
        elif own or ins_n:
            parts = [x for x in (member_sum, ins_sum) if not math.isnan(x)]
            group_cap = float(sum(parts))
            gsrc = (
                "sum_of_members"
                if own and not ins_n
                else (
                    "sum_of_source_buildings_inside_polygon"
                    if not own
                    else "sum_of_members_and_inside_sources"
                )
            )
            gtier = (
                "B_geo"
                if ins_n and not own
                else min(
                    (table.at[k, "capacity_tier"] for k in own), key=lambda t: TIER_RANK.get(t, 9)
                )
            )
            gobs = None
            recon = "sum_of_members" if not ins_n else "sum_of_source_buildings"
        else:
            group_cap, gsrc, gtier, gobs, recon = math.nan, None, None, None, "no_group_evidence"
        # allocation to members without their own value
        footprints = {
            k: (
                table.at[k, "sqft"]
                if table.at[k, "layer"] == "building" and not _missing(table.at[k, "sqft"])
                else 0.0
            )
            for k in member_keys
            if table.at[k, "layer"] != "campus" and table.at[k, "group_role"] != "member_point"
        }
        if not math.isnan(campus_value) and footprints and not planned_total:
            fixed = {k: v for k, v in own.items() if v is not None}
            alloc, note = allocate_group_total(campus_value, footprints, fixed)
            for k, v in alloc.items():
                if k in fixed or v is None:
                    continue
                if table.at[k, "layer"] == "point" and any(
                    table.at[m, "layer"] == "building" for m in footprints
                ):
                    continue  # points inside a campus with mapped buildings carry no separate load
                _set(
                    k,
                    gobs,
                    "B_campus_alloc",
                    f"campus_total_{note}",
                    value=v,
                    note=f"share of {campus_value} MW group total",
                )
        for k in member_keys:
            if table.at[k, "layer"] == "campus" and not math.isnan(group_cap):
                if gobs is not None:
                    _set(
                        k,
                        gobs,
                        gtier,
                        "group_total",
                        value=group_cap,
                        note="planned / under-construction total of the matched record"
                        if planned_total
                        else None,
                    )
                else:
                    table.at[k, "capacity_mw"] = group_cap
                    table.at[k, "capacity_basis"] = "mixed_member_values"
                    table.at[k, "capacity_bound"] = "="
                    table.at[k, "capacity_tier"] = gtier
                    table.at[k, "match_source"] = gsrc
                    table.at[k, "allocation_method"] = gsrc
            table.at[k, "group_capacity_mw"] = group_cap
            table.at[k, "group_capacity_tier"] = gtier
            table.at[k, "group_capacity_source"] = gsrc
            table.at[k, "group_reconciliation"] = recon
            table.at[k, "group_member_sum_mw"] = member_sum
            table.at[k, "group_inside_source_sum_mw"] = ins_sum
            table.at[k, "group_capacity_status"] = gstatus
            table.at[k, "group_inside_planned_sum_mw"] = (
                float(inside_planned_sum.at[gid, "sum"])
                if gid in inside_planned_sum.index
                else math.nan
            )
        groups.append(
            dict(
                group_id=gid,
                group_name=members["group_name"].iloc[0]
                if "group_name" in members.columns
                else None,
                n_objects=len(member_keys),
                n_buildings=int((members["layer"] == "building").sum()),
                state=members["state_abb"].iloc[0],
                lat=members["lat"].mean(),
                lon=members["lon"].mean(),
                operator=members["operator_canon"].dropna().iloc[0]
                if members["operator_canon"].notna().any()
                else None,
                group_capacity_mw=group_cap,
                group_capacity_tier=gtier,
                group_capacity_source=gsrc,
                group_obs_id=gobs,
                member_sum_mw=member_sum,
                inside_source_sum_mw=ins_sum,
                n_inside_source_records=ins_n,
                reconciliation=recon,
                group_capacity_status=gstatus,
                inside_planned_sum_mw=float(inside_planned_sum.at[gid, "sum"])
                if gid in inside_planned_sum.index
                else math.nan,
                member_keys="|".join(member_keys),
            )
        )
    table = table.reset_index()
    table["match_confidence"] = [
        match_confidence(t, rel, ns, d, not _missing(n))
        for t, rel, ns, d, n in zip(
            table["capacity_tier"],
            table["match_operator_relation"],
            table["match_name_sim"],
            table["match_distance_km"],
            table["name"],
            strict=False,
        )
    ]
    return table, pd.DataFrame(groups), cands


def match_confidence(tier, relation, name_sim, distance_km, object_named: bool) -> str | None:
    """high | medium | low for the object-level evidence behind a capacity value."""
    if tier is None or (isinstance(tier, float) and math.isnan(tier)):
        return None
    if tier in ("A_primary", "A_code", "A_epoch", "A_name"):
        return "high"
    if tier == "B_campus_alloc":
        return "medium"
    if tier != "B_geo":
        return "medium"
    ns = 0.0 if _missing(name_sim) else float(name_sim)
    d = 99.0 if _missing(distance_km) else float(distance_km)
    if relation == "same" and ns >= 0.35:
        return "high"
    if relation == "same" or (d <= 0.05 and not object_named) or ns >= 0.35:
        return "medium"
    if d <= 0.3 and not object_named:
        return "medium"
    return "low"
