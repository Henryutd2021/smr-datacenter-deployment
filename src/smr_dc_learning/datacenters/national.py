"""National clean table: Cleanview backbone, cross-source links, field completion, campus roll-up.

Rows keep their Cleanview ids; every removed row is listed with a reason; every link carries
its score so the merge can be audited.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import geo, matching, text

# ---------------------------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------------------------
_SUFFIX = re.compile(
    r"(?:\s*[\-–:,(]?\s*(?:building|bldg|data\s?center|datacenter|dc|hall|phase|ph|bld)\s*[\-#]?\s*"
    r"(?:[ivx]{1,4}|[a-z]?\d{1,3}[a-z]?|[a-z])\)?\s*(?:\([^)]*\))?\s*)$",
    re.IGNORECASE,
)
_CODE_SUFFIX = re.compile(r"^(.*?[a-z]{2,4}\d{1,3})[a-z]$", re.IGNORECASE)  # NVA02D -> NVA02
#: Campus-scale cross-source linking: a record of another source within this distance of a backbone row and with
#: a near-identical facility name describes the same campus (near-identical ComputeAtlas / Cleanview pairs that
#: would otherwise be appended twice lie 2-10 km apart).
CAMPUS_LINK_KM = 10.0
CAMPUS_NAME_MIN = 0.85


#: Backbone rows within this distance that share a campus base name or an operator are parts of one campus.
CAMPUS_PEER_KM = 3.0

#: A cancelled Cleanview project and an appended record describe the same project only within this distance
#: (when both carry coordinates).
CANCELLED_MATCH_KM = 30.0
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")


def cancelled_backbone_match(name, state, cancelled: pd.DataFrame, name_min: float = CAMPUS_NAME_MIN,
                             operator=None, lat=None, lon=None):
    """Source record id of a cancelled Cleanview project that names the same project in the same state, else None.

    Names are compared without parenthetical notes ("Project Larkspur (Gamma Digital Ventures)") and, when
    operators are known, without operator words ("EdgeConneX Millbrook Data Center Campus" vs "Millbrook Campus").
    When both records have coordinates they must lie within ``CANCELLED_MATCH_KM``."""
    if not isinstance(state, str) or cancelled.empty:
        return None
    same_state = cancelled[cancelled["state"] == state]
    plain = _PARENTHETICAL.sub("", str(name)).strip()
    for r in same_state.itertuples(index=False):
        other = _PARENTHETICAL.sub("", str(r.name)).strip()
        sim = max(text.name_similarity(plain, other),
                  matching.pair_name_sim(plain, operator, other, getattr(r, "operator_canon", None)))
        if sim < name_min:
            continue
        r_lat, r_lon = getattr(r, "lat", None), getattr(r, "lon", None)
        coords = all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in (lat, lon, r_lat, r_lon))
        if coords and float(geo.haversine_km(float(lat), float(lon), float(r_lat), float(r_lon))) > CANCELLED_MATCH_KM:
            continue
        return r.source_record_id
    return None


def campus_base_name(name) -> str:
    """Name without building / phase / hall suffixes, normalised (used to group buildings)."""
    s = str(name) if name is not None and not (isinstance(name, float) and math.isnan(name)) else ""
    s = re.sub(r"\([^)]*\)", " ", s)  # drop parentheticals such as "(Computing Coop)"
    prev = None
    while prev != s:
        prev = s
        s = _SUFFIX.sub("", s).strip(" -–:,")
    toks = text.normalize_name(s).split()
    if toks:
        m = _CODE_SUFFIX.match(toks[-1])
        if m:
            toks[-1] = m.group(1)
    toks = [t for t in toks if t not in text.GENERIC_WORDS]
    return " ".join(toks)


def campus_peers(rows: pd.DataFrame, radius_km: float = CAMPUS_PEER_KM) -> pd.Series:
    """True for rows with another row within ``radius_km`` that has the same campus base name or the same operator
    ("Switch Harbor 5" next to "Switch Harbor 4", "Nebius Ridgeway Campus - Expansion" next to its buildings)."""
    out = pd.Series(False, index=rows.index)
    xy = rows[["lat", "lon"]].apply(pd.to_numeric, errors="coerce")
    ok = xy.notna().all(axis=1).to_numpy()
    if ok.sum() < 2:
        return out
    idx = rows.index[ok]
    pts = np.radians(xy[ok].to_numpy(float))
    hits = BallTree(pts, metric="haversine").query_radius(pts, r=radius_km / geo.EARTH_RADIUS_KM)
    base = rows.loc[idx, "name"].map(campus_base_name).to_numpy()
    op = rows.loc[idx, "operator_canon"].to_numpy()
    for i, near in enumerate(hits):
        if any(j != i and ((base[i] and base[i] == base[j]) or (isinstance(op[i], str) and op[i] == op[j])) for j in near):
            out.at[idx[i]] = True
    return out


def parse_year(value) -> tuple[int | None, int | None]:
    """Cleanview year text -> (year_operational, year_expected)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, None
    s = str(value)
    m = re.search(r"(\d{4})", s)
    if not m:
        return None, None
    y = int(m.group(1))
    if re.search(r"operational", s, re.IGNORECASE):
        return y, None
    return None, y


def absorb_servercountry_twin(row: dict, twin) -> dict:
    """Fill an appended ComputeAtlas row from the Server Country record that duplicates it, with the rules a backbone
    link follows: capacity only when the row has none (ComputeAtlas ranks above Server Country), the Server Country
    year when the row has no year, coordinates only when missing, and the construction state refined by the linked
    status. Without this the twin's capacity, year and status were lost when it was suppressed."""
    def present(v):
        return v is not None and not (isinstance(v, float) and math.isnan(v))

    if present(twin["capacity_mw"]):
        row["capacity_alternatives"] = f"servercountry:{float(twin['capacity_mw']):g}MW[{twin['capacity_basis']}]"
        if not present(row.get("capacity_mw")):
            row.update(capacity_mw=float(twin["capacity_mw"]), capacity_basis=twin["capacity_basis"],
                       capacity_source="servercountry")
    if not present(row.get("lat")) and twin.get("coord_kind") == "source" and present(twin["lat"]):
        row.update(lat=twin["lat"], lon=twin["lon"], coord_source="servercountry", coord_kind=twin["coord_kind"])
    if isinstance(twin["year"], str) and row.get("year_operational") is None and row.get("year_expected") is None:
        y = re.search(r"(\d{4})", twin["year"])
        if y:
            row["year_operational" if twin["status"] == "operating" else "year_expected"] = int(y.group(1))
    if isinstance(twin["status"], str):
        row["status"], row["status_conflict"] = refine_status(row["status"], [twin["status"]])
        row["linked_statuses"] = twin["status"]
    return row


def refine_status(backbone_status: str, linked: list[str]) -> tuple[str, str | None]:
    """Finer construction state from linked sources; disagreement is reported, not applied."""
    linked = [x for x in linked if isinstance(x, str) and x != "unknown"]
    if backbone_status == "planned" and "under_construction" in linked:
        return "under_construction", None
    if backbone_status == "planned" and "operating" in linked:
        return "planned", "linked_source_says_operating"
    if (
        backbone_status == "operating"
        and linked
        and all(x in ("planned", "under_construction") for x in linked)
    ):
        return "operating", "linked_source_says_planned"
    return backbone_status, None


_GEN_ONLY = re.compile(
    r"\b(solar farm|wind farm|solar project|wind project|power plant|gas plant|"
    r"generating station|substation|battery storage|energy storage)\b",
    re.IGNORECASE,
)
_DC_WORDS = re.compile(
    r"\b(data ?cent(er|re)s?|datacenter|campus|hyperscale|colocation|ai factory|"
    r"compute|server)\b",
    re.IGNORECASE,
)


def is_generation_only(name) -> bool:
    s = str(name) if name is not None else ""
    return bool(_GEN_ONLY.search(s)) and not _DC_WORDS.search(s)


# ---------------------------------------------------------------------------------------------
# backbone cleaning
# ---------------------------------------------------------------------------------------------
def clean_backbone(cv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop cancelled / generation-only / empty rows; merge internal duplicates."""
    df = cv.copy().reset_index(drop=True)
    df["removal_reason"] = None
    df.loc[df["status"] == "cancelled", "removal_reason"] = "cancelled_in_source"
    gen = df["name"].map(is_generation_only) & df["removal_reason"].isna()
    df.loc[gen, "removal_reason"] = "generation_only_asset_not_a_data_center"
    empty = df["name"].isna() & df["removal_reason"].isna()
    df.loc[empty, "removal_reason"] = "no_facility_name_in_source"
    df["base_name"] = df["name"].map(text.normalize_name)
    df["merged_record_ids"] = ""
    live = df[df["removal_reason"].isna()]
    # duplicates: same normalised name and state, keep the row with a capacity (then lowest id)
    order = live.assign(_has_cap=live["capacity_mw"].notna()).sort_values(
        ["_has_cap", "source_record_id"], ascending=[False, True]
    )
    seen: dict[tuple, str] = {}
    for i, r in order.iterrows():
        key = (r["base_name"], r["state"])
        if not r["base_name"]:
            continue
        if key in seen:
            keeper = seen[key]
            df.at[i, "removal_reason"] = f"duplicate_of:{keeper}"
            j = df.index[df["source_record_id"] == keeper][0]
            df.at[j, "merged_record_ids"] = ",".join(
                x for x in [df.at[j, "merged_record_ids"], r["source_record_id"]] if x
            )
        else:
            seen[key] = r["source_record_id"]
    # duplicates by identical coordinates and very similar names
    live = df[df["removal_reason"].isna()]
    coords = live.dropna(subset=["lat", "lon"])
    for (_la, _lo), sub in coords.groupby(["lat", "lon"]):
        if len(sub) < 2:
            continue
        sub = sub.assign(_has_cap=sub["capacity_mw"].notna()).sort_values(
            ["_has_cap", "source_record_id"], ascending=[False, True]
        )
        keeper = sub.iloc[0]
        for _, r in sub.iloc[1:].iterrows():
            if text.name_similarity(keeper["name"], r["name"]) >= 0.85:
                i = df.index[df["source_record_id"] == r["source_record_id"]][0]
                df.at[i, "removal_reason"] = f"duplicate_of:{keeper['source_record_id']}"
                j = df.index[df["source_record_id"] == keeper["source_record_id"]][0]
                df.at[j, "merged_record_ids"] = ",".join(
                    x for x in [df.at[j, "merged_record_ids"], r["source_record_id"]] if x
                )
    removed = df[df["removal_reason"].notna()].copy()
    kept = df[df["removal_reason"].isna()].drop(columns=["removal_reason"]).copy()
    return kept, removed


# ---------------------------------------------------------------------------------------------
# cross-source links
# ---------------------------------------------------------------------------------------------
def _link_by_geo(
    backbone: pd.DataFrame,
    other: pd.DataFrame,
    radius_km: float,
    name_min: float,
    close_km: float,
    source: str,
) -> pd.DataFrame:
    """Greedy 1:1 links of ``other`` (with source coordinates) to backbone rows within ``radius_km``."""
    b = backbone.dropna(subset=["lat", "lon"]).reset_index()
    o = other.dropna(subset=["lat", "lon"]).reset_index()
    if b.empty or o.empty:
        return pd.DataFrame(
            columns=["row_id", "obs_id", "source", "rule", "score", "distance_km", "name_sim"]
        )
    tree = BallTree(np.radians(b[["lat", "lon"]].to_numpy(float)), metric="haversine")
    ind, dist = tree.query_radius(
        np.radians(o[["lat", "lon"]].to_numpy(float)),
        r=radius_km / geo.EARTH_RADIUS_KM,
        return_distance=True,
    )
    rows = []
    for j in range(len(o)):
        for ii, d in zip(ind[j], dist[j], strict=False):
            br, orow = b.iloc[ii], o.iloc[j]
            if (
                isinstance(br["state"], str)
                and isinstance(orow["state"], str)
                and br["state"] != orow["state"]
            ):
                continue
            rel = matching.operator_relation(br["operator_canon"], orow["operator_canon"])
            if rel == "conflict":
                continue
            d_km = float(d) * geo.EARTH_RADIUS_KM
            sim = matching.pair_name_sim(
                br["name"], br["operator_canon"], orow["name"], orow["operator_canon"]
            )
            code = bool(
                set(str(br.get("codes", "") or "").split("|"))
                & set(str(orow.get("codes", "") or "").split("|")) - {""}
            )
            if code and d_km <= radius_km:
                rule = "code_match"
            elif sim >= name_min:
                rule = "name_similarity"
            elif d_km <= close_km and rel == "same":
                rule = "colocated_same_operator"
            elif rel == "unknown" and d_km <= 1.0 and sim >= name_min - 0.1:
                rule = "name_similarity_operator_undisclosed"
            else:
                continue
            score = 0.5 * (1 if code else 0) + 0.3 * sim + 0.2 * math.exp(-d_km / 1.0)
            rows.append(
                dict(
                    row_id=br["row_id"],
                    obs_id=orow["obs_id"],
                    source=source,
                    rule=rule,
                    score=round(score, 4),
                    distance_km=round(d_km, 4),
                    name_sim=round(sim, 4),
                )
            )
    links = pd.DataFrame(rows)
    if links.empty:
        return pd.DataFrame(
            columns=["row_id", "obs_id", "source", "rule", "score", "distance_km", "name_sim"]
        )
    links = links.sort_values(["score", "distance_km"], ascending=[False, True])
    used_r, used_o, keep = set(), set(), []
    for r in links.itertuples(index=False):
        if r.row_id in used_r or r.obs_id in used_o:
            continue
        used_r.add(r.row_id)
        used_o.add(r.obs_id)
        keep.append(r)
    return pd.DataFrame(keep, columns=links.columns)


def _link_by_name(
    backbone: pd.DataFrame,
    other: pd.DataFrame,
    name_min: float,
    name_min_same_op: float,
    centroid_km: float,
    source: str,
    require_operator: bool = False,
) -> pd.DataFrame:
    """Greedy 1:1 links for records without a source coordinate (state block, centroid consistency)."""
    rows = []
    for st, sub in other.groupby("state", dropna=False):
        cand = backbone[backbone["state"] == st] if isinstance(st, str) else backbone.iloc[0:0]
        if cand.empty:
            continue
        for orow in sub.itertuples(index=False):
            for br in cand.itertuples(index=False):
                rel = matching.operator_relation(br.operator_canon, orow.operator_canon)
                if rel == "conflict" or (require_operator and rel != "same"):
                    continue
                code = bool(
                    (set(str(orow.codes or "").split("|")) & set(str(br.codes or "").split("|")))
                    - {""}
                )
                sim = matching.pair_name_sim(
                    br.name, br.operator_canon, orow.name, orow.operator_canon
                )
                thr = name_min_same_op if rel == "same" else name_min
                if not code and sim < thr:
                    continue
                d = math.nan
                if (
                    not (isinstance(orow.lat, float) and math.isnan(orow.lat))
                    and orow.lat is not None
                    and not (isinstance(br.lat, float) and math.isnan(br.lat))
                ):
                    d = geo.haversine_km(br.lat, br.lon, orow.lat, orow.lon)
                    if d > centroid_km and not code:
                        continue
                score = 0.5 * (1 if code else 0) + 0.4 * sim + 0.1 * (1 if rel == "same" else 0.5)
                rows.append(
                    dict(
                        row_id=br.row_id,
                        obs_id=orow.obs_id,
                        source=source,
                        rule="code_match" if code else "name_similarity",
                        score=round(score, 4),
                        distance_km=round(d, 4) if not math.isnan(d) else math.nan,
                        name_sim=round(sim, 4),
                    )
                )
    links = pd.DataFrame(
        rows, columns=["row_id", "obs_id", "source", "rule", "score", "distance_km", "name_sim"]
    )
    if links.empty:
        return links
    links = links.sort_values(["score"], ascending=False)
    used_r, used_o, keep = set(), set(), []
    for r in links.itertuples(index=False):
        if r.row_id in used_r or r.obs_id in used_o:
            continue
        used_r.add(r.row_id)
        used_o.add(r.obs_id)
        keep.append(r)
    return pd.DataFrame(keep, columns=links.columns)


# ---------------------------------------------------------------------------------------------
# campus roll-up
# ---------------------------------------------------------------------------------------------
def campus_rollup(rows: pd.DataFrame, link_km: float = 3.0) -> pd.DataFrame:
    """Group rows that share a campus base name (and state) within ``link_km``; campus totals."""
    df = rows.copy()
    df["campus_name"] = df["name"].map(campus_base_name)
    has = df.dropna(subset=["lat", "lon"])
    keys = (has["campus_name"].fillna("") + "|" + has["state"].fillna("")).to_numpy()
    comp = geo.link_components(
        has["lat"].to_numpy(float), has["lon"].to_numpy(float), link_km, keys
    )
    cid = pd.Series(index=df.index, dtype=object)
    cid.loc[has.index] = [f"C{c:05d}" for c in comp]
    nocoord = df.index.difference(has.index)
    for i in nocoord:
        cid.loc[i] = f"N{i:05d}"
    df["campus_id"] = cid
    return refresh_campus_totals(df)


def refresh_campus_totals(rows: pd.DataFrame) -> pd.DataFrame:
    """Recompute totals after role/parent changes without changing campus membership."""
    df = rows.copy()
    active = df if "row_role" not in df else df[df.row_role.eq("facility_row")]
    grp = active.groupby("campus_id")
    df["campus_n_rows"] = df.campus_id.map(grp.size()).fillna(0).astype(int)
    df["campus_capacity_mw"] = df.campus_id.map(grp["capacity_mw"].sum(min_count=1))
    complete = grp["capacity_mw"].agg(lambda s: s.notna().all())
    df["campus_capacity_complete"] = df.campus_id.map(complete).eq(True)
    df.loc[~df["campus_capacity_complete"], "campus_capacity_mw"] = np.nan
    return df


# ---------------------------------------------------------------------------------------------
# full build
# ---------------------------------------------------------------------------------------------
STATUS_ORDER = ["operating", "under_construction", "planned", "on_hold", "unknown"]


#: Curated corrections (data/inputs/datacenters/evidence/national_table_corrections.csv): removal actions and the
#: label they leave in national_removed_rows.csv / national_suppressed_rows.csv.
DROP_ACTIONS = {"drop_duplicate": "curated_duplicate", "drop_not_load": "curated_not_load", "drop_cancelled": "curated_cancelled"}
EDIT_ACTIONS = {"set_capacity": "new_capacity_mw", "set_status": "new_status"}
INVALID_CAPACITY_SOURCE = "curated_invalid_scope"
REVIEW_ACTIONS = ("keep", "unresolved")


def curated_corrections(corrections: pd.DataFrame | None) -> tuple[dict[str, tuple[str, str]], dict[str, dict]]:
    """Removals and field edits of the curated corrections table, keyed by ``obs_id``.

    The table resolves what the link rules cannot: campuses that sources describe with different names, points or
    granularity (``drop_duplicate``, kept row ids in ``duplicate_of``), tracker rows that are generation assets rather
    than load (``drop_not_load``), projects withdrawn or denied after the source snapshot (``drop_cancelled``), and
    capacity or status corrections (``set_capacity`` with ``new_capacity_mw``, ``set_status`` with ``new_status``).
    ``clear_capacity`` with an explicit reason invalidates an incorrectly scoped figure without assigning zero.
    ``keep`` and ``unresolved`` rows document the review and are not applied. Returns ``drops`` (obs_id -> (label,
    kept row ids, empty unless a duplicate)) and ``edits`` (obs_id -> {"capacity_mw": value} or {"status": value}).
    """
    if corrections is None or corrections.empty:
        return {}, {}
    missing = {"action", "obs_id", "duplicate_of", *EDIT_ACTIONS.values()} - set(corrections.columns)
    if missing:
        raise ValueError(f"national table corrections lack columns {sorted(missing)}")
    edit_actions = {*EDIT_ACTIONS, "clear_capacity"}
    unknown = set(corrections["action"]) - set(DROP_ACTIONS) - edit_actions - set(REVIEW_ACTIONS)
    if unknown:
        raise ValueError(f"national table corrections use unknown actions {sorted(unknown)}")
    applied = corrections[corrections["action"].isin([*DROP_ACTIONS, *edit_actions])]
    if applied["obs_id"].isna().any():
        raise ValueError("every applied correction needs an obs_id")
    if not applied["obs_id"].is_unique:
        raise ValueError(f"national table corrections apply to an obs_id twice: {sorted(applied.obs_id[applied.obs_id.duplicated()])[:5]}")
    dup = applied[applied["action"] == "drop_duplicate"]
    if dup["duplicate_of"].isna().any():
        raise ValueError("every drop_duplicate correction needs the row ids it duplicates")
    drops = {str(r.obs_id): (DROP_ACTIONS[r.action], str(r.duplicate_of) if r.action == "drop_duplicate" else "")
             for r in applied[applied["action"].isin(list(DROP_ACTIONS))].itertuples(index=False)}
    edits = {}
    for r in applied[applied["action"].isin(edit_actions)].itertuples(index=False):
        if r.action == "clear_capacity":
            reason = getattr(r, "reason", None)
            if pd.isna(reason) or not str(reason).strip():
                raise ValueError(f"correction clear_capacity of {r.obs_id} needs a reason")
            edits[str(r.obs_id)] = {"clear_capacity_reason": str(reason),
                                    "evidence_url": getattr(r, "evidence_url", None)}
            continue
        value = getattr(r, EDIT_ACTIONS[r.action])
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise ValueError(f"correction {r.action} of {r.obs_id} has no {EDIT_ACTIONS[r.action]}")
        if r.action == "set_status" and value not in ("planned", "under_construction", "operating", "on_hold"):
            raise ValueError(f"correction set_status of {r.obs_id} has status {value!r}; use drop_cancelled for cancelled projects")
        edits[str(r.obs_id)] = {"capacity_mw": float(value)} if r.action == "set_capacity" else {"status": str(value)}
    return drops, edits


def build_national(ledger: pd.DataFrame, pnnl: pd.DataFrame, corrections: pd.DataFrame | None = None) -> dict:
    led = ledger.copy()
    drops, edits = curated_corrections(corrections)
    cv = led[led["source"] == "cleanview"].copy()
    kept, removed = clean_backbone(cv)
    kept["row_id"] = kept["source_record_id"]
    kept["in_cleanview"] = True

    # --- links -------------------------------------------------------------------------------
    backbone_obs = kept.set_index("row_id")["obs_id"].to_dict()

    ca = led[led["source"] == "computeatlas"]
    ca_active = ca[ca["status"] != "cancelled"]
    ca_links = _link_by_geo(
        kept,
        ca_active,
        radius_km=2.0,
        name_min=0.6,
        close_km=0.5,
        source="computeatlas",
    )
    # Second pass at campus scale: a ComputeAtlas record that names the same campus as a Cleanview row but
    # sits 2-10 km away (large campuses, different entrance / parcel points) would otherwise be appended as a new
    # facility and counted twice. Near-identical names are required at this distance.
    ca_rest = ca_active[~ca_active["obs_id"].isin(ca_links["obs_id"])]
    ca_links2 = _link_by_geo(
        kept[~kept["row_id"].isin(ca_links["row_id"])],
        ca_rest,
        radius_km=CAMPUS_LINK_KM,
        name_min=CAMPUS_NAME_MIN,
        close_km=0.0,
        source="computeatlas",
    )
    if len(ca_links2):
        ca_links2["rule"] = "campus_scale_" + ca_links2["rule"].astype(str)
        ca_links = pd.concat([ca_links, ca_links2], ignore_index=True)
    sc = led[(led["source"] == "servercountry") & (led["status"] != "cancelled")]
    sc_links = _link_by_name(
        kept, sc, name_min=0.7, name_min_same_op=0.5, centroid_km=30.0, source="servercountry"
    )
    at = led[(led["source"] == "aterio") & ~led["status"].isin(["cancelled", "land_bank"])]
    at_src = at[at["coord_kind"] == "source"]
    at_links = pd.concat(
        [
            _link_by_geo(kept, at_src, radius_km=2.0, name_min=0.6, close_km=0.3, source="aterio"),
            _link_by_name(
                kept,
                at[at["coord_kind"] != "source"],
                name_min=0.75,
                name_min_same_op=0.6,
                centroid_km=60.0,
                source="aterio",
                require_operator=True,
            ),
        ],
        ignore_index=True,
    )
    at_links = (
        at_links.sort_values("score", ascending=False)
        .drop_duplicates("row_id")
        .drop_duplicates("obs_id")
    )
    ep = led[led["source"] == "epoch"]
    ep_links = _link_by_name(
        kept, ep, name_min=0.6, name_min_same_op=0.45, centroid_km=60.0, source="epoch"
    )
    pr = led[led["source"] == "primary"]
    pr_links = _link_by_name(
        kept, pr, name_min=0.6, name_min_same_op=0.45, centroid_km=60.0, source="primary"
    )

    # PNNL: reuse the task-1 object-level matches (obs_id of the matched Cleanview row) + proximity
    pn = pnnl[~pnnl["exclude_from_analysis"]].copy()
    direct = pn[pn["match_obs_id"].astype(str).str.startswith("cleanview:")][
        ["key", "match_obs_id"]
    ]
    direct = direct.rename(columns={"match_obs_id": "obs_id"})
    cv_obs_to_row = dict(zip(kept["obs_id"], kept["row_id"], strict=False))
    direct["row_id"] = direct["obs_id"].map(cv_obs_to_row)
    direct = direct.dropna(subset=["row_id"])
    pn_geo = pn.rename(columns={"key": "obs_id", "state_abb": "state"})[
        ["obs_id", "name", "operator_canon", "state", "lat", "lon", "codes"]
    ]
    pn_geo = pn_geo[~pn_geo["obs_id"].isin(direct["key"])]
    pn_links = _link_by_geo(kept, pn_geo, radius_km=1.5, name_min=0.5, close_km=0.3, source="pnnl")
    pn_links = pn_links[~pn_links["row_id"].isin(direct["row_id"])]
    pnnl_links = pd.concat(
        [
            direct.assign(
                source="pnnl",
                rule="task1_object_match",
                score=1.0,
                distance_km=np.nan,
                name_sim=np.nan,
            ).rename(columns={"key": "pnnl_key"})[
                ["row_id", "pnnl_key", "source", "rule", "score", "distance_km", "name_sim"]
            ],
            pn_links.rename(columns={"obs_id": "pnnl_key"}),
        ],
        ignore_index=True,
    )

    links = pd.concat([ca_links, sc_links, at_links, ep_links, pr_links], ignore_index=True)

    # --- field completion --------------------------------------------------------------------
    ledx = led.set_index("obs_id")
    kept = kept.set_index("row_id")
    for col in (
        "linked_computeatlas",
        "linked_servercountry",
        "linked_aterio",
        "linked_epoch",
        "linked_primary",
    ):
        kept[col] = None
    kept["capacity_alternatives"] = ""
    kept["status_conflict"] = None
    kept["linked_statuses"] = ""
    kept["operator_source"] = np.where(kept["operator_canon"].notna(), "cleanview", None)
    kept["capacity_source"] = np.where(kept["capacity_mw"].notna(), "cleanview", None)
    kept["capacity_basis"] = kept["capacity_basis"].where(kept["capacity_mw"].notna(), None)
    kept["coord_source"] = np.where(kept["lat"].notna(), "cleanview", None)
    kept["sqft"] = np.nan
    kept["sqft_source"] = None
    kept["year_operational"], kept["year_expected"] = zip(
        *kept["year"].map(parse_year), strict=False
    )
    priority = {"primary": 0, "epoch": 1, "computeatlas": 2, "servercountry": 3, "aterio": 4}
    has_peer = campus_peers(kept)
    by_row = links.groupby("row_id")
    for rid, sub in by_row:
        alts, statuses = [], []
        for r in sub.sort_values("source", key=lambda s: s.map(priority)).itertuples(index=False):
            o = ledx.loc[r.obs_id]
            kept.at[rid, f"linked_{r.source}"] = r.obs_id
            if (
                kept.at[rid, "operator_canon"] is None
                or isinstance(kept.at[rid, "operator_canon"], float)
            ) and isinstance(o["operator_canon"], str):
                kept.at[rid, "operator_canon"] = o["operator_canon"]
                kept.at[rid, "operator_source"] = r.source
            if not math.isnan(float(o["capacity_mw"])) if o["capacity_mw"] is not None else False:
                alts.append(f"{r.source}:{o['capacity_mw']:g}MW[{o['capacity_basis']}]")
                cur_src = kept.at[rid, "capacity_source"]
                cur_rank = priority.get(cur_src, 9) if cur_src != "cleanview" else 2.5
                missing = kept.at[rid, "capacity_mw"] is None or (
                    isinstance(kept.at[rid, "capacity_mw"], float) and math.isnan(kept.at[rid, "capacity_mw"])
                )
                # A campus-scope figure must not raise a row's own figure, nor fill a building / phase row or a row
                # that shares its campus with other backbone rows (``campus_peers``): the campus total would then be
                # repeated on every row it covers (kept as an alternative only). The raise guard holds for every row
                # scope, because tracker scope labels do not say whether a row is the whole campus ("QTS Lakeview
                # LKV4-DC1" reads as a campus; "Nebius Ridgeway Campus - Expansion" is one of five rows of its
                # campus). A smaller figure cannot be such a total and may still correct the row; a lone row of
                # another scope may still take a missing figure.
                campus_on_building = o.get("scope") == "campus" and (
                    (missing and (kept.at[rid, "scope"] == "building" or bool(has_peer.get(rid, False))))
                    or (not missing and float(o["capacity_mw"]) > float(kept.at[rid, "capacity_mw"])))
                # Campus-scale links (2-10 km, second pass) are looser: they may fill a missing capacity but never
                # replace the backbone's own figure (a ComputeAtlas building number must not shrink a campus total).
                loose = str(getattr(r, "rule", "")).startswith("campus_scale_")
                if not campus_on_building and (missing or (not loose and priority[r.source] < cur_rank)):
                    kept.at[rid, "capacity_mw"] = float(o["capacity_mw"])
                    kept.at[rid, "capacity_basis"] = o["capacity_basis"]
                    kept.at[rid, "capacity_source"] = r.source
            if isinstance(o["status"], str):
                statuses.append(o["status"])
            if (
                (
                    kept.at[rid, "lat"] is None
                    or (isinstance(kept.at[rid, "lat"], float) and math.isnan(kept.at[rid, "lat"]))
                )
                and o["coord_kind"] == "source"
                and not math.isnan(float(o["lat"]))
            ):
                kept.at[rid, "lat"], kept.at[rid, "lon"], kept.at[rid, "coord_source"] = (
                    o["lat"],
                    o["lon"],
                    r.source,
                )
                kept.at[rid, "coord_kind"] = o["coord_kind"]
            if r.source == "aterio" and o["sqft"] is not None and not math.isnan(float(o["sqft"])):
                kept.at[rid, "sqft"], kept.at[rid, "sqft_source"] = (
                    float(o["sqft"]),
                    "aterio_dc_space_multi_floor",
                )
            if (
                r.source == "servercountry"
                and isinstance(o["year"], str)
                and kept.at[rid, "year_operational"] is None
                and kept.at[rid, "year_expected"] is None
            ):
                y = re.search(r"(\d{4})", o["year"])
                if y:
                    if o["status"] == "operating":
                        kept.at[rid, "year_operational"] = int(y.group(1))
                    else:
                        kept.at[rid, "year_expected"] = int(y.group(1))
        kept.at[rid, "capacity_alternatives"] = "; ".join(alts)
        kept.at[rid, "linked_statuses"] = ",".join(statuses)
        new_status, conflict = refine_status(kept.at[rid, "status"], statuses)
        kept.at[rid, "status"], kept.at[rid, "status_conflict"] = new_status, conflict
    kept = kept.reset_index()

    # PNNL keys per row
    pk = pnnl_links.groupby("row_id")["pnnl_key"].agg(lambda s: "|".join(sorted(set(s))))
    kept["pnnl_keys"] = kept["row_id"].map(pk)
    kept["in_pnnl"] = kept["pnnl_keys"].notna()

    # Curated removals in the backbone leave after linking, so the records linked to them are not appended later.
    suppressed_by_backbone = []
    backbone_drop = kept["obs_id"].isin(drops)
    if backbone_drop.any():
        gone = kept[backbone_drop]
        if gone["pnnl_keys"].notna().any():
            raise ValueError(f"curated removals {sorted(gone.loc[gone.pnnl_keys.notna(), 'row_id'])} carry PNNL links; "
                             "move the links to the kept row before dropping them")
        merged = {}
        for r in gone.itertuples(index=False):
            for keeper in filter(None, drops[r.obs_id][1].split("|")):
                merged.setdefault(keeper, []).append(str(r.source_record_id))
        kept["merged_record_ids"] = [
            ",".join(x for x in [m, *merged.get(rid, [])] if x) for rid, m in zip(kept["row_id"], kept["merged_record_ids"], strict=True)
        ]
        moved = gone.assign(removal_reason=[f"{drops[o][0]}_of:{drops[o][1]}" if drops[o][1] else drops[o][0] for o in gone["obs_id"]])
        removed = pd.concat([removed, moved.reindex(columns=removed.columns)], ignore_index=True)
        for link in links[links["row_id"].isin(gone["row_id"])].itertuples(index=False):
            observation = ledx.loc[link.obs_id]
            label, target = drops[backbone_obs[link.row_id]]
            suppressed_by_backbone.append(dict(
                obs_id=link.obs_id, source=observation["source"], name=observation["name"],
                state=observation["state"], status=observation["status"], capacity_mw=observation["capacity_mw"],
                reason=f"{label}_via_backbone:{link.row_id}", matched_record=target or link.row_id))
        kept = kept[~backbone_drop].reset_index(drop=True)
        links = links[~links["row_id"].isin(gone["row_id"])]
        pnnl_links = pnnl_links[~pnnl_links["row_id"].isin(gone["row_id"])]

    # --- appended rows from Compute Atlas / Server Country ------------------------------------
    used_ca = set(ca_links["obs_id"])
    used_sc = set(sc_links["obs_id"])
    # A project that Cleanview lists as cancelled must not come back through another source's stale
    # planned / under-construction record (same project name in the same state, within 30 km).
    cancel_cols = [c for c in ("source_record_id", "name", "state", "operator_canon", "lat", "lon") if c in removed.columns]
    cancelled_rows = removed.loc[removed["removal_reason"] == "cancelled_in_source", cancel_cols]
    suppressed = suppressed_by_backbone

    def cancelled_match(o):
        return cancelled_backbone_match(o.name, o.state, cancelled_rows, operator=o.operator_canon, lat=o.lat, lon=o.lon)

    def suppress(o, reason, matched):
        suppressed.append(dict(obs_id=o.obs_id, source=o.source, name=o.name, state=o.state, status=o.status,
                               capacity_mw=o.capacity_mw, reason=reason, matched_record=matched))

    ca_pool = ca[(~ca["obs_id"].isin(used_ca)) & (ca["status"] != "cancelled")]
    sc_pool = sc[~sc["obs_id"].isin(used_sc)]
    ca_cancelled = {o.obs_id: m for o in ca_pool.itertuples(index=False) if (m := cancelled_match(o)) is not None}
    sc_cancelled = {o.obs_id: m for o in sc_pool.itertuples(index=False) if (m := cancelled_match(o)) is not None}
    # Server Country records were only ever compared with the Cleanview backbone; a campus that both ComputeAtlas and
    # Server Country add is a duplicate between the appended rows themselves. The ComputeAtlas side includes rows
    # suppressed as cancelled, so a cancelled project's Server Country twin is removed with it.
    ca_as_backbone = ca_pool.assign(row_id="CA:" + ca_pool["source_record_id"].astype(str))
    sc_dups = _link_by_name(
        ca_as_backbone, sc_pool[~sc_pool["obs_id"].isin(sc_cancelled)], name_min=CAMPUS_NAME_MIN, name_min_same_op=0.75,
        centroid_km=30.0, source="servercountry",
    )
    sc_dups["rule"] = "duplicate_of_appended_computeatlas_" + sc_dups["rule"].astype(str)
    ca_obs_by_row = dict(zip(ca_as_backbone["row_id"], ca_as_backbone["obs_id"], strict=True))
    twin_of_cancelled = sc_dups["row_id"].map(ca_obs_by_row).isin(ca_cancelled)
    sc_twin_row = dict(zip(sc_dups["obs_id"], sc_dups["row_id"], strict=True))
    for o in sc_pool[sc_pool["obs_id"].isin(sc_dups["obs_id"])].itertuples(index=False):
        row = sc_twin_row[o.obs_id]
        ca_obs = ca_obs_by_row[row]
        if ca_obs in drops:
            # The Compute Atlas twin is removed by a curated correction: the Server Country record leaves with the same
            # label and points to the rows that correction keeps (to the twin itself when it keeps none).
            suppress(o, drops[ca_obs][0], drops[ca_obs][1] or row)
        else:
            suppress(o, "duplicate_of_cancelled_computeatlas_row" if ca_obs in ca_cancelled
                     else "duplicate_of_appended_computeatlas_row", row)
    sc_dups = sc_dups[~twin_of_cancelled.to_numpy()]
    sc_by_ca_row = dict(zip(sc_dups["row_id"], sc_dups["obs_id"], strict=False))
    for o in ca_pool[ca_pool["obs_id"].isin(ca_cancelled)].itertuples(index=False):
        suppress(o, "cancelled_in_cleanview_backbone", ca_cancelled[o.obs_id])
    for o in sc_pool[sc_pool["obs_id"].isin(sc_cancelled)].itertuples(index=False):
        suppress(o, "cancelled_in_cleanview_backbone", sc_cancelled[o.obs_id])
    ca_append = ca_pool[~ca_pool["obs_id"].isin(ca_cancelled)]
    sc_append = sc_pool[~sc_pool["obs_id"].isin(sc_cancelled) & ~sc_pool["obs_id"].isin(sc_twin_row)]
    for pool in (ca_append, sc_append):
        for o in pool[pool["obs_id"].isin(drops)].itertuples(index=False):
            suppress(o, drops[o.obs_id][0], drops[o.obs_id][1] or None)
    applied = set(removed.loc[removed["removal_reason"].astype(str).str.startswith("curated_"), "obs_id"])
    applied |= set(ca_append["obs_id"]).union(sc_append["obs_id"]).intersection(drops)
    stale = sorted(set(drops) - applied)
    if stale:
        raise ValueError(f"national table corrections {stale[:5]} (of {len(stale)}) are no longer backbone or appended rows; "
                         "review the corrections against the current ledger")
    ca_append = ca_append[~ca_append["obs_id"].isin(drops)]
    sc_append = sc_append[~sc_append["obs_id"].isin(drops)]
    extra = []
    for o in ca_append.itertuples(index=False):
        extra.append(
            dict(
                row_id=f"CA:{o.source_record_id}",
                source_record_id=o.source_record_id,
                obs_id=o.obs_id,
                name=o.name,
                operator_canon=o.operator_canon,
                state=o.state,
                county=None,
                city=o.city,
                lat=o.lat,
                lon=o.lon,
                coord_source="computeatlas",
                coord_kind=o.coord_kind,
                capacity_mw=o.capacity_mw,
                capacity_basis="unspecified" if not math.isnan(float(o.capacity_mw)) else None,
                capacity_source="computeatlas" if not math.isnan(float(o.capacity_mw)) else None,
                status=o.status,
                url=o.url,
                notes=o.notes,
                in_cleanview=False,
                appended_from="computeatlas",
                operator_source="computeatlas",
                linked_servercountry=sc_by_ca_row.get(f"CA:{o.source_record_id}"),
                year_operational=None,
                year_expected=int(str(o.year)[:4])
                if isinstance(o.year, str) and o.status != "operating" and str(o.year)[:4].isdigit()
                else None,
            )
        )
        twin = sc_by_ca_row.get(f"CA:{o.source_record_id}")
        if twin is not None:
            absorb_servercountry_twin(extra[-1], ledx.loc[twin])
    for o in sc_append.itertuples(index=False):
        extra.append(
            dict(
                row_id=f"SC:{o.source_record_id}",
                source_record_id=o.source_record_id,
                obs_id=o.obs_id,
                name=o.name,
                operator_canon=o.operator_canon,
                state=o.state,
                county=None,
                city=o.city,
                lat=o.lat,
                lon=o.lon,
                coord_source=o.coord_kind if o.coord_kind != "none" else None,
                coord_kind=o.coord_kind,
                capacity_mw=o.capacity_mw,
                capacity_basis=o.capacity_basis if not math.isnan(float(o.capacity_mw)) else None,
                capacity_source="servercountry" if not math.isnan(float(o.capacity_mw)) else None,
                status=o.status,
                url=o.url,
                notes=o.notes,
                in_cleanview=False,
                appended_from="servercountry",
                operator_source="servercountry",
                year_operational=int(o.year[:4])
                if isinstance(o.year, str) and o.status == "operating" and o.year[:4].isdigit()
                else None,
                year_expected=int(o.year[:4])
                if isinstance(o.year, str) and o.status != "operating" and o.year[:4].isdigit()
                else None,
            )
        )
    extra_df = pd.DataFrame(extra)
    kept["appended_from"] = None
    table = pd.concat([kept, extra_df], ignore_index=True)

    # PNNL proximity for appended rows too
    app = table[~table["in_cleanview"].astype(bool)].dropna(subset=["lat", "lon"])
    if len(app):
        pn_geo2 = pn.rename(columns={"key": "obs_id", "state_abb": "state"})[
            ["obs_id", "name", "operator_canon", "state", "lat", "lon", "codes"]
        ]
        pn_geo2 = pn_geo2[
            ~pn_geo2["obs_id"].isin(set(pnnl_links["pnnl_key"]))
        ]  # one national row per atlas object
        l2 = _link_by_geo(
            app.assign(codes=""), pn_geo2, radius_km=1.5, name_min=0.5, close_km=0.3, source="pnnl"
        )
        if len(l2):
            pk2 = l2.groupby("row_id")["obs_id"].agg(lambda s: "|".join(sorted(set(s))))
            table["pnnl_keys"] = table["pnnl_keys"].fillna(table["row_id"].map(pk2))
            pnnl_links = pd.concat(
                [pnnl_links, l2.rename(columns={"obs_id": "pnnl_key"})], ignore_index=True
            )
    table["in_pnnl"] = table["pnnl_keys"].notna()

    # Curated capacity / status corrections of kept rows (the replaced value stays in the row's notes).
    stale = sorted(set(edits) - set(table["obs_id"]))
    if stale:
        raise ValueError(f"national table corrections {stale[:5]} (of {len(stale)}) edit rows that are not in the table; "
                         "review the corrections against the current ledger")
    for i in table.index[table["obs_id"].isin(edits)]:
        edit = edits[table.at[i, "obs_id"]]
        if "clear_capacity_reason" in edit:
            note = (f"curated capacity unknown: {edit['clear_capacity_reason']} "
                    f"(was {table.at[i, 'capacity_mw']} MW; basis={table.at[i, 'capacity_basis']}; "
                    f"source={table.at[i, 'capacity_source']})")
            if pd.notna(edit["evidence_url"]):
                note += f"; evidence={edit['evidence_url']}"
            table.at[i, "capacity_mw"] = np.nan
            table.at[i, "capacity_basis"] = "unknown"
            table.at[i, "capacity_source"] = INVALID_CAPACITY_SOURCE
        elif "capacity_mw" in edit:
            before = table.at[i, "capacity_mw"]
            table.at[i, "capacity_mw"], table.at[i, "capacity_basis"], table.at[i, "capacity_source"] = (
                edit["capacity_mw"], "facility_total", "curated")
            note = f"curated capacity {edit['capacity_mw']:g} MW (was {before})"
        else:
            note = f"curated status {edit['status']} (was {table.at[i, 'status']})"
            table.at[i, "status"] = edit["status"]
        table.at[i, "notes"] = f"{note} | {table.at[i, 'notes']}" if isinstance(table.at[i, "notes"], str) else note

    # --- classes, harmonisation, roll-up -----------------------------------------------------
    table["operator_class"] = [
        text.operator_class(o, n)
        for o, n in zip(table["operator_canon"], table["name"], strict=False)
    ]
    table["facility_type"] = np.where(
        table["operator_class"] == "crypto", "crypto_or_hpc_conversion", "data_center"
    )
    from .pnnl_table import CLASS_PUE, IT_BASES

    def harm(row):
        cap = row["capacity_mw"]
        if cap is None or (isinstance(cap, float) and math.isnan(cap)):
            return math.nan, math.nan, "no_capacity"
        pue = CLASS_PUE.get(row["operator_class"], 1.4)
        if row["capacity_basis"] in IT_BASES:
            return float(cap) * pue, float(cap), f"it_basis_x_pue_{pue}"
        return float(cap), float(cap) / pue, f"facility_basis_div_pue_{pue}"

    h = table.apply(harm, axis=1, result_type="expand")
    table["facility_mw_harmonised"], table["it_mw_harmonised"], table["harmonisation_rule"] = (
        h[0],
        h[1],
        h[2],
    )
    table["status_group"] = table["status"].map(lambda s: s if s in STATUS_ORDER else "unknown")
    table = campus_rollup(table)
    table["row_role"] = "facility_row"
    scope = ledx["scope"]
    app_idx = table.index[(~table["in_cleanview"].astype(bool)) & table["lat"].notna()]
    if len(app_idx):
        camp = (
            table[(table["in_cleanview"].astype(bool)) & table["lat"].notna()]
            .groupby("campus_id")
            .agg(
                campus_name=("campus_name", "first"),
                state=("state", "first"),
                lat=("lat", "mean"),
                lon=("lon", "mean"),
                n=("row_id", "size"),
                operators=("operator_canon", lambda s: " / ".join(s.dropna().astype(str).unique())),
            )
            .reset_index()
        )
        camp = camp[camp["n"] >= 2]
        if len(camp):
            tree = BallTree(np.radians(camp[["lat", "lon"]].to_numpy(float)), metric="haversine")
            sub = table.loc[app_idx]
            ind = tree.query_radius(
                np.radians(sub[["lat", "lon"]].to_numpy(float)), r=3.0 / geo.EARTH_RADIUS_KM
            )
            for (i, r), hits in zip(sub.iterrows(), ind, strict=False):
                if scope.get(r["obs_id"]) != "campus":
                    continue
                for h in hits:
                    c = camp.iloc[h]
                    if (
                        c["state"] == r["state"]
                        and matching.operator_relation(c["operators"], r["operator_canon"]) == "same"
                        and text.name_similarity(c["campus_name"], r["campus_name"]) >= 0.6
                    ):
                        table.at[i, "row_role"] = "campus_record_duplicating_backbone_buildings"
                        table.at[i, "campus_id"] = c["campus_id"]
                        table.at[i, "notes"] = (
                            f"campus-scope record covering backbone campus {c['campus_id']} ({int(c['n'])} building rows); excluded from row counts | {r['notes']}"
                        )
                        break
    table = refresh_campus_totals(table)
    table["coordinate_precision"] = np.select(
        [
            table["coord_kind"].eq("source") & table["lat"].notna() & table["lon"].notna(),
            table["coord_kind"].isin(["city_centroid", "county_centroid", "approximate"])
            & table["lat"].notna() & table["lon"].notna(),
        ],
        ["source_point", "centroid_only"],
        "none",
    )
    all_links = pd.concat(
        [links, sc_dups, pnnl_links.rename(columns={"pnnl_key": "obs_id"})], ignore_index=True
    )
    suppressed_df = pd.DataFrame(
        suppressed, columns=["obs_id", "source", "name", "state", "status", "capacity_mw", "reason", "matched_record"]
    )
    keepers = {k for _, kept_ids in drops.values() for k in kept_ids.split("|") if k}
    facility_rows = set(table.loc[table["row_role"] == "facility_row", "row_id"])
    if keepers - facility_rows:
        raise ValueError(f"national table corrections keep rows that are not facility rows of the table: {sorted(keepers - facility_rows)[:5]}")
    return {"table": table, "removed": removed, "links": all_links, "campus": _campus_table(table),
            "suppressed": suppressed_df, "curated_corrections": len(drops) + len(edits)}


def cross_source_near_duplicates(table: pd.DataFrame, radius_km: float = CAMPUS_LINK_KM,
                                 centroid_km: float = 30.0, name_min: float = CAMPUS_NAME_MIN) -> pd.DataFrame:
    """Appended rows that still look like another row of the table: same state, near-identical facility name
    (operator words removed), no operator conflict, within ``radius_km`` (``centroid_km`` when either point is a
    city or county centroid). Diagnostic for the residual double counting after linking."""
    t = table.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    app = t[~t["in_cleanview"].astype(bool)]
    if app.empty or len(t) < 2:
        return pd.DataFrame(columns=["row_id", "other_row_id", "distance_km", "name_sim"])
    tree = BallTree(np.radians(t[["lat", "lon"]].to_numpy(float)), metric="haversine")
    ind, dist = tree.query_radius(np.radians(app[["lat", "lon"]].to_numpy(float)), r=centroid_km / geo.EARTH_RADIUS_KM,
                                  return_distance=True)
    rows = []
    for (i, a), hits, dists in zip(app.iterrows(), ind, dist, strict=False):
        for j, d in zip(hits, dists, strict=False):
            b = t.iloc[j]
            if b["row_id"] == a["row_id"] or b["state"] != a["state"]:
                continue
            d_km = float(d) * geo.EARTH_RADIUS_KM
            centroid = "centroid" in str(a.get("coordinate_precision", "")) or "centroid" in str(b.get("coordinate_precision", ""))
            if d_km > (centroid_km if centroid else radius_km):
                continue
            if matching.operator_relation(a["operator_canon"], b["operator_canon"]) == "conflict":
                continue
            sim = matching.pair_name_sim(a["name"], a["operator_canon"], b["name"], b["operator_canon"])
            if sim >= name_min:
                rows.append(dict(row_id=a["row_id"], other_row_id=b["row_id"], distance_km=round(d_km, 3), name_sim=round(sim, 3)))
    return pd.DataFrame(rows, columns=["row_id", "other_row_id", "distance_km", "name_sim"])


def _campus_table(table: pd.DataFrame) -> pd.DataFrame:
    if "row_role" in table:
        table = table[table.row_role.eq("facility_row")]
    g = table.groupby("campus_id")
    out = g.agg(
        campus_name=("campus_name", "first"),
        state=("state", "first"),
        n_rows=("row_id", "size"),
        operator=(
            "operator_canon",
            lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None,
        ),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        capacity_sum_mw=("capacity_mw", "sum"),
        capacity_complete=("campus_capacity_complete", "all"),
        n_operating=("status_group", lambda s: int((s == "operating").sum())),
        n_under_construction=("status_group", lambda s: int((s == "under_construction").sum())),
        n_planned=("status_group", lambda s: int((s == "planned").sum())),
        facility_mw_harmonised_sum=("facility_mw_harmonised", "sum"),
        row_ids=("row_id", lambda s: "|".join(s)),
        in_pnnl=("in_pnnl", "any"),
    ).reset_index()
    out.loc[~out["capacity_complete"], "capacity_sum_mw"] = np.nan
    return out


#: Reported with the checks but not part of ``passed``: a count that describes the residual overlap after linking.
INFORMATIONAL_CHECKS = ("residual_cross_source_near_duplicates", "curated_corrections_applied")


def validate_national(res: dict, n_cleanview: int) -> dict:
    t, rm = res["table"], res["removed"]
    cancel_cols = [c for c in ("source_record_id", "name", "state", "operator_canon", "lat", "lon") if c in rm.columns]
    cancelled = rm.loc[rm["removal_reason"] == "cancelled_in_source", cancel_cols]
    appended = t[~t["in_cleanview"].astype(bool)]

    def plain(name):
        return text.normalize_name(_PARENTHETICAL.sub("", str(name)))

    # Independent of the suppression rule: an appended row may not carry exactly the name of a cancelled project
    # in the same state.
    cancelled_names = {(plain(n), s) for n, s in zip(cancelled["name"], cancelled["state"], strict=False)}
    revived = [(n, s) for n, s in zip(appended["name"], appended["state"], strict=False) if (plain(n), s) in cancelled_names]
    checks = {
        "conservation_cleanview_rows": int((t["in_cleanview"].astype(bool)).sum()) + len(rm)
        == n_cleanview,
        "row_ids_unique": bool(t["row_id"].is_unique),
        "no_cancelled_rows": bool((t["status"] != "cancelled").all()),
        "no_appended_row_revives_a_cancelled_backbone_project": not revived,
        "every_row_has_name": bool(t["name"].notna().all()),
        "capacity_positive_where_present": bool((t["capacity_mw"].dropna() > 0).all()),
        "campus_ids_cover_all_rows": bool(t["campus_id"].notna().all()),
        "links_unique_per_source_record": bool(
            not res["links"].duplicated(["source", "obs_id"]).any()
        ),
        "residual_cross_source_near_duplicates": int(len(cross_source_near_duplicates(t))),
        "curated_corrections_applied": int(res.get("curated_corrections", 0)),
    }
    checks["passed"] = all(v for k, v in checks.items() if k not in INFORMATIONAL_CHECKS)
    return checks
