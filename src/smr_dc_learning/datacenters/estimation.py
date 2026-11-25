"""Tier C estimates: MW per footprint from the matched pairs, campus coverage, class peers.

Densities are medians (P10/P90 as low/high scenarios) per operator class when the class
has at least ``min_n`` pairs, otherwise pooled. Nothing is tuned against the leave-one-out results.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

OBJECT_TIERS = ("A_primary", "A_code", "A_epoch", "A_name", "B_geo")
RATIO_MIN_MW_PER_SQFT = 10e-6  # 10 W/sqft
RATIO_MAX_MW_PER_SQFT = 2000e-6  # 2,000 W/sqft


def training_pairs(table: pd.DataFrame) -> pd.DataFrame:
    """Building objects with an object-level observation of their own (not an allocated share), a
    mapped footprint and a plausible MW/sqft ratio."""
    t = table[
        (table["layer"] == "building")
        & table["capacity_tier"].isin(OBJECT_TIERS)
        & table["allocation_method"].isin(["matched_observation", "direct_evidence"])
    ].copy()
    t["capacity_mw"] = pd.to_numeric(t["capacity_mw"], errors="coerce")
    t = t[(t["capacity_mw"] > 0) & (t["sqft"] > 0)]
    # a "site"-scope record next to one building of a multi-building group may describe the whole site
    if "match_scope" in t.columns:
        ambiguous = (t["match_scope"] == "site") & (t["group_n_objects"] > 1)
        t = t[~ambiguous]
    t["mw_per_sqft"] = t["capacity_mw"] / t["sqft"]
    t["ratio_outlier"] = ~t["mw_per_sqft"].between(RATIO_MIN_MW_PER_SQFT, RATIO_MAX_MW_PER_SQFT)
    cols = [
        "key",
        "operator_class",
        "sqft",
        "capacity_mw",
        "mw_per_sqft",
        "ratio_outlier",
        "capacity_tier",
        "match_source",
        "capacity_basis",
    ]
    return t[[c for c in cols if c in t.columns]].reset_index(drop=True)


def _stats(ratios: pd.Series) -> dict:
    r = ratios.dropna().to_numpy(float)
    return {
        "n": int(r.size),
        "median_mw_per_sqft": float(np.median(r)),
        "p10_mw_per_sqft": float(np.percentile(r, 10)),
        "p90_mw_per_sqft": float(np.percentile(r, 90)),
        "median_w_per_sqft": float(np.median(r) * 1e6),
    }


def fit_density(pairs: pd.DataFrame, min_n: int = 8) -> dict:
    p = pairs.copy()
    if "ratio_outlier" in p.columns:
        p = p[~p["ratio_outlier"]]
    p["mw_per_sqft"] = p["capacity_mw"] / p["sqft"]
    classes = {}
    for cls, sub in p.groupby("operator_class"):
        if len(sub) >= min_n:
            classes[cls] = _stats(sub["mw_per_sqft"])
    return {"min_n": min_n, "classes": classes, "pooled": _stats(p["mw_per_sqft"])}


def loo_validation(pairs: pd.DataFrame, min_n: int = 8) -> pd.DataFrame:
    p = pairs.copy()
    if "ratio_outlier" in p.columns:
        p = p[~p["ratio_outlier"]]
    p = p.reset_index(drop=True)
    p["mw_per_sqft"] = p["capacity_mw"] / p["sqft"]
    rows = []
    for i, r in p.iterrows():
        rest = p.drop(index=i)
        same = rest[rest["operator_class"] == r["operator_class"]]
        if len(same) >= min_n:
            dens, pool = float(np.median(same["mw_per_sqft"])), r["operator_class"]
        else:
            dens, pool = float(np.median(rest["mw_per_sqft"])), "pooled"
        pred = dens * r["sqft"]
        rows.append(
            dict(
                key=r["key"],
                operator_class=r["operator_class"],
                sqft=r["sqft"],
                actual_mw=r["capacity_mw"],
                predicted_mw=pred,
                abs_pct_error=abs(pred - r["capacity_mw"]) / r["capacity_mw"],
                density_pool=pool,
            )
        )
    return pd.DataFrame(rows)


def fit_campus_coverage(objects: pd.DataFrame, lo: float = 0.02, hi: float = 0.8) -> dict:
    """Building footprint / land area for campuses with at least one mapped building inside."""
    c = objects[
        (objects["layer"] == "campus")
        & (objects["group_footprint_sqft"] > 0)
        & (objects["group_n_objects"] >= 2)
    ]
    cov = (c["group_footprint_sqft"] / c["sqft"]).astype(float)
    cov = cov[cov.between(lo, hi)]
    if cov.empty:
        return {
            "n": 0,
            "median": 0.2,
            "p10": 0.07,
            "p90": 0.44,
            "note": "no_mapped_campuses_default_used",
        }
    return {
        "n": int(cov.size),
        "median": float(np.median(cov)),
        "p10": float(np.percentile(cov, 10)),
        "p90": float(np.percentile(cov, 90)),
    }


def class_peers(table: pd.DataFrame, min_n: int = 8) -> dict:
    """Median matched building capacity per operator class (for points without any area)."""
    t = table[(table["layer"] == "building") & table["capacity_tier"].isin(OBJECT_TIERS)].copy()
    t["capacity_mw"] = pd.to_numeric(t["capacity_mw"], errors="coerce")
    t = t[t["capacity_mw"] > 0]
    out = {}
    for cls, sub in t.groupby("operator_class"):
        if len(sub) >= min_n:
            out[cls] = {
                "n": len(sub),
                "median_mw": float(sub["capacity_mw"].median()),
                "p10_mw": float(sub["capacity_mw"].quantile(0.1)),
                "p90_mw": float(sub["capacity_mw"].quantile(0.9)),
            }
    out["pooled"] = {
        "n": len(t),
        "median_mw": float(t["capacity_mw"].median()) if len(t) else math.nan,
        "p10_mw": float(t["capacity_mw"].quantile(0.1)) if len(t) else math.nan,
        "p90_mw": float(t["capacity_mw"].quantile(0.9)) if len(t) else math.nan,
    }
    return out


def _density_for(cls: str, model: dict) -> tuple[dict, str]:
    if cls in model["classes"]:
        return model["classes"][cls], cls
    return model["pooled"], "pooled"


def estimate_unmatched(
    objects: pd.DataFrame, model: dict, coverage: dict, peers: dict
) -> pd.DataFrame:
    """Estimates for every object in ``objects`` (callers pass the unmatched subset)."""
    rows = []
    for r in objects.itertuples(index=False):
        cls = r.operator_class if isinstance(r.operator_class, str) else "unknown"
        sqft = float(r.sqft) if r.sqft == r.sqft and r.sqft is not None else 0.0
        fp = float(getattr(r, "group_footprint_sqft", 0.0) or 0.0)
        d, pool = _density_for(cls, model)
        if r.layer == "building" and sqft > 0:
            rows.append(
                dict(
                    key=r.key,
                    estimate_mw=sqft * d["median_mw_per_sqft"],
                    estimate_low_mw=sqft * d["p10_mw_per_sqft"],
                    estimate_high_mw=sqft * d["p90_mw_per_sqft"],
                    estimate_method="building_footprint_x_density",
                    capacity_tier="C_area",
                    density_pool=pool,
                    density_mw_per_sqft=d["median_mw_per_sqft"],
                    peer_n=d["n"],
                    area_used_sqft=sqft,
                    area_used_kind="mapped_building_footprint",
                )
            )
        elif r.layer == "campus" and sqft > 0:
            fp_mid = max(fp, sqft * coverage["median"])
            fp_lo = max(fp, sqft * coverage["p10"])
            fp_hi = max(fp, sqft * coverage["p90"])
            method = (
                "campus_mapped_footprint_x_density"
                if fp >= sqft * coverage["median"]
                else "campus_land_x_coverage_x_density"
            )
            rows.append(
                dict(
                    key=r.key,
                    estimate_mw=fp_mid * d["median_mw_per_sqft"],
                    estimate_low_mw=fp_lo * d["p10_mw_per_sqft"],
                    estimate_high_mw=fp_hi * d["p90_mw_per_sqft"],
                    estimate_method=method,
                    capacity_tier="C_area",
                    density_pool=pool,
                    density_mw_per_sqft=d["median_mw_per_sqft"],
                    peer_n=d["n"],
                    area_used_sqft=fp_mid,
                    area_used_kind="estimated_building_footprint_from_land"
                    if method.startswith("campus_land")
                    else "mapped_building_footprint_sum",
                )
            )
        else:
            pk = peers.get(cls) or peers["pooled"]
            ppool = cls if cls in peers else "pooled"
            rows.append(
                dict(
                    key=r.key,
                    estimate_mw=pk["median_mw"],
                    estimate_low_mw=pk["p10_mw"],
                    estimate_high_mw=pk["p90_mw"],
                    estimate_method="class_peer_median_no_area",
                    capacity_tier="C_class_median",
                    density_pool=ppool,
                    density_mw_per_sqft=math.nan,
                    peer_n=pk["n"],
                    area_used_sqft=math.nan,
                    area_used_kind="none",
                )
            )
    return pd.DataFrame(rows)
