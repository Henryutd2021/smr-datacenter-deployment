"""Density fitting, leave-one-out validation and estimates for unmatched objects (datacenters.estimation)."""

import numpy as np
import pandas as pd

from smr_dc_learning.datacenters import estimation


def _pairs():
    rows = []
    for i in range(10):  # wholesale: exactly 100 W/sqft
        rows.append(
            dict(
                key=f"w{i}",
                operator_class="wholesale",
                sqft=100000.0 + 10000 * i,
                capacity_mw=(100000.0 + 10000 * i) * 100 / 1e6,
            )
        )
    for i in range(3):  # retail: too few pairs for its own density
        rows.append(dict(key=f"r{i}", operator_class="retail_colo", sqft=50000.0, capacity_mw=2.5))
    return pd.DataFrame(rows)


def test_fit_density_uses_class_when_enough_pairs_else_pooled():
    model = estimation.fit_density(_pairs(), min_n=8)
    assert model["classes"]["wholesale"]["n"] == 10
    assert abs(model["classes"]["wholesale"]["median_mw_per_sqft"] - 1e-4) < 1e-12
    assert "retail_colo" not in model["classes"]
    assert model["pooled"]["n"] == 13
    assert (
        model["pooled"]["p10_mw_per_sqft"]
        <= model["pooled"]["median_mw_per_sqft"]
        <= model["pooled"]["p90_mw_per_sqft"]
    )


def test_loo_validation_is_exact_for_constant_density():
    res = estimation.loo_validation(_pairs(), min_n=8)
    w = res[res.operator_class == "wholesale"]
    assert len(w) == 10 and (w.abs_pct_error < 1e-9).all()
    assert set(res.columns) >= {
        "key",
        "operator_class",
        "actual_mw",
        "predicted_mw",
        "abs_pct_error",
        "density_pool",
    }


def test_campus_coverage_from_mapped_campuses():
    objs = pd.DataFrame(
        {
            "key": ["campus:1", "campus:2", "campus:3", "building:1"],
            "layer": ["campus", "campus", "campus", "building"],
            "sqft": [1e7, 2e7, 5e6, 1e5],
            "group_footprint_sqft": [2e6, 2e6, 0.0, 1e5],
            "group_n_objects": [3, 2, 1, 1],
        }
    )
    cov = estimation.fit_campus_coverage(objs)
    assert cov["n"] == 2
    assert abs(cov["median"] - 0.15) < 1e-9  # (0.2 + 0.1) / 2 with two samples
    assert cov["p10"] <= cov["median"] <= cov["p90"]


def test_estimate_buildings_campuses_and_points():
    model = estimation.fit_density(_pairs(), min_n=8)
    cov = {"n": 2, "median": 0.2, "p10": 0.1, "p90": 0.4}
    peers = {
        "wholesale": {"n": 10, "median_mw": 15.0, "p10_mw": 10.0, "p90_mw": 19.0},
        "pooled": {"n": 13, "median_mw": 12.0, "p10_mw": 2.5, "p90_mw": 19.0},
    }
    objs = pd.DataFrame(
        {
            "key": ["building:a", "campus:b", "campus:c", "point:d", "point:e"],
            "layer": ["building", "campus", "campus", "point", "point"],
            "operator_class": ["wholesale", "wholesale", "hyperscale", "wholesale", "unknown"],
            "sqft": [100000.0, 1e7, 1e7, np.nan, np.nan],
            "group_footprint_sqft": [100000.0, 3e6, 0.0, 0.0, 0.0],
        }
    )
    est = estimation.estimate_unmatched(objs, model, cov, peers).set_index("key")
    assert abs(est.loc["building:a", "estimate_mw"] - 10.0) < 1e-9
    assert est.loc["building:a", "capacity_tier"] == "C_area"
    # campus b: mapped footprint 3e6 exceeds land x coverage (2e6) -> footprint floor applies
    assert abs(est.loc["campus:b", "estimate_mw"] - 300.0) < 1e-9
    assert est.loc["campus:b", "estimate_method"].startswith("campus_")
    # campus c: hyperscale has no class density -> pooled density on 2e6 footprint
    pooled = model["pooled"]["median_mw_per_sqft"]
    assert abs(est.loc["campus:c", "estimate_mw"] - 2e6 * pooled) < 1e-9
    assert (
        est.loc["point:d", "estimate_mw"] == 15.0
        and est.loc["point:d", "capacity_tier"] == "C_class_median"
    )
    assert est.loc["point:e", "estimate_mw"] == 12.0
    assert (est.estimate_low_mw <= est.estimate_mw).all() and (
        est.estimate_mw <= est.estimate_high_mw
    ).all()
