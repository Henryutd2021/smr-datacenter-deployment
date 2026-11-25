"""Buyer willingness to pay per delivered MWh, capped by the cheapest clean-firm substitute."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wtp_table(segments: pd.DataFrame, segment_prices: pd.DataFrame, cfg: dict, policy) -> pd.DataFrame:
    w = cfg["wtp"]
    cols = ["segment_id", "buyer_class", "kind", "wholesale_usd_per_mwh", "price_level_usd_per_mwh"]
    df = segment_prices.merge(segments[cols], on="segment_id", how="inner").sort_values(["segment_id", "year"]).reset_index(drop=True)
    carbon = float(policy.carbon_usd_per_t)
    p = df.price_usd_per_mwh.to_numpy(float)
    grid = p + carbon * float(w["grid_emission_t_per_mwh"])
    clean = df.buyer_class.map({k: float(v) for k, v in w["clean_value_usd_per_mwh"].items()}).to_numpy(dtype=float)
    c = w["cfe"]
    avail = bool(c["enabled"]) & (df.year.to_numpy() >= int(c["available_year"]))
    cfe = p + float(c["premium_usd_per_mwh"]) + carbon * float(c["emission_t_per_mwh"])
    p_ref = np.where(avail & (cfe < grid), cfe, grid)
    # a clean buyer pays at most the clean substitute for the clean attribute; mandated premium and uplift are not capped
    full = (np.where(avail, np.minimum(grid + clean, cfe), grid + clean) + float(policy.mandated_premium_usd_per_mwh)
            + float(w["uplift_usd_per_mwh"]))
    green = full + np.where(df.kind.to_numpy() == "existing", 0.0, float(w["speed_value_usd_per_mwh"]))
    # tail and merchant: wholesale on the path's trend plus the policy uplift of the capped reference (C e_grid, or the substitute's)
    trend = p / df.price_level_usd_per_mwh.to_numpy(float)
    tail = float(cfg["finance"]["tail_price_factor"]) * (df.wholesale_usd_per_mwh.to_numpy(float) * trend + (p_ref - p))
    return pd.DataFrame(dict(segment_id=df.segment_id.to_numpy(), year=df.year.to_numpy(), p_ref=p_ref, wtp_full=full, wtp_green=green,
                             tail_price=tail))
