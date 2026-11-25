"""Outside price levels of demand nodes (integrated.demand.outside_price)."""
from pathlib import Path

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import demand
from smr_dc_learning.integrated import price_stack as ps


def test_lmp_mean_is_reported_for_every_row_whatever_the_row_order(monkeypatch):
    """A retail-priced non-ISO row still reports its proxy series' mean LMP, also when it comes first or when no ISO row
    shares the series (ledger EP-L032: the field used to depend on the order in which rows were visited)."""
    series = {"PJM:DOM": [40.0, 60.0], "MISO:LA": [30.0, 30.0]}
    monkeypatch.setattr(demand.lmp, "load_price_series", lambda contract, sid, year: np.array(series[sid]))
    clusters = pd.DataFrame([
        dict(site_id="a", series_id="PJM:DOM", iso="NONISO_SE", state_abb="NC", retail_industrial_usd_per_mwh=70.0),
        dict(site_id="b", series_id="PJM:DOM", iso="PJM", state_abb="VA", retail_industrial_usd_per_mwh=np.nan),
        dict(site_id="c", series_id="MISO:LA", iso="NONISO_SE", state_abb="MS", retail_industrial_usd_per_mwh=65.0),
    ])
    stack = ps.PriceStackConfig(delivery_adder_usd_per_mwh={"default": 8.0}, dollar_year=2024)
    out = demand.outside_price(clusters, Path("unused"), 2024, stack, basis_year=2024, price_index={2024: 1.0})
    out = out.set_index("cluster_id")
    assert out.lmp_mean_usd_per_mwh.to_dict() == {"a": 50.0, "b": 50.0, "c": 30.0}
    assert out.loc["a", "outside_price_basis"] == "retail_eia861" and out.loc["a", "outside_price_usd_per_mwh"] == 70.0
    assert out.loc["b", "outside_price_usd_per_mwh"] == 58.0
