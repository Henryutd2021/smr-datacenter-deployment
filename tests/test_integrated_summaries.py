import pandas as pd
import pytest

from smr_dc_learning.integrated.summaries import demand_waterfall


def test_waterfall_uses_run_year_and_distinguishes_national_from_subset():
    run = {
        "anchor_demand_by_cluster_year": pd.DataFrame({
            "year": [2030], "demand_envelope_mw": [40.0],
            "demand_realized_smr_mw": [5.0], "demand_outside_mw": [35.0],
        }),
        "demand_reconciliation": pd.DataFrame({
            "year": [2030, 2040], "total_avg_mw": [100.0, 200.0],
            "stock_mw": [30.0, 30.0], "announced_modelled_mw": [20.0, 50.0],
            "unannounced_unresolved_mw": [50.0, 120.0],
        }),
    }
    stale = pd.DataFrame([{"stage": "stale_2040", "mw": 200, "note": ""}])
    out = demand_waterfall(run, 2030, stale).set_index("stage")
    assert "stale_2040" not in out.index
    assert out.loc["national_total_2030", "mw"] == 100
    assert out.loc["envelope_in_model_2030", "mw"] == 40
    assert out.loc["national_total_2030", "scope"] == "national"
    assert out.loc["envelope_in_model_2030", "scope"] == "modelled_clusters"
    assert set(out.year) == {2030}


def test_waterfall_falls_back_explicitly_to_executed_year():
    run = {"anchor_demand_by_cluster_year": pd.DataFrame({
        "year": [2031], "demand_envelope_mw": [4],
        "demand_realized_smr_mw": [0], "demand_outside_mw": [4],
    })}
    out = demand_waterfall(run, 2040)
    assert set(out.year) == {2031}
    assert set(out.requested_year) == {2040}
    assert out.iloc[0].mw == pytest.approx(4)
