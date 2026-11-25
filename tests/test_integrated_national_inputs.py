import pandas as pd
import pytest

from smr_dc_learning.integrated.national_inputs import build_price_paths, build_supply_cohorts


def test_unknown_contract_is_explicit_and_not_a_fabricated_expiry(tmp_path):
    panel = pd.DataFrame(dict(cluster_id=["a", "b"], year=[2026, 2026], demand_existing_mw=[12., 0.]))
    cohorts = build_supply_cohorts(tmp_path, {"demand": {"data_vintage_year": 2026}}, panel)
    assert len(cohorts) == 1
    assert cohorts.contract_end_year.isna().all()
    assert cohorts.load_mw.iloc[0] == 12
    assert "unknown" in cohorts.evidence_status.iloc[0]
    assert "contract_case" not in cohorts  # run-level structural overrides remain effective


def test_external_contracts_require_complete_stock_coverage(tmp_path):
    path = tmp_path / "cohorts.csv"
    pd.DataFrame(dict(cluster_id=["a"], load_mw=[10.])).to_csv(path, index=False)
    panel = pd.DataFrame(dict(cluster_id=["a", "b"], year=[2026, 2026], demand_existing_mw=[12., 2.]))
    with pytest.raises(ValueError, match="reconcile"):
        build_supply_cohorts(tmp_path, {"demand": {"data_vintage_year": 2026}, "inputs": {"supply_cohorts": str(path)}}, panel)


def test_price_paths_use_regional_levels_and_common_real_index():
    attrs = pd.DataFrame(dict(cluster_id=["a", "b"], region=["R", "R"], outside_price_usd_per_mwh=[50., 100.]))
    index = pd.DataFrame(dict(year=[2024, 2030, 2050], price_index=[1., 1.2, .9], source_id=["EIA"] * 3))
    prices = build_price_paths(attrs, index, [2026, 2030, 2050, 2060], base_year=2024)
    assert prices.loc[(prices.cluster_id == "a") & (prices.year == 2030), "price_usd_per_mwh"].iloc[0] == 60
    assert prices.loc[(prices.cluster_id == "b") & (prices.year == 2060), "price_usd_per_mwh"].iloc[0] == 90
    assert prices.loc[prices.year == 2060, "provenance_status"].str.contains("terminal").all()
    assert prices.price_basis.eq("base_energy_delivery").all()


def test_price_index_cannot_imply_a_nonexistent_historical_base():
    attrs = pd.DataFrame(dict(cluster_id=["a"], region=["R"], outside_price_usd_per_mwh=[50.]))
    index = pd.DataFrame(dict(year=[2025, 2050], price_index=[1., 2.], source_id=["EIA"] * 2))
    with pytest.raises(ValueError, match="base year"):
        build_price_paths(attrs, index, [2030], base_year=2024)
    paths = build_price_paths(attrs, index, [2030], base_year=2024, index_base_year=2025)
    assert paths.dollar_year.iloc[0] == 2024
    assert paths.level_alignment.iloc[0] == "constant_real_level_2024_to_2025_assumption"


def test_macro_price_coupling_is_explicit_and_can_be_disabled(monkeypatch):
    from smr_dc_learning.integrated import national_inputs
    attrs = pd.DataFrame(dict(cluster_id=["a"], region=["R"], outside_price_usd_per_mwh=[50.]))
    cfg = {"inputs": {}, "demand": {"macro": {"scenario": "reference"}, "price_projection": {
        "source_case": "counterfactual_baseline", "sector": "commercial", "index_base_year": 2025,
        "level_alignment": "hold_2024_real_level_to_2025", "link_macro_high_case": True,
    }}}

    def index(root, config):
        high = config["inputs"]["electricity_price_case"] == "high_electricity_demand"
        return pd.DataFrame(dict(year=[2025, 2050], price_index=[1., 2. if high else 1.2], source_id=["EIA"] * 2))

    monkeypatch.setattr(national_inputs, "select_price_index", index)
    coupled = national_inputs.projected_prices(None, cfg, attrs, [2050], {"macro_demand_quantile": .75})
    assert coupled.price_usd_per_mwh.iloc[0] == pytest.approx(80.)
    assert coupled.macro_high_price_weight.iloc[0] == .5
    cfg["demand"]["price_projection"]["link_macro_high_case"] = False
    independent = national_inputs.projected_prices(None, cfg, attrs, [2050], {"macro_demand_quantile": .75})
    assert independent.price_usd_per_mwh.iloc[0] == pytest.approx(60.)
    assert independent.price_trend_interpretation.iloc[0] == "EIA_reference_national_real_trend"


def test_runner_rebuilds_national_mass_before_filtering_clusters(monkeypatch):
    from smr_dc_learning.integrated import national_inputs, runner
    from tests.test_integrated_demand_projection import inputs
    from tests.test_integrated_model import tiny_cfg, tiny_tables
    cfg, tables = tiny_cfg(), tiny_tables()
    cfg["demand"]["inventory"] = {"enabled": True}
    cfg["demand"]["projection"] = {"realization_mode": "expected", "reconciliation": "strict"}
    tables["demand"] = pd.concat([tables["demand"], tables["demand"].assign(cluster_id="c2", grid_node_id="cluster-c2")], ignore_index=True)
    tables["demand_clusters"] = pd.DataFrame(dict(site_id=["c1", "c2"], avg_load_mw=[600., 600.], future_weight=[0., 1.]))
    tables["records"] = inputs()[1].iloc[:0]
    years = sorted(tables["demand"].year.unique())
    macro = pd.DataFrame(dict(year=years, total_avg_mw=[1200. + (y - 2026) * 200. for y in years]))
    monkeypatch.setattr(national_inputs, "load_forecast", lambda *args, **kwargs: macro)
    monkeypatch.setattr(national_inputs, "projected_prices", lambda *args, **kwargs: None)
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", max_clusters=1)
    assert data.clusters == ["c2"]
    assert data.D["c2", 2030] == 1400.
    assert data.D_new["c2", 2030] == 800.
    assert data.demand_reconciliation.set_index("year").loc[2030, "total_avg_mw"] == 2000.
