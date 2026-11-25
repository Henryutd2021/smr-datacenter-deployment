"""Grouped planner inputs must retain the original national projection contract."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import demand_projection, national_inputs, runner
from smr_dc_learning.integrated.input_provenance import GROUPING_TABLES, stage_contract


def grouped_tables(tmp_path):
    from smr_dc_learning.integrated import demand_groups
    from tests.test_integrated_demand_projection import inputs

    clusters, records, macro, dcfg = inputs()
    dcfg.update(years=[2026, 2031], grouping=dict(
        enabled=True, core_radius_km=50., max_radius_km=100., max_pairwise_km=200.,
        screening_start_year=2029, screening_end_year=2031, sustained_years=3,
        explicit_min_avg_mw=10., standalone_min_avg_mw=20.,
    ))
    cfg = dict(demand=dcfg, model=dict(start_year=2030, demand_basis="expected",
        existing_load_turnover=dict(case="cohort", unknown_contract_case="locked")))
    full = demand_projection.project_demand(records, clusters, macro, dcfg)["panel"]
    attrs = pd.DataFrame([dict(
        cluster_id=cid, state="VA", iso="PJM", region="PJM", utility="U", balancing_authority="BA",
        operator_class="hyperscale", hyperscale_share=1., clean_firm_willingness_score=.5,
        clean_firm_requirement="none", evidence_tier="A", uncertainty_distribution_id="test",
        lat=38.+i*.01, lon=-78., outside_price_usd_per_mwh=80., retail_price_usd_per_mwh=np.nan,
        tier="H", fibre_access_score=.8, grid_node_id="r", receiving_node_id="r", series_id="PJM:A",
        geographic_evidence="regional_proxy" if cid == "F" else "facility_polygon",
        model_eligible=cid != "F", is_synthetic=cid == "F", member_radius_km=0.,
    ) for i, cid in enumerate(clusters.site_id)])
    full = full.merge(attrs, on="cluster_id", validate="many_to_one")
    base = full[full.year == 2026].set_index("cluster_id").demand_existing_mw
    full["existing_load_base_mw"] = full.cluster_id.map(base)
    members = attrs.assign(facility_id=lambda f: "facility-" + f.cluster_id,
                          avg_mw_raw=60., avg_mw_base=lambda f: f.cluster_id.map(base), excluded=False)
    cohorts = national_inputs.build_supply_cohorts(tmp_path, cfg, full)
    prices = full[["cluster_id", "year"]].assign(option_id="grid", price_usd_per_mwh=80.)
    grouping = demand_groups.build_demand_groups(full, members, cohorts, cfg)
    grouped = demand_groups.aggregate_grouped_demand(
        full, cohorts, prices, grouping["mapping"], grouping["subloads"], grouping["groups"], cfg,
    )
    tables = dict(demand=grouped["panel"], demand_clusters=clusters, records=records,
        supply_cohorts=grouped["supply_cohorts"], outside_price_paths=grouped["outside_price_paths"],
        full_demand_ledger=full, full_supply_cohorts=cohorts, full_outside_price_paths=prices,
        demand_group_mapping=grouping["mapping"], demand_groups=grouped["groups"],
        demand_group_members=grouping["members"], demand_subloads=grouping["subloads"],
        demand_group_years=grouped["group_years"], demand_group_reconciliation=grouped["reconciliation"])
    return cfg, tables, macro


def test_grouped_runtime_reprojects_original_ids_and_preserves_project_draws(tmp_path, monkeypatch):
    cfg, tables, macro = grouped_tables(tmp_path)
    changed = macro.assign(total_avg_mw=macro.total_avg_mw * 2.)
    cfg["demand"]["projection"]["realization_mode"] = "events"
    draw = {"_draw_id": 12}
    expected = demand_projection.project_demand(tables["records"], tables["demand_clusters"], changed, cfg["demand"], draw)
    monkeypatch.setattr(national_inputs, "load_forecast", lambda *a, **k: changed)
    priced_ids = []

    def prices(root, config, attrs, years, selected_draw):
        priced_ids.extend(attrs.cluster_id)
        assert selected_draw == draw
        return tables["full_outside_price_paths"].copy()

    monkeypatch.setattr(national_inputs, "projected_prices", prices)
    result = national_inputs.rebuild_projection(tmp_path, cfg, tables, draw)
    assert set(priced_ids) == {"A", "B", "F"}
    assert set(result["full_demand_ledger"].cluster_id) == {"A", "B", "F"}
    assert not set(result["panel"].cluster_id) & {"A", "B", "F"}
    assert result["panel"].cluster_id.nunique() < 3
    np.testing.assert_allclose(result["panel"].groupby("year").demand_expected_mw.sum(), changed.total_avg_mw)
    pd.testing.assert_frame_equal(result["reconciliation"], expected["reconciliation"])
    pd.testing.assert_frame_equal(result["projects"], expected["projects"])
    assert result["supply_cohorts"].load_mw.sum() == pytest.approx(200.)
    assert tables["full_supply_cohorts"].load_mw.sum() == pytest.approx(100.)
    assert "group_reconciliation" in result


def test_grouped_runtime_requires_detailed_ledger_instead_of_silently_merging_wrong_ids():
    cfg = {"demand": {"grouping": {"enabled": True}}}
    with pytest.raises(ValueError, match="full_demand_ledger.*rebuild"):
        national_inputs.rebuild_projection(None, cfg, {})


def test_grouping_settings_are_materialized_but_contract_cases_remain_runtime():
    cfg = {"demand": {"grouping": {"enabled": True, "core_radius_km": 50.}},
           "model": {"existing_load_turnover": {"unknown_contract_case": "locked"}}}
    contract = stage_contract("demand", cfg)
    changed = deepcopy(cfg)
    changed["model"]["existing_load_turnover"]["unknown_contract_case"] = "open"
    assert stage_contract("demand", changed) == contract
    changed["demand"]["grouping"]["core_radius_km"] = 100.
    assert stage_contract("demand", changed) != contract


def test_grouped_loader_requires_all_saved_products_before_reading_tables(tmp_path, monkeypatch):
    cfg = {"demand": {"grouping": {"enabled": True}}, "output": {"processed_dir": str(tmp_path)}}
    monkeypatch.setattr(runner.pd, "read_parquet", lambda *a, **k: pytest.fail("read before grouped input validation"))
    with pytest.raises(ValueError, match="grouped demand inputs missing.*rebuild"):
        runner.load_tables(cfg, tmp_path)
    assert len(GROUPING_TABLES) == len(set(GROUPING_TABLES))


def test_grouped_loader_loads_detail_and_group_tables_from_verified_package(tmp_path):
    from smr_dc_learning.integrated import schema
    from smr_dc_learning.integrated.input_provenance import STAGE_METADATA

    source = tmp_path / "builder.py"
    source.write_text("# fixed integration fixture")
    cfg = {"demand": {"grouping": {"enabled": True}}, "output": {"processed_dir": str(tmp_path)}}
    stage_outputs = {
        "demand": ("anchor_demand", "anchor_demand_pipeline_records", "demand_clusters", "supply_cohorts",
                   "outside_price_paths", *GROUPING_TABLES),
        "sites": ("smr_candidate_sites",), "edges": ("delivery_edges",),
    }
    for stage, names in stage_outputs.items():
        outputs = {}
        for name in names:
            path = tmp_path / f"{name}.parquet"
            pd.DataFrame({"table_name": [name]}).to_parquet(path, index=False)
            outputs[name] = str(path)
        dependencies = {"demand": str(tmp_path / STAGE_METADATA["demand"])} if stage != "demand" else {}
        schema.BuildMeta(stage, source_files=[str(source)], outputs=outputs, dependencies=dependencies,
                         config_contract=stage_contract(stage, cfg)).write(tmp_path / STAGE_METADATA[stage], runner.ROOT)
    tables = runner.load_tables(cfg, tmp_path)
    for name in GROUPING_TABLES:
        assert tables[name].table_name.tolist() == [name]


def test_runtime_threshold_filters_edges_but_keeps_accounting_demand(monkeypatch):
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    cfg, tables = tiny_cfg(), tiny_tables()
    cfg["demand"]["grouping"] = {"enabled": True}
    panel = pd.concat([tables["demand"].assign(is_smr_candidate=True),
                       tables["demand"].assign(cluster_id="accounting", is_smr_candidate=False)], ignore_index=True)
    tables["edges"] = pd.concat([tables["edges"], tables["edges"].assign(
        cluster_id="accounting", edge_id=lambda f: f.edge_id + "_accounting")], ignore_index=True)
    tables["full_demand_ledger"] = tables["demand"].copy()
    tables["demand_subloads"] = panel.drop_duplicates("cluster_id")
    seen = []

    def projection(root, config, loaded, draw=None):
        seen.append(config["model"])
        return dict(panel=panel, supply_cohorts=None, outside_price_paths=None,
                    reconciliation=pd.DataFrame(), projects=pd.DataFrame())

    monkeypatch.setattr(national_inputs, "rebuild_projection", projection)
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support", overrides={
        "existing_load_turnover": {"case": "open", "turnover_years": 7}, "demand_basis": "nominal"})
    assert set(data.clusters) == {"c1", "accounting"}
    assert set(data.edges.cluster_id) == {"c1"}
    assert data.D["accounting", 2030] == pytest.approx(600.)
    assert seen[0]["existing_load_turnover"]["turnover_years"] == 7
    assert seen[0]["demand_basis"] == "nominal"


@pytest.mark.parametrize("grouped", [False, True])
def test_runtime_prunes_only_subloads_empty_in_both_annual_envelopes(grouped, monkeypatch):
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    cfg, tables = tiny_cfg(), tiny_tables()
    cfg["demand"]["grouping"] = {"enabled": grouped}
    active = tables["demand"].assign(is_smr_candidate=True)
    zero = active.assign(cluster_id="empty", is_smr_candidate=False)
    for col in [c for c in zero if c.startswith("demand_") and c.endswith("_mw")]:
        zero[col] = 0.
    zero["existing_load_base_mw"] = 0.
    nominal_only = zero.assign(cluster_id="nominal-only", demand_pipeline_nominal_mw=5., demand_nominal_mw=5.)
    panel = pd.concat([active, zero, nominal_only], ignore_index=True)
    tables["full_demand_ledger"] = tables["demand"].copy()
    tables["demand_subloads"] = panel.drop_duplicates("cluster_id")
    original_total = panel.groupby("year").demand_expected_mw.sum()
    reconciliation = pd.DataFrame({"year": original_total.index, "total_avg_mw": original_total.to_numpy()})
    monkeypatch.setattr(national_inputs, "rebuild_projection", lambda *a, **k: dict(
        panel=panel, supply_cohorts=None, outside_price_paths=None, reconciliation=reconciliation, projects=pd.DataFrame()))
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support")
    assert ("empty" not in data.clusters) is grouped
    assert "nominal-only" in data.clusters
    assert data.demand_reconciliation is reconciliation
    pd.testing.assert_series_equal(data.panel.groupby("year").demand_expected_mw.sum(), original_total)
    assert set(panel.cluster_id) == {"c1", "empty", "nominal-only"}


def test_build_cluster_attributes_retains_group_and_physical_eligibility_fields():
    from tests.test_integrated_model import tiny_tables

    path = Path(__file__).resolve().parents[1] / "scripts/build_integrated_inputs.py"
    spec = importlib.util.spec_from_file_location("group_build_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    panel = tiny_tables()["demand"].assign(demand_group_id="g", is_smr_candidate=False,
                                          model_eligible=True, member_radius_km=25.)
    attributes = module.cluster_attributes(panel)
    assert len(attributes) == 1
    assert attributes.demand_group_id.iloc[0] == "g"
    assert attributes.model_eligible.iloc[0] and not attributes.is_smr_candidate.iloc[0]
    assert attributes.member_radius_km.iloc[0] == 25.


@pytest.mark.parametrize("grouped,limit", [(False, 200.), (True, 120.)])
def test_unresolved_load_stays_in_balance_but_cannot_receive_grouped_smr_supply(grouped, limit):
    from smr_dc_learning.integrated import coordination, learning_state
    from tests.test_integrated_model import ROOT
    from tests.test_integrated_supply_paths import setup

    learning = learning_state.build_component_sets(ROOT, ["ipwr77"], "none")
    original = setup(learning, new=True, price=400.)
    data = original.data
    panel = data.demand.assign(demand_pipeline_expected_mw=120., demand_pipeline_nominal_mw=120.,
                               demand_unannounced_mw=80.)
    if grouped:
        panel["demand_group_id"] = "physical-group"
    rebuilt = coordination.ModelData(panel, data.sites, data.edges, data.params, supply_cohorts=data.supply_cohorts)
    assert rebuilt.D["c1", 2035] == 200.
    assert rebuilt.D_new["c1", 2035] == 200.
    assert rebuilt.D_new_smr["c1", 2035] == limit
    records = coordination.Coordinator(rebuilt, original.learning).run()
    assert records.contracts and records.flows
    delivered = sum(row["mw"] for row in records.flows if row["year"] == 2035)
    outside = sum(row["mw"] for row in records.outside if row["year"] == 2035)
    assert delivered == pytest.approx(limit, abs=1e-5)
    assert delivered + outside == pytest.approx(200., abs=1e-5)


def test_grouped_migration_fails_until_announced_and_unresolved_routes_are_separated():
    from smr_dc_learning.integrated import coordination, learning_state
    from tests.test_integrated_model import ROOT
    from tests.test_integrated_supply_paths import setup

    learning = learning_state.build_component_sets(ROOT, ["ipwr77"], "none")
    original = setup(learning, new=True)
    data = original.data
    data.params.migration.update(flexible_share=.1, applies_to=["new_load"])
    with pytest.raises(ValueError, match="migration case M0"):
        coordination.ModelData(data.demand.assign(demand_group_id="g"), data.sites, data.edges,
                               data.params, supply_cohorts=data.supply_cohorts)


def test_grouped_draw_with_no_candidate_sites_still_serves_accounting_demand():
    from smr_dc_learning.integrated import coordination, learning_state
    from tests.test_integrated_model import ROOT
    from tests.test_integrated_supply_paths import setup

    learning = learning_state.build_component_sets(ROOT, ["ipwr77"], "none")
    original = setup(learning, new=True)
    data = original.data
    rebuilt = coordination.ModelData(data.demand.assign(demand_group_id="watchlist"),
        data.sites.iloc[:0], data.edges.iloc[:0], data.params, supply_cohorts=data.supply_cohorts)
    records = coordination.Coordinator(rebuilt, original.learning).run()
    assert not records.commitments
    assert sum(row["mw"] for row in records.outside if row["year"] == 2035) == pytest.approx(200.)


def test_group_membership_changes_require_rebuild_in_experiment_cells(tmp_path):
    from smr_dc_learning.integrated.experiments import _cell_job

    args = ({}, {}, "grouping", "bad_radius", {"demand_overrides": {"grouping": {"max_radius_km": 50}}},
            "P0_48e", {}, tmp_path, 1)
    with pytest.raises(ValueError, match="group membership/radius changes require rebuilding"):
        _cell_job(args)
