"""Hierarchical draws must change numeric runtime inputs without resampling or double scaling."""

import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import demand_projection as dp
from smr_dc_learning.integrated import priors as pr

ROOT = Path(__file__).resolve().parents[1]


def helper():
    return importlib.import_module("smr_dc_learning.integrated.uncertainty_inputs")


def scoped(parameter_id, object_type, object_id, value, region_id="east"):
    return dict(parameter_id=parameter_id, object_type=object_type, object_id=object_id,
                region_id=region_id, level="object", value=value)


def edge_table():
    return pd.DataFrame([
        dict(edge_id="e1", site_id="s1", site_node_id="n1", cluster_id="c1", region="east",
             existing_tx_cap_mw_proxy=600.0, interconnection_lead_years=4.0,
             network_upgrade_cost_usd_per_kw=100.0, delivery_adder_usd_per_mwh=10.0),
        dict(edge_id="e2", site_id="s2", site_node_id="n2", cluster_id="c2", region="west",
             existing_tx_cap_mw_proxy=300.0, interconnection_lead_years=6.0,
             network_upgrade_cost_usd_per_kw=200.0, delivery_adder_usd_per_mwh=20.0),
    ], index=[8, 3])


def demand_inputs():
    clusters = pd.DataFrame([
        dict(site_id="c1", avg_load_mw=100.0, operator_class="hyperscale", region="east", future_weight=1.0),
        dict(site_id="c2", avg_load_mw=100.0, operator_class="hyperscale", region="west", future_weight=1.0),
    ])
    records = pd.DataFrame([
        dict(row_id=f"r{i}", cluster_id=c, status_group="planned", realization_category="planned",
             avg_load_nominal_mw=100.0, service_year_central=2031,
             flexible_class=True, training_like=True, capacity_known=True,
             realization_probability=0.5, calibration_factor=1.0)
        for i, c in enumerate(("c1", "c2"), 1)
    ])
    cfg = dict(data_vintage_year=2030, realization_probability={"planned": 0.5, "under_construction": 0.9,
               "gw_scale_announcement": 0.25}, latency_class_by_operator_class={"hyperscale": "mixed"},
               projection={"ramp_years": 1, "ramp_method": "annual_step", "reconciliation": "strict", "realization_mode": "expected"})
    return records, clusters, cfg


def project_panel(records, clusters, cfg, draw):
    """Use the production national path, retaining headroom to isolate scoped effects."""
    macro = pd.DataFrame({"year": [2030, 2031, 2032], "total_avg_mw": [200.0, 600.0, 700.0]})
    result = dp.project_demand(records, clusters, macro, cfg, draw)
    np.testing.assert_allclose(result["panel"].groupby("year").demand_expected_mw.sum(), macro.total_avg_mw)
    return result["panel"]


def test_resolved_draw_has_explicit_precedence_and_no_region_reapplication():
    ui = helper()
    draw = dict(delivery_adder_multiplier=2.0, _object_draws=[
        scoped("delivery_adder_multiplier", "region", "east", 3.0),
        scoped("delivery_adder_multiplier", "site", "s1", 4.0),
        scoped("delivery_adder_multiplier", "grid_node", "n1", 5.0),
        scoped("delivery_adder_multiplier", "edge", "e1", 6.0),
        scoped("delivery_adder_multiplier", "edge", "unrelated", 99.0),
    ])
    before = copy.deepcopy(draw)
    value = ui.resolved_draw(draw, "e1", object_type="edge", region_id="east", site_id="s1", grid_node_id="n1")
    assert value["delivery_adder_multiplier"] == 6.0 and "_object_draws" not in value
    assert ui.resolved_draw(draw, "e2", object_type="edge", region_id="east")["delivery_adder_multiplier"] == 3.0
    assert ui.resolved_draw(draw, "e3", object_type="edge", region_id="west")["delivery_adder_multiplier"] == 2.0
    assert draw == before


def test_edge_fields_consume_replacements_once_even_when_national_is_zero():
    ui = helper()
    edges = edge_table()
    before = edges.copy(deep=True)
    draw = dict(grid_headroom_factor=0.3, interconnection_lead_years_multiplier=2.0,
                network_upgrade_cost_multiplier=0.0, delivery_adder_multiplier=2.0, _object_draws=[
        scoped("grid_headroom_factor", "grid_node", "n1", 0.15),
        scoped("interconnection_lead_years_multiplier", "site", "s1", 0.5),
        scoped("network_upgrade_cost_multiplier", "edge", "e1", 3.0),
        scoped("delivery_adder_multiplier", "edge", "e1", 0.0),
    ])
    resolved = ui.resolve_edge_inputs(edges, draw, policy_lead_time_factor=0.5)
    assert resolved.loc[8, "existing_tx_cap_mw_proxy"] == 300.0
    assert resolved.loc[8, "interconnection_lead_years"] == 1.0
    assert resolved.loc[8, "network_upgrade_cost_usd_per_kw"] == 300.0
    assert resolved.loc[8, "delivery_adder_usd_per_mwh"] == 0.0
    assert resolved.loc[3, "interconnection_lead_years"] == 6.0
    assert resolved.loc[3, "network_upgrade_cost_usd_per_kw"] == 0.0
    assert resolved.loc[3, "delivery_adder_usd_per_mwh"] == 40.0
    pd.testing.assert_frame_equal(edges, before)
    pd.testing.assert_frame_equal(resolved, ui.resolve_edge_inputs(edges, draw, policy_lead_time_factor=0.5))
    with pytest.raises(ValueError, match="already resolved"):
        ui.resolve_edge_inputs(resolved, draw)


def test_shared_grid_node_cannot_acquire_conflicting_headroom_draws():
    ui = helper()
    edges = edge_table().assign(site_node_id="shared", region="east")
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "edge", "e1", 0.15)])
    with pytest.raises(ValueError, match=r"shared.*headroom"):
        ui.resolve_edge_inputs(edges, draw)
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "grid_node", "shared", 0.15)])
    resolved = ui.resolve_edge_inputs(edges, draw)
    assert list(resolved.existing_tx_cap_mw_proxy) == [300.0, 150.0]


def test_private_wires_do_not_create_a_shared_grid_headroom_conflict():
    ui = helper()
    edges = edge_table().assign(site_node_id="shared", delivery_asset="new_private_wire", delivery_tier="T1", region="east")
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "edge", "e1", 0.15)])
    resolved = ui.resolve_edge_inputs(edges, draw)
    assert resolved.existing_tx_cap_mw_proxy.eq(0.0).all()


def test_edge_uses_site_geography_and_node_when_edge_metadata_is_absent():
    ui = helper()
    edges = edge_table().drop(columns=["site_node_id", "region"])
    sites = pd.DataFrame([dict(site_id="s1", grid_node_id="n1", iso="east"),
                          dict(site_id="s2", grid_node_id="n2", iso="west")])
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "grid_node", "n1", 0.15)])
    resolved = ui.resolve_edge_inputs(edges, draw, sites=sites)
    assert list(resolved.existing_tx_cap_mw_proxy) == [300.0, 300.0]


def test_edge_defaults_and_disabled_deadlines_preserve_config_semantics():
    ui = helper()
    edges = edge_table()
    resolved = ui.resolve_edge_inputs(edges, {}, default_headroom_factor=0.15, deadline_constraints=False)
    assert list(resolved.existing_tx_cap_mw_proxy) == [300.0, 150.0]
    assert resolved.interconnection_lead_years.eq(0.0).all()
    assert list(resolved.delivery_adder_usd_per_mwh) == [10.0, 20.0]


def test_demand_cluster_realization_timing_and_growth_change_actual_panel():
    records, clusters, cfg = demand_inputs()
    draw = dict(demand_realization_planned=0.5, _object_draws=[
        scoped("demand_realization_planned", "demand", "c1", 0.2),
        scoped("demand_realization_planned", "cluster", "c2", 0.8, "west"),
        scoped("service_year_shift_years", "cluster", "c2", 1.0, "west"),
        scoped("existing_load_growth_rate", "cluster", "c2", 0.1, "west"),
    ])
    before = copy.deepcopy((records, clusters, cfg, draw))
    panel = project_panel(records, clusters, cfg, draw).set_index(["cluster_id", "year"])
    assert panel.loc[("c1", 2031), "demand_pipeline_expected_mw"] == 20.0
    assert panel.loc[("c2", 2031), "demand_pipeline_expected_mw"] == 0.0
    assert panel.loc[("c2", 2032), "demand_pipeline_expected_mw"] == 80.0
    assert panel.loc[("c2", 2032), "demand_existing_mw"] == pytest.approx(121.0)
    assert panel.loc[("c2", 2032), "demand_training_like_expected_mw"] == 80.0
    assert panel.loc[("c2", 2032), "demand_pipeline_nominal_mw"] == 100.0
    pd.testing.assert_frame_equal(records, before[0])
    pd.testing.assert_frame_equal(clusters, before[1])
    assert cfg == before[2] and draw == before[3]


def test_record_realization_overrides_cluster_without_changing_nominal_capacity():
    records, clusters, cfg = demand_inputs()
    records = pd.concat([records.iloc[:1], records.iloc[:1].assign(row_id="r3", avg_load_nominal_mw=200.0)], ignore_index=True)
    draw = dict(demand_realization_planned=0.5, _object_draws=[
        scoped("demand_realization_planned", "cluster", "c1", 0.6),
        scoped("demand_realization_planned", "demand_record", "r3", 0.2),
        scoped("service_year_shift_years", "demand_record", "r3", 1.0),
    ])
    panel = project_panel(records, clusters, cfg, draw).set_index(["cluster_id", "year"])
    assert panel.loc[("c1", 2031), "demand_pipeline_expected_mw"] == 60.0
    assert panel.loc[("c1", 2032), "demand_pipeline_expected_mw"] == 100.0
    assert panel.loc[("c1", 2032), "demand_pipeline_nominal_mw"] == 300.0
    assert panel.loc[("c2", 2032), "demand_existing_mw"] == 100.0


def test_explicit_regional_demand_override_requires_and_uses_runtime_geography():
    records, clusters, cfg = demand_inputs()
    draw = dict(_object_draws=[scoped("demand_realization_planned", "region", "east", 0.2)])
    panel = project_panel(records, clusters, cfg, draw).query("year == 2031").set_index("cluster_id")
    assert panel.loc["c1", "demand_pipeline_expected_mw"] == 20.0
    assert panel.loc["c2", "demand_pipeline_expected_mw"] == 50.0
    with pytest.raises(ValueError, match="region_id is required"):
        project_panel(records, clusters.drop(columns="region"), cfg, draw)


def test_national_draw_changes_project_timing_and_stock_with_macro_closure():
    records, clusters, cfg = demand_inputs()
    draw = dict(demand_realization_planned=0.7, service_year_shift_years=1.0, existing_load_growth_rate=0.02)
    actual = project_panel(records, clusters, cfg, draw).set_index(["cluster_id", "year"])
    assert actual.loc[("c1", 2031), "demand_pipeline_expected_mw"] == 0.0
    assert actual.loc[("c1", 2032), "demand_pipeline_expected_mw"] == 70.0
    assert actual.loc[("c1", 2032), "demand_existing_mw"] == pytest.approx(104.04)


def test_sampler_values_reach_edge_fields_reproducibly_and_reference_stays_central():
    ui = helper()
    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("grid_headroom_factor")].copy()
    objects = pd.DataFrame([dict(parameter_id="grid_headroom_factor", object_type="grid_node", object_id=n, region_id=r)
                            for n, r in (("n1", "east"), ("n2", "west"))])
    long = table.sample_hierarchical(3, 71, objects, variance_shares={"object": 1.0})
    outputs = []
    for draw_id in (0, 1, 1):
        draw = dict(_object_draws=long[(long.draw_id == draw_id) & (long.level == "object")].to_dict("records"))
        outputs.append(ui.resolve_edge_inputs(edge_table(), draw))
    assert outputs[0].loc[8, "existing_tx_cap_mw_proxy"] == pytest.approx(600.0 * table.central()["grid_headroom_factor"] / 0.3)
    assert outputs[0].loc[3, "existing_tx_cap_mw_proxy"] == pytest.approx(outputs[0].loc[8, "existing_tx_cap_mw_proxy"] / 2)
    assert outputs[1].loc[8, "existing_tx_cap_mw_proxy"] != pytest.approx(outputs[1].loc[3, "existing_tx_cap_mw_proxy"] * 2)
    pd.testing.assert_frame_equal(outputs[1], outputs[2])


def test_unsupported_construction_shocks_are_audited_and_rejected():
    ui = helper()
    draw = dict(construction_delay_years=1.0, _object_draws=[scoped("construction_delay_years", "site", "s1", 4.0)])
    audit = ui.scope_activity(draw)
    assert not audit.iloc[0].supported and not audit.iloc[0].active
    assert audit.iloc[0].activity_status == "unsupported_scope"
    with pytest.raises(ValueError, match="construction_delay_years"):
        ui.resolve_edge_inputs(edge_table(), draw)


@pytest.mark.parametrize("bad_rows,match", [
    ([scoped("grid_headroom_factor", "edge", "e1", np.nan)], "finite"),
    ([scoped("demand_realization_planned", "cluster", "c1", 1.1)], "bounds"),
    ([scoped("delivery_adder_multiplier", "edge", "e1", 2.0)] * 2, "duplicate"),
])
def test_invalid_object_draws_are_not_silently_ignored(bad_rows, match):
    ui = helper()
    with pytest.raises(ValueError, match=match):
        ui.resolved_draw({"_object_draws": bad_rows}, "e1", object_type="edge", region_id="east")


def test_runtime_region_mismatch_is_not_silently_applied():
    ui = helper()
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "edge", "e1", 0.2, "west")])
    with pytest.raises(ValueError, match="region"):
        ui.resolve_edge_inputs(edge_table(), draw)


def test_consumed_headroom_changes_real_screening_feasibility(tmp_path):
    from smr_dc_learning.integrated import monte_carlo as mc
    from smr_dc_learning.integrated import policy as pol
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    cfg = tiny_cfg(allow_tx_upgrades=False)
    tables = dict(tiny_tables(outside_price=400.0), dir=tmp_path)
    tables["edges"] = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T2",
        existing_tx_cap_mw_proxy=150.0, upgrade_cap_mw_max=0.0, region="PJM")
    edge_id = tables["edges"].iloc[0].edge_id
    draw = dict(_object_draws=[scoped("grid_headroom_factor", "edge", edge_id, 0.1, "PJM")])
    cases = pol.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    central = mc.screen_draw(cfg, tables, {}, "P1_no_support", 2035, None, cases)
    local = mc.screen_draw(cfg, tables, draw, "P1_no_support", 2035, None, cases)
    assert central["n_feasible"] == 2 and local["n_feasible"] == 1


def test_modeldata_and_evaluator_consume_local_node_factors_exactly_once():
    from smr_dc_learning.integrated import coordination as co
    from smr_dc_learning.integrated import evaluator as ev
    from smr_dc_learning.integrated import policy as pol
    from smr_dc_learning.integrated import runner
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    tables = tiny_tables(outside_price=400.0)
    tables["edges"] = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T2",
        existing_tx_cap_mw_proxy=600.0, interconnection_lead_years=8.0,
        network_upgrade_cost_usd_per_kw=100.0, delivery_adder_usd_per_mwh=10.0, upgrade_cap_mw_max=0.0)
    before = tables["edges"].copy(deep=True)
    draw = dict(grid_headroom_factor=0.6, interconnection_lead_years_multiplier=3.0,
                network_upgrade_cost_multiplier=5.0, delivery_adder_multiplier=4.0, _object_draws=[
        scoped("grid_headroom_factor", "grid_node", "plant-s_good", 0.15, "PJM"),
        scoped("interconnection_lead_years_multiplier", "grid_node", "plant-s_good", 0.5, "PJM"),
        scoped("network_upgrade_cost_multiplier", "edge", "s_good__c1", 2.0, "PJM"),
        scoped("delivery_adder_multiplier", "edge", "s_good__c1", 1.5, "PJM"),
    ])
    policy = pol.PolicyCase("fast", lead_time_factor=0.5)
    data, state = runner.build_run(tiny_cfg(allow_tx_upgrades=False), tables, policy_id="fast",
                                   draw=draw, policy_cases={"fast": policy})
    local, national = data.edge_attr["s_good__c1"], data.edge_attr["s_late__c1"]
    assert (local.existing_mw, local.lead_years, local.upgrade_cost_usd_per_kw, local.adder_usd_per_mwh) == (300.0, 2.0, 200.0, 15.0)
    assert (national.existing_mw, national.lead_years, national.upgrade_cost_usd_per_kw, national.adder_usd_per_mwh) == (1200.0, 12.0, 500.0, 40.0)
    coordinator = co.Coordinator(data, state)
    factory, onsite = coordinator._costs(2035)
    projects = coordinator._projects(2035, factory, onsite, window_years=1, demand_basis="delivery_year").set_index("edge_id")
    site_cost = {"ipwr77": {site: costs["ipwr77"] for site, costs in onsite.items()}}
    for frame in (data.edges, data.resolved_edges):
        standalone = ev.evaluate_projects(data.sites, frame, data.cluster_frame(2035), data.params,
                                           factory, site_cost, 2035).set_index("edge_id")
        pd.testing.assert_frame_equal(projects.sort_index(), standalone.sort_index())
        assert standalone.loc["s_good__c1", "existing_cap_mw_effective"] == 300.0
        assert standalone.loc["s_good__c1", "lead_years"] == 2.0
        assert standalone.loc["s_good__c1", "lcoe_delivery_adder"] == pytest.approx(15.0)
    pd.testing.assert_frame_equal(tables["edges"], before)
    pd.testing.assert_frame_equal(data.edges, before)
    assert data.params.draw == draw


def test_modeldata_consumes_region_and_record_demand_overrides():
    from smr_dc_learning.integrated import coordination, params, policy
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    records, clusters, demand_cfg = demand_inputs()
    records = records[records.cluster_id.eq("c1")].copy()
    clusters = clusters.loc[clusters.site_id.eq("c1")].assign(region="PJM")
    tables = dict(tiny_tables(demand_mw=100.0), records=records)
    cfg = tiny_cfg()
    cfg["demand"] = demand_cfg
    draw = dict(demand_realization_planned=0.9, service_year_shift_years=2.0, _object_draws=[
        scoped("demand_realization_planned", "region", "PJM", 0.3, "PJM"),
        scoped("service_year_shift_years", "demand_record", "r1", 0.0, "PJM"),
    ])
    macro = pd.DataFrame({"year": [2030, 2031, 2032], "total_avg_mw": [100.0, 130.0, 200.0]})
    panel = dp.project_demand(records, clusters, macro, demand_cfg, draw)["panel"]
    attrs = tables["demand"].drop_duplicates("cluster_id")
    attrs = attrs[[c for c in attrs if c == "cluster_id" or c not in panel]]
    panel = panel.merge(attrs, on="cluster_id")
    model_params = params.build_params(ROOT, cfg, policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P1_no_support"], draw=draw)
    data = coordination.ModelData(panel, tables["sites"], tables["edges"], model_params)
    assert data.D_new[("c1", 2030)] == 0.0
    assert data.D_new[("c1", 2031)] == 30.0
    assert data.D[("c1", 2031)] == 130.0
    assert data.cluster_frame(2031).iloc[0].demand_mw == 130.0


@pytest.mark.parametrize("parameter,object_type,object_id,supported", [
    ("grid_headroom_factor", "grid_node", "plant-s_good", True),
    ("construction_delay_years", "site", "s_good", False),
])
def test_hierarchical_mc_exports_scope_activity_and_preserves_unsupported_failures(
        tmp_path, parameter, object_type, object_id, supported):
    from smr_dc_learning.integrated import monte_carlo as mc
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq(parameter)].copy()
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    objects = pd.DataFrame([dict(parameter_id=parameter, object_type=object_type, object_id=object_id, region_id="PJM")])
    tables = dict(tiny_tables(), dir=tmp_path, uncertainty_objects=objects)
    tables["edges"] = tables["edges"].assign(delivery_asset="grid_access", delivery_tier="T2", existing_tx_cap_mw_proxy=600.0)
    settings = dict(seed=71, n_draws=1, workers=1, policy_cases=["P0_48e", "P4_carbon190"],
                    prior_source="csv", parameter_ids=[parameter],
                    hierarchical={"enabled": True, "variance_shares": {"region": 0.5, "object": 0.5}})
    out = tmp_path / "mc"
    result = mc.run_monte_carlo(tiny_cfg(), settings, tables, out, activity=False, log=lambda _: None)
    audit = pd.read_csv(out / "scope_activity.csv")
    assert len(audit) == 4
    assert set(audit.draw_id) == {0, 1} and set(audit.draw_kind) == {"prior_median_reference", "sampled"}
    assert set(audit.policy_case) == set(settings["policy_cases"]) and set(audit.stage) == {"screening"}
    assert audit.parameter_id.eq(parameter).all() and audit.object_id.eq(object_id).all()
    assert audit.supported.eq(supported).all()
    assert set(result["scope_activity"].columns) == set(audit.columns)
    assert len(result["results"]) == 4
    if supported:
        assert audit.active.isna().all() and audit.run_status.eq("completed").all()
        assert audit.activity_status.eq("supported_runtime_mapping").all()
    else:
        assert audit.active.eq(False).all() and audit.activity_status.eq("unsupported_scope").all()
        assert audit.run_status.eq("failed").all()
        assert result["results"].error_message.str.contains("unsupported scoped parameters: construction_delay_years/site").all()
    meta = json.loads((out / "mc_meta.json").read_text())
    assert meta["scope_activity_file"] == "scope_activity.csv" and meta["scope_activity_sha256"]


def test_invalid_scope_audit_preserves_failed_jobs_instead_of_aborting_mc(tmp_path):
    from smr_dc_learning.integrated import monte_carlo as mc
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("demand_realization_planned")].copy()
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    objects = pd.DataFrame([dict(parameter_id="demand_realization_planned", object_type=kind, object_id="c1", region_id="PJM")
                            for kind in ("demand", "cluster")])
    tables = dict(tiny_tables(), dir=tmp_path, uncertainty_objects=objects)
    settings = dict(seed=71, n_draws=1, workers=1, policy_cases=["P1_no_support"], hierarchical={"enabled": True},
                    prior_source="csv", parameter_ids=["demand_realization_planned"])
    out = tmp_path / "invalid"
    result = mc.run_monte_carlo(tiny_cfg(), settings, tables, out, activity=False, log=lambda _: None)
    assert len(result["results"]) == 2 and result["results"].run_status.eq("failed").all()
    audit = pd.read_csv(out / "scope_activity.csv")
    assert len(audit) == 4 and audit.activity_status.eq("invalid_object_draw").all()
    assert audit.reason.str.contains("duplicate object draw").all() and audit.run_status.eq("failed").all()
