"""Focused regressions for Monte Carlo summaries, priors, hierarchical draws and spatial MC evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.integrated import monte_carlo as mc
from smr_dc_learning.integrated import priors as pr

ROOT = Path(__file__).resolve().parents[1]


def prior_subset(*ids):
    table = pr.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.isin(ids)].copy()
    return table


def test_screening_opportunity_counts_individual_modules():
    from smr_dc_learning.integrated import policy
    from smr_dc_learning.integrated.candidates import MODULE_CAPACITY_BASIS
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    result = mc.screen_draw(tiny_cfg(), tiny_tables(outside_price=400.0), {}, "test", 2035, None,
                            {"test": policy.PolicyCase("test")})
    assert result["capacity_count_basis"] == MODULE_CAPACITY_BASIS
    assert result["opportunity_modules_overlapping"] == 16  # eight 77 MWe modules at each candidate site
    assert result["opportunity_packs_overlapping"] == result["opportunity_modules_overlapping"]


@pytest.mark.parametrize("overrides", [{"batch_years": 5}, {"designs": ["lwr300"]}])
def test_mc_rejects_removed_model_modes_before_creating_outputs(tmp_path, overrides):
    from tests.test_integrated_model import tiny_cfg

    target = tmp_path / "invalid_run"
    with pytest.raises(ValueError, match=r"annual|ipwr77"):
        mc.run_monte_carlo(tiny_cfg(), {}, {}, target, overrides=overrides)
    assert not target.exists()


def test_summary_separates_events_observation_flags_and_failed_draws():
    table = prior_subset("wacc")
    draws = table.sample(4, 7)
    rows = []
    for case, events in (("A", [True, False, None, None]), ("B", [False, True, None, None])):
        for draw_id, event in enumerate(events, 1):
            rows.append(dict(draw_id=draw_id, policy_case=case,
                             run_status="failed" if draw_id == 4 else "completed",
                             resource_cost_busd=float(draw_id) if draw_id < 4 else np.nan,
                             final_year_observed=draw_id < 3,
                             commercialization_success_no_project_support=event))
    results = pd.DataFrame(rows)
    results[mc.SUCCESS_DEFAULT] = results[mc.SUCCESS_DEFAULT].astype("boolean")
    summary = mc.summarize(results, draws, {"policy_cases": ["A", "B"]}, ["wacc"], table)
    quant = summary["policy_comparison_quantiles"]
    assert set(quant.metric) == {"resource_cost_busd"}
    assert quant.set_index("policy_case").loc["A", "p50"] == 2.0
    event = summary["policy_success_probability"].set_index("policy_case").loc["A"]
    assert (event.n_draws, event.n_observed, event.n_unobserved, event.n_failed) == (4, 2, 1, 1)
    assert event.success_probability == 0.5
    assert 0 < event.ci95_low < 0.5 < event.ci95_high < 1
    observation = summary["policy_observation_coverage"].set_index("policy_case").loc["A"]
    assert observation.metric == "final_year_observed"
    assert observation.n_true == 2 and observation.n_failed == 1
    paired = summary["policy_paired_comparison"].iloc[0]
    assert paired.metric == mc.SUCCESS_DEFAULT
    assert paired.n_paired == 2 and paired.n_draws == 4 and paired.n_failed_pairs == 1
    assert paired.mean_difference == 0.0


def test_missing_result_preserves_planned_denominator_and_all_null_success():
    table = prior_subset("wacc")
    draws = table.sample(3, 7)
    results = pd.DataFrame([dict(draw_id=1, policy_case="A", run_status="completed",
                                 commercialization_success_no_project_support=None)])
    summary = mc.summarize(results, draws, {"policy_cases": ["A", "B"]}, ["wacc"], table)
    a = summary["policy_success_probability"].set_index("policy_case").loc["A"]
    b = summary["policy_success_probability"].set_index("policy_case").loc["B"]
    assert (a.n_draws, a.n_unobserved, a.n_failed, a.n_missing_results) == (3, 1, 0, 2)
    assert (b.n_draws, b.n_missing_results) == (3, 3)
    assert pd.isna(a.success_probability) and pd.isna(a.ci95_low)


def test_grid_congestion_has_signed_loadings_and_psd_correlation(tmp_path):
    table = prior_subset("grid_headroom_factor", "interconnection_lead_years_multiplier", "network_upgrade_cost_multiplier")
    path = tmp_path / "priors.csv"
    table.to_frame().to_csv(path, index=False)
    table = pr.PriorTable.from_csv(path)
    corr = table.sample(3000, 123).query("draw_id > 0").drop(columns=["draw_id", "draw_kind"]).corr(method="spearman")
    assert corr.loc["grid_headroom_factor", "interconnection_lead_years_multiplier"] < -0.15
    assert corr.loc["grid_headroom_factor", "network_upgrade_cost_multiplier"] < -0.15
    assert corr.loc["interconnection_lead_years_multiplier", "network_upgrade_cost_multiplier"] > 0.15
    matrix = table.implied_correlation()
    assert matrix.loc["grid_headroom_factor", "network_upgrade_cost_multiplier"] == -0.25
    assert np.linalg.eigvalsh(matrix).min() >= -1e-9


def test_legacy_prior_csv_uses_explicit_congestion_sign_provenance(tmp_path):
    table = prior_subset("grid_headroom_factor", "network_upgrade_cost_multiplier")
    path = tmp_path / "old_priors.csv"
    table.to_frame().drop(columns=["factor_loading", "factor_loading_source"], errors="ignore").to_csv(path, index=False)
    restored = pr.PriorTable.from_csv(path)
    assert restored.implied_correlation().iloc[0, 1] == -0.25
    row = restored.to_frame().set_index("parameter_id").loc["grid_headroom_factor"]
    assert row.factor_loading_source == "legacy_grid_congestion_convention"


def objects():
    return pd.DataFrame([
        dict(object_type="edge", object_id="node-a", region_id="east"),
        dict(object_type="edge", object_id="node-b", region_id="east"),
        dict(object_type="edge", object_id="node-c", region_id="west"),
    ])


def test_hierarchical_draws_reproduce_by_object_and_region_without_policy_keys():
    table = prior_subset("grid_headroom_factor", "network_upgrade_cost_multiplier")
    shares = {"national": 0.2, "region": 0.3, "object": 0.5}
    a = table.sample_hierarchical(128, 71, objects(), variance_shares=shares)
    b = table.sample_hierarchical(128, 71, objects().iloc[::-1], variance_shares=shares)
    keys = ["draw_id", "parameter_id", "object_type", "object_id"]
    pd.testing.assert_frame_equal(a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True))
    assert not a.duplicated(keys).any()
    assert "policy_case" not in a and {"national", "object"} == set(a.level)
    local = a.query("level == 'object' and draw_id > 0 and parameter_id == 'grid_headroom_factor'")
    values = local.pivot(index="draw_id", columns="object_id", values="value")
    assert not np.allclose(values["node-a"], values["node-b"])
    assert local.value.between(0.15, 0.5).all()
    regional = table.sample_hierarchical(32, 71, objects(), variance_shares={"region": 1.0})
    regional = regional.query("level == 'object' and parameter_id == 'grid_headroom_factor'").pivot(index="draw_id", columns="object_id", values="value")
    np.testing.assert_array_equal(regional["node-a"], regional["node-b"])
    assert not np.allclose(regional["node-a"], regional["node-c"])
    national = table.sample_hierarchical(32, 71, objects())
    national = national.query("parameter_id == 'grid_headroom_factor'").pivot(index="draw_id", columns="object_id", values="value")
    np.testing.assert_array_equal(national["national"], national["node-a"])


def test_hierarchy_rejects_invalid_shares_and_ambiguous_object_identity():
    table = prior_subset("grid_headroom_factor")
    with pytest.raises(ValueError, match="variance"):
        table.sample_hierarchical(2, 1, objects(), variance_shares={"national": 0.8, "region": 0.8})
    duplicate = pd.concat([objects(), objects().iloc[:1].assign(region_id="west")])
    with pytest.raises(ValueError, match="object"):
        table.sample_hierarchical(2, 1, duplicate)


def test_object_draw_lookup_replaces_scalar_and_rejects_duplicate_values():
    records = [dict(parameter_id="grid_headroom_factor", object_type="grid_node", object_id="node-a", value=0.15)]
    draw = mc.draw_dict(pd.Series(dict(draw_id=1, draw_kind="sampled", grid_headroom_factor=0.3, _object_draws=records)))
    assert pr.object_draw_value(draw, "grid_headroom_factor", "grid_node", "node-a", 0.5) == 0.15
    assert pr.object_draw_value(draw, "grid_headroom_factor", "grid_node", "node-b", 0.5) == 0.3
    assert pr.object_draw_value({}, "grid_headroom_factor", "grid_node", "node-b", 0.5) == 0.5
    assert pr.object_draw_values(draw, "grid_headroom_factor", "grid_node") == {"node-a": 0.15}
    with pytest.raises(ValueError, match="duplicate"):
        pr.object_draw_values(dict(draw, _object_draws=records * 2), "grid_headroom_factor", "grid_node")


def test_completed_only_full_boolean_summary_does_not_interpolate_flags():
    table = prior_subset("wacc")
    draws = table.sample(2, 7)
    results = pd.DataFrame(dict(draw_id=[1, 2], policy_case=["A", "A"], final_year_observed=[False, True],
                                commercialization_success_no_project_support=[False, True]))
    result = mc.summarize(results, draws, {}, ["wacc"], table)
    assert result["policy_comparison_quantiles"].empty
    assert result["policy_success_probability"].iloc[0].success_probability == 0.5
    assert result["policy_observation_coverage"].iloc[0].observed_fraction == 0.5


def test_full_activity_is_unassessed_instead_of_screening_inactive():
    table = prior_subset("manufacturing_growth")
    activity = mc.parameter_activity({}, {}, table, "P0_48e", 2035, None, {}, stage="full")
    row = activity.iloc[0]
    assert pd.isna(row.active) and row.activity_status == "unassessed"
    assert row.eligible_for_sensitivity and row.policy_case == "P0_48e" and row.stage == "full"


def test_activity_missing_to_finite_is_an_observed_effect(monkeypatch):
    table = prior_subset("outside_cfe_adder")
    median = table.central()["outside_cfe_adder"]

    def threshold_screen(cfg, tables, draw, policy_id, year, overrides, policy_cases):
        return {"best_margin_usd_per_mwh": None if draw["outside_cfe_adder"] <= median else 1.0}

    monkeypatch.setattr(mc, "screen_draw", threshold_screen)
    row = mc.parameter_activity({}, {}, table, "P4_carbon190", 2035, None, {}).iloc[0]
    assert row.active and row.activity_status == "observed_active"


def test_local_no_effect_does_not_claim_global_inactivity(monkeypatch):
    monkeypatch.setattr(mc, "screen_draw", lambda *args: {"finance_eligible_demand_gw": 0.0})
    row = mc.parameter_activity({}, {}, prior_subset("outside_cfe_adder"), "A", 2035, None, {}).iloc[0]
    assert row.activity_status == "no_effect_observed" and row.eligible_for_sensitivity
    assert "does not reach" not in row.reason


def test_screening_activity_and_parameter_provenance_cover_each_policy(tmp_path):
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    table = prior_subset("outside_cfe_adder")
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    tables = dict(tiny_tables(), dir=tmp_path)
    cfg = tiny_cfg()
    settings = dict(seed=71, n_draws=3, workers=1, policy_cases=["P0_48e", "P4_carbon190"],
                    prior_source="csv", parameter_ids=["outside_cfe_adder"],
                    sensitivity_target="best_margin_usd_per_mwh")
    out = tmp_path / "screen"
    result = mc.run_monte_carlo(cfg, settings, tables, out, log=lambda _: None)
    activity = pd.read_csv(out / "parameter_activity.csv")
    assert set(activity.policy_case) == {"P0_48e", "P4_carbon190"}
    assert set(activity.stage) == {"screening"}
    assert activity.set_index("policy_case").loc["P4_carbon190", "active"]
    assert not activity.set_index("policy_case").loc["P0_48e", "active"]
    ranked = result["sensitivity_rank"].query("policy_case == 'P4_carbon190'")
    assert set(ranked.parameter_id) == {"outside_cfe_adder"}
    assert {"target_metrics", "structural_context", "eligible_for_sensitivity"}.issubset(activity.columns)
    provenance = pd.read_csv(out / "draw_parameters.csv")
    assert {"object_id", "object_type", "source", "factor_loading"}.issubset(provenance.columns)
    meta = json.loads((out / "mc_meta.json").read_text())
    assert set(meta["active_parameters_by_policy"]) == set(settings["policy_cases"])
    assert meta["priors_sha256"] and meta["source_sha256"]
    policies = pd.read_csv(out / "policy_provenance.csv").set_index("policy_case")
    assert set(policies.index) == set(settings["policy_cases"])
    p4 = json.loads(policies.loc["P4_carbon190", "policy_definition"])
    assert p4["carbon_price_usd_per_t"] == 190.0
    assert policies.draw_parameters_sha256.nunique() == 1
    assert len(result["results"]) == 8


def test_hierarchical_mc_passes_identical_object_draws_to_each_policy(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.test_integrated_model import tiny_cfg, tiny_tables

    table = prior_subset("grid_headroom_factor")
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    tables = dict(tiny_tables(), dir=tmp_path, uncertainty_objects=objects())
    settings = dict(seed=71, n_draws=2, workers=1, policy_cases=["P0_48e", "P4_carbon190"],
                    prior_source="csv", parameter_ids=["grid_headroom_factor"],
                    hierarchical={"enabled": True, "variance_shares": {"region": 0.5, "object": 0.5}})
    captured = []
    screen_draw = mc.screen_draw

    def capture(cfg, tables, draw, *args):
        captured.append(draw)
        return screen_draw(cfg, tables, draw, *args)

    monkeypatch.setattr(mc, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(mc, "screen_draw", capture)
    result = mc.run_monte_carlo(tiny_cfg(), settings, tables, tmp_path / "hierarchy", activity=False, log=lambda _: None)
    assert set(result["results"].run_status) == {"completed"}
    for a, b in zip(captured[::2], captured[1::2], strict=True):
        assert a == b and len(a["_object_draws"]) == 3
    assert len(result["draw_parameters"].query("level == 'object'")) == 9


def test_full_jobs_finish_summary_and_record_failures_without_losing_draws(tmp_path, monkeypatch):
    from tests.test_integrated_model import tiny_cfg, tiny_tables

    table = prior_subset("wacc")
    table.to_frame().to_csv(tmp_path / "uncertainty_priors.csv", index=False)
    tables = dict(tiny_tables(), dir=tmp_path)
    out = tmp_path / "full"
    run_case = mc.runner.run_case

    def fail_one_policy(*args, **kwargs):
        if kwargs.get("policy_id") == "P0_48e":
            raise RuntimeError("injected draw failure")
        return run_case(*args, **kwargs)

    monkeypatch.setattr(mc.runner, "run_case", fail_one_policy)
    settings = dict(seed=71, n_draws=1, workers=1, solver_threads=4,
                    prior_source="csv", parameter_ids=["wacc"],
                    policy_cases=["P1_no_support", "P0_48e"], stage="full")
    result = mc.run_monte_carlo(tiny_cfg(decision_years=1), settings, tables, out, log=lambda _: None)
    rows = result["results"]
    good = rows[rows.policy_case == "P1_no_support"]
    bad = rows[rows.policy_case == "P0_48e"]
    assert len(good) == len(bad) == 2
    assert set(good.run_status) == {"completed"} and set(bad.run_status) == {"failed"}
    assert bad.error_message.str.contains("injected draw failure").all()
    success = pd.read_csv(out / "policy_success_probability.csv").set_index("policy_case")
    assert success.loc["P1_no_support", "n_unobserved"] == 1
    assert success.loc["P0_48e", "n_failed"] == 1
    assert (out / "policy_observation_coverage.csv").exists()
    meta = json.loads((out / "mc_meta.json").read_text())
    run_meta = json.loads((out / "runs/draw0001_P1_no_support/run_meta.json").read_text())
    # An explicit solver_threads is honoured per worker and recorded in both metadata files.
    assert meta["solver_threads"] == run_meta["model"]["solver"]["threads"] == 4
    activity = pd.read_csv(out / "parameter_activity.csv")
    assert activity.active.isna().all() and set(activity.activity_status) == {"unassessed"}
