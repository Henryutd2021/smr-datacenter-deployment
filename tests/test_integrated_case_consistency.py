"""Regression checks for policy windows, shared case settings and active MC priors."""

import copy
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from smr_dc_learning.integrated import demand, experiments, policy, priors
from smr_dc_learning.integrated import monte_carlo as mc

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_config_priors_restore_missing_supply_parameters(tmp_path):
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    built = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    missing = {"national_manufacturing_cap_multiplier", "fuel_supply_multiplier"}
    built.priors = built.priors[~built.priors.parameter_id.isin(missing)].copy()
    path = tmp_path / "uncertainty_priors.csv"
    built.to_frame().to_csv(path, index=False)

    table, provenance = mc.runtime_priors(cfg, {}, path)

    assert missing | {"macro_demand_quantile", "demand_ramp_years_multiplier"} <= set(table.priors.parameter_id)
    assert missing <= set(provenance["missing_from_built_csv"])
    assert provenance["prior_source"] == "config"
    assert provenance["config_priors_sha256"] and provenance["built_priors_sha256"]
    assert table.priors.set_index("parameter_id").loc["fuel_supply_multiplier", "source"]


def test_custom_csv_requires_explicit_subset_and_retains_custom_distribution(tmp_path):
    cfg = demand.load_config(ROOT / "config/integrated/base.yaml")
    table = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("wacc")].copy()
    # A deliberate custom prior remains supported, but cannot silently stand in for all priors.
    table.priors.loc[:, ["low", "mode", "high", "p05", "p50", "p95"]] = .04
    path = tmp_path / "uncertainty_priors.csv"
    table.to_frame().to_csv(path, index=False)
    with pytest.raises(ValueError, match="parameter_ids"):
        mc.runtime_priors(cfg, {"prior_source": "csv"}, path)
    selected, provenance = mc.runtime_priors(cfg, {"prior_source": "csv", "parameter_ids": ["wacc"]}, path)
    assert selected.central() == {"wacc": .04}
    assert provenance["prior_source"] == "csv"
    assert provenance["selected_parameter_ids"] == ["wacc"]


def test_frontier_passes_calendar_windows():
    matrix = experiments.load_experiments(ROOT / "config/integrated/experiments_national.yaml")
    cell = next(iter(experiments.frontier_cells(matrix["frontier"]).values()))
    assert cell["success_windows"]["calendar_years"] == [[2040, 2044], [2045, 2049]]


def test_case_preserves_common_nested_settings(monkeypatch, tmp_path):
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    captured = {}

    def run_case(*args, **kwargs):
        captured.update(kwargs)
        return {"headline": {}}

    monkeypatch.setattr(experiments.runner, "run_case", run_case)
    common = {"supply_paths": {"national_new_capacity_mw_by_kind": {"grid": 1234}}}
    before = copy.deepcopy(common)
    spec = {"supply_paths": {"technologies": {"onsite_gas": {"lead_years": 5}}}}
    experiments._cell_job((cfg, {}, "L_bridge_sensitivity", "onsite_delay5", spec,
                           "P0_48e", common, tmp_path, 1))
    supplied = captured["overrides"]["supply_paths"]
    assert supplied["national_new_capacity_mw_by_kind"]["grid"] == 1234
    assert supplied["technologies"]["onsite_gas"]["lead_years"] == 5
    assert common == before


def test_no_support_reference_sunset_does_not_move_with_irrelevant_policy_draw():
    cases = policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")
    draw = {"policy_sunset_shift_years": 3, "policy_credit_value_multiplier": .8}
    unsupported = cases["P1_no_support"]
    assert unsupported.with_draw(draw).support_sunset_year == unsupported.support_sunset_year
    supported = cases["P0_48e"].with_draw(draw)
    assert supported.support_sunset_year == 2038
    assert supported.itc(2038) == pytest.approx(.15 * .8)


@pytest.mark.parametrize("transform", [
    lambda case: case,
    lambda case: case.with_draw({"policy_sunset_shift_years": 2, "policy_credit_value_multiplier": .8}),
    lambda case: case.deflated({2024: 100., 2026: 110.}, 2026),
])
def test_frontier_policy_metadata_uses_final_instrument_values(transform):
    base = policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P0_48e"]
    frontier = transform(replace(base, clean_firm_premium_usd_per_mwh=40.))
    assert frontier.to_dict()["market_support"] == ["clean_firm_premium"]
    assert base.to_dict()["market_support"] == []


def test_policy_metadata_removes_disabled_derived_tags_and_keeps_manual_categories():
    case = policy.PolicyCase("custom", carbon_price_usd_per_t=190.,
                             market_support=("custom_procurement", "carbon_price", "custom_procurement"))
    revised = replace(case, carbon_price_usd_per_t=0., clean_firm_premium_usd_per_mwh=20.)
    assert revised.to_dict()["market_support"] == ["custom_procurement", "clean_firm_premium"]


@pytest.mark.parametrize("events,coverage,basis", [
    ([True, False], 1., "all_planned_draws_observed"),
    ([True, None], .5, "conditional_on_observed_draws"),
    ([None, None], 0., "no_observed_outcomes"),
])
def test_event_estimates_label_coverage_and_do_not_fill_missing_outcomes(events, coverage, basis):
    table = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("wacc")].copy()
    draws = table.sample(2, 9)
    results = pd.DataFrame({"draw_id": [1, 2], "policy_case": ["P1_no_support"] * 2,
                            "run_status": ["completed"] * 2, mc.SUCCESS_DEFAULT: events})
    result = mc.summarize(results, draws, {}, ["wacc"], table)
    row = result["policy_success_probability"].iloc[0]
    assert row.observation_fraction == coverage
    assert row.estimate_basis == basis
    assert row.probability_conditional_on_observation == (coverage < 1.)
    if coverage == 1.:
        assert row.success_probability_all_draws == .5
    else:
        assert pd.isna(row.success_probability_all_draws)
    if coverage == .5:
        assert row.success_probability == 1.
        assert row.all_draws_probability_lower_bound == .5
        assert row.all_draws_probability_upper_bound == 1.
    if not coverage:
        assert pd.isna(row.success_probability)


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_post_sunset_events_retain_coverage_when_every_outcome_is_missing(missing):
    table = priors.PriorTable.from_yaml(ROOT / "config/integrated/priors.yaml")
    table.priors = table.priors[table.priors.parameter_id.eq("wacc")].copy()
    draws = table.sample(2, 9)
    post = ["post_sunset_commercialization_success_no_project_support",
            "post_sunset_commercialization_success_no_policy_dependence"]
    results = pd.DataFrame({"draw_id": [1, 2], "policy_case": ["P2_itc_extended"] * 2,
                            "run_status": ["completed"] * 2, mc.SUCCESS_DEFAULT: [False, True],
                            **{name: [missing, missing] for name in post}})
    result = mc.summarize(results, draws, {"stage": "full"}, ["wacc"], table)
    events = result["policy_event_probability"].set_index("metric")
    assert set(post) <= set(events.index)
    assert events.loc[post, "metric_type"].eq("event").all()
    assert events.loc[post, "n_observed"].eq(0).all()
    assert events.loc[post, "n_unobserved"].eq(2).all()
    assert events.loc[post, "success_probability"].isna().all()
    assert result["policy_success_probability"].iloc[0].success_probability == .5


def test_cost_reporting_metadata_is_not_a_sampled_outcome():
    results = pd.DataFrame({"resource_cost_includes_penalties": [True, True], "cost_pv_base_year": [2030, 2030],
                            "prescreen_truncated_any": [False, True], mc.SUCCESS_DEFAULT: [False, True]})
    kinds = mc._metric_types(results, {"stage": "full"})
    assert "resource_cost_includes_penalties" not in kinds
    assert "cost_pv_base_year" not in kinds
    assert kinds["prescreen_truncated_any"] == "event"
    assert kinds[mc.SUCCESS_DEFAULT] == "event"
