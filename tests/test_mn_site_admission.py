"""An explicit MN legal scenario cannot be reopened by timing or screening paths."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from smr_dc_learning.integrated import evaluator, params, policy, runner
from smr_dc_learning.integrated.demand import load_config
from smr_dc_learning.integrated.input_provenance import stage_contract
from test_integrated_model import tiny_cfg, tiny_tables
from test_integrated_spatial_repairs import S2, site

ROOT = Path(__file__).resolve().parents[1]
MN = {"scenario": "mn_current_law_no_documented_exemption"}


def _select(model=None):
    rows = [dict(site("mn-earlier"), state="MN", earliest_order_year=2030),
            dict(site("wi-later"), state="WI", earliest_order_year=2031)]
    # Shared land id catches exclusion after representative selection losing the usable WI point.
    frame = pd.DataFrame(rows)
    p = SimpleNamespace(cfg=model or {}, designs={"ipwr77": None})
    return runner.select_sites({"candidates": {"patches": {"scenario": S2}}}, frame, p, S2)


def test_conditional_baseline_keeps_prior_representative_and_values():
    default = _select()
    assert default.site_id.tolist() == ["mn-earlier"]
    pd.testing.assert_frame_equal(default, _select({"site_admission": {"scenario": "conditional_research"}}))


def test_mn_exclusion_precedes_shared_land_representative_selection():
    assert _select({"site_admission": MN, "state_gate_class1_blocked": False}).site_id.tolist() == ["wi-later"]


@pytest.mark.parametrize("setting", [None, "MN", [], {}, {"scenario": None},
                                    {"scenario": "mn_typo"}, {"scenario": MN["scenario"], "exempt_sites": ["x"]}])
def test_invalid_scenario_configuration_is_rejected(setting):
    with pytest.raises(ValueError, match="site_admission"):
        params.validate_active_model_config({"designs": ["ipwr77"], "site_admission": setting})


def test_explicit_mn_scenario_requires_a_known_state():
    frame = pd.DataFrame([dict(site(), state=None)])
    p = SimpleNamespace(cfg={"site_admission": MN}, designs={"ipwr77": None})
    with pytest.raises(ValueError, match="state"):
        runner.select_sites({"candidates": {"patches": {"scenario": S2}}}, frame, p, S2)


def test_runtime_override_cannot_bypass_exclusion():
    cfg, tables = tiny_cfg(), tiny_tables()
    tables["sites"].loc[tables["sites"].site_id.eq("s_good"), ["state", "state_gate_class"]] = ["MN", 2]
    favourable = policy.PolicyCase("zero_delay", state_gate_delay_years={1: 0, 2: 0, 3: 0})
    data, _ = runner.build_run(cfg, tables, policy_id="zero_delay", policy_cases={"zero_delay": favourable},
                               overrides={"site_admission": MN, "state_gate_class1_blocked": False,
                                          "deadline_constraints": False})
    assert data.sites.site_id.tolist() == ["s_late"]
    assert data.edges.site_id.tolist() == ["s_late"]
    assert data.params.cfg["site_admission"] == MN  # Effective run metadata retains the decision.
    selected, edges, _ = runner.usable_edges(cfg, data.params, tables["demand"], tables["sites"], tables["edges"])
    assert set(selected.site_id) == set(edges.site_id) == {"s_late"}


def test_standalone_evaluator_filters_raw_sites_despite_zero_policy_delay():
    cfg, tables = tiny_cfg(deadline_constraints=False), tiny_tables()
    tables["sites"].loc[tables["sites"].site_id.eq("s_good"), ["state", "state_gate_class"]] = ["MN", 2]
    favourable = policy.PolicyCase("zero_delay", state_gate_delay_years={1: 0, 2: 0, 3: 0})
    data, _ = runner.build_run(cfg, tables, policy_id="zero_delay", policy_cases={"zero_delay": favourable})
    data.params.cfg["site_admission"] = MN
    projects = evaluator.evaluate_projects(tables["sites"], tables["edges"], data.cluster_frame(2035, 1),
                                          data.params, {"ipwr77": 1500.}, {"ipwr77": 3500.}, 2035)
    assert set(projects.site_id) == {"s_late"}


def test_all_mn_raw_candidates_give_an_empty_screen_without_reopening_sites():
    cfg, tables = tiny_cfg(), tiny_tables()
    data, _ = runner.build_run(cfg, tables, policy_id="P1_no_support")
    tables["sites"]["state"] = "MN"
    data.params.cfg["site_admission"] = MN
    projects = evaluator.evaluate_projects(tables["sites"], tables["edges"], data.cluster_frame(2035, 1),
                                          data.params, {"ipwr77": 1500.}, {"ipwr77": 3500.}, 2035)
    assert projects.empty


def test_scenario_changes_no_materialized_input_contract():
    baseline = load_config(ROOT / "config/integrated/national_demand.yaml")
    variant = load_config(ROOT / "config/integrated/mn_current_law.yaml")
    for stage in ("demand", "sites", "edges", "priors"):
        assert stage_contract(stage, variant) == stage_contract(stage, baseline)
