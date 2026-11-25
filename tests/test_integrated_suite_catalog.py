from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import yaml

from smr_dc_learning.integrated import ROOT
from smr_dc_learning.integrated.suite_catalog import build_suite_plan

OBJECTIVES = ("private_cost", "resource_net_of_service_value")


def test_full_suite_catalog_has_every_expected_unique_trajectory():
    plan = build_suite_plan("private_cost")

    assert set(plan) == {
        "objective", "config", "experiments", "mc", "policies", "tasks",
        "counts", "excluded", "shared_config_hash",
    }
    # 63 enabled matrix cells, including the six O_smr_eligibility cells, P_deferral_cap (cap6, cap8),
    # Q_plant_land (brownfield_scenario) and R_capacity_price (B_calendar_2024, D_pjm_uncapped); T4_included,
    # H_migration M1-M3 and the EPRI macro paths are disabled.
    # S7 brownfield is a plant land rule (candidates.plant_land_scenario), not a run scenario: its connected
    # patches are too large for the one-site-per-patch rule.
    assert plan["counts"] == {
        "policies": 12,
        "matrix": 63,
        "frontier": 30,
        "monte_carlo": 1548,
        "total": 1653,
    }
    assert len(plan["tasks"]) == 1653
    assert len({task["task_id"] for task in plan["tasks"]}) == 1653
    assert all(task["task_id"] == task["relative_dir"] for task in plan["tasks"])
    assert all(task["overrides"]["objective"] == "private_cost" for task in plan["tasks"])
    assert plan["config"]["model"]["start_year"] == 2030
    assert plan["config"]["model"]["decision_years"] == 21
    # Solver threads are sized per machine at run time, never pinned into the plan or its fingerprint.
    assert all("threads" not in task["overrides"].get("solver", {}) for task in plan["tasks"])


def test_objective_is_the_only_shared_research_configuration_difference():
    private = build_suite_plan(OBJECTIVES[0])
    resource = build_suite_plan(OBJECTIVES[1])

    assert private["shared_config_hash"] == resource["shared_config_hash"]
    assert private["config"]["model"]["objective"] == OBJECTIVES[0]
    assert resource["config"]["model"]["objective"] == OBJECTIVES[1]
    for left, right in zip(private["tasks"], resource["tasks"], strict=True):
        left = copy.deepcopy(left)
        right = copy.deepcopy(right)
        del left["overrides"]["objective"]
        del right["overrides"]["objective"]
        assert left == right


def test_task_contracts_and_mc_scope_are_explicit():
    plan = build_suite_plan("resource_net_of_service_value")
    deterministic = [task for task in plan["tasks"] if task["family"] != "monte_carlo"]
    sampled = [task for task in plan["tasks"] if task["family"] == "monte_carlo"]

    required = {
        "task_id", "family", "policy_id", "relative_dir", "overrides",
        "demand_overrides", "policy_overrides", "siting_scenario",
    }
    assert all(set(task) == required for task in deterministic)
    assert all(set(task) == required | {"draw_id"} for task in sampled)
    assert plan["mc"]["stage"] == "full"
    assert plan["mc"]["solver_threads"] is None
    assert plan["mc"]["policy_cases"] == list(plan["policies"])
    assert {task["draw_id"] for task in sampled} == set(range(129))
    assert {task["policy_id"] for task in sampled} == set(plan["policies"])
    assert all(task["relative_dir"].startswith("monte_carlo/runs/draw") for task in sampled)
    assert any(item["cell"] == "T4_included" for item in plan["excluded"])
    assert {item["cell"] for item in plan["excluded"]} >= {"epri_low", "epri_high"}


def test_returned_plans_do_not_share_nested_configuration():
    first = build_suite_plan("private_cost")
    first["tasks"][0]["overrides"]["objective"] = "mutated"
    first["experiments"]["experiments"]["A_nominal_to_anchorable"]["cells"].clear()

    second = build_suite_plan("private_cost")
    assert second["tasks"][0]["overrides"]["objective"] == "private_cost"
    assert len(second["experiments"]["experiments"]["A_nominal_to_anchorable"]["cells"]) == 4


@pytest.mark.parametrize("objective", ["resource_cost", "", "PRIVATE_COST"])
def test_rejects_unsupported_objectives(objective):
    with pytest.raises(ValueError, match="objective"):
        build_suite_plan(objective)


def test_rejects_objective_and_horizon_leaks_from_experiment_cells(tmp_path):
    root = _config_root(tmp_path)
    path = root / "config/integrated/experiments_national.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["experiments"]["bad"] = {
        "cells": {"objective_leak": {"objective": "private_cost"}}
    }
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    with pytest.raises(ValueError, match=r"objective_leak.*objective"):
        build_suite_plan("private_cost", root=root)

    raw["experiments"]["bad"]["cells"] = {"horizon_leak": {"decision_years": 2}}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match=r"horizon_leak.*decision_years"):
        build_suite_plan("private_cost", root=root)


@pytest.mark.parametrize("setting", ["mip_gap", "time_limit_s"])
def test_rejects_matrix_cell_solver_numerical_overrides(tmp_path, setting):
    root = _config_root(tmp_path)
    path = root / "config/integrated/experiments_national.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["experiments"]["bad"] = {
        "cells": {"solver_leak": {"solver": {setting: 0}}}
    }
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    with pytest.raises(ValueError, match=rf"solver_leak.*solver\.{setting}"):
        build_suite_plan("private_cost", root=root)


def test_rejects_unsafe_identifiers_and_missing_frontier_policies(tmp_path):
    root = _config_root(tmp_path)
    path = root / "config/integrated/experiments_national.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["experiments"]["../escape"] = {"cells": {"cell": {}}}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="safe path component"):
        build_suite_plan("private_cost", root=root)

    raw["experiments"].pop("../escape")
    raw.setdefault("frontier", {})["itc_cases"] = ["missing_policy"]
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="missing_policy"):
        build_suite_plan("private_cost", root=root)


def _config_root(tmp_path: Path) -> Path:
    destination = tmp_path / "project/config/integrated"
    shutil.copytree(ROOT / "config/integrated", destination)
    return tmp_path / "project"
