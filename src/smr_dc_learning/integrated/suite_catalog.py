"""Pure task-catalog construction for the dual-objective national suite."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from smr_dc_learning.integrated import ROOT, demand, experiments
from smr_dc_learning.integrated import policy as policy_module

SUPPORTED_OBJECTIVES = {"private_cost", "resource_net_of_service_value"}
FORBIDDEN_CELL_KEYS = {"objective", "start_year", "decision_years", "lookahead_years"}
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_component(value: str, *, label: str) -> str:
    value = str(value)
    if not _SAFE_COMPONENT.fullmatch(value) or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{label} must be a safe path component: {value!r}")
    return value


def _find_forbidden(value: Any, path: tuple[str, ...] = ()) -> tuple[str, ...] | None:
    if isinstance(value, dict):
        for key, child in value.items():
            current = (*path, str(key))
            if key in FORBIDDEN_CELL_KEYS:
                return current
            found = _find_forbidden(child, current)
            if found:
                return found
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found = _find_forbidden(child, (*path, str(index)))
            if found:
                return found
    return None


def _validate_solver_override(cell: dict, *, label: str) -> None:
    solver = cell.get("solver")
    if not isinstance(solver, dict):
        return
    numerical = sorted(set(solver) - {"threads"})
    if numerical:
        raise ValueError(f"{label} cannot override solver.{numerical[0]}")


def _task(
    *,
    family: str,
    policy_id: str,
    relative_dir: str,
    objective: str,
    overrides: dict | None = None,
    demand_overrides: dict | None = None,
    policy_overrides: dict | None = None,
    siting_scenario: str | None = None,
) -> dict:
    model_overrides = copy.deepcopy(overrides or {})
    model_overrides["objective"] = objective
    return {
        "task_id": relative_dir,
        "family": family,
        "policy_id": policy_id,
        "relative_dir": relative_dir,
        "overrides": model_overrides,
        "demand_overrides": copy.deepcopy(demand_overrides),
        "policy_overrides": copy.deepcopy(policy_overrides),
        "siting_scenario": siting_scenario,
    }


def _disabled_cells(raw_experiments: dict) -> list[dict]:
    disabled = []
    for experiment_id, spec in raw_experiments.get("experiments", {}).items():
        _safe_component(experiment_id, label="experiment id")
        for cell_id, cell in spec.get("cells", {}).items():
            _safe_component(cell_id, label=f"cell id in {experiment_id}")
            if cell is None:
                reason = "requires unavailable matching-scope inputs"
                if cell_id == "T4_included":
                    reason = "requires an explicit retained-tiers T4 input rebuild"
                disabled.append({
                    "family": "matrix",
                    "experiment": experiment_id,
                    "cell": cell_id,
                    "reason": reason,
                })
    return disabled


def build_suite_plan(objective: str, *, root: Path = ROOT) -> dict:
    """Build the complete national task plan without loading tables or solving.

    The two supported objectives produce identical catalogs and research settings
    apart from the objective value injected into the base model and every task.
    """
    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(f"unsupported objective {objective!r}; expected one of {sorted(SUPPORTED_OBJECTIVES)}")

    root = Path(root)
    config_dir = root / "config" / "integrated"
    config = demand.load_config(config_dir / "national_demand.yaml")
    raw_experiments = demand.load_config(config_dir / "experiments_national.yaml")
    experiment_config = experiments.load_experiments(config_dir / "experiments_national.yaml")
    mc = demand.load_config(config_dir / "mc_national.yaml")
    policy_objects = policy_module.load_policy_cases(config_dir / "policy_cases.yaml")
    policies = {case_id: case.to_dict() for case_id, case in policy_objects.items()}

    if config.get("model", {}).get("start_year") != 2030 or config.get("model", {}).get("decision_years") != 21:
        raise ValueError("national suite requires the complete 2030-2050 decision horizon")

    config = copy.deepcopy(config)
    config["model"]["objective"] = objective
    mc = copy.deepcopy(mc)
    mc["policy_cases"] = list(policies)
    mc["stage"] = "full"

    tasks: list[dict] = []
    for policy_id in policies:
        safe_policy = _safe_component(policy_id, label="policy id")
        relative = f"policies/{safe_policy}"
        tasks.append(_task(family="policies", policy_id=policy_id, relative_dir=relative, objective=objective))

    default_policy = policy_module.default_case(config_dir / "policy_cases.yaml")
    if default_policy not in policies:
        raise ValueError(f"default policy is missing: {default_policy}")
    for experiment_id, spec in experiment_config.get("experiments", {}).items():
        safe_experiment = _safe_component(experiment_id, label="experiment id")
        for cell_id, original_cell in spec.get("cells", {}).items():
            safe_cell = _safe_component(cell_id, label=f"cell id in {experiment_id}")
            cell = copy.deepcopy(original_cell)
            forbidden = _find_forbidden(cell)
            if forbidden:
                raise ValueError(f"matrix cell {experiment_id}/{cell_id} cannot override {'.'.join(forbidden)}")
            _validate_solver_override(cell, label=f"matrix cell {experiment_id}/{cell_id}")
            demand_overrides = cell.pop("demand_overrides", None)
            if isinstance(demand_overrides, dict) and "inventory" in demand_overrides:
                raise ValueError(f"matrix cell {experiment_id}/{cell_id}: inventory overrides require rebuilt inputs")
            policy_id = cell.pop("policy", default_policy)
            if policy_id not in policies:
                raise ValueError(f"matrix cell {experiment_id}/{cell_id} references missing policy {policy_id}")
            policy_overrides = cell.pop("policy_overrides", None)
            siting_scenario = cell.pop("siting_scenario", None)
            experiments.validate_cell_overrides(config, cell, demand_overrides)
            relative = f"matrix/{safe_experiment}/{safe_cell}"
            tasks.append(_task(
                family="matrix", policy_id=policy_id, relative_dir=relative, objective=objective,
                overrides=cell, demand_overrides=demand_overrides, policy_overrides=policy_overrides,
                siting_scenario=siting_scenario,
            ))

    frontier = experiments.frontier_cells(experiment_config["frontier"])
    for cell_id, original_cell in frontier.items():
        safe_cell = _safe_component(cell_id, label="frontier cell id")
        cell = copy.deepcopy(original_cell)
        forbidden = _find_forbidden(cell)
        if forbidden:
            raise ValueError(f"frontier cell {cell_id} cannot override {'.'.join(forbidden)}")
        _validate_solver_override(cell, label=f"frontier cell {cell_id}")
        policy_id = cell.pop("policy")
        if policy_id not in policies:
            raise ValueError(f"frontier cell {cell_id} references missing policy {policy_id}")
        policy_overrides = cell.pop("policy_overrides", None)
        experiments.validate_cell_overrides(config, cell)
        relative = f"frontier/{safe_cell}"
        tasks.append(_task(
            family="frontier", policy_id=policy_id, relative_dir=relative, objective=objective,
            overrides=cell, policy_overrides=policy_overrides,
        ))

    n_draws = int(mc["n_draws"])
    if n_draws < 1:
        raise ValueError("MC n_draws must be positive")
    for draw_id in range(n_draws + 1):
        for policy_id in policies:
            safe_policy = _safe_component(policy_id, label="policy id")
            relative = f"monte_carlo/runs/draw{draw_id:04d}_{safe_policy}"
            descriptor = _task(
                family="monte_carlo", policy_id=policy_id, relative_dir=relative, objective=objective,
            )
            descriptor["draw_id"] = draw_id
            tasks.append(descriptor)

    counts = {
        "policies": len(policies),
        "matrix": sum(len(spec.get("cells", {})) for spec in experiment_config.get("experiments", {}).values()),
        "frontier": len(frontier),
        "monte_carlo": (n_draws + 1) * len(policies),
    }
    counts["total"] = sum(counts.values())
    if len({task["relative_dir"] for task in tasks}) != len(tasks):
        raise ValueError("suite task paths are not unique")
    if len(tasks) != counts["total"]:
        raise ValueError("suite task count does not match catalog")

    shared_config = copy.deepcopy(config)
    del shared_config["model"]["objective"]
    shared_hash = _canonical_hash({
        "config": shared_config,
        "experiments": experiment_config,
        "mc": mc,
        "policies": policies,
    })
    return {
        "objective": objective,
        "config": copy.deepcopy(config),
        "experiments": copy.deepcopy(experiment_config),
        "mc": copy.deepcopy(mc),
        "policies": copy.deepcopy(policies),
        "tasks": copy.deepcopy(tasks),
        "counts": counts,
        "excluded": _disabled_cells(raw_experiments),
        "shared_config_hash": shared_hash,
    }
