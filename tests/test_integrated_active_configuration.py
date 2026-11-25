"""Active planner is annual and uses individual IPWR77 modules only."""
import subprocess
import sys
from pathlib import Path

import pytest

from smr_dc_learning.integrated import demand, experiments, params, policy

ROOT = Path(__file__).resolve().parents[1]


def build(overrides=None):
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    case = policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")["P1_no_support"]
    return params.build_params(ROOT, cfg, case, overrides=overrides)


def test_active_defaults_are_annual_ipwr77_modules():
    p = build()
    assert p.batch_years == 1
    assert p.cfg["designs"] == ["ipwr77"]
    assert set(p.designs) == {"ipwr77"}
    assert p.designs["ipwr77"].cap_mwe == 77
    assert set(p.fuel_supply) == {"leu"}
    assert p.supply_assessment_last_year(2030) == 2030 + 20 + 5 + 30 - 1


@pytest.mark.parametrize("case_name", list(policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")))
def test_all_active_policy_cases_build_with_numeric_budget(case_name):
    cfg = demand.load_config(ROOT / "config/integrated/national_demand.yaml")
    case = policy.load_policy_cases(ROOT / "config/integrated/policy_cases.yaml")[case_name]
    p = params.build_params(ROOT, cfg, case)
    if p.policy.public_budget_usd is not None:
        assert isinstance(p.policy.public_budget_usd, float)
        index, budget_year = cfg["price_index"], case.public_budget_dollar_year or case.dollar_year
        assert p.policy.public_budget_usd == pytest.approx(case.public_budget_usd * index[2024] / index[budget_year])


@pytest.mark.parametrize("batch_years", [0, 2, 5, 10, 1.5, True, None])
def test_removed_multiyear_execution_cannot_be_reenabled(batch_years):
    with pytest.raises(ValueError, match=r"annual.*batch_years.*1"):
        build({"batch_years": batch_years})


@pytest.mark.parametrize("designs", [["lwr300"], ["ipwr77", "lwr300"], [], ["ipwr77", "ipwr77"]])
def test_other_designs_cannot_be_reenabled(designs):
    with pytest.raises(ValueError, match="ipwr77"):
        build({"designs": designs})


def test_experiment_matrix_retains_supply_cases_without_batch_comparison():
    cfg = experiments.load_experiments(ROOT / "config/integrated/experiments_national.yaml")
    assert "I_batch_and_supply_chain" not in cfg["experiments"]
    assert set(cfg["experiments"]["I_supply_chain"]["cells"]) == {
        "no_national_cap", "fuel_unconstrained", "fuel_half"}
    assert all("batch_years" not in cell for spec in cfg["experiments"].values() for cell in spec["cells"].values())


def test_custom_experiment_cannot_restore_multiyear_execution(tmp_path):
    path = tmp_path / "stale.yaml"
    path.write_text("experiments:\n  stale:\n    cells:\n      five_years: {batch_years: 5}\n")
    with pytest.raises(ValueError, match=r"annual.*batch_years.*1"):
        experiments.load_experiments(path)


def test_cli_has_no_batch_length_option():
    result = subprocess.run([sys.executable, "scripts/run_integrated_model.py", "--help"], cwd=ROOT,
                            text=True, capture_output=True, check=True, timeout=30)
    assert "--batch-years" not in result.stdout
    assert "annual" in result.stdout


def test_cli_rejects_stale_batch_override_before_loading_inputs(monkeypatch):
    from scripts import run_integrated_model as cli
    monkeypatch.setattr(sys, "argv", ["run_integrated_model.py", "--set", "batch_years=5"])
    monkeypatch.setattr(cli.runner, "load_tables", lambda _: pytest.fail("invalid execution mode reached input loading"))
    with pytest.raises(ValueError, match=r"annual.*batch_years.*1"):
        cli.main()
