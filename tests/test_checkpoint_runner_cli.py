"""Opt-in recovery is reachable from the real API and single-run CLI."""
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

from smr_dc_learning.integrated import ROOT, runner, resources, solver
from smr_dc_learning.integrated.coordination import Coordinator
from tests.test_integrated_model import tiny_cfg
from tests.test_integrated_planner import _two_module_tables


def test_run_case_resumes_and_discloses_both_projection_identities(tmp_path, monkeypatch):
    cfg = tiny_cfg(decision_years=2, manufacturing_limits={"ipwr77": 1}, manufacturing_growth=0.)
    tables = _two_module_tables()
    tables["config"] = deepcopy(cfg)
    tables["config"]["demand"]["macro"] = {"scenario": "reference_build_marker"}
    original = Coordinator._decision_batch

    def stop(co, batch, **kwargs):
        if batch[0] == 2031:
            raise RuntimeError("interrupted after first committed year")
        return original(co, batch, **kwargs)

    monkeypatch.setattr(Coordinator, "_decision_batch", stop)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run_case(cfg, tables, run_id="resume", out_dir=tmp_path / "out", policy_id="P0_48e",
                        checkpoint_dir=tmp_path / "state")
    monkeypatch.setattr(Coordinator, "_decision_batch", original)
    result = runner.run_case(cfg, tables, run_id="resume", out_dir=tmp_path / "out", policy_id="P0_48e",
                             checkpoint_dir=tmp_path / "state", resume=True)
    assert len(result["records"].commitments) == 2
    assert result["meta"]["checkpoint"]["resumed"] is True
    assert result["meta"]["checkpoint"]["restored_years"] == 1
    assert result["meta"]["build_reference_projection"]["macro"]["scenario"] == "reference_build_marker"
    assert result["meta"]["run_projection"]["macro"] == cfg["demand"].get("macro")


def script():
    spec = importlib.util.spec_from_file_location("checkpoint_cli", ROOT / "scripts/run_integrated_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_transports_explicit_resume_without_changing_acceleration(tmp_path, monkeypatch):
    module = script()
    from smr_dc_learning.integrated import demand

    cfg = tiny_cfg()
    monkeypatch.setattr(demand, "load_config", lambda path: cfg)
    monkeypatch.setattr(resources, "run_guard", lambda *a, **k: nullcontext())
    monkeypatch.setattr(solver, "size_fan_out", lambda *a, **k: (1, 1))
    monkeypatch.setattr(runner, "load_tables", lambda cfg: {})
    observed = []

    def run(cfg, tables, **kwargs):
        observed.append((cfg, kwargs))
        return dict(wall_seconds=0., headline={})

    monkeypatch.setattr(runner, "run_case", run)
    monkeypatch.setattr(sys, "argv", ["run_integrated_model.py", "--checkpoint-dir", str(tmp_path), "--resume"])
    module.main()
    used_cfg, arguments = observed[0]
    assert Path(arguments["checkpoint_dir"]) == tmp_path and arguments["resume"] is True
    assert used_cfg["model"]["parallel_counterfactual"] is True
    assert used_cfg["model"]["same_window_cache"] is True
    assert used_cfg["model"]["separable_blocks"] is True


def test_cli_resume_without_directory_fails_before_loading_tables(monkeypatch):
    module = script()
    monkeypatch.setattr(runner, "load_tables", lambda *a: pytest.fail("invalid arguments loaded national data"))
    monkeypatch.setattr(sys, "argv", ["run_integrated_model.py", "--resume"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
