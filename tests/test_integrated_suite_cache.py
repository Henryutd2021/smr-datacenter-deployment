"""The suite passes one shared execution cache to all task workers."""
from __future__ import annotations

from smr_dc_learning.integrated import suite


def test_suite_cache_path_is_execution_only(tmp_path, monkeypatch):
    task = {"task_id": "policies/P0", "family": "policies", "policy_id": "P0",
            "relative_dir": "policies/P0", "overrides": {"objective": "private_cost"}}
    calls = []

    def stop_before_solver(*args, **kwargs):
        calls.append(kwargs["overrides"])
        raise RuntimeError("stop before solver")

    monkeypatch.setattr(suite.runner, "run_case", stop_before_solver)
    fingerprints = []
    for name in ("first", "second"):
        base = tmp_path / name
        base.mkdir()
        context = {"out_dir": str(base), "fingerprint": "same-suite-inputs", "threads": 2,
                   "config": {"model": {"objective": "private_cost"}},
                   "objective": "private_cost", "tables": {}, "policy_cases": {"P0": object()}}
        monkeypatch.setattr(suite, "_CONTEXT", context)
        fingerprints.append(suite._task_fingerprint(context, task))
        result = suite._run_task(task)
        assert result["run_status"] == "failed"
        assert calls[-1]["run_cache_dir"] == str(base / ".run_cache")
        assert calls[-1]["solver"]["threads"] == 2
    assert fingerprints[0] == fingerprints[1]
