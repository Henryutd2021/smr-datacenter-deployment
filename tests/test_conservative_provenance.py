"""A result must describe files captured before execution, not replacement files."""
import json

import pandas as pd
import pytest

from smr_dc_learning.integrated import outputs, runner
from test_integrated_model import tiny_cfg, tiny_tables


def test_source_hashes_include_runtime_learning_and_data_modules(tmp_path):
    for name in ("learning/curves.py", "learning/lr_workbook.py", "learning/inl_workbook.py", "data/eia861.py"):
        path = tmp_path / "src/smr_dc_learning" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# runtime dependency\n")
    hashes = outputs.source_hashes(tmp_path)
    assert all(hashes.get(f"src/smr_dc_learning/{name}") for name in
               ("learning/curves.py", "learning/lr_workbook.py", "learning/inl_workbook.py", "data/eia861.py"))


def test_atomic_output_keeps_previous_file_when_writer_fails(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text('{"previous": true}')

    def fail(stream):
        stream.write('{"broken":')
        raise OSError("simulated full disk")

    with pytest.raises(OSError, match="full disk"):
        outputs.atomic_write(path, fail)
    assert json.loads(path.read_text()) == {"previous": True}
    assert list(tmp_path.iterdir()) == [path]


def test_load_tables_detects_input_replacement_during_load(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import input_provenance

    names = ("anchor_demand_pipeline_records", "anchor_demand", "smr_candidate_sites", "delivery_edges",
             "demand_clusters", "supply_cohorts", "outside_price_paths")
    for name in names:
        pd.DataFrame({"value": [1]}).to_parquet(tmp_path / f"{name}.parquet")
    monkeypatch.setattr(input_provenance, "validate_integrated_inputs", lambda *a, **k: {})
    read = pd.read_parquet
    changed = False

    def replace_after_read(path, *args, **kwargs):
        nonlocal changed
        value = read(path, *args, **kwargs)
        if not changed:
            changed = True
            pd.DataFrame({"value": [2]}).to_parquet(path)
        return value

    monkeypatch.setattr(pd, "read_parquet", replace_after_read)
    with pytest.raises(ValueError, match="provenance.*changed"):
        runner.load_tables({"demand": {}}, tmp_path)


def test_run_rejects_input_drift_instead_of_publishing_new_hash(tmp_path, monkeypatch):
    tables = tiny_tables()
    tables["dir"] = tmp_path / "inputs"
    tables["dir"].mkdir()
    path = tables["dir"] / "anchor_demand.parquet"
    tables["demand"].to_parquet(path)
    cfg = tiny_cfg(decision_years=1, lookahead_years=1, smr_allowed=False)
    original_run = runner.co.Coordinator.run

    def run_then_change(self):
        records = original_run(self)
        path.write_bytes(b"replaced after assembly")
        return records

    monkeypatch.setattr(runner.co.Coordinator, "run", run_then_change)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="provenance.*changed"):
        runner.run_case(cfg, tables, run_id="drift", out_dir=out, policy_id="P1_no_support")
    assert not (out / "run_meta.json").exists()


def test_successful_run_records_pre_execution_provenance(tmp_path):
    cfg = tiny_cfg(decision_years=1, lookahead_years=1, smr_allowed=False)
    tables = tiny_tables()
    tables["dir"] = tmp_path / "synthetic-inputs"
    result = runner.run_case(cfg, tables, run_id="stable", out_dir=tmp_path / "run", policy_id="P1_no_support")
    assert result["meta"]["provenance_capture_phase"] == "before_run_assembly"
    assert result["meta"]["provenance_unchanged"] is True


def test_in_memory_run_without_output_keeps_optional_input_directory(tmp_path):
    cfg = tiny_cfg(decision_years=1, lookahead_years=1, smr_allowed=False)
    tables = tiny_tables()
    del tables["dir"]
    result = runner.run_case(cfg, tables, run_id="memory", out_dir=tmp_path / "unused",
                             policy_id="P1_no_support", write=False)
    assert result["headline"]["gwe_ordered"] == 0
    assert not (tmp_path / "unused").exists()
