"""Reject stale cached inputs before assembling a scientific run."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import schema


def _stage(tmp_path, *, dependencies=None, project_root=None):
    for name in ("raw.csv", "builder.py", "runtime.py", "table.parquet"):
        (tmp_path / name).write_text(name)
    meta = schema.BuildMeta(
        "example", inputs={"raw": str(tmp_path / "raw.csv"), "optional": str(tmp_path / "optional.csv")},
        source_files=[str(tmp_path / "builder.py")], runtime_source_files=[str(tmp_path / "runtime.py")],
        outputs={"table": str(tmp_path / "table.parquet")}, dependencies=dependencies or {},
        config_contract={"radius_km": 50}, rebuild_command="python build_example.py",
    )
    path = tmp_path / "build_meta.json"
    meta.write(path, project_root or tmp_path)
    return path


@pytest.mark.parametrize("name", ["raw.csv", "builder.py", "table.parquet", "optional.csv"])
def test_changed_materialized_dependency_requires_rebuild(tmp_path, name):
    path = _stage(tmp_path)
    schema.validate_build_meta(path, tmp_path, config_contract={"radius_km": 50})
    (tmp_path / name).write_text("changed")
    with pytest.raises(ValueError, match="build_example.py") as exc:
        schema.validate_build_meta(path, tmp_path, config_contract={"radius_km": 50})
    assert name in str(exc.value)


def test_projection_runtime_source_is_audited_without_invalidating_inventory(tmp_path):
    path = _stage(tmp_path)
    recorded = json.loads(path.read_text())["runtime_source_sha256"]["runtime.py"]
    (tmp_path / "runtime.py").write_text("new projection")
    assert recorded != schema.sha256_of(tmp_path / "runtime.py")
    schema.validate_build_meta(path, tmp_path, config_contract={"radius_km": 50})


def test_materialized_config_change_requires_rebuild(tmp_path):
    path = _stage(tmp_path)
    with pytest.raises(ValueError, match="config_contract"):
        schema.validate_build_meta(path, tmp_path, config_contract={"radius_km": 100})


def test_upstream_source_drift_rejects_unchanged_downstream_file(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    upstream_meta = _stage(upstream, project_root=tmp_path)
    path = _stage(tmp_path, dependencies={"upstream": str(upstream_meta)})
    schema.validate_build_meta(path, tmp_path)
    (upstream / "builder.py").write_text("changed upstream builder")
    with pytest.raises(ValueError, match="builder.py"):
        schema.validate_build_meta(path, tmp_path)


def test_missing_or_old_metadata_fails_closed(tmp_path):
    path = tmp_path / "build_meta.json"
    with pytest.raises(ValueError, match="rebuild"):
        schema.validate_build_meta(path, tmp_path)
    path.write_text(json.dumps({"inputs": {}, "source_sha256": {}}))
    with pytest.raises(ValueError, match="rebuild"):
        schema.validate_build_meta(path, tmp_path)


def test_missing_built_output_fails_closed(tmp_path):
    path = _stage(tmp_path)
    (tmp_path / "table.parquet").unlink()
    with pytest.raises(ValueError, match="table.parquet"):
        schema.validate_build_meta(path, tmp_path)


def test_new_file_in_dynamic_geographic_input_set_requires_rebuild(tmp_path):
    path = _stage(tmp_path)
    meta = schema.BuildMeta("geography", source_files=["builder.py"], outputs={"table": "table.parquet"},
                            input_globs={"polygon_parts": "polygons/*"})
    meta.write(path, tmp_path)
    schema.validate_build_meta(path, tmp_path)
    (tmp_path / "polygons").mkdir()
    (tmp_path / "polygons" / "region.shp").write_text("new polygon layer")
    with pytest.raises(ValueError, match="polygon_parts"):
        schema.validate_build_meta(path, tmp_path)


def test_input_contract_excludes_runtime_overrides_but_includes_materialized_choices():
    from smr_dc_learning.integrated.input_provenance import stage_contract
    cfg = {
        "inputs": {"national_dir": "national", "price_contract": "prices"},
        "demand": {"inventory": {"radius_km": 50}, "future_allocation": {"method": "regional_fibre"},
                   "clean_firm_willingness": {"known_operator_bonus": 0.1},
                   "macro": {"scenario": "reference"}, "projection": {"ramp_years": 3}, "years": [2026, 2070]},
        "edges": {"fibre_access_score": {"net_count_scale": 100}},
        "model": {"start_year": 2030},
    }
    built = stage_contract("demand", cfg)
    runtime = deepcopy(cfg)
    runtime["demand"].update(macro={"scenario": "high"}, projection={"ramp_years": 5}, years=[2026, 2080])
    runtime["model"]["start_year"] = 2040
    assert stage_contract("demand", runtime) == built
    runtime["demand"]["future_allocation"]["method"] = "existing_share"
    assert stage_contract("demand", runtime) != built
    runtime = deepcopy(cfg)
    runtime["edges"]["fibre_access_score"]["net_count_scale"] = 200
    assert stage_contract("demand", runtime) != built


def test_runner_rejects_stale_package_before_parquet_reads(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import runner
    monkeypatch.setattr(runner.pd, "read_parquet", lambda *a, **k: pytest.fail("read table before provenance validation"))
    with pytest.raises(ValueError, match="rebuild"):
        runner.load_tables({"output": {"processed_dir": str(tmp_path)}}, tmp_path)


def test_priors_only_build_does_not_consume_unrelated_demand_cache(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/build_integrated_inputs.py", "--only", "priors", "--out-dir", str(tmp_path)],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    schema.validate_build_meta(tmp_path / "build_meta_uncertainty_priors.json", root)
    assert not (tmp_path / "anchor_demand.parquet").exists()


def test_runner_loads_verified_package_and_accepts_runtime_scenario_override(tmp_path):
    from smr_dc_learning.integrated import runner
    from smr_dc_learning.integrated.input_provenance import STAGE_METADATA, stage_contract

    (tmp_path / "builder.py").write_text("# controlled scientific fixture")
    cfg = {"output": {"processed_dir": str(tmp_path)}, "inputs": {},
           "demand": {"inventory": {"radius_km": 50}, "macro": {"scenario": "reference"}}}
    stage_outputs = {
        "demand": ("anchor_demand", "anchor_demand_pipeline_records", "demand_clusters", "supply_cohorts", "outside_price_paths"),
        "sites": ("smr_candidate_sites",), "edges": ("delivery_edges",),
    }
    for stage, names in stage_outputs.items():
        outputs = {}
        for name in names:
            file = tmp_path / f"{name}.parquet"
            pd.DataFrame({"cluster_id": ["fixture-node"]}).to_parquet(file)
            outputs[name] = str(file)
        dependencies = {"demand": str(tmp_path / STAGE_METADATA["demand"])} if stage != "demand" else {}
        schema.BuildMeta(stage, source_files=[str(tmp_path / "builder.py")], outputs=outputs, dependencies=dependencies,
                         config_contract=stage_contract(stage, cfg)).write(tmp_path / STAGE_METADATA[stage], runner.ROOT)

    cfg["demand"]["macro"]["scenario"] = "high"
    tables = runner.load_tables(cfg, tmp_path)
    assert tables["demand"].cluster_id.tolist() == ["fixture-node"]
    assert tables["edges"].cluster_id.tolist() == ["fixture-node"]
    cfg["demand"]["inventory"]["radius_km"] = 100
    with pytest.raises(ValueError, match="config_contract"):
        runner.load_tables(cfg, tmp_path)


@pytest.mark.parametrize("changed", ["builder.py", "raw.csv", "table.parquet", "optional.csv"])
def test_copied_package_checks_current_checkout_not_original(tmp_path, changed):
    original, copied = tmp_path / "original", tmp_path / "copied"
    original.mkdir()
    _stage(original)
    shutil.copytree(original, copied)
    schema.validate_build_meta(copied / "build_meta.json", copied)
    (copied / changed).write_text("changed in current checkout")
    with pytest.raises(ValueError, match=changed):
        schema.validate_build_meta(copied / "build_meta.json", copied)
    # The original checkout remains valid; its files cannot mask the drift.
    schema.validate_build_meta(original / "build_meta.json", original)


def test_copied_package_checks_current_dynamic_input_set(tmp_path):
    original, copied = tmp_path / "original", tmp_path / "copied"
    original.mkdir()
    path = _stage(original)
    schema.BuildMeta("geography", source_files=[str(original / "builder.py")],
                     outputs={"table": str(original / "table.parquet")},
                     input_globs={"polygon_parts": str(original / "polygons/*")}).write(path, original)
    shutil.copytree(original, copied)
    schema.validate_build_meta(copied / "build_meta.json", copied)
    (copied / "polygons").mkdir()
    (copied / "polygons" / "region.shp").write_text("new polygon")
    with pytest.raises(ValueError, match="polygon_parts"):
        schema.validate_build_meta(copied / "build_meta.json", copied)


def test_alternate_processed_directory_cannot_validate_old_directory_outputs(tmp_path):
    original, copied = tmp_path / "processed-original", tmp_path / "processed-copied"
    original.mkdir()
    (tmp_path / "builder.py").write_text("# shared project builder")
    (original / "table.parquet").write_text("original table")
    schema.BuildMeta("example", source_files=["builder.py"],
                     outputs={"table": str(original / "table.parquet")}).write(original / "build_meta.json", tmp_path)
    shutil.copytree(original, copied)
    (copied / "table.parquet").write_text("tampered relocated table")
    with pytest.raises(ValueError, match="output"):
        schema.validate_build_meta(copied / "build_meta.json", tmp_path)


def test_custom_priors_config_is_identical_in_build_and_runtime(tmp_path):
    from smr_dc_learning.integrated import priors
    from smr_dc_learning.integrated.input_provenance import validate_integrated_inputs
    from smr_dc_learning.integrated.monte_carlo import runtime_priors

    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "config/integrated/priors.yaml").read_text())
    custom = tmp_path / "custom-priors.yaml"
    for row in raw["priors"]:
        if row["parameter_id"] == "wacc":
            row.update(distribution="constant", value=0.11, bounds=[0.0, 0.2])
    custom.write_text(yaml.safe_dump(raw))
    cfg = {"inputs": {}, "uncertainty": {"priors_config": str(custom)}}
    out = tmp_path / "built"
    built = priors.build_uncertainty_priors(root, cfg, out_dir=out)["priors"]
    runtime, _ = runtime_priors(cfg, {}, out / "uncertainty_priors.csv", root=root)
    assert built.priors.set_index("parameter_id").loc["wacc", "p50"] == pytest.approx(0.11)
    assert runtime.priors.set_index("parameter_id").loc["wacc", "p50"] == pytest.approx(0.11)
    validate_integrated_inputs(root, cfg, out, stages=("priors",))
    with pytest.raises(ValueError, match="config_contract"):
        validate_integrated_inputs(root, {"inputs": {}, "uncertainty": {}}, out, stages=("priors",))
