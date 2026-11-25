"""Write planner ledgers, headline and captured file provenance.

Hashes identify source/config/workbooks but do not archive their contents. Atomic
replacement protects each output file; publication of a whole run is handled by
the suite's completion protocol, not by this writer alone.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import yaml

from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import schema
from smr_dc_learning.integrated import solver as sv
from smr_dc_learning.integrated.coordination import ModelData, RunRecords


def source_hashes(root: Path) -> dict[str, str | None]:
    files = sorted((root / "src/smr_dc_learning").rglob("*.py")) + sorted((root / "config/integrated").glob("*.yaml"))
    files += [root / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx",
              root / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"]
    files += [root / "data/inputs/datacenter_forecasts" / name for name in ("manifest.json", "catalog.yaml", "price_index.csv")]
    return {str(f.relative_to(root)): schema.sha256_of(f) for f in files}


def input_files_for_run(directory: Path) -> dict[str, Path]:
    names = ("anchor_demand", "smr_candidate_sites", "delivery_edges", "anchor_demand_pipeline_records",
             "demand_clusters", "supply_cohorts", "outside_price_paths", "demand_macro_path", "demand_inventory_members",
             "full_demand_ledger", "full_supply_cohorts", "full_outside_price_paths", "demand_group_mapping",
             "demand_groups", "demand_group_members", "demand_subloads", "demand_group_years", "demand_group_reconciliation",
             "demand_smr_market_by_evidence")
    return {name: path for name in names if (path := Path(directory) / f"{name}.parquet").exists()}


def _git(root: Path, *args):
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # pragma: no cover
        return None


def capture_provenance(root: Path, inputs: dict[str, Path], *, phase: str) -> dict:
    """Freeze the file identity at a caller-defined loading/execution boundary."""
    return dict(inputs={k: dict(path=str(v), sha256=schema.sha256_of(v)) for k, v in inputs.items()},
                source_sha256=source_hashes(root), git_commit=_git(root, "rev-parse", "HEAD"),
                git_dirty=bool(_git(root, "status", "--porcelain")),
                provenance_capture_phase=phase,
                provenance_captured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def validate_provenance(root: Path, captured: dict) -> None:
    """Refuse to attribute a run to files replaced after their identity was frozen."""
    changed = [item["path"] for item in captured["inputs"].values()
               if schema.sha256_of(Path(item["path"])) != item["sha256"]]
    before, after = captured["source_sha256"], source_hashes(root)
    changed += [name for name in before.keys() | after.keys() if before.get(name) != after.get(name)]
    if changed:
        raise ValueError(f"run provenance changed after capture: {sorted(changed)}")


def atomic_write(path: Path, writer) -> None:
    """Replace one output only after a successful, flushed write; clean up failed writes."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_metadata(root: Path, inputs: dict[str, Path], *, provenance: dict | None = None, **extra) -> dict:
    captured = provenance if provenance is not None else capture_provenance(root, inputs, phase="output_time_only")
    try:
        import gurobipy
        gurobi = ".".join(str(v) for v in gurobipy.gurobi.version())
    except Exception:  # pragma: no cover
        gurobi = None
    return dict(**captured,
                python=platform.python_version(), gurobi=gurobi, solver_backend="gurobi", physical_cores=sv.physical_cores(),
                hostname=platform.node(), timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra)


def write_run(out_dir: Path, run_id: str, records: RunRecords, data: ModelData, *, root: Path, inputs: dict[str, Path],
              config: dict, wall_seconds: float, extra_meta: dict | None = None, provenance: dict | None = None) -> dict:
    if provenance is not None:
        validate_provenance(root, provenance)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledgers = lg.build_ledgers(records, data, run_id)
    for name in ("demand_reconciliation", "demand_project_audit", "demand_groups",
                 "demand_group_years", "demand_group_reconciliation", "identity_draws",
                 "smr_reach_waterfall", "candidate_edge_diagnostics", "demand_deferral_summary"):
        frame = getattr(data, name, None)
        if frame is not None:
            ledgers[name] = frame
    for name, df in ledgers.items():
        if name in schema.RESULT_LEDGERS:
            schema.RESULT_LEDGERS[name].validate(df)
        atomic_write(out_dir / f"{name}.csv", lambda stream: df.to_csv(stream, index=False))
    head = lg.headline(ledgers, data)
    atomic_write(out_dir / "summary.json", lambda stream: json.dump(head, stream, indent=2, default=str))
    atomic_write(out_dir / "config.yaml", lambda stream: yaml.safe_dump(config, stream, sort_keys=False, default_flow_style=False))
    p = data.params
    meta = run_metadata(root, inputs, provenance=provenance, run_id=run_id, planner=("central" if p.smr_allowed else "no_smr"), batch_years=p.batch_years, policy=p.policy.to_dict(), draw=p.draw, migration=p.migration,
                        capacity_unit="reactor_module", module_capacity_mwe={d: float(v.cap_mwe) for d, v in p.designs.items()},
                        legacy_count_columns="packs and *_packs are aliases for individual modules, not six-module packs",
                        model=p.cfg, n_clusters=len(data.clusters), n_sites=int(len(data.sites)), n_edges=int(len(data.edges)),
                        wall_seconds=round(wall_seconds, 1), learning=records.learning[-len(p.designs):] if records.learning else [],
                        proxy_fields=schema.PROXY_FIELDS, **(extra_meta or {}))
    if provenance is not None:
        validate_provenance(root, provenance)
        meta["provenance_unchanged"] = True
    atomic_write(out_dir / "run_meta.json", lambda stream: json.dump(meta, stream, indent=2, default=str))
    return dict(ledgers=ledgers, headline=head, meta=meta)
