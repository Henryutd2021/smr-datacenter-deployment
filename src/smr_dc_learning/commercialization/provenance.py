"""Content identity and environment capture for reproducible runs and safe batch recovery."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import yaml

RUNTIME_TABLES = ("anchor_demand.parquet", "outside_price_paths.parquet", "smr_candidate_sites.parquet", "delivery_edges.parquet")
WORKBOOKS = ("data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx",
             "data/inputs/components/INL-RPT-24-77048-R1.xlsx")


def write_json_atomic(path: Path, value: dict) -> None:
    """An interrupted metadata write must leave the previous complete record recoverable."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str))
    temporary.replace(path)


def file_hash(path: Path) -> str | None:
    """Missing inputs remain visible in the identity; the runtime loader raises before a real solve."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages=dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                                     if d.metadata["Name"])))


def ambient_solver_config() -> dict:
    """Gurobi reads gurobi.env from the process working directory; capture its identity, never its contents."""
    path = (Path.cwd() / "gurobi.env").resolve()
    return dict(path=str(path), sha256=file_hash(path))


def validate_snapshot(root: Path, cfg: dict) -> None:
    """A rebuilt provenance manifest must not silently redefine the approved paper input at the same path."""
    manifest = cfg["inputs"].get("frozen_manifest")
    if manifest is None:
        return
    record = yaml.safe_load((root / manifest).read_text())
    if (root / record["processed_dir"]).resolve() != (root / cfg["inputs"]["processed_dir"]).resolve():
        raise ValueError("frozen_manifest does not describe inputs.processed_dir; use a separate manifest for a variant")
    for name, expected in record["sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"frozen input snapshot mismatch: {name}; restore the approved file or use a separately named input build")


def execution_identity(root: Path, configs: list[dict]) -> dict:
    """Hash actual source, resolved configurations, runtime inputs and dependency versions, including untracked code.

    Output files, tests and prose do not alter this identity. Config and script changes conservatively invalidate it.
    No reliance on a commit hash alone: a checkout can have local modifications, or no Git metadata at all.
    """
    root = Path(root)
    paths = {root / "pyproject.toml", root / "requirements-lock.txt"}
    for folder in ("src", "config", "scripts", "siting/config"):
        paths.update(p for p in (root / folder).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".toml"))
    for cfg in configs:
        paths.update(root / cfg["inputs"]["processed_dir"] / name for name in RUNTIME_TABLES)
        paths.update(root / cfg["inputs"][key] for key in ("integrated_base", "integrated_config", "policy_cases"))
    paths.update(root / name for name in WORKBOOKS)
    files = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): file_hash(p) for p in sorted(paths)}
    content = dict(version=1, configs=configs, files=files, environment=environment(),
                   ambient_solver_config=ambient_solver_config())
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()
    return dict(sha256=digest, **content)
