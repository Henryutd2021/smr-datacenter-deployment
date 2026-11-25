"""Safe, content-addressed records shared by suite runs with identical no-SMR inputs.

The key uses the resolved model and materialized input tables. Only resource scheduling
settings and SMR-only policy instruments are omitted. A source-tree digest invalidates
entries after model-code edits, including edits made within a long-running process.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import sys
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smr_dc_learning.integrated.suite_state import atomic_json

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_FORMAT = 1
_FLOAT_TAG = "__smr_run_cache_float__"
_RUNTIME_MODEL_KEYS = frozenset({"parallel_counterfactual", "run_cache_dir"})
_RUNTIME_SOLVER_KEYS = frozenset({
    "threads", "run_memory_gb", "memory_fraction", "memory_reserve_gb", "memory_limit_gb",
    "license_min_days_remaining",
})


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _normalise(value: Any) -> Any:
    """Canonical, type-preserving representation for hashing effective inputs."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return _normalise(value.item())
    if isinstance(value, pd.DataFrame):
        # Stream rows into the digest: a national edge table has millions of
        # cells, and suite workers must not materialize another full copy.
        digest = hashlib.sha256()
        for item in (value.columns.tolist(), [str(v) for v in value.dtypes],
                     value.index.tolist()):
            digest.update(_json_bytes(_normalise(item)))
            digest.update(b"\0")
        for row in value.itertuples(index=False, name=None):
            digest.update(_json_bytes(_normalise(row)))
            digest.update(b"\0")
        return {"frame_sha256": digest.hexdigest(), "rows": len(value)}
    if isinstance(value, pd.Series):
        return {"series": {"name": _normalise(value.name), "dtype": str(value.dtype),
                           "index": _normalise(value.index.tolist()),
                           "values": _normalise(value.tolist())}}
    if isinstance(value, np.ndarray):
        return {"array": {"dtype": str(value.dtype), "shape": list(value.shape),
                          "values": _normalise(value.tolist())}}
    if is_dataclass(value) and not isinstance(value, type):
        return _normalise(asdict(value))
    if isinstance(value, dict):
        pairs = [(_normalise(k), _normalise(v)) for k, v in value.items()]
        pairs.sort(key=lambda pair: _json_bytes(pair[0]))
        return {"map": pairs}
    if isinstance(value, (list, tuple, range)):
        return [_normalise(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"set": sorted((_normalise(v) for v in value), key=_json_bytes)}
    if isinstance(value, float):
        return {"float": value.hex() if math.isfinite(value) else str(value)}
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (Path, date, datetime)):
        return str(value)
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    raise TypeError(f"unsupported cache-key value: {type(value).__name__}")


def _source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        digest.update(path.relative_to(PACKAGE_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _versions() -> dict[str, str | None]:
    versions = {"python": sys.version}
    for name in ("numpy", "pandas", "scipy", "pyomo", "gurobipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _record_encode(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return _record_encode(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {_FLOAT_TAG: str(value)}
    if isinstance(value, dict):
        if set(value) == {_FLOAT_TAG}:
            raise ValueError(f"record contains reserved key {_FLOAT_TAG}")
        return {str(k): _record_encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_record_encode(v) for v in value]
    if isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"unsupported cache-record value: {type(value).__name__}")


def _record_decode(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {_FLOAT_TAG}:
            tag = value[_FLOAT_TAG]
            if tag not in ("nan", "inf", "-inf"):
                raise ValueError("invalid cached float")
            return float(tag)
        return {k: _record_decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_record_decode(v) for v in value]
    return value


class RunCache:
    """Atomically persist list-of-dict records under a suite's ignored ``.run_cache`` directory.

    ``key`` takes built ``ModelData``; call it before any mutable run state is advanced.
    ``kind`` and optional year/scope separate the counterfactual trajectory from
    individual separable-block solutions. A missing or damaged entry returns ``None``.
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def fingerprint(self, data: Any, *, build_id: str | None = None) -> str:
        """Hash static model inputs once before deriving many yearly block keys."""
        p = data.params
        cfg = {k: v for k, v in p.cfg.items() if k not in _RUNTIME_MODEL_KEYS}
        if "solver" in cfg:
            cfg["solver"] = {k: v for k, v in cfg["solver"].items() if k not in _RUNTIME_SOLVER_KEYS}
        inputs = {
            "format": _FORMAT, "build_id": build_id,
            "model": cfg,
            "policy_market": {
                "carbon_price_usd_per_t": p.policy.carbon_price_usd_per_t,
                "clean_firm_premium_usd_per_mwh": p.policy.clean_firm_premium_usd_per_mwh,
            },
            "draw": p.draw, "price_index": p.price_index, "migration": p.migration,
            "horizon": list(p.horizon), "designs": p.designs,
            "panel": data.panel,
            "supply_cohorts": data.supply_cohorts,
            "outside_price_paths": data.outside_price_paths,
            "sites": getattr(data, "sites", None), "edges": getattr(data, "edges", None),
            "demand_arrays": {name: getattr(data, name) for name in
                              ("D", "D_new", "D_new_smr", "D_exist", "Dflex")},
            "source_sha256": _source_digest(), "versions": _versions(),
        }
        return hashlib.sha256(_json_bytes(_normalise(inputs))).hexdigest()

    @staticmethod
    def entry_key(fingerprint: str, *, kind: str = "buyer_counterfactual",
                  year: int | None = None, scope: str | None = None) -> str:
        """Derive a record key from a previously computed static fingerprint."""
        if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
            raise ValueError("fingerprint must be a lowercase SHA-256 hex digest")
        if not kind or not isinstance(kind, str):
            raise ValueError("kind must be a nonempty string")
        return hashlib.sha256(_json_bytes(_normalise({
            "fingerprint": fingerprint, "kind": kind, "year": year, "scope": scope,
        }))).hexdigest()

    def key(self, data: Any, *, kind: str = "buyer_counterfactual", year: int | None = None,
            scope: str | None = None, build_id: str | None = None) -> str:
        return self.entry_key(self.fingerprint(data, build_id=build_id),
                              kind=kind, year=year, scope=scope)

    def path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a lowercase SHA-256 hex digest")
        return self.root / f"{key}.json"

    def get(self, key: str) -> list[dict] | None:
        path = self.path(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(payload, dict) or payload.get("format") != _FORMAT
                    or payload.get("key") != key or not isinstance(payload.get("rows"), list)):
                return None
            rows = payload["rows"]
            if not all(isinstance(row, dict) for row in rows):
                return None
            checksum = hashlib.sha256(_json_bytes(rows)).hexdigest()
            if payload.get("rows_sha256") != checksum:
                return None
            return _record_decode(rows)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            return None

    def put(self, key: str, rows: list[dict]) -> None:
        path = self.path(key)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise TypeError("cache rows must be a list of dicts")
        encoded = _record_encode(rows)
        payload = {"format": _FORMAT, "key": key, "rows": encoded,
                   "rows_sha256": hashlib.sha256(_json_bytes(encoded)).hexdigest()}
        atomic_json(path, payload)
