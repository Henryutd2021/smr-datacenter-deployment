"""Explicit annual recovery, with complete research state and immutable cache blobs.

An annual manifest is published only after the executed year and reporting
counterfactual have completed. This is not an in-progress MILP checkpoint.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from datetime import datetime, timezone
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import re

from . import run_cache
from .suite_state import atomic_json, suite_lock, stable_hash

FORMAT = 1
_COUNTERS = ("separable_solve_count", "separable_cache_hits", "same_window_cache_hits")
_FLAGS = ("counterfactual_in_worker", "counterfactual_cache_hit", "_separable_prepared")
_MEMOS = {"supply", "_service", "_clean_service", "_smr_service", "_buyer_cap",
          "_convertible", "_outside_at", "_receiving"}


def _source_identity():
    script = run_cache.PACKAGE_ROOT.parent.parent / "scripts/run_integrated_model.py"
    return dict(package=run_cache._source_digest(),
                entrypoint=hashlib.sha256(script.read_bytes()).hexdigest() if script.is_file() else None)


def _encode(value):
    # Canonical JSON sorts object keys. Record insertion order determines CSV
    # column order, so mappings must be represented by ordered pairs instead.
    if isinstance(value, dict):
        return {"mapping": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    return run_cache._record_encode(value)


def _decode(value):
    if isinstance(value, dict) and set(value) == {"mapping"}:
        result = {}
        for key, item in value["mapping"]:
            key = _decode(key)
            if key in result:
                raise ValueError("checkpoint contains duplicate mapping keys")
            result[key] = _decode(item)
        return result
    if isinstance(value, dict) and set(value) == {"tuple"}:
        return tuple(_decode(v) for v in value["tuple"])
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return run_cache._record_decode(value)


def fingerprint(coordinator, context=None):
    """Hash loaded scientific identity, including SMR policy and initial learning.

    The no-SMR run-cache key deliberately omits SMR support and solver threads;
    it cannot be used here. Capture timestamps and Git dirty state are evidence
    annotations, not scientific identity shared by successive processes.
    """
    context = dict(context or {})
    if "provenance" in context:
        provenance = context["provenance"]
        context["provenance"] = {k: provenance.get(k) for k in ("inputs", "source_sha256")}
    data = {k: v for k, v in vars(coordinator.data).items() if k not in _MEMOS}
    payload = dict(format=FORMAT, data=data, learning=coordinator.learning,
                   smr_allowed=coordinator.smr_allowed, context=context,
                   source=_source_identity(), versions=run_cache._versions())
    return hashlib.sha256(run_cache._json_bytes(run_cache._normalise(payload))).hexdigest()


def _records_state(records):
    return {f.name: [vars(row) for row in getattr(records, f.name)]
            if f.name in ("commitments", "contracts") else getattr(records, f.name)
            for f in fields(records)}


def _restore_records(payload):
    from .coordination import Commitment, Contract, RunRecords

    if not isinstance(payload, dict) or set(payload) != {f.name for f in fields(RunRecords)}:
        raise ValueError("checkpoint has missing or unknown record ledgers")
    if any(not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
           for rows in payload.values()):
        raise ValueError("checkpoint ledger rows must be mappings")
    rows = dict(payload)
    for name, cls in (("commitments", Commitment), ("contracts", Contract)):
        if any(set(row) != {f.name for f in fields(cls)} for row in rows[name]):
            raise ValueError(f"checkpoint has invalid {name} schema")
        rows[name] = [cls(**row) for row in rows[name]]
    return RunRecords(**rows)


def _integer(value):
    return type(value) is int and value >= 0


def _state(co):
    return dict(records=_records_state(co.records), learning=co.learning.checkpoint_state(),
                budget_used=co.budget_used, n_contracts=co._n_contracts,
                site_design=co.site_design,
                partition=asdict(co.partition) if co.partition is not None else None,
                separable=[dict(group=list(group), records=_records_state(records))
                           for group, records in co._separable_runs.items()],
                counters={name: getattr(co, name) for name in _COUNTERS},
                flags={name: getattr(co, name) for name in _FLAGS})


def _restore(co, payload, next_index, initial_learning):
    """Validate before assigning; recreate all record/index object relationships."""
    from .learning_state import LearningState

    required = {"records", "learning", "budget_used", "n_contracts", "site_design",
                "partition", "separable", "counters", "flags"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("checkpoint state schema differs")
    records = _restore_records(payload["records"])
    years = co.years[:next_index]
    if not years or records.fuel:
        raise ValueError("checkpoint is not a committed annual boundary")
    if {row.get("year") for row in records.solves} != set(years):
        raise ValueError("checkpoint solve years are not the completed prefix")
    pairs = [(year, design) for year in years for design in co.designs]
    for name in ("annual", "learning"):
        actual = [(row.get("year"), row.get("design")) for row in getattr(records, name)]
        if actual != (pairs if co.smr_allowed else []):
            raise ValueError(f"checkpoint {name} years are incomplete or repeated")
    if any(c.order_year not in years for c in [*records.commitments, *records.contracts]):
        raise ValueError("checkpoint contains unexecuted orders")
    ids = [c.contract_id for c in records.contracts]
    if (not _integer(payload["n_contracts"]) or payload["n_contracts"] != len(ids)
            or ids != [f"K{i:05d}" for i in range(1, len(ids) + 1)]):
        raise ValueError("checkpoint contract sequence is inconsistent")
    if any(c.contract_id and c.contract_id not in ids for c in records.commitments):
        raise ValueError("checkpoint commitment refers to an absent contract")
    budget = payload["budget_used"]
    if (not isinstance(budget, (int, float)) or not math.isfinite(budget)
            or budget != sum(row["budget_commitment_pv_usd"] for row in records.project_finance)):
        raise ValueError("checkpoint public budget differs from frozen finance")
    state = LearningState(co.learning.sets, clock=co.learning.clock)
    state.restore_checkpoint(payload["learning"])
    expected_ordered = dict(initial_learning["ordered"])
    expected_commissioned = dict(initial_learning["commissioned"])
    pending = Counter()
    for cod, design, count in initial_learning["pending_cod"]:
        if co.smr_allowed and cod <= years[-1]:
            expected_commissioned[design] += count
        else:
            pending[cod, design] += count
    for row in records.commitments:
        expected_ordered[row.design] += row.packs
        # advance_to runs before this year's orders, including zero-lead orders.
        if row.cod_year <= years[-1] and row.order_year < years[-1]:
            expected_commissioned[row.design] += row.packs
        else:
            pending[row.cod_year, row.design] += row.packs
    actual_pending = Counter()
    for cod, design, count in state.pending_cod:
        actual_pending[cod, design] += count
    if (state.ordered != expected_ordered or state.commissioned != expected_commissioned
            or actual_pending != pending):
        raise ValueError("checkpoint learning/COD state differs from executed commitments")
    committed, site_design, built = {}, {}, {}
    for row in records.commitments:
        committed.setdefault(row.site_id, []).append(row)
        if row.site_id in site_design and site_design[row.site_id] != row.design:
            raise ValueError("checkpoint has conflicting site designs")
        site_design[row.site_id] = row.design
    if site_design != payload["site_design"]:
        raise ValueError("checkpoint site index differs from commitments")
    for row in records.upgrades:
        if row["year_started"] not in years:
            raise ValueError("checkpoint contains an unexecuted upgrade")
        built.setdefault((row["asset"], row["key"]), []).append(row)
    if payload["partition"] != (asdict(co.partition) if co.partition is not None else None):
        raise ValueError("checkpoint independent partition differs")
    separable = {}
    for item in payload["separable"]:
        if set(item) != {"group", "records"} or not isinstance(item["group"], list):
            raise ValueError("checkpoint independent trajectory schema differs")
        group = tuple(item["group"])
        if group in separable:
            raise ValueError("checkpoint repeats an independent group")
        block = _restore_records(item["records"])
        co._validate_separable_records(block)
        for name, year_key in (("bridge_investments", "year_started"), ("bridge_exits", "year")):
            actual = [row for row in getattr(records, name) if row["cluster_id"] in group]
            expected = [row for row in getattr(block, name) if row[year_key] in years]
            if actual != expected:
                raise ValueError("checkpoint independent history differs from its trajectory")
        separable[group] = block
    expected_groups = [tuple(group) for group in co.partition.separable_groups] if co._split_windows else []
    if list(separable) != expected_groups:
        raise ValueError("checkpoint is missing an independent trajectory")
    if (set(payload["counters"]) != set(_COUNTERS)
            or not all(_integer(value) for value in payload["counters"].values())
            or set(payload["flags"]) != set(_FLAGS)
            or not all(type(value) is bool for value in payload["flags"].values())
            or payload["flags"]["_separable_prepared"] != bool(co._split_windows)):
        raise ValueError("checkpoint execution flags or counters are invalid")
    if co.smr_allowed and co.data.params.supply_paths_enabled:
        pairs = [(row.get("cluster_id"), row.get("year")) for row in records.buyer_counterfactual]
        expected = {(cluster, year) for cluster in co.data.clusters for year in co.years}
        if len(pairs) != len(expected) or set(pairs) != expected:
            raise ValueError("checkpoint has an incomplete reporting counterfactual")
    co.records, co.learning = records, state
    co.committed, co.site_design, co.built = committed, site_design, built
    co.contracts = {row.contract_id: row for row in records.contracts}
    co.budget_used, co._n_contracts = budget, payload["n_contracts"]
    co._separable_runs = separable
    for name, value in {**payload["counters"], **payload["flags"]}.items():
        setattr(co, name, value)


class AnnualCheckpoint:
    """One writer owns a dedicated directory for the duration of a run."""

    def __init__(self, directory, co, *, resume=False, context=None):
        self.directory = Path(directory)
        self.co = co
        self.resume = resume
        self.context = context
        self.next_index = 0
        self.identity = None
        self.path = self.directory / "checkpoint.json"
        self._lock = None

    def __enter__(self):
        self._lock = suite_lock(self.directory)
        self._lock.__enter__()
        try:
            # SIGKILL may bypass atomic_json's finally cleanup. Its unpublished
            # regular temporary files are not checkpoints and must not hide the
            # previous valid manifest. Never follow a similarly named symlink.
            abandoned = {path for path in self.directory.iterdir()
                         if re.fullmatch(r"\.checkpoint\.json\.[a-z0-9_]{8}\.tmp", path.name)
                         and not path.is_symlink() and path.is_file()}
            if {path.name for path in self.directory.iterdir() if path not in abandoned} - {".suite.lock", "checkpoint.json", "vectors"}:
                raise ValueError("checkpoint requires a dedicated directory without unrelated files")
            if any(getattr(self.co.records, f.name) for f in fields(self.co.records)):
                raise ValueError("checkpoint requires a freshly constructed Coordinator")
            if self.path.is_symlink():
                raise ValueError("checkpoint manifest must not be a symlink")
            if (self.directory / "vectors").is_symlink():
                raise ValueError("checkpoint vectors directory must not be a symlink")
            self.identity = fingerprint(self.co, self.context)
            self._source = _source_identity()
            self._initial_learning = self.co.learning.checkpoint_state()
            self.origin_provenance = (self.context or {}).get("provenance")
            if self.resume:
                self._load()
            elif self.path.exists():
                raise ValueError("checkpoint already exists; use resume or a new directory")
            self.co.checkpoint_info = dict(directory=str(self.directory.resolve()),
                                           resumed=self.resume, restored_years=self.next_index,
                                           fingerprint=self.identity, format=FORMAT,
                                           origin_provenance=self.origin_provenance,
                                           counterfactual_barrier="before_first_annual_save")
            return self
        except BaseException:
            self._lock.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)

    def _load(self):
        from .window_solution_cache import WindowSolutionCache

        try:
            envelope = json.loads(self.path.read_text())
            if (set(envelope) != {"payload", "sha256"}
                    or stable_hash(envelope["payload"]) != envelope["sha256"]):
                raise ValueError("checkpoint checksum differs")
            payload = envelope["payload"]
            if set(payload) != {"format", "fingerprint", "next_index", "state", "window_cache", "origin_provenance", "saved_at"} or payload["format"] != FORMAT:
                raise ValueError("checkpoint format differs")
            if payload["fingerprint"] != self.identity:
                raise ValueError("checkpoint fingerprint differs from loaded inputs/configuration/source")
            index = payload["next_index"]
            if not _integer(index) or not 1 <= index <= len(self.co.years):
                raise ValueError("checkpoint completed-year prefix is invalid")
            decoded = _decode(payload["state"])
            expected_cache = (self.co.data.params.cfg.get("same_window_cache", False)
                              and self.co.data.params.cfg.get("engine", "matrix") == "matrix")
            if expected_cache != (payload["window_cache"] is not None):
                raise ValueError("checkpoint is missing its exact window cache")
            cache = (WindowSolutionCache.from_checkpoint(self.directory / "vectors", payload["window_cache"])
                     if payload["window_cache"] is not None else None)
            _restore(self.co, decoded, index, self._initial_learning)
            self.co._window_solution_cache = cache
            self.origin_provenance = payload["origin_provenance"]
            self.next_index = index
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
            raise ValueError(f"cannot resume checkpoint: {exc}") from exc

    def save(self, co, next_index):
        if next_index != self.next_index + 1:
            raise ValueError("checkpoint years must be committed in order")
        if _source_identity() != self._source:
            raise ValueError("checkpoint source changed during execution")
        state = _state(co)
        _restore(copy(co), state, next_index, self._initial_learning)
        cache = (co._window_solution_cache.checkpoint_state(self.directory / "vectors")
                 if co._window_solution_cache is not None else None)
        payload = dict(format=FORMAT, fingerprint=self.identity, next_index=next_index,
                       state=_encode(state), window_cache=cache,
                       origin_provenance=self.origin_provenance,
                       saved_at=datetime.now(timezone.utc).isoformat())
        atomic_json(self.path, dict(payload=payload, sha256=stable_hash(payload)))
        self.next_index = next_index
        # Old manifest references remain valid until the atomic replace above.
        # Afterwards only the latest generation is retained; interrupted saves
        # may leave harmless blobs, removed by the next successful publication.
        retained = {entry["checksum"] for entry in cache["entries"]} if cache else set()
        for path in (self.directory / "vectors").glob("*.npy"):
            if (path.stem not in retained and len(path.stem) == 64
                    and all(c in "0123456789abcdef" for c in path.stem)):
                try:
                    path.unlink()
                except OSError:
                    pass  # Optional cleanup cannot invalidate the committed manifest.
