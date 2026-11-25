"""Per-run exact matrix-window solution reuse with bounded temporary storage.

Only certified optimal complete vectors are retained. The digest includes the
ordered numerical model and all effective solve settings; no input/state
heuristic can authorize reuse. Model objects are never retained in this cache.
"""
from collections import OrderedDict
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np


class WindowSolutionCache:
    def __init__(self, *, max_bytes=4 * 1024**3):
        try:
            self._directory = TemporaryDirectory(prefix="smr-window-solutions-", ignore_cleanup_errors=True)
        except OSError:
            self._directory = None
        self._entries = OrderedDict()
        self._bytes = 0
        self.max_bytes = int(max_bytes)

    @staticmethod
    def _array(digest, name, values):
        array = np.asarray(values)
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode())
        digest.update(memoryview(array).cast("B"))

    def key(self, backend, settings):
        digest = hashlib.sha256()
        # Exact ordered triples imply identical CSR conversion, including its
        # duplicate-coefficient summation order. Hash the existing buffers to
        # avoid allocating a second national CSR just to recognize a window.
        self._array(digest, "shape", (backend.nconstraints(), backend.nvariables()))
        self._array(digest, "rows", backend._row)
        self._array(digest, "columns", backend._col)
        self._array(digest, "coefficients", backend._coef)
        self._array(digest, "lower", backend._lb)
        self._array(digest, "upper", backend._ub)
        self._array(digest, "types", backend._vtype)
        self._array(digest, "row_senses", backend._sense)
        self._array(digest, "rhs", backend._rhs)
        # Raw bounds plus fixed values identify the exact bounds handed to
        # Gurobi, including binary upper bounds and fixed integer columns.
        fixed = sorted(backend._fixed.items())
        self._array(digest, "fixed_columns", np.array([c for c, _ in fixed], dtype=np.int64))
        self._array(digest, "fixed_values", np.array([v for _, v in fixed], dtype=np.float64))
        columns, coefficients, constant, sense = backend._objective or ([], [], 0., "min")
        self._array(digest, "objective_columns", columns)
        self._array(digest, "objective_coefficients", coefficients)
        self._array(digest, "objective_constant", np.array([constant], dtype=np.float64))
        digest.update(json.dumps([sense, settings], sort_keys=True, separators=(",", ":")).encode())
        return digest.hexdigest()

    @staticmethod
    def _optimal(result):
        return (result.status == "optimal" and result.n_solutions > 0
                and result.objective is not None and np.isfinite(result.objective)
                and (result.mip_gap is None or result.mip_gap == 0.))

    def _remove(self, key):
        path, _, size, _ = self._entries.pop(key)
        self._bytes -= size
        self._unlink(path)

    @staticmethod
    def _unlink(path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # A broken optional cache must not invalidate a successful solve.
            # TemporaryDirectory remains responsible for final cleanup.
            pass

    def store(self, key, backend, result):
        if self._directory is None or not self._optimal(result):
            return
        vector = backend._solution()
        checksum = hashlib.sha256(memoryview(vector).cast("B")).hexdigest()
        path = Path(self._directory.name) / f"{key}.npy"
        if key in self._entries:
            self._remove(key)
        try:
            np.save(path, vector, allow_pickle=False)
            size = path.stat().st_size
        except OSError:
            self._unlink(path)
            return
        if size > self.max_bytes:
            self._unlink(path)
            return
        while self._entries and self._bytes + size > self.max_bytes:
            self._remove(next(iter(self._entries)))
        self._entries[key] = (path, replace(result, values=dict(result.values)), size, checksum)
        self._bytes += size

    def load(self, key, backend):
        entry = self._entries.get(key)
        if entry is None:
            return None
        path, result, _, checksum = entry
        if not self._optimal(result):
            self._remove(key)
            return None
        try:
            vector = np.load(path, allow_pickle=False, mmap_mode="r")
            if (vector.dtype != np.float64 or vector.shape != (backend.nvariables(),)
                    or hashlib.sha256(memoryview(vector).cast("B")).hexdigest() != checksum):
                self._remove(key)
                return None
            backend.load_solution(vector)
        except (OSError, ValueError, TypeError):
            self._remove(key)
            return None
        self._entries.move_to_end(key)
        return replace(result, values=dict(result.values))

    @staticmethod
    def _checkpoint_vector(path, checksum):
        if (len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum)
                or path.is_symlink()):
            raise ValueError("invalid checkpoint vector identity")
        try:
            vector = np.load(path, allow_pickle=False, mmap_mode="r")
            if (vector.dtype != np.float64 or vector.ndim != 1 or not np.isfinite(vector).all()
                    or hashlib.sha256(memoryview(vector).cast("B")).hexdigest() != checksum):
                raise ValueError("checkpoint vector checksum or type differs")
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f"invalid checkpoint vector: {path.name}") from exc

    def checkpoint_state(self, directory):
        """Publish immutable vectors first; caller atomically commits their manifest.

        Retain insertion/LRU order and the disk budget, so a restart does not
        choose another optimum or alter which subsequent windows hit the cache.
        """
        from .run_cache import _record_encode
        from .suite_state import _require_real_directory

        directory = _require_real_directory(Path(directory), create=True)
        entries = []
        for key, (path, result, size, checksum) in self._entries.items():
            self._checkpoint_vector(path, checksum)
            target = directory / f"{checksum}.npy"
            if target.exists():
                self._checkpoint_vector(target, checksum)
            else:
                temporary = None
                try:
                    with NamedTemporaryFile(dir=directory, prefix=".vector-", delete=False) as stream:
                        temporary = Path(stream.name)
                        with path.open("rb") as source:
                            shutil.copyfileobj(source, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                    temporary = None
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            entries.append(dict(key=key, checksum=checksum, size=size, result=_record_encode(asdict(result))))
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return dict(max_bytes=self.max_bytes, available=self._directory is not None, entries=entries)

    @classmethod
    def from_checkpoint(cls, directory, state):
        from .run_cache import _record_decode
        from .solver import SolveResult
        from .suite_state import _require_real_directory

        directory = _require_real_directory(Path(directory))
        if (not isinstance(state, dict) or set(state) != {"max_bytes", "available", "entries"}
                or type(state["max_bytes"]) is not int or state["max_bytes"] < 0
                or type(state["available"]) is not bool or not isinstance(state["entries"], list)
                or (not state["available"] and state["entries"])):
            raise ValueError("invalid checkpoint cache schema")
        cache = cls(max_bytes=state["max_bytes"])
        if state["available"] and cache._directory is None:
            raise ValueError("checkpoint cache needs writable temporary storage")
        if not state["available"]:
            if cache._directory is not None:
                cache._directory.cleanup()
            cache._directory = None
        for entry in state["entries"]:
            if set(entry) != {"key", "checksum", "size", "result"}:
                raise ValueError("invalid checkpoint cache entry")
            key, checksum = entry["key"], entry["checksum"]
            if (not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key)
                    or key in cache._entries):
                raise ValueError("invalid or duplicate checkpoint cache key")
            path = directory / f"{checksum}.npy"
            cls._checkpoint_vector(path, checksum)
            result = SolveResult(**_record_decode(entry["result"]))
            size = path.stat().st_size
            if size != entry["size"] or not cls._optimal(result):
                raise ValueError("checkpoint cache has invalid size or uncertified solution")
            cache._bytes += size
            if cache._bytes > cache.max_bytes:
                raise ValueError("checkpoint cache exceeds its recorded disk budget")
            target = Path(cache._directory.name) / f"{key}.npy"
            shutil.copyfile(path, target)
            cache._entries[key] = (target, result, size, checksum)
        return cache
