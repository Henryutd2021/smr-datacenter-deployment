"""Exact numerical model identity is required before full-vector solution reuse."""
from pathlib import Path
import numpy as np
import pytest

from smr_dc_learning.integrated.model_backend import MatrixBackend
from smr_dc_learning.integrated.solver import SolveResult
from smr_dc_learning.integrated.window_solution_cache import WindowSolutionCache


def model(*, coefficient=1., rhs=1., cost=2., constant=3., ub=5., vtype="C", fixed=None):
    m = MatrixBackend("test")
    x = m.var("x", ["one"], ub=ub, vtype=vtype)
    if fixed is not None:
        x.fix("one", fixed)
    m.add(coefficient * x["one"] >= rhs)
    m.objective(cost * x["one"] + constant)
    return m


@pytest.mark.parametrize("change", [{"coefficient": 2}, {"rhs": 2}, {"cost": 3}, {"constant": 4},
                                    {"ub": 6}, {"vtype": "I"}, {"fixed": 1}])
def test_matrix_identity_includes_all_numeric_model_inputs(change):
    cache = WindowSolutionCache()
    assert cache.key(model(), {"threads": 1}) != cache.key(model(**change), {"threads": 1})
    assert cache.key(model(), {"threads": 1}) != cache.key(model(), {"threads": 2})


def test_optimal_full_vector_is_restored_only_for_identical_model():
    cache = WindowSolutionCache()
    original = model()
    original.load_solution([1.])
    key = cache.key(original, {})
    result = SolveResult("gurobi", "optimal", 5., 1, None)
    cache.store(key, original, result)
    restored = model()
    assert cache.load(cache.key(restored, {}), restored) == result
    np.testing.assert_array_equal(restored._solution(), [1.])
    changed = model(rhs=2)
    assert cache.load(cache.key(changed, {}), changed) is None


@pytest.mark.parametrize("status,gap", [("time_limit", None), ("optimal", .01), ("optimal", float("nan"))])
def test_nonoptimal_result_is_never_stored(status, gap):
    cache = WindowSolutionCache()
    m = model()
    m.load_solution([1.])
    key = cache.key(m, {})
    cache.store(key, m, SolveResult("gurobi", status, 5., 1, gap))
    assert cache.load(key, model()) is None


def test_temporary_vector_storage_has_a_fixed_disk_budget():
    cache = WindowSolutionCache(max_bytes=200)
    m = model()
    m.load_solution([1.])
    first, second = cache.key(m, {"threads": 1}), cache.key(m, {"threads": 2})
    result = SolveResult("gurobi", "optimal", 5., 1, None)
    cache.store(first, m, result)
    cache.store(second, m, result)
    assert cache.load(first, model()) is None
    assert cache.load(second, model()) == result


def test_optional_cache_write_failure_does_not_abort_successful_solve(monkeypatch):
    cache = WindowSolutionCache()
    m = model()
    m.load_solution([1.])
    key = cache.key(m, {})
    result = SolveResult("gurobi", "optimal", 5., 1, None)

    def partial_write(path, *args, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", partial_write)
    cache.store(key, m, result)
    assert cache.load(key, model()) is None
    assert not list(Path(cache._directory.name).iterdir())
    np.testing.assert_array_equal(m._solution(), [1.])
    assert result.status == "optimal" and result.objective == 5.


def test_digest_does_not_allocate_another_sparse_matrix(monkeypatch):
    cache = WindowSolutionCache()
    m = model()

    def unexpected_matrix():
        raise AssertionError("cache hashing should use the existing coefficient arrays")

    monkeypatch.setattr(m, "_matrix", unexpected_matrix)
    assert cache.key(m, {}) == cache.key(model(), {})


def test_optional_cache_stat_failure_removes_the_written_vector(monkeypatch):
    cache = WindowSolutionCache()
    m = model()
    m.load_solution([1.])
    key = cache.key(m, {})
    original = Path.stat

    def failed_stat(path, *args, **kwargs):
        if path.suffix == ".npy":
            raise OSError("filesystem unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failed_stat)
    cache.store(key, m, SolveResult("gurobi", "optimal", 5., 1, None))
    assert cache.load(key, model()) is None
    assert not list(Path(cache._directory.name).iterdir())


def test_optional_cache_without_writable_temporary_directory_is_disabled(monkeypatch):
    from smr_dc_learning.integrated import window_solution_cache

    def unavailable(*args, **kwargs):
        raise OSError("temporary disk unavailable")

    monkeypatch.setattr(window_solution_cache, "TemporaryDirectory", unavailable)
    cache = WindowSolutionCache()
    m = model()
    m.load_solution([1.])
    key = cache.key(m, {})
    cache.store(key, m, SolveResult("gurobi", "optimal", 5., 1, None))
    assert cache.load(key, model()) is None
