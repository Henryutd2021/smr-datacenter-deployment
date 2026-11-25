"""Persist the exact selected matrix vector, without a pickle or solver object."""
import numpy as np
import pytest

from smr_dc_learning.integrated.solver import SolveResult
from smr_dc_learning.integrated.window_solution_cache import WindowSolutionCache
from tests.test_window_solution_cache import model


def test_checkpoint_preserves_vectors_results_and_lru_eviction(tmp_path):
    cache = WindowSolutionCache(max_bytes=300)
    m = model()
    m.load_solution([1.])
    result = SolveResult("gurobi", "optimal", 5., 1, 0., {"extra": 2.})
    keys = [cache.key(m, {"threads": i}) for i in (1, 2, 3)]
    cache.store(keys[0], m, result)
    cache.store(keys[1], m, result)
    cache.load(keys[0], m)  # second entry is now oldest
    state = cache.checkpoint_state(tmp_path)
    restored = WindowSolutionCache.from_checkpoint(tmp_path, state)
    target = model()
    assert restored.load(keys[0], target) == result
    np.testing.assert_array_equal(target._solution(), [1.])
    restored.store(keys[2], target, result)
    assert restored.load(keys[1], model()) is None
    assert restored.load(keys[0], model()) == result


def test_checkpoint_rejects_corrupt_vector_instead_of_resolving(tmp_path):
    cache = WindowSolutionCache()
    m = model()
    m.load_solution([1.])
    cache.store(cache.key(m, {}), m, SolveResult("gurobi", "optimal", 5., 1, None))
    state = cache.checkpoint_state(tmp_path)
    next(tmp_path.glob("*.npy")).write_bytes(b"truncated vector")
    with pytest.raises(ValueError, match="checkpoint"):
        WindowSolutionCache.from_checkpoint(tmp_path, state)
