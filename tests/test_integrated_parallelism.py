"""Fan-out sizing must respect both the physical cores and the available memory."""
import resource

import pytest

from smr_dc_learning.integrated import solver as sv


def test_available_memory_is_read_from_meminfo():
    assert sv.available_memory_gb() > 0.0


def test_fan_out_is_capped_by_memory_and_fills_the_cores(monkeypatch):
    monkeypatch.setattr(sv, "physical_cores", lambda: 64)
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 500.0)
    # 32 requested national runs at 150 GB each: only floor(0.8 x 500 / 150) = 2 fit; they share the 64 cores.
    assert sv.size_fan_out(32, memory_gb_per_worker=150.0) == (2, 32)
    # Small models (no memory estimate) keep one process per core with one thread each.
    assert sv.size_fan_out(200) == (64, 1)
    # An explicit thread count is honoured and the worker count clamped to the cores.
    assert sv.size_fan_out(32, memory_gb_per_worker=10.0, threads=4) == (16, 4)
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(8, memory_gb_per_worker=1000.0)


def test_fan_out_counts_parallel_counterfactual_solves(monkeypatch):
    monkeypatch.setattr(sv, "physical_cores", lambda: 64)
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 500.0)
    assert sv.size_fan_out(200, solves_per_worker=2) == (32, 1)
    assert sv.size_fan_out(4, solves_per_worker=2) == (4, 8)
    assert sv.size_fan_out(32, threads=4, solves_per_worker=2) == (8, 4)
    with pytest.raises(ValueError, match="cores"):
        sv.size_fan_out(1, threads=64, solves_per_worker=2)


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_fan_out_rejects_invalid_concurrent_solve_count(count):
    with pytest.raises(ValueError, match="solves_per_worker"):
        sv.size_fan_out(1, solves_per_worker=count)


def test_fan_out_refuses_when_memory_is_unknown(monkeypatch):
    monkeypatch.setattr(sv, "physical_cores", lambda: 8)
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 0.0)
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(4, memory_gb_per_worker=20.0)


@pytest.mark.parametrize("estimate", [0.0, -1.0, float("nan"), float("inf")])
def test_fan_out_rejects_invalid_estimate(estimate):
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(4, memory_gb_per_worker=estimate)


def test_fan_out_preserves_absolute_memory_reserve(monkeypatch):
    monkeypatch.setattr(sv, "physical_cores", lambda: 64)
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 300.0)
    assert sv.size_fan_out(4, memory_gb_per_worker=100, reserve_gb=150) == (1, 64)
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(4, memory_gb_per_worker=180, reserve_gb=150)


@pytest.mark.parametrize("fraction,reserve", [(0, 0), (1.1, 0), (float("nan"), 0), (0.8, -1), (0.8, float("inf"))])
def test_fan_out_rejects_invalid_budget_options(fraction, reserve):
    with pytest.raises(ValueError):
        sv.size_fan_out(4, memory_gb_per_worker=10, memory_fraction=fraction, reserve_gb=reserve)


@pytest.mark.parametrize("workers,threads", [(0, None), (-1, None), (1.5, None), (1, 0), (1, 1.5), (1, 100)])
def test_fan_out_rejects_invalid_process_or_thread_counts(monkeypatch, workers, threads):
    monkeypatch.setattr(sv, "physical_cores", lambda: 8)
    with pytest.raises(ValueError):
        sv.size_fan_out(workers, threads=threads)


def test_fan_out_subtracts_resident_tree_from_configured_ceiling(monkeypatch):
    from smr_dc_learning.integrated import resources as rs

    monkeypatch.setattr(sv, "physical_cores", lambda: 64)
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 500.0)
    monkeypatch.setattr(rs, "process_tree_rss_gb", lambda: 20.0, raising=False)
    assert sv.size_fan_out(2, memory_gb_per_worker=180, memory_limit_gb=200) == (1, 64)
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(2, memory_gb_per_worker=180, memory_limit_gb=199)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf")])
def test_fan_out_rejects_invalid_tree_ceiling(monkeypatch, limit):
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 500.0)
    with pytest.raises(ValueError, match="memory"):
        sv.size_fan_out(2, memory_gb_per_worker=180, memory_limit_gb=limit)


def test_suppress_core_dumps_sets_the_kernel_sentinel():
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    try:
        sv.suppress_core_dumps()
        new_soft, new_hard = resource.getrlimit(resource.RLIMIT_CORE)
        assert new_hard == hard
        assert new_soft == (1 if hard == resource.RLIM_INFINITY or hard >= 1 else hard)
    finally:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
