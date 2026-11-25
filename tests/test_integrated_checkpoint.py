"""Annual restart must preserve executed research state and acceleration choices."""
from dataclasses import asdict, replace
import json

import pandas as pd
import pytest

from smr_dc_learning.integrated import ledgers
from smr_dc_learning.integrated.coordination import Coordinator, ModelData
from tests.test_integrated_model import build, tiny_cfg
from tests.test_integrated_planner import _two_module_tables
from tests.test_speedup_phase3 import _coordinator


def ordered_run(clock="order", *, years=7, objective="resource_net_of_service_value", engine="matrix"):
    cfg = tiny_cfg(decision_years=years, lookahead_years=8, learning_clock=clock,
                   objective=objective, engine=engine,
                   manufacturing_limits={"ipwr77": 1}, manufacturing_growth=0.,
                   fuel_supply={"enabled": True, "classes": {"leu": {
                       "supply_path_thm_per_yr": {2030: 1000., 2100: 1000.}}}})
    data, learning = build(cfg, _two_module_tables(), policy="P0_48e")
    return Coordinator(data, learning)


def assert_same(reference, resumed):
    a = ledgers.build_ledgers(reference.records, reference.data, "restart")
    b = ledgers.build_ledgers(resumed.records, resumed.data, "restart")
    assert a.keys() == b.keys()
    for name in a:
        pd.testing.assert_frame_equal(a[name].drop(columns="wall_s", errors="ignore"),
                                      b[name].drop(columns="wall_s", errors="ignore"),
                                      check_exact=True, obj=name)
    assert reference.learning.ordered == resumed.learning.ordered
    assert reference.learning.commissioned == resumed.learning.commissioned
    assert reference.learning.pending_cod == resumed.learning.pending_cod
    assert reference.budget_used == resumed.budget_used
    assert reference._n_contracts == resumed._n_contracts
    assert reference.site_design == resumed.site_design
    assert reference.built == resumed.built
    assert asdict(reference.records)["commitments"] == asdict(resumed.records)["commitments"]
    for contract in resumed.records.contracts:
        assert resumed.contracts[contract.contract_id] is contract
    for commitment in resumed.records.commitments:
        assert any(commitment is row for row in resumed.committed[commitment.site_id])


def stop_before(coordinator, monkeypatch, year):
    original = coordinator._decision_batch

    def interrupted(batch, **kwargs):
        if batch[0] == year:
            raise RuntimeError("simulated interruption")
        return original(batch, **kwargs)

    monkeypatch.setattr(coordinator, "_decision_batch", interrupted)


@pytest.mark.parametrize("clock", ["order", "cod"])
@pytest.mark.parametrize("objective", ["private_cost", "resource_net_of_service_value"])
def test_positive_orders_cross_cod_resume_exactly(tmp_path, monkeypatch, clock, objective):
    reference = ordered_run(clock, objective=objective)
    reference.run()
    assert [c.order_year for c in reference.records.commitments] == [2030, 2031]
    assert reference.learning.commissioned == {"ipwr77": 2}
    interrupted = ordered_run(clock, objective=objective)
    stop_before(interrupted, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.run(checkpoint_dir=tmp_path)
    assert interrupted.learning.pending_cod == [(2035, "ipwr77", 1)]
    assert interrupted.budget_used > 0
    assert (tmp_path / "checkpoint.json").is_file()
    resumed = ordered_run(clock, objective=objective)
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(reference, resumed)


@pytest.mark.parametrize("split", [False, True])
def test_default_acceleration_and_full_counterfactual_survive_restart(tmp_path, monkeypatch, split):
    def make():
        co = _coordinator(split)
        co.data.params.cfg.update(parallel_counterfactual=True, same_window_cache=True)
        return co

    reference = make()
    reference.run()
    assert reference.records.commitments
    interrupted = make()
    stop_before(interrupted, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.run(checkpoint_dir=tmp_path)
    resumed = make()
    monkeypatch.setattr(resumed, "baseline", lambda: pytest.fail("completed counterfactual must not rerun"))
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(reference, resumed)
    assert resumed.counterfactual_in_worker == reference.counterfactual_in_worker
    assert resumed.same_window_cache_hits == reference.same_window_cache_hits
    assert resumed.separable_solve_count == reference.separable_solve_count


def test_final_year_checkpoint_finalizes_once_without_solving(tmp_path, monkeypatch):
    reference = ordered_run(years=2)
    reference.run(checkpoint_dir=tmp_path)
    resumed = ordered_run(years=2)
    monkeypatch.setattr(resumed, "_decision_batch", lambda *a, **k: pytest.fail("already executed"))
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(reference, resumed)


def test_resume_is_explicit_and_corruption_is_rejected(tmp_path):
    ordered_run(years=1).run(checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="resume"):
        ordered_run(years=1).run(checkpoint_dir=tmp_path)
    path = tmp_path / "checkpoint.json"
    path.write_text(path.read_text()[:30])
    with pytest.raises(ValueError, match="checkpoint"):
        ordered_run(years=1).run(checkpoint_dir=tmp_path, resume=True)


@pytest.mark.parametrize("change", ["policy", "data", "learning", "threads", "horizon"])
def test_changed_scientific_identity_cannot_resume(tmp_path, change):
    ordered_run(years=1).run(checkpoint_dir=tmp_path)
    changed = ordered_run(years=1)
    if change == "policy":
        changed.data.params.policy = replace(changed.data.params.policy, grant_usd_per_kw=1.)
    elif change == "data":
        changed.data.D[changed.data.clusters[0], 2030] += 1.
    elif change == "learning":
        changed.learning.sets["ipwr77"].components[0] = replace(
            changed.learning.sets["ipwr77"].components[0], c1=1.)
    elif change == "threads":
        changed.data.params.cfg["solver"]["threads"] = 2
    else:
        changed.data.params.cfg["lookahead_years"] += 1
    with pytest.raises(ValueError, match="fingerprint"):
        changed.run(checkpoint_dir=tmp_path, resume=True)


def test_interrupted_after_second_year_mutations_keeps_previous_year(tmp_path, monkeypatch):
    reference = ordered_run(years=2)
    reference.run()
    partial = ordered_run(years=2)
    original = partial._decision_batch

    def fail_after_mutation(batch, **kwargs):
        original(batch, **kwargs)
        if batch[0] == 2031:
            assert len(partial.records.commitments) == 2
            raise RuntimeError("dispatch failed after orders mutated")

    monkeypatch.setattr(partial, "_decision_batch", fail_after_mutation)
    with pytest.raises(RuntimeError, match="dispatch failed"):
        partial.run(checkpoint_dir=tmp_path)
    assert json.loads((tmp_path / "checkpoint.json").read_text())["payload"]["next_index"] == 1
    resumed = ordered_run(years=2)
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(reference, resumed)


def test_failed_atomic_publish_leaves_previous_snapshot_readable(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import suite_state

    reference = ordered_run(years=2)
    reference.run()
    original = suite_state.os.replace
    count = 0
    orphan = tmp_path / "vectors" / ("e" * 64 + ".npy")

    def full_disk(source, destination):
        nonlocal count
        if str(destination).endswith("checkpoint.json"):
            count += 1
            if count == 2:
                orphan.write_bytes(b"new vector whose manifest was never published")
                raise OSError("checkpoint disk full")
        return original(source, destination)

    monkeypatch.setattr(suite_state.os, "replace", full_disk)
    with pytest.raises(OSError, match="disk full"):
        ordered_run(years=2).run(checkpoint_dir=tmp_path)
    assert not list(tmp_path.glob("*.tmp"))
    assert orphan.exists()  # A failed publication cannot prune old or new blobs.
    saved = json.loads((tmp_path / "checkpoint.json").read_text())["payload"]
    assert saved["next_index"] == 1
    assert all((tmp_path / "vectors" / (entry["checksum"] + ".npy")).is_file()
               for entry in saved["window_cache"]["entries"])
    monkeypatch.setattr(suite_state.os, "replace", original)
    resumed = ordered_run(years=2)
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert not orphan.exists()  # Next successful publication removes the orphan.
    assert_same(reference, resumed)


def test_failed_parallel_counterfactual_never_publishes_annual_manifest(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from smr_dc_learning.integrated import coordination

    class FailedPool:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, *args):
            future = Future()
            future.set_exception(RuntimeError("worker failed before complete reporting"))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(coordination, "ProcessPoolExecutor", FailedPool)
    co = _coordinator(False)
    co.data.params.cfg["parallel_counterfactual"] = True
    with pytest.raises(RuntimeError, match="worker failed"):
        co.run(checkpoint_dir=tmp_path)
    assert not (tmp_path / "checkpoint.json").exists()


def test_checkpoint_lock_and_transient_provenance_annotations(tmp_path):
    from smr_dc_learning.integrated.checkpoint import AnnualCheckpoint, fingerprint

    one = {"provenance": {"inputs": {}, "source_sha256": {}, "git_dirty": True, "provenance_captured_at": "one"}}
    two = {"provenance": {"inputs": {}, "source_sha256": {}, "git_dirty": False, "provenance_captured_at": "two"}}
    assert fingerprint(ordered_run(years=1), one) == fingerprint(ordered_run(years=1), two)
    with AnnualCheckpoint(tmp_path, ordered_run(years=1)):
        with pytest.raises(BlockingIOError):
            with AnnualCheckpoint(tmp_path, ordered_run(years=1)):
                pytest.fail("two concurrent checkpoint writers")


def test_source_change_rejects_resume(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import checkpoint

    ordered_run(years=1).run(checkpoint_dir=tmp_path)
    monkeypatch.setattr(checkpoint.run_cache, "_source_digest", lambda: "changed source")
    with pytest.raises(ValueError, match="fingerprint"):
        ordered_run(years=1).run(checkpoint_dir=tmp_path, resume=True)


@pytest.mark.parametrize("damage", ["pending_cod", "budget", "annual", "window_cache"])
def test_semantically_invalid_snapshot_is_rejected_even_with_valid_checksum(tmp_path, damage):
    from smr_dc_learning.integrated import checkpoint

    ordered_run(years=1).run(checkpoint_dir=tmp_path)
    path = tmp_path / "checkpoint.json"
    envelope = json.loads(path.read_text())
    payload = envelope["payload"]
    state = checkpoint._decode(payload["state"])
    if damage == "pending_cod":
        state["learning"]["pending_cod"][0][0] += 1
    elif damage == "budget":
        state["budget_used"] += 1
    elif damage == "annual":
        state["records"]["annual"].clear()
    else:
        payload["window_cache"] = None
    payload["state"] = checkpoint._encode(state)
    envelope["sha256"] = checkpoint.stable_hash(payload)
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checkpoint"):
        ordered_run(years=1).run(checkpoint_dir=tmp_path, resume=True)


@pytest.mark.parametrize("split", [False, True])
def test_no_smr_final_checkpoint_preserves_all_independent_supply(tmp_path, split):
    co = _coordinator(split, edges=False)
    co = Coordinator(co.data, co.learning, smr_allowed=False)
    co.run(checkpoint_dir=tmp_path)
    restored = _coordinator(split, edges=False)
    restored = Coordinator(restored.data, restored.learning, smr_allowed=False)
    restored.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(co, restored)


def _resume_in_worker(data, learning, directory):
    coordinator = Coordinator(data, learning)
    records = coordinator.run(checkpoint_dir=directory, resume=True)
    return records, coordinator.learning.checkpoint_state(), coordinator.budget_used


def test_new_spawned_process_resumes_actual_positive_orders(tmp_path, monkeypatch):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    reference = ordered_run(years=2)
    reference.run()
    interrupted = ordered_run(years=2)
    stop_before(interrupted, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.run(checkpoint_dir=tmp_path)
    fresh = ordered_run(years=2)
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        records, learning, budget = pool.submit(_resume_in_worker, fresh.data, fresh.learning, tmp_path).result(timeout=90)
    assert [row.order_year for row in records.commitments] == [2030, 2031]
    assert learning == reference.learning.checkpoint_state()
    assert budget == reference.budget_used
    a = ledgers.build_ledgers(reference.records, reference.data, "spawn")
    b = ledgers.build_ledgers(records, fresh.data, "spawn")
    for name in a:
        pd.testing.assert_frame_equal(a[name].drop(columns="wall_s", errors="ignore"),
                                      b[name].drop(columns="wall_s", errors="ignore"), check_exact=True)


def test_pyomo_positive_orders_can_resume_without_a_matrix_cache(tmp_path, monkeypatch):
    reference = ordered_run(years=2, engine="pyomo")
    reference.run()
    interrupted = ordered_run(years=2, engine="pyomo")
    stop_before(interrupted, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.run(checkpoint_dir=tmp_path)
    restored = ordered_run(years=2, engine="pyomo")
    restored.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(reference, restored)


def test_nonoptimal_and_nonfinite_report_values_round_trip_without_new_acceptance(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import solver

    solve = solver.solve_matrix

    def accepted(*args, **kwargs):
        result = solve(*args, **kwargs)
        return replace(result, status="time_limit", mip_gap=float("inf"))

    monkeypatch.setattr(solver, "solve_matrix", accepted)
    original = ordered_run(years=1)
    original.run(checkpoint_dir=tmp_path)
    restored = ordered_run(years=1)
    restored.run(checkpoint_dir=tmp_path, resume=True)
    assert original.records.commitments
    assert_same(original, restored)
    assert restored.records.solves[0]["status"] == "time_limit"
    assert restored.records.solves[0]["mip_gap"] == float("inf")


def test_unrecognized_directory_is_not_repurposed_for_checkpoint(tmp_path):
    (tmp_path / "unrelated.txt").write_text("leave me alone")
    with pytest.raises(ValueError, match="directory"):
        ordered_run(years=1).run(checkpoint_dir=tmp_path)
    assert not (tmp_path / "checkpoint.json").exists()


def test_vector_directory_symlink_cannot_redirect_cleanup_without_matrix_cache(tmp_path):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    unrelated = tmp_path / "outside"
    unrelated.mkdir()
    keep = unrelated / ("a" * 64 + ".npy")
    keep.write_bytes(b"unrelated file must survive")
    (directory / "vectors").symlink_to(unrelated, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ordered_run(years=1, engine="pyomo").run(checkpoint_dir=directory)
    assert keep.read_bytes() == b"unrelated file must survive"


@pytest.mark.parametrize("symlink", [False, True])
def test_abandoned_atomic_manifest_temporary_file_after_hard_kill(tmp_path, symlink):
    reference = ordered_run(years=1)
    reference.run(checkpoint_dir=tmp_path)
    abandoned = tmp_path / ".checkpoint.json.0abcd_12.tmp"
    if symlink:
        abandoned.symlink_to(tmp_path / "checkpoint.json")
        with pytest.raises(ValueError, match="directory"):
            ordered_run(years=1).run(checkpoint_dir=tmp_path, resume=True)
        assert abandoned.is_symlink()
    else:
        abandoned.write_bytes(b'{"payload":')
        restored = ordered_run(years=1)
        restored.run(checkpoint_dir=tmp_path, resume=True)
        assert_same(reference, restored)


def test_opt_out_never_hashes_or_writes_checkpoint(tmp_path, monkeypatch):
    from smr_dc_learning.integrated import checkpoint

    monkeypatch.setattr(checkpoint, "fingerprint", lambda *a, **k: pytest.fail("default run attempted recovery I/O"))
    co = ordered_run(years=1)
    co.run()
    assert co.records.commitments


def test_restored_future_window_vector_is_actually_reused_before_positive_order(tmp_path, monkeypatch):
    def make():
        co = _coordinator(False)
        co.data.params.first_commercial_year["ipwr77"] = 2031
        co.data.params.cfg["first_commercial_gate"] = "order"
        return co

    reference = make()
    reference.run()
    assert reference.records.commitments
    assert {row.order_year for row in reference.records.commitments} == {2031}
    assert any(row["year"] == 2031 and row.get("solution_cache_hit") for row in reference.records.solves)
    interrupted = make()
    stop_before(interrupted, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        interrupted.run(checkpoint_dir=tmp_path)
    restored = make()
    restored.run(checkpoint_dir=tmp_path, resume=True)
    assert any(row["year"] == 2031 and row.get("solution_cache_hit") for row in restored.records.solves)
    assert_same(reference, restored)


def test_successful_publish_prunes_only_unreferenced_vector_blobs(tmp_path, monkeypatch):
    co = ordered_run(years=2)
    stop_before(co, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        co.run(checkpoint_dir=tmp_path)
    orphan = tmp_path / "vectors" / ("f" * 64 + ".npy")
    orphan.write_bytes(b"orphan from an abandoned write")
    resumed = ordered_run(years=2)
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert not orphan.exists()
    latest = json.loads((tmp_path / "checkpoint.json").read_text())["payload"]["window_cache"]
    assert {p.stem for p in (tmp_path / "vectors").glob("*.npy")} == {entry["checksum"] for entry in latest["entries"]}


def test_resume_retains_original_capture_annotations_without_comparing_timestamps(tmp_path):
    original = {"provenance": {"inputs": {}, "source_sha256": {}, "git_dirty": True, "provenance_captured_at": "original"}}
    current = {"provenance": {"inputs": {}, "source_sha256": {}, "git_dirty": False, "provenance_captured_at": "later"}}
    ordered_run(years=1).run(checkpoint_dir=tmp_path, checkpoint_context=original)
    resumed = ordered_run(years=1)
    resumed.run(checkpoint_dir=tmp_path, resume=True, checkpoint_context=current)
    assert resumed.checkpoint_info["origin_provenance"] == original["provenance"]


def test_post_publish_cleanup_failure_does_not_lose_checkpoint(tmp_path, monkeypatch):
    from pathlib import Path

    co = ordered_run(years=2)
    stop_before(co, monkeypatch, 2031)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        co.run(checkpoint_dir=tmp_path)
    orphan = tmp_path / "vectors" / ("f" * 64 + ".npy")
    orphan.write_bytes(b"left by an interrupted save")
    original = Path.unlink

    def denied(path, *args, **kwargs):
        if path == orphan:
            raise OSError("cleanup temporarily denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", denied)
    finished = ordered_run(years=2)
    finished.run(checkpoint_dir=tmp_path, resume=True)
    assert orphan.exists()
    assert json.loads((tmp_path / "checkpoint.json").read_text())["payload"]["next_index"] == 2
    restored = ordered_run(years=2)
    restored.run(checkpoint_dir=tmp_path, resume=True)
    assert_same(finished, restored)
