from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import pytest

from smr_dc_learning.integrated.suite_state import (
    atomic_json,
    file_hashes,
    stable_hash,
    suite_lock,
    verify_completion,
    write_completion,
)


def _try_lock(directory: str, result: multiprocessing.Queue) -> None:
    try:
        with suite_lock(Path(directory)):
            result.put("acquired")
    except BlockingIOError:
        result.put("blocked")


def _exit_while_locked(directory: str, ready_fd: int) -> None:
    with suite_lock(Path(directory)):
        os.write(ready_fd, b"1")
        os.close(ready_fd)
        os._exit(17)


def test_stable_hash_uses_canonical_mapping_order() -> None:
    assert stable_hash({"b": [2, 1], "a": 3}) == stable_hash({"a": 3, "b": [2, 1]})
    assert stable_hash({"a": 3, "b": [1, 2]}) != stable_hash({"a": 3, "b": [2, 1]})


def test_atomic_json_replaces_destination_without_leaving_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")

    atomic_json(target, {"status": "complete"})

    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "complete"}
    assert list(tmp_path.iterdir()) == [target]


def test_completion_requires_exact_intact_file_set(tmp_path: Path) -> None:
    (tmp_path / "result.json").write_text('{"value": 4}\n', encoding="utf-8")
    nested = tmp_path / "tables"
    nested.mkdir()
    (nested / "ledger.csv").write_text("year,value\n2030,4\n", encoding="utf-8")
    result = {"status": "success", "objective": 4}

    marker = write_completion(tmp_path, "fingerprint-1", result)

    assert marker == {
        "fingerprint": "fingerprint-1",
        "result": result,
        "files": file_hashes(tmp_path),
    }
    assert verify_completion(tmp_path, "fingerprint-1") == marker

    (nested / "ledger.csv").write_text("year,value\n2030,5\n", encoding="utf-8")
    assert verify_completion(tmp_path, "fingerprint-1") is None

    (nested / "ledger.csv").write_text("year,value\n2030,4\n", encoding="utf-8")
    (tmp_path / "result.json").unlink()
    assert verify_completion(tmp_path, "fingerprint-1") is None

    (tmp_path / "result.json").write_text('{"value": 4}\n', encoding="utf-8")
    (tmp_path / "unexpected.txt").write_text("partial", encoding="utf-8")
    assert verify_completion(tmp_path, "fingerprint-1") is None


def test_completion_rejects_stale_corrupt_and_missing_state(tmp_path: Path) -> None:
    output = tmp_path / "output.txt"
    output.write_text("complete", encoding="utf-8")
    write_completion(tmp_path, "current", {"status": "success"})

    assert verify_completion(tmp_path, "stale") is None

    (tmp_path / ".completed.json").write_text("{interrupted", encoding="utf-8")
    assert verify_completion(tmp_path, "current") is None

    (tmp_path / ".completed.json").unlink()
    assert verify_completion(tmp_path, "current") is None


def test_file_hashes_and_completion_reject_symlinks(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (tmp_path / "linked.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        file_hashes(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        write_completion(tmp_path, "fingerprint", {})

    (tmp_path / ".completed.json").write_text(
        json.dumps({"fingerprint": "fingerprint", "result": {}, "files": {}}),
        encoding="utf-8",
    )
    assert verify_completion(tmp_path, "fingerprint") is None


def test_state_methods_reject_symlinked_ancestor_directories(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    task = outside / "task"
    task.mkdir()
    (task / "output.txt").write_text("data", encoding="utf-8")
    redirected = tmp_path / "redirected"
    redirected.symlink_to(outside, target_is_directory=True)
    escaped_task = redirected / "task"

    with pytest.raises(ValueError, match="symlink"):
        atomic_json(escaped_task / "state.json", {})
    with pytest.raises(ValueError, match="symlink"), suite_lock(escaped_task):
        pass
    with pytest.raises(ValueError, match="symlink"):
        file_hashes(escaped_task)
    assert verify_completion(escaped_task, "fingerprint") is None

    assert not (task / "state.json").exists()
    assert not (task / ".suite.lock").exists()


def test_suite_lock_refuses_concurrent_process_and_releases_after_exit(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    first_result = context.Queue()

    with suite_lock(tmp_path):
        child = context.Process(target=_try_lock, args=(str(tmp_path), first_result))
        child.start()
        child.join(timeout=10)
        assert child.exitcode == 0
        assert first_result.get(timeout=2) == "blocked"

    second_result = context.Queue()
    child = context.Process(target=_try_lock, args=(str(tmp_path), second_result))
    child.start()
    child.join(timeout=10)
    assert child.exitcode == 0
    assert second_result.get(timeout=2) == "acquired"


def test_suite_lock_releases_when_owner_process_exits_abruptly(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    read_fd, write_fd = os.pipe()
    child = context.Process(target=_exit_while_locked, args=(str(tmp_path), write_fd))
    child.start()
    os.close(write_fd)
    assert os.read(read_fd, 1) == b"1"
    os.close(read_fd)
    child.join(timeout=10)
    assert child.exitcode == 17

    with suite_lock(tmp_path):
        pass
