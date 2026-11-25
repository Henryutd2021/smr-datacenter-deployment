"""Resource safeguards tested against fixture memory and isolated tiny processes."""
import importlib
import json
import os
import signal
import subprocess
import sys

import pytest


def resources():
    return importlib.import_module("smr_dc_learning.integrated.resources")


def memory_fixture(tmp_path, version=2):
    proc = tmp_path / "proc"
    cg = tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (cg / "team" / "run").mkdir(parents=True)
    (proc / "meminfo").write_text("MemAvailable: 524288000 kB\n")  # 500 GiB
    (proc / "self" / "cgroup").write_text("0::/team/run\n" if version == 2 else "5:memory:/team/run\n")
    (proc / "self" / "mountinfo").write_text(
        f"29 23 0:26 / {cg} rw - {'cgroup2' if version == 2 else 'cgroup'} cgroup rw,memory\n"
    )
    return proc, cg


@pytest.mark.parametrize("version", [1, 2])
def test_memory_headroom_respects_finite_ancestor_limit(tmp_path, version):
    proc, cg = memory_fixture(tmp_path, version)
    limit, usage = ("memory.max", "memory.current") if version == 2 else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    (cg / "team" / "run" / limit).write_text("max" if version == 2 else str(2**63 - 4096))
    (cg / "team" / limit).write_text(str(300 * 2**30))
    (cg / "team" / usage).write_text(str(220 * 2**30))
    snap = resources().memory_snapshot(proc_root=proc)
    assert snap.host_available_gb == 500
    assert snap.cgroup_available_gb == 80
    assert snap.available_gb == 80


def test_finite_cgroup_missing_usage_is_unknown_not_host_fallback(tmp_path):
    proc, cg = memory_fixture(tmp_path)
    (cg / "team" / "run" / "memory.max").write_text(str(100 * 2**30))
    assert resources().memory_snapshot(proc_root=proc).available_gb is None


def test_unknown_host_memory_is_not_assumed_safe(tmp_path):
    proc, _ = memory_fixture(tmp_path)
    (proc / "meminfo").write_text("MemTotal: 524288000 kB\n")
    assert resources().memory_snapshot(proc_root=proc).available_gb is None


@pytest.fixture
def safe_guard(monkeypatch, tmp_path):
    rs = resources()
    monkeypatch.setattr(rs, "_lock_path", lambda: tmp_path / "machine.lock")
    monkeypatch.setattr(rs, "memory_snapshot", lambda: rs.MemorySnapshot(500, None, 500))
    return rs, {"run_memory_gb": 180, "memory_reserve_gb": 100, "memory_fraction": 0.8, "memory_poll_s": 10, "memory_limit_gb": 400}


def test_guard_is_disabled_without_estimate_and_reentrant_with_estimate(safe_guard, tmp_path):
    rs, settings = safe_guard
    previous_handler = signal.getsignal(signal.SIGUSR1)
    with rs.run_guard({}) as inactive:
        assert inactive is None
        assert rs.current_guard() is None
    with rs.run_guard(settings, tmp_path / "outer") as guard:
        assert rs.current_guard() is guard
        with rs.run_guard(settings, tmp_path / "inner") as nested:
            assert nested is guard
            nested.check()
        assert rs.current_guard() is guard
    assert rs.current_guard() is None
    assert signal.getsignal(signal.SIGUSR1) == previous_handler
    for directory in ("outer", "inner"):
        usage = json.loads((tmp_path / directory / "resource_usage.json").read_text())
        assert usage["status"] == "completed"
        assert usage["peak_tree_rss_gb"] > 0
        assert usage["owner_pid"] == os.getpid()


def test_refusal_precedes_work_and_releases_lock(safe_guard, monkeypatch):
    rs, settings = safe_guard
    monkeypatch.setattr(rs, "memory_snapshot", lambda: rs.MemorySnapshot(250, 250, 250))
    with pytest.raises(rs.ResourceLimitExceeded, match="admission"), rs.run_guard(settings):
        pytest.fail("unsafe run entered")
    monkeypatch.setattr(rs, "memory_snapshot", lambda: rs.MemorySnapshot(500, None, 500))
    with rs.run_guard(settings):
        pass


def test_synchronous_check_escapes_ordinary_worker_exception_handler(safe_guard, monkeypatch, tmp_path):
    rs, settings = safe_guard
    with pytest.raises(rs.ResourceLimitExceeded), rs.run_guard(settings, tmp_path) as guard:
        monkeypatch.setattr(rs, "memory_snapshot", lambda: rs.MemorySnapshot(50, None, 50))
        try:
            guard.check()
        except Exception:
            pytest.fail("resource abort was swallowed by a worker exception handler")
    assert json.loads((tmp_path / "resource_usage.json").read_text())["status"] == "resource_limit"


def test_rss_ceiling_is_checked_even_with_plenty_of_available_memory(safe_guard, monkeypatch, tmp_path):
    rs, settings = safe_guard
    with pytest.raises(rs.ResourceLimitExceeded, match="RSS"), rs.run_guard(settings, tmp_path) as guard:
        process = rs._process(os.getpid())
        monkeypatch.setattr(rs, "_processes", lambda: {process.pid: rs._Process(process.pid, process.ppid, process.start, 401, "R")})
        guard.check()
    assert json.loads((tmp_path / "resource_usage.json").read_text())["peak_tree_rss_gb"] == 401


def test_telemetry_can_be_attached_after_entry(safe_guard, tmp_path):
    rs, settings = safe_guard
    directory = tmp_path / "validated"
    with rs.run_guard(settings) as guard:
        assert not directory.exists()
        guard.set_output_dir(directory)
        assert json.loads((directory / "resource_usage.json").read_text())["status"] == "running"


def test_fan_out_inherits_active_guard_ceiling_when_argument_omitted(safe_guard, monkeypatch):
    from smr_dc_learning.integrated import solver as sv

    rs, settings = safe_guard
    settings["memory_limit_gb"] = 200
    monkeypatch.setattr(sv, "available_memory_gb", lambda: 500.0)
    monkeypatch.setattr(sv, "physical_cores", lambda: 64)
    monkeypatch.setattr(rs, "process_tree_rss_gb", lambda: 20.0)
    with rs.run_guard(settings):
        assert sv.size_fan_out(2, memory_gb_per_worker=180) == (1, 64)


def test_telemetry_failure_cannot_mask_resource_abort(safe_guard, monkeypatch, tmp_path):
    rs, settings = safe_guard
    with pytest.raises(rs.ResourceLimitExceeded), rs.run_guard(settings, tmp_path) as guard:
        monkeypatch.setattr(rs, "memory_snapshot", lambda: rs.MemorySnapshot(10, None, 10))
        def disk_full():
            raise OSError("synthetic disk full")
        monkeypatch.setattr(guard, "_write", disk_full)
        guard.check()


def test_fork_child_cannot_reuse_parent_guard_or_retain_parent_lock(tmp_path):
    code = """
import os, sys
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
rs._lock_path = lambda: Path(sys.argv[1]) / 'machine.lock'
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
read_fd, write_fd = os.pipe()
with rs.run_guard({'run_memory_gb': 1}):
    child = os.fork()
    if child == 0:
        assert rs.current_guard() is None
        os.close(write_fd)
        os.read(read_fd, 1)
        with rs.run_guard({'run_memory_gb': 1}):
            pass
        os._exit(0)
os.close(read_fd)
os.write(write_fd, b'x')
os.close(write_fd)
assert os.waitpid(child, 0)[1] == 0
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_refused_lock_does_not_terminate_preexisting_children(tmp_path):
    # A lock loser has not entered the run and owns no process tree to clean up.
    code = """
import fcntl, os, subprocess, sys
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
path = Path(sys.argv[1]) / 'machine.lock'
rs._lock_path = lambda: path
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
try:
    with path.open('w') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        try:
            with rs.run_guard({'run_memory_gb': 1}):
                raise AssertionError('lock collision was ignored')
        except rs.RunAlreadyActive:
            pass
        assert child.poll() is None, 'refused guard killed a preexisting child'
finally:
    child.terminate()
    child.wait(timeout=3)
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_grandchild_solver_is_stopped_even_after_worker_exit(tmp_path):
    code = """
import json, signal, subprocess, sys, time
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
directory = Path(sys.argv[1])
rs._lock_path = lambda: directory / 'machine.lock'
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
worker_code = '''
import subprocess,sys,time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])
Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(0.6)
'''
worker = None
grandchild = None
try:
    with rs.run_guard({'run_memory_gb': 1, 'memory_poll_s': 0.05}) as guard:
        worker = subprocess.Popen([sys.executable, '-c', worker_code, str(directory / 'grandchild.pid')])
        deadline = time.monotonic() + 3
        while not (directory / 'grandchild.pid').exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        grandchild = rs._process(int((directory / 'grandchild.pid').read_text()))
        guard.check()
        worker.wait(timeout=3)
        raise KeyboardInterrupt()
except KeyboardInterrupt:
    pass
deadline = time.monotonic() + 3
while True:
    remaining = rs._process(grandchild.pid)
    if remaining is None or remaining.start != grandchild.start or remaining.state == 'Z':
        break
    assert time.monotonic() < deadline, 'reparented solver survived cleanup'
    time.sleep(0.05)
assert worker.poll() is not None
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=12)
    assert result.returncode == 0, result.stderr


def test_abort_hook_captures_grandchild_before_executor_worker_teardown(tmp_path):
    code = """
import signal, subprocess, sys, time
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
directory = Path(sys.argv[1])
rs._lock_path = lambda: directory / 'machine.lock'
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
worker_code = '''
import subprocess,sys,time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])
Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(30)
'''
preexisting = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
worker = None
grandchild = None
try:
    with rs.run_guard({'run_memory_gb': 1, 'memory_poll_s': 30}) as guard:
        worker = subprocess.Popen([sys.executable, '-c', worker_code, str(directory / 'grandchild.pid')])
        deadline = time.monotonic() + 3
        while not (directory / 'grandchild.pid').exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        grandchild = rs._process(int((directory / 'grandchild.pid').read_text()))
        # No watchdog sample or check has seen the new grandchild. The public
        # hook must discover it before the executor can orphan it.
        guard.stop_descendants()
        worker.wait(timeout=3)
        guard.stop_descendants()  # repeated teardown must be harmless
        deadline = time.monotonic() + 3
        while True:
            remaining = rs._process(grandchild.pid)
            if remaining is None or remaining.start != grandchild.start or remaining.state == 'Z':
                break
            assert time.monotonic() < deadline, 'unsampled solver survived teardown'
            time.sleep(0.01)
        assert preexisting.poll() is None
finally:
    if worker is not None and worker.poll() is None:
        worker.kill()
        worker.wait(timeout=3)
    if grandchild is not None:
        remaining = rs._process(grandchild.pid)
        if remaining is not None and remaining.start == grandchild.start and remaining.state != 'Z':
            import os
            os.kill(grandchild.pid, signal.SIGKILL)
    preexisting.terminate()
    preexisting.wait(timeout=3)
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=12)
    assert result.returncode == 0, result.stderr


def test_subreaper_keeps_unsampled_solver_owned_after_abrupt_worker_exit(tmp_path):
    code = """
import ctypes, json, os, signal, subprocess, sys, time
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
directory = Path(sys.argv[1])
rs._lock_path = lambda: directory / 'machine.lock'
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
libc = ctypes.CDLL(None, use_errno=True)
def subreaper_flag():
    flag = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(flag), 0, 0, 0) == 0
    return flag.value
before = subreaper_flag()
worker_code = '''
import os,subprocess,sys,time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])
Path(sys.argv[1]).write_text(str(child.pid))
os._exit(9)
'''
worker = None
grandchild = None
try:
    try:
        with rs.run_guard({'run_memory_gb': 1, 'memory_poll_s': 30}, directory) as guard:
            assert subreaper_flag() == 1
            worker = subprocess.Popen([sys.executable, '-c', worker_code, str(directory / 'grandchild.pid')])
            worker.wait(timeout=3)
            grandchild = rs._process(int((directory / 'grandchild.pid').read_text()))
            assert grandchild.ppid == os.getpid(), 'orphan was not retained by launcher'
            # No guard.check or watchdog sample occurred while the worker lived.
            raise KeyboardInterrupt()
    except KeyboardInterrupt:
        pass
    deadline = time.monotonic() + 3
    while True:
        remaining = rs._process(grandchild.pid)
        if remaining is None or remaining.start != grandchild.start or remaining.state == 'Z':
            break
        assert time.monotonic() < deadline, 'unsampled orphan solver survived cleanup'
        time.sleep(0.01)
    assert subreaper_flag() == before
    assert json.loads((directory / 'resource_usage.json').read_text())['subreaper_enabled'] is True
finally:
    if worker is not None and worker.poll() is None:
        worker.kill()
        worker.wait(timeout=3)
    if grandchild is not None:
        remaining = rs._process(grandchild.pid)
        if remaining is not None and remaining.start == grandchild.start and remaining.state != 'Z':
            os.kill(grandchild.pid, signal.SIGKILL)
        try:
            os.waitpid(grandchild.pid, 0)
        except ChildProcessError:
            pass
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=12)
    assert result.returncode == 0, result.stderr


def test_another_process_cannot_enter_same_machine_guard(safe_guard, tmp_path):
    rs, settings = safe_guard
    code = """
import sys
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
rs._lock_path = lambda: Path(sys.argv[1])
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
try:
    with rs.run_guard({'run_memory_gb': 180}):
        pass
except rs.RunAlreadyActive:
    sys.exit(17)
"""
    with rs.run_guard(settings):
        result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "machine.lock")], capture_output=True, text=True, timeout=10)
    assert result.returncode == 17, result.stderr
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "machine.lock")], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("abort", ["watchdog", "interrupt"])
def test_abort_stops_owned_child_and_restores_guard_in_small_subprocess(tmp_path, abort):
    code = """
import json, signal, subprocess, sys, time
from pathlib import Path
from smr_dc_learning.integrated import resources as rs
rs._lock_path = lambda: Path(sys.argv[1]) / 'machine.lock'
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
settings = {'run_memory_gb': 1, 'memory_reserve_gb': 1, 'memory_poll_s': 0.05, 'memory_limit_gb': 10}
handler = signal.getsignal(signal.SIGUSR1)
child = None
try:
    with rs.run_guard(settings, Path(sys.argv[1])):
        child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])
        time.sleep(0.2)
        if sys.argv[2] == 'interrupt':
            raise KeyboardInterrupt()
        rs.memory_snapshot = lambda: rs.MemorySnapshot(0, None, 0)
        time.sleep(5)
        raise AssertionError('watchdog never interrupted main')
except (rs.ResourceLimitExceeded, KeyboardInterrupt):
    pass
assert child.wait(timeout=3) < 0
assert signal.getsignal(signal.SIGUSR1) == handler
assert rs.current_guard() is None
rs.memory_snapshot = lambda: rs.MemorySnapshot(500, None, 500)
with rs.run_guard(settings):
    pass
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), abort], capture_output=True, text=True, timeout=12)
    assert result.returncode == 0, result.stderr
    usage = json.loads((tmp_path / "resource_usage.json").read_text())
    assert usage["status"] == ("resource_limit" if abort == "watchdog" else "interrupted")
