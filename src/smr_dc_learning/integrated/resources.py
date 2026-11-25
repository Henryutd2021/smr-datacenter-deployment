"""Cooperative Linux workstation guard for large integrated runs.

The per-user flock coordinates guarded launches across repositories/output paths.
It cannot coordinate other users, unguarded programs, or private /tmp namespaces.
RSS is summed conservatively (shared pages can be counted more than once). The
polling ceiling is an emergency software guard, not a kernel memory hard limit.
No cgroups, machine configuration, or unrelated processes are modified.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import re
import signal
import stat
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

_GIB = 2**30
_ACTIVE = None
_SIGNAL = signal.SIGUSR1


class ResourceLimitExceeded(BaseException):
    """Stop the entire guarded run; ordinary per-case Exception handlers must not swallow it."""


class RunAlreadyActive(RuntimeError):
    """Another guarded run for this user already owns the workstation lock."""


@dataclass(frozen=True)
class MemorySnapshot:
    host_available_gb: float | None
    cgroup_available_gb: float | None
    available_gb: float | None


def _unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def memory_snapshot(*, proc_root: Path = Path("/proc")) -> MemorySnapshot:
    """Minimum host and finite cgroup v1/v2 ancestor headroom, in GiB.

    ``None`` effective headroom means a necessary reading was unavailable. Mount
    roots are accounted for, including a cgroup mounted at a container subtree.
    Ancestors outside the visible cgroup mount cannot be inspected.
    """
    host = None
    try:
        for line in (proc_root / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host = max(0, int(line.split()[1])) / 2**20
                break
    except (OSError, ValueError, IndexError):
        pass
    limits = []
    unknown = False
    try:
        memberships = [line.split(":", 2) for line in (proc_root / "self/cgroup").read_text().splitlines()]
        mounts = []
        for line in (proc_root / "self/mountinfo").read_text().splitlines():
            before, after = line.split(" - ", 1)
            fields, fs = before.split(), after.split()
            if fs[0] in {"cgroup", "cgroup2"}:
                mounts.append((Path(_unescape_mount(fields[3])), Path(_unescape_mount(fields[4])), fs))
        for _, controllers, membership in memberships:
            version = 2 if not controllers else 1
            if version == 1 and "memory" not in controllers.split(","):
                continue
            matched = False
            for root, mount, fs in mounts:
                if version == 2 and fs[0] != "cgroup2":
                    continue
                if version == 1 and (fs[0] != "cgroup" or "memory" not in fs[2].split(",")):
                    continue
                member = Path(membership)
                try:
                    relative = member.relative_to(root)
                except ValueError:
                    # A cgroup namespace can report '/' relative to the mounted root.
                    if membership != "/":
                        continue
                    relative = Path(".")
                if ".." in relative.parts:
                    unknown = True
                    continue
                matched = True
                directory = mount / relative
                limit_file = "memory.max" if version == 2 else "memory.limit_in_bytes"
                usage_file = "memory.current" if version == 2 else "memory.usage_in_bytes"
                while True:
                    path = directory / limit_file
                    try:
                        raw = path.read_text().strip()
                    except FileNotFoundError:
                        raw = "max"  # Memory controller not enabled at this ancestor.
                    except OSError:
                        unknown = True
                        raw = "max"
                    try:
                        limit = None if raw == "max" else int(raw)
                        # v1 unlimited sentinel is near the signed 64-bit maximum.
                        if limit is not None and limit < 2**60:
                            used = int((directory / usage_file).read_text().strip())
                            if limit < 0 or used < 0:
                                raise ValueError("negative cgroup memory reading")
                            limits.append(max(0, limit - used) / _GIB)
                    except (OSError, ValueError):
                        unknown = True
                    if directory == mount:
                        break
                    directory = directory.parent
            if not matched:
                unknown = True
    except (OSError, ValueError, IndexError):
        unknown = True
    cgroup = min(limits) if limits else None
    available = None if host is None or unknown else min(host, cgroup if cgroup is not None else host)
    return MemorySnapshot(host, cgroup, available)


def available_memory_gb() -> float:
    """Effective host/cgroup headroom; zero denotes unknown or exhausted memory."""
    return memory_snapshot().available_gb or 0.0


def memory_budget(available: float, *, fraction: float = 0.8, reserve_gb: float = 0.0) -> float:
    """Apply both proportional and absolute headroom constraints."""
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("memory_fraction must be finite and in (0, 1]")
    if not math.isfinite(reserve_gb) or reserve_gb < 0:
        raise ValueError("memory reserve must be finite and nonnegative")
    if not math.isfinite(available) or available <= 0:
        raise ValueError("available memory is unknown or exhausted; refusing to launch")
    return max(0.0, min(fraction * available, available - reserve_gb))


@dataclass(frozen=True)
class _Process:
    pid: int
    ppid: int
    start: int
    rss_gb: float
    state: str


def _process(pid: int, *, proc_root: Path = Path("/proc")) -> _Process | None:
    try:
        directory = proc_root / str(pid)
        if directory.stat().st_uid != os.getuid():
            return None
        fields = (directory / "stat").read_text().rpartition(")")[2].split()
        return _Process(pid, int(fields[1]), int(fields[19]), max(0, int(fields[21])) * os.sysconf("SC_PAGE_SIZE") / _GIB, fields[0])
    except (OSError, ValueError, IndexError):
        return None


def _processes() -> dict[int, _Process]:
    result = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            item = _process(int(entry.name))
            if item is not None:
                result[item.pid] = item
    return result


def _descendants(owner: int, table: dict[int, _Process], excluded: set[tuple[int, int]]) -> list[_Process]:
    parents = {owner}
    descendants = []
    while parents:
        children = [p for p in table.values() if p.ppid in parents and (p.pid, p.start) not in excluded]
        descendants.extend(children)
        parents = {p.pid for p in children}
    return descendants


def _lock_path() -> Path:
    # Deliberately independent of cwd, output, TMPDIR, and repository settings.
    return Path("/tmp") / f"smr-dc-learning-{os.getuid()}.lock"


def _subreaper(value: int | None = None) -> int:
    """Read/set Linux's process-local orphan-adoption flag (no system configuration)."""
    libc = ctypes.CDLL(None, use_errno=True)
    flag = ctypes.c_int()
    result = libc.prctl(37, ctypes.byref(flag), 0, 0, 0) if value is None else libc.prctl(36, int(value), 0, 0, 0)
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return flag.value if value is None else int(value)


class MemoryGuard:
    def __init__(self, settings: dict):
        self.owner_pid = os.getpid()
        self.estimate = float(settings["run_memory_gb"])
        self.reserve = float(settings.get("memory_reserve_gb", 100))
        self.fraction = float(settings.get("memory_fraction", 0.8))
        self.poll = float(settings.get("memory_poll_s", 2))
        self.limit = float(settings.get("memory_limit_gb", 400))
        for name, value in (("run_memory_gb", self.estimate), ("memory_poll_s", self.poll), ("memory_limit_gb", self.limit)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        memory_budget(1, fraction=self.fraction, reserve_gb=self.reserve)
        if self.estimate > self.limit:
            raise ValueError("run_memory_gb exceeds memory_limit_gb")
        self._mutex = threading.RLock()
        self._shutdown_mutex = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._fd = None
        self._active = False
        self._owns_tree = False
        self._failure = None
        self._old_handler = None
        self._subreaper_previous = None
        self._outputs: set[Path] = set()
        self._known: dict[int, _Process] = {}
        self._baseline: set[tuple[int, int]] = set()
        self._telemetry = {"owner_pid": self.owner_pid, "status": "starting", "peak_tree_rss_gb": 0.0,
                           "run_memory_gb": self.estimate, "memory_reserve_gb": self.reserve,
                           "memory_fraction": self.fraction, "memory_limit_gb": self.limit,
                           "memory_poll_s": self.poll, "limit_kind": "software_polling"}

    def set_output_dir(self, output_dir: Path) -> None:
        """Attach telemetry after the caller has validated an existing result directory."""
        if os.getpid() != self.owner_pid:
            raise RuntimeError("only the guard owner may attach telemetry")
        with self._mutex:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self._outputs.add(directory)
            self._write()

    def _write(self) -> None:
        for directory in self._outputs:
            temporary = directory / f".resource_usage.{self.owner_pid}.tmp"
            temporary.write_text(json.dumps(self._telemetry, indent=2, allow_nan=False) + "\n")
            os.replace(temporary, directory / "resource_usage.json")

    def _sample(self, *, admission: bool = False) -> str | None:
        snapshot = memory_snapshot()
        table = _processes()
        owner = table.get(self.owner_pid)
        if owner is None:
            return "guard owner process cannot be inspected"
        children = _descendants(self.owner_pid, table, self._baseline)
        self._known.update({p.pid: p for p in children})
        # Include previously observed descendants even if they have since reparented.
        members = [owner] + [p for pid, old in self._known.items() if (p := table.get(pid)) is not None and p.start == old.start]
        rss = sum(p.rss_gb for p in members)
        self._telemetry.update(asdict(snapshot))
        self._telemetry.update(current_tree_rss_gb=rss, peak_tree_rss_gb=max(rss, self._telemetry["peak_tree_rss_gb"]),
                               process_count=len(members), sampled_at_unix=time.time())
        reason = None
        if snapshot.available_gb is None:
            reason = "memory headroom is unknown"
        elif snapshot.available_gb <= 0 or snapshot.available_gb < self.reserve:
            reason = f"available memory {snapshot.available_gb:.2f} GiB is below reserve {self.reserve:.2f} GiB"
        elif rss >= self.limit:
            reason = f"process-tree RSS {rss:.2f} GiB reached memory_limit_gb={self.limit:.2f}"
        elif admission:
            budget = memory_budget(snapshot.available_gb, fraction=self.fraction, reserve_gb=self.reserve)
            if self.estimate > budget:
                reason = f"admission requires {self.estimate:.2f} GiB but safe memory budget is {budget:.2f} GiB"
        if reason:
            self._failure = reason
            self._telemetry.update(status="resource_limit", reason=reason)
        self._write()
        return reason

    def check(self) -> None:
        """Synchronous check between expensive tasks; meaningful only in the owner PID."""
        if os.getpid() != self.owner_pid:
            return
        with self._mutex:
            try:
                reason = self._failure or self._sample()
            except Exception as exc:
                reason = self._failure or f"resource monitoring failed: {exc}"
                self._failure = reason
                self._telemetry.update(status="resource_limit", reason=reason)
        if reason:
            raise ResourceLimitExceeded(reason)

    def _signal_handler(self, _signum, _frame):
        if self._active and os.getpid() == self.owner_pid and self._failure:
            raise ResourceLimitExceeded(self._failure)

    def _watch(self) -> None:
        while not self._stop.wait(self.poll):
            with self._mutex:
                if not self._active:
                    return
                try:
                    reason = self._sample()
                except Exception as exc:
                    reason = f"resource monitoring failed: {exc}"
                    self._failure = reason
                    self._telemetry.update(status="resource_limit", reason=reason)
            if reason:
                self._stop_descendants()
                with self._mutex:
                    if self._active and not self._stop.is_set():
                        os.kill(self.owner_pid, _SIGNAL)
                return

    def _signal_process(self, process: _Process, sig: int) -> None:
        if process.pid == self.owner_pid:
            return
        descriptor = None
        try:
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                descriptor = os.pidfd_open(process.pid)
            current = _process(process.pid)
            if current is None or current.start != process.start or current.state == "Z":
                return
            if descriptor is not None:
                signal.pidfd_send_signal(descriptor, sig)
            else:
                os.kill(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def stop_descendants(self) -> None:
        """Capture and stop owned descendants before executor worker teardown.

        Call this while workers are still alive so solver subprocesses created
        after the last watchdog sample can be identified through their parents.
        Repeated calls are harmless; preexisting children remain excluded.
        """
        if self._owns_tree and os.getpid() == self.owner_pid:
            self._stop_descendants()

    def _stop_descendants(self) -> None:
        if os.getpid() != self.owner_pid:
            return
        with self._shutdown_mutex:
            deadline = time.monotonic() + 1.0
            signalled = set()
            while True:
                table = _processes()
                with self._mutex:
                    self._known.update({p.pid: p for p in _descendants(self.owner_pid, table, self._baseline)})
                    alive = [p for pid, old in self._known.items() if (p := table.get(pid)) is not None and p.start == old.start and p.state != "Z"]
                if not alive:
                    return
                for process in reversed(alive):
                    identity = (process.pid, process.start)
                    if identity not in signalled:
                        self._signal_process(process, signal.SIGTERM)
                        signalled.add(identity)
                if time.monotonic() >= deadline:
                    for process in reversed(alive):
                        self._signal_process(process, signal.SIGKILL)
                    return
                self._stop.wait(0.05) if not self._stop.is_set() else time.sleep(0.05)

    def _start(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("a guarded run must start in the main thread")
        path = _lock_path()
        self._fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        metadata = os.fstat(self._fd)
        if metadata.st_uid != os.getuid() or not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"unsafe guard lock path: {path}")
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunAlreadyActive(f"Another guarded national run for user {os.getuid()} is active ({path}); wait for it to finish before launching another.") from exc
        os.ftruncate(self._fd, 0)
        os.write(self._fd, f"pid={self.owner_pid}\n".encode())
        table = _processes()
        self._baseline = {(p.pid, p.start) for p in _descendants(self.owner_pid, table, set())}
        self._owns_tree = True
        if self._baseline:
            self._telemetry.update(subreaper_enabled=False, subreaper_reason="preexisting descendants; orphan adoption left unchanged to preserve ownership boundaries")
        else:
            try:
                previous = _subreaper()
                _subreaper(1)
            except OSError as exc:
                raise RuntimeError("cannot establish process-local orphan ownership for guarded run") from exc
            self._subreaper_previous = previous
            self._telemetry["subreaper_enabled"] = True
        with self._mutex:
            reason = self._sample(admission=True)
            if reason:
                raise ResourceLimitExceeded(reason)
            self._telemetry["status"] = "running"
        self._old_handler = signal.signal(_SIGNAL, self._signal_handler)
        self._active = True
        self._thread = threading.Thread(target=self._watch, name="integrated-memory-watchdog", daemon=True)
        self._thread.start()

    def _close(self, error: BaseException | None) -> None:
        if os.getpid() != self.owner_pid:
            return
        # Disable the handled signal before waiting on a sampler-held mutex, so
        # a pending watchdog notification cannot interrupt cleanup itself.
        self._active = False
        with self._mutex:
            self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=5)
            if self._owns_tree and (error is not None or self._failure):
                self._stop_descendants()
            with self._mutex:
                self._telemetry["status"] = "resource_limit" if self._failure else ("interrupted" if isinstance(error, KeyboardInterrupt) else "failed" if error else "completed")
                self._telemetry["finished_at_unix"] = time.time()
                try:
                    self._write()
                except OSError:
                    # A full disk must not replace a fatal resource/interrupt
                    # signal with an Exception a per-case handler could swallow.
                    if error is None and self._failure is None:
                        raise
        finally:
            try:
                if self._old_handler is not None:
                    # Ignore clears pending instances after the watchdog has stopped.
                    signal.signal(_SIGNAL, signal.SIG_IGN)
                    signal.signal(_SIGNAL, self._old_handler)
                if self._subreaper_previous is not None:
                    _subreaper(self._subreaper_previous)
            finally:
                if self._fd is not None:
                    os.close(self._fd)
                    self._fd = None


def current_guard() -> MemoryGuard | None:
    return _ACTIVE if _ACTIVE is not None and _ACTIVE.owner_pid == os.getpid() else None


def process_tree_rss_gb() -> float:
    """Current guarded-tree RSS, or the calling process and descendants if unguarded."""
    guard = current_guard()
    if guard is not None:
        guard.check()
        with guard._mutex:
            return float(guard._telemetry["current_tree_rss_gb"])
    owner_pid = os.getpid()
    table = _processes()
    owner = table.get(owner_pid)
    if owner is None:
        raise ValueError("current process-tree memory cannot be inspected")
    return owner.rss_gb + sum(p.rss_gb for p in _descendants(owner_pid, table, set()))


@contextmanager
def run_guard(settings: dict, output_dir: Path | None = None):
    """Own one machine guard per PID, reusing it through nested CLI/library calls."""
    global _ACTIVE
    existing = current_guard()
    if existing is not None:
        if output_dir is not None:
            existing.set_output_dir(output_dir)
        existing.check()
        yield existing
        return
    if settings.get("run_memory_gb") is None:
        yield None
        return
    guard = MemoryGuard(settings)
    error = None
    try:
        guard._start()
        _ACTIVE = guard
        if output_dir is not None:
            guard.set_output_dir(output_dir)
        yield guard
        guard.check()
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            guard._close(error)
        finally:
            _ACTIVE = None


def _after_fork() -> None:
    global _ACTIVE
    inherited = _ACTIVE
    if inherited is not None and inherited._fd is not None:
        os.close(inherited._fd)
        if inherited._old_handler is not None:
            signal.signal(_SIGNAL, inherited._old_handler)
    _ACTIVE = None


os.register_at_fork(after_in_child=_after_fork)
