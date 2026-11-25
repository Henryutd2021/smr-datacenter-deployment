"""Durable state helpers for integrated suite execution."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

_COMPLETION_MARKER = ".completed.json"
_LOCK_FILE = ".suite.lock"


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def stable_hash(value: object) -> str:
    """Return a SHA-256 hash of a canonical JSON representation."""

    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _reject_symlink_components(path: Path) -> None:
    absolute = path if path.is_absolute() else Path.cwd() / path
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise ValueError(f"path must not contain a symlink: {current}")


def _require_real_directory(directory: Path, *, create: bool = False) -> Path:
    directory = Path(directory)
    _reject_symlink_components(directory)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
        _reject_symlink_components(directory)
    try:
        mode = directory.lstat().st_mode
    except OSError as exc:
        raise ValueError(f"directory is unavailable: {directory}") from exc
    if stat.S_ISLNK(mode):
        raise ValueError(f"directory must not be a symlink: {directory}")
    if not stat.S_ISDIR(mode):
        raise ValueError(f"path is not a directory: {directory}")
    return directory


def atomic_json(path: Path, payload: object) -> None:
    """Atomically replace *path* with canonical JSON data."""

    path = Path(path)
    parent = _require_real_directory(path.parent, create=True)
    data = _canonical_json(payload) + b"\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                temporary.unlink()


@contextmanager
def suite_lock(directory: Path) -> Iterator[None]:
    """Hold a nonblocking advisory lock for a suite directory."""

    directory = _require_real_directory(Path(directory), create=True)
    lock_path = directory / _LOCK_FILE
    if lock_path.is_symlink():
        raise ValueError(f"lock file must not be a symlink: {lock_path}")
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _regular_files(directory: Path) -> list[Path]:
    directory = _require_real_directory(directory)
    files: list[Path] = []
    for root, directories, names in os.walk(directory, followlinks=False):
        root_path = Path(root)
        for name in [*directories, *names]:
            candidate = root_path / name
            mode = candidate.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"suite output contains a symlink: {candidate}")
        for name in names:
            candidate = root_path / name
            if candidate.name == _COMPLETION_MARKER and candidate.parent == directory:
                continue
            if stat.S_ISREG(candidate.lstat().st_mode):
                files.append(candidate)
    return sorted(files, key=lambda item: item.relative_to(directory).as_posix())


def file_hashes(directory: Path) -> dict[str, str]:
    """Hash every regular file below *directory*, excluding its completion marker."""

    directory = Path(directory)
    hashes: dict[str, str] = {}
    for path in _regular_files(directory):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    return hashes


def verify_completion(directory: Path, fingerprint: str) -> dict | None:
    """Return the full valid completion marker, or ``None`` for unusable state."""

    directory = Path(directory)
    marker_path = directory / _COMPLETION_MARKER
    try:
        _require_real_directory(directory)
        if marker_path.is_symlink():
            return None
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if not isinstance(marker, dict) or set(marker) != {"fingerprint", "result", "files"}:
            return None
        if marker["fingerprint"] != fingerprint:
            return None
        if not isinstance(marker["result"], dict) or not isinstance(marker["files"], dict):
            return None
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in marker["files"].items()):
            return None
        if file_hashes(directory) != marker["files"]:
            return None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return marker


def write_completion(directory: Path, fingerprint: str, result: dict) -> dict:
    """Hash task outputs and atomically publish their completion marker."""

    directory = _require_real_directory(Path(directory), create=True)
    marker = {
        "fingerprint": fingerprint,
        "result": result,
        "files": file_hashes(directory),
    }
    atomic_json(directory / _COMPLETION_MARKER, marker)
    return marker
