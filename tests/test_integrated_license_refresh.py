"""Licence horizon checks must reflect elapsed days and renewed files."""

import datetime
import os

import pytest

from smr_dc_learning.integrated import solver as sv


@pytest.fixture
def licence(tmp_path, monkeypatch):
    path = tmp_path / "gurobi.lic"
    fallback = tmp_path / "fallback.lic"
    monkeypatch.setenv("GRB_LICENSE_FILE", str(path))
    original = os.path.expanduser
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(fallback) if p == "~/gurobi.lic" else original(p))
    monkeypatch.setattr(sv, "_LICENSE_HORIZON_CHECKED", {})

    class Clock(datetime.date):
        current = datetime.date(2030, 1, 1)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(datetime, "date", Clock)
    return path, fallback, Clock


def test_cached_horizon_expires_when_calendar_day_changes(licence):
    path, _, clock = licence
    path.write_text("EXPIRATION=2030-01-08\n")
    assert sv.ensure_license_horizon(7) == ("2030-01-08", 7.)
    clock.current += datetime.timedelta(days=1)
    with pytest.raises(RuntimeError, match="6 days left"):
        sv.ensure_license_horizon(7)


def test_cached_horizon_refreshes_for_replacement_even_if_size_and_mtime_match(licence):
    path, _, _ = licence
    path.write_text("EXPIRATION=2030-02-01\n")
    assert sv.ensure_license_horizon(7) == ("2030-02-01", 31.)
    stamp = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_text("EXPIRATION=2030-01-02\n")
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(path)
    with pytest.raises(RuntimeError, match="1 days left"):
        sv.ensure_license_horizon(7)


def test_file_creation_removal_and_environment_path_changes_refresh_horizon(licence, monkeypatch):
    path, fallback, _ = licence
    assert sv.ensure_license_horizon(7) == (None, None)
    fallback.write_text("EXPIRATION=2030-02-01\n")
    assert sv.ensure_license_horizon(7) == ("2030-02-01", 31.)
    path.write_text("EXPIRATION=2030-03-01\n")
    assert sv.ensure_license_horizon(7) == ("2030-03-01", 59.)
    path.unlink()
    assert sv.ensure_license_horizon(7) == ("2030-02-01", 31.)
    other = path.with_name("other.lic")
    other.write_text("EXPIRATION=2030-04-01\n")
    monkeypatch.setenv("GRB_LICENSE_FILE", str(other))
    assert sv.ensure_license_horizon(7) == ("2030-04-01", 90.)


def test_unchanged_licence_is_cached_and_unknown_expiry_keeps_existing_behavior(licence, monkeypatch):
    path, _, _ = licence
    path.write_text("TOKEN=not-a-real-secret\n")
    original = sv.check_license_horizon
    checked = []

    def check(days):
        checked.append(days)
        return original(days)

    monkeypatch.setattr(sv, "check_license_horizon", check)
    assert sv.ensure_license_horizon(7) == (None, None)
    assert sv.ensure_license_horizon(7) == (None, None)
    assert checked == [7.]
    path.write_text("EXPIRATION=unknown\n")
    assert sv.ensure_license_horizon(7) == ("unknown", None)
