"""Offline regressions for PJM's failed-response retry path."""
import datetime as dt
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests


@pytest.fixture
def fetcher(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/fetch_pjm_dm2_zonal_da_lmp.py"
    spec = importlib.util.spec_from_file_location("fetch_pjm_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return module


def response(status, items=()):
    return SimpleNamespace(
        status_code=status, text="service unavailable",
        json=lambda: {"items": list(items), "totalRows": len(items)},
    )


@pytest.mark.parametrize("status", [429, 503])
def test_http_failure_can_retry_to_success(fetcher, monkeypatch, status):
    replies = iter([
        response(status),
        response(200, [{"pnode_name": "TEST ZONE", "total_lmp_da": 42.0}]),
    ])
    monkeypatch.setattr(fetcher.requests, "get", lambda *a, **k: next(replies))
    messages = []

    result = fetcher._fetch_window(
        "test-key", dt.date(2024, 1, 15), dt.date(2024, 1, 31), "ZONE", 0, messages.append,
    )

    assert result.to_dict("records") == [{"pnode_name": "TEST ZONE", "total_lmp_da": 42.0}]
    assert any(str(status) in message and "2024-01" in message for message in messages)
    assert all("test-key" not in message for message in messages)


def test_exhausted_http_retries_report_failure(fetcher, monkeypatch):
    monkeypatch.setattr(fetcher.requests, "get", lambda *a, **k: response(503))

    with pytest.raises(RuntimeError, match="PJM DM2 failed.*HTTP 503"):
        fetcher._fetch_window(
            "test-key", dt.date(2024, 1, 1), dt.date(2024, 1, 31), "ZONE", 0, lambda _: None,
        )


def test_transport_failure_does_not_return_an_empty_success(fetcher, monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout("offline timeout")

    monkeypatch.setattr(fetcher.requests, "get", timeout)
    with pytest.raises(requests.Timeout, match="offline timeout"):
        fetcher._fetch_window(
            "test-key", dt.date(2024, 1, 1), dt.date(2024, 1, 31), "ZONE", 0, lambda _: None,
        )
