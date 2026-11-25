"""Offline chunk-failure and resume tests using real temporary parquet files."""
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests


@pytest.fixture
def fetcher(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/fetch_native_zonal_da_lmp.py"
    spec = importlib.util.spec_from_file_location("fetch_native_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RAW", tmp_path / "raw")
    monkeypatch.setattr(module, "PROV", tmp_path / "provenance")
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    monkeypatch.setattr(module, "_chunks", lambda year, days: iter([
        (dt.date(2024, 1, 1), dt.date(2024, 2, 1)),
        (dt.date(2024, 2, 1), dt.date(2024, 3, 1)),
    ]))
    return module


def install_client(monkeypatch, get_lmp):
    client = SimpleNamespace(get_lmp=get_lmp)
    monkeypatch.setitem(sys.modules, "gridstatus", SimpleNamespace(
        NYISO=lambda: client, Markets=SimpleNamespace(DAY_AHEAD_HOURLY="DAY_AHEAD_HOURLY"),
    ))


def source_row(date, price):
    return pd.DataFrame({
        "Location": ["TEST ZONE"], "Location Type": ["Zone"],
        "Interval Start": [date + "T00:00:00Z"], "LMP": [price],
        "Energy": [price - 2.0], "Congestion": [1.0], "Loss": [1.0],
    })


def test_partial_download_is_not_published_and_restart_preserves_success(fetcher, monkeypatch):
    def partial(date, **kwargs):
        if date == "2024-02-01":
            raise requests.HTTPError("offline HTTP 503")
        return source_row(date, 10.0)

    install_client(monkeypatch, partial)
    final = fetcher.RAW / "nyiso_da_zonal_2024.parquet"
    provenance = fetcher.PROV / "lmp_native_fetch_log.jsonl"
    with pytest.raises(RuntimeError, match="incomplete|failed|missing"):
        fetcher.fetch_iso_year("NYISO", 2024, 0, lambda _: None)
    assert not final.exists()
    assert not provenance.exists()
    first = fetcher.RAW / "nyiso/nyiso_da_2024_2024-01-01.parquet"
    original = first.read_bytes()

    def resume(date, **kwargs):
        if date != "2024-02-01":
            raise AssertionError("successful chunk must be reused")
        return source_row(date, 20.0)

    install_client(monkeypatch, resume)
    assert fetcher.fetch_iso_year("NYISO", 2024, 0, lambda _: None) == final
    assert first.read_bytes() == original
    result = pd.read_parquet(final)
    assert result.lmp.tolist() == [10.0, 20.0]
    assert result.iso.tolist() == ["NYISO", "NYISO"]
    records = [json.loads(line) for line in provenance.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["rows"] == 2


def test_temporary_http_failure_then_success_publishes_once(fetcher, monkeypatch):
    failed = False

    def recover(date, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise requests.Timeout("offline transient timeout")
        return source_row(date, 30.0)

    install_client(monkeypatch, recover)
    final = fetcher.fetch_iso_year("NYISO", 2024, 0, lambda _: None)
    assert pd.read_parquet(final).lmp.tolist() == [30.0, 30.0]
    assert len((fetcher.PROV / "lmp_native_fetch_log.jsonl").read_text().splitlines()) == 1


def test_existing_final_is_preserved_without_network(fetcher, monkeypatch):
    def unexpected_fetch(**kwargs):
        raise AssertionError("existing final must not trigger retrieval")

    install_client(monkeypatch, unexpected_fetch)
    final = fetcher.RAW / "nyiso_da_zonal_2024.parquet"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"existing final is outside this repair's validation scope")
    original = final.read_bytes()

    assert fetcher.fetch_iso_year("NYISO", 2024, 0, lambda _: None) == final
    assert final.read_bytes() == original
    assert not fetcher.PROV.exists()


def test_all_chunks_fail_without_creating_final_or_provenance(fetcher, monkeypatch):
    def fail(**kwargs):
        raise requests.HTTPError("offline HTTP 503")

    install_client(monkeypatch, fail)
    with pytest.raises(RuntimeError):
        fetcher.fetch_iso_year("NYISO", 2024, 0, lambda _: None)
    assert not list(fetcher.RAW.glob("*.parquet"))
    assert not fetcher.PROV.exists()


@pytest.mark.parametrize("fail_nyiso", [False, True], ids=["all_success", "failure_then_success"])
def test_main_reports_failures_and_retains_other_iso_outputs(fetcher, monkeypatch, fail_nyiso):
    def nyiso(date, **kwargs):
        if fail_nyiso:
            raise requests.HTTPError("offline HTTP 503")
        return source_row(date, 10.0)

    install_client(monkeypatch, nyiso)
    monkeypatch.setattr(
        sys.modules["gridstatus"], "CAISO",
        lambda: SimpleNamespace(get_lmp=lambda date, **kwargs: source_row(date, 20.0)),
        raising=False,
    )
    monkeypatch.setattr(sys, "argv", [
        "fetch_native_zonal_da_lmp.py", "--isos", "NYISO,CAISO", "--years", "2024", "--sleep", "0",
    ])

    if fail_nyiso:
        with pytest.raises(SystemExit) as exc:
            fetcher.main()
        assert exc.value.code == 1
    else:
        assert fetcher.main() is None

    result = pd.read_parquet(fetcher.RAW / "caiso_da_zonal_2024.parquet")
    assert result.lmp.tolist() == [20.0, 20.0]
    assert result.iso.tolist() == ["CAISO", "CAISO"]
    log = (fetcher.RAW / "fetch.log").read_text()
    assert "CAISO 2024: DONE" in log
    records = [
        json.loads(line)
        for line in (fetcher.PROV / "lmp_native_fetch_log.jsonl").read_text().splitlines()
    ]
    if fail_nyiso:
        assert not (fetcher.RAW / "nyiso_da_zonal_2024.parquet").exists()
        assert "NYISO 2024: FAILED" in log
        assert "offline HTTP 503" in log
        assert [record["iso"] for record in records] == ["CAISO"]
    else:
        assert pd.read_parquet(fetcher.RAW / "nyiso_da_zonal_2024.parquet").lmp.tolist() == [10.0, 10.0]
        assert "FAILED" not in log
        assert [record["iso"] for record in records] == ["NYISO", "CAISO"]
