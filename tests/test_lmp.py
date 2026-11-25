"""Tests for the hourly price data contract."""
from pathlib import Path

import numpy as np
import pytest

from smr_dc_learning.data import lmp

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/raw/lmp_reference/gridstatus_representative_da_lmp_2022_2025.parquet"
OUT = ROOT / "data/processed/price_series_hourly.parquet"

pytestmark = pytest.mark.skipif(not REFERENCE.exists(), reason="reference parquet not available")


@pytest.fixture(scope="module")
def contract(tmp_path_factory):
    out = tmp_path_factory.mktemp("lmp") / "price_series_hourly.parquet"
    return lmp.build_contract_from_representative_parquet(REFERENCE, out)


def test_contract_has_8760_hours_per_series_year(contract):
    n = contract.groupby(["series_id", "year"]).size()
    assert (n == 8760).all()
    assert contract.columns.tolist() == ["series_id", "iso", "location", "year", "hour", "timestamp_utc", "price_usd_per_mwh"]


def test_series_ids_follow_iso_location_convention(contract):
    assert "PJM:DOMINION HUB" in set(contract.series_id)
    assert contract.price_usd_per_mwh.isna().sum() == 0


def test_load_price_series_returns_float_array(contract, tmp_path):
    path = tmp_path / "c.parquet"
    contract.to_parquet(path)
    x = lmp.load_price_series(path, "PJM:DOMINION HUB", 2024)
    assert isinstance(x, np.ndarray) and x.shape == (8760,) and x.dtype == float
    assert 20 < x.mean() < 80
