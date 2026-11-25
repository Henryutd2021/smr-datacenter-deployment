"""Tests for building the price contract from ISO-native zonal downloads."""
from pathlib import Path

import numpy as np
import pytest

from smr_dc_learning.data import lmp

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "data/raw/lmp_native"
NYISO = NATIVE / "nyiso_da_zonal_2024.parquet"
ERCOT = NATIVE / "ercot/DAMLZHBSPP_2024.zip"


@pytest.mark.skipif(not NYISO.exists(), reason="native NYISO parquet not fetched")
def test_native_parquet_becomes_8760_series_per_zone():
    df = lmp.contract_from_native_parquet(NYISO)
    assert set(df.columns) == set(lmp.COLUMNS)
    n = df.groupby(["series_id", "year"]).size()
    assert (n == 8760).all()
    assert "NYISO:N.Y.C." in set(df.series_id) and "NYISO:LONGIL" in set(df.series_id)


@pytest.mark.skipif(not ERCOT.exists(), reason="ERCOT DAM archive not downloaded")
def test_ercot_archive_parses_to_load_zones_and_hubs():
    df = lmp.contract_from_ercot_dam_archive(ERCOT)
    ids = set(df.series_id)
    assert {"ERCOT:LZ_HOUSTON", "ERCOT:LZ_NORTH", "ERCOT:LZ_AEN", "ERCOT:HB_HUBAVG"} <= ids
    n = df.groupby(["series_id", "year"]).size()
    assert (n == 8760).all()
    x = df[df.series_id == "ERCOT:LZ_NORTH"].price_usd_per_mwh
    assert 15 < x.mean() < 60 and np.isfinite(x).all()


@pytest.mark.skipif(not NYISO.exists(), reason="native NYISO parquet not fetched")
def test_merge_contracts_prefers_native_over_sibling_for_duplicate_series(tmp_path):
    a = lmp.contract_from_native_parquet(NYISO)
    b = a.copy(); b["price_usd_per_mwh"] = b["price_usd_per_mwh"] + 100.0
    merged = lmp.merge_contracts([b, a], sources=["sibling", "native"], priority=["native", "sibling"])
    row = merged[(merged.series_id == "NYISO:N.Y.C.") & (merged.year == 2024) & (merged.hour == 0)]
    assert len(row) == 1 and row.price_usd_per_mwh.iloc[0] == pytest.approx(a[(a.series_id == "NYISO:N.Y.C.") & (a.hour == 0)].price_usd_per_mwh.iloc[0])
