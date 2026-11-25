"""Loader tests for the INL/RPT-24-77048 Rev.1 GN-COA cost workbook."""
from pathlib import Path

import pytest

from smr_dc_learning.learning import inl_workbook as inl

WB = Path(__file__).resolve().parents[1] / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"


def test_list_designs_returns_all_cost_blocks_with_metadata():
    designs = inl.list_designs(WB)
    assert len(designs) == 50
    smbwr = designs[(designs.reactor_name == "SMBWR") & (designs.deployment == "FOAK")].iloc[0]
    assert smbwr.mwe_per_unit == 290 and smbwr.dollar_year == 2023 and smbwr.n_units == 1
    assert "block_id" in designs.columns


def test_account_costs_are_usd_per_kwe_2022_at_level_2():
    designs = inl.list_designs(WB)
    bid = designs[(designs.reactor_name == "SMBWR") & (designs.deployment == "FOAK")].block_id.iloc[0]
    acc = inl.account_costs(WB, bid)
    by = acc.set_index("gn")["total_usd_per_kwe"]
    assert by[22] == pytest.approx(556.260384, rel=1e-6)
    assert by[29] == pytest.approx(720.261837, rel=1e-6)
    assert set(acc.columns) >= {"gn", "account", "level1", "total_usd_per_kwe"}
    # L1 group 30 (indirect services) carries 1076.13 $/kWe with no L2 breakdown for this design:
    # the loader must surface it as a residual row so that the account sum equals the L1 sum (5050.42).
    resid = acc[acc.is_residual]
    assert resid.gn.tolist() == [30]
    assert resid.total_usd_per_kwe.iloc[0] == pytest.approx(1076.132787, rel=1e-6)
    assert acc["total_usd_per_kwe"].sum() == pytest.approx(5050.42, abs=0.1)


def test_account_costs_have_no_residual_when_l2_rows_are_complete():
    designs = inl.list_designs(WB)
    bid = designs[(designs.reactor_name == "NuScale SMR")].block_id.iloc[0]
    acc = inl.account_costs(WB, bid)
    assert not acc.is_residual.any()
    assert acc.set_index("gn").total_usd_per_kwe[31] == pytest.approx(381.680581, rel=1e-6)


def test_channel_fractions_from_mapped_l3_rows_for_smbwr():
    designs = inl.list_designs(WB)
    bid = designs[(designs.reactor_name == "SMBWR") & (designs.deployment == "FOAK")].block_id.iloc[0]
    fr = inl.channel_fractions(WB, bid).set_index("gn")
    assert fr.loc[22, "factory"] > 0.7 and fr.loc[22, "site_material"] < 0.1
    assert fr.loc[21, "site_labor"] > fr.loc[21, "factory"]
    assert (fr[["factory", "site_labor", "site_material"]].sum(axis=1) - 1.0).abs().max() < 1e-9
    assert {21, 22, 23, 24, 26} <= set(fr.index)


def test_channel_fractions_empty_when_design_has_no_split():
    designs = inl.list_designs(WB)
    bid = designs[(designs.reactor_name == "VHTGR")].block_id.iloc[0]
    assert inl.channel_fractions(WB, bid).empty
