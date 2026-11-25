"""Cost-source identity must describe the column actually read, without moving the cost anchor."""
from pathlib import Path

import pytest

from smr_dc_learning.learning import designs, inl_workbook, lr_workbook

ROOT = Path(__file__).resolve().parents[1]
INL = ROOT / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"
LR = ROOT / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx"


def test_total_and_split_metadata_follow_their_actual_workbook_columns():
    totals = inl_workbook.list_designs(INL, channel="total").set_index("block_id").loc[100]
    split = inl_workbook.list_designs(INL, sheet=inl_workbook.MAPPED, channel="factory").set_index("block_id").loc[100]
    assert (totals.deployment, totals.n_units, totals.mwe_per_unit) == ("NOAK", 6, 77)
    assert (split.deployment, split.n_units, split.mwe_per_unit) == ("FOAK", 12, 74)
    assert totals.metadata_column == "CZ"
    assert split.metadata_column == "CW"
    assert totals.metadata_sheet == inl_workbook.PROCESSED
    assert split.metadata_sheet == inl_workbook.MAPPED


def test_cost_set_discloses_mixed_reference_and_retains_explicit_foak_anchor():
    cs = designs.build_design_component_set("ipwr77", LR, INL)
    assert cs.meta["totals_block"]["deployment"] == "NOAK"
    assert cs.meta["totals_block"]["metadata_channel"] == "total"
    assert cs.meta["split_block"]["deployment"] == "FOAK"
    assert cs.meta["split_block"]["metadata_sheet"] == inl_workbook.MAPPED
    assert cs.meta["cost_reference_basis"] == "noak_account_weights_foak_channel_proxy_external_foak_anchor"
    assert cs.total_c1() == pytest.approx(10000.0)


@pytest.mark.parametrize("channel", ["low", "base", "high"])
@pytest.mark.parametrize("bad", [None, "not a number", float("inf")])
def test_required_learning_rate_is_not_silently_replaced_by_zero(monkeypatch, channel, bad):
    original = lr_workbook._frame
    frame = original(LR, lr_workbook.MASTER_SHEET, "target_id")
    frame[f"LR {channel} (rec.)"] = frame[f"LR {channel} (rec.)"].astype(object)
    frame.loc[0, f"LR {channel} (rec.)"] = bad
    monkeypatch.setattr(lr_workbook, "_frame", lambda *args, **kwargs: frame)
    with pytest.raises(ValueError, match="invalid required learning rate"):
        lr_workbook.load_master_table(LR)


def test_valid_zero_learning_rates_keep_their_explicit_meaning():
    master = lr_workbook.load_master_table(LR)
    assert not master[["lr_low", "lr_base", "lr_high"]].isna().any().any()
    assert (master.loc[master.tier.eq("D"), "lr_base"] == 0).all()


def test_published_design_table_keeps_total_and_split_source_labels():
    row = designs.design_cost_table(LR, INL).iloc[0]
    assert row.totals_deployment == "NOAK" and row.totals_n_units == 6
    assert row.split_deployment == "FOAK" and row.split_n_units == 12
    assert row.totals_column == "CZ" and row.split_column == "CW"
