"""Tests for the data-center delivered electricity-price adders."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from smr_dc_learning.integrated import price_stack as ps


def cfg():
    return ps.PriceStackConfig(
        delivery_adder_usd_per_mwh={"default": 20.0, "VA": 30.0, "TX": 10.0},
        capacity_adder_usd_per_mw_day={"PJM": 329.17, "ISONE": 118.0, "default": 0.0},
        capacity_load_factor=0.9,
    )


def site(**kw):
    base = dict(site_id="s", state_abb="VA", iso="PJM", tier="H", avg_mw=100.0)
    base.update(kw)
    return pd.Series(base)


def test_flat_adders_sum_delivery_and_capacity():
    a = ps.flat_adder(site(), cfg())
    cap = 329.17 * 365 / (8760 * 0.9)
    assert a["delivery"] == 30.0 and a["capacity"] == pytest.approx(cap)
    assert a["total"] == pytest.approx(30.0 + cap)


def test_default_keys_apply_when_state_or_iso_missing():
    a = ps.flat_adder(site(state_abb="GA", iso="NONISO_SE", tier="R"), cfg())
    assert a["delivery"] == 20.0 and a["capacity"] == 0.0


def test_an_iso_delivery_adder_applies_only_inside_that_iso():
    """ERCOT's 4CP transmission charge is an ERCOT tariff: Texas loads in SPP or MISO pay the default adder."""
    stack = ps.PriceStackConfig(delivery_adder_usd_per_mwh={"default": 8.0, "ERCOT": 8.23, "VA": 9.0})
    assert ps.flat_adder(site(state_abb="TX", iso="ERCOT"), stack)["delivery"] == 8.23
    assert ps.flat_adder(site(state_abb="TX", iso="SPP"), stack)["delivery"] == 8.0
    assert ps.flat_adder(site(state_abb="TX", iso="MISO"), stack)["delivery"] == 8.0
    assert ps.flat_adder(site(state_abb="VA", iso="PJM"), stack)["delivery"] == 9.0


def test_configured_ercot_adder_is_the_2025_4cp_rate_in_2024_dollars():
    """66.76 USD/kW-yr (ERCOT transmission rate in force in early 2025) at load factor 0.9, deflated to 2024 USD."""
    root = Path(__file__).resolve().parents[1]
    layer = yaml.safe_load(open(root / "config/data_layer.yaml"))["price_stack"]
    index = yaml.safe_load(open(root / "config/integrated/base.yaml"))["price_index"]
    adders = layer["delivery_adder_usd_per_mwh"]
    assert layer["dollar_year"] == 2024 and "TX" not in adders
    assert adders["ERCOT"] == pytest.approx(66.76 * 1000 / (8760 * 0.9) * index[2024] / index[2025], abs=0.005)


def test_adders_convert_to_the_cost_basis_by_their_own_dollar_years():
    """Delivery adders carry dollar_year; a capacity price is nominal over its June-May delivery."""
    index = {2023: 98.0, 2024: 100.0, 2025: 102.0, 2026: 104.0, 2027: 106.0}
    auctions = {"PJM": {2023: 30.0, 2024: 20.0, 2025: 250.0, 2026: 300.0}}
    cases = {"recent": {"PJM": {"delivery_years": [2025, 2026]}},
             "calendar": {"PJM": {"calendar_year": 2024}},
             "uncapped": {"PJM": {"delivery_years": [2026], "usd_per_mw_day": {2026: 500.0}}}}
    stack = ps.PriceStackConfig(delivery_adder_usd_per_mwh={"default": 8.0}, dollar_year=2023,
                                capacity_auction_usd_per_mw_day=auctions,
                                capacity_price_cases=cases)

    def pjm(case):
        out = stack.in_dollars_of(2024, index, capacity_case=case)
        return out.capacity_adder_usd_per_mw_day["PJM"]

    out = stack.in_dollars_of(2024, index, capacity_case="recent")
    level = {y: 7 / 12 * index[y] + 5 / 12 * index[y + 1] for y in (2025, 2026)}
    assert out.delivery_adder_usd_per_mwh["default"] == pytest.approx(8.0 * 100.0 / 98.0)
    recent = (250.0 * 100 / level[2025] + 300.0 * 100 / level[2026]) / 2
    assert out.capacity_adder_usd_per_mw_day["PJM"] == pytest.approx(recent)
    assert out.capacity_adder_usd_per_mw_day["default"] == 0.0 and out.dollar_year == 2024
    # Calendar 2024: five months at the 2023/24 price and seven at the 2024/25 price, paid in 2024.
    assert pjm("calendar") == pytest.approx((5 * 30 + 7 * 20) / 12)
    assert pjm("uncapped") == pytest.approx(500.0 * 100 / level[2026])
    with pytest.raises(ValueError, match="capacity price case is required"):
        stack.in_dollars_of(2024, index)
    with pytest.raises(ValueError, match="unknown capacity price case"):
        stack.in_dollars_of(2024, index, capacity_case="other")
    late = ps.PriceStackConfig(dollar_year=2024,
                               capacity_auction_usd_per_mw_day={"PJM": {2027: 1.0}},
                               capacity_price_cases={"late": {"PJM": {"delivery_years": [2027]}}})
    with pytest.raises(ValueError, match="price_index has no 2028"):
        late.in_dollars_of(2024, index, capacity_case="late")
    undated = ps.PriceStackConfig(capacity_adder_usd_per_mw_day={"PJM": 300.0})
    with pytest.raises(ValueError, match="dollar_year is required"):
        undated.in_dollars_of(2024, index)


def test_capacity_case_swap_changes_only_the_capacity_adder_of_lmp_rows():
    index = {2024: 100.0, 2025: 100.0, 2026: 100.0}
    stack = ps.PriceStackConfig(
        dollar_year=2024, capacity_auction_usd_per_mw_day={"PJM": {2024: 21.6, 2025: 216.0}},
        capacity_price_cases={"low": {"PJM": {"delivery_years": [2024]}},
                              "high": {"PJM": {"delivery_years": [2025]}}})
    frame = pd.DataFrame(dict(
        cluster_id=["a", "b", "c"], iso=["PJM", "MISO", "NONISO_SE"],
        outside_price_basis=["lmp_plus_adders", "lmp_plus_adders", "retail_eia861"],
        capacity_adder_usd_per_mwh=[1.0, 0.0, 0.0], outside_price_usd_per_mwh=[41.0, 38.0, 70.0],
        capacity_price_case=["low", "low", "low"]))
    out = ps.with_capacity_case(frame, stack, "high", basis_year=2024, price_index=index)
    assert out.capacity_adder_usd_per_mwh.tolist() == pytest.approx([10.0, 0.0, 0.0])
    assert out.outside_price_usd_per_mwh.tolist() == pytest.approx([50.0, 38.0, 70.0])
    assert set(out.capacity_price_case) == {"high"}
    assert frame.outside_price_usd_per_mwh.iloc[0] == 41.0
