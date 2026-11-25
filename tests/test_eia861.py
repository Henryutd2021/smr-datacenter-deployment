"""Tests for the EIA-861 industrial retail price proxy used for non-ISO sites."""
from pathlib import Path

import pytest

from smr_dc_learning.data import eia861

ZIP = Path(__file__).resolve().parents[1] / "data/raw/eia861/f8612024.zip"
pytestmark = pytest.mark.skipif(not ZIP.exists(), reason="EIA-861 archive not downloaded")


@pytest.fixture(scope="module")
def table():
    return eia861.industrial_prices(ZIP)


def test_utility_state_rows_have_prices_in_usd_per_mwh(table):
    ga = table[(table.state == "GA") & table.utility_name.str.contains("Georgia Power", case=False)]
    assert len(ga) == 1
    assert 50 < ga.industrial_usd_per_mwh.iloc[0] < 120
    assert {"utility_name", "state", "ba_code", "industrial_usd_per_mwh", "industrial_mwh"} <= set(table.columns)


def test_state_averages_are_sales_weighted(table):
    st = eia861.state_industrial_prices(table)
    assert 50 < st["VA"] < 120 and 40 < st["TX"] < 90 and st["CA"] > 150


def test_match_hifld_name_falls_back_to_state_average(table):
    p, how = eia861.price_for_utility("GEORGIA POWER CO", "GA", table)
    assert how == "utility" and 50 < p < 120
    p2, how2 = eia861.price_for_utility("SOME UNKNOWN COOP", "GA", table)
    assert how2 == "state" and 40 < p2 < 150
