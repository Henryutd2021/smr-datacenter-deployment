"""The active IPWR77 component set retains its source accounts and module basis."""
from pathlib import Path

import pytest

from smr_dc_learning.learning import designs

ROOT = Path(__file__).resolve().parents[1]
LR_WB = ROOT / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx"
INL_WB = ROOT / "data/inputs/components/INL-RPT-24-77048-R1.xlsx"


@pytest.fixture(scope="module")
def component_set():
    return designs.build_design_component_set("ipwr77", LR_WB, INL_WB)


def test_ipwr77_component_learning_reduces_factory_and_site_costs(component_set):
    cs = component_set
    assert cs.total_c1() == pytest.approx(10000.0)
    assert 0.05 < cs.factory_share() < 0.9
    eff = cs.effective_learning_rates(n_max=64)
    assert 0.02 < eff["factory"] < 0.12 and 0.0 <= eff["onsite"] < 0.06
    assert cs.factory_cost(7) < cs.factory_cost(1)
    assert cs.onsite_cost(3) <= cs.onsite_cost(1)


def test_ipwr77_uses_mmnc_accounts_anchored_on_module_foak_cost():
    cs = designs.build_design_component_set("ipwr77", LR_WB, INL_WB, calibrate=False)
    assert cs.total_c1() == pytest.approx(10000.0, rel=1e-6)
    assert cs.meta["totals_block"]["reactor_name"] == "MMNC"
    assert cs.meta["split_block"]["reactor_name"] == "MMNC"
    assert cs.meta["foak_dollar_year"] == 2022
    assert cs.get("22.factory_manufacturing").c1 > 0


def test_active_design_is_one_77_mwe_module_with_module_fuel_quantities():
    spec = designs.ARCHETYPES["ipwr77"]
    assert spec.cap_mwe == 77.0 and spec.cap_mwt == 250.0
    assert spec.ops["pack_size"] == 1
    assert spec.ops["fuel_class"] == "leu"
    assert spec.cap_mwe * spec.ops["first_core_thm_per_mwe"] == pytest.approx(9.24)
    assert spec.cap_mwe * spec.ops["reload_thm_per_mwe_yr"] == pytest.approx(1.694)


@pytest.mark.parametrize("removed", [
    "lwr300", "micro20", "htgr80", "sfr345", "sfr75", "paper_ipwr",
])
def test_other_designs_cannot_be_loaded_into_the_active_cost_model(removed):
    with pytest.raises(KeyError):
        designs.build_design_component_set(removed, LR_WB, INL_WB)


def test_ipwr77_uses_conventional_fuel_accounts():
    cs = designs.build_design_component_set("ipwr77", LR_WB, INL_WB, calibrate=False)
    assert cs.get("25.advanced_fuel_manufacturing").c1 == 0.0
    assert cs.get("25.fuel_fabrication").c1 > 0


def test_factory_share_calibration_preserves_foak_total(component_set):
    assert component_set.total_c1() == pytest.approx(10000.0)
    assert component_set.factory_share() == pytest.approx(
        designs.aggregate.vanatta_factory_share(77.0), abs=1e-3)


def test_design_cost_table_has_only_ipwr77():
    tab = designs.design_cost_table(LR_WB, INL_WB)
    assert tab.archetype.tolist() == ["ipwr77"]
    assert tab.cap_mwe.tolist() == [77.0]
    assert {"foak_usd_per_kwe", "factory_share", "factory_share_eq7",
            "lr_factory", "lr_onsite", "lr_system"} <= set(tab.columns)
