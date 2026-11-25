"""Construction cash is comparable across technologies without changing decisions."""
import pandas as pd
import pytest

from smr_dc_learning.integrated import finance, ledgers
from smr_dc_learning.integrated.summaries import policy_summary
from tests.test_integrated_ledger_repairs import fixture, add_batch, add_contract


def test_late_order_reports_paid_and_remaining_construction_separately():
    records, data = fixture(years=2)
    add_batch(records, order=2031, cod=2035, delivery=2035, retire=2039)
    result = ledgers.build_ledgers(records, data, "late")
    schedule = result["smr_construction_cash_schedule"]
    assert schedule.cash_year.tolist() == [2031, 2032, 2033, 2034]
    assert schedule.construction_cash_usd.tolist() == pytest.approx([250_000.] * 4)
    assert schedule.in_executed_period.tolist() == [True, False, False, False]
    assert schedule.construction_cash_pv_usd.tolist() == pytest.approx(
        [250_000 / 1.1 ** i for i in [1, 2, 3, 4]])
    coalition = result["coalition_ledger"]
    assert coalition.smr_capital_resource_usd.sum() == 0.
    assert coalition.smr_construction_cash_usd.sum() == 250_000.
    assert (coalition.resource_cost_capital_cash_basis_usd - coalition.resource_cost_usd).sum() == 250_000.
    head = ledgers.headline(result, data)
    assert head["smr_construction_committed_cash_busd"] == pytest.approx(.001)
    assert head["smr_construction_beyond_horizon_cash_busd"] == pytest.approx(.00075)
    assert head["resource_cost_capital_cash_basis_busd"] == pytest.approx(.00025)
    assert head["capital_cash_cost_scope"] == "executed_simulation_period_no_terminal_asset_value"


@pytest.mark.parametrize("profile, amounts", [
    ("level", [500_000., 500_000.]),
    ("front", [2_000_000. / 3, 1_000_000. / 3]),
    ("back", [1_000_000. / 3, 2_000_000. / 3]),
])
def test_cash_timing_reconciles_to_existing_finance_and_no_contract_double_count(profile, amounts):
    records, data = fixture(years=6, ptc=0., premium=0.)
    data.params.cfg["spend_profile"] = profile
    batch = add_batch(records, cod=2032, retire=2036)
    add_contract(records, contract_id="a", edge="physical")
    add_contract(records, contract_id="b", edge="physical", cluster="b")
    result = ledgers.build_ledgers(records, data, "full")
    schedule = result["smr_construction_cash_schedule"]
    assert schedule.construction_cash_usd.tolist() == pytest.approx(amounts)
    spec = ledgers._capital_spec(batch, data).resource_view(data.params.social_rate)
    # Existing finance discounts construction at year start, operating annuities at year end.
    expected = 2 * spec.capex_usd_per_kw * spec.cap_mw * 1000 * spec.pv_construction_spend()
    assert schedule.construction_cash_pv_usd.sum() == pytest.approx(expected)
    coalition = result["coalition_ledger"]
    assert coalition.resource_cost_capital_cash_basis_pv_usd.sum() == pytest.approx(coalition.resource_cost_pv_usd.sum())


def test_cash_view_keeps_network_and_bridge_once_and_does_not_subtract_tax_transfers():
    records, data = fixture(years=2)
    add_batch(records, cod=2032, retire=2036, itc=.3, grant=5.)
    records.upgrades = [dict(asset="node", key="node", year_started=2030,
                            year_available=2032, mw=1., cost_usd_per_kw=20.)]
    records.bridge_investments = [dict(asset_id="g", cluster_id="a", technology="grid", kind="grid",
        year_started=2030, year_available=2031, retire_year=2061, mw=1., sunk=False, capital_cost_usd=30_000.)]
    result = ledgers.build_ledgers(records, data, "mixed")
    coalition = result["coalition_ledger"]
    assert coalition.resource_cost_capital_cash_basis_usd.sum() == pytest.approx(1_050_000.)
    assert coalition.resource_cost_capital_cash_basis_pv_usd.sum() == pytest.approx(550_000. + 500_000. / 1.1)
    assert result["smr_construction_cash_schedule"].construction_cash_usd.sum() == 1_000_000.


def test_no_orders_is_zero_and_new_headline_fields_survive_policy_summary():
    records, data = fixture()
    result = ledgers.build_ledgers(records, data, "empty")
    assert result["smr_construction_cash_schedule"].empty
    head = ledgers.headline(result, data)
    assert head["smr_construction_committed_cash_busd"] == 0.
    assert head["resource_cost_capital_cash_basis_busd"] == head["resource_cost_busd"]
    row = policy_summary([dict(result, summary=head, run_id="empty", meta={})]).iloc[0]
    for key in ("resource_cost_capital_cash_basis_busd", "resource_cost_capital_cash_basis_pv_busd",
                "smr_construction_committed_cash_busd", "smr_construction_beyond_horizon_cash_busd",
                "capital_cash_cost_scope", "capital_cash_cost_basis"):
        assert row[key] == head[key]
    # Archived runs lack the new disclosure; absence must not become zero.
    legacy = {k: v for k, v in head.items() if not ("cash_basis" in k or k.startswith(("smr_construction", "capital_cash")))}
    old = policy_summary([dict(result, summary=legacy, run_id="old", meta={})]).iloc[0]
    assert pd.isna(old.resource_cost_capital_cash_basis_busd)
