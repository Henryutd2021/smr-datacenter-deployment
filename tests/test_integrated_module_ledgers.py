"""Module-vintage costs must survive batch and annual result aggregation."""

import pytest

from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import ledgers as lg
from smr_dc_learning.integrated import summaries
from tests.test_integrated_ledger_repairs import add_batch, fixture, ledger_row


def module_records():
    records, data = fixture(ptc=0)
    data.params.designs["d"].cap_mwe = 77.0
    for index, (factory, onsite) in enumerate(((20., 30.), (18., 29.), (16., 28.)), 1):
        unit = add_batch(records, packs=1, itc=0.2)
        unit.capex_factory_usd_per_kwe = factory
        unit.capex_onsite_usd_per_kwe = onsite
        unit.national_unit_index = index
    records.annual = [dict(year=2030, design="d", cap_packs=12,
                           requested_packs=3, deployed_packs=3, cumulative_packs=3,
                           capex_factory_usd_per_kwe=20.)]
    return records, data


def test_batch_costs_and_annual_factory_revenue_sum_frozen_module_prices():
    records, data = module_records()
    led = lg.build_ledgers(records, data, "modules")
    batch = led["deployment_by_site_design_year"].iloc[0]
    assert batch.capex_factory_usd_per_kwe == pytest.approx(18.)
    assert batch.capex_onsite_usd_per_kwe == pytest.approx(29.)
    assert batch.modules == 3
    assert batch.mwe == 231
    assert batch.capacity_unit == "reactor_module"
    assert batch.capex_factory_usd == pytest.approx(77_000 * 54)
    assert batch.capex_onsite_usd == pytest.approx(77_000 * 87)
    annual = led["manufacturer_orderbook"].iloc[0]
    assert annual.factory_revenue_usd == pytest.approx(batch.capex_factory_usd)
    assert annual.capex_factory_usd_per_kwe == pytest.approx(18.)
    assert annual.capex_factory_next_usd_per_kwe == 20.
    assert annual.ordered_modules == 3
    assert annual.cap_modules == 12
    assert annual.factory_utilization == pytest.approx(0.25)
    assert annual.ordered_mwe == 231
    assert annual.capacity_unit == "reactor_module"
    deployment = led["deployment_batches"]
    assert deployment.modules.tolist() == [1, 1, 1]
    assert deployment.capex_factory_usd_per_kwe.tolist() == [20., 18., 16.]
    assert deployment.national_unit_index.tolist() == [1, 2, 3]


def test_distinct_module_costs_reconcile_public_support_and_resource_capital():
    records, data = module_records()
    led = lg.build_ledgers(records, data, "finance")
    overnight = 77_000 * (50 + 47 + 44)
    assert led["public_support_schedule"].itc.sum() == pytest.approx(overnight * .2)
    spec = fin.BatchSpec(capex_usd_per_kw=overnight / 231_000,
                         cap_mw=231, construction_years=1, lifetime_years=4,
                         wacc=.05, capacity_factor=.8, fom_usd_per_kw_yr=3,
                         vc_usd_per_mwh=4, itc=.2)
    year = ledger_row(led["coalition_ledger"], year=2031)
    assert year.smr_capital_private_usd == pytest.approx(spec.equivalent_annual_capital())
    assert year.smr_capital_resource_usd == pytest.approx(spec.resource_view(data.params.social_rate).equivalent_annual_capital(net_of_support=False))
    assert year.smr_fom_usd == 231_000 * 3


def test_aggregated_legacy_rows_use_count_weighted_capex_and_summary_modules():
    records, data = module_records()
    records.commitments = records.commitments[:2]
    records.commitments[1].packs = 2
    led = lg.build_ledgers(records, data, "weighted")
    batch = led["deployment_by_site_design_year"].iloc[0]
    assert batch.capex_factory_usd_per_kwe == pytest.approx((20 + 2 * 18) / 3)
    table = summaries.deployment_tables(led)["by_year_design"]
    assert table.modules.tolist() == [3]
    assert table.mwe.tolist() == [231]
    assert table.capacity_unit.tolist() == ["reactor_module"]
    head = lg.headline(led, data, final_year=2034)
    assert head["modules_ordered"] == 3
    assert head["modules_operating_final"] == 3
    assert head["capacity_unit"] == "reactor_module"


def test_empty_module_tables_keep_explicit_count_units():
    records, data = fixture(ptc=0)
    led = lg.build_ledgers(records, data, "none")
    for table, column in (("deployment_batches", "modules"),
                          ("deployment_by_site_design_year", "modules"),
                          ("contracts", "modules"),
                          ("manufacturer_orderbook", "ordered_modules"),
                          ("learning_clock", "experience_modules")):
        assert column in led[table]
        assert "capacity_unit" in led[table]
