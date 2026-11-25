import pandas as pd
import pytest

from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.inputs import Inputs
from smr_dc_learning.commercialization.supply import build_supply, manufacturing_cap_modules


class P:  # minimal policy stand-in
    lead_time_factor = 1.0


def fake_inputs():
    usable = pd.DataFrame(dict(site_id=["a", "b", "c"], region=["PJM", "PJM", "ERCOT"], earliest_order_year=[2033, 2036, 2030],
                               max_modules_by_archetype=['{"ipwr77": 24}', '{"ipwr77": 6}', '{"ipwr77": 24}']))
    lead = pd.DataFrame(dict(site_id=["a", "a", "b", "c"], delivery_tier=["T1", "T2", "T2", "T2"],
                             interconnection_lead_years=[2.0, 4.0, 5.0, 9.0]))
    return Inputs(root=None, processed_dir=None, anchor_demand=pd.DataFrame(), price_paths=pd.DataFrame(), sites=usable,
                  usable_sites=usable, lead_times=lead, t1_clusters=frozenset(), price_index={}, hashes={})


def test_slots_and_leads():
    cfg = load_config()
    regions, slots = build_supply(fake_inputs(), cfg, P())
    s = slots.set_index(["region", "year"]).cum_plants
    assert s[("PJM", 2032)] == 0 and s[("PJM", 2033)] == 4 and s[("PJM", 2036)] == 5     # 24 modules = 4 plants, 6 modules = 1
    assert s[("ERCOT", 2030)] == 4
    assert list(regions.columns) == ["region", "lead_grid"]
    r = regions.set_index("region")
    assert r.loc["PJM", "lead_grid"] == pytest.approx(4.5) and r.loc["ERCOT", "lead_grid"] == pytest.approx(9.0)   # regional T2 medians


def test_slot_multiplier_scales_region_slots_and_keeps_their_opening_years():
    cfg = load_config(overrides={"siting": {"slot_multiplier": 2.5}})
    _, slots = build_supply(fake_inputs(), cfg, P())
    s = slots.set_index(["region", "year"]).cum_plants
    assert s[("PJM", 2032)] == 0 and s[("PJM", 2033)] == 10 and s[("PJM", 2036)] == 12.5 and s[("ERCOT", 2030)] == 10
    from smr_dc_learning.commercialization.supply import site_plants
    assert site_plants(fake_inputs(), cfg).plants.tolist() == site_plants(fake_inputs(), load_config()).plants.tolist()


def test_manufacturing_caps():
    cfg = load_config()
    cap = manufacturing_cap_modules(cfg, [2030, 2035, 2040, 2060])
    assert cap[2030] == 12                                   # min(12, floor(1500/77)=19)
    assert cap[2035] == 29                                   # min(floor(12*1.2**5)=29, floor(3000/77)=38)
    assert cap[2040] == 74                                   # min(floor(12*1.2**10)=74, floor(6000/77)=77)
    assert cap[2060] == 155                                  # national 12000/77 binds



def test_site_plants_rule():
    from smr_dc_learning.commercialization.supply import site_plants
    cfg = load_config(overrides={"siting": {"earliest_order_year_shift": 2}})
    s = site_plants(fake_inputs(), cfg).set_index("site_id")
    assert s.plants.to_dict() == {"a": 4, "b": 1, "c": 4} and s.earliest.to_dict() == {"a": 2035, "b": 2038, "c": 2032}
    small = fake_inputs()
    small.usable_sites = small.usable_sites.assign(max_modules_by_archetype=['{"ipwr77": 5}', '{"ipwr77": 6}', '{"other": 24}'])
    assert site_plants(small, load_config()).site_id.tolist() == ["b"]           # 5 modules < one plant; no entry for the design
