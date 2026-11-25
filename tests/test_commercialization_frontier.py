import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization import frontier as fr
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.schema import CriterionSpec, ModelData


def fake_probe(threshold, undecided=()):
    """A probe met at uplifts >= threshold, None at ``undecided``."""
    def probe(root, cfg, target, inputs=None, *, retry_factor=fr.RETRY_FACTOR):
        v = cfg["wtp"]["uplift_usd_per_mwh"]
        met = None if v in undecided else v >= threshold
        return dict(met=met, status="optimal", modules=float(v >= threshold),
                    npv_usd=0.0, bound_usd=None, gap=0.0, wall_s=0.0, time_limit_s=300.0, time_limit_hit=False, decided_by="solve",
                    fingerprint=f"fp{v:g}")
    return probe


def test_bisection_brackets_the_threshold(monkeypatch):
    monkeypatch.setattr(fr, "probe", fake_probe(37.0))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0, tol=2.0)
    assert r["below"] < 37.0 <= r["required"] and r["required"] - r["below"] <= 2.0
    assert r["n_probes"] == len(r["probes"]) and r["n_undecided"] == 0
    assert r["bracket_proven"] and r["undecided_at"] is None
    assert r["fingerprint"] == "fp0" and all("fingerprint" not in p for p in r["probes"])     # the cell's model is the uplift-0 one


def test_zero_and_unreachable(monkeypatch):
    monkeypatch.setattr(fr, "probe", fake_probe(0.0))
    r = fr.required_uplift(ROOT, {}, "deploy")
    assert r["required"] == 0.0 and r["below"] is None and r["n_probes"] == 1 and r["bracket_proven"]
    monkeypatch.setattr(fr, "probe", fake_probe(1e9))
    r = fr.required_uplift(ROOT, {"policy": {"case": "P1_no_support"}}, "l3", hi=100.0)
    assert math.isnan(r["required"]) and r["below"] == 100.0 and r["n_probes"] == 2 and r["bracket_proven"]


def test_an_undecided_probe_stops_the_bisection_instead_of_counting_as_a_failure(monkeypatch):
    monkeypatch.setattr(fr, "probe", fake_probe(10.0, undecided=(75.0,)))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0, tol=2.0)
    # 0 fails, 150 meets, 75 is undecided: the bracket settled so far is (0, 150], not (75, ...] as a failure would make it;
    # its ends are proven but it is wider than tol, so it is not a proven threshold
    assert r["n_undecided"] == 1 and r["undecided_at"] == 75.0 and not r["bracket_proven"]
    assert r["required"] == 150.0 and r["below"] == 0.0 and r["n_probes"] == 3
    monkeypatch.setattr(fr, "probe", fake_probe(10.0, undecided=(150.0,)))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0)
    assert math.isnan(r["required"]) and r["below"] == 0.0 and r["undecided_at"] == 150.0 and not r["bracket_proven"]


def test_an_undecided_zero_leaves_the_lower_end_open_until_a_probe_fails(monkeypatch):
    monkeypatch.setattr(fr, "probe", fake_probe(10.0, undecided=(0.0,)))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0, tol=2.0)
    assert r["below"] < 10.0 <= r["required"] <= r["below"] + 2.0          # a failing probe above 0 still closes the bracket
    assert r["undecided_at"] == 0.0 and r["bracket_proven"] and r["n_undecided"] == 1
    monkeypatch.setattr(fr, "probe", fake_probe(1.0, undecided=(0.0,)))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0, tol=2.0)
    assert r["below"] is None and r["required"] <= 2.0 and not r["bracket_proven"]   # every probe above 0 meets: (0, required] open
    monkeypatch.setattr(fr, "probe", fake_probe(1e9, undecided=(0.0,)))
    r = fr.required_uplift(ROOT, {}, "deploy", hi=150.0)
    assert math.isnan(r["required"]) and r["below"] == 150.0 and r["bracket_proven"]  # hi fails, so 0 fails too


def test_unknown_target():
    for target in ("takeoff", "criterion"):
        with pytest.raises(ValueError, match="target"):
            fr.required_uplift(ROOT, {}, target)


# ---- probes on toy models (Gurobi) ----------------------------------------------------------------------------------

gp = pytest.importorskip("gurobipy")


def _gurobi():
    from smr_dc_learning.integrated.solver import gurobi_available
    if not gurobi_available():
        pytest.skip("Gurobi unavailable")


def toy(coef=10e6, g=(0.0, 12e6, 18e6), years=(2030, 2031), volume=2.0, cap=None, sunset=None, line=1.0, consecutive=1):
    """One region, one segment, 1-module plants of output 1 MW; G (USD) given on 0, 1, 2, ... modules (default scale 1e6)."""
    plants = pd.DataFrame([dict(region="R", mode="grid", year=y, delivery_year=y, fixed_pv_usd=0.0, merchant_pv_usd_per_mw=0.0,
                                project_supported=False) for y in years])
    contracts = pd.DataFrame([dict(segment_id="S", region="R", mode="grid", year=y, delivery_year=y, window="green",
                                   coef_pv_usd_per_mw=coef if np.isscalar(coef) else coef[k], haircut=1.0) for k, y in enumerate(years)])
    segments = pd.DataFrame([dict(segment_id="S", region="R", buyer_class="other", price_bin=50.0, arrival_year=years[0],
                                  kind="announced", volume_mw=volume, wholesale_usd_per_mwh=40.0)])
    return ModelData(years=list(years), base_year=years[0], modules_per_plant=1, plant_output_mw=1.0, plants=plants,
                     contracts=contracts, segments=segments,
                     region_slots=pd.DataFrame([dict(region="R", year=y, cum_plants=10.0) for y in years]),
                     manufacturing_cap_modules={y: (cap or {}).get(y, 1.0) for y in years},
                     capex_pv_factor={y: 1.0 for y in years}, learning_modules=np.arange(len(g), dtype=float),
                     learning_cost_usd=np.array(g, dtype=float), criterion=CriterionSpec(line, consecutive, sunset))


def big(g=(0.0, 12e6, 18e6), k=100.0):
    """The toy with every USD value times ``k``: two plants worth -2e8 then +4e8 (NPV 2e8, above DEPLOY_EPS)."""
    return toy(coef=10e6 * k, g=tuple(k * v for v in g))


def _build(monkeypatch, data):
    monkeypatch.setattr(fr.assemble, "build", lambda root, cfg, inputs=None: (data, SimpleNamespace(supported={y: False for y in data.years})))


def cfg_for(lens="platform", **solver):
    policy = {"policy": {"case": "P1_no_support"}} if lens == "public_min_support" else {}     # L3 takes no project support
    return load_config(overrides={"lens": lens, "solver": dict(dict(time_limit_s=60, mip_gap=1e-6), **solver), **policy})


def test_platform_deploy_probe_stops_at_the_first_plan_worth_building(monkeypatch):
    _gurobi()
    calls = []
    real = fr.model.solve_platform

    def spy(data, **kw):
        calls.append(kw)
        return real(data, **kw)
    monkeypatch.setattr(fr.model, "solve_platform", spy)
    _build(monkeypatch, big())
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is True and r["decided_by"] == "solve" and r["modules"] >= 1.0 and r["npv_usd"] > fr.DEPLOY_EPS
    assert r["status"] in ("solution_limit", "optimal") and r["time_limit_s"] == 60.0 and not r["time_limit_hit"]
    assert len(r["fingerprint"]) == 16 and len(calls) == 1
    assert calls[0]["cutoff"] == fr.DEPLOY_EPS and calls[0]["solution_limit"] == 1 and calls[0]["time_limit"] == 60.0
    _build(monkeypatch, big(g=(0.0, 12e6, 24e6)))                      # nothing pays: proven by the cutoff
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is False and r["status"] == "cutoff" and r["modules"] == 0.0


def test_a_plan_worth_less_than_the_materiality_threshold_is_no_deployment(monkeypatch):
    _gurobi()
    _build(monkeypatch, toy())                                          # NPV 2e6 > 0 but below DEPLOY_EPS
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is False and r["modules"] == 0.0


def _stopped(bound, objective=None, plants=None):
    from smr_dc_learning.commercialization import model
    sol = model._empty("platform", "time_limit", 1.0, {}, bound)
    if objective is not None:
        sol.objective_usd, sol.plants = objective, plants
    return lambda data, **kw: sol


def test_a_time_limited_empty_incumbent_is_undecided_not_a_failure(monkeypatch):
    _gurobi()
    _build(monkeypatch, big())
    monkeypatch.setattr(fr.model, "solve_platform", _stopped(bound=5 * fr.DEPLOY_EPS))   # the bound still allows a plan worth it
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is None and r["decided_by"] == "undecided" and r["time_limit_hit"]
    assert r["time_limit_s"] == pytest.approx(60.0 * fr.RETRY_FACTOR) and r["wall_s"] == 2.0     # retried once with a longer limit
    rq = fr.required_uplift(ROOT, {"solver": {"time_limit_s": 60}}, "deploy", hi=150.0)
    assert rq["n_undecided"] == 2 and rq["undecided_at"] == 150.0 and rq["n_probes"] == 2 and not rq["bracket_proven"]
    assert math.isnan(rq["required"]) and rq["below"] is None
    monkeypatch.setattr(fr.model, "solve_platform", _stopped(bound=fr.DEPLOY_EPS))      # the bound proves nothing is worth building
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is False and r["decided_by"] == "solve"


def test_a_time_limited_deploying_incumbent_settles_the_probe(monkeypatch):
    _gurobi()
    _build(monkeypatch, big())
    plants = pd.DataFrame([dict(region="R", mode="grid", year=2030, n_plants=1.0), dict(region="R", mode="grid", year=2031, n_plants=1.0)])
    monkeypatch.setattr(fr.model, "solve_platform", _stopped(bound=9 * fr.DEPLOY_EPS, objective=2 * fr.DEPLOY_EPS, plants=plants))
    r = fr.probe(ROOT, cfg_for(), "deploy")
    assert r["met"] is True and r["modules"] == 2.0 and not r["time_limit_hit"]


def test_market_deploy_probe_reads_solve_markets_first_entry(monkeypatch):
    _gurobi()
    from smr_dc_learning.commercialization import market
    years = (2030, 2031, 2032)
    cases = [toy(coef=(10e6, 10e6, 10e6), g=(0.0, 12e6, 18e6, 23e6), years=years),       # no single plant pays
             toy(coef=(10e6, 11e6, 13e6), g=(0.0, 12e6, 18e6, 23e6), years=years),       # the 2032 plant pays alone
             toy(coef=(13e6, 13e6, 13e6), g=(0.0, 12e6, 18e6, 23e6), years=years)]       # 2030 already
    for data, entry in zip(cases, (None, 2032, 2030), strict=True):
        _build(monkeypatch, data)
        r = fr.probe(ROOT, cfg_for("market"), "deploy")
        built = market.solve_market(data, entry_rule="sequential", threads=1, mip_gap=1e-6, time_limit=60.0).plants
        first = int(built.year.min()) if len(built) else None
        assert r["met"] is (entry is not None) and r["entry_year"] == entry == first
        assert r["entry_year_proven"] is (entry is not None) and r["undecided_years"] == ""


def _market(first_entry_year, statuses, seen=None):
    from smr_dc_learning.commercialization import model

    def solve(data, *, entry_rule, first_entry_only, time_limit, **kw):
        if seen is not None:
            seen.append(time_limit)
        sol = model._empty("market", "optimal", 1.0, dict(first_entry_year=first_entry_year, statuses=dict(statuses)))
        if first_entry_year is not None:
            sol.objective_usd = 1.0
            sol.plants = pd.DataFrame([dict(region="R", mode="grid", year=first_entry_year, n_plants=1.0)])
        return sol
    return solve


def test_market_deploy_probe_flags_undecided_years_before_its_entry(monkeypatch):
    _build(monkeypatch, toy(years=(2030, 2031, 2032)))
    monkeypatch.setattr(fr.market, "solve_market", _market(2032, {2030: "time_limit", 2031: "optimal", 2032: "optimal"}))
    r = fr.probe(ROOT, cfg_for("market"), "deploy")
    assert r["met"] is True and r["entry_year"] == 2032       # a plant that pays from zero experience proves entry
    assert r["entry_year_proven"] is False and r["undecided_years"] == "2030"   # but the market might have entered in 2030
    monkeypatch.setattr(fr.market, "solve_market", _market(None, {y: "optimal" for y in (2030, 2031, 2032)}))
    r = fr.probe(ROOT, cfg_for("market"), "deploy")
    assert r["met"] is False and r["entry_year"] is None
    seen = []
    monkeypatch.setattr(fr.market, "solve_market", _market(None, {2030: "optimal", 2031: "time_limit"}, seen))   # stopped in 2031
    r = fr.probe(ROOT, cfg_for("market"), "deploy")
    assert r["met"] is None and r["decided_by"] == "undecided" and r["undecided_years"] == "2031" and r["time_limit_hit"]
    assert seen == [60.0, 60.0 * fr.RETRY_FACTOR]


def test_l3_feasibility_stops_at_the_first_feasible_start():
    _gurobi()
    kw = dict(threads=1, mip_gap=1e-6, time_limit=60.0, scale=1.0)
    small = lambda **k: toy(**{**dict(coef=10.0, g=(0.0, 12.0, 18.0)), **k})  # noqa: E731
    assert fr._l3_feasible(small(sunset=2030), kw)[0] is True
    met, status, _, unresolved = fr._l3_feasible(small(coef=5.0, sunset=2030), kw)
    assert met is False and status == "infeasible" and unresolved == []


def test_l3_retry_resolves_only_the_unresolved_starts(monkeypatch):
    _gurobi()
    from smr_dc_learning.commercialization import model
    data = toy(years=(2030, 2031, 2032, 2033), sunset=2030)
    _build(monkeypatch, data)
    seen = []

    def fake(d, *, window_start, time_limit, **kw):
        seen.append((window_start, time_limit))
        if window_start == 2033 or time_limit < 100.0:
            return model._empty("public_min_support", "infeasible" if window_start == 2033 else "time_limit", 1.0, {})
        return model._empty("public_min_support", "infeasible", 1.0, {})
    monkeypatch.setattr(fr.model, "solve_platform", fake)
    r = fr.probe(ROOT, cfg_for("public_min_support", time_limit_s=60), "l3")
    assert r["met"] is False and r["decided_by"] == "retry"
    assert [s for s, t in seen if t > 100.0] == [2032, 2031]                   # 2033 was already proven infeasible
