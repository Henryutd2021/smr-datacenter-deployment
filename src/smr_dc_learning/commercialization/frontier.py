"""Required-uplift frontiers: the smallest uniform extra willingness to pay (wtp.uplift_usd_per_mwh,
2024 USD per delivered MWh on every data-center contract) at which a target is met: ``deploy`` (the lens, platform or
market, builds a plant) or ``l3`` (lens public_min_support is feasible); bisection over probes that settle met or not.
"""
from __future__ import annotations

import math

from smr_dc_learning.commercialization import assemble, market, model
from smr_dc_learning.commercialization.config import deep_merge, load_config

TARGETS = ("deploy", "l3")
DEPLOY_EPS = 2.0e7           # USD a plan must beat to count as worth building: about tol/2 USD/MWh on one early plant's contracted output
RETRY_FACTOR = 4.0           # an undecided probe is solved once more with this multiple of the time limit


def _modules(sol, data) -> float:
    return float(sol.plants.n_plants.sum()) * int(data.modules_per_plant) if sol is not None and len(sol.plants) else 0.0


def _record(sol, data, *, met, wall, time_limit, limit_hit, **extra) -> dict:
    return dict(met=met, status=None if sol is None else sol.status, modules=_modules(sol, data),
                npv_usd=None if sol is None or sol.objective_usd is None else float(sol.objective_usd),
                bound_usd=None if sol is None else sol.bound_usd, gap=None if sol is None else sol.mip_gap, wall_s=float(wall),
                time_limit_s=float(time_limit), time_limit_hit=bool(limit_hit), **extra)


def _deploy_verdict(sol) -> bool | None:
    """Sign of the best plan's value from a solve with Cutoff DEPLOY_EPS: True with an incumbent worth more, False when
    the solve proved no plan is (status cutoff, optimal or infeasible, or a bound <= DEPLOY_EPS), None otherwise."""
    if sol.objective_usd is not None and sol.objective_usd > DEPLOY_EPS and len(sol.plants):
        return True
    if sol.status in ("cutoff", "optimal", "infeasible") or (sol.bound_usd is not None and sol.bound_usd <= DEPLOY_EPS):
        return False
    return None


def _platform_deploy(data, kw: dict) -> dict:
    """One solve with Cutoff DEPLOY_EPS that stops at the first plan worth more (_deploy_verdict)."""
    sol = model.solve_platform(data, lens="platform", cutoff=DEPLOY_EPS, solution_limit=1, **kw)
    met = _deploy_verdict(sol)
    return _record(sol, data, met=met, wall=sol.wall_s, time_limit=kw["time_limit"], limit_hit=met is None and sol.status == "time_limit")


def _market_deploy(data, rule: str, kw: dict) -> dict:
    """market.solve_market up to its first entry year: True when a plant enters (entry_year_proven when no earlier year
    solve stopped short of optimal, undecided_years lists those that did); False when every year is optimal without
    entry; else None."""
    sol = market.solve_market(data, entry_rule=rule, first_entry_only=True, **kw)
    year, statuses = sol.meta["first_entry_year"], {int(t): s for t, s in sol.meta["statuses"].items()}
    open_years = sorted(t for t, s in statuses.items() if s != "optimal" and (year is None or t < year))
    if year is not None:
        met = True
    else:
        met = False if len(statuses) == len(data.years) and not open_years else None
    return _record(sol, data, met=met, wall=sol.wall_s, time_limit=kw["time_limit"],
                   limit_hit=met is None and "time_limit" in statuses.values(), entry_year=year,
                   entry_year_proven=year is not None and not open_years, undecided_years=",".join(map(str, open_years)))


def _l3_feasible(data, kw: dict, starts=None) -> tuple:
    """Feasibility of lens public_min_support: (met, status, wall, unresolved starts). The first window start with a plan
    settles it (latest starts first, as in model.solve_public_min_support); False only when every start is proven
    infeasible; None when a start stopped without an answer and none was feasible (``starts``: only these)."""
    wall, unresolved, statuses = 0.0, [], []
    for s in sorted(starts if starts is not None else model.window_starts(data), reverse=True):
        sol = model.solve_platform(data, lens="public_min_support", window_start=s, solution_limit=1, **kw)
        wall += float(sol.wall_s)
        if sol.objective_usd is not None:
            return True, sol.status, wall, []
        if sol.status != "infeasible":
            unresolved.append(int(s))
            statuses.append(sol.status)
    return (None if unresolved else False), (statuses[0] if statuses else "infeasible"), wall, unresolved


def _l3(data, kw: dict, prev=None) -> dict:
    starts = [int(s) for s in prev["undecided_starts"].split(",")] if prev else None
    met, status, wall, open_starts = _l3_feasible(data, kw, starts)
    return dict(met=met, status=status, modules=None, npv_usd=None, bound_usd=None, gap=None, wall_s=wall,
                time_limit_s=float(kw["time_limit"]), time_limit_hit=met is None and status == "time_limit",
                undecided_starts=",".join(map(str, open_starts)))


def _retry(fn, kw: dict, factor: float) -> dict:
    """fn(kw) once; when it leaves met None, once more as fn(kw with ``factor`` x the time limit, first record) (l3: only
    the unresolved starts). time_limit_hit: the probe stayed undecided at a solve stopped at the time limit."""
    rec, decided_by = fn(kw), "solve"
    if rec["met"] is None and factor > 1.0:
        first = rec
        rec = fn(dict(kw, time_limit=kw["time_limit"] * factor), first)
        rec["wall_s"] += first["wall_s"]
        decided_by = "retry"
    rec["decided_by"] = decided_by if rec["met"] is not None else "undecided"
    return rec


def probe(root, cfg: dict, target: str, inputs=None, *, retry_factor: float = RETRY_FACTOR) -> dict:
    """One check at the configured uplift: met True, False, or None when the solves did not settle it (_platform_deploy,
    _market_deploy, _l3_feasible, with one retry). modules and npv_usd are those of the plan that settled it; the record
    carries the model's fingerprint ("fingerprint"), which required_uplift takes out of the trail."""
    from smr_dc_learning.commercialization.runner import model_fingerprint, solver_kw
    data, _ = assemble.build(root, cfg, inputs)
    if target == "l3":
        fn = lambda kw, prev=None: _l3(data, kw, prev)  # noqa: E731
    elif cfg["lens"] == "platform":
        fn = lambda kw, prev=None: _platform_deploy(data, kw)  # noqa: E731
    elif cfg["lens"] == "market":
        fn = lambda kw, prev=None: _market_deploy(data, cfg["market"]["entry_rule"], kw)  # noqa: E731
    else:
        raise ValueError(f"target deploy takes lens platform or market, not {cfg['lens']!r}")
    rec = _retry(fn, solver_kw(cfg), retry_factor)
    rec["fingerprint"] = model_fingerprint(data, cfg)
    return rec


def config_for(target: str, overrides: dict) -> dict:
    """The cell's overrides with the lens the target needs (l3: public_min_support)."""
    return deep_merge(overrides, {"lens": "public_min_support"}) if target == "l3" else overrides


def required_uplift(root, overrides: dict, target: str, inputs=None, *, hi: float = 150.0, tol: float = 2.0,
                    retry_factor: float = RETRY_FACTOR) -> dict:
    """Bisect the uplift on [0, hi] to ``tol``. ``required`` is the smallest probed uplift that meets the target (NaN when
    none does), ``below`` the largest one below it that fails (None when there is none). An undecided probe (met None,
    after its retry) stops the bisection with the bracket settled so far (``undecided_at``) instead of reading it as a
    failure. ``n_undecided`` counts the probes with met None. ``bracket_proven``: probes settled both ends and the bracket
    is within ``tol`` (required 0; or NaN with hi failing; or required met, below failing and required - below <= tol).
    An undecided probe outside the final bracket does not matter (the target is monotone), so an undecided 0 that a
    failing probe above it closes is proven; a bisection stopped by an undecided probe is not. ``fingerprint`` is the
    model fingerprint at uplift 0 (the cell's model)."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, not {target!r}")
    overrides = config_for(target, overrides)
    trail: list[dict] = []
    fingerprint = None

    def at(v: float) -> bool | None:
        nonlocal fingerprint
        cfg = load_config(overrides=deep_merge(overrides, {"wtp": {"uplift_usd_per_mwh": float(v)}}))
        r = dict(probe(root, cfg, target, inputs, retry_factor=retry_factor))
        fp = r.pop("fingerprint", None)
        if not trail:                        # the first probe, at uplift 0
            fingerprint = fp
        trail.append(dict(uplift=float(v), **r))
        return r["met"]

    required, below, undecided_at = math.nan, None, None
    m0 = at(0.0)
    if m0 is True:
        required = 0.0
    else:
        if m0 is None:
            undecided_at = 0.0               # the lower end stays open; a failing probe above it still closes the bracket
        else:
            below = 0.0
        mh = at(float(hi))
        if mh is True:
            lo, up = 0.0, float(hi)
            while up - lo > float(tol):
                mid = 0.5 * (lo + up)
                m = at(mid)
                if m is None:                # never read as a failure: stop with the bracket settled so far
                    undecided_at = mid
                    break
                if m:
                    up = mid
                else:
                    lo = below = mid
            required = up
        elif mh is None:
            undecided_at = float(hi)
        else:
            below = float(hi)
    proven = (required == 0.0 or (math.isnan(required) and below == float(hi))
              or (not math.isnan(required) and below is not None and required - below <= float(tol)))
    return dict(required=required, below=below, n_probes=len(trail), n_undecided=sum(1 for p in trail if p["met"] is None),
                bracket_proven=proven, undecided_at=undecided_at, fingerprint=fingerprint, probes=trail)
