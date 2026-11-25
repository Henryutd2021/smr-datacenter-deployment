"""Annual national demand accounting, including unannounced and unresolved future load.

Macro paths are consumption scenarios, not nameplate-capacity announcements. A project
prior is applied once, then optionally conditioned on compatibility with that path.
Conditioning is a disclosed scenario assumption, not an empirical probability estimate.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.special import ndtr

PROJECTION_VERSION = "national_v1"
PROBABILITY_KEYS = {
    "under_construction": "demand_realization_under_construction",
    "planned": "demand_realization_planned",
    "gw_scale_announcement": "demand_realization_gw_scale",
}


def _numbers(values, name, *, nonnegative=True):
    out = np.asarray(values, dtype=float)
    if not np.isfinite(out).all() or (nonnegative and (out < 0).any()):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
    return out


def _odds(prior, factor):
    denominator = 1.0 - prior + factor * prior
    return np.divide(factor * prior, denominator, out=prior.copy(), where=denominator > 0)


def condition_probabilities(load, prior, room, mode):
    """Largest common odds factor compatible with every annual macro constraint.

    This one-dimensional monotone calibration preserves ordering and hard p=0/1
    evidence. It does not scale the national forecast or claim a fitted project model.
    """
    if mode not in {"strict", "condition_odds"}:
        raise ValueError(f"unknown reconciliation mode: {mode}")
    expected = prior @ load
    if (expected <= room + 1e-7).all():
        return prior.copy(), 1.0
    if mode == "strict":
        raise ValueError("announced expected demand exceeds macro room; reconcile source scope or priors")
    if mode != "condition_odds":
        raise ValueError(f"unknown reconciliation mode: {mode}")
    if (_odds(prior, 0.0) @ load > room + 1e-7).any():
        raise ValueError("certain announced projects exceed macro room; hard evidence cannot be discounted")
    low, high = 0.0, 1.0
    for _ in range(70):
        mid = (low + high) / 2.0
        if (_odds(prior, mid) @ load <= room).all():
            low = mid
        else:
            high = mid
    return _odds(prior, low), low


RECONCILIATION_MODES = ("strict", "condition_odds", "sequential_deferral")


def _event_shares(records, probability, load, room, pcfg, draw):
    # Reuse random numbers across cost/policy perturbations so they cannot create
    # demand effects simply by redrawing project completions.
    payload = str(draw.get("_draw_id", 1))
    digest = hashlib.sha256(payload.encode()).digest()
    rng = np.random.default_rng(int(pcfg.get("seed", 20260916)) + int.from_bytes(digest[:8], "little"))
    market_rho = float(pcfg.get("market_event_correlation", 0.15))
    campus_rho = float(pcfg.get("campus_event_correlation", 0.65))
    if min(market_rho, campus_rho) < 0 or market_rho + campus_rho > 1:
        raise ValueError("event correlation loadings must be nonnegative and sum to at most one")
    campus = records.get("campus_id", records.row_id).fillna(records.row_id).astype(str)
    codes, unique = pd.factorize(campus, sort=True)
    for attempt in range(1, int(pcfg.get("max_conditional_attempts", 1000)) + 1):
        z = (np.sqrt(market_rho) * rng.normal() + np.sqrt(campus_rho) * rng.normal(size=len(unique))[codes]
             + np.sqrt(1.0 - market_rho - campus_rho) * rng.normal(size=len(records)))
        shares = (ndtr(z) < probability).astype(float)
        # Under sequential deferral the macro room is enforced by re-timing the sampled projects, so the
        # first draw is the event draw; rejection sampling only serves the odds-conditioning modes.
        if room is None or (shares @ load <= room + 1e-7).all():
            return shares, attempt
    raise ValueError("project event sampling could not satisfy macro path; inspect conflicting scenarios")


def ramp_fraction(years, service, ramps, method: str):
    """Share of nominal load delivered in every year for projects starting in ``service`` with linear ramps."""
    years = np.asarray(years, dtype=float)
    service = np.asarray(service, dtype=float)
    ramps = np.asarray(ramps, dtype=float)
    elapsed = years[None, :] - service[:, None]
    if method == "annual_integral":
        def integral(t):
            ramp_time = np.clip(t, 0, ramps[:, None])
            return ramp_time ** 2 / (2 * ramps[:, None]) + np.maximum(t - ramps[:, None], 0)
        return integral(elapsed + 1) - integral(elapsed)
    if method == "annual_step":
        return np.clip((elapsed + 1) / ramps[:, None], 0, 1)
    raise ValueError(f"unknown ramp method: {method}")


def defer_to_room(nominal, service, ramps, method: str, years, weights, room, hard, max_deferral: int | None = None):
    """Push announced projects to later service years, one year at a time, until the weighted announced load
    fits the macro room in every year.

    Years are processed in order. Whenever the weighted load exceeds the room, the project with the latest
    service year (then the largest contribution) that is not ``hard`` (probability one) moves one year later
    and its ramp is recomputed; the check repeats until the year fits. Probabilities never change, so the
    configured completion priors keep their meaning; timing absorbs the macro constraint instead. A project
    deferred beyond the last modelled year contributes nothing within the horizon. With ``max_deferral`` a
    project that has already been deferred that many years is cancelled instead of deferred again: it
    contributes nothing within the horizon and the macro room it leaves becomes unannounced demand. Returns
    the new service years, the new load matrix, the number of years each project was deferred and the
    cancellation flags."""
    nominal = np.asarray(nominal, dtype=float)
    service = np.asarray(service, dtype=int).copy()
    weights = np.asarray(weights, dtype=float)
    room = np.asarray(room, dtype=float)
    hard = np.asarray(hard, dtype=bool)
    years = np.asarray(years, dtype=int)
    load = nominal[:, None] * ramp_fraction(years, service, ramps, method)
    deferrals = np.zeros(len(nominal), dtype=int)
    cancelled = np.zeros(len(nominal), dtype=bool)
    expected = weights @ load
    for t in range(len(years)):
        while expected[t] > room[t] + 1e-7:
            contribution = weights * load[:, t]
            candidates = np.flatnonzero((contribution > 0) & ~hard)
            if candidates.size == 0:
                raise ValueError(f"certain announced projects exceed macro room in {years[t]}; hard evidence cannot be deferred")
            order = np.lexsort((-contribution[candidates], -service[candidates]))   # latest start first, then largest
            i = candidates[order[0]]
            if max_deferral is not None and deferrals[i] >= max_deferral:
                expected -= weights[i] * load[i]
                load[i] = 0.0
                cancelled[i] = True
                continue
            old_row = load[i].copy()
            service[i] += 1
            deferrals[i] += 1
            load[i] = nominal[i] * ramp_fraction(years, service[i:i + 1], ramps[i:i + 1], method)[0]
            expected += weights[i] * (load[i] - old_row)
    return service, load, deferrals, cancelled


def project_demand(records: pd.DataFrame, clusters: pd.DataFrame, macro: pd.DataFrame,
                   dcfg: dict, draw: dict | None = None) -> dict:
    """Rebuild the *whole* national panel before any downstream geographic subset.

    Return panel, project audit and annual reconciliation. ``future_weight`` is an
    explicit allocation-scenario weight, not a measured future site's capacity.
    Unannounced demand includes unlocated/unknown inventory coverage gaps; these
    cannot be statistically separated with one incomplete announcement snapshot.

    ``demand_fixed_mw`` and ``demand_flexible_mw`` describe the nominal envelope
    for audit. Optimization reconstructs its demand from the existing, pipeline
    and residual components, selecting expected or nominal pipeline explicitly.
    Event mode samples only explicit nonzero Monte Carlo draw IDs; the baseline
    and deterministic parameter overrides use macro-compatible expected shares.
    """
    draw = dict(draw or {})
    from smr_dc_learning.integrated.uncertainty_inputs import _DrawResolver
    resolver = _DrawResolver(draw)
    pcfg = dcfg.get("projection", {})
    if pcfg.get("probability_evidence") == "empirical":
        raise ValueError("empirical annual project projection is unsupported; a diagnostic history fit cannot relabel scenario priors")
    cl = clusters.copy().sort_values("site_id").reset_index(drop=True)
    allocation_method = dcfg.get("future_allocation", {}).get("method")
    if allocation_method == "existing_share":
        cl["future_weight"] = cl.avg_load_mw
    elif allocation_method == "regional_fibre" and not cl.get("is_synthetic", pd.Series(False, index=cl.index)).any():
        raise ValueError("regional allocation requires regional nodes; rebuild national inputs")
    rec = records.copy().sort_values("row_id").reset_index(drop=True)
    if "status_group" in rec and not rec.status_group.isin({"planned", "under_construction"}).all():
        raise ValueError("annual announced demand requires pipeline status planned or under_construction; resolve stock/cancelled records upstream")
    path = macro.copy().sort_values("year").reset_index(drop=True)
    if cl.site_id.isna().any() or cl.site_id.duplicated().any():
        raise ValueError("cluster identities must be unique and nonempty")
    if rec.row_id.isna().any() or rec.row_id.duplicated().any():
        raise ValueError("project identities must be unique and nonempty")
    if path.year.duplicated().any():
        raise ValueError("macro years must be unique")
    if not rec.cluster_id.isin(cl.site_id).all():
        raise ValueError("unmapped project records must be resolved or explicitly audited before projection")
    years = _numbers(path.year, "years").astype(int)
    vintage = int(dcfg["data_vintage_year"])
    if vintage not in years or not np.array_equal(years, np.arange(years.min(), years.max() + 1)):
        raise ValueError("macro path must contain the vintage and every annual year")
    total = _numbers(path.total_avg_mw, "macro average load")
    raw_stock = _numbers(cl.avg_load_mw, "operating average load")
    if raw_stock.sum() <= 0:
        raise ValueError("positive operating inventory required to allocate the stock calibration")
    stock_base = total[np.where(years == vintage)[0][0]]
    calibration = stock_base / raw_stock.sum()
    retirement = float(pcfg.get("stock_retirement_rate", 0.0))
    efficiency = float(pcfg.get("stock_efficiency_rate", 0.0))
    local_clusters = {r["site_id"]: resolver.resolve(r["site_id"], object_type="cluster", region_id=r.get("region", r.get("iso")))
                      for r in cl.to_dict("records")}
    regions = {r["site_id"]: r.get("region", r.get("iso")) for r in cl.to_dict("records")}
    growth = np.array([local_clusters[c].get("existing_load_growth_rate", pcfg.get("stock_activity_growth_rate", 0.0)) for c in cl.site_id], dtype=float)
    if not 0 <= retirement < 1 or not 0 <= efficiency < 1 or not np.isfinite(growth).all() or (growth <= -1).any():
        raise ValueError("invalid stock survival/efficiency/activity rate")
    age = np.maximum(years - vintage, 0)
    stock = raw_stock[:, None] * calibration * ((1 - retirement) * (1 - efficiency) * (1 + growth[:, None])) ** age
    room = total - stock.sum(axis=0)
    if (room < -1e-7).any():
        raise ValueError("macro demand falls below surviving stock; reconcile stock survival and macro scenarios")
    room = np.maximum(room, 0.0)
    nominal = _numbers(rec.avg_load_nominal_mw, "project average load")
    if "pipeline_calibration_factor" in draw:
        if "avg_load_uncalibrated_mw" not in rec:
            raise ValueError("pipeline calibration draw requires uncalibrated record capacity")
        nominal = _numbers(_numbers(rec.avg_load_uncalibrated_mw, "uncalibrated project load") * float(draw["pipeline_calibration_factor"]), "scaled project load")
    prior, shifts = [], []
    for row in rec.to_dict("records"):
        category = row["realization_category"]
        local = resolver.resolve(row["row_id"], object_type="demand_record", cluster_id=row["cluster_id"], region_id=regions[row["cluster_id"]])
        value = local.get(PROBABILITY_KEYS.get(category), dcfg.get("realization_probability", {}).get(category, row.get("realization_probability")))
        if row.get("realization_probability") in (0.0, 1.0):
            value = row["realization_probability"]
        prior.append(value)
        shifts.append(int(round(local.get("service_year_shift_years", 0))))
    prior = _numbers(prior, "project probabilities")
    if (prior > 1).any():
        raise ValueError("project probabilities must lie in [0,1]")
    service = np.maximum(_numbers(rec.service_year_central, "service years").astype(int)
                         + np.asarray(shifts, dtype=int), vintage + 1)
    ramps = np.full(len(rec), float(pcfg.get("ramp_years", 3)))
    if "ramp_years" in rec:
        ramps = pd.to_numeric(rec.ramp_years, errors="coerce").fillna(float(pcfg.get("ramp_years", 3))).to_numpy()
    ramps = ramps * float(draw.get("demand_ramp_years_multiplier", 1.0))
    if not np.isfinite(ramps).all() or (ramps <= 0).any():
        raise ValueError("ramp years must be finite and positive")
    ramp_method = pcfg.get("ramp_method", "annual_integral")
    load = nominal[:, None] * ramp_fraction(years, service, ramps, ramp_method)
    reconciliation = str(pcfg.get("reconciliation", "strict"))
    if reconciliation not in RECONCILIATION_MODES:
        raise ValueError(f"unknown reconciliation mode: {reconciliation}; choose from {RECONCILIATION_MODES}")
    mode = str(pcfg.get("realization_mode", "expected"))
    if mode not in {"expected", "events"}:
        raise ValueError(f"unknown project realization mode: {mode}")
    # A deterministic override (e.g. a cost sensitivity) must not secretly draw
    # project completions. Only an explicitly identified nonzero MC draw samples.
    event_draw = mode == "events" and draw.get("_draw_id", 0) != 0
    deferrals = np.zeros(len(rec), dtype=int)
    cancelled = np.zeros(len(rec), dtype=bool)
    load_announced = load.copy()
    max_deferral = pcfg.get("max_deferral_years")
    if max_deferral is not None and (isinstance(max_deferral, bool) or int(max_deferral) != max_deferral or int(max_deferral) < 1):
        raise ValueError(f"projection.max_deferral_years must be null or a positive integer, got {max_deferral!r}")
    if reconciliation == "sequential_deferral":
        # Priors stay as configured; the macro room is met by re-timing projects (latest start first).
        conditioned, factor = prior.copy(), 1.0
        if event_draw:
            shares, attempts = _event_shares(rec, prior, load, None, pcfg, draw)
        else:
            shares, attempts = prior.copy(), 0
        service, load, deferrals, cancelled = defer_to_room(nominal, service, ramps, ramp_method, years, shares, room, prior >= 1.0,
                                                            max_deferral=None if max_deferral is None else int(max_deferral))
    else:
        conditioned, factor = condition_probabilities(load, prior, room, reconciliation)
        if event_draw:
            shares, attempts = _event_shares(rec, conditioned, load, room, pcfg, draw)
        else:
            shares, attempts = conditioned, 0
    actual = shares @ load
    residual = room - actual
    if (residual < -1e-6).any():
        raise ValueError("negative residual after macro conditioning")
    residual = np.maximum(residual, 0)
    weights = _numbers(cl.get("future_weight", pd.Series(raw_stock, index=cl.index)), "future allocation weights")
    if weights.sum() <= 0 and residual.max() > 1e-7:
        raise ValueError("positive future allocation weights required for unresolved national demand")
    weights = weights / weights.sum() if weights.sum() else weights
    future = weights[:, None] * residual
    flex = rec.get("flexible_class", pd.Series(False, index=rec.index)).astype(bool).to_numpy()
    training = rec.get("training_like", pd.Series(False, index=rec.index)).astype(bool).to_numpy()
    known = rec.get("capacity_known", pd.Series(True, index=rec.index)).astype(bool).to_numpy()
    future_flex = float(pcfg.get("unannounced_flexible_share", 0.0))
    if not 0 <= future_flex <= 1:
        raise ValueError("unannounced flexible share must lie in [0,1]")
    rows = []
    for idx, cluster in cl.iterrows():
        sel = rec.cluster_id.eq(cluster.site_id).to_numpy()
        pn = load[sel].sum(axis=0)
        pe = (load[sel] * shares[sel, None]).sum(axis=0)
        pf = (load[sel & flex] * shares[sel & flex, None]).sum(axis=0)
        pt = (load[sel & training] * shares[sel & training, None]).sum(axis=0)
        n_unknown = int((sel & ~known).sum())
        for j, year in enumerate(years):
            existing, new = float(stock[idx, j]), float(future[idx, j])
            expected = existing + pe[j] + new
            nominal_total = existing + pn[j] + new
            rows.append(dict(cluster_id=cluster.site_id, year=int(year), demand_existing_mw=existing,
                demand_pipeline_nominal_mw=pn[j], demand_pipeline_expected_mw=pe[j], demand_unannounced_mw=new,
                demand_nominal_mw=nominal_total, demand_expected_mw=expected,
                demand_flexible_expected_mw=pf[j] + new * future_flex,
                demand_flexible_mw=load[sel & flex, j].sum() + new * future_flex,
                demand_fixed_mw=existing + load[sel & ~flex, j].sum() + new * (1 - future_flex),
                demand_training_like_expected_mw=pt[j], demand_training_like_mw=load[sel & training, j].sum(),
                n_pipeline_unknown_capacity=n_unknown, status_mix="cohort_accounting",
                first_service_year=int(service[sel].min()) if sel.any() else 0,
                median_service_year=int(np.median(service[sel])) if sel.any() else 0,
                last_full_load_year=int(np.ceil((service[sel] + ramps[sel] - (ramp_method == "annual_step")).max())) if sel.any() else 0,
                latency_class="mixed" if pf[j] > 0 else "unknown", migration_elasticity_case="new_load" if pf[j] > 0 else "none",
                pipeline_calibration_factor=float(draw.get("pipeline_calibration_factor", dcfg.get("pipeline_calibration_factor", 1.0))), demand_projection_version=PROJECTION_VERSION,
                demand_residual_evidence="unannounced_plus_unresolved_inventory",
                stock_calibration_factor=calibration, macro_odds_factor=factor))
    panel = pd.DataFrame(rows)
    project_audit = rec.copy()
    project_audit["probability_prior"] = prior
    project_audit["probability_proposal"] = conditioned
    project_audit["probability_interpretation"] = (
        "configured_prior_retimed_to_fit_macro_room" if reconciliation == "sequential_deferral"
        else "macro_compatible_odds_proposal_not_post_rejection_event_marginal")
    project_audit["realized_share"] = shares
    project_audit["realization_mode_used"] = "sampled_project_events" if event_draw else "expected_reference"
    project_audit["service_year_used"] = service
    project_audit["deferral_years"] = deferrals
    # Cancelled by projection.max_deferral_years: the record adds nothing inside the horizon.
    project_audit["deferral_cancelled"] = cancelled
    project_audit["nominal_mw_used"] = nominal
    # Deferred past the last modelled year: the record adds nothing inside the horizon (effectively cancelled there).
    project_audit["deferred_beyond_horizon"] = (np.asarray(deferrals) > 0) & (np.asarray(service) > int(years[-1])) & ~cancelled
    project_audit["ramp_years_used"] = ramps
    project_audit["ramp_method"] = ramp_method
    project_audit["service_date_assumption"] = "January_1_of_service_year_annual_integrated_linear_ramp" if ramp_method == "annual_integral" else "constant_load_within_each_annual_phase"
    project_audit["capacity_evidence"] = np.where(known, "reported_or_harmonised", "unknown_not_zero")
    project_audit["probability_evidence"] = pcfg.get("probability_evidence", "scenario_prior_not_empirical_fit")
    audit = path.copy()
    audit["stock_mw"] = stock.sum(axis=0)
    audit["announced_nominal_mw"] = load.sum(axis=0)
    audit["announced_prior_expected_mw"] = prior @ load
    audit["announced_proposal_expected_mw"] = conditioned @ load
    audit["reference_interpretation"] = "prior_expected_proposal_not_event_ensemble_mean"
    audit["announced_modelled_mw"] = actual
    audit["unannounced_unresolved_mw"] = residual
    audit["macro_odds_factor"] = factor
    audit["reconciliation_mode"] = reconciliation
    audit["deferred_expected_mw"] = shares @ (load_announced - load)          # announced load moved out of (or into) the year
    audit["deferred_records"] = int((deferrals > 0).sum())
    audit["deferred_beyond_horizon_records"] = int(project_audit["deferred_beyond_horizon"].sum())
    audit["cancelled_records"] = int(cancelled.sum())
    audit["max_deferral_years"] = np.nan if max_deferral is None else float(max_deferral)
    audit["conditional_sampling_attempts"] = attempts
    audit["realization_mode_used"] = "sampled_project_events" if event_draw else "expected_reference"
    audit["unknown_capacity_records"] = int((~known).sum())
    audit["stock_calibration_factor"] = calibration
    audit["stock_reference_year"] = vintage
    audit["balance_error_mw"] = total - panel.groupby("year").demand_expected_mw.sum().reindex(years).to_numpy()
    if audit.balance_error_mw.abs().max() > 1e-6:
        raise AssertionError("national demand accounting does not close")
    return dict(panel=panel, projects=project_audit, reconciliation=audit)
