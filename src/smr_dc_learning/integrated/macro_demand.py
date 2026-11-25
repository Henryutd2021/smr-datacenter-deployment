"""National facility-demand paths with explicit source and extrapolation boundaries.

See data/inputs/datacenter_forecasts/README.md for source scope and equations.
This module never allocates residual demand or applies project realization draws.
"""

from __future__ import annotations

import calendar
import hashlib
import json
from collections.abc import Mapping
from datetime import date
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PUBLICATION_CUTOFF = date(2026, 9, 16)
FACILITY_SCOPE = "facility_total_excluding_cryptocurrency"
BROAD_FACILITY_SCOPE = "facility_total_including_cryptocurrency"
POINT_COLUMNS = (
    "source_id",
    "source_case",
    "year",
    "value_twh",
    "prediction_or_observation",
    "provenance_status",
    "source_locator",
    "snapshot_id",
)


def _required(mapping: Mapping, key: str):
    if not isinstance(mapping, Mapping) or key not in mapping or mapping[key] is None:
        raise ValueError(f"Missing required forecast setting: {key}")
    return mapping[key]


def _publication_date(value) -> date:
    text = str(value)
    if len(text) == 7:
        year, month = map(int, text.split("-"))
        return date(year, month, calendar.monthrange(year, month)[1])
    return date.fromisoformat(text)


def _year(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer year")
    return int(value)


def _verified_path(root: Path, item: Mapping) -> Path:
    path = root / _required(item, "path")
    if not path.is_file():
        raise FileNotFoundError(f"Missing forecast evidence: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != _required(item, "sha256"):
        raise ValueError(f"SHA-256 hash mismatch for {path}")
    return path


def select_price_index(root: Path | str, cfg: Mapping) -> pd.DataFrame:
    """Select one verified real-price case/sector, with an explicit regional bridge.

    Uses the same full cfg (or macro dict) as load_forecast. Selection settings
    live in forecasts_config.price_index; full-cfg inputs.electricity_price_case
    and inputs.electricity_price_sector can override them. The returned annual
    table starts in 2025. It does NOT insert an observed or synthetic 2024 row.
    attrs['base_year_bridge'] records the explicit parent assumption that the
    regional 2024 real-price level persists through 2025, then follows the index.
    """
    root = Path(root)
    macro = _required(_required(cfg, "demand"), "macro") if "demand" in cfg else cfg
    with (root / _required(macro, "forecasts_config")).open() as stream:
        config = yaml.safe_load(stream)
    selection = _required(config, "price_index")
    inputs = cfg.get("inputs", {})
    case = inputs.get("electricity_price_case", _required(selection, "source_case"))
    sector = inputs.get("electricity_price_sector", _required(selection, "sector"))
    with (root / _required(config, "manifest")).open() as stream:
        manifest = json.load(stream)
    item = dict(_required(manifest, "price_index"))
    if "electricity_price_index" in inputs:
        item["path"] = inputs["electricity_price_index"]
    frame = pd.read_csv(_verified_path(root, item))
    columns = {
        "year",
        "index",
        "base_year",
        "source_id",
        "source_case",
        "sector",
        "dollar_basis",
        "snapshot_id",
        "snapshot_sha256",
        "scope",
        "geography",
    }
    if not columns <= set(frame):
        raise ValueError(f"Price index missing columns: {sorted(columns - set(frame))}")
    if frame.duplicated(["source_case", "sector", "year"]).any():
        raise ValueError("Price index contains duplicate case/sector/year rows")
    selected = frame.loc[frame.source_case.eq(case) & frame.sector.eq(sector)].copy()
    if selected.empty:
        raise ValueError(f"Unknown electricity price case/sector: {case}/{sector}")
    selected = selected.sort_values("year").reset_index(drop=True)
    values = pd.to_numeric(selected["index"], errors="raise")
    if not np.isfinite(values).all() or values.le(0).any():
        raise ValueError("Price index must be finite and positive")
    source_base = _year(_required(selection, "source_base_year"), "source_base_year")
    regional_base = _year(_required(selection, "regional_base_year"), "regional_base_year")
    bridge = _required(selection, "base_year_bridge")
    if (source_base, regional_base, bridge) != (2025, 2024, "constant_real_level_assumption"):
        raise ValueError("Supported base_year_bridge is explicit constant real level 2024 to 2025")
    if not selected.year.tolist() == list(range(2025, 2051)):
        raise ValueError("Price index must contain original annual source years 2025-2050")
    for field, value in (
        ("base_year", source_base),
        ("dollar_basis", "real_2025_USD"),
        ("scope", "national_sector_retail_electricity_price"),
        ("geography", "US"),
    ):
        if not selected[field].eq(value).all():
            raise ValueError(f"Price index has inconsistent {field}")
    if float(selected.loc[selected.year.eq(source_base), "index"].iloc[0]) != 1.0:
        raise ValueError("Price index must equal 1 at its source base year")
    for sid in selected.source_id.unique():
        meta = _required(manifest["sources"], sid)
        if _publication_date(meta["publication_date"]) > PUBLICATION_CUTOFF:
            raise ValueError("Price source publication exceeds cutoff")
    for snapshot_id in selected.snapshot_id.unique():
        snapshot = _required(manifest["snapshots"], snapshot_id)
        _verified_path(root, snapshot)
        if (
            not selected.loc[selected.snapshot_id.eq(snapshot_id), "snapshot_sha256"]
            .eq(snapshot["sha256"])
            .all()
        ):
            raise ValueError("Price index snapshot SHA-256 hash differs from manifest")
    dollar_basis = _required(selection, "regional_dollar_basis")
    if dollar_basis != "real_2024_USD":
        raise ValueError("regional_dollar_basis must explicitly preserve real_2024_USD")
    selected = selected.rename(columns={"index": "price_index"})
    selected["regional_base_year"] = regional_base
    selected["regional_dollar_basis"] = dollar_basis
    selected["base_year_bridge"] = bridge
    selected["bridge_real_price_ratio"] = 1.0
    selected.attrs.update(
        base_year_bridge={
            "from_year": regional_base,
            "to_year": source_base,
            "real_price_ratio": 1.0,
            "provenance_status": bridge,
            "observed": False,
        },
        regional_application="regional_2024_real_price_level_times_national_2025_relative_index",
        source_horizon=[2025, 2050],
        source_manifest=manifest,
    )
    first = ["year", "price_index", "source_id"]
    return selected[first + [c for c in selected if c not in first]]


def validate_points(
    points: pd.DataFrame, sources: Mapping, snapshots: Mapping, cutoff_date: str = "2026-09-16"
) -> pd.DataFrame:
    """Validate source observations/estimates/predictions, never synthesized points."""
    missing = set(POINT_COLUMNS) - set(points.columns)
    if missing or points.empty:
        raise ValueError(f"Missing source points or columns: {sorted(missing)}")
    result = points.copy()
    for column in POINT_COLUMNS:
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Source column {column} must be present and finite/nonempty")
    years = pd.to_numeric(result.year, errors="raise")
    if not np.isfinite(years).all() or (years % 1 != 0).any() or (years < 1900).any():
        raise ValueError("Source year must be a finite integer >= 1900")
    if any(isinstance(y, bool) for y in result.year):
        raise ValueError("Source year must be an integer, not boolean")
    result["year"] = years.astype(int)
    values = pd.to_numeric(result.value_twh, errors="raise")
    if not np.isfinite(values).all() or values.le(0).any():
        raise ValueError("Source value_twh must be finite and positive")
    result["value_twh"] = values.astype(float)
    if result.duplicated(["source_id", "source_case", "year"]).any():
        raise ValueError("duplicate source/case/year forecast points")
    if not result.prediction_or_observation.isin(
        ["observation", "historical_estimate", "prediction"]
    ).all():
        raise ValueError("Source prediction_or_observation is not a supported evidence kind")
    if not result.provenance_status.isin(["source_reported", "source_reported_approximate"]).all():
        raise ValueError("Normalized source points cannot contain interpolations or scenarios")
    cutoff = min(_publication_date(cutoff_date), PUBLICATION_CUTOFF)
    for sid in result.source_id.unique():
        meta = _required(sources, sid)
        if _publication_date(_required(meta, "publication_date")) > cutoff:
            raise ValueError(f"Source {sid} publication is after cutoff {cutoff}")
        for field in ("scope", "geography", "unit", "equipment", "url"):
            if not str(_required(meta, field)).strip():
                raise ValueError(f"Missing source {sid} {field}")
            if (
                field in result
                and not result.loc[result.source_id.eq(sid), field].eq(meta[field]).all()
            ):
                raise ValueError(f"Source {sid} {field} disagrees with manifest")
    for snapshot_id in result.snapshot_id.unique():
        snapshot = _required(snapshots, snapshot_id)
        for field in ("path", "sha256", "url"):
            _required(snapshot, field)
        if (
            "publication_date" in snapshot
            and _publication_date(snapshot["publication_date"]) > cutoff
        ):
            raise ValueError(f"Snapshot {snapshot_id} publication is after cutoff")
        if (
            "source_id" in snapshot
            and not result.loc[result.snapshot_id.eq(snapshot_id), "source_id"]
            .eq(snapshot["source_id"])
            .all()
        ):
            raise ValueError(f"Snapshot {snapshot_id} belongs to a different source")
    expected_hashes = result.snapshot_id.map(lambda sid: snapshots[sid]["sha256"])
    if "snapshot_sha256" in result and not result.snapshot_sha256.eq(expected_hashes).all():
        raise ValueError("Source point snapshot SHA-256 hash disagrees with manifest")
    result["snapshot_sha256"] = expected_hashes
    return result.sort_values(["source_id", "source_case", "year"]).reset_index(drop=True)


def _select(
    points: pd.DataFrame,
    sources: Mapping,
    selection: Mapping,
    scope: str,
    *,
    allow_scope_mismatch: bool = False,
) -> pd.DataFrame:
    sid = _required(selection, "source_id")
    case = _required(selection, "source_case")
    meta = _required(sources, sid)
    for field, expected in (("scope", scope), ("geography", "US"), ("unit", "TWh")):
        if meta[field] != expected:
            if field == "scope" and (scope, meta[field]) == (FACILITY_SCOPE, BROAD_FACILITY_SCOPE):
                if allow_scope_mismatch:
                    continue
                raise ValueError(
                    f"Source {sid} scope includes cryptocurrency; target scope excludes it. "
                    "No verified crypto subtraction is supplied. Set "
                    "demand.macro.allow_scope_mismatch_sensitivity=true only for "
                    "not-comparable broad-scope context, not model-ready demand."
                )
            raise ValueError(f"Source {sid} {field} must be {expected}, got {meta[field]}")
    subset = points[points.source_id.eq(sid) & points.source_case.eq(case)].copy()
    if subset.empty:
        raise ValueError(f"Missing source points for {sid}/{case}")
    return subset.sort_values("year")


def _join(*values) -> str:
    return "+".join(dict.fromkeys(str(v) for v in values))


def _at(points: pd.DataFrame, year: int, method: str) -> dict:
    if method not in ("linear", "log_linear", "none"):
        raise ValueError(f"Unknown source interpolation method: {method}")
    exact = points[points.year.eq(year)]
    if not exact.empty:
        left = right = exact.iloc[0]
        value = float(left.value_twh)
        status = left.provenance_status
        kind = left.prediction_or_observation
    else:
        before, after = points[points.year.lt(year)], points[points.year.gt(year)]
        if before.empty or after.empty or method == "none":
            raise ValueError(
                f"No source bracket/coverage for year {year}; extrapolation is prohibited"
            )
        left, right = before.iloc[-1], after.iloc[0]
        fraction = (year - left.year) / (right.year - left.year)
        a, b = float(left.value_twh), float(right.value_twh)
        value = a + fraction * (b - a) if method == "linear" else a * (b / a) ** fraction
        status = "bracket_interpolation"
        kind = (
            "prediction"
            if "prediction" in (left.prediction_or_observation, right.prediction_or_observation)
            else "historical_estimate"
        )
    return {
        "total_twh": value,
        "source_id": _join(left.source_id, right.source_id),
        "source_case": _join(left.source_case, right.source_case),
        "provenance_status": status,
        "prediction_or_observation": kind,
        "source_year_left": int(left.year),
        "source_year_right": int(right.year),
        "source_locator": _join(left.source_locator, right.source_locator),
        "source_snapshot_sha256": _join(left.snapshot_sha256, right.snapshot_sha256),
    }


def _trajectory(settings: Mapping, name: str, start: int, end: int) -> dict[int, float]:
    knots = _required(settings, name)
    if not isinstance(knots, Mapping) or not knots:
        raise ValueError(f"{name} needs explicit year/value knots")
    pairs = sorted((_year(y, name), float(v)) for y, v in knots.items())
    x, v = np.array(pairs, dtype=float).T
    if not np.isfinite(v).all() or x[0] > start or x[-1] < end:
        raise ValueError(f"{name} requires finite knots covering {start}-{end}")
    if name == "pue" and (v < 1).any():
        raise ValueError("pue must be >= 1")
    if (
        name in ("non_server_it_share", "server_efficiency_improvement")
        and ((v < 0) | (v >= 1)).any()
    ):
        raise ValueError(f"{name} must be in [0, 1)")
    if name == "activity_growth" and (v <= -1).any():
        raise ValueError("activity_growth must be > -1")
    years = range(start, end + 1)
    return dict(zip(years, np.interp(list(years), x, v)))


def _numeric_draw(value, name: str, minimum: float, maximum: float = np.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite numeric value")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return float(value)


def _sample_paths(root: Path, macro: Mapping, years, draw: Mapping) -> pd.DataFrame:
    if "macro_scenario" in draw:
        raise ValueError("Cannot supply both macro_scenario and macro_demand_quantile")
    quantile = _numeric_draw(draw["macro_demand_quantile"], "macro_demand_quantile", 0, 1)
    lower, upper = ("low", "reference") if quantile <= 0.5 else ("reference", "high")
    weight = 2 * quantile if quantile <= 0.5 else 2 * quantile - 1
    remaining_draw = {k: v for k, v in draw.items() if k != "macro_demand_quantile"}
    years = list(years)
    a = load_forecast(root, {**macro, "scenario": lower}, years, remaining_draw)
    b = load_forecast(root, {**macro, "scenario": upper}, years, remaining_draw)
    if not a.model_ready.all() or not b.model_ready.all():
        raise ValueError("Scenario sampling requires comparable scope-matched model-ready paths")
    if (
        not a.horizon.equals(b.horizon)
        or a.stock_reference_year.iloc[0] != b.stock_reference_year.iloc[0]
    ):
        raise ValueError("Scenario sampling requires matching horizons and stock reference years")
    out = a.copy()
    for field in (
        "total_twh",
        "total_avg_mw",
        "stock_reference_total_twh",
        "stock_reference_total_avg_mw",
    ):
        out[field] = (1 - weight) * a[field] + weight * b[field]
    for field in (
        "source_id",
        "source_case",
        "source_locator",
        "source_snapshot_sha256",
        "growth_provenance_status",
        "growth_anchor_provenance_status",
    ):
        out[field] = [_join(left, right) for left, right in zip(a[field], b[field])]
    out["scenario"] = f"sampled_{lower}_{upper}"
    out["scenario_quantile"] = quantile
    out["sampling_lower_scenario"], out["sampling_upper_scenario"] = lower, upper
    out["sampling_upper_weight"] = weight
    out["sampling_lower_provenance_status"] = a.provenance_status
    out["sampling_upper_provenance_status"] = b.provenance_status
    out["provenance_status"] = "scenario_sampling"
    out["path_provenance_status"] = "scenario_sampling"
    out["stock_reference_provenance_status"] = "scenario_sampling"
    out["stock_reference_path_provenance_status"] = "scenario_sampling"
    out["prediction_or_observation"] = "scenario"
    out["stock_reference_prediction_or_observation"] = "scenario"
    # Blending complete facility paths does not define one effective PUE or share.
    for field in (
        "pue",
        "non_server_it_share",
        "server_growth_index",
        "activity_growth",
        "server_efficiency_improvement",
    ):
        if field in out:
            out[field] = np.nan
    out["assumption_status"] = "scenario_sampling_not_a_statistical_confidence_quantile"
    out.attrs.update(
        forecast_settings={
            lower: a.attrs["forecast_settings"],
            upper: b.attrs["forecast_settings"],
        },
        scenario_interpretation="scenario sampling, not a statistical confidence quantile",
        sampling={"quantile": quantile, "lower": lower, "upper": upper, "upper_weight": weight},
    )
    return out


def load_forecast(
    root: Path | str, cfg: Mapping, years, draw: Mapping | None = None
) -> pd.DataFrame:
    """Return national annual facility electricity, with no realization rescaling.

    Primary cfg is the full base config containing demand.macro. A macro dict
    with scenario and forecasts_config is also accepted. draw['macro_scenario']
    may select a structural scenario; macro_demand_quantile instead blends the
    low/reference/high paths at knots 0/0.5/1. long_run_growth_rate overrides
    post-2050 net facility growth only when terminal settings explicitly allow it.
    Unrelated draw/config keys are ignored.
    Crypto-inclusive facility endpoints are rejected unless the explicit boolean
    macro.allow_scope_mismatch_sensitivity is true. Such paths keep their values
    but are tagged not_comparable and model_ready=False, including stock metadata.
    No crypto subtraction or scope harmonization is inferred.
    Every numerical modeling setting is required in the referenced YAML.
    """
    root = Path(root)
    macro = _required(_required(cfg, "demand"), "macro") if "demand" in cfg else cfg
    if draw is not None and "macro_demand_quantile" in draw:
        return _sample_paths(root, macro, years, draw)
    growth_override = None
    if draw is not None and "long_run_growth_rate" in draw:
        growth_override = _numeric_draw(draw["long_run_growth_rate"], "long_run_growth_rate", -1)
        if growth_override <= -1:
            raise ValueError("long_run_growth_rate must be > -1")
    config_path = root / _required(macro, "forecasts_config")
    with config_path.open() as stream:
        config = yaml.safe_load(stream)
    if _required(config, "schema_version") != 1:
        raise ValueError("Unsupported forecast schema_version")
    target_scope = _required(config, "target_scope")
    if target_scope != FACILITY_SCOPE:
        raise ValueError(f"National model target_scope must be {FACILITY_SCOPE}")
    allow_scope_mismatch = macro.get(
        "allow_scope_mismatch_sensitivity",
        _required(config, "allow_scope_mismatch_sensitivity"),
    )
    if not isinstance(allow_scope_mismatch, bool):
        raise ValueError("allow_scope_mismatch_sensitivity must be boolean")
    scenario = _required(macro, "scenario")
    if draw is not None and "macro_scenario" in draw:
        scenario = draw["macro_scenario"]
    scenarios = _required(config, "scenarios")
    if not isinstance(scenario, str) or scenario not in scenarios:
        raise ValueError(f"Unknown macro scenario: {scenario}")
    settings = scenarios[scenario]
    requested = [_year(y, "requested year") for y in years]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Requested years must be nonempty and cannot contain duplicates")
    requested.sort()
    stock_year = _year(_required(config, "stock_reference_year"), "stock_reference_year")
    hours = float(_required(config, "hours_per_year"))
    if not np.isfinite(hours) or hours <= 0:
        raise ValueError("hours_per_year must be finite and positive")
    manifest_path = root / _required(config, "manifest")
    with manifest_path.open() as stream:
        manifest = json.load(stream)
    normalized_path = _verified_path(root, _required(manifest, "normalized"))
    sources, snapshots = _required(manifest, "sources"), _required(manifest, "snapshots")
    for snapshot in snapshots.values():
        _verified_path(root, snapshot)
    points = validate_points(
        pd.read_csv(normalized_path), sources, snapshots, _required(manifest, "cutoff_date")
    )

    near = _required(settings, "near_term")
    near_points = _select(
        points, sources, near, target_scope, allow_scope_mismatch=allow_scope_mismatch
    )
    if "history_anchor" in near:
        historical = near["history_anchor"]
        hist = _select(
            points, sources, historical, target_scope, allow_scope_mismatch=allow_scope_mismatch
        )
        hist = hist[hist.year.eq(_year(_required(historical, "year"), "history_anchor year"))]
        if len(hist) != 1 or hist.iloc[0].prediction_or_observation not in (
            "observation",
            "historical_estimate",
        ):
            raise ValueError("Missing historical anchor evidence")
        near_points = pd.concat([hist, near_points]).sort_values("year")
    if near_points.year.duplicated().any():
        raise ValueError("duplicate near-term source years")
    facility_scopes = {sid: sources[sid]["scope"] for sid in near_points.source_id.unique()}
    mismatch_sources = [sid for sid, scope in facility_scopes.items() if scope != target_scope]
    interpolation = _required(near, "interpolation")
    growth = _required(settings, "indexed_growth")
    growth_points = _select(points, sources, growth, "server_only")
    anchor_year = _year(_required(growth, "anchor_year"), "anchor_year")
    end_year = _year(_required(growth, "end_year"), "indexed end_year")
    if anchor_year != int(near_points.year.max()) or not anchor_year < end_year <= 2050:
        raise ValueError("Indexed horizon must start at the final near-term anchor and end by 2050")
    anchor = _at(near_points, anchor_year, interpolation)
    if anchor["provenance_status"] == "bracket_interpolation":
        raise ValueError("Facility anchor must be a source-reported point")
    growth_method = _required(growth, "interpolation")
    server_anchor = _at(growth_points, anchor_year, growth_method)
    _at(growth_points, end_year, growth_method)
    pue = _trajectory(growth, "pue", anchor_year, end_year)
    share = _trajectory(growth, "non_server_it_share", anchor_year, end_year)

    terminal = _required(settings, "terminal")
    if growth_override is not None and terminal.get("allow_growth_rate_override") is not True:
        raise ValueError("long_run_growth_rate requires terminal.allow_growth_rate_override: true")
    terminal_end = _year(_required(terminal, "end_year"), "terminal end_year")
    if end_year != 2050 or not end_year < terminal_end <= 2130:
        raise ValueError("Terminal horizon must follow 2050 and end no later than 2130")
    if max(*requested, stock_year) > terminal_end:
        raise ValueError(f"Requested horizon exceeds terminal end_year {terminal_end}")
    activity = _trajectory(terminal, "activity_growth", end_year, terminal_end)
    efficiency = _trajectory(terminal, "server_efficiency_improvement", end_year, terminal_end)
    terminal_pue = _trajectory(terminal, "pue", end_year, terminal_end)
    terminal_share = _trajectory(terminal, "non_server_it_share", end_year, terminal_end)
    if not np.isclose(pue[end_year], terminal_pue[end_year], atol=1e-12, rtol=0) or not np.isclose(
        share[end_year], terminal_share[end_year], atol=1e-12, rtol=0
    ):
        raise ValueError("Terminal pue and non_server_it_share must join continuously at 2050")
    if growth_override is not None:
        activity = dict.fromkeys(activity, growth_override)
        efficiency = dict.fromkeys(efficiency, 0.0)
        terminal_pue = dict.fromkeys(terminal_pue, pue[end_year])
        terminal_share = dict.fromkeys(terminal_share, share[end_year])

    def indexed(year):
        server = _at(growth_points, year, growth_method)
        factor = (
            server["total_twh"]
            / server_anchor["total_twh"]
            * pue[year]
            / pue[anchor_year]
            * (1 - share[anchor_year])
            / (1 - share[year])
        )
        return {
            **server,
            "total_twh": anchor["total_twh"] * factor,
            "source_id": _join(anchor["source_id"], server["source_id"]),
            "source_case": _join(anchor["source_case"], server["source_case"]),
            "source_locator": _join(anchor["source_locator"], server["source_locator"]),
            "source_snapshot_sha256": _join(
                anchor["source_snapshot_sha256"], server["source_snapshot_sha256"]
            ),
            "provenance_status": "indexed_growth_extrapolation",
            "growth_provenance_status": server["provenance_status"],
            "growth_anchor_provenance_status": server_anchor["provenance_status"],
            "prediction_or_observation": "scenario",
            "horizon": "indexed_2031_2050",
            "pue": pue[year],
            "non_server_it_share": share[year],
            "server_growth_index": server["total_twh"] / server_anchor["total_twh"],
        }

    needed = sorted(set([*requested, stock_year]))
    rows = {}
    for year in needed:
        if year <= anchor_year:
            row = _at(near_points, year, interpolation)
            row.update(
                horizon="near_term",
                growth_provenance_status="not_applicable",
                growth_anchor_provenance_status="not_applicable",
                pue=pue[year] if year == anchor_year else np.nan,
                non_server_it_share=share[year] if year == anchor_year else np.nan,
                server_growth_index=1.0 if year == anchor_year else np.nan,
            )
            rows[year] = row
        elif year <= end_year:
            rows[year] = indexed(year)
    if needed[-1] > end_year:
        last = indexed(end_year)
        for year in range(end_year + 1, needed[-1] + 1):
            total = (
                last["total_twh"]
                * (1 + activity[year])
                * (1 - efficiency[year])
                * terminal_pue[year]
                / terminal_pue[year - 1]
                * (1 - terminal_share[year - 1])
                / (1 - terminal_share[year])
            )
            row = {
                **last,
                "total_twh": total,
                "source_id": _join(
                    anchor["source_id"], growth["source_id"], "terminal_assumptions"
                ),
                "provenance_status": "terminal_scenario",
                "growth_provenance_status": "terminal_assumptions",
                "horizon": "terminal_2051_2060"
                if year <= 2060
                else "terminal_2061_2100"
                if year <= 2100
                else "terminal_2101_2130",
                "source_year_left": end_year,
                "source_year_right": end_year,
                "pue": terminal_pue[year],
                "non_server_it_share": terminal_share[year],
                "server_growth_index": np.nan,
                "terminal_method": "net_growth_rate_override"
                if growth_override is not None
                else "configured_activity_efficiency",
                "long_run_growth_rate": growth_override if growth_override is not None else np.nan,
                "activity_growth": activity[year],
                "server_efficiency_improvement": efficiency[year],
            }
            rows[year] = row
            last = row
    stock = rows[stock_year]
    out = pd.DataFrame([{"year": year, **rows[year]} for year in requested])
    if not np.isfinite(out.total_twh).all() or out.total_twh.le(0).any():
        raise ValueError("Computed national total must be finite and positive")
    out["total_avg_mw"] = out.total_twh * 1_000_000 / hours
    out["scenario"] = scenario
    out["geography"], out["scope"], out["unit"] = "US", target_scope, "TWh"
    out["target_scope"] = target_scope
    out["source_facility_scopes"] = _join(*facility_scopes.values())
    out["scope_mismatch_source_ids"] = _join(*mismatch_sources) if mismatch_sources else "none"
    out["model_ready"] = not mismatch_sources
    out["comparison_status"] = "not_comparable" if mismatch_sources else "same_scope"
    out["path_provenance_status"] = out.provenance_status
    out["stock_reference_year"] = stock_year
    out["stock_reference_total_twh"] = stock["total_twh"]
    out["stock_reference_total_avg_mw"] = stock["total_twh"] * 1_000_000 / hours
    out["stock_reference_provenance_status"] = stock["provenance_status"]
    out["stock_reference_path_provenance_status"] = stock["provenance_status"]
    out["stock_reference_prediction_or_observation"] = stock["prediction_or_observation"]
    out["assumption_status"] = settings.get(
        "assumption_status", "explicit_scenario_settings_not_calibrated"
    )
    if mismatch_sources:
        out["scope"] = (
            "mixed_facility_scopes_not_comparable"
            if len(set(facility_scopes.values())) > 1
            else BROAD_FACILITY_SCOPE
        )
        out["provenance_status"] = "scope_mismatch_sensitivity"
        out["stock_reference_provenance_status"] = "scope_mismatch_sensitivity"
        out["assumption_status"] = "not_comparable_no_crypto_subtraction;" + out.assumption_status
    required = ["year", "total_twh", "total_avg_mw", "scenario", "source_id", "provenance_status"]
    out = out[required + [c for c in out if c not in required]]
    out.attrs.update(
        manifest=manifest,
        forecast_settings=settings,
        forecasts_config=str(config_path),
        hours_per_year=hours,
        terminal_growth_override=growth_override,
        model_ready=not mismatch_sources,
        comparison_status="not_comparable" if mismatch_sources else "same_scope",
        source_facility_scopes=facility_scopes,
        scenario_interpretation=(
            "not-comparable scope-mismatch sensitivity, not model-ready demand"
            if mismatch_sources
            else "structural scenario, not a confidence interval"
        ),
        historical_anchors=near_points[
            near_points.prediction_or_observation.ne("prediction")
        ].to_dict("records"),
    )
    return out
