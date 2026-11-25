"""Post-run manufacturing, grid-delivery and LEU quantity diagnostics; no optimization.

``analyze_run(root, run_dir, out_dir)`` writes annual_constraints.csv and diagnostics.json,
and returns the latter as a dict. National rows contain manufacturing and fuel quantities;
regional rows contain grid-delivery quantities only. Do not add national grid totals to
their regional breakdown. A run without a whole plan writes a header-only annual table.

Physical COD is order + construction + construction delay, matching the fixed-O&M clock.
First cores are charged once at COD; average reloads occupy COD+1 through retirement-1.
This is a fleet-level fuel requirement proxy, including idle/partially sold plants, not
dispatch-dependent burnup. Grid delivery may be later, without extending physical life.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.commercialization.economics import delivery_year
from smr_dc_learning.commercialization.inputs import load_inputs
from smr_dc_learning.commercialization.policy import load_policy
from smr_dc_learning.commercialization.supply import build_supply, manufacturing_cap_modules

FUEL_CASES = {
    "repo": {"first_core_thm_per_module": 9.24, "reload_thm_per_module_year": 1.694,
             "source": "src/smr_dc_learning/learning/designs.py: ARCHETYPES.ipwr77.ops"},
    "larsen": {"first_core_thm_per_module": 9.1, "reload_thm_per_module_year": 2.05,
               "source": "Larsen et al., Energy Strategy Reviews 62, 101876 (2025), Table 6",
               "doi": "10.1016/j.esr.2025.101876",
               "url": "https://www.osti.gov/servlets/purl/2999032"},
}
FUEL_METRICS = ("first_core_thm", "reload_thm", "fuel_total_thm", "fuel_supply_ratio",
                "fuel_excess_thm")
ANNUAL_COLUMNS = [
    "scope", "region", "year", "ordered_plants", "ordered_modules", "cumulative_ordered_plants",
    "manufacturing_cap_modules", "manufacturing_cap_whole_plants",
    "manufacturing_usable_cap_modules", "manufacturing_utilization", "manufacturing_excess_modules",
    "new_cod_modules", "operating_modules", "reload_modules", "cumulative_cod_plants",
    "grid_new_delivery_mw", "leu_assumed_supply_thm",
    *(f"{case}_{metric}" for case in FUEL_CASES for metric in FUEL_METRICS),
]
FUEL_SUMMARY_KEYS = ("peak_demand_thm", "peak_demand_year", "max_supply_ratio",
                     "first_exceedance_year", "exceedance_years", "max_excess_thm")


def _read_csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return frame


def _integers(values: pd.Series, name: str) -> pd.Series:
    numbers = pd.to_numeric(values, errors="raise").astype(float)
    if not np.isfinite(numbers).all() or not np.allclose(numbers, numbers.round(), atol=1e-6, rtol=0):
        raise ValueError(f"{name} must contain finite integer values")
    return numbers.round().astype(int)


def _fuel_supply(root: Path, cfg: dict) -> tuple[dict, dict]:
    path = root / cfg["inputs"]["integrated_base"]
    content = path.read_bytes()
    entry = yaml.safe_load(content)["model"]["fuel_supply"]["classes"]["leu"]
    anchors = {int(k): float(v) for k, v in entry["supply_path_thm_per_yr"].items()}
    if not anchors or not all(np.isfinite(v) and v > 0 for v in anchors.values()):
        raise ValueError("The LEU supply comparison requires a nonempty positive tHM/year path")
    return anchors, dict(source_file=str(path), sha256=hashlib.sha256(content).hexdigest(),
                         source=entry.get("source"), evidence_status="structural_assumption",
                         capacity_limit_enforced=False, anchors_thm_per_year=anchors,
                         interpolation="linear; first/last anchor held outside anchor years",
                         interpretation="Assumed SMR-dedicated LEU fabrication supply, not observed US net available capacity")


def _grid_deliveries(root: Path, run: Path, cfg: dict, plants: pd.DataFrame,
                     construction: int, years: list[int]) -> tuple[pd.DataFrame, dict]:
    grid = plants.loc[plants["mode"] == "grid"].copy()
    info = dict(capacity_limit_evaluated=False, units="MW nameplate delivered in calendar year",
                interpretation="Quantity only; no regional grid headroom or throughput limit is tested")
    if grid.empty:
        grid["delivery_year"] = pd.Series(dtype=int)
        return grid, dict(info, year_source="no_grid_plants")
    if "delivery_year" in grid and grid.delivery_year.notna().all():
        grid["delivery_year"] = _integers(grid.delivery_year, "delivery_year")
        info["year_source"] = "plants.csv"
    else:
        # Saved production plants.csv omits delivery_year. Rebuild only regional supply,
        # using the same frozen inputs and policy lead factor, without assembling a MILP.
        inp = load_inputs(root, cfg)
        saved_meta = run / "run_meta.json"
        old_hashes = json.loads(saved_meta.read_text()).get("input_hashes", {}) if saved_meta.exists() else {}
        mismatched = [p for p, digest in old_hashes.items() if inp.hashes.get(p) != digest]
        if mismatched:
            raise ValueError(f"Frozen input hashes differ from run_meta.json: {mismatched}")
        policy = load_policy(root, cfg, inp.price_index, years)
        regions, _ = build_supply(inp, cfg, policy)
        lead = regions.set_index("region").lead_grid
        missing = sorted(set(grid.region) - set(lead.index))
        if missing:
            raise ValueError(f"No reconstructed grid lead for regions: {missing}")
        grid["delivery_year"] = [delivery_year(int(y), construction, float(lead[r]))
                                 for r, y in zip(grid.region, grid.year, strict=True)]
        info.update(year_source="reconstructed_frozen_inputs", input_hashes=dict(inp.hashes),
                    run_input_hashes_verified=bool(old_hashes))
    if (grid.delivery_year < grid.year + construction).any():
        raise ValueError("Grid delivery cannot precede physical construction completion")
    if (grid.delivery_year >= grid.retire).any():
        raise ValueError("Grid delivery must precede physical retirement")
    return grid, info


def _write(out: Path, annual: pd.DataFrame, meta: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    annual.reindex(columns=ANNUAL_COLUMNS).to_csv(out / "annual_constraints.csv", index=False)
    # JSON round-trip gives callers exactly the saved representation, including year keys.
    payload = json.dumps(meta, indent=2, allow_nan=False)
    (out / "diagnostics.json").write_text(payload + "\n")
    return json.loads(payload)


def analyze_run(root: Path, run_dir: Path, out_dir: Path) -> dict:
    """Read a saved single-run result, write two diagnostic artifacts, return JSON metadata.

    No solver is called. Missing/corrupt complete-plan inputs raise rather than becoming
    zero deployment. Infeasible/unresolved/failed-market runs yield ``unavailable``.
    Time-limited whole incumbents can be diagnosed but are not certified optimal.
    """
    root, run, out = Path(root), Path(run_dir), Path(out_dir)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    summary = json.loads((run / "summary.json").read_text())
    failed = summary.get("failed_year")
    if failed is None:
        failed = (summary.get("solver_meta") or {}).get("failed_year")
    objective = summary.get("objective_usd")
    available = (summary.get("status") in ("optimal", "time_limit")
                 and objective is not None and bool(np.isfinite(objective))
                 and not summary.get("unresolved", False) and failed is None)
    meta = dict(
        schema_version=1, status="available" if available else "unavailable",
        reason=None if available else "No whole plan: infeasible, unresolved, no incumbent, or a failed market year",
        run_dir=str(run.resolve()), plan_status=summary.get("status"),
        model_fingerprint=summary.get("model_fingerprint"), whole_plan=available,
        funding={k: summary.get(k) for k in ("peak_deficit_usd", "peak_deficit_year", "payback_year")},
        funding_convention="Exact summary.json copy: peak_deficit_usd is the nonpositive minimum cumulative undiscounted cash, in 2024 USD; no financing constraint",
        manufacturing=dict(peak_utilization=None, peak_utilization_year=None, exceedance_years=None),
        fuel={k: dict.fromkeys(FUEL_SUMMARY_KEYS) for k in FUEL_CASES},
        grid_delivery=dict(capacity_limit_evaluated=False, year_source=None),
        fuel_supply=None,
        fuel_coefficients=FUEL_CASES,
        timing=dict(
            physical_cod="order_year + construction_years + construction_delay_years",
            first_core="once at physical COD; no reload in the same year",
            reload="annual average in COD+1,...,COD+economic_life_years-1",
            retirement="COD+economic_life_years, exclusive of fuel use; grid delay does not extend life",
            caveat="Timing proxy: annual fleet-average reloads include idle/partially sold capacity, not actual burnup; physical initial loading and discrete refuelling schedules require validation",
        ),
        units=dict(fuel="tHM/year of fabricated LEU product; not natural uranium, U3O8, or SWU",
                   grid="MW nameplate, without capacity-factor or contract-fill discounts",
                   manufacturing="modules and whole plants by order year"),
        references=dict(nuscale="https://www.nuscalepower.com/products/nuscale-power-module",
                        larsen="https://doi.org/10.1016/j.esr.2025.101876"),
        annual_layout="National rows hold fuel/manufacturing and grid totals; region rows only break down grid totals. Never sum both scopes.",
    )
    if not available:
        return _write(out, pd.DataFrame(columns=ANNUAL_COLUMNS), meta)

    p, h = cfg["plant"], cfg["horizon"]
    if p["design"] != "ipwr77" or not np.isclose(float(p["module_mwe"]), 77.0):
        raise ValueError("These LEU coefficients apply only to the ipwr77 77-MWe design")
    modules = int(p["modules_per_plant"])
    construction = int(p["construction_years"]) + int(p["construction_delay_years"])
    lifetime = int(p["economic_life_years"])
    first, last = int(h["first_order_year"]), int(h["last_order_year"])
    order_years = list(range(first, last + 1))
    plants = _read_csv(run / "plants.csv", ("region", "mode", "year", "n_plants"))
    cohorts = _read_csv(run / "cohorts.csv", ("year", "npv_pv_usd"))
    plants["year"] = _integers(plants.year, "plant order year")
    plants["n_plants"] = _integers(plants.n_plants, "n_plants")
    cohorts["year"] = _integers(cohorts.year, "cohort year")
    if cohorts.year.duplicated().any() or set(cohorts.year) != set(order_years):
        raise ValueError("cohorts.csv must cover each order year once for a whole plan")
    if (plants.n_plants < 0).any() or not plants.year.between(first, last).all():
        raise ValueError("Plant counts must be nonnegative and orders within the configured horizon")
    if plants[["region", "mode"]].isna().any().any() or plants.duplicated(["region", "mode", "year"]).any():
        raise ValueError("Plant rows require nonmissing unique (region, mode, year) keys")
    if not (plants["mode"].eq("grid") | plants["mode"].str.startswith("colo:")).all():
        raise ValueError("Unrecognized plant delivery mode")
    plants = plants[plants.n_plants > 0].copy()
    total = int(plants.n_plants.sum()) * modules
    if summary.get("total_modules") is None or not np.isclose(total, float(summary["total_modules"]), rtol=0, atol=1e-6):
        raise ValueError("plants.csv module total disagrees with summary.json")
    plants["cod"] = plants.year + construction
    plants["retire"] = plants.cod + lifetime
    plants["modules"] = plants.n_plants * modules
    grid, meta["grid_delivery"] = _grid_deliveries(root, run, cfg, plants, construction, order_years)
    grid["mw"] = grid.n_plants * modules * float(p["module_mwe"])
    anchors, meta["fuel_supply"] = _fuel_supply(root, cfg)
    end = max(last, int(plants.retire.max()) if len(plants) else last,
              int(grid.delivery_year.max()) if len(grid) else last)
    years = list(range(first, end + 1))
    meta["report_years"] = dict(first=first, last=end)
    caps = manufacturing_cap_modules(cfg, order_years)
    orders = plants.groupby("year").n_plants.sum()
    connected = grid.groupby("delivery_year").mw.sum()
    anchor_years = sorted(anchors)
    cumulative = 0
    rows = []
    for y in years:
        ordered = int(orders.get(y, 0))
        cumulative += ordered
        cap = int(caps[y]) if y in caps else None
        whole = cap // modules if cap is not None else None
        usable = whole * modules if whole is not None else None
        new = int(plants.loc[plants.cod == y, "modules"].sum())
        operating = int(plants.loc[(plants.cod <= y) & (y < plants.retire), "modules"].sum())
        supply = float(np.interp(y, anchor_years, [anchors[a] for a in anchor_years]))
        row = dict(scope="national", region="ALL", year=y, ordered_plants=ordered,
                   ordered_modules=ordered * modules, cumulative_ordered_plants=cumulative,
                   manufacturing_cap_modules=cap, manufacturing_cap_whole_plants=whole,
                   manufacturing_usable_cap_modules=usable,
                   manufacturing_utilization=ordered * modules / usable if usable else None,
                   manufacturing_excess_modules=max(0, ordered * modules - usable) if usable is not None else None,
                   new_cod_modules=new, operating_modules=operating, reload_modules=operating - new,
                   cumulative_cod_plants=int(plants.loc[plants.cod <= y, "n_plants"].sum()),
                   grid_new_delivery_mw=float(connected.get(y, 0.0)), leu_assumed_supply_thm=supply)
        for case, rates in FUEL_CASES.items():
            core = new * rates["first_core_thm_per_module"]
            reload = (operating - new) * rates["reload_thm_per_module_year"]
            row.update({f"{case}_first_core_thm": core, f"{case}_reload_thm": reload,
                        f"{case}_fuel_total_thm": core + reload,
                        f"{case}_fuel_supply_ratio": (core + reload) / supply,
                        f"{case}_fuel_excess_thm": max(0.0, core + reload - supply)})
        rows.append(row)
    national = pd.DataFrame(rows).set_index("year", drop=False)
    used = national.manufacturing_utilization.dropna()
    maximum = float(used.max()) if len(used) else None
    meta["manufacturing"] = dict(peak_utilization=maximum,
                                  peak_utilization_year=int(used.idxmax()) if maximum else None,
                                  exceedance_years=national.index[national.manufacturing_excess_modules > 0].tolist())
    for case in FUEL_CASES:
        fuel, excess = national[f"{case}_fuel_total_thm"], national[f"{case}_fuel_excess_thm"]
        exceeded = national.index[excess > 1e-9].tolist()
        peak = float(fuel.max())
        meta["fuel"][case] = dict(peak_demand_thm=peak,
                                   peak_demand_year=int(fuel.idxmax()) if peak > 0 else None,
                                   max_supply_ratio=float(national[f"{case}_fuel_supply_ratio"].max()),
                                   first_exceedance_year=exceeded[0] if exceeded else None,
                                   exceedance_years=exceeded, max_excess_thm=float(excess.max()))
    for region, group in grid.groupby("region", sort=True):
        by_year = group.groupby("delivery_year").mw.sum()
        rows.extend(dict(scope="region", region=region, year=y,
                         grid_new_delivery_mw=float(by_year.get(y, 0.0))) for y in years)
    return _write(out, pd.DataFrame(rows, columns=ANNUAL_COLUMNS), meta)
