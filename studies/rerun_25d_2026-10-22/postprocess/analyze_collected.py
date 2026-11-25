"""Read the central collector output; summarize quantities without solving or constraints.

Funding, LEU and grid-delivery peaks of the fixed-manufacturing batch from collect_diagnostics.py fixed, labelled by
manufacturing_summary.csv of analyze_fixed_manufacturing.py (run both first). The supply paths are read from the data
root the collector used (this repository for 25d). Writes analysis_*.csv, analysis_notes.md and analysis_metadata.json
into the collector folder; the notes state findings computed from the data, and a run without grid plants or without a
funding need does not break the peak fields.

Usage: python analyze_collected.py [--dir ANALYSIS/diagnostics_fixed]
                                   [--manufacturing ANALYSIS/fixed_manufacturing/manufacturing_summary.csv]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402

diag_common.single_thread_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from layout import ANALYSIS, at  # noqa: E402

GROUPS = [("B1", "threshold_plus20"), ("B1", "delta150"), ("B2", "threshold_plus20"), ("B2", "delta150")]
N_RUNS = 24   # 4 groups x 3 growths x 2 national caps


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integer_or_none(value):
    return None if pd.isna(value) else int(value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ANALYSIS / "diagnostics_fixed")
    ap.add_argument("--manufacturing", type=Path, default=ANALYSIS / "fixed_manufacturing" / "manufacturing_summary.csv")
    args = ap.parse_args()
    HERE = diag_common.check_out_dir(args.dir)
    collector = json.loads((HERE / "metadata.json").read_text())
    assert collector["completed"] == N_RUNS and collector.get("only") is None
    assert not collector["errors"] and not collector["invalid_inputs"] and not collector["criterion_disagreements"]
    root = at(collector["analysis_data_roots"]["fixed_manufacturing"])
    source_files = [HERE / name for name in ("metadata.json", "constraint_summary.csv", "sustained_summary.csv")]
    source_files += sorted((HERE / "constraints").rglob("annual_constraints.csv"))
    source_files += sorted((HERE / "constraints").rglob("diagnostics.json"))
    source_files += [args.manufacturing, root / "config/integrated/base.yaml", root / "config/integrated/experiments.yaml"]
    original_hashes = {str(path): digest(path) for path in source_files}
    base_cfg = yaml.safe_load((root / "config/integrated/base.yaml").read_text())
    experiment_cfg = yaml.safe_load((root / "config/integrated/experiments.yaml").read_text())
    supply_paths = {
        "base": base_cfg["model"]["fuel_supply"]["classes"]["leu"]["supply_path_thm_per_yr"],
        "fuel_half": experiment_cfg["experiments"]["I_supply_chain"]["cells"]["fuel_half"]["fuel_supply"]["classes"]["leu"]["supply_path_thm_per_yr"],
    }
    supplies = {key: {int(year): float(value) for year, value in path.items()} for key, path in supply_paths.items()}
    assert supplies["base"].keys() == supplies["fuel_half"].keys()
    assert all(supplies["fuel_half"][year] == 0.5 * value for year, value in supplies["base"].items())
    constraints = pd.read_csv(HERE / "constraint_summary.csv")
    constraints["run_id"] = constraints.run_dir.map(lambda path: Path(path).name)
    design = pd.read_csv(args.manufacturing)
    labels = ["run_id", "base", "price_band", "delta_usd_per_mwh", "growth", "national_cap_multiplier", "mip_gap"]
    constraints = constraints.merge(design[labels], on="run_id", validate="one_to_one")
    assert len(constraints) == N_RUNS and constraints.status.eq("available").all() and constraints.whole_plan.all()
    funding_check = pd.read_csv(HERE / "sustained_summary.csv").set_index("run_dir")
    runs, fuel, grid_rows = [], [], []
    for _, source in constraints.sort_values("run_id").iterrows():
        label = {key: source[key] for key in labels}
        annual = pd.read_csv(HERE / "constraints" / "fixed_manufacturing" / source.run_id / "annual_constraints.csv")
        national = annual.loc[annual.scope.eq("national")].copy().sort_values("year")
        regional = annual.loc[annual.scope.eq("region")].copy().sort_values(["year", "region"])
        assert not national.year.duplicated().any()
        assert not regional[["region", "year"]].duplicated().any()
        regional_sum = regional.groupby("year").grid_new_delivery_mw.sum().reindex(national.year, fill_value=0).to_numpy()
        assert np.allclose(national.grid_new_delivery_mw, regional_sum, atol=1e-8, rtol=0)
        funding_raw = float(source["funding.peak_deficit_usd"])
        assert funding_raw <= 0
        saved = funding_check.loc[source.run_dir]
        assert funding_raw == float(saved.peak_deficit_usd_original)
        assert -funding_raw == float(saved.peak_funding_need_usd)
        for field in ["peak_deficit_year", "payback_year"]:
            assert integer_or_none(source[f"funding.{field}"]) == integer_or_none(saved[f"{field}_original"])
        national_peak = national.loc[national.grid_new_delivery_mw.idxmax()]
        region_peak = regional.loc[regional.grid_new_delivery_mw.idxmax()] if len(regional) else None
        run = dict(label, plan_status=source.plan_status,
                   peak_deficit_usd_original=funding_raw,
                   peak_funding_need_usd=-funding_raw,
                   peak_funding_need_year=integer_or_none(source["funding.peak_deficit_year"]),
                   payback_year=integer_or_none(source["funding.payback_year"]),
                   grid_national_peak_mw=float(national_peak.grid_new_delivery_mw),
                   grid_national_peak_year=int(national_peak.year),
                   grid_region_peak_mw=float(region_peak.grid_new_delivery_mw) if region_peak is not None else 0.0,
                   grid_region_peak_year=int(region_peak.year) if region_peak is not None else None,
                   grid_peak_region=region_peak.region if region_peak is not None else None)
        for region, years in regional.groupby("region"):
            peak = years.loc[years.grid_new_delivery_mw.idxmax()]
            grid_rows.append(dict(label, region=region, peak_annual_grid_delivery_mw=float(peak.grid_new_delivery_mw),
                                  peak_year=int(peak.year), peak_years_json=json.dumps(years.loc[years.grid_new_delivery_mw.eq(peak.grid_new_delivery_mw), "year"].astype(int).tolist()),
                                  total_grid_delivery_mw=float(years.grid_new_delivery_mw.sum())))
        for coefficient in ["repo", "larsen"]:
            demand = national[f"{coefficient}_fuel_total_thm"]
            peak = national.loc[demand.idxmax()]
            assert np.isclose(float(peak[f"{coefficient}_fuel_total_thm"]), source[f"fuel.{coefficient}.peak_demand_thm"])
            run[f"{coefficient}_fuel_peak_thm_per_year"] = float(peak[f"{coefficient}_fuel_total_thm"])
            run[f"{coefficient}_fuel_peak_year"] = int(peak.year)
            run[f"{coefficient}_first_core_at_peak_thm"] = float(peak[f"{coefficient}_first_core_thm"])
            run[f"{coefficient}_reload_at_peak_thm"] = float(peak[f"{coefficient}_reload_thm"])
            for path_name, anchors in supplies.items():
                years = sorted(anchors)
                supply = pd.Series(np.interp(national.year, years, [anchors[year] for year in years]), index=national.index)
                if path_name == "base":
                    assert np.allclose(supply, national.leu_assumed_supply_thm, atol=1e-8, rtol=0)
                ratio = demand / supply
                excess = (demand - supply).clip(lower=0)
                exceed_years = national.loc[excess.gt(1e-8), "year"].astype(int).tolist()
                ratio_index = ratio.idxmax()
                excess_index = excess.idxmax()
                if path_name == "base":
                    assert np.isclose(ratio.max(), source[f"fuel.{coefficient}.max_supply_ratio"])
                    assert exceed_years == json.loads(source[f"fuel.{coefficient}.exceedance_years"])
                fuel.append(dict(label, coefficient_case=coefficient, assumed_supply_path=path_name,
                                 any_exceedance=bool(exceed_years), n_exceedance_years=len(exceed_years),
                                 first_exceedance_year=exceed_years[0] if exceed_years else None,
                                 last_exceedance_year=exceed_years[-1] if exceed_years else None,
                                 exceedance_years_json=json.dumps(exceed_years),
                                 max_supply_ratio=float(ratio.max()), max_supply_ratio_year=int(national.loc[ratio_index, "year"]),
                                 demand_at_max_ratio_thm=float(demand.loc[ratio_index]), supply_at_max_ratio_thm=float(supply.loc[ratio_index]),
                                 max_excess_thm_per_year=float(excess.max()),
                                 max_excess_year=int(national.loc[excess_index, "year"]) if exceed_years else None,
                                 fuel_peak_thm_per_year=float(demand.max()), fuel_peak_year=int(peak.year),
                                 first_core_at_fuel_peak_thm=float(peak[f"{coefficient}_first_core_thm"]),
                                 reload_at_fuel_peak_thm=float(peak[f"{coefficient}_reload_thm"])))
        runs.append(run)

    run_df, fuel_df, grid_df = pd.DataFrame(runs), pd.DataFrame(fuel), pd.DataFrame(grid_rows)
    group_rows, fuel_groups, regional_groups = [], [], []
    for base, band in GROUPS:
        group = run_df.loc[run_df.base.eq(base) & run_df.price_band.eq(band)]
        common = dict(base=base, price_band=band, delta_usd_per_mwh=float(group.delta_usd_per_mwh.iloc[0]), n_runs=len(group))
        funding_max = group.loc[group.peak_funding_need_usd.idxmax()]
        national_max = group.loc[group.grid_national_peak_mw.idxmax()]
        regional_max = group.loc[group.grid_region_peak_mw.idxmax()]
        row = dict(common, funding_need_min_usd=float(group.peak_funding_need_usd.min()),
                   funding_need_max_usd=float(group.peak_funding_need_usd.max()), funding_need_max_run_id=funding_max.run_id,
                   funding_need_max_year=integer_or_none(funding_max.peak_funding_need_year),
                   funding_peak_years_json=json.dumps(sorted(int(y) for y in group.peak_funding_need_year.dropna().unique())),
                   payback_min_year=integer_or_none(group.payback_year.min()), payback_max_year=integer_or_none(group.payback_year.max()),
                   grid_national_max_annual_mw=float(national_max.grid_national_peak_mw),
                   grid_national_peak_year=int(national_max.grid_national_peak_year), grid_national_peak_run_id=national_max.run_id,
                   grid_region_max_annual_mw=float(regional_max.grid_region_peak_mw),
                   grid_region_peak_region=regional_max.grid_peak_region, grid_region_peak_year=integer_or_none(regional_max.grid_region_peak_year),
                   grid_region_peak_run_id=regional_max.run_id)
        for coefficient in ["repo", "larsen"]:
            name = f"{coefficient}_fuel_peak_thm_per_year"
            peak = group.loc[group[name].idxmax()]
            row[f"{coefficient}_fuel_peak_min_thm_per_year"] = float(group[name].min())
            row[f"{coefficient}_fuel_peak_max_thm_per_year"] = float(peak[name])
            row[f"{coefficient}_fuel_peak_max_year"] = int(peak[f"{coefficient}_fuel_peak_year"])
            row[f"{coefficient}_fuel_peak_max_run_id"] = peak.run_id
            for path_name in supplies:
                subset = fuel_df.loc[fuel_df.base.eq(base) & fuel_df.price_band.eq(band) & fuel_df.coefficient_case.eq(coefficient) & fuel_df.assumed_supply_path.eq(path_name)]
                worst = subset.loc[subset.max_supply_ratio.idxmax()]
                exceeded = subset.loc[subset.any_exceedance]
                fuel_groups.append(dict(common, coefficient_case=coefficient, assumed_supply_path=path_name,
                                        n_runs_exceeding=int(subset.any_exceedance.sum()),
                                        exceeding_run_ids_json=json.dumps(exceeded.run_id.tolist()),
                                        max_supply_ratio=float(worst.max_supply_ratio), max_supply_ratio_year=int(worst.max_supply_ratio_year),
                                        max_supply_ratio_run_id=worst.run_id,
                                        first_exceedance_year=int(exceeded.first_exceedance_year.min()) if len(exceeded) else None,
                                        last_exceedance_year=int(exceeded.last_exceedance_year.max()) if len(exceeded) else None,
                                        max_excess_thm_per_year=float(subset.max_excess_thm_per_year.max())))
        group_rows.append(row)
        regional = grid_df.loc[grid_df.base.eq(base) & grid_df.price_band.eq(band)] if len(grid_df) else grid_df
        for region, subset in regional.groupby("region") if len(regional) else []:
            peak = subset.loc[subset.peak_annual_grid_delivery_mw.idxmax()]
            ties = subset.loc[subset.peak_annual_grid_delivery_mw.eq(peak.peak_annual_grid_delivery_mw)]
            regional_groups.append(dict(common, region=region, max_annual_grid_delivery_mw=float(peak.peak_annual_grid_delivery_mw),
                                        peak_year=int(peak.peak_year), peak_run_id=peak.run_id,
                                        peak_ties_json=json.dumps(ties[["run_id", "peak_years_json"]].to_dict("records")),
                                        n_runs_with_grid_in_region=len(subset)))

    group_df, fuel_group_df, regional_df = pd.DataFrame(group_rows), pd.DataFrame(fuel_groups), pd.DataFrame(regional_groups)
    regional_global = (regional_df.loc[regional_df.groupby("region").max_annual_grid_delivery_mw.idxmax()].sort_values("max_annual_grid_delivery_mw", ascending=False)
                       if len(regional_df) else regional_df)
    for name, frame in [("analysis_runs.csv", run_df), ("analysis_groups.csv", group_df),
                        ("analysis_fuel_paths.csv", fuel_df), ("analysis_fuel_groups.csv", fuel_group_df),
                        ("analysis_regional_grid_peaks.csv", regional_df), ("analysis_regional_global_peaks.csv", regional_global)]:
        frame.to_csv(HERE / name, index=False)

    def yr(value):
        return "—" if value is None or pd.isna(value) else str(int(value))

    def cell(r) -> str:
        return f"{r['base']}, Delta {r['delta_usd_per_mwh']:.6f}, {r['growth']:.0%} growth, national cap x{r['national_cap_multiplier']:.0f}"

    status = design.status.value_counts().to_dict() if "status" in design else {}
    fuel_coefficients = json.loads(next((HERE / "constraints").rglob("diagnostics.json")).read_text())["fuel_coefficients"]
    anchor_years = sorted(supplies["base"])
    path_text = {key: "/".join(f"{supplies[key][y]:g}" for y in anchor_years) for key in supplies}
    supply_text = (f"base is {path_text['base']} tHM/yr in {'/'.join(map(str, anchor_years))}, "
                   f"fuel_half {path_text['fuel_half']}; linear interpolation, flat after the last year")
    by_id = run_df.set_index("run_id")
    top = run_df.loc[run_df.peak_funding_need_usd.idxmax()]
    reference = run_df.loc[run_df.base.eq(top.base) & run_df.price_band.eq(top.price_band) & run_df.growth.eq(0.2) & run_df.national_cap_multiplier.eq(1.0)].iloc[0]
    national_top = run_df.loc[run_df.grid_national_peak_mw.idxmax()]
    region_top = run_df.loc[run_df.grid_region_peak_mw.idxmax()]
    gap = design.mip_gap.max()
    notes = ["# Fixed-manufacturing experiment: fuel, regional grid and funding diagnostics", "",
             f"This analysis only reads the {len(run_df)} complete plans saved by the collector; nothing is re-solved and no original output is changed. {status.get('optimal', 0)} cells have main status optimal and {status.get('time_limit', 0)} time_limit; the largest main gap is {gap*100:.8f}%. What follows describes the quantities and cash of the saved incumbents. Each of the four groups holds 6 cells: growth 20%/30%/40% times the national manufacturing cap at its original value or doubled.", "",
             "## Funding and delivery peaks of the four groups", "",
             "Funding is the positive amount of the lowest point of full-life undiscounted cumulative cash in 2024 USD; the billion USD in the table are not NPV, and the years are payment years. The payback year is the first year after the lowest point in which cumulative cash returns to non-negative. Post-contract tail, merchant cash and the original policy cash are kept, and future revenue is not credited in advance; operating-year cash is paid in the following year, as in the model. There is no financing constraint and no flexible L3 support injection.", "",
             "| Base / Delta USD/MWh | Peak funding need range, billion USD | Peak deficit year per cell | Payback year range | National annual delivery peak MW / year | Largest single-region annual delivery MW / region / year |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in group_rows:
        notes.append(f"| {row['base']} / {row['delta_usd_per_mwh']:.6f} | {row['funding_need_min_usd']/1e9:.3f}–{row['funding_need_max_usd']/1e9:.3f} | {row['funding_peak_years_json']} | {yr(row['payback_min_year'])}–{yr(row['payback_max_year'])} | {row['grid_national_max_annual_mw']:.0f} / {row['grid_national_peak_year']} | {row['grid_region_max_annual_mw']:.0f} / {row['grid_region_peak_region'] or '—'} / {yr(row['grid_region_peak_year'])} |")
    notes += ["", f"The largest funding need of the batch is {top.peak_funding_need_usd/1e9:.9f} billion USD ({cell(top)}) in {yr(top.peak_funding_need_year)}; payback year {yr(top.payback_year)}. At the same price, 20% growth with the original cap needs {reference.peak_funding_need_usd/1e9:.9f} billion USD in {yr(reference.peak_funding_need_year)}, payback year {yr(reference.payback_year)}. Earlier deployment can raise both the NPV and the up-front funding need; an NPV gain does not mean that financing is obtained automatically.", "",
              f"The grid tables count only the nameplate MW of newly delivered grid-mode plants, not multiplied by availability or contract fill; colo plants are not included. The national row equals the sum of the regional rows, which this analysis checks for every run and year; the two scopes are never added. Peak years can differ between regions and scenarios, so regional peaks cannot be added into a national peak. The largest national delivery peak is {national_top.grid_national_peak_mw:.0f} MW/yr ({yr(national_top.grid_national_peak_year)}, {national_top.run_id}); the largest single region is {region_top.grid_peak_region or '—'} at {region_top.grid_region_peak_mw:.0f} MW/yr ({yr(region_top.grid_region_peak_year)}, {region_top.run_id}); the other regional peaks with their runs and years are listed in analysis_regional_grid_peaks.csv. They are not evidence of verified regional interconnection capacity or of meeting a grid limit.", "",
              f"Taking each region's peak across the batch, the top six are below; each row is only the largest delivery of that region in one plan and one year, and the rows cannot be added. All {len(regional_global)} regions are in analysis_regional_global_peaks.csv; the four groups and all ties are in analysis_regional_grid_peaks.csv.", "",
              "| Region | Annual delivery peak MW | Year | A run reaching the peak |", "| --- | --- | --- | --- |"]
    for row in regional_global.head(6).itertuples():
        notes.append(f"| {row.region} | {row.max_annual_grid_delivery_mw:.0f} | {row.peak_year} | {row.peak_run_id} |")
    repo, larsen = fuel_coefficients["repo"], fuel_coefficients["larsen"]
    notes += ["", "## LEU quantities and the assumed supply paths", "",
              f"Both coefficient sets apply to the LEU product of the ipwr77 light-water reactor: repository first core {repo['first_core_thm_per_module']:g} tHM/module and average reload {repo['reload_thm_per_module_year']:g} tHM/module-year; Larsen first core {larsen['first_core_thm_per_module']:g} and reload {larsen['reload_thm_per_module_year']:g}. First cores and reloads of one year are accounted separately; the first core is counted once in the physical COD year, reloads from COD+1 to the year before retirement, with no reload in year 0, and grid delay does not extend the physical life. The annual reload is an average proxy that includes idle or partly sold capacity, not a burnup calculation; the timing of the first load and the discrete reload cycle still need verification. [Larsen et al. (2025), Table 6](https://www.osti.gov/servlets/purl/2999032), [DOI](https://doi.org/10.1016/j.esr.2025.101876).", "",
              f"tHM/yr is the heavy metal of finished LEU fuel product, not natural uranium, U3O8 or SWU; HALEU shortage constraints do not apply to this design. The supply paths below are structural assumptions of an earlier configuration, not observed idle US capacity and not procurement allocated to SMRs: {supply_text}. fuel_unconstrained has no finite limit to exceed; no prior probability distribution is introduced.", "",
              "| Base / Delta | Repository annual demand peak range tHM/yr | Larsen annual demand peak range tHM/yr | Cells exceeding base, repository/Larsen | Cells exceeding fuel_half, repository/Larsen |", "| --- | --- | --- | --- | --- |"]
    for row in group_rows:
        f = fuel_group_df.loc[fuel_group_df.base.eq(row["base"]) & fuel_group_df.price_band.eq(row["price_band"])]
        counts = {(r.coefficient_case, r.assumed_supply_path): int(r.n_runs_exceeding) for r in f.itertuples()}
        n = row["n_runs"]
        notes.append(f"| {row['base']} / {row['delta_usd_per_mwh']:.6f} | {row['repo_fuel_peak_min_thm_per_year']:.3f}–{row['repo_fuel_peak_max_thm_per_year']:.3f} | {row['larsen_fuel_peak_min_thm_per_year']:.3f}–{row['larsen_fuel_peak_max_thm_per_year']:.3f} | {counts['repo', 'base']}/{n}; {counts['larsen', 'base']}/{n} | {counts['repo', 'fuel_half']}/{n}; {counts['larsen', 'fuel_half']}/{n} |")
    exceed = {(c, p): int(fuel_df.loc[fuel_df.coefficient_case.eq(c) & fuel_df.assumed_supply_path.eq(p)].any_exceedance.sum())
              for c in ("repo", "larsen") for p in supplies}
    peaks = {c: run_df.loc[run_df[f"{c}_fuel_peak_thm_per_year"].idxmax()] for c in ("repo", "larsen")}
    notes += ["", f"Across the batch, base is exceeded in {exceed['repo', 'base']}/{len(run_df)} cells with the repository coefficients and {exceed['larsen', 'base']}/{len(run_df)} with Larsen; fuel_half in {exceed['repo', 'fuel_half']}/{len(run_df)} and {exceed['larsen', 'fuel_half']}/{len(run_df)}. The exceeding runs of each group with their first and last exceedance years are in analysis_fuel_groups.csv, and every exceedance year of every cell in analysis_fuel_paths.csv.", "",
              "The highest annual fuel demand of the batch is " + "; ".join(f"{p[f'{c}_fuel_peak_thm_per_year']:.3f} tHM/yr with the {c} coefficients ({cell(p)}, {int(p[f'{c}_fuel_peak_year'])}, first core/reload {p[f'{c}_first_core_at_peak_thm']:.3f}/{p[f'{c}_reload_at_peak_thm']:.3f} tHM)" for c, p in peaks.items()) + ". The annual demand peak and the largest demand/supply ratio are different measures; supply is lower early on, so the largest ratio can occur earlier. The largest ratio of each coefficient set and its timing follow; every exceedance year of every cell is saved in analysis_fuel_paths.csv.", ""]
    for coefficient in ["repo", "larsen"]:
        subset = fuel_df.loc[fuel_df.coefficient_case.eq(coefficient) & fuel_df.assumed_supply_path.eq("base")]
        worst = subset.loc[subset.max_supply_ratio.idxmax()]
        notes.append(f"- {coefficient}: the largest demand/supply under base is {worst.max_supply_ratio:.6f}, in {int(worst.max_supply_ratio_year)}, {worst.run_id}; demand that year {worst.demand_at_max_ratio_thm:.3f} and assumed supply {worst.supply_at_max_ratio_thm:.3f} tHM. Under half the same plan and year give a ratio of {2*worst.max_supply_ratio:.6f}.")
    notes += ["",
              "## Outputs and checks", "",
              f"analysis_runs.csv holds the funding, fuel and grid peaks of the {len(run_df)} cells; analysis_groups.csv the ranges of the four groups; analysis_fuel_paths.csv {len(fuel_df)} run x coefficient x supply path comparisons; analysis_fuel_groups.csv {len(fuel_group_df)} group supply comparisons; analysis_regional_grid_peaks.csv the regional peaks of each group with every tied run and year. The hashes of the collector files, annual tables, diagnostics and supply path files are in analysis_metadata.json and were identical before and after the computation. No solver was called.", ""]
    (HERE / "analysis_notes.md").write_text("\n".join(notes))
    assert all(digest(Path(path)) == expected for path, expected in original_hashes.items())
    assert set(by_id.index) == set(design.run_id)
    metadata = dict(n_runs=len(run_df), n_fuel_comparisons=len(fuel_df), n_regional_group_rows=len(regional_df),
                    national_regional_grid_totals_reconciled=True, original_inputs_unchanged=True,
                    source_hashes=original_hashes, supply_paths_thm_per_year=supplies,
                    supply_path_status="structural_assumption_not_observed_available_capacity",
                    code_identity=collector.get("code_identity"), analysis_data_root=str(root),
                    no_solver_called=True, script_sha256=digest(Path(__file__)))
    (HERE / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(group_df.to_string(index=False))
    print(fuel_group_df[["base", "price_band", "coefficient_case", "assumed_supply_path", "n_runs_exceeding", "max_supply_ratio", "max_supply_ratio_year"]].to_string(index=False))
    print(json.dumps({key: value for key, value in metadata.items() if key not in ("source_hashes", "supply_paths_thm_per_year", "code_identity")}, indent=2))


if __name__ == "__main__":
    main()
