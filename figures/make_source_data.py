"""Write the article's Source Data: the figure data of figures/data/source_data renamed by the panels of the published
figures into <out dir>, and their README.md into the folder above it.

    python figures/make_source_data.py figures/data/source_data data/article/source_data
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

# figure-data name -> (published name, panels and description, without the column list)
MAP = {
    "Fig2a_demand_locations.csv": ("Fig2a_demand_locations.csv", "Fig. 2a (circles): candidate load merged by location (MW, EPSG:5070 meters)."),
    "Fig2a_site_hexbin.csv": ("Fig2a_site_hexbin.csv", "Fig. 2a (hexagons): plant positions summed on the hexagonal grid."),
    "Fig2a_states.geojson": ("Fig2a_states.geojson", "Fig. 2a and Extended Data Fig. 2a: state outlines (GeoJSON, EPSG:5070)."),
    "Fig2a_usable_sites.csv": ("Fig2a_usable_sites.csv", "Fig. 2a (brownfield diamonds) and Extended Data Fig. 2b (plant positions by earliest order year): usable sites with plant positions, region and earliest order year."),
    "Fig2c_demand_flow.csv": ("Fig2b_demand_flow.csv", "Fig. 2b: from national expected load in 2050 to candidate load (GW); the candidate load is also printed on the demand card of Fig. 1a."),
    "Fig2b_regions.csv": ("Fig2c_regions.csv", "Fig. 2c (candidate load; plant-position capacity over load) and Extended Data Fig. 3a and 3b (the load-share ticks in 3b): candidate load, usable sites and plant positions by region."),
    "ED1_segments.csv": ("Fig2c_segments.csv", "Fig. 2c (clean-energy buyer share by region): candidate demand segments by region, buyer type, arrival year and price bin."),
    "Fig2d_siting_flow.csv": ("Fig1a_siting_flow.csv", "Fig. 1a (Land card; no chart): candidate locations, usable sites and plant positions, also quoted in the text."),
    "Fig3a_breakeven_price.csv": ("Fig3a_breakeven_price.csv", "Fig. 3a: plant-gate break-even price and new-plant cost by plant number."),
    "Fig3a_buyer_price.csv": ("Fig3a_buyer_price.csv", "Fig. 3a and Extended Data Fig. 1c: load-weighted median and 90th percentile of buyers' baseline price in the arrival year."),
    "Fig3a_limits.csv": ("Fig3a_limits.csv", "Fig. 3a: break-even prices at the first plant, at 100 GW and with unlimited experience (the ∞ column)."),
    "ED1_baseline_price_at_arrival.csv": ("Fig3a_baseline_price_at_arrival.csv", "Fig. 3a (buyers' load by price) and Extended Data Fig. 1c: each segment's baseline price in its arrival year."),
    "Fig3b_cost_stack_by_experience.csv": ("Fig3b_cost_stack_by_experience.csv", "Fig. 3b, upper track: new-plant cost by category against cumulative ordered capacity."),
    "Fig3b_effective_learning_rate_compare.csv": ("Fig3b_effective_learning_rate_compare.csv", "Fig. 3b, lower track: whole-plant learning rate under component and 10% system learning."),
    "Fig3b_cost_composition.csv": ("Fig3b_cost_composition_supporting.csv", "Not plotted; first-plant cost by learning group and category (the shares printed in Fig. 3b, upper track, come from Fig3b_cost_stack_by_experience)."),
    "Fig3c_effective_learning_rate.csv": ("Fig3b_effective_learning_rate_supporting.csv", "Not plotted; whole-plant learning rate under component learning, with the average since the first plant (the reference rows of Fig3b_effective_learning_rate_compare)."),
    "Fig3d_learning_representations.csv": ("Fig3c_learning_representations.csv", "Fig. 3c (every point), Fig. 3b (the 100 GW point), Extended Data Fig. 4a (reduction and floor columns) and Fig. 6a (system-learning triangle): new-plant cost at 100 GW and cost floor of each learning representation."),
    "Fig3e_entry_levers.csv": ("Fig3d_entry_levers.csv", "Fig. 3d (demand and finance rows) and Extended Data Fig. 7 (every row): single-factor changes in the additional revenue needed for first orders. The change column uses the labels of Extended Data Fig. 7."),
    "ED_entry_cost_learning_policy.csv": ("Fig3d_entry_cost_learning_policy.csv", "Fig. 3d (reference and system-learning rows) and Extended Data Fig. 6a-c (every cell): additional revenue needed for first orders by cost tier, learning and policy."),
    "Fig4a_procurement_and_factory.csv": ("Fig4a_procurement_and_factory.csv", "Fig. 4a (load open to orders, load that factory output can serve, reference-ITC strip), Fig. 4b (factory ceilings), Fig. 4c (factory output, reference-ITC strip), Fig. 1b (factory bars) and Extended Data Fig. 2b (factory output 2030-2034): load open to new orders by order year, factory output and credit rate."),
    "Fig4b_order_paths.csv": ("Fig4b_order_paths.csv", "Fig. 4b and Extended Data Fig. 8: plants ordered by year at each additional revenue level."),
    "Fig4c_last_plant.csv": ("Fig4b_last_plant.csv", "Fig. 4b (right columns: plants and last-plant cost reduction): plants and last-plant cost of each plan."),
    "Fig4c_path_cost.csv": ("Fig4b_path_cost_by_year_supporting.csv", "Not plotted; cumulative orders, cohort new-plant cost and capacity in service by order year for each plan of Fig. 4b (Extended Data Fig. 8 checks its capacity in service against this table)."),
    "Fig4a_site_openings.csv": ("Fig4c_site_openings.csv", "Fig. 4c: plant positions by earliest order year."),
    "Fig5a_itc_schedule.csv": ("Fig5a_itc_schedule.csv", "Fig. 5a (policy bars): credit rate by order year."),
    "Fig5a_policy_paths.csv": ("Fig5a_policy_paths.csv", "Fig. 5a: annual orders under each policy at 105.5 USD per MWh."),
    "Fig5a_policy_summary.csv": ("Fig5a_policy_summary.csv", "Fig. 5a (line ends): totals and present value of public support."),
    "Fig5b_policy_entry.csv": ("Fig5b_policy_entry.csv", "Fig. 5b, Extended Data Fig. 5a and Fig. 3d (sequential entry row): additional revenue needed for first orders by policy and decision perspective."),
    "Fig5c_minimum_support_paths.csv": ("Fig5c_minimum_support_paths.csv", "Fig. 5c: annual orders, window, first lapse and net support on the minimum-support paths."),
    "Fig5d_five_vs_ten_years.csv": ("Fig5c_five_vs_ten_years.csv", "Fig. 5c (ten-year column): net support for five and ten years of continued orders."),
    "Fig6a_cost_curves.csv": ("Fig6a_cost_curves.csv", "Fig. 6a: new-plant cost curves (reference, broader learning coverage, faster learning, 10% system learning)."),
    "Fig6a_plan_positions.csv": ("Fig6a_plan_positions.csv", "Fig. 6a: capacity and last-plant cost of each plan, including the revenue ladder of the reference plan; groups as in Fig6b_single_changes."),
    "Fig6_single_changes.csv": ("Fig6b_single_changes.csv", "Fig. 6b: ordered capacity under single changes at two revenue levels. The groups are those of Fig. 6b and of Supplementary Table \"Orders under single changes\": Demand and land (half or all of the unannounced load, renewal always open, purchase windows two years longer, plant positions ×100, plant positions halved), Timing and supply (strict siting screen, sites ready three years later, faster manufacturing ramp), Learning, Policy."),
    "Fig2a_candidate_points.csv": ("ED2a_candidate_points_supporting.csv", "Not plotted; the 18,035 candidate site points before screening (EPSG:5070 meters), the basis of the candidate-location count in Fig. 1a, Extended Data Fig. 2a and the text."),
    "Fig2a_demand_clusters.csv": ("Fig2a_demand_clusters_supporting.csv", "Not plotted; candidate load by demand cluster (MW), from which Fig2a_demand_locations is merged."),
    "ED1_arrival_by_region.csv": ("ED1ab_arrival_by_region.csv", "Extended Data Fig. 1a,b: candidate load by arrival year and region."),
    "ED2_candidate_points_screens.csv": ("ED2a_candidate_points_screens.csv", "Extended Data Fig. 2a: candidate points kept by the reference and strict siting screens."),
    "ED3_regional_orders.csv": ("ED3b_regional_orders.csv", "Extended Data Fig. 3b: plants ordered by region and delivery mode."),
    "ED3c_private_wire_gw.csv": ("ED3c_private_wire_gw.csv", "Extended Data Fig. 3c: candidate load within private-wire reach by region."),
    "ED4_learning_curves.csv": ("ED4a_learning_curves.csv", "Extended Data Fig. 4a (curves): new-plant cost curves of every learning representation."),
    "ED_component_ranking.csv": ("ED4b_component_ranking.csv", "Extended Data Fig. 4b: savings from a one-point rise in one item's learning rate."),
    "ED_substitute_timing.csv": ("ED5b_substitute_timing.csv", "Extended Data Fig. 5b: effect of the arrival year of competing clean supply."),
    "ED9_manufacturing.csv": ("ED9_manufacturing.csv", "Extended Data Fig. 9a,b: faster manufacturing ramps."),
    "ED10_continuity_matrix.csv": ("ED10_continuity_matrix.csv", "Extended Data Fig. 10: additional revenue needed for five years of continued orders after support ends."),
}

INTRO = """# Source Data

The files listed below are in the `source_data` folder. Each holds the values plotted in the figure panels it is named after. A file takes the name of the main-text panel that plots it, or of the panel that plots most of it. A file plotted only in Extended Data takes the name of its Extended Data panel, or only the figure number when it feeds every panel; Extended Data Figs. 7, 8 and 10 have no panel letters. The description of each file lists any other panel that uses it. Files whose names end in `_supporting` are not plotted. They hold values quoted in the text or used to derive a plotted file. Monetary values are in 2024 US dollars unless a column name says otherwise. Capacity is in GW (electric) or MW, and additional revenue is in USD per MWh. Supplementary Data 1–3 (learning items, demand segments and model parameters) sit beside this file with their dictionaries.
"""

NOTES = """## Column notes

- `demand_clusters`: number of load clusters merged at a plotted location.
- `site_class`: constant (`main`) in this file; it does not separate brownfield points.
- `state_gate_class`: state restriction on new nuclear plants. 0 means none; 1 a statewide precondition (six-year delay); 2 a partial or area-specific restriction (two-year delay); 3 a restriction lifted in 2022–2026 (no delay).
- `entry_lower_usd_per_mwh`, `entry_upper_usd_per_mwh`, `lower_usd_per_mwh`, `upper_usd_per_mwh`: lower and upper bounds of a bisection search; figures plot the upper bound.
- `bracket_closed`: true when the search reached a result. Either both bounds are found, or the criterion still fails at 150 USD per MWh and the upper bound is left empty.
- `refined_search`: true when longer solver runs were needed to close the interval.
- `lo`, `hi`, `net_support_low_bn`, `net_support_high_bn`: lower and upper bounds of net public support (billion 2024 USD).
- `status`, `mip_gap`, `time_limited`: solver status, final relative optimality gap and whether the solve reached its time limit.
- `sunset`: last order year that receives project-specific support. `window_start`, `window_end`: first and last year of the five-year run of orders. `first_lapse`: first later year with fewer than two orders.
- `fillable_plants`: whole plants that the load open to orders in a year could fill. `factory_plants`, `factory_contract_gw`: plants that annual factory output allows and the contracted load they could serve.
- `realized_share`: share of the reduction from first-plant cost to the long-run cost floor that the last plant achieves.
- `cum_gw`, `cum_gwe`, `cumulative_gw`, `actual_cumulative_gwe`: cumulative ordered capacity (GW, electric).
- `price_foak`, `average_since_foak_lr`, `reduction_since_foak`: values for or relative to the first plant.
- Learning labels follow Supplementary Table 2. `Component, reference` (or `reference rates`) is component learning; `rates ×0.5 / 0` and `rates ×2 / ×3` are slower and faster learning; `Component, high priors` is high-end component rates; `Contingency + indirects learn` is broader learning coverage; `Two buckets` is two-group learning (16%/5%); `Onsite experience` refers to site experience; `System 10%` and `system_10` are 10% system learning.
- `basis = plant_bus` and `variant = wacc7_20y_tail`: plant-gate prices at a 7% real cost of capital with a 20-year contract and post-contract sales.
- `background`: the first-plant cost and learning combination of a case, for example mid-range first-plant cost with component learning.
"""

# Extended Data Fig. 7 prints the run names of Fig3e_entry_levers in words (cells/ed7.py); the Source Data use the same words.
CHANGE_LABELS = {
    "Lock-in 5 yr": "Lock-in 5 years", "Lock-in 10 yr": "Lock-in 10 years", "Lock-in 20 yr": "Lock-in 20 years",
    "Buyer waits up to 2 yr": "Buyer waits up to 2 years", "Buyer waits up to 3 yr": "Buyer waits up to 3 years",
    "Sites open 3 yr earlier": "Sites ready 3 years earlier", "Sites open 3 yr later": "Sites ready 3 years later",
    "WACC 5%": "Cost of capital 5%", "WACC 9%": "Cost of capital 9%", "10-yr contract": "10-year contract",
    "30-yr contract": "30-year contract", "Grid adder 12": "Grid delivery adder 12 USD per MWh",
    "Private-wire bypass value 20": "Private-wire bypass value 20 USD per MWh",
    "Speed-to-power value 50": "Speed-to-power value 50 USD per MWh",
    "Clean substitute premium 10": "Clean substitute premium 10 USD per MWh",
    "Onsite experience not shared": "Site experience not shared",
    "Exclude loads without a balancing authority": "Loads without a balancing authority excluded",
    "Contingency follows learning": "Contingency scales with cost", "Retail reference price": "Retail baseline price",
    "As-built reference price": "Retail prices outside markets", "No minimum contract fill": "No minimum sales requirement",
}


def relabel_changes(path: Path) -> None:
    """Rewrite only the change column, keeping every other field exactly as written."""
    import csv, io
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    txt = raw.decode("utf-8-sig")
    nl = "\r\n" if "\r\n" in txt else "\n"
    rows = list(csv.reader(io.StringIO(txt)))
    ci = rows[0].index("change")
    for r in rows[1:]:
        if r and r[ci] in CHANGE_LABELS:
            r[ci] = CHANGE_LABELS[r[ci]]
    buf = io.StringIO()
    csv.writer(buf, lineterminator=nl).writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8-sig" if bom else "utf-8", newline="")


ORDER = ["Fig1", "Fig2", "Fig3", "Fig4", "Fig5", "Fig6", "ED1", "ED2", "ED3", "ED4", "ED5", "ED6", "ED7", "ED8", "ED9", "ED10"]


def key(new):
    stem = new.split("_")[0]
    fig = stem.rstrip("abcdef") if not stem.startswith("ED") else "ED" + "".join(ch for ch in stem[2:] if ch.isdigit())
    return (ORDER.index(fig), new.endswith("_supporting.csv"), new)


def main(src: Path, out: Path):
    files = sorted(p.name for p in src.iterdir())
    assert set(files) == set(MAP), (set(files) ^ set(MAP))
    news = [v[0] for v in MAP.values()]
    assert len(set(news)) == len(news)
    out.mkdir(parents=True, exist_ok=True)
    lines = [INTRO]
    for old, (new, desc) in sorted(MAP.items(), key=lambda kv: key(kv[1][0])):
        shutil.copyfile(src / old, out / new)
        if new == "Fig3d_entry_levers.csv":
            relabel_changes(out / new)
        if new.endswith(".csv"):
            cols = ", ".join(pd.read_csv(src / old, nrows=1).columns)
            lines.append(f"- `{new}`: {desc} Columns: {cols}.")
        else:
            lines.append(f"- `{new}`: {desc} GeoJSON features.")
    (out.parent / "README.md").write_text("\n".join(lines) + "\n\n" + NOTES)   # beside source_data/, as published


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
