"""Faster learning versus broader learning coverage beyond 100 GW (the Supplementary Information of the article).

Uses the production cost curves of learning_analysis.DEFAULT_CASES at the base configuration, the same source as the
"Learning representations at a common first-plant cost" table:
  faster  = L1_rates_high (factory rates x2, site rates x3)
  broader = L2b_contingency_and_indirects (contingency follows learned costs, indirect services learn at 3%)
Prints the cumulative capacity beyond which broader coverage gives the lower plant cost, and the plant-gate break-even
price (7% real WACC, 20-year contract, 44 USD/MWh tail, no credit) at each long-run floor.
Expected output (2026-11-23): crossover at plant 16,079, about 7,428 GW; floors 5,844 -> 113.5 and 2,236 -> 62.1 USD/MWh.

Run: .venv/bin/python studies/rerun_25d_2026-10-22/postprocess/learning_crossover.py
"""
from smr_dc_learning.commercialization import ROOT
from smr_dc_learning.commercialization import learning_analysis as la
from smr_dc_learning.commercialization.config import load_config
from smr_dc_learning.commercialization.costs import plant_average_cost
from smr_dc_learning.commercialization.inputs import price_index as load_index
from smr_dc_learning.integrated import learning_state as ls


def main() -> None:
    cfg = load_config(); pi = load_index(ROOT, cfg); p = cfg["plant"]
    design = ls.design_params([p["design"]], float(p["availability"]), price_index=pi, basis_year=2024)[p["design"]]
    fin = {**la._plant_terms(cfg, design, pi), **la.FINANCE_VARIANTS[la.HEADLINE_VARIANT]}
    faster = la._curve(ROOT, cfg, pi, la.DEFAULT_CASES["L1_rates_high"])
    broader = la._curve(ROOT, cfg, pi, la.DEFAULT_CASES["L2b_contingency_and_indirects"])
    plant_gw = int(p["modules_per_plant"]) * float(p["module_mwe"]) / 1000.0
    gap = lambda j: plant_average_cost(broader, j) - plant_average_cost(faster, j)
    j = 2
    while gap(j) > 0:
        j *= 2
    lo, hi = j // 2, j
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (lo, m) if gap(m) <= 0 else (m, hi)
    print(f"broader coverage below faster learning from plant {hi:,} ({hi * plant_gw:,.0f} GW cumulative)")
    for name, c in (("faster", faster), ("broader", broader)):
        a = c.asymptote_usd_per_kw
        print(f"{name}: at 100 GW {plant_average_cost(c, la.plant_at(100, cfg)):,.0f} USD/kW; floor {a:,.0f} USD/kW, "
              f"break-even at floor {la._limit_price(a, fin):.1f} USD/MWh")


if __name__ == "__main__":
    main()
