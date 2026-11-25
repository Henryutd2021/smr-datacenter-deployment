# Fixed-manufacturing experiment: fuel, regional grid and funding diagnostics

This analysis only reads the 24 complete plans saved by the collector; nothing is re-solved and no original output is changed. 6 cells have main status optimal and 18 time_limit; the largest main gap is 0.60896909%. What follows describes the quantities and cash of the saved incumbents. Each of the four groups holds 6 cells: growth 20%/30%/40% times the national manufacturing cap at its original value or doubled.

## Funding and delivery peaks of the four groups

Funding is the positive amount of the lowest point of full-life undiscounted cumulative cash in 2024 USD; the billion USD in the table are not NPV, and the years are payment years. The payback year is the first year after the lowest point in which cumulative cash returns to non-negative. Post-contract tail, merchant cash and the original policy cash are kept, and future revenue is not credited in advance; operating-year cash is paid in the following year, as in the model. There is no financing constraint and no flexible L3 support injection.

| Base / Delta USD/MWh | Peak funding need range, billion USD | Peak deficit year per cell | Payback year range | National annual delivery peak MW / year | Largest single-region annual delivery MW / region / year |
| --- | --- | --- | --- | --- | --- |
| B1 / 105.546875 | 46.343–62.446 | [2037] | 2045–2045 | 2310 / 2039 | 1386 / NONISO_W:PACE / 2039 |
| B1 / 150.000000 | 322.966–418.736 | [2046, 2048] | 2054–2055 | 12936 / 2046 | 5544 / PJM / 2045 |
| B2 / 50.468750 | 100.979–138.095 | [2045, 2047] | 2053–2054 | 12936 / 2046 | 5544 / PJM / 2046 |
| B2 / 150.000000 | 37.518–93.524 | [2044, 2045] | 2048–2049 | 12936 / 2046 | 5544 / PJM / 2045 |

The largest funding need of the batch is 418.735661718 billion USD (B1, Delta 150.000000, 30% growth, national cap x2) in 2046; payback year 2054. At the same price, 20% growth with the original cap needs 338.227819427 billion USD in 2048, payback year 2055. Earlier deployment can raise both the NPV and the up-front funding need; an NPV gain does not mean that financing is obtained automatically.

The grid tables count only the nameplate MW of newly delivered grid-mode plants, not multiplied by availability or contract fill; colo plants are not included. The national row equals the sum of the regional rows, which this analysis checks for every run and year; the two scopes are never added. Peak years can differ between regions and scenarios, so regional peaks cannot be added into a national peak. The largest national delivery peak is 12936 MW/yr (2046, fixed_b1_delta150-0003); the largest single region is PJM at 5544 MW/yr (2045, fixed_b1_delta150-0003); the other regional peaks with their runs and years are listed in analysis_regional_grid_peaks.csv. They are not evidence of verified regional interconnection capacity or of meeting a grid limit.

Taking each region's peak across the batch, the top six are below; each row is only the largest delivery of that region in one plan and one year, and the rows cannot be added. All 18 regions are in analysis_regional_global_peaks.csv; the four groups and all ties are in analysis_regional_grid_peaks.csv.

| Region | Annual delivery peak MW | Year | A run reaching the peak |
| --- | --- | --- | --- |
| PJM | 5544 | 2045 | fixed_b1_delta150-0003 |
| MISO | 2772 | 2046 | fixed_b1_delta150-0003 |
| NONISO_W:PACE | 2310 | 2040 | fixed_b2_delta150-0005 |
| ERCOT | 2310 | 2046 | fixed_b2_delta150-0003 |
| SPP | 1386 | 2062 | fixed_b1_delta150-0000 |
| NONISO_SE:SOCO | 1386 | 2053 | fixed_b2_threshold_plus20-0003 |

## LEU quantities and the assumed supply paths

Both coefficient sets apply to the LEU product of the ipwr77 light-water reactor: repository first core 9.24 tHM/module and average reload 1.694 tHM/module-year; Larsen first core 9.1 and reload 2.05. First cores and reloads of one year are accounted separately; the first core is counted once in the physical COD year, reloads from COD+1 to the year before retirement, with no reload in year 0, and grid delay does not extend the physical life. The annual reload is an average proxy that includes idle or partly sold capacity, not a burnup calculation; the timing of the first load and the discrete reload cycle still need verification. [Larsen et al. (2025), Table 6](https://www.osti.gov/servlets/purl/2999032), [DOI](https://doi.org/10.1016/j.esr.2025.101876).

tHM/yr is the heavy metal of finished LEU fuel product, not natural uranium, U3O8 or SWU; HALEU shortage constraints do not apply to this design. The supply paths below are structural assumptions of an earlier configuration, not observed idle US capacity and not procurement allocated to SMRs: base is 100/400/1000/2500 tHM/yr in 2030/2035/2040/2050, fuel_half 50/200/500/1250; linear interpolation, flat after the last year. fuel_unconstrained has no finite limit to exceed; no prior probability distribution is introduced.

| Base / Delta | Repository annual demand peak range tHM/yr | Larsen annual demand peak range tHM/yr | Cells exceeding base, repository/Larsen | Cells exceeding fuel_half, repository/Larsen |
| --- | --- | --- | --- | --- |
| B1 / 105.546875 | 313.236–399.168 | 329.100–420.600 | 0/6; 0/6 | 0/6; 0/6 |
| B1 / 150.000000 | 2297.988–2347.884 | 2668.500–2703.900 | 2/6; 6/6 | 6/6; 6/6 |
| B2 / 50.468750 | 2282.280–2333.100 | 2630.100–2698.500 | 2/6; 6/6 | 6/6; 6/6 |
| B2 / 150.000000 | 2712.864–2919.840 | 3120.600–3333.600 | 6/6; 6/6 | 6/6; 6/6 |

Across the batch, base is exceeded in 10/24 cells with the repository coefficients and 18/24 with Larsen; fuel_half in 18/24 and 18/24. The exceeding runs of each group with their first and last exceedance years are in analysis_fuel_groups.csv, and every exceedance year of every cell in analysis_fuel_paths.csv.

The highest annual fuel demand of the batch is 2919.840 tHM/yr with the repo coefficients (B2, Delta 150.000000, 30% growth, national cap x2, 2053, first core/reload 887.040/2032.800 tHM); 3333.600 tHM/yr with the larsen coefficients (B2, Delta 150.000000, 30% growth, national cap x2, 2053, first core/reload 873.600/2460.000 tHM). The annual demand peak and the largest demand/supply ratio are different measures; supply is lower early on, so the largest ratio can occur earlier. The largest ratio of each coefficient set and its timing follow; every exceedance year of every cell is saved in analysis_fuel_paths.csv.

- repo: the largest demand/supply under base is 1.289994, in 2047, fixed_b2_delta150-0003; demand that year 2644.488 and assumed supply 2050.000 tHM. Under half the same plan and year give a ratio of 2.579988.
- larsen: the largest demand/supply under base is 1.384390, in 2047, fixed_b2_delta150-0003; demand that year 2838.000 and assumed supply 2050.000 tHM. Under half the same plan and year give a ratio of 2.768780.

## Outputs and checks

analysis_runs.csv holds the funding, fuel and grid peaks of the 24 cells; analysis_groups.csv the ranges of the four groups; analysis_fuel_paths.csv 96 run x coefficient x supply path comparisons; analysis_fuel_groups.csv 16 group supply comparisons; analysis_regional_grid_peaks.csv the regional peaks of each group with every tied run and year. The hashes of the collector files, annual tables, diagnostics and supply path files are in analysis_metadata.json and were identical before and after the computation. No solver was called.
