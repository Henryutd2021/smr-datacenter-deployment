# Manufacturing-cap sensitivity at fixed prices

Only git 980ef80, P0 platform complete plans are compared. Within one price band of each cost/learning base, the 6 cells share exactly the same Delta; the annual growth rate (20/30/40%) and the national manufacturing cap (original value or doubled) change. Threshold + 20 uses the upper end of a proven bracket and is not treated as an exact mathematical threshold; Delta 150 is an optimistic payment-commitment stress level.

All 24 cells finished; main status counts: {'time_limit': 18, 'optimal': 6}. The execution identity was unchanged from start to end.

The NPV interval is [incumbent objective, solver bound]; the interval of the difference in optimal value between A and B is [objective_A - bound_B, bound_A - objective_B], and an improvement is marked "proven" only when its lower end exceeds 1 USD. These are bounds under the given piecewise-linear learning approximation and solver numerics, not statistical significance. Raising the manufacturing cap can change the range covered by the learning breakpoints; the original piecewise-linear error settings are kept. Ordered GW and annual paths describe the incumbent found; they are not taken as scale-optimal or unique because objective values are close.

The denominator of manufacturing utilization is the number of modules available from manufacturing_cap_modules after rounding to whole plants; "years at the cap" does not imply a positive shadow price and does not by itself show real under-investment in manufacturing. Cumulative output is a model plan, not committed factory construction.

The joint criterion of consecutive orders and non-negative annual cohorts keeps the general policy and Delta. Annual cohorts include full-life tail value and cross-subsidy among projects of the same year; no L0 succession was re-solved. The fuel, grid and funding diagnostics are collected by collect_diagnostics.py; this script does not build those quantity ledgers. The standalone post-hoc script keeps the summary funding fields of its interface unchanged.

## B1 / threshold_plus20 / Delta 105.546875 USD/MWh

| Annual growth | National cap multiple | Status | NPV lower/upper, billion USD | GW ordered over the horizon | Years at the manufacturing cap | Consecutive orders / joint criterion |
| --- | --- | --- | --- | --- | --- | --- |
| 20% | 1 | optimal | 4.5689 / 4.5689 | 6.006 | 5 | False / False |
| 20% | 2 | optimal | 4.5689 / 4.5690 | 6.006 | 5 | False / False |
| 30% | 1 | optimal | 5.2020 / 5.2020 | 7.392 | 5 | False / False |
| 30% | 2 | optimal | 5.2020 / 5.2020 | 7.392 | 5 | False / False |
| 40% | 1 | optimal | 5.4389 / 5.4389 | 7.854 | 5 | False / False |
| 40% | 2 | optimal | 5.4389 / 5.4389 | 7.854 | 4 | False / False |

Against 20% growth and the original national cap, the optimal-NPV improvement of 4 of 5 relaxed cells is proven by the solver bounds. The intervals are in objective_comparisons.csv; for the other cells no direction is drawn from small incumbent differences.

## B1 / delta150 / Delta 150.000000 USD/MWh

| Annual growth | National cap multiple | Status | NPV lower/upper, billion USD | GW ordered over the horizon | Years at the manufacturing cap | Consecutive orders / joint criterion |
| --- | --- | --- | --- | --- | --- | --- |
| 20% | 1 | time_limit | 64.1891 / 64.3437 | 86.394 | 11 | True / True |
| 20% | 2 | time_limit | 64.5077 / 64.6804 | 85.932 | 10 | True / True |
| 30% | 1 | time_limit | 68.3165 / 68.4953 | 85.932 | 11 | True / True |
| 30% | 2 | time_limit | 72.6391 / 72.7797 | 86.856 | 8 | True / True |
| 40% | 1 | time_limit | 69.4608 / 69.6243 | 86.394 | 11 | True / True |
| 40% | 2 | time_limit | 75.4971 / 75.6384 | 86.856 | 7 | True / True |

Against 20% growth and the original national cap, the optimal-NPV improvement of 5 of 5 relaxed cells is proven by the solver bounds. The intervals are in objective_comparisons.csv; for the other cells no direction is drawn from small incumbent differences.

## B2 / threshold_plus20 / Delta 50.468750 USD/MWh

| Annual growth | National cap multiple | Status | NPV lower/upper, billion USD | GW ordered over the horizon | Years at the manufacturing cap | Consecutive orders / joint criterion |
| --- | --- | --- | --- | --- | --- | --- |
| 20% | 1 | time_limit | 33.9790 / 34.1859 | 85.932 | 11 | True / True |
| 20% | 2 | time_limit | 34.2016 / 34.2692 | 85.470 | 10 | True / True |
| 30% | 1 | time_limit | 35.7126 / 35.8745 | 85.008 | 11 | True / True |
| 30% | 2 | time_limit | 38.2204 / 38.4482 | 87.780 | 8 | True / True |
| 40% | 1 | time_limit | 36.2047 / 36.3354 | 85.008 | 11 | True / True |
| 40% | 2 | time_limit | 39.3601 / 39.5281 | 87.318 | 7 | True / True |

Against 20% growth and the original national cap, the optimal-NPV improvement of 5 of 5 relaxed cells is proven by the solver bounds. The intervals are in objective_comparisons.csv; for the other cells no direction is drawn from small incumbent differences.

## B2 / delta150 / Delta 150.000000 USD/MWh

| Annual growth | National cap multiple | Status | NPV lower/upper, billion USD | GW ordered over the horizon | Years at the manufacturing cap | Consecutive orders / joint criterion |
| --- | --- | --- | --- | --- | --- | --- |
| 20% | 1 | time_limit | 263.4144 / 264.1177 | 103.026 | 13 | True / True |
| 20% | 2 | time_limit | 265.5162 / 266.3495 | 103.488 | 11 | True / True |
| 30% | 1 | time_limit | 271.2645 / 272.0700 | 103.488 | 12 | True / True |
| 30% | 2 | time_limit | 305.3230 / 306.2464 | 103.950 | 9 | True / True |
| 40% | 1 | time_limit | 273.2004 / 274.0358 | 103.950 | 13 | True / True |
| 40% | 2 | time_limit | 311.0115 / 311.9914 | 103.950 | 8 | True / True |

Against 20% growth and the original national cap, the optimal-NPV improvement of 5 of 5 relaxed cells is proven by the solver bounds. The intervals are in objective_comparisons.csv; for the other cells no direction is drawn from small incumbent differences.

## Same-price comparisons

The table compares 20% annual growth with the original national cap against 40% annual growth with a doubled national cap. NPV is the present value in billion 2024 USD; GW is the nameplate capacity ordered over the horizon, not capacity supplying power in any one year. The improvement interval accounts for the bounds of both solves.

| Base and fixed Delta (USD/MWh) | NPV incumbent: original -> relaxed | NPV improvement bounds | GW ordered: original -> relaxed | Module-weighted order year: original -> relaxed | Joint criterion |
| --- | --- | --- | --- | --- | --- |
| B1 / 105.546875 | 4.5689 → 5.4389 | 0.8700 to 0.8700 | 6.006 → 7.854 | 2032.38 → 2032.53 | False → False |
| B1 / 150.000000 | 64.1891 → 75.4971 | 11.1534 to 11.4492 | 86.394 → 86.856 | 2044.58 → 2041.54 | True → True |
| B2 / 50.468750 | 33.9790 → 39.3601 | 5.1742 to 5.5491 | 85.932 → 87.318 | 2044.66 → 2041.66 | True → True |
| B2 / 150.000000 | 263.4144 → 311.0115 | 46.8938 to 48.5770 | 103.026 → 103.950 | 2045.23 → 2041.78 | True → True |

Bounds on the optimal-NPV improvement from doubling the national cap at the same growth rate (billion USD; proven only when the lower end exceeds 1 USD; intervals that cross zero are not read as a certain gain): B1 / threshold_plus20: 0/3 cells with a proven improvement (20% growth 0.000000 to 0.000046, 30% growth -0.000000 to 0.000000, 40% growth 0.000000 to 0.000000); B1 / delta150: 3/3 cells with a proven improvement (20% growth 0.164013 to 0.491284, 30% growth 4.143798 to 4.463228, 40% growth 5.872790 to 6.177627); B2 / threshold_plus20: 3/3 cells with a proven improvement (20% growth 0.015717 to 0.290220, 30% growth 2.345945 to 2.735571, 40% growth 3.024710 to 3.323401); B2 / delta150: 3/3 cells with a proven improvement (20% growth 1.398452 to 2.935134, 30% growth 33.252952 to 34.981868, 40% growth 36.975656 to 38.790977).

Order years and joint criterion of the six cells of each group (per cell in manufacturing_summary.csv; early module counts in timing_comparison.csv):

| Base / price band | Order years | Cells passing the joint criterion | First joint window start | Longest joint run, years | Years observed after the first window | First failure after the first window | Cells continuing to the end of the order horizon |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 / threshold_plus20 | 2030—2034 | 0/6 | — | — | — | — | 0 |
| B1 / delta150 | 2030—2058 | 6/6 | 2039—2039 | 11—12 | 17—17 | 2050—2051 | 0 |
| B2 / threshold_plus20 | 2030—2058 | 6/6 | 2039—2039 | 11—12 | 17—17 | 2050—2051 | 0 |
| B2 / delta150 | 2030—2058 | 6/6 | 2038—2038 | 13—13 | 18—18 | 2051—2051 | 0 |

## Joint criterion after the end of support

The joint criterion is checked after the saved end year of dedicated support (2035) over 5 consecutive years, with at least 12 modules ordered each year and a full-life cohort NPV of that year of at least minus 1 USD; the Delta and general policy of the scenario are kept. 18/24 cells pass; of those, 0 keep the joint condition every year up to the end of the order horizon (2060). Across all 24 cells, 0 annual cohorts after the end of support have an NPV below the tolerance.

Passing a window, continuing every year to the end of the horizon, and surviving after an L0 succession are three different questions. Only the first two are checked here; no L0 succession was run. Cohorts are summed by order year, allow cross-subsidy among projects of the same year, and include tail cash after the contract; the criterion does not guarantee that each project is viable on its own. These path findings describe the current incumbent and do not prove a unique optimal order path.

The manufacturing cap is an exogenous stress path, with no factory investment decision, expansion cost or survey of real capacity. Reaching the annual cap, or a higher NPV after relaxing it, cannot be converted directly into real under-investment. Manufacturing utilization uses the annual cap after rounding to whole plants; the cumulative number of plants ordered is not a number of factories.

## Integrity checks

All 24 cells finished: 6 optimal (original tolerance), 18 time_limit, no error; the largest relative gap of the main solves is 0.60896909%. The original order criterion recomputed for 24 cells shows no difference, and no annual manufacturing limit is exceeded. 102 hashes of original run and threshold input files and 2 source threshold rows were checked; the thresholds agree with derived_prices.json.

The execution identity was unchanged from start to end: `e4a9cc4602d8ac4b1507b69f4e766a7d36acb9b0b781776aac7f5acf0ecab08b`. `analysis_metadata.json` keeps the B1 and B2 source rows, thresholds, design and the input hashes of each run.

Figures: `annual_manufacturing_utilization.png`, `fixed_price_manufacturing.png` (plot_fixed_manufacturing.py).
