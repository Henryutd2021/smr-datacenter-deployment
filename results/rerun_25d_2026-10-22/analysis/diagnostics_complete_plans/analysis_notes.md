# Post-hoc diagnostics of all complete plans by stratum

Only the 162 complete plans confirmed by the collector are included (git 980ef80): 98 ordinary plans of the main batch, 28 policy threshold_plans, 12 manufacturing threshold_plans and 24 fixed-price manufacturing plans. Other frontiers have only threshold/probe summaries, from which complete funding or quantity paths cannot be rebuilt, so they are left out; minimum support and the new cases are in diagnostics_min_support and diagnostics_new_cases, not in this set. Zero deployment comes only from valid plans with complete cohorts and an empty plant table; unresolved or infeasible runs are not counted as zero.

Policy and manufacturing threshold plans each use the Delta found by their own search, so their prices differ; fixed manufacturing plans keep the same Delta within each base price band. The overall and per-stratum peaks in this file describe scenarios; differences between threshold plans cannot be read as net effects of policy or manufacturing parameters. Peaks of different scenarios and years cannot be added.

## Funding and deployment

Funding is the positive amount of the lowest point of full-life undiscounted cumulative cash in 2024 USD, including post-contract tail and merchant cash booked in their original payment years; operating-year cash is paid in the following year. It is not NPV, a financing cost or a required public subsidy. This set has no flexible L3 support injection and adds no financing constraint. A zero-deployment plan without negative cash has a deficit of 0 and empty peak and payback years; the minima in the table are taken over plans with a positive deficit only.

| Stratum | Complete / positive deployment / zero deployment plans | Positive funding need range, billion USD | Year of the largest deficit | Payback year range of plans with a positive deficit | Plans without payback |
| --- | --- | --- | --- | --- | --- |
| Overall | 162/70/92 | 5.048–418.736 | 2046 | 2043–2067 | 0 |
| Ordinary complete plans | 98/6/92 | 5.048–140.000 | 2046 | 2043–2054 | 0 |
| Policy threshold plans | 28/28/0 | 12.830–202.878 | 2061 | 2045–2067 | 0 |
| Manufacturing threshold plans | 12/12/0 | 22.310–35.258 | 2045 | 2045–2052 | 0 |
| Fixed-price manufacturing plans | 24/24/0 | 37.518–418.736 | 2046 | 2045–2055 | 0 |

The maximum of each stratum and its run are in analysis_strata.csv; each run keeps the original negative peak_deficit_usd_original and the positive peak_funding_need_usd, to avoid misreading the sign.

## LEU product demand and assumed supply

The annual first-core and reload quantities saved by the collector are used. Repository coefficients: first core 9.24 tHM per module and average reload 1.694 tHM per module-year; Larsen: 9.1 and 2.05. The first core is counted once in the physical COD year when construction ends, reloads from the following year to the year before retirement; grid delay does not extend the physical life. Demand covers the reloads of plants that outlive the order period and is not cut at 2060. The average reload includes idle or partly sold plants and remains a timing proxy, not actual burnup.

The base path is 100/400/1000/2500 tHM/yr in 2030/2035/2040/2050, fuel_half 50/200/500/1250; linear interpolation, flat after 2050. They are SMR-specific LEU manufacturing supply assumptions of an earlier configuration, not actual idle capacity or contracted procurement. tHM/yr is heavy metal of LEU fuel product, not natural uranium, U3O8, SWU or HALEU.

| Stratum | Repository demand peak tHM/yr / year | Larsen demand peak tHM/yr / year | Cells exceeding base, repository/Larsen | Cells exceeding half, repository/Larsen |
| --- | --- | --- | --- | --- |
| Overall | 3251.556 / 2063 | 3635.100 / 2063 | 16/24 | 29/30 |
| Ordinary complete plans | 1041.348 / 2046 | 1110.300 / 2046 | 0/0 | 1/1 |
| Policy threshold plans | 3251.556 / 2063 | 3635.100 / 2063 | 6/6 | 10/11 |
| Manufacturing threshold plans | 586.740 / 2046 | 635.100 / 2046 | 0/0 | 0/0 |
| Fixed-price manufacturing plans | 2919.840 / 2053 | 3333.600 / 2053 | 10/18 | 18/18 |

The denominator of the exceedance counts is the number of complete plans of the stratum. The annual demand peak and the largest supply ratio can fall in different years; analysis_fuel_strata.csv keeps the largest ratio and its year, and analysis_fuel_runs.csv every exceedance year of every plan. Nothing was re-solved; exceeding an assumed path does not measure the NPV or deployment change a constraint would cause.

## Grid delivery

| Stratum | National annual new delivery peak MW / year | Largest single-region annual new delivery MW / region / year |
| --- | --- | --- |
| Overall | 12936 / 2046 | 6468 / PJM / 2046 |
| Ordinary complete plans | 5544 / 2045 | 4620 / PJM / 2045 |
| Policy threshold plans | 11550 / 2061 | 6468 / PJM / 2046 |
| Manufacturing threshold plans | 2772 / 2046 | 2772 / PJM / 2046 |
| Fixed-price manufacturing plans | 12936 / 2046 | 5544 / PJM / 2045 |

Only the nameplate MW newly delivered in grid mode, by delivery year, is counted; colo is excluded, and neither availability nor contract fill is applied. Every run and year is checked that the national row equals the sum of the regional rows; the two scopes are never added. There is no regional net interconnection capacity or annual throughput to compare with, so no grid cap can be said to be met. analysis_grid_regions.csv keeps the regional peaks of the whole set and of each stratum, a representative run and all tied years.

The status and main gap of the plans behind the peaks are saved in analysis_strata.csv. The overall funding peak plan is fixed_manufacturing/fixed_b1_delta150-0003 (platform/time_limit, main gap 0.193613%); the overall fuel peak with the repository coefficients plan is main/frontier_policy-0025/threshold_plan (market/optimal, main gap empty); the overall largest single-region delivery plan is main/frontier_policy-0004/threshold_plan (platform/optimal, main gap 0.099698%). Quantities of time_limit plans only describe the saved incumbent; a plan with an empty main gap cannot be filled in as 0 or called optimal over the whole horizon.

## Joint sustainability criterion

This set uses 5 consecutive years throughout, with at least 12 modules each year and a full-life NPV of that order year's cohort of at least minus 1 USD. The check starts after the end year of support of the saved plan; an empty sunset means no support year in the whole order period, so the check starts in the first year of the order period, which is not the same as checking after one fixed year for all plans. Delta and the general policy are kept, cross-subsidy among projects of the same year and tail cash are allowed; the viability of each project on its own and an L0 succession are not checked.

| Stratum | Joint passes / complete plans | Passes continuing to the end of the order horizon | First window start range | Years observed after the window | First later failure range | Plans with negative cohorts |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 35/162 | 0 | 2038–2047 | 9–18 | 2045–2053 | 4 |
| Ordinary complete plans | 1/98 | 0 | 2039–2039 | 17–17 | 2049–2049 | 0 |
| Policy threshold plans | 12/28 | 0 | 2038–2047 | 9–18 | 2050–2053 | 4 |
| Manufacturing threshold plans | 4/12 | 0 | 2039–2039 | 17–17 | 2045–2045 | 0 |
| Fixed-price manufacturing plans | 18/24 | 0 | 2038–2039 | 17–18 | 2050–2051 | 0 |

35 cells pass the original order criterion (Ordinary complete plans 1, Policy threshold plans 12, Manufacturing threshold plans 4, Fixed-price manufacturing plans 18) and 35 the joint criterion (Ordinary complete plans 1, Policy threshold plans 12, Manufacturing threshold plans 4, Fixed-price manufacturing plans 18); 0 cells pass the original criterion but fail the joint one. Effect of the annual NPV condition: the first qualifying window is delayed in 3 cells, the number of rolling 5-year qualifying windows changes from 246 to 242, and 5 years that met the order line are excluded by a negative cohort.

| Plan | First qualifying order window | First qualifying joint window |
| --- | --- | --- |
| main/frontier_policy-0004/threshold_plan | 2040–2044 | 2042–2046 |
| main/frontier_policy-0007/threshold_plan | 2040–2044 | 2041–2045 |
| main/frontier_policy-0011/threshold_plan | 2040–2044 | 2041–2045 |

For plans without a first passing window, later sustainability is empty rather than an automatic failure; continuation to the end in the table counts only plans that passed and were observed. Passing one 5-year window does not mean indefinitely sustained commercialization, nor a binary monotone boundary in Delta. In particular, a deployment threshold found by a search cannot be taken directly as a sustained-commercialization threshold.

This set has 9 annual cohorts that meet the support timing condition but have a negative NPV, in 4 plans (Policy threshold plans 4); 4 of these plans have no support year (empty sunset) and are evaluated over the whole order period. Cohort values are full-life NPVs, not operating losses or financing gaps of that calendar year. The years are listed in analysis_negative_eligible_cohorts.csv.

| Plan | Policy | Delta USD/MWh | Years with a negative cohort | Lowest cohort NPV, billion USD | Joint window passed |
| --- | --- | --- | --- | --- | --- |
| main/frontier_policy-0000/threshold_plan | P1_no_support | 114.843750 | 2 | -0.195601 | False |
| main/frontier_policy-0004/threshold_plan | P4_carbon190 | 84.375000 | 3 | -0.528174 | True |
| main/frontier_policy-0007/threshold_plan | P1_no_support | 33.984375 | 2 | -1.667726 | True |
| main/frontier_policy-0011/threshold_plan | P4_carbon190 | 0.000000 | 2 | -2.076718 | True |

Of the 9 negative cohorts, 4 lie inside the original first qualifying order window and 3 outside it (3 of them before it); 2 belong to plans that never passed the original order criterion and have no first window to compare with; 0 lie inside the first qualifying joint window. Positions by year are in analysis_negative_eligible_cohorts.csv, and the criterion comparison by run in analysis_criterion_effect.csv.

Of the 35 plans passing the joint criterion, 35 have years after the first window that no longer qualify and 0 keep qualifying to the end of the order horizon. These are observations of saved paths under finite announced demand, contract and re-contracting windows and a finite order horizon; the experiment does not simulate unlimited new demand and cannot support a claim of permanent industrial failure.

## Solver precision of the complete policy threshold plans

The following 3 complete policy plans reached time_limit. The source is the plan.csv and summary.csv of the main batch and each threshold_plan/summary.json (the columns of main_analysis/threshold_plans.csv); a proven threshold bracket and a complete plan proven optimal are different findings. The NPV interval runs from the incumbent objective to the solver bound, in million 2024 USD present value.

| run | Delta USD/MWh | NPV lower–upper, million USD | Main gap |
| --- | --- | --- | --- |
| frontier_policy-0007 | 33.984375 | 837.777655–909.246939 | 8.53081760% |
| frontier_policy-0011 | 0.000000 | 1217.774421–1290.056075 | 5.93555362% |
| frontier_policy-0012 | 0.000000 | 5474.098703–5507.417437 | 0.60866154% |

## Sources and integrity

The collector completed 162 plans; errors, invalid_inputs and criterion_disagreements are empty; analysis_source_unchanged=true. Analysis execution identity: `1b50ecc7ca240a0dd510b0c2f0c98e5b1e37159fe1f17eb4a389f8622c562b63`; diagnostics module SHA256: `e7a6df4c6035df4cf1dbe6df7f177348a800804236ff7759b49de36e3ae8bbc0`; batch code: git 980ef80; current code accepted as the batch code: True. The read-only collector, with guards against non-finite objectives and unresolved runs, did not change any saved solution.

Every collector annual table, metadata file, summary/config, threshold_plan summary and the half path read here is hashed, with identical hashes before and after the computation. No solver was called. The analysis files are written by analyze_strata.py; analysis_metadata.json keeps the full input hashes.
