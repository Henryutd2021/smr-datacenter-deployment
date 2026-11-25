# Unannounced-load supplement (2026-11-24)

The reference candidate load of the 25d paper batch (`studies/rerun_25d_2026-10-22`) contains announced projects only,
so it stops arriving after 2041. This batch tests whether adding the unannounced data-center load (half or all of it,
`demand.unannounced_share` 0.5 and 1.0) changes the results of the paper batch.

## Runs (`scenarios.yaml`)

| Experiment | Lens | Copies of the 25d runs | Runs |
| --- | --- | --- | --- |
| `u_plans` | platform | `stage2_fixed/fixed_b1_threshold_plus20-0000`, `fixed_b1_delta150-0000` (105.546875 and 150 USD/MWh) | 4 |
| `u_frontier_l3` | public_min_support (frontier) | `stage1_l3/frontier_l3-0002`, `-0032`, `-0030`, `-0034` | 8 |
| `u_l3_paths` | public_min_support | `stage4_l3/l3_min_support_long-0000` … `-0003` | 8 |

Each cell copies the overrides of the 25d run named in its comment and adds only `demand.unannounced_share`. Grid values
form the inner loop, so in `u_frontier_l3` and `u_l3_paths` each case gives two consecutive runs: share 0.5, then 1.0.
The runs use the frozen 25d inputs and the same code as stages 4 and 5 of the paper batch (they record commit `2788294`
of the development repository, whose code paths equal those of stage 4).

Three system-learning frontier cells with all unannounced load (`u_frontier_l3-0003`, `-0005`, `-0007`) stopped at one
undecided probe, as some 25d cells did, and were refined with the 25d refinement script and settings.

## Published outputs

`results/supplement_unannounced_2026-11-24/` holds `plans/`, `frontier_l3/` and `l3_paths/` (the same layout as a 25d
stage folder), `refine_l3/<cell>/` (`bracket.json`, `probes.csv`, `window_solves.csv`, `run_meta.json`), `refine_run/`
(a symbolic link `stage1_l3 -> ../frontier_l3` that the refinement read its source cells through) and
`published_edits.json` (recorded absolute paths made repository-relative; no other change). The figure data read the
`plans/` outputs (`figures/data_build/extract.py` and `extract_extra.py`); the batch has no post-processing of its own.

## Rerunning

With Gurobi licensed, from the repository root and in a separate clone (the commands write into the published folders):

```bash
.venv/bin/python scripts/run_commercialization_experiments.py u_plans \
    --scenarios studies/supplement_unannounced_2026-11-24/scenarios.yaml \
    --out-dir results/supplement_unannounced_2026-11-24/plans --workers 4
.venv/bin/python scripts/run_commercialization_experiments.py u_frontier_l3 \
    --scenarios studies/supplement_unannounced_2026-11-24/scenarios.yaml \
    --out-dir results/supplement_unannounced_2026-11-24/frontier_l3 --workers 8
.venv/bin/python scripts/run_commercialization_experiments.py u_l3_paths \
    --scenarios studies/supplement_unannounced_2026-11-24/scenarios.yaml \
    --out-dir results/supplement_unannounced_2026-11-24/l3_paths --workers 8
SMR_25D_RUN=results/supplement_unannounced_2026-11-24/refine_run \
    .venv/bin/python studies/rerun_25d_2026-10-22/refine_l3/refine_cell.py u_frontier_l3-0003 --workers 8 \
    --out-root results/supplement_unannounced_2026-11-24/refine_l3
```

The published runs took 5 min (`plans`), 3.2 h (`frontier_l3`) and 4.6 h (`l3_paths`) on a 64-core workstation with
these worker counts. `studies/rerun_25d_2026-10-22/postprocess/model_fingerprints.py` also covers these runs: it rebuilds the model of each
run and refinement probe with the current code and compares its fingerprint with the recorded one (all 28 match).
`studies/rerun_25d_2026-10-22/freeze/check_freeze.py` checks the published files against their checksums.

