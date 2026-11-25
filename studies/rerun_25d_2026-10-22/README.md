# 25d paper batch (rerun_25d_2026-10-22)

All commercialization-model results of the article come from this batch. It ran on the frozen input build
`data/processed/integrated_grouped_2026-09-25d` (25d; the approved bytes of its four runtime tables are listed in
`config/commercialization/frozen_inputs_2026-09-25d.yaml`). This folder defines the batch, runs it and post-processes
it; its outputs are published in `results/rerun_25d_2026-10-22/`.

## How the batch is defined

The batch has 405 model runs in five stages and 9 L3 refinement cells.

| Stage | Output folder | Runs | Experiments | Defined by |
| --- | --- | --- | --- | --- |
| 1 | `stage1_main` | 298 | the 16 main grids, `anchor_platform`, `anchor_market`, `floor_absolute_platform` | `config/commercialization/scenarios.yaml` and `structural_sensitivity_2026-10-06.yaml` |
| 1 | `stage1_l3` | 40 | `frontier_l3`, `anchor_l3`, `floor_absolute_l3` | same |
| 2 | `stage2_fixed` | 44 | fixed-price manufacturing grids and the new controls A', B', C, E and F | `run_all.py`, priced from the stage-1 thresholds |
| 3 | `stage3_l3` | 6 | `l3_min_support` and the ten-year criterion D | `run_all.py`, priced from the stage-1 L3 thresholds |
| 4 | `stage4_fixed`, `stage4_l3` | 8 + 5 | later-closing windows, plant-slot caps, the P4 private-wire diagnostic, minimum support with 1800 s solves | `scenarios_stage4.yaml` |
| 5 | `stage5_anchors` | 4 | extended ITC and later site readiness at the stage-2 prices | `scenarios_stage5_anchors.yaml` |

Stages 1 to 4 hold the 336 official runs of `config/commercialization/scenarios.yaml` (21 experiments), 30
supplementary runs (24 fixed-price manufacturing, 6 absolute floor) and 35 further runs: 22 new controls in stages 2
and 3, and 13 in stage 4 (8 new controls and diagnostics, 5 longer re-solves of the minimum-support cells). Stage 2
derives its prices from stage 1: T1 and T2 are the proven feasible upper ends of the B1 and B2 P0 platform deployment
thresholds (85.546875 and 30.46875 USD/MWh), and the fixed-price cases use T + 20 and 150. Stage 3 uses the proven L3
frontier upper end of each cell plus 5. `results/rerun_25d_2026-10-22/derived_prices.json` records the derived prices.

The L3 refinement (`refine_l3/refine_cell.py`) continues the bisection of nine L3 frontier cells whose production run
stopped at one undecided probe, with the cell's own solver settings and longer time limits (1200 s, then 4800 s for the
window starts still open). The post-processing uses the finished cells to tighten those brackets.

## Contents of this folder

| Path | Role |
| --- | --- |
| `run_all.py` | Driver of stages 1 to 3: writes the stage scenario files, derives the stage-2 and stage-3 prices from the finished stages and runs `scripts/run_commercialization_experiments.py` per stage. `--dry-run` writes and validates the stage files without solving |
| `run_stage4.py` | Driver of stage 4 (`scenarios_stage4.yaml`) |
| `scenarios_stage1.yaml` … `scenarios_stage3.yaml` | Copies of the stage files `run_all.py` wrote; stages 2 and 3 carry the prices derived on 25d |
| `scenarios_stage4.yaml`, `scenarios_stage5_anchors.yaml` | Stage-4 and stage-5 definitions |
| `structural_sensitivity_2026-10-06.yaml` | The two absolute-floor grids, merged into stage 1 |
| `refine_l3/refine_cell.py` | L3 refinement of one cell inside its proven bracket |
| `postprocess/` | Post-processing (`run_postprocess.py` runs all steps) and the code-acceptance check (`model_fingerprints.py`, `code_check.py`) |
| `freeze/` | `results_manifest.json` (sha256 of every published results file) and `check_freeze.py` |

## Published outputs

`results/rerun_25d_2026-10-22/` holds:

- the stage folders: per stage `plan.csv`, `summary.csv`, `summary.partial.jsonl`, `experiments_meta.json` and
  `execution_identity.json`, and per run its `config.yaml`, `run_meta.json`, `summary.json` and plan tables
  (`plants.csv`, `cohorts.csv`, `cash_flows.csv`, ...), or `probes.csv` for a frontier run, with `threshold_plan/` when
  the frontier saved the plan at its threshold;
- `refine_l3/<cell>/`: `bracket.json`, `probes.csv`, `window_solves.csv`, `run_meta.json`;
- `derived_prices.json`, `driver_status.json`, `stage4_status.json` and the as-run copies of the stage scenario files,
  which the runs recorded and the post-processing re-reads;
- `analysis/` and `report/`, written by the post-processing below;
- `published_edits.json`: the as-run files whose bytes differ from what the runs wrote. The only edits are the removal
  of the absolute path of the original working copy from recorded paths (they are now relative to the repository root)
  and four reworded comments of `scenarios_stage4.yaml`. Each entry gives the original and published sha256; no number,
  hash or other value changed.

`views/` (rebuilt by `postprocess/make_views.py`) and the console logs of the drivers are not published.

## Code identity

Every run recorded the commit of the development repository it ran from (`git_commit`: stages 1 and 2 from `980ef80`,
stage 3 and the refinement from `faadfc6`, which changed no code, stages 4 and 5 from `969370a`, which added
`wtp.window.extend_years` and `siting.slot_multiplier` at defaults that change no model) and an execution identity, the
sha256 of the exact source files, resolved configurations, runtime inputs and package versions. The published repository
has the same model code with comments and a few provenance texts reworded, so neither can be recomputed here.

The published code is accepted as the batch code on fingerprint evidence instead. `postprocess/model_fingerprints.py`
rebuilds the model of every published run with the current code and inputs, without solving, and compares its model
fingerprint (`runner.model_fingerprint`: every table, array and setting the solver reads) with the one the run
recorded: the 405 stage runs, the 42 saved threshold plans, the 22 refinement probes, and the 28 runs and probes of the
unannounced-load supplement (`studies/supplement_unannounced_2026-11-24`). It writes
`postprocess/model_fingerprints.json` with the result and the sha256 of every file the execution identity hashes (the
`.py`/`.yaml`/`.yml`/`.toml` files under `src/`, `config/`, `scripts/` and `siting/config/`, `pyproject.toml`,
`requirements-lock.txt`, the runtime tables, the integrated configs and the two component workbooks). The
post-processing refuses to run unless every fingerprint matched and every one of those files still has its recorded
content (`postprocess/code_check.py`). Inputs whose published bytes differ from the hash the runs recorded (the
component workbook, whose provenance text was relabelled, and configuration files with reworded comments) are listed
under `replaced_inputs` of that record; the matching fingerprints show that they build the same models.

After any change to those files, rerun the evidence (about 80 s with 48 processes of about 1 GB each):

```bash
.venv/bin/python -B studies/rerun_25d_2026-10-22/postprocess/model_fingerprints.py --workers 48
```

## Post-processing

From the repository root, check the shipped outputs against `freeze/results_manifest.json` first, then regenerate
(about 2 minutes with the default 16 collector processes):

```bash
.venv/bin/python -B studies/rerun_25d_2026-10-22/freeze/check_freeze.py
rm -rf results/rerun_25d_2026-10-22/analysis results/rerun_25d_2026-10-22/report results/rerun_25d_2026-10-22/views
.venv/bin/python -B studies/rerun_25d_2026-10-22/postprocess/run_postprocess.py
git status --short results/
```

Remove `analysis/`, `report/` and `views/` before the regeneration, as above: with them present, the collectors move
their earlier folders to `analysis/_superseded/` and the learning step keeps the existing `analysis/learning/`. The
regenerated files differ from the shipped ones only in timestamps, wall times, worker counts and the analysis identity
hashes, so `check_freeze.py` reports those files after a regeneration; after a deliberate change, rewrite the checksum
manifest with `check_freeze.py --write`.

`run_postprocess.py` lists its steps: it rebuilds `views/`, verifies the batches against the official definitions
(`analysis/final_verification.json`, `analysis/stage4_verification.json`), and writes the main analysis, the L3 and
minimum-support evidence, the constraint and sustained-commercialization diagnostics, the fixed-price manufacturing
analysis, the learning-mechanism tables (`scripts/analyze_learning_mechanism.py`), the paired new cases and the case
report (`report/cases.csv`, `report/data.json`). Each step logs to `analysis/logs/`; `analysis/postprocess_status.json`
records the run. Absolute paths inside the repository are written as repository-relative paths, so a rerun gives the
same files on any machine apart from timestamps, wall times and worker counts. `SMR_25D_RUN` points the post-processing
and the refinement at a copy of the results folder.

The figure data (`figures/data_build/`) read `analysis/` and `report/`. The `learning` column of `report/cases.csv` and
two column names of the `learning_cost_points` query of `report/data.json` keep their original labels because the figure
code matches them.

## Rerunning the batch

The batch needs Gurobi with a licence (13.0.3 was used) and the packages of `requirements-lock.txt` under Python 3.10.12;
every solve uses one thread. The drivers write into `results/rerun_25d_2026-10-22/` and replace the published outputs,
so rerun in a separate clone. From the repository root:

```bash
.venv/bin/python studies/rerun_25d_2026-10-22/run_all.py              # stages 1-3
.venv/bin/python studies/rerun_25d_2026-10-22/run_stage4.py           # stage 4
.venv/bin/python scripts/run_commercialization_experiments.py new_g_policy_p2_equal_delta new_h_site_shift3 \
    --scenarios results/rerun_25d_2026-10-22/scenarios_stage5_anchors.yaml \
    --out-dir results/rerun_25d_2026-10-22/stage5_anchors --workers 4   # stage 5
.venv/bin/python studies/rerun_25d_2026-10-22/refine_l3/refine_cell.py <cell> --workers <n>   # one L3 cell
```

Wall times of the published run on a 64-core workstation: stage 1 about 1.9 h (`stage1_l3` on 40 workers alongside
`stage1_main` on 22), stage 2 10 min, stage 3 40 min, stage 4 3.9 h (mostly the five 1800 s minimum-support runs),
stage 5 5 min, and 0.2 to 1.7 h per refinement cell. An interrupted stage resumes with the same experiment command plus
`--resume`. Then run the post-processing as above.

## What counts as reproduced

- **Model.** A rerun builds the same model when its model fingerprint equals the recorded one
  (`model_fingerprints.py` checks this for every published run without solving).
- **Thresholds.** Threshold experiments bisect the extra contract price Δ. A bracket is proven when
  `required − below ≤ 2` USD/MWh. A rerun reproduces a threshold when it gives the same classification and a bracket
  that overlaps the published one.
- **Plans.** Plans solved to the MIP gap (1e-3 for platform and L3 solves, 1e-6 for market year solves) reproduce up
  to that gap. Plans that stopped at the time limit (status `time_limit`, gap in `summary.json`) reproduce only up to
  their reported gap and can end at another incumbent on another machine or Gurobi version. With one thread per solve
  and the same Gurobi version, solves that finish before the time limit give the same result on the same machine.
- **Post-processing.** Run on the published stage outputs, the published post-processing reproduces every number of the
  tables in `analysis/` and `report/` that the original post-processing wrote. The published outputs differ from those
  in metadata only (paths, execution-identity and file hashes, code-identity records, timestamps, wall times, worker
  counts), in English labels and notes where the original ones were Chinese, in the relabelled provenance columns of the
  component workbook, and in the seven `*_25b` columns of `analysis/new_cases/diag_p4.csv` (and its report query),
  which compared with an earlier, unpublished input build and were removed.
