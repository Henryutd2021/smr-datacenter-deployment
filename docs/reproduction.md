# Reproducing the results

Every command runs from the repository root with the environment of the top-level README
(`.venv/bin/python`). The pipeline, from the end back to the start:

```text
raw downloads ──► input builds (scripts/, siting/scripts/) ──► frozen model inputs (data/processed/integrated_grouped_2026-09-25d)
                                                                      │
          studies/rerun_25d_2026-10-22 (drivers + scenario files) ──► run outputs (results/)
                                                                      │
                          studies/.../postprocess ──► results/.../analysis, results/.../report
                                                                      │
                    figures/data_build ──► figure data ──► figures (figures/out) and Source Data (data/article)
```

The repository ships the frozen model inputs and every run output, so each stage can be checked on its own.

## 1. Figures and Source Data

```bash
cd figures/fig1 && npm ci && cd ../..   # once, for Fig. 1 (Node.js 22)
bash figures/build_all.sh --data        # figure data from results/, then Figs 1-6 and Extended Data Figs 1-10, then QA
.venv/bin/python -B figures/make_source_data.py figures/data/source_data /tmp/source_data_check/source_data
diff -r /tmp/source_data_check/source_data data/article/source_data && cmp /tmp/source_data_check/README.md data/article/README.md
```

The data stage reads the run outputs in `results/` and the frozen model inputs and writes `figures/data/source_data/`
and `figures/data/numbers*.json` (not tracked); it does not solve. Single figures (`figures/run_cells.py`) need these
files, so run the data stage first. The drawing stage writes PDF and PNG files to `figures/out/main` and
`figures/out/ed`. `figures/make_source_data.py` renames the figure data into the article's Source Data and writes its
README next to the output folder; the result equals `data/article/source_data/` and `data/article/README.md` byte for
byte. The QA step ends `build_all.sh` with status 1 after every figure is written, because Fig. 6 has a 4.4 mm blank
band against a 3 mm limit, as in the published figure; `figures/README.md` lists the tools (Arial, Node.js,
LibreOffice, pdftoppm) and the checks.

## 2. Post-processing of the run outputs

Check the shipped results first:

```bash
.venv/bin/python -B studies/rerun_25d_2026-10-22/freeze/check_freeze.py
```

`check_freeze.py` compares every results file with `studies/rerun_25d_2026-10-22/freeze/results_manifest.json`. Then
regenerate the post-processing:

```bash
.venv/bin/python -B studies/rerun_25d_2026-10-22/postprocess/model_fingerprints.py --workers 48
rm -rf results/rerun_25d_2026-10-22/analysis results/rerun_25d_2026-10-22/report results/rerun_25d_2026-10-22/views
.venv/bin/python -B studies/rerun_25d_2026-10-22/postprocess/run_postprocess.py
git status --short results/
```

The first command rebuilds the model of every published run with the current code, without solving, and checks that
its fingerprint equals the one the run recorded (about 80 s on 48 processes). The post-processing refuses to run
without that evidence. It then verifies the batch against its definitions and writes `analysis/` and `report/` (about
2 minutes). Compared with the shipped files, the regenerated ones differ only in timestamps, wall times, worker counts
and the analysis identity hashes, which depend on the environment; `git diff` shows them.
[studies/rerun_25d_2026-10-22/README.md](../studies/rerun_25d_2026-10-22/README.md) explains the batch, the
acceptance check and what counts as reproduced.

## 3. Single scenarios

`config/commercialization/base.yaml` holds the reference case and `config/commercialization/scenarios.yaml` the
experiment grids. Outputs go to the directory given by `--out-dir`.

```bash
.venv/bin/python scripts/run_commercialization.py --out-dir runs/platform                      # coordinated deployment, reference ITC
.venv/bin/python scripts/run_commercialization.py --lens market --out-dir runs/market          # sequential entry
.venv/bin/python scripts/run_commercialization.py --lens public_min_support --set policy.case=P1_no_support \
    --out-dir runs/l3                                                                          # minimum public support
.venv/bin/python scripts/run_commercialization.py --set wtp.uplift_usd_per_mwh=105.546875 --out-dir runs/plan_105
.venv/bin/python scripts/run_commercialization_experiments.py anchor_platform anchor_market anchor_l3 \
    --out-dir runs/anchors --workers 4
.venv/bin/python scripts/analyze_learning_mechanism.py --out-dir runs/learning                 # cost and learning tables, no solve
```

`--set a.b=v` overrides any key of `base.yaml` (an unknown key is an error). The minimum-support lens needs a policy
case without project-specific support (`P1_no_support`, `P4_carbon190` or `P5_clean_firm_premium`). The experiment
runner uses one Gurobi thread per solve and caps `--workers` by physical cores and memory; `--resume` continues an
interrupted grid. Each run writes its plan tables, `summary.json` (orders, values, solver status and optimality gap),
the resolved `config.yaml` and `run_meta.json` (input hashes and package versions). Before every run the model checks the runtime tables and the
two workbooks against `config/commercialization/frozen_inputs_2026-09-25d.yaml`.

## 4. All optimization runs of the article

```bash
.venv/bin/python studies/rerun_25d_2026-10-22/run_all.py      # stages 1-3
.venv/bin/python studies/rerun_25d_2026-10-22/run_stage4.py   # stage 4
```

followed by stage 5, the L3 refinement cells and the unannounced-load supplement as given in
[studies/rerun_25d_2026-10-22/README.md](../studies/rerun_25d_2026-10-22/README.md) and
[studies/supplement_unannounced_2026-11-24/README.md](../studies/supplement_unannounced_2026-11-24/README.md). The
drivers write into `results/` and replace the published outputs, so run them in a separate clone. On a 64-core
workstation stages 1 to 5 took about 7 hours, and each refinement cell 0.2 to 1.7 hours. Plans that reached the solver
time limit reproduce only up to their reported optimality gap.

## 5. The model inputs from raw data

This step cannot be run from the repository alone. It needs the raw downloads (about 200 GB) and several inputs that are
not redistributed:

- **Public downloads.** `data/provenance/manifest.yaml` and `siting/config/catalog.yaml` give the URL, version and,
  where recorded, the SHA-256 of each source; `data/provenance/siting_raw_manifest.json` lists the hashes of the
  siting archives. Place the files at the paths listed there.
- **Siting caches.** The Census 2020 block and NHD hydrography layers were read from ArcGIS REST caches
  (`data/raw/smr_siting_2026-09-08/population` and `water`) that have no fetch script here; query the services listed
  in `siting/config/catalog.yaml` to rebuild them.
- **Data-center records.** The demand build and the siting data-center layer read facility-level records: the PNNL
  IM3 atlas, Cleanview, Compute Atlas, Server Country, Epoch AI, Aterio and operator disclosures, combined with the
  authors' evidence and correction tables (`data/inputs/datacenters/`). The commercial records must be obtained from
  their providers under their licences; the authors' tables are not released, because they reproduce those records.
- **Price reference.** `data/raw/lmp_reference/gridstatus_representative_da_lmp_2022_2025.parquet`, 24 hub and zonal
  day-ahead series retrieved through the GridStatus API, is not redistributed; `data/provenance/lmp_reference_import.json`
  lists its locations, period and columns, and `data/provenance/manifest.yaml` its SHA-256.

With these in place, run in this order:

1. **Siting screen** (about 3.2 hours): the steps of [siting/README.md](../siting/README.md), which write
   `data/processed/siting_conus_2026-09-09/`. Its data-center distance layer reads facility tables of 2026-09-09
   (`data/processed/datacenter_analysis_2026-09-09/sites_national.csv` and `sites_pnnl.csv`, written by
   `scripts/dc_analyze_geography.py` from an earlier version of the evidence tables). That layer enters only the
   `dist_datacenter_m` attribute of the candidate sites and an information-only flag, not the screening or the model.
2. **Site and price inputs**:
   ```bash
   .venv/bin/python scripts/build_inputs.py --out-dir data/processed/site_inputs_2026-09-25d \
       --reference-lmp-parquet data/raw/lmp_reference/gridstatus_representative_da_lmp_2022_2025.parquet
   ```
3. **Data-center capacity and the national facility table**:
   ```bash
   .venv/bin/python scripts/dc_build_pnnl_capacity.py --out data/processed/datacenter_capacity_2026-09-25d
   .venv/bin/python scripts/dc_build_national_table.py \
       --pnnl data/processed/datacenter_capacity_2026-09-25d/pnnl_capacity.csv \
       --corrections data/inputs/datacenters/evidence/national_table_corrections.csv \
       --out data/processed/datacenter_national_2026-09-25d
   ```
4. **Integrated input build** (demand, candidate sites, delivery links, priors; about 5 minutes):
   ```bash
   .venv/bin/python scripts/build_integrated_inputs.py --out-dir data/processed/integrated_grouped_rebuild
   ```

Give every step its output directory explicitly: some scripts default to other directory names.
`config/integrated/base.yaml` (`inputs`) names the upstream directories that step 4 reads. Each step records the hashes
of its inputs, outputs and source code in `build_meta*.json`, and the integrated build checks them down to the sources.

When the whole chain was last rebuilt from raw data, the four runtime tables matched their frozen hashes byte for byte.
The shipped `anchor_demand.parquet` differs from that build only in its `operator` column, which is emptied here and
which the model does not read. To use a rebuild in the model, point `inputs.processed_dir` at it with a frozen
manifest of its own (or `inputs.frozen_manifest: null`).
