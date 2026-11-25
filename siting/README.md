# CONUS SMR siting screen

A screening-level geographic inventory of land in the contiguous United States (48 states and DC) that could host a
small modular reactor: public data on one 90 m grid, 98 machine-readable rules with their legal character, 9 screening
scenarios (S0–S8), contiguous patch extraction, and land-footprint feasibility for 9 reactor archetypes. The result is
a screening inventory, not a licensing conclusion. The integrated input build reads its patches and plant records to
form the SMR candidate sites of the model.

## Layout

| Path | Contents |
| --- | --- |
| `config/catalog.yaml` | Data sources: provider, URL, retrieval method, licence and status, and the data that could not be obtained |
| `config/grid.yaml` | The 90 m CONUS grid (NLCD Albers, 53,334 × 35,000 cells) |
| `config/rules.yaml` | Rules: layer, operator, threshold, rule type, legal status and registry ids |
| `config/scenarios.yaml` | Exclusion and flag lists of S0–S8 (`extends`, `remove`) |
| `config/archetypes.yaml` | Reactor archetypes with compact / central / generous footprints and their sources |
| `config/state_gates.yaml` | State policy gates on new nuclear generation, by class |
| `registry/regulatory_2026-09-09/` | The regulatory registry the rules cite (`registry_ids`), kept verbatim (in Chinese, with English source titles and URLs) |
| `registry/registry_ledger_2026-09-09.csv` | The registry normalised to one English-keyed ledger by `scripts/import_registry.py` |
| `scripts/` | Command-line entry points (below) |
| `../src/smr_dc_learning/siting/` | The package: `grid`, `vectors`, `distance`, `arcgis`, `compute`, `layers/*`, `rules`, `scenarios`, `patches`, `summary` |
| `../tests/test_siting_*.py` | Unit tests on synthetic rasters |

## Data

The raw downloads (about 200 GB under `data/raw/siting/`) and the siting rasters are not part of this repository.
Every source, with its URL and retrieval date, is listed in `config/catalog.yaml`; the SHA-256, size and timestamp of
each raw archive used for the article are in `data/provenance/siting_raw_manifest.json` (written as
`data/raw/siting/manifest.json` by `scripts/write_raw_manifest.py`).

## Run order

Run from the repository root with the project environment (`.venv/bin/python`).

```bash
# 1. Fetch the data (resumable; about 200 GB under data/raw/siting/)
python siting/scripts/fetch_features.py              # HIFLD transmission and pipelines, FAA airports and runways, NPS NRHP, BTS waterways
python siting/scripts/list_3dep_tiles.py            # writes data/raw/siting/3dep/tile_index.json (see below)
python siting/scripts/fetch_3dep_tiles.py            # 1,168 3DEP 1-arc-second tiles listed in that index
python siting/scripts/fetch_fema_tiles.py --workers 6    # about 6,400 NFHL SFHA tiles rendered at 9 m
python siting/scripts/extract_frs_hazardous.py       # EPA FRS -> frs/frs_rmp_tri.parquet (TRI reporters and NAICS hazard classes)
# Other sources: the direct downloads listed in config/catalog.yaml (NWI as one geodatabase zip per state); HIFLD
# substations and the NETL layers through smr_dc_learning.siting.arcgis.fetch_layer; the wildfire tiles are fetched
# inside the wildfire step; Census blocks and NHD come from a cache under data/raw/smr_siting_2026-09-08/.

# 2. Layers (order matters: developed needs landcover, gates needs jurisdiction, cooling needs water,
#    geology needs terrain and water)
python siting/scripts/build_layers.py jurisdiction gates landcover developed protected water cooling \
    population seismic terrain flood environment infrastructure datacenters structures renewables geology \
    network incentives wildfire
python siting/scripts/build_layers.py wetlands --workers 6     # NWI rasterisation needs a lot of memory

# 3. Scenario screening, patches, summaries, validation
S="S0_baseline_open S1_screen_moderate S2_screen_strict S3_state_gates S4_orsage_lwr_smr S5_orsage_large_lwr S6_orsage_advanced_dry S7_brownfield_redevelopment S8_all_constraints"
python siting/scripts/run_scenarios.py               # all scenarios when none is named
python siting/scripts/build_patches.py $S            # --polygons also exports GeoPackage outlines of patches >= 100 ha
python siting/scripts/summarize.py $S
python siting/scripts/validate.py
python siting/scripts/write_raw_manifest.py          # SHA-256 of the raw inputs
python -m pytest tests/test_siting_*.py -q
```

`list_3dep_tiles.py` writes, and `fetch_3dep_tiles.py` reads, the tile index `data/raw/siting/3dep/tile_index.json`: for every 1° CONUS cell
`n<lat>w<lon>` that has a tile, the object key `StagedProducts/Elevation/1/TIFF/current/<cell>/USGS_1_<cell>.tif`, its
size and last-modified time, listed from the USGS TNM staged-products bucket (`https://prd-tnm.s3.amazonaws.com/`).

Layer reuse: the steps that go through `layers/common.mask_and_distance` (roads, railways, transmission, pipelines,
power plants, TRI facilities, military land, dams, waterways) rebuild their masks from the current inputs every time and
reuse an existing (expensive) `dist_<name>.tif` only when the rebuilt mask equals the mask on disk cell by cell and the
recorded distance cap is unchanged, so a change of inputs or code recomputes the distances. Airports, FRS hazard sites,
substations, PeeringDB facilities, wind and solar, and data centers always recompute their distances.
`build_patches.py` reuses `labels_<S>.tif` when it is newer than `status_<S>.tif`. After a scenario changes, rerun every
step downstream of it and then rebuild the integrated inputs (the candidate-site table reads the patch tables, label
rasters, status rasters and exclusion-bit rasters).

Run times on a 64-core workstation: 0.5–3.5 min per layer step (structures, geology and network about 3.5 min each);
3–9 min per scenario; about 3 min of patch extraction per scenario; about 4 min for the summaries.

## Processes and GPU

- Worker processes: `--workers N`, else `SITING_WORKERS`, else the number of physical cores (`lscpu`); the structures
  step limits itself to 12.
- With `SITING_GPU=1` the population FFT disc sums, and the opening and inner distance transform of the patch step, use
  CuPy (worker processes take turns binding the GPUs; CuPy and the CUDA runtime libraries must be installed, they are
  not in `requirements-lock.txt`). The distance layers always use SciPy. GeoTIFF decompression and vector rasterisation
  are the bottleneck, so the GPU gains little and the CPU path is the default.
- Connected-component labelling and the summaries read whole grid rasters (the uint64 exclusion-bit raster of one
  scenario is about 15 GB).

## Outputs

| Path | Contents |
| --- | --- |
| `data/raw/siting/<source>/` | Downloaded files and ArcGIS pages (about 200 GB); `manifest.json` holds the SHA-256 of 159 files |
| `data/raw/smr_siting_2026-09-08/{population,water}` | Census block and NHD caches |
| `data/processed/siting_conus_2026-09-09/layers/` | 167 GeoTIFF layers (12 GB), `layers_manifest.json`, and `airports_faa.csv`, `plants_eia860_2024.csv`, `substations_hifld_copy.csv`, `peeringdb_facilities_us.csv`, `water_river_stats.csv` |
| `…/scenarios/` | `status_`, `exclbits_`, `flagbits_` and `unknownbits_<S>.tif` of the 9 scenarios (6.4 GB); `summary_<S>.json` |
| `…/patches/` | `labels_<S>.tif`, `.sizes.npy`, `patches_<S>.parquet` (1.9 GB); `patches_summary_<S>.json` |
| `…/summary/` | 11 CSV tables, `validation.json`, `SMR_siting_CONUS_summary_2026-09-09.xlsx` |

None of these outputs is shipped; a new environment rebuilds them in the order above. The integrated input build reads
`patches_<S>.parquet`, `labels_<S>.tif`, `status_`/`exclbits_<S>.tif`, `plants_eia860_2024.csv` and
`substations_hifld_copy.csv`.

The `structures` step unpacks each state's geodatabase into `data/raw/siting/usa_structures/_extract_tmp/` and deletes it
afterwards, so `data/raw/` cannot be mounted read-only. For an isolated rebuild, the raw data can be mirrored as
per-file symbolic links (`cp -rs`).
