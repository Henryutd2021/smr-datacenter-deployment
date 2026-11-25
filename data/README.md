# Data

## Shipped in this repository

| Path | Content |
| --- | --- |
| `article/` | The article's Source Data (`source_data/`, one file per figure panel, described in `article/README.md`) and Supplementary Data 1–3 with their dictionaries (component-learning items, candidate demand segments with baseline prices, model parameters) |
| `processed/integrated_grouped_2026-09-25d/` | The four frozen runtime tables that the deployment model reads (input build 25d); see `processed/README.md` |
| `inputs/components/` | INL cost workbook and the component learning-rate workbook; see `inputs/components/README.md` |
| `inputs/datacenter_forecasts/` | National data-center demand paths and the real electricity price index, with their source register; see its README |
| `raw/geo/cb_2023_us_state_5m.zip` | US Census Bureau 2023 cartographic state boundaries (public domain), used for the maps |
| `provenance/` | Source registry of every input the pipeline reads (`manifest.yaml`: URL, version, retrieval date, SHA-256, licence, and whether it is shipped), the hashes of the siting downloads (`siting_raw_manifest.json`) and the electricity-price download logs |

The outputs of every optimization run of the article are in `../results/` (see `../studies/`).

## Not shipped, and how to obtain it

The full input build starts from about 200 GB of downloads and from facility-level data-center records, so the
repository ships the frozen model inputs instead. `provenance/manifest.yaml` lists each source below with its origin,
version and the SHA-256 of the file or files used; for the siting layers the URLs are in `../siting/config/catalog.yaml`
and the full hashes in `provenance/siting_raw_manifest.json`. Web pages, trackers and hosted services give different
files on a new retrieval, and the recorded hashes show whether a new download matches the one used here.

- **Siting layers** (`data/raw/siting/`, the bulk of the 200 GB): land cover (NLCD 2024), protected areas (PAD-US
  4.1), population, urban areas and structures (Census TIGER and 2020 blocks, SSP county projections, USA
  Structures), elevation (3DEP), seismic hazard (USGS NSHM 2023, Vs30), Quaternary faults, karst and landslide
  susceptibility, flood hazard (FEMA NFHL), hydrography (NHD), dams (NID), wetlands (NWI), critical habitat, historic
  places (NRHP), wildfire hazard, airports and runways (FAA), transmission lines, substations and pipelines (HIFLD),
  power plants (EIA-860), wind and solar plants (USWTDB, USPVDB), hazardous facilities (EPA FRS), nonattainment
  areas, coal mining and energy communities (NETL), waterways (BTS) and interconnection facilities (PeeringDB).
  `../siting/config/catalog.yaml` lists every source. `../siting/scripts/` downloads and processes them; see
  `../siting/README.md`. The data-center distance layer of the screen also reads facility-level tables built from the
  data-center records described below.
- **Electricity prices** (`data/raw/lmp_native/`): 2024 day-ahead prices from the ISO/RTO public archives (NYISO,
  ISO-NE, CAISO, MISO, PJM via `scripts/fetch_native_zonal_da_lmp.py` and `scripts/fetch_pjm_dm2_zonal_da_lmp.py`;
  ERCOT from its market information system), EIA-861 2024 utility sales and revenue, and a GridStatus reference
  series of 24 hub and zonal prices for 2022–2025.
- **Geography** (`data/raw/geo/`): HIFLD retail service territories, EPA IPM v6 regions, Census 2024 gazetteer
  points, and ERCOT and NYISO load-zone polygons (the NYISO zone file is the property of the New York Power Authority
  and may not be redistributed).
- **Interconnection queues**: LBNL *Queued Up* 2026 workbook (CC BY 4.0).
- **Data-center facilities** (`data/inputs/datacenters/`): the IM3 Open Source Data Center Atlas of the Pacific
  Northwest National Laboratory (ODbL-1.0), Cleanview's public tracker (`scripts/dc_fetch_cleanview.py`), Compute
  Atlas, Server Country and Epoch AI (CC BY 4.0), the Aterio US Data Centers Dashboard (proprietary), operator
  disclosures, and the authors' evidence and correction tables built on these records. Facility-level records from
  commercial inventories are under licence terms that do not allow redistribution, so this folder is not shipped;
  the demand enters the shipped model inputs aggregated to demand groups.

With all sources in place, `docs/reproduction.md` gives the order of the input build.

## Licences

- **Code**: MIT (`../LICENSE`).
- **Data created for this study**: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). This covers the
  learning-rate workbook, the Source Data and Supplementary Data in `article/`, the run outputs in `../results/`, and
  the curated tables in `inputs/datacenter_forecasts/` other than the source values they quote.
- **`processed/integrated_grouped_2026-09-25d/*.parquet`**: Open Database License 1.0
  (https://opendatacommons.org/licenses/odbl/1-0/). These tables are derived in part from the IM3 Open Source Data
  Center Atlas (Mongird et al., MSD-LIVE, doi:10.57931/3017294), which is made available under the ODbL and contains
  OpenStreetMap data (© OpenStreetMap contributors). They also use Compute Atlas (Edward Kubiak / Compute Atlas),
  Server Country (Jillian Bommarito and Michael James Bommarito, 2026) and Epoch AI, all CC BY 4.0, and records of commercial
  inventories. Facility records enter only after aggregation and transformation (load conversion, realization
  probabilities and calibration to national totals), and the demand table carries no facility or operator names; the
  candidate-site table names existing power plants and utilities from public EIA data. The licence notice
  `processed/integrated_grouped_2026-09-25d/LICENSE.md` travels with the tables. Source Data and run outputs computed
  from these tables carry the same attributions (`article/LICENSE.md`, `../results/LICENSE.md`).
- **Third-party files shipped unchanged in content**: the INL cost workbook (data of a U.S. Department of Energy
  report; personal and local metadata of the file package removed), the Census state boundaries (public domain) and the EIA values in
  `inputs/datacenter_forecasts/` (public domain).
