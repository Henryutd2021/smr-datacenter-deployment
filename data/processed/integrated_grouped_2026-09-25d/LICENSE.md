# Licence of the runtime tables

The four Parquet tables in this folder (`anchor_demand.parquet`, `outside_price_paths.parquet`,
`smr_candidate_sites.parquet` and `delivery_edges.parquet`) are made available under the Open Database License (ODbL)
v1.0, https://opendatacommons.org/licenses/odbl/1-0/. Any rights in individual contents of the tables are licensed
under the Database Contents License v1.0, https://opendatacommons.org/licenses/dbcl/1-0/.

The tables contain information from these databases:

- IM3 Open Source Data Center Atlas (Mongird et al., Pacific Northwest National Laboratory; MSD-LIVE,
  doi:10.57931/3017294), made available under the ODbL. It contains OpenStreetMap data, © OpenStreetMap contributors.
- Compute Atlas (attribution: Edward Kubiak / Compute Atlas), CC BY 4.0.
- Server Country (attribution: Jillian Bommarito and Michael James Bommarito, 2026), CC BY 4.0.
- Epoch AI, AI data centers data (https://epoch.ai/data/ai-data-centers), CC BY 4.0.

They also use public-domain US government data and records of commercial data-center inventories, all listed in
`data/provenance/manifest.yaml`. Facility records enter the demand table only aggregated to demand groups, and the demand
table carries no facility or operator names. The candidate-site table names existing power plants and utilities from
public EIA data.

Source Data and run outputs computed from these tables (`data/article/`, `results/`) carry the same attribution.
