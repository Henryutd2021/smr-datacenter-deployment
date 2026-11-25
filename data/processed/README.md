# Frozen model inputs (25d)

`integrated_grouped_2026-09-25d/` holds the four runtime tables that the deployment model reads for every result of
the article. They are the output of `scripts/build_integrated_inputs.py` (input build "25d", 2026-10-22), shipped as
built except for the emptied operator column described below; their SHA-256 values, together with those of the two component workbooks, are listed in
`config/commercialization/frozen_inputs_2026-09-25d.yaml` and checked before every run.

| Table | Rows | Content |
| --- | ---: | --- |
| `anchor_demand.parquet` | 53,280 | Data-center demand by demand group and year (2026–2070): existing, announced and unannounced load, expected and serviceable load, region, buyer class, baseline price components and SMR-candidate flags |
| `outside_price_paths.parquet` | 53,280 | Baseline (non-reactor) electricity price of each demand group and year, 2024 USD per MWh |
| `smr_candidate_sites.parquet` | 18,035 | Candidate reactor sites from the national siting screen and the brownfield candidates: location, region, land, plant positions, state restrictions and earliest order year under each siting scenario |
| `delivery_edges.parquet` | 607,328 | Site–demand delivery links: distance, delivery tier, eligibility, interconnection lead time |

Demand is aggregated to demand groups, and a group may hold a single facility. Operator names are removed: the
`operator` column of `anchor_demand.parquet` is kept but empty, and the model does not read it. The other three tables
are shipped as built; the candidate-site table keeps the names of existing power plants and their utilities from public
EIA data. The tables are licensed under the Open Database License 1.0; the notice with its attributions is
`integrated_grouped_2026-09-25d/LICENSE.md`, and `data/README.md` lists the licences of all shipped data.

The build records that normally sit next to these tables (`build_meta_*.json`) are not shipped, because they name
upstream files that are not redistributed. Without them the model checks the approved bytes only
(`inputs.frozen_manifest`). A rebuild from raw data writes new records and is then checked down to its sources;
write it to a new directory and give it its own frozen manifest.
