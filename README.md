# smr-datacenter-deployment

Code and data for the article *Self-sustaining small modular reactor deployment remains challenging despite surging US
data center demand* by Honglin Li, Jie Zhang, Qiwei Zhang, Hongyu Wu, Fangxing Li and Buxin She (manuscript;
publication details will be added when available).

The study asks whether US data-center electricity demand can carry small modular reactors (SMRs) from first-of-a-kind
costs to deployment that continues without support. An annual optimization model decides, for each year from 2030 to
2060, how many SMR plants to order, where to build them and which data-center demand they serve:

- **Plant.** One order is a 462 MW plant of six 77 MW pressurized-water modules, following the Idaho National
  Laboratory cost assessment. Construction takes five years, and the plant operates for 30 years at 93% availability.
  Money is in 2024 US dollars.
- **Learning.** Capital cost is built bottom-up from the INL cost accounts. Factory items learn with cumulative modules
  ordered nationally, site items with cumulative plants, and the remaining items keep their first-plant cost.
- **Demand.** A national inventory of operating and announced data-center projects, reconciled with national demand
  projections, gives 92.8 GW of candidate load in 529 demand segments, each with a baseline electricity price
  (wholesale, delivery, capacity and clean-energy value).
- **Sites.** A national 90 m siting screen with existing nuclear and coal sites as brownfield candidates gives 8,249
  usable sites with 26,596 plant positions, each with an earliest order year.
- **Decisions.** Coordinated deployment (all orders planned together), sequential entry (each plant must pay its own
  way) and minimum public support. Thresholds are found by bisection over a uniform additional revenue in USD per MWh.

The optimization is a mixed-integer program solved with Gurobi.

## Requirements

- Linux with Python 3.10 (the results were produced with 3.10.12 on Linux x86-64). The experiment runner sizes its
  worker pool from `/proc/meminfo`, so the batch drivers need Linux.
- Gurobi 13 with a valid licence for the optimization (results produced with Gurobi 13.0.3; academic licences are
  free). Gurobi is the only supported solver; the code stops with an error if it is missing or unlicensed.
- For the figures: the Arial font, and for Fig. 1 Node.js 22 with npm, LibreOffice and `pdftoppm` (poppler).

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt   # exact package versions used for the article
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -m "not slow"                    # quick checks; the slow tests solve full models
```

## What can be reproduced, and how

All commands run from the repository root. [docs/reproduction.md](docs/reproduction.md) gives every step in detail.

| Step | Needs | Time |
| --- | --- | --- |
| Figure data, Source Data and figures from the shipped run outputs (`bash figures/build_all.sh --data`, then `figures/make_source_data.py`) | Python; Node.js and LibreOffice for Fig. 1 | minutes |
| Post-processing of the run outputs (`studies/rerun_25d_2026-10-22/postprocess/run_postprocess.py`) | Python with gurobipy (models are built, not solved) | minutes |
| Any single scenario (`scripts/run_commercialization.py`) | Gurobi | seconds to minutes |
| All optimization runs of the article (`studies/rerun_25d_2026-10-22/`) | Gurobi, many cores | about 7 h on 64 cores, plus the refinement cells |
| The model inputs from raw data (`scripts/`, `siting/scripts/`) | Downloads of about 200 GB and data that are not redistributed (see docs/reproduction.md) | about 4 h |

## Repository layout

```text
src/smr_dc_learning/   Python package
  commercialization/   the deployment model: inputs, demand segments, sites, cost and learning, prices, policy, MILP, criteria, frontier search, experiments
  integrated/          the input pipeline (demand inventory and projection, grouping, candidate sites, delivery links, priors) and an annual national planner kept for comparison
  learning/            INL cost accounts, learning-rate workbook, component cost aggregation and learning curves
  datacenters/         data-center capacity matching, estimation and the national facility table
  data/                site and price inputs (wholesale prices, zone mapping, EIA-861)
  siting/              national GIS siting screen
config/                model configuration (commercialization/base.yaml, scenarios.yaml) and input-build configuration
scripts/               entry points: input builds, data fetchers, single runs, experiment grids, diagnostics
siting/                siting configuration, regulatory registry and run scripts
studies/               definitions, drivers and post-processing of the article's optimization runs
results/               outputs of every optimization run of the article and their post-processing
figures/               figure pipeline: figure data from the results, Figs 1-6 and Extended Data Figs 1-10
data/                  frozen model inputs, curated inputs, source registry, Source Data and Supplementary Data
tests/                 pytest suite
docs/                  reproduction guide
```

## Data

[data/README.md](data/README.md) lists what is shipped, where everything else comes from, and the licences. In short,
the repository ships the frozen model inputs, the curated inputs, the outputs of every optimization run, the
article's Source Data and Supplementary Data, and a source registry with URLs and checksums for the raw downloads.
Facility-level records from commercial data-center inventories cannot be redistributed; the demand enters the
shipped model inputs aggregated to demand groups.

## Citation

If you use this code or data, please cite the article (details in [CITATION.cff](CITATION.cff)):

> Honglin Li, Jie Zhang, Qiwei Zhang, Hongyu Wu, Fangxing Li and Buxin She. Self-sustaining small modular reactor
> deployment remains challenging despite surging US data center demand. Manuscript (2026).

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Data created for this study are released under
CC BY 4.0; derived input tables and third-party files keep the licences listed in [data/README.md](data/README.md).
