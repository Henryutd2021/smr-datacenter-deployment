# National data-center electricity demand and price index

Evidence behind the national data-center demand path and the real electricity price index of the demand build.
`src/smr_dc_learning/integrated/macro_demand.py` (`load_forecast`, `select_price_index`) reads these files. Source
publications are those available on 2026-09-16.

| File | Content |
| --- | --- |
| `catalog.yaml` | Source register: title, publisher, date, URL, DOI, scope and the SHA-256 of each retrieved source file |
| `manifest.json` | Integrity manifest of the normalized files (an input of the demand build) |
| `source_points.csv` | Normalized source values (61 rows) |
| `price_index.csv` | Annual real electricity price index, 2025 = 1, by EIA case and sector (104 rows) |
| `reference_2026_2070.csv`, `paths_2026_2070.csv`, `paths_2026_2130.csv` | Facility-load paths produced by `load_forecast` (reference, low and high scenarios; 2051–2130 tail) |
| `scope_mismatch_sensitivities_2026_2130.csv` | EPRI-based paths that include cryptocurrency mining; reference only, not model-ready |
| `state_forecasts_manifest.json`, `state_weights_evidence.md` | Record of the EPRI state dashboard values (extraction, reconciliation, hashes); the extracted tables are not redistributed, and no model code reads them |
| `example_manifest.json` | Example export manifest |

The retrieved source files (EIA workbooks, the LBNL and EPRI reports, EPRI dashboard assets) are not redistributed.
`scripts/fetch_datacenter_forecasts.py` downloads them from the URLs in `catalog.yaml`; web pages and dashboards may
have changed since the recorded retrieval, which the recorded SHA-256 values reveal.

## Sources and how they are used

| Source | Scope | Values used |
| --- | --- | --- |
| LBNL, *United States Data Center Energy Usage Report* (2025 update, published 2026-06-18; doi:10.71468/P1RP4F) | US facility electricity, excluding cryptocurrency mining | 192 TWh in 2024; 464 TWh in 2028 (reference); 521/649/843 TWh in 2030 (low/reference/high) |
| EIA, *Annual Energy Outlook 2026* (2026-04-08), Narrative Figures workbook, series `CKI000:ga_DataCtrServ` | Server electricity in commercial buildings | Yearly 2025–2050 growth under the Counterfactual Baseline and High Electricity Demand cases |
| EPRI, *Powering Intelligence* (February 2026) FAQ and dashboard | Facility electricity including cryptocurrency mining | About 380–790 TWh in 2030; reference only |

- **Base year.** The stock base year is 2026, the year of the facility inventory. Its value is the selected scenario's
  projection, not an observed stock.
- **Near term.** Years between source end points are interpolated log-linearly (reference: 2024, 2028, 2030; low and
  high: 2024, 2030). Source years keep the source values.
- **To 2050.** The facility path is the LBNL 2030 anchor indexed by EIA server growth,
  `F_t = F_2030 · (S_t / S_2030) · (P_t / P_2030) · (1 − n_2030) / (1 − n_t)`, where `S` is EIA server electricity,
  `P` an assumed PUE and `n` the storage and network share of IT load. In the reference scenario `P` and `n` are
  constant, so the path is the LBNL anchor times EIA server growth. The low and high scenarios use explicit
  illustrative PUE and share trajectories, with the EIA Counterfactual Baseline (low, reference) and High Electricity
  Demand (high) growth.
- **After 2050.** The reference tail holds total load at its 2050 level to 2130. Low and high tails are uncalibrated
  sensitivity assumptions. These years serve the valuation of long-lived plants, not forecasting.
- **Scope check.** The loader requires `facility_total_excluding_cryptocurrency`. The EPRI paths are rejected unless
  `allow_scope_mismatch_sensitivity` is set explicitly, and they are then flagged `model_ready = False`.
- **Units.** TWh are converted to average MW with 8,760 hours per year (1 TWh = 1,000,000 MWh); this is average load,
  not nameplate or peak demand.

## Price index

`price_index.csv` holds 104 annual values from the EIA *Annual Energy Outlook 2026* (commercial and industrial
sectors, Counterfactual Baseline and High Electricity Demand cases, 2025–2050), each normalized to 2025 = 1 within its
case and sector. The model uses it as the real trend of baseline electricity prices.
