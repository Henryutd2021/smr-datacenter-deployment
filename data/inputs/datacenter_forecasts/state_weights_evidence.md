# EPRI state-allocation evidence check

Evidence-only record of the EPRI state dashboard data (retrieved 2026-09-16). No
project code reads the extracted state tables. Because EPRI includes cryptocurrency mining, the national loader
(`integrated/macro_demand.py`) rejects raw EPRI paths by default and admits them
only as explicitly opted-in, non-comparable sensitivity paths; see
[README.md](README.md).

## Decision

Numeric state forecasts are available, but **they include cryptocurrency
mining**. The dashboard exposes no crypto-specific series, category, or
subtraction. These data therefore cannot meet the requested crypto-excluded
allocation scope. No `state_weights.csv` is supplied, and both the extracted
state table and its manifest mark eligibility as false. Normalizing a broader
scope to a national total does not remove its geographic bias.

The same scope caveat applies to the EPRI FAQ national alternatives. The loader
rejects them without an explicit scope-mismatch sensitivity opt-in; even then they
are not model-ready or scope-equivalent alternatives to crypto-excluded LBNL demand.

## Primary access

- [State dashboard](https://powering-intelligence.epri.com/dashboard/): its
  Download Data control offers all states and the US total in CSV, JSON, or XLSX.
- [Public numeric asset](https://powering-intelligence.epri.com/assets/index.html-BnOKIAPk.js):
  the `As` array contains all six numeric/categorical source fields. Downloads
  are generated client-side from this array, not fetched from a separate REST
  data endpoint. The hashed asset name can change with a new site build.
- [Scope and scenario method](https://powering-intelligence.epri.com/nominal-capacity.html):
  estimates cover hyperscale, colocation, enterprise, and cryptocurrency mining.
- [Annual-energy method](https://powering-intelligence.epri.com/annual-peak-use.html):
  annual energy and peak load differ from nominal IT capacity. Use annual TWh
  when assessing energy shares; do not use nominal capacity as annual load.

The website is the February 2026 release. Its pinned dashboard metadata records
`git.updatedTime=1771956771000`, or 2026-02-24 18:12:51 UTC, before the publication
cutoff. Retrieval timestamps and SHA-256 hashes are in the separate
`state_forecasts_manifest.json`. The report-text bundle (`epri_app_20260916.js`)
is also registered in `catalog.yaml` as national scope evidence.

## Local evidence

The extracted dashboard tables are not redistributed here, because EPRI reserves reproduction rights; their SHA-256
values and the extraction record are kept.

- `epri_dashboard_values_including_crypto.csv` (not shipped): 1,275 original records; key
  `(scenario, state, year)`. Contains 50 states plus a separate `US` aggregate.
  The `hist` case covers 2021-2024, and low/medium/high cover 2024-2030. Do not
  sum the US aggregate with its constituent states or stack different cases.
- `epri_state_forecasts_including_crypto.csv` (not shipped): 150 state-only records, 50 states
  for each 2030 low/medium/high case. Keeps original rounded annual TWh, nominal
  IT GW, and peak GW; adds explicit source, scope, prediction, and eligibility
  columns. It does not contain normalized allocation weights.
- `state_forecasts_manifest.json`: source scope, geography, units, dates,
  extraction method, reconciliation, hashes, and the rejected-use status.
- `snapshots/` (not shipped): `epri_dashboard_20260916.js` (numeric array and export code),
  `epri_dashboard_metadata_20260916.js` (dashboard metadata and date), `epri_app_20260916.js` (route registry and
  report scope text) and `epri_dashboard_20260916.html` (public entry point and asset links). The URL, retrieval time
  and SHA-256 of each asset are under `snapshots` in `state_forecasts_manifest.json`. `epri_app_20260916.js` is also in
  `catalog.yaml`, from which `scripts/fetch_datacenter_forecasts.py` downloads it; the dashboard assets are downloaded
  from their recorded URLs. The asset file names are build hashes that change when EPRI rebuilds the site, so an
  asset may no longer be served at its URL.

## Validation

| 2030 case | Sum of 50 states, TWh | Published US, TWh | Difference, TWh |
| --- | ---: | ---: | ---: |
| Low | 383.683 | 383.684 | -0.001 |
| Medium | 596.349 | 596.350 | -0.001 |
| High | 793.699 | 793.701 | -0.002 |

Keys are unique, fields are nonmissing, numeric values are finite/nonnegative,
and all case/year state sums and national totals are positive. All 50 states
are present; DC and territories are not separately reported. Source zeros are
retained, not imputed. Across every source case/year, the largest annual-energy
reconciliation discrepancy is 0.006 TWh. This is within the conservative
0.0255 TWh bound for 51 independently rounded values at 0.001 TWh precision.
Rounding discrepancies are documented, not silently assigned to a state.

The 2030 rows are predictions, not observations. The historical rows are
modeled historical estimates, not metered measurements. Scenarios already
include project-completion assumptions; do not apply realization probabilities
again. The source horizon ends in 2030: retaining its state shares afterward
would be an additional explicitly labeled spatial assumption.

## Inspectable extraction

The array is parsed as JSON5 data without executing downloaded JavaScript.
With the dashboard snapshot in `snapshots/`, the original source records can be reproduced from the project root and
checked against the hashes recorded in `state_forecasts_manifest.json`; the extracted table was written with
`DataFrame.to_csv(index=False)`, so its SHA-256 identifies it without the file:

```python
import hashlib
import json
from pathlib import Path

import json5
import pandas as pd

data = Path('data/inputs/datacenter_forecasts')
record = json.loads((data / 'state_forecasts_manifest.json').read_text())
snapshot = data / 'snapshots/epri_dashboard_20260916.js'
assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == record['snapshots'][snapshot.name]['sha256']
text = snapshot.read_text()
assert text.count('As=[{scenario:') == 1
start = text.index('As=[{scenario:') + 3
end = text.index('],La=As', start) + 1
original = pd.DataFrame(json5.loads(text[start:end]))
assert len(original) == 1275
assert not original.duplicated(['scenario', 'state', 'year']).any()
extracted = record['outputs']['epri_dashboard_values_including_crypto.csv']['sha256']
assert hashlib.sha256(original.to_csv(index=False).encode()).hexdigest() == extracted
states = original.loc[original.year.eq(2030) & original.state.ne('US')]
assert len(states) == 150
assert states.groupby('scenario').state.nunique().eq(50).all()
assert states.groupby('scenario').annual_TWh.sum().gt(0).all()
```

No verified crypto-excluded state allocation exists in these data. A
matching-scope state series, or a source-backed state/year/scenario crypto split,
is required before they can serve as state allocation weights.
