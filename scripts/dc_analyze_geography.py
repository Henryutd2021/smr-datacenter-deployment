#!/usr/bin/env python3
"""Descriptive geography: spatial clustering and aggregates.

Reads the PNNL capacity table and the national table (the 2026-09-09 releases); writes
data/processed/datacenter_analysis_2026-09-09/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smr_dc_learning.datacenters import analysis, geo, sources

PNNL_DIR = ROOT / "data/processed/datacenter_capacity_2026-09-09"
NAT_DIR = ROOT / "data/processed/datacenter_national_2026-09-09"
OUT = ROOT / "data/processed/datacenter_analysis_2026-09-09"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    pnnl = pd.read_csv(PNNL_DIR / "pnnl_capacity.csv", low_memory=False)
    nat = pd.read_csv(NAT_DIR / "us_datacenters_clean.csv", low_memory=False)
    iso = sources.load_iso()
    nat_geo = nat.dropna(subset=["lat", "lon"])
    nat.loc[nat_geo.index, "iso"] = geo.assign_polygon_attribute(
        nat_geo["lat"].to_numpy(), nat_geo["lon"].to_numpy(), iso, "iso"
    )

    ps = analysis.pnnl_sites(pnnl)
    ns = analysis.national_sites(nat)
    ps.to_csv(out / "sites_pnnl.csv", index=False, encoding="utf-8-sig")
    ns.to_csv(out / "sites_national.csv", index=False, encoding="utf-8-sig")
    print("analysis units:", len(ps), "PNNL sites;", len(ns), "national sites")

    tables: dict[str, pd.DataFrame] = {}
    for tag, sites in (("pnnl", ps), ("national", ns)):
        nb = analysis.neighbourhoods(sites)
        tables[f"neighbourhoods_{tag}"] = nb
        for r in analysis.RADII:
            mem, summ = analysis.clusters(sites, r, "radius_cover")
            tables[f"clusters_{tag}_{int(r)}km"] = summ
            tables[f"cluster_members_{tag}_{int(r)}km"] = mem
        mem, summ = analysis.clusters(sites, 10.0, "dbscan", min_samples=3)
        tables[f"clusters_{tag}_dbscan10km"] = summ
        tables[f"cluster_members_{tag}_dbscan10km"] = mem
        tables[f"by_state_{tag}"] = analysis.aggregate(sites, "state")
        tables[f"by_iso_{tag}"] = analysis.aggregate(sites, "iso")
        tables[f"by_operator_class_{tag}"] = analysis.aggregate(sites, "operator_class")
        tables[f"operators_{tag}"] = analysis.operator_table(sites, top=40)
    tables["coverage_gap"] = analysis.coverage_gap(ns, ps, km=2.0)
    tables["pipeline_around_pnnl"] = analysis.pipeline_around_pnnl(ps, ns)
    tables["smr_hubs_national_10km"] = analysis.smr_hubs(tables["clusters_national_10km"], 300.0)
    tables["smr_hubs_pnnl_10km"] = analysis.smr_hubs(tables["clusters_pnnl_10km"], 300.0)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (PNNL_DIR / "pnnl_capacity.csv", NAT_DIR / "us_datacenters_clean.csv")
        },
        "tables": {k: len(v) for k, v in tables.items()},
        "units": {"pnnl_sites": len(ps), "national_sites": len(ns)},
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("tables:", {k: len(v) for k, v in tables.items() if not k.startswith("cluster_members")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
