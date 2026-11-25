#!/usr/bin/env python3
"""Fetch pinned primary evidence and normalize national data-center forecasts.

Default: reuse verified cached snapshots, download missing ones, normalize.
--offline: no network. --verify-only: verify cached evidence and derived CSV.
Mutable upstream URLs may no longer serve the pinned bytes; a changed hash is
an error requiring a deliberate source review, never a silent data refresh.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests
import yaml

from smr_dc_learning.integrated.macro_demand import validate_points

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/inputs/datacenter_forecasts"


def _check_bytes(content: bytes, snapshot: dict) -> None:
    if not content or hashlib.sha256(content).hexdigest() != snapshot["sha256"]:
        raise ValueError(f"Empty content or SHA-256 hash mismatch: {snapshot['url']}")
    media = snapshot["media_type"]
    if media == "application/pdf" and not content.startswith(b"%PDF-"):
        raise ValueError(f"Expected PDF: {snapshot['url']}")
    if "spreadsheetml" in media and not content.startswith(b"PK"):
        raise ValueError(f"Expected XLSX: {snapshot['url']}")


def normalize_sources(data_dir: Path, catalog: dict) -> pd.DataFrame:
    """Preserve published anchors and original annual cells; no interpolation."""
    for snapshot in catalog["snapshots"].values():
        _check_bytes((data_dir / snapshot["path"]).read_bytes(), snapshot)
    rows = []
    for point in catalog["transcribed_points"]:
        row = dict(point)
        row["provenance_status"] = (
            "source_reported_approximate" if point["source_id"] == "EPRI2026" else "source_reported"
        )
        rows.append(row)
    path = data_dir / catalog["snapshots"]["eia_figures"]["path"]
    with path.open("rb") as stream:
        workbook = openpyxl.load_workbook(io.BytesIO(stream.read()), data_only=True, read_only=True)
    try:
        sheet = workbook["7_DataCenters"]
        cells = list(sheet.values)
        title = "Commercial data center server electricity consumption"
        title_rows = [i for i, row in enumerate(cells) if title in row]
        if len(title_rows) != 1:
            raise ValueError("Missing or ambiguous EIA server-only title")
        start = title_rows[0]
        if "billion kilowatthours" not in cells[start + 1]:
            raise ValueError("EIA server series has unexpected unit")
        headers = [
            i for i in range(start + 2, len(cells)) if "Series" in cells[i] and "Case" in cells[i]
        ]
        if len(headers) != 1:
            raise ValueError("Missing or ambiguous EIA annual header")
        header_index = headers[0]
        header = cells[header_index]
        year_columns = {
            int(v): j
            for j, v in enumerate(header)
            if isinstance(v, (int, float)) and 2025 <= v <= 2050 and int(v) == v
        }
        if sorted(year_columns) != list(range(2025, 2051)):
            raise ValueError("Missing EIA annual year columns")
        series_column, case_column = header.index("Series"), header.index("Case")
        cases = {
            "Counterfactual Baseline": "counterfactual_baseline",
            "High Electricity Demand": "high_electricity_demand",
        }
        for label, case in cases.items():
            candidates = [
                (i, row)
                for i, row in enumerate(cells[header_index + 1 :], header_index + 1)
                if row[case_column] == label and row[series_column] == "CKI000:ga_DataCtrServ"
            ]
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous EIA source case: {label}")
            row_index, row = candidates[0]
            for year, col in sorted(year_columns.items()):
                value = row[col]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Missing EIA numeric annual value: {case}/{year}")
                rows.append(
                    {
                        "source_id": "EIAAEO2026",
                        "source_case": case,
                        "year": year,
                        "value_twh": float(value),
                        "snapshot_id": "eia_figures",
                        "prediction_or_observation": "historical_estimate"
                        if year == 2025
                        else "prediction",
                        "provenance_status": "source_reported",
                        "source_locator": (
                            f"7_DataCenters!{openpyxl.utils.get_column_letter(col + 1)}"
                            f"{row_index + 1}; CKI000:ga_DataCtrServ; {label}"
                        ),
                    }
                )
    finally:
        workbook.close()
    for row in rows:
        meta = catalog["sources"][row["source_id"]]
        snapshot = catalog["snapshots"][row["snapshot_id"]]
        row.update(
            {
                field: meta[field]
                for field in ("geography", "scope", "unit", "equipment", "publication_date", "url")
            }
        )
        row["snapshot_sha256"] = snapshot["sha256"]
    return validate_points(
        pd.DataFrame(rows), catalog["sources"], catalog["snapshots"], catalog["cutoff_date"]
    )


def normalize_price_index(data_dir: Path, catalog: dict) -> pd.DataFrame:
    """National sector real-price trends, 2025=1; no extension outside 2025-2050."""
    records = []
    cases = {
        "eia_table3_baseline": ("cb2026", "counterfactual_baseline"),
        "eia_table3_high": ("higheldmd", "high_electricity_demand"),
    }
    sectors = {"commercial": "PRC000:ca_Electricity", "industrial": "PRC000:da_Electricity"}
    for snapshot_id, (code, case) in cases.items():
        spec = catalog["snapshots"][snapshot_id]
        path = data_dir / spec["path"]
        content = path.read_bytes()
        _check_bytes(content, spec)
        workbook = openpyxl.load_workbook(io.BytesIO(content), data_only=True, read_only=True)
        try:
            if len(workbook.sheetnames) != 1:
                raise ValueError("Expected one original AEO price table")
            sheet = workbook.active
            cells = list(sheet.values)
            if not any("Annual Energy Outlook 2026" in row for row in cells):
                raise ValueError("Unexpected price forecast vintage")
            if not any("Scenario" in row and code in row for row in cells):
                raise ValueError(f"Unexpected price source case: {case}")
            if not any("(2025 dollars per MMBtu, unless otherwise noted)" in row for row in cells):
                raise ValueError("Missing price dollar_basis: real 2025 USD/MMBtu")
            headers = [row for row in cells if 2025 in row and 2050 in row]
            if len(headers) != 1:
                raise ValueError("Missing or ambiguous annual price header")
            header = headers[0]
            columns = [(year, header.index(year)) for year in range(2025, 2051)]
            for sector, series in sectors.items():
                matches = [(i, row) for i, row in enumerate(cells, 1) if row[0] == series]
                if len(matches) != 1:
                    raise ValueError(f"Missing/ambiguous real electricity price: {series}")
                row_number, row = matches[0]
                values = [row[col] for _, col in columns]
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
                    raise ValueError(f"Missing numeric annual electricity price: {series}")
                if not np.isfinite(values).all() or any(v <= 0 for v in values):
                    raise ValueError(f"Electricity prices must be finite and positive: {series}")
                for (year, col), value in zip(columns, values, strict=True):
                    coordinate = f"{openpyxl.utils.get_column_letter(col + 1)}{row_number}"
                    records.append(
                        {
                            "year": year,
                            "index": value / values[0],
                            "base_year": 2025,
                            "source_id": "EIAAEO2026Prices",
                            "source_case": case,
                            "sector": sector,
                            "dollar_basis": "real_2025_USD",
                            "source_price_2025usd_per_mmbtu": float(value),
                            "geography": "US",
                            "scope": "national_sector_retail_electricity_price",
                            "provenance_status": "source_price_ratio",
                            "prediction_or_observation": "historical_estimate"
                            if year == 2025
                            else "prediction",
                            "source_locator": f"{sheet.title}!{coordinate}; {series}",
                            "publication_date": spec["publication_date"],
                            "url": spec["url"],
                            "snapshot_id": snapshot_id,
                            "snapshot_sha256": spec["sha256"],
                            "regional_application": (
                                "regional_2024_base_times_national_2025_relative_real_trend_proxy"
                            ),
                        }
                    )
        finally:
            workbook.close()
    return (
        pd.DataFrame(records).sort_values(["source_case", "sector", "year"]).reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    catalog_path = data_dir / "catalog.yaml"
    catalog = yaml.safe_load(catalog_path.read_text())
    manifest_path = data_dir / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    snapshots = {}
    for sid, spec in catalog["snapshots"].items():
        path = data_dir / spec["path"]
        if not path.exists():
            if args.offline or args.verify_only:
                raise FileNotFoundError(f"Missing source snapshot: {path}")
            response = requests.get(spec["url"], timeout=60)
            response.raise_for_status()
            _check_bytes(response.content, spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        _check_bytes(path.read_bytes(), spec)
        previous_snapshot = previous.get("snapshots", {}).get(sid, {})
        retrieved_at = (
            previous_snapshot.get("retrieved_at")
            or datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        )
        snapshots[sid] = {
            **spec,
            "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "retrieved_at": retrieved_at,
            "retrieval_timestamp_basis": previous_snapshot.get(
                "retrieval_timestamp_basis", "download file mtime on first registration"
            ),
        }
    points = normalize_sources(data_dir, catalog)
    prices = normalize_price_index(data_dir, catalog)
    normalized = data_dir / "source_points.csv"
    price_path = data_dir / "price_index.csv"
    if args.verify_only:
        if not manifest_path.exists() or not normalized.exists():
            raise FileNotFoundError("Missing normalized points/manifest; run normalization first")
        if hashlib.sha256(normalized.read_bytes()).hexdigest() != previous["normalized"]["sha256"]:
            raise ValueError("Normalized source points SHA-256 hash mismatch")
        if hashlib.sha256(catalog_path.read_bytes()).hexdigest() != previous["catalog_sha256"]:
            raise ValueError("Source catalog SHA-256 hash mismatch")
        pd.testing.assert_frame_equal(pd.read_csv(normalized), points, check_dtype=False)
        if previous["sources"] != catalog["sources"]:
            raise ValueError("Manifest source metadata differs from source catalog")
        if hashlib.sha256(price_path.read_bytes()).hexdigest() != previous["price_index"]["sha256"]:
            raise ValueError("Price index SHA-256 hash mismatch")
        pd.testing.assert_frame_equal(pd.read_csv(price_path), prices, check_dtype=False)
        print(
            f"Verified {len(snapshots)} snapshots, {len(points)} source points, "
            f"and {len(prices)} price-index rows, offline."
        )
        return
    points.to_csv(normalized, index=False)
    prices.to_csv(price_path, index=False)
    manifest = {
        "schema_version": 1,
        "cutoff_date": catalog["cutoff_date"],
        "normalized_at": datetime.now(timezone.utc).isoformat(),
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "sources": catalog["sources"],
        "snapshots": snapshots,
        "price_index": {
            "path": str(price_path.relative_to(ROOT))
            if price_path.is_relative_to(ROOT)
            else str(price_path),
            "sha256": hashlib.sha256(price_path.read_bytes()).hexdigest(),
            "base_year": 2025,
            "dollar_basis": "real_2025_USD",
            "row_count": len(prices),
            "method": "original annual real sector price / same-case 2025 price",
        },
        "normalized": {
            "path": str(normalized.relative_to(ROOT))
            if normalized.is_relative_to(ROOT)
            else str(normalized),
            "sha256": hashlib.sha256(normalized.read_bytes()).hexdigest(),
            "row_count": len(points),
            "method": "verified PDF endpoint transcription + original EIA annual workbook cells",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Normalized {len(points)} primary-source points: {normalized}")
    print(f"Normalized {len(prices)} annual real-price index rows: {price_path}")


if __name__ == "__main__":
    main()
