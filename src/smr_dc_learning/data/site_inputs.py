"""Build the analysis-ready input tables under ``data/processed``.

Outputs
* ``sites.parquet`` / ``sites.csv`` - atlas identities with region, utility, balancing authority and
  price-series metadata; capacity and demand are computed by the national inventory pipeline
* ``price_series_hourly.parquet`` - 8760-hour price contract per series and year
* ``site_price_series.csv`` - site -> series mapping with rule and proxy flag
* ``design_cost_table.csv`` - bottom-up FOAK cost, factory share and effective learning rates per archetype
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex

import pandas as pd
import yaml

from smr_dc_learning.data import atlas, eia861, lmp, price_mapping, zone_mapping
from smr_dc_learning.integrated.schema import BuildMeta
from smr_dc_learning.learning import designs

REFERENCE_LMP = Path("data/raw/lmp_reference/gridstatus_representative_da_lmp_2022_2025.parquet")
LAYER_PREFIX = {"building": "b-", "campus": "c-", "point": "p-"}


@dataclass
class InputPaths:
    root: Path
    gpkg: Path
    iso_geojson: Path
    reference_lmp_parquet: Path
    lr_wb: Path
    inl_wb: Path
    out_dir: Path

    @classmethod
    def default(cls, root: Path | str, out_dir: Path | str | None = None,
                reference_lmp_parquet: Path | str | None = None) -> "InputPaths":
        root = Path(root)
        return cls(
            root=root,
            gpkg=root / "data/raw/pnnl_datacenter_atlas/github_74ab37d5/im3_us_data_center_locations.gpkg",
            iso_geojson=root / "data/raw/iso_regions/dc_demand_by_region_iso_layer.geojson",
            reference_lmp_parquet=Path(reference_lmp_parquet) if reference_lmp_parquet else root / REFERENCE_LMP,
            lr_wb=root / "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx",
            inl_wb=root / "data/inputs/components/INL-RPT-24-77048-R1.xlsx",
            out_dir=Path(out_dir) if out_dir else root / "data/processed",
        )


def production_site_id(key: str, group_role: str, campus_key_by_group: dict[str, str], group_id: str) -> str:
    """Map a PNNL object to its atlas metadata row, using the parent campus where present."""
    layer, id_ = key.split(":", 1)
    if group_role in ("member_building", "member_point"):
        parent = campus_key_by_group.get(group_id)
        if parent is not None:
            layer, id_ = parent.split(":", 1)
    return LAYER_PREFIX[layer] + id_


def build_sites(paths: InputPaths) -> pd.DataFrame:
    gdf = atlas.build_sites(paths.gpkg, paths.iso_geojson)
    return atlas.sites_to_table(gdf)


def build_prices(paths: InputPaths) -> pd.DataFrame:
    """Local representative series plus ISO-native zonal downloads under data/raw/lmp_native.

    Native sources take priority over reference series for the same (series_id, year).
    """
    frames, sources = [], []
    if not paths.reference_lmp_parquet.is_file():
        raise FileNotFoundError(f"required reference price source: {paths.reference_lmp_parquet}")
    frames.append(lmp.build_contract_from_representative_parquet(paths.reference_lmp_parquet)); sources.append("reference")
    native_dir = paths.root / "data/raw/lmp_native"
    for f in sorted(native_dir.glob("*_da_zonal_*.parquet")):
        frames.append(lmp.contract_from_native_parquet(f)); sources.append("native")
    for z in sorted((native_dir / "ercot").glob("DAMLZHBSPP_*.zip")):
        frames.append(lmp.contract_from_ercot_dam_archive(z)); sources.append("native")
    contract = lmp.merge_contracts(frames, sources=sources, priority=["native", "reference"])
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    contract.to_parquet(paths.out_dir / "price_series_hourly.parquet", index=False)
    return contract


def build_price_mapping(sites: pd.DataFrame, contract: pd.DataFrame, geo_dir: Path | None = None,
                        price_year: int | None = None) -> pd.DataFrame:
    """Zone mapping through HIFLD / ISO polygons when the geo layers exist, else the first-wave rules."""
    years = contract.groupby("series_id")["year"].agg(set)
    available = {sid for sid, ys in years.items() if price_year is None or price_year in ys}
    if geo_dir is not None and (geo_dir / "hifld_electric_retail_service_territories.gpkg").exists():
        layers = zone_mapping.GeoLayers.load(geo_dir)
        zones = zone_mapping.assign_zones(sites, layers).rename(columns={"is_proxy": "zone_is_proxy"})
        resolved = zone_mapping.resolve_series(zones.rename(columns={"zone_is_proxy": "is_proxy"}), available)
        return zones.merge(resolved, on="site_id", how="left")
    return price_mapping.assign_price_series(sites, available)


def build_design_table(paths: InputPaths) -> pd.DataFrame:
    return designs.design_cost_table(paths.lr_wb, paths.inl_wb)


def attach_retail_prices(sites: pd.DataFrame, eia861_zip: Path) -> pd.DataFrame:
    """EIA-861 industrial average revenue per MWh of the site's HIFLD utility (state average fallback)."""
    if not eia861_zip.exists() or "utility_name" not in sites.columns:
        return sites
    table = eia861.industrial_prices(eia861_zip)
    state_prices = eia861.state_industrial_prices(table)
    vals, hows = [], []
    for r in sites.itertuples(index=False):
        p, how = eia861.price_for_utility(str(getattr(r, "utility_name", "") or ""), str(r.state_abb), table, state_prices)
        vals.append(p); hows.append(how)
    out = sites.copy()
    out["retail_industrial_usd_per_mwh"] = vals
    out["retail_match"] = hows
    return out


def build_all(paths: InputPaths) -> dict[str, pd.DataFrame]:
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    contract = build_prices(paths)
    sites = build_sites(paths)
    config_path = paths.root / "config/data_layer.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    price_year = int(cfg["price_year"])
    mapping = build_price_mapping(sites, contract, geo_dir=paths.root / "data/raw/geo", price_year=price_year)
    sites = sites.merge(mapping, on="site_id", how="left")
    sites = attach_retail_prices(sites, paths.root / "data/raw/eia861/f8612024.zip")
    sites.to_parquet(paths.out_dir / "sites.parquet", index=False)
    sites.to_csv(paths.out_dir / "sites.csv", index=False)
    mapping.to_csv(paths.out_dir / "site_price_series.csv", index=False)
    table = build_design_table(paths)
    table.to_csv(paths.out_dir / "design_cost_table.csv", index=False)
    _write_build_meta(paths, price_year, sites, contract, mapping, table)
    return {"sites": sites, "price_series_hourly": contract, "site_price_series": mapping, "design_cost_table": table}


def _write_build_meta(paths, price_year, sites, contract, mapping, designs_table):
    geo_dir = paths.root / "data/raw/geo"
    inputs = {
        "atlas": paths.gpkg, "iso_regions": paths.iso_geojson,
        "reference_lmp": paths.reference_lmp_parquet,
        "data_layer_config": paths.root / "config/data_layer.yaml",
        "learning_workbook": paths.lr_wb, "inl_workbook": paths.inl_wb,
        "eia861": paths.root / "data/raw/eia861/f8612024.zip",
    }
    for name in ("hifld_electric_retail_service_territories.gpkg", "ercot_load_zones_icf.geojson", "nyiso_zones_nypa.geojson"):
        inputs[f"geo/{name}"] = geo_dir / name
    native_dir = paths.root / "data/raw/lmp_native"
    input_globs = {
        "ipm_sidecars": str(geo_dir / "epa_ipm_v6_regions" / "*"),
        "native_prices": str(native_dir / "*_da_zonal_*.parquet"),
        "ercot_prices": str(native_dir / "ercot" / "DAMLZHBSPP_*.zip"),
    }
    outputs = {name: paths.out_dir / name for name in (
        "sites.parquet", "sites.csv", "price_series_hourly.parquet",
        "site_price_series.csv", "design_cost_table.csv",
    )}
    source_files = ["scripts/build_inputs.py", "src/smr_dc_learning/integrated/schema.py"]
    for package, modules in {
        "data": ("site_inputs", "atlas", "eia861", "lmp", "price_mapping", "zone_mapping"),
        "learning": ("designs", "aggregate", "inl_workbook", "lr_workbook", "curves"),
    }.items():
        source_files.extend(f"src/smr_dc_learning/{package}/{module}.py" for module in modules)
    BuildMeta(
        name="site_metadata_and_prices", inputs=inputs, input_globs=input_globs,
        outputs=outputs, source_files=source_files,
        row_counts={"sites": len(sites), "price_series_hourly": len(contract),
                    "site_price_series": len(mapping), "design_cost_table": len(designs_table)},
        parameters={"price_year": price_year, "native_price_priority": True},
        assumptions=["Site metadata contains no capacity or demand estimate; demand is built from national capacity evidence."],
        rebuild_command=shlex.join([".venv/bin/python", "scripts/build_inputs.py", "--root", str(paths.root),
                                    "--out-dir", str(paths.out_dir), "--reference-lmp-parquet", str(paths.reference_lmp_parquet)]),
    ).write(paths.out_dir / "build_meta_site_inputs.json", paths.root)
