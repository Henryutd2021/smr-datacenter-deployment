"""Schemas of the integrated derived tables and result ledgers, with validation helpers.

A schema lists the required columns, the key columns that must be unique, and the columns that hold *proxy* or
*modelled* quantities. Proxy columns are documented in ``PROXY_FIELDS`` and written into every ``build_meta.json``
so that no output can be read as observed hosting capacity, spare transformer capacity or licensing approval.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


class SchemaError(ValueError):
    """Raised when a table does not satisfy its schema."""


@dataclass(frozen=True)
class TableSchema:
    name: str
    required: tuple[str, ...]
    key: tuple[str, ...] = ()
    non_null: tuple[str, ...] = ()
    proxy_fields: tuple[str, ...] = ()
    description: str = ""

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.required if c not in df.columns]
        if missing:
            raise SchemaError(f"{self.name}: missing required columns {missing}")
        if self.key:
            dup = df.duplicated(list(self.key)).sum()
            if dup:
                raise SchemaError(f"{self.name}: {dup} duplicated rows on key {list(self.key)}")
        for c in self.non_null:
            if c in df.columns and df[c].isna().any():
                raise SchemaError(f"{self.name}: column {c!r} has {int(df[c].isna().sum())} null values")
        return df


#: Proxy / modelled fields and what they are NOT.
PROXY_FIELDS: dict[str, str] = {
    "existing_tx_cap_mw_proxy": "modelled from substation voltage class, line count, plant MW and BA/utility identity times a headroom factor; NOT observed hosting capacity",
    "upgrade_cap_mw_max": "assumed maximum network upgrade per delivery tier; NOT a utility study result",
    "edge_capacity_mw": "existing proxy plus assumed upgrade room; a modelled limit, NOT deliverability",
    "grid_access_score": "geometry and voltage-class proximity score; NOT interconnection availability",
    "fibre_access_score": "PeeringDB facility proximity / density score; NOT a fibre route",
    "interconnection_lead_years": "regional prior from the LBNL generation-side queue; NOT a load interconnection study",
    "network_upgrade_cost_usd_per_kw": "tier assumption scaled by priors; NOT a utility cost estimate",
    "clean_firm_willingness_score": "operator-class proxy; NOT a contract",
    "max_modules_by_archetype": "footprint feasibility of screened land; capacity_count_basis=ipwr77_modules_v2 counts individual IPWR77 modules and retains historical units for inactive archetypes; NOT licensing approval",
    "siting_scenario_availability": "screening inventory availability; NOT a licensing determination",
    "demand_expected_mw": "macro-consistent stock + announced projects + unresolved future load (whole-project events in sampled runs); NOT realised SMR demand",
    "demand_nominal_mw": "stock + full announced load envelope + the expected-path residual; NOT macro-consistent consumption",
    "demand_unannounced_mw": "national consumption residual including unannounced projects AND unresolved inventory gaps; location is an allocation scenario, NOT an observed facility",
    "macro_odds_factor": "joint macro/project scenario reconciliation, NOT an empirically fitted completion probability",
    "stock_calibration_factor": "normalization to the interpolated vintage macro scenario; NOT a measured facility utilization factor",
    "member_radius_km": "maximum member-center distance; adds a conservative bound to delivery distance, NOT a physical network route",
}

ANCHOR_DEMAND = TableSchema(
    name="anchor_demand",
    required=("cluster_id", "year", "demand_nominal_mw", "demand_expected_mw", "demand_fixed_mw", "demand_flexible_mw",
              "demand_training_like_mw", "status_mix", "first_service_year", "median_service_year", "last_full_load_year",
              "operator_class", "hyperscale_share", "clean_firm_willingness_score", "clean_firm_requirement", "latency_class",
              "migration_elasticity_case", "evidence_tier", "uncertainty_distribution_id", "state", "iso", "balancing_authority",
              "utility", "lat", "lon", "outside_price_usd_per_mwh", "retail_price_usd_per_mwh", "tier", "fibre_access_score",
              "existing_load_base_mw", "demand_flexible_expected_mw", "grid_node_id"),
    key=("cluster_id", "year"),
    non_null=("cluster_id", "year", "demand_nominal_mw", "demand_expected_mw", "demand_fixed_mw", "demand_flexible_mw"),
    proxy_fields=("clean_firm_willingness_score", "demand_expected_mw", "demand_nominal_mw", "fibre_access_score"),
    description="Cluster x year demand envelope; realised anchor demand is a model output.",
)

CANDIDATE_SITES = TableSchema(
    name="smr_candidate_sites",
    required=("site_id", "site_type", "name", "lat", "lon", "x_albers", "y_albers", "state", "county_fips", "iso",
              "balancing_authority", "utility", "siting_scenario_availability", "patch_area_ha", "compact_core_ha_by_archetype",
              "max_modules_by_archetype", "capacity_count_basis", "dist_tx_ge230kv_m", "dist_substation_ge230kv_m", "dist_ix_facility_m",
              "dist_water_source_m", "dist_datacenter_m", "state_gate", "earliest_licensing_start_year", "earliest_order_year",
              "available_from_year", "evidence_level", "plant_mw_intertie", "nearest_cluster_id", "nearest_cluster_km",
              "substation_max_kv", "substation_lines", "substation_km", "grid_node_id", "site_class", "area_basis"),
    key=("site_id",),
    non_null=("site_id", "site_type", "lat", "lon", "state", "earliest_order_year"),
    proxy_fields=("max_modules_by_archetype", "siting_scenario_availability"),
    description="SMR candidate sites / energy parks: screened, not licensed.",
)

DELIVERY_EDGES = TableSchema(
    name="delivery_edges",
    required=("edge_id", "site_id", "cluster_id", "delivery_tier", "mode", "same_utility", "same_balancing_authority", "same_iso",
              "same_state", "distance_km", "dist_tx_ge230kv_m", "dist_substation_ge230kv_m", "grid_access_score", "fibre_access_score",
              "existing_tx_cap_mw_proxy", "upgrade_cap_mw_max", "delivery_adder_usd_per_mwh", "interconnection_lead_years",
              "network_upgrade_cost_usd_per_kw", "edge_capacity_mw", "deliverability_haircut", "evidence_level", "eligible_main_case",
              "delivery_asset", "site_node_id", "cluster_node_id"),
    key=("site_id", "cluster_id"),
    non_null=("edge_id", "site_id", "cluster_id", "delivery_tier", "distance_km", "existing_tx_cap_mw_proxy", "edge_capacity_mw"),
    proxy_fields=("existing_tx_cap_mw_proxy", "upgrade_cap_mw_max", "edge_capacity_mw", "grid_access_score", "fibre_access_score",
                  "interconnection_lead_years", "network_upgrade_cost_usd_per_kw"),
    description="Delivery edges site -> cluster with tiers T1-T4; capacity fields are proxies.",
)

UNCERTAINTY_PRIORS = TableSchema(
    name="uncertainty_priors",
    required=("parameter_id", "object_type", "distribution", "p05", "p50", "p95", "correlation_group", "apply",
              "scenario_overrides", "source", "notes", "bounds_low", "bounds_high"),
    key=("parameter_id",),
    non_null=("parameter_id", "object_type", "distribution", "p50"),
    description="Continuous uncertainty priors sampled by the Monte Carlo runner.",
)

DATA_GAP_REGISTER = TableSchema(
    name="data_gap_register",
    required=("gap_id", "item", "status", "importance", "treatment", "prior_ids"),
    key=("gap_id",),
    description="Missing or proxy data and how each gap enters the model.",
)

RESULT_LEDGERS: dict[str, TableSchema] = {
    "anchor_demand_by_cluster_year": TableSchema(
        "anchor_demand_by_cluster_year",
        required=("run_id", "cluster_id", "year", "demand_envelope_mw", "demand_existing_mw", "demand_new_mw", "demand_realized_smr_mw",
                  "new_load_anchored_mw", "existing_load_replaced_mw", "contract_matched_mw", "demand_outside_mw", "outside_option",
                  "demand_migrated_out_mw", "demand_migrated_in_mw", "backup_mw"),
        key=("run_id", "cluster_id", "year")),
    "deployment_by_site_design_year": TableSchema(
        "deployment_by_site_design_year",
        required=("run_id", "site_id", "design", "order_year", "cod_year", "delivery_start_year", "packs", "mwe", "capex_factory_usd_per_kwe",
                  "capex_onsite_usd_per_kwe", "itc", "grant_usd_per_kw", "national_unit_index", "unsupported", "no_project_level_support",
                  "no_policy_dependence", "contract_id", "ppa_price_usd_per_mwh"),
        key=("run_id", "site_id", "design", "order_year")),
    "contracts": TableSchema(
        "contracts",
        required=("run_id", "contract_id", "site_id", "design", "cluster_id", "edge_id", "order_year", "delivery_start_year", "tenor_years",
                  "price_usd_per_mwh", "tail_price_usd_per_mwh", "volume_mwh_per_year", "packs"),
        key=("run_id", "contract_id")),
    "policy_ledger": TableSchema(
        "policy_ledger",
        required=("run_id", "year", "itc_value_usd", "ptc_value_usd", "grant_value_usd", "public_support_usd", "loan_guarantee_borrower_saving_usd",
                  "loan_guarantee_exposure_usd", "clean_firm_premium_usd", "orders_mwe", "orders_no_project_level_support_mwe",
                  "orders_no_policy_dependence_mwe", "unsupported_orders_mwe", "ptc_committed_beyond_horizon_pv_usd", "itc_committed_beyond_horizon_pv_usd",
                  "itc_obligation_pv_usd", "ptc_obligation_pv_usd"),
        key=("run_id", "year")),
    "buyer_bill_ledger": TableSchema(
        "buyer_bill_ledger",
        required=("run_id", "cluster_id", "year", "smr_mwh", "smr_ppa_cost_usd", "outside_mwh", "outside_cost_usd", "backup_cost_usd",
                  "clean_firm_premium_usd", "service_value_usd", "bill_usd", "counterfactual_bill_usd", "bill_delta_usd"),
        key=("run_id", "cluster_id", "year")),
    "manufacturer_orderbook": TableSchema(
        "manufacturer_orderbook",
        required=("run_id", "year", "design", "cap_packs", "ordered_packs", "cumulative_packs", "factory_utilization",
                  "capex_factory_usd_per_kwe", "factory_revenue_usd"),
        key=("run_id", "year", "design")),
    "grid_delivery_constraints": TableSchema(
        "grid_delivery_constraints",
        required=("run_id", "edge_id", "site_id", "cluster_id", "delivery_tier", "delivery_asset", "grid_node_id", "year", "flow_mw",
                  "delivered_mw", "cap_existing_mw", "cap_upgrade_mw", "upgrade_built", "binding"),
        key=("run_id", "edge_id", "year")),
    "unserved_or_latent_demand": TableSchema(
        "unserved_or_latent_demand",
        required=("run_id", "cluster_id", "year", "demand_envelope_mw", "latent_mw", "reason"),
        key=("run_id", "cluster_id", "year")),
    "coalition_ledger": TableSchema(
        "coalition_ledger",
        required=("run_id", "year", "outside_cost_usd", "smr_variable_and_delivery_usd", "smr_fom_usd", "smr_capital_private_usd",
                  "smr_capital_resource_usd", "backup_cost_usd", "network_upgrade_usd", "export_net_revenue_usd", "migration_cost_usd",
                  "ptc_received_usd", "service_value_usd", "private_cost_usd", "resource_cost_usd", "resource_cost_net_of_service_value_usd"),
        key=("run_id", "year")),
}


def sha256_of(path: Path | str) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance_path(path: Path | str, root: Path) -> str:
    """Portable project paths; genuinely external dependencies stay explicit."""
    path = (root / path).resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


@dataclass
class BuildMeta:
    """Stage-scoped, verifiable provenance for materialized scientific inputs.

    ``inputs`` includes absent optional files, so their later appearance also
    invalidates the cache. Runtime-only inputs/sources are audit records: those
    calculations are redone by the runner and do not invalidate inventory.
    """

    name: str
    inputs: dict[str, str] = field(default_factory=dict)      # label -> path
    row_counts: dict[str, int] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    source_files: list[str] = field(default_factory=list)
    runtime_source_files: list[str] = field(default_factory=list)
    runtime_inputs: dict[str, str] = field(default_factory=dict)
    input_globs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, str] = field(default_factory=dict)
    config_contract: dict = field(default_factory=dict)
    rebuild_command: str = "scripts/build_integrated_inputs.py"
    started: float = field(default_factory=time.time)

    def to_dict(self, root: Path) -> dict:
        root = Path(root).resolve()

        def files(paths):
            return {key: dict(path=_provenance_path(value, root), sha256=sha256_of(root / value))
                    for key, value in paths.items()}

        return dict(
            provenance_version=2,
            name=self.name,
            project_root=str(root),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            build_seconds=round(time.time() - self.started, 1),
            inputs=files(self.inputs),
            input_globs={label: dict(pattern=_provenance_path(pattern, root), files={_provenance_path(path, root): sha256_of(path)
                         for path in sorted((root / pattern).parent.glob((root / pattern).name)) if path.is_file()})
                         for label, pattern in self.input_globs.items()},
            outputs=files(self.outputs),
            dependencies=files(self.dependencies),
            source_sha256={_provenance_path(path, root): sha256_of(root / path) for path in self.source_files},
            runtime_source_sha256={_provenance_path(path, root): sha256_of(root / path) for path in self.runtime_source_files},
            runtime_inputs=files(self.runtime_inputs),
            config_contract=self.config_contract,
            rebuild_command=self.rebuild_command,
            row_counts=self.row_counts,
            assumptions=self.assumptions,
            parameters=self.parameters,
            proxy_fields=PROXY_FIELDS,
        )

    def write(self, path: Path, root: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(root), fh, indent=2, default=str)


def validate_build_meta(path: Path | str, root: Path | str, *, config_contract: dict | None = None,
                        rebuild_command: str | None = None, _checked: set | None = None, _hashes: dict | None = None) -> dict:
    """Validate a stage and its upstream stages before loading large tables.

    Hash files in chunks, and only once within a dependency-graph validation.
    A missing optional input may remain missing; a missing output/source never
    counts as a valid build. Old metadata is deliberately not grandfathered in.
    """
    path, root = Path(path).resolve(), Path(root).resolve()
    checked = set() if _checked is None else _checked
    hashes = {} if _hashes is None else _hashes
    command = rebuild_command or "scripts/build_integrated_inputs.py"

    def reject(reason):
        raise ValueError(f"stale or missing input provenance {path}: {reason}; rebuild with {command}")

    if not path.is_file():
        reject("metadata file missing")
    try:
        meta = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        reject(f"unreadable metadata ({exc})")
    command = meta.get("rebuild_command", command)
    if meta.get("provenance_version") != 2 or not meta.get("outputs") or not meta.get("source_sha256"):
        reject("metadata predates the verifiable stage contract")
    # JSON roundtrip normalizes integer mapping keys and tuples exactly as the
    # metadata writer does, without depending on dictionary insertion order.
    if config_contract is not None and json.loads(json.dumps(config_contract, default=str)) != meta.get("config_contract"):
        reject("config_contract changed (materialized input assumptions)")
    if path in checked:
        return meta

    def actual(file):
        file = Path(file).resolve()
        if file not in hashes:
            hashes[file] = sha256_of(file)
        return hashes[file]

    # project_root records where the build happened; it must never redirect
    # validation away from the checkout and package that the caller will use.
    for file, expected in meta["source_sha256"].items():
        if expected is None or actual(root / file) != expected:
            reject(f"source changed or missing: {file}")
    for label, group in meta.get("input_globs", {}).items():
        pattern = root / group["pattern"]
        files = {_provenance_path(file, root): actual(file) for file in sorted(pattern.parent.glob(pattern.name)) if file.is_file()}
        if files != group["files"]:
            reject(f"input file set changed: {label} ({pattern})")
    for kind in ("inputs", "outputs", "dependencies"):
        for label, record in meta.get(kind, {}).items():
            file = root / record["path"]
            expected = record["sha256"]
            if kind == "outputs" and file.resolve().parent != path.parent:
                reject(f"outputs.{label} belongs to another artifact directory: {file}")
            if (kind != "inputs" and expected is None) or actual(file) != expected:
                reject(f"{kind}.{label} changed or missing: {file}")
    # Mark after local checks, so shared upstream stages are only hashed once.
    checked.add(path)
    for record in meta.get("dependencies", {}).values():
        dependency = (root / record["path"]).resolve()
        if dependency == path:
            reject("self-referential stage dependency")
        validate_build_meta(dependency, root, _checked=checked, _hashes=hashes)
    return meta
