"""National central planner.

One planner chooses firm orders, delivery contracts, network upgrades, backup, outside supply and (with supply paths)
bridge assets for every cluster and candidate site at once, minimising the configured objective (resource cost net of
incremental service value by default) under physical, siting, manufacturing, fuel-supply and
timing constraints. Participation constraints (finance-eligible batches only, buyer cap, public budget, manufacturer
minimum batches) are a configuration switch (``model.participation.enabled``), not a separate coordination case.
The no-SMR baseline (``smr_allowed = False``) serves every cluster from its outside option / bridge assets and is the
buyer counterfactual; it is a baseline, not a coordination case.

Annual execution: each solve plans the current year plus the lookahead, then executes only current-year orders.
Current order-based factory costs use unique national module experience slots; future orders retain entry-year
quotes until their own execution solve. Site learning counts completed modules by default. Forecast orders never
enter the persistent learning state. An internal legacy ``packs`` count denotes individual reactor modules.

Delivery timing: a pack generates from its COD (order + construction) and delivers on an edge only from
order + max(construction, edge lead time); delivered energy = generated x edge deliverability; T1 private wires and
grid-node upgrades are cumulative assets with lead times; grid nodes pool the capacity of all their edges.
Contracts are frozen at order (cost-recovery PPA, tenor, volume, buyer, tail price) and never repriced.
"""
from __future__ import annotations

import multiprocessing
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated import uncertainty_inputs as ui
from smr_dc_learning.integrated.learning_state import LearningState
from smr_dc_learning.integrated.params import CENTRAL_HEADROOM, ModelParams, OutsideOption

HOURS = 8760.0


@dataclass
class Contract:
    """A frozen supply contract of one order batch."""

    contract_id: str
    site_id: str
    design: str
    cluster_id: str
    edge_id: str
    order_year: int
    delivery_start_year: int
    tenor_years: int
    price_usd_per_mwh: float              # per delivered MWh, cost-recovery at order (zero excess return)
    tail_price_usd_per_mwh: float
    volume_mwh_per_year: float            # delivered energy of the batch per year
    packs: int
    retire_year: int
    batch_id: str = ""
    backup_mw: float = 0.0                # generator-side equivalent; billed reserve = backup_mw * edge haircut
    network_cost_usd: float = 0.0
    cohort_id: str | None = None
    load_kind: str = "legacy"
    switching_cost_usd: float = 0.0
    buyer_cap_usd_per_mwh: float | None = None

    @property
    def end_year(self) -> int:
        return self.delivery_start_year + self.tenor_years

    def price_in(self, year: int) -> float:
        return self.price_usd_per_mwh if int(year) < self.end_year else self.tail_price_usd_per_mwh


@dataclass
class Commitment:
    """One executed pack with the terms it was ordered with (frozen)."""

    site_id: str
    design: str
    order_year: int
    packs: int
    cod_year: int
    delivery_start_year: int
    retire_year: int
    capex_factory_usd_per_kwe: float
    capex_onsite_usd_per_kwe: float
    itc: float
    grant_usd_per_kw: float
    wacc: float
    national_unit_index: int
    supported: bool
    policy_dependent: bool
    contract_id: str
    ppa_price_usd_per_mwh: float
    cluster_id: str | None = None
    contracted_mw: float = 0.0
    batch_id: str = ""


@dataclass
class RunRecords:
    commitments: list[Commitment] = field(default_factory=list)
    contracts: list[Contract] = field(default_factory=list)
    flows: list[dict] = field(default_factory=list)          # edge_id, site_id, cluster_id, design, year, mw (delivered), mw_generated, price
    contract_matched: list[dict] = field(default_factory=list)  # T4 financial matches: edge_id, site_id, cluster_id, design, year, mw
    outside: list[dict] = field(default_factory=list)        # cluster_id, year, mw, price, option
    backup: list[dict] = field(default_factory=list)         # site_id, year, mw
    export: list[dict] = field(default_factory=list)         # site_id, design, year, mw, price
    migration: list[dict] = field(default_factory=list)      # from_cluster, to_cluster, year, mw
    upgrades: list[dict] = field(default_factory=list)       # asset, key, year_started, year_available, mw, cost_usd_per_kw
    annual: list[dict] = field(default_factory=list)
    solves: list[dict] = field(default_factory=list)
    eligibility: list[dict] = field(default_factory=list)
    learning: list[dict] = field(default_factory=list)
    states: list[dict] = field(default_factory=list)         # cluster_id, year, seasonal_peak_backup_mw
    project_finance: list[dict] = field(default_factory=list)
    unserved: list[dict] = field(default_factory=list)
    objective_audit: list[dict] = field(default_factory=list)
    window_costs: list[dict] = field(default_factory=list)
    bridge_investments: list[dict] = field(default_factory=list)
    bridge_dispatch: list[dict] = field(default_factory=list)
    bridge_exits: list[dict] = field(default_factory=list)
    cohort_conversions: list[dict] = field(default_factory=list)
    buyer_counterfactual: list[dict] = field(default_factory=list)
    fuel: list[dict] = field(default_factory=list)             # year, fuel_class, first_core_thm, reload_thm, supply_thm


@dataclass
class EdgeAttr:
    edge_id: str
    site_id: str
    cluster_id: str
    tier: str
    asset: str
    lead_years: float
    haircut: float
    existing_mw: float
    upgrade_cap_mw: float
    upgrade_cost_usd_per_kw: float
    adder_usd_per_mwh: float
    site_node: str


@dataclass
class ModelData:
    """Static tables and derived arrays shared by every decision year.

    The runner projects the complete national demand panel before geographic
    selection. ModelData consumes that panel without rebuilding a second path.
    """

    demand: pd.DataFrame
    sites: pd.DataFrame
    edges: pd.DataFrame
    params: ModelParams
    supply_cohorts: pd.DataFrame | None = None
    outside_price_paths: pd.DataFrame | None = None
    clusters: list[str] = field(init=False)
    cluster_attr: pd.DataFrame = field(init=False)
    panel: pd.DataFrame = field(init=False)
    D: dict[tuple[str, int], float] = field(init=False)
    D_new: dict[tuple[str, int], float] = field(init=False)
    D_new_smr: dict[tuple[str, int], float] = field(init=False)
    D_exist: dict[tuple[str, int], float] = field(init=False)
    Dflex: dict[tuple[str, int], float] = field(init=False)
    outside: dict[str, OutsideOption] = field(init=False)
    edge_attr: dict[str, EdgeAttr] = field(init=False)
    resolved_edges: pd.DataFrame = field(init=False)
    attrs: dict[str, dict] = field(init=False)          # cluster attributes as plain dicts; the same object as supply.attrs

    def __post_init__(self):
        from smr_dc_learning.integrated.candidates import normalize_module_capacities

        self.sites = normalize_module_capacities(self.sites)
        p = self.params
        draw = p.draw
        self.cluster_attr = self.demand.drop_duplicates("cluster_id").set_index("cluster_id")
        self.clusters = list(self.cluster_attr.index)
        self.panel = self.demand.copy()
        grouped = "demand_group_id" in self.panel
        if grouped and float(p.migration.get("flexible_share", 0.0)) > 0 and p.migration.get("applies_to"):
            raise ValueError("grouped demand currently requires migration case M0; announced and unresolved load migration must be tracked separately")
        basis_expected = p.cfg.get("demand_basis", "expected") == "expected"
        from smr_dc_learning.integrated.demand_groups import eligibility_options
        residual_share = eligibility_options({"model": p.cfg})["regional_residual_share"]
        last = int(self.panel.year.max()); first = int(self.panel.year.min())
        # One pass over the panel instead of a MultiIndex .loc per (cluster, year). Each row carries the same pandas
        # values, so every float(...) below converts the same scalar as before; an optional column the panel lacks is
        # absent from the row and getattr returns the same default as Series.get did.
        columns = [name for name in ("demand_existing_mw", "demand_pipeline_expected_mw", "demand_pipeline_nominal_mw",
                                     "demand_unannounced_mw", "demand_flexible_expected_mw", "demand_flexible_mw",
                                     "demand_training_like_expected_mw", "demand_training_like_mw") if name in self.panel]
        rows = self.panel[["cluster_id", "year", *columns]]
        by_key = {(row.cluster_id, row.year): row for row in rows.itertuples(index=False)}
        if len(by_key) != len(rows):
            raise ValueError("demand panel has duplicate cluster_id/year rows")
        self.D, self.D_new, self.D_new_smr, self.D_exist, self.Dflex = {}, {}, {}, {}, {}
        for c in self.clusters:
            for y in p.horizon:
                # Demand input years bracket the decision period. The operating
                # lifetime tail retains the final supplied annual demand level.
                yy = min(max(y, first), last)
                row = by_key[(c, yy)]
                # Existing supply contracts constrain switching in SupplyInputs;
                # they never remove operating demand from national accounting.
                existing = float(row.demand_existing_mw)
                new = float(row.demand_pipeline_expected_mw if basis_expected else row.demand_pipeline_nominal_mw)
                announced = new
                new += float(getattr(row, "demand_unannounced_mw", 0.0))
                flex = float(row.demand_flexible_expected_mw if basis_expected else row.demand_flexible_mw)
                self.D_exist[(c, y)] = existing
                self.D_new[(c, y)] = new
                # Allocating a national residual to a known group does not turn
                # hypothetical future demand into physically evidenced SMR load;
                # only the explicit regional_residual_share scenario admits it.
                unannounced = float(getattr(row, "demand_unannounced_mw", 0.0))
                self.D_new_smr[(c, y)] = announced + residual_share * unannounced if grouped else new
                self.D[(c, y)] = existing + new
                applies = set(p.migration.get("applies_to", []))
                share = float(p.migration.get("flexible_share", 0.0))
                training_key = "demand_training_like_expected_mw" if basis_expected else "demand_training_like_mw"
                training = min(new, float(getattr(row, training_key, 0.0)))
                if "new_load" in applies:
                    migratable = min(new, flex) * share
                elif "training_like" in applies:
                    migratable = training * min(share, float(draw.get("training_flexible_share", 1.0)))
                else:
                    migratable = 0.0
                self.Dflex[(c, y)] = max(migratable, 0.0)
        # Per-run memo of the cluster-level economics below, keyed by the arguments that change the result. The values
        # depend only on constants of the run (cluster attributes, demand, supply inputs, and parameters including the
        # WTP and objective settings, the policy premium, existing_load_turnover and migration_receiving), so each key
        # is computed once with unchanged arithmetic. Parameters must not be changed after construction.
        self._service, self._clean_service, self._smr_service, self._buyer_cap = {}, {}, {}, {}
        self._convertible, self._outside_at, self._receiving = {}, {}, {}
        from smr_dc_learning.integrated.supply_paths import SupplyInputs

        self.supply = SupplyInputs(self)
        self.attrs = self.supply.attrs
        self.outside = {c: self.supply.reference(c, p.start_year) for c in self.clusters}
        ecfg = p.cfg.get("edges_build") or {}
        node_cap = float((ecfg.get("proxy_capacity") or {}).get("node_upgrade_cap_mw_max", 1500.0))
        self.resolved_edges = ui.resolve_edge_inputs(self.edges, draw, sites=self.sites,
            default_headroom_factor=CENTRAL_HEADROOM[p.cfg.get("headroom_case", "central")],
            policy_lead_time_factor=p.policy.lead_time_factor, deadline_constraints=p.deadline_constraints)
        asset = ev.edge_delivery_asset(self.resolved_edges)
        self.edge_attr = {}
        for r, a in zip(self.resolved_edges.itertuples(index=False), asset):
            existing = 0.0 if a == "new_private_wire" else float(r.existing_tx_cap_mw_proxy)
            upg = float(r.upgrade_cap_mw_max) if a == "new_private_wire" else node_cap
            if not p.cfg.get("allow_tx_upgrades", True):
                upg = 0.0
            self.edge_attr[r.edge_id] = EdgeAttr(
                edge_id=r.edge_id, site_id=r.site_id, cluster_id=r.cluster_id, tier=str(r.delivery_tier), asset=str(a),
                lead_years=float(r.interconnection_lead_years),
                haircut=1.0 if a == "financial" else float(r.deliverability_haircut), existing_mw=existing, upgrade_cap_mw=upg,
                upgrade_cost_usd_per_kw=float(r.network_upgrade_cost_usd_per_kw), adder_usd_per_mwh=float(r.delivery_adder_usd_per_mwh),
                site_node=str(getattr(r, "site_node_id", r.site_id)))

    # ---- cluster-level economics -------------------------------------------------------------------------------
    # Each public method is a memo wrapper (see __post_init__); the _uncached bodies hold the unchanged arithmetic.
    def service_value(self, c: str, delivery_year: int) -> float:
        key = (c, delivery_year)
        if key not in self._service:
            self._service[key] = self._service_value_uncached(c, delivery_year)
        return self._service[key]

    def _service_value_uncached(self, c: str, delivery_year: int) -> float:
        return self.params.service_value(str(self.attrs[c]["tier"]), self.supply.reference(c, delivery_year), int(delivery_year))

    def clean_service_value(self, c: str) -> float:
        if c not in self._clean_service:
            self._clean_service[c] = self._clean_service_value_uncached(c)
        return self._clean_service[c]

    def _clean_service_value_uncached(self, c: str) -> float:
        return self.params.clean_service_value(str(self.attrs[c]["tier"]))

    def smr_service_value(self, c: str, delivery_year: int) -> float:
        """Total physical SMR utility; finance price caps still use incremental utility."""
        key = (c, delivery_year)
        if key not in self._smr_service:
            self._smr_service[key] = self._smr_service_value_uncached(c, delivery_year)
        return self._smr_service[key]

    def _smr_service_value_uncached(self, c: str, delivery_year: int) -> float:
        outside = self.supply.reference(c, delivery_year)
        incremental = self.params.service_value(str(self.attrs[c]["tier"]), outside, int(delivery_year))
        return incremental + (self.clean_service_value(c) if outside.clean_firm else 0.0)

    def buyer_cap(self, c: str, delivery_year: int) -> float:
        key = (c, delivery_year)
        if key not in self._buyer_cap:
            self._buyer_cap[key] = self._buyer_cap_uncached(c, delivery_year)
        return self._buyer_cap[key]

    def _buyer_cap_uncached(self, c: str, delivery_year: int) -> float:
        return self.params.buyer_cap(str(self.attrs[c]["tier"]), self.supply.reference(c, delivery_year), int(delivery_year))

    def convertible_existing(self, c: str, year: int) -> float:
        key = (c, year)
        if key not in self._convertible:
            self._convertible[key] = self._convertible_existing_uncached(c, year)
        return self._convertible[key]

    def _convertible_existing_uncached(self, c: str, year: int) -> float:
        if self.params.cohort_conversion:
            return sum(self.supply.cohort_load(q, year) for q in self.supply.cohorts[c] if q.unlock_year <= year)
        return self.D_exist[(c, year)] * self.params.existing_convertible_share(year)

    def outside_at(self, c: str, year: int) -> OutsideOption | None:
        key = (c, year)
        if key not in self._outside_at:
            self._outside_at[key] = self._outside_at_uncached(c, year)
        return self._outside_at[key]

    def _outside_at_uncached(self, c: str, year: int) -> OutsideOption | None:
        options = self.supply.options(c, year)
        available = [o for o in options if o.available_from_year <= year]
        return min(available, key=lambda o: self.supply.objective_price(c, o)) if available else None

    def receiving_capacity(self, c: str, year: int) -> float:
        key = (c, year)
        if key not in self._receiving:
            self._receiving[key] = self._receiving_capacity_uncached(c, year)
        return self._receiving[key]

    def _receiving_capacity_uncached(self, c: str, year: int) -> float:
        a = self.attrs[c]
        cfg = self.params.cfg.get("migration_receiving", {})
        fibre = float(a.get("fibre_access_score", 0.0))
        if not np.isfinite(fibre) or fibre < float(cfg.get("min_fibre_access_score", 0.05)):
            return 0.0
        available = a.get("receiving_available_year", self.params.start_year)
        if year < int(available if pd.notna(available) else self.params.start_year):
            return 0.0
        explicit = a.get("receiving_spare_capacity_mw", np.nan)
        return max(float(explicit), 0.0) if pd.notna(explicit) else self.D[(c, year)] * float(cfg.get("spare_capacity_share", 0.2))

    def smr_serviceable(self, c: str, year: int) -> float:
        """Demand SMR may serve at ``(c, year)``: new load admitted by the evidence gate plus the convertible stock.

        This is the delivery cap of the planner (batch_window: ``D_new_smr`` + ``convertible_existing``); the
        envelope ``D`` also holds locked stock and, by design, residual load no SMR edge may serve."""
        return self.D_new_smr[(c, year)] + self.convertible_existing(c, year)

    def cluster_frame(self, year: int, window_years: int = 1) -> pd.DataFrame:
        """Cluster frame for the evaluator: demand at ``year`` and the window maximum, outside option attributes.

        ``demand_mw`` / ``window_demand_mw`` are the full envelope; ``smr_serviceable_mw`` /
        ``window_smr_serviceable_mw`` are the part SMR may actually serve (``smr_serviceable``)."""
        rows = []
        for c in self.clusters:
            a = self.attrs[c]
            o = self.supply.reference(c, year)
            yrs = [min(max(year + k, self.params.start_year), self.params.horizon[-1]) for k in range(max(1, window_years))]
            rows.append(dict(cluster_id=c, demand_mw=self.D[(c, yrs[0])], window_demand_mw=max(self.D[(c, y)] for y in yrs),
                             smr_serviceable_mw=self.smr_serviceable(c, yrs[0]),
                             window_smr_serviceable_mw=max(self.smr_serviceable(c, y) for y in yrs),
                             outside_price=o.price_usd_per_mwh, outside_option_id=o.option_id, outside_clean_firm=o.clean_firm,
                             outside_available_year=o.available_from_year, clean_firm_requirement=str(a["clean_firm_requirement"]), tier=str(a["tier"]),
                             state=str(a["state"]), iso=str(a["iso"]), latency_class=str(a.get("latency_class", "unknown")),
                             migration_elasticity_case=str(a.get("migration_elasticity_case", "none")), demand_flexible_mw=self.Dflex[(c, yrs[0])],
                             demand_training_like_mw=0.0))
        return pd.DataFrame(rows)


def _df(rate: float, t: int) -> float:
    return (1.0 + rate) ** (-t)


def run_counterfactual(data: ModelData, learning: LearningState, *, include_solves=False):
    """The no-SMR counterfactual trajectory in a worker process (``model.parallel_counterfactual``): only its
    ``buyer_counterfactual`` rows are needed by the planner run."""
    from smr_dc_learning.integrated import solver as sv

    sv.suppress_core_dumps()
    records = Coordinator(data, learning, smr_allowed=False).run()
    if include_solves:
        return dict(rows=records.buyer_counterfactual, solves=records.solves)
    return records.buyer_counterfactual


def _counterfactual_from_snapshot(snapshot: bytes) -> dict:
    """Worker entry point: ``run_counterfactual`` on the ``(data, learning)`` pair the parent pickled at submission."""
    return run_counterfactual(*pickle.loads(snapshot), include_solves=True)


class Coordinator:
    """Runs the national central planner (or the no-SMR baseline) over the decision years in batches."""

    def __init__(self, data: ModelData, learning: LearningState, *, smr_allowed: bool = True, log=None):
        self.data = data
        self.learning = learning
        self.smr_allowed = bool(smr_allowed)
        self.mode = "central" if self.smr_allowed else "no_smr"
        self.log = log or (lambda m: None)
        self.records = RunRecords()
        self.committed: dict[str, list[Commitment]] = {}
        self.contracts: dict[str, Contract] = {}
        self.site_design: dict[str, str] = {}
        self.built: dict[tuple[str, str], list[dict]] = {}              # (asset, key) -> upgrade records
        self.budget_used = 0.0
        p = data.params
        self.designs = p.designs
        self.participation = self.smr_allowed and p.participation_enabled
        self.years = list(range(p.start_year, p.start_year + p.decision_years))
        if p.batch_years != 1:
            raise ValueError("Only annual rolling execution is supported")
        self.batches = [[year] for year in self.years]
        self.cost_deflator = p.deflator(learning.dollar_year)
        self._n_contracts = 0
        self.counterfactual_in_worker = False      # True once run() took the counterfactual rows from a worker process
        from smr_dc_learning.integrated.window_partition import partition_subloads

        self.partition = partition_subloads(data) if p.cfg.get("separable_blocks", False) else None
        self._separable_runs = {}
        self._separable_prepared = False
        self.separable_solve_count = 0
        self.separable_cache_hits = 0
        self.counterfactual_cache_hit = False
        self._run_cache = None
        self._run_fingerprint = None
        self._window_solution_cache = None
        self.same_window_cache_hits = 0

    @property
    def _split_windows(self):
        return self.partition is not None and bool(self.partition.separable_groups)

    def _prepare_run_cache(self):
        root = self.data.params.cfg.get("run_cache_dir")
        if root and self._run_cache is None:
            from smr_dc_learning.integrated.run_cache import RunCache

            self._run_cache = RunCache(root)
            self._run_fingerprint = self._run_cache.fingerprint(self.data)

    def _separable_solve(self, records, year):
        """Return only an optimal independent solve, safe to fix as a constant."""
        solved = [row for row in records.solves if isinstance(row, dict) and row.get("year") == year]
        if len(solved) != 1:
            raise RuntimeError("independent supply requires exactly one optimal solve per decision year")
        row = solved[0]
        gap = row.get("mip_gap")
        objective = row.get("objective_usd")
        if (row.get("status") != "optimal" or "mip_gap" not in row
                or gap is not None and (not isinstance(gap, (int, float)) or gap != 0.0)
                or not isinstance(objective, (int, float)) or not np.isfinite(objective)):
            raise RuntimeError(f"independent supply in {year} is not certified optimal; "
                               f"status={row.get('status')!r}, mip_gap={gap!r}")
        return row

    def _validate_separable_records(self, records):
        """Validate the complete trajectory before reuse or a cache write."""
        for name, rows in vars(records).items():
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise RuntimeError(f"invalid independent supply ledger: {name}")
        required = {
            "bridge_investments": {"asset_id", "cluster_id", "technology", "kind", "year_started",
                                   "year_available", "retire_year", "mw", "sunk"},
            "bridge_exits": {"asset_id", "cluster_id", "technology", "kind", "year", "mw"},
            "bridge_dispatch": {"asset_id", "cluster_id", "technology", "kind", "year", "mw", "capacity_mw"},
            "outside": {"cluster_id", "year", "mw", "price", "option"},
            "unserved": {"cluster_id", "year", "mw"},
            "states": {"cluster_id", "year"},
            "migration": {"from_cluster", "to_cluster", "year", "mw"},
            "buyer_counterfactual": {"cluster_id", "year", "start_year_cost_usd", "end_year_cost_usd"},
            "window_costs": {"decision_year", "year", "forecast_operating_cost_usd",
                             "forecast_network_cost_usd", "forecast_objective_pv_usd"},
            "objective_audit": {"year", "objective_usd", "reconstructed_pv_usd", "residual_usd",
                                "maximum_constraint_violation", "assessment_last_year"},
        }
        for name, keys in required.items():
            if any(not keys <= row.keys() for row in getattr(records, name)):
                raise RuntimeError(f"invalid independent supply row schema: {name}")
        if sorted(row.get("year", -1) for row in records.solves) != self.years:
            raise RuntimeError("independent supply requires complete optimal decision-year solve coverage")
        solve_fields = {"objective_usd", "penalty_pv_usd", "wall_s", "n_vars", "n_constrs",
                        "status", "mip_gap", "year", "assessment_last_year"}
        for year in self.years:
            row = self._separable_solve(records, year)
            if not solve_fields <= row.keys():
                raise RuntimeError("invalid independent supply solve schema")
            if row["assessment_last_year"] != self.data.params.supply_assessment_last_year(year):
                raise RuntimeError("independent supply assessment horizon differs from current inputs")
        if sorted(row.get("year", -1) for row in records.objective_audit) != self.years:
            raise RuntimeError("invalid independent supply objective audit coverage")
        expected_forecast = [(year, y) for year in self.years
                             for y in range(year, self.data.params.supply_assessment_last_year(year) + 1)]
        if sorted((row["decision_year"], row["year"]) for row in records.window_costs) != expected_forecast:
            raise RuntimeError("invalid independent supply forecast-year coverage")
        if any(getattr(records, name) for name in ("commitments", "contracts", "project_finance", "upgrades",
                                                  "cohort_conversions")):
            raise RuntimeError("independent supply trajectory unexpectedly contains SMR state")

    def _cached_separable_records(self, cached):
        """Application schema validation supplements RunCache's checksum check."""
        try:
            if not isinstance(cached, list) or len(cached) != 1:
                return None
            ledgers = cached[0]["ledgers"]
            if not isinstance(ledgers, dict) or set(ledgers) != set(vars(RunRecords())):
                return None
            records = RunRecords(**ledgers)
            self._validate_separable_records(records)
            return records
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            return None

    def _certified_counterfactual(self, cached):
        """Return a complete optimal counterfactual envelope, or a cache miss."""
        try:
            if not isinstance(cached, list) or len(cached) != 1:
                return None
            payload = cached[0]
            rows, solves = payload["rows"], payload["solves"]
            if (not isinstance(rows, list) or not isinstance(solves, list)
                    or any(not isinstance(row, dict) for row in rows + solves)):
                return None
            if sorted(row["year"] for row in solves) != self.years:
                return None
            for year in self.years:
                row = self._separable_solve(RunRecords(solves=solves), year)
                if row["assessment_last_year"] != self.data.params.supply_assessment_last_year(year):
                    return None
            costs = {"start_year_cost_usd", "end_year_cost_usd", "service_value_usd", "unserved_mw"}
            required = costs | {"cluster_id", "year", "decision_year", "executed", "reference_basis"}
            if any(not required <= row.keys() for row in rows):
                return None
            if sorted((row["cluster_id"], row["year"]) for row in rows) != sorted(
                    (c, year) for c in self.data.clusters for year in self.years):
                return None
            for row in rows:
                if (row["executed"] is not True or row["decision_year"] != row["year"]
                        or any(not isinstance(row[key], (int, float)) or not np.isfinite(row[key]) for key in costs)):
                    return None
            return payload
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            return None

    def _cache_counterfactual(self, key, payload):
        if key and self._certified_counterfactual([payload]) is not None:
            self._run_cache.put(key, [payload])

    def _prepare_separable(self):
        """Solve independent trajectories once; retain records, never model objects.

        These fresh coordinators have no SMR contracts, site assets, learning
        orders or project-finance constants. Their compact records are shared
        by the reporting counterfactual and every planner/buyer-baseline window.
        """
        if not self._split_windows or self._separable_prepared:
            return
        from smr_dc_learning.integrated.batch_window import subset_data

        self._prepare_run_cache()
        for group in self.partition.separable_groups:
            key = (self._run_cache.entry_key(self._run_fingerprint, kind="separable_trajectory", scope=repr(tuple(group)))
                   if self._run_cache else None)
            cached = self._run_cache.get(key) if key else None
            records = self._cached_separable_records(cached)
            if records is not None:
                self.separable_cache_hits += 1
            else:
                child_data = subset_data(self.data, group)
                child_data.params = copy(self.data.params)
                child_data.params.cfg = {**self.data.params.cfg, "solver": {
                    **self.data.params.cfg.get("solver", {}), "threads": 1}}
                child_data.supply.p = child_data.params
                child = Coordinator(child_data, self.learning, smr_allowed=False, log=self.log)
                child.partition = None
                child._window_solution_cache = self._window_solution_cache
                records = child.run()
                self._validate_separable_records(records)
                self.separable_solve_count += len(records.solves)
                if key:
                    self._run_cache.put(key, [{"ledgers": vars(records)}])
            self._separable_runs[tuple(group)] = records
        self._separable_prepared = True
        self.log(f"independent supply: {len(self._separable_runs)} blocks, "
                 f"{self.separable_solve_count} solves shared across planner and counterfactual")

    def _merge_separable(self, year, solve_start):
        """Add this year's immutable block results to the coupled window ledger."""
        if not self._split_windows:
            return
        records = self.records
        n_blocks = len(self._separable_runs) + bool(self.partition.coupled)
        # Check every component before mutating any ledger, including when
        # there is no coupled window whose status could reveal a failure.
        solved_blocks = {group: self._separable_solve(block, year) for group, block in self._separable_runs.items()}
        for group, block in self._separable_runs.items():
            selected = set(group)
            # Reuse is valid only with exactly the independent committed bridge
            # state. A later feature that couples/mutates that state must fail
            # here instead of silently reusing a different optimization problem.
            for name, year_key in (("bridge_investments", "year_started"), ("bridge_exits", "year")):
                actual = [r for r in getattr(records, name) if r["cluster_id"] in selected]
                expected = [r for r in getattr(block, name) if r[year_key] < year]
                if actual != expected:
                    raise RuntimeError(f"independent supply state changed for {group} in {year}: {name}")
            contribution = solved_blocks[group]
            # With no coupled loads, the first block provides the single public
            # solve row. Otherwise both the inner buyer baseline and main solve
            # receive the same independent objective contribution.
            if len(records.solves) == solve_start:
                row = deepcopy(contribution)
                row["mode"] = self.mode
                records.solves.append(row)
            else:
                for row in records.solves[solve_start:]:
                    if (row["year"], row["assessment_last_year"]) != (year, contribution["assessment_last_year"]):
                        raise RuntimeError("independent supply assessment horizon differs from coupled window")
                    for key in ("objective_usd", "penalty_pv_usd", "wall_s", "n_vars", "n_constrs"):
                        row[key] += contribution[key]
                    # Every independent component is certified optimal with
                    # zero gap. Preserve the coupled status and its gap, which
                    # the solver computed with the full objective offset.
                    if row["mip_gap"] is None and contribution["mip_gap"] is not None:
                        row["mip_gap"] = 0.0
            for row in records.solves[solve_start:]:
                row["n_blocks"] = n_blocks

            ledger_years = {"bridge_investments": "year_started", "bridge_exits": "year",
                           "bridge_dispatch": "year", "outside": "year", "unserved": "year",
                           "states": "year", "migration": "year"}
            if not self.smr_allowed:
                ledger_years["buyer_counterfactual"] = "year"
            for name, year_key in ledger_years.items():
                getattr(records, name).extend(deepcopy([r for r in getattr(block, name) if r[year_key] == year]))

            costs = {r["year"]: r for r in records.window_costs if r["decision_year"] == year}
            for contribution in (r for r in block.window_costs if r["decision_year"] == year):
                target = costs.get(contribution["year"])
                if target is None:
                    records.window_costs.append(deepcopy(contribution))
                else:
                    for key in ("forecast_operating_cost_usd", "forecast_network_cost_usd", "forecast_objective_pv_usd"):
                        target[key] += contribution[key]
            contribution = next(r for r in block.objective_audit if r["year"] == year)
            target = next((r for r in records.objective_audit if r["year"] == year), None)
            if target is None:
                records.objective_audit.append(deepcopy(contribution))
            else:
                for key in ("objective_usd", "reconstructed_pv_usd", "residual_usd"):
                    target[key] += contribution[key]
                target["maximum_constraint_violation"] = max(target["maximum_constraint_violation"],
                                                             contribution["maximum_constraint_violation"])

    # ------------------------------------------------------------------------------------------------------------
    def baseline(self) -> RunRecords:
        """The no-SMR counterfactual on the same data, learning set and batch structure."""
        baseline = Coordinator(self.data, self.learning, smr_allowed=False, log=self.log)
        baseline._window_solution_cache = self._window_solution_cache
        if self._split_windows:
            self._prepare_separable()
            baseline._separable_runs = self._separable_runs
            baseline._separable_prepared = True
        return baseline.run()

    def run(self, *, checkpoint_dir=None, resume=False, checkpoint_context=None) -> RunRecords:
        if checkpoint_dir is None:
            if resume:
                raise ValueError("resume requires checkpoint_dir")
            return self._run()
        from smr_dc_learning.integrated.checkpoint import AnnualCheckpoint

        with AnnualCheckpoint(checkpoint_dir, self, resume=resume, context=checkpoint_context) as checkpoint:
            return self._run(checkpoint)

    def _run(self, checkpoint=None) -> RunRecords:
        p = self.data.params
        start_index = checkpoint.next_index if checkpoint is not None else 0
        if p.cfg.get("same_window_cache", False) and p.cfg.get("engine", "matrix") == "matrix" and self._window_solution_cache is None:
            from smr_dc_learning.integrated.window_solution_cache import WindowSolutionCache

            self._window_solution_cache = WindowSolutionCache()
        if self.smr_allowed:
            self._prepare_run_cache()
        self._prepare_separable()
        if not self.smr_allowed:
            for index, batch in enumerate(self.batches[start_index:], start_index):
                self._record_outside_only(batch)
                if checkpoint is not None:
                    checkpoint.save(self, index + 1)
            self._record_fuel()
            return self.records
        pool = future = None
        counterfactual_key = (self._run_cache.entry_key(self._run_fingerprint)
                              if self._run_cache and p.supply_paths_enabled else None)
        try:
            if p.supply_paths_enabled and not start_index:
                cached = self._certified_counterfactual(self._run_cache.get(counterfactual_key)) if counterfactual_key else None
                if cached is not None:
                    self.records.buyer_counterfactual.extend(cached["rows"])
                    self.counterfactual_cache_hit = True
                elif bool(p.cfg.get("parallel_counterfactual", False)) and not self._split_windows:
                    # The independent no-SMR trajectory runs in a worker process while the planner solves. Its inputs
                    # are pickled here, synchronously: the executor would pickle its arguments later, in a feeder
                    # thread, while the planner below already advances the learning state and fills data's memo caches.
                    snapshot = pickle.dumps((self.data, self.learning), protocol=pickle.HIGHEST_PROTOCOL)
                    pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                    future = pool.submit(_counterfactual_from_snapshot, snapshot)
                else:
                    baseline = self.baseline()
                    self.records.buyer_counterfactual.extend(baseline.buyer_counterfactual)
                    self._cache_counterfactual(counterfactual_key,
                                               dict(rows=baseline.buyer_counterfactual, solves=baseline.solves))
            for index, batch in enumerate(self.batches[start_index:], start_index):
                self._decision_batch(batch, window_years=p.lookahead_years + len(batch))
                if future is not None and future.done():
                    future.result()            # a failed counterfactual stops the run now (sequentially: before the planner)
                if checkpoint is not None:
                    if future is not None:
                        # Opt-in recovery keeps parallel execution, but the first
                        # annual save waits for the complete reporting trajectory.
                        # No Future, worker or incomplete counterfactual is persisted.
                        payload = future.result()
                        self.records.buyer_counterfactual[:0] = payload["rows"]
                        self.counterfactual_in_worker = True
                        self._cache_counterfactual(counterfactual_key, payload)
                        future = None
                    checkpoint.save(self, index + 1)
            if future is not None:
                # The sequential path extends before the planner loop: the same rows at the same list position.
                payload = future.result()
                self.records.buyer_counterfactual[:0] = payload["rows"]
                self.counterfactual_in_worker = True
                self._cache_counterfactual(counterfactual_key, payload)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        self._record_fuel()
        return self.records

    def _record_outside_only(self, batch: list[int]) -> None:
        from smr_dc_learning.integrated.batch_window import BatchWindow

        p = self.data.params
        window_years = max(len(batch), p.lookahead_years + len(batch) if p.supply_paths_enabled else len(batch))
        solve_start = len(self.records.solves)
        clusters = self.partition.coupled if self._split_windows else None
        if clusters is None or clusters:
            window = BatchWindow(self, batch[0], pd.DataFrame(), {}, {}, window_years,
                                 no_new_orders=True, clusters=clusters).solve()
            window.record_dispatch(batch)
        self._merge_separable(batch[0], solve_start)

    def _record_peak_state(self, c: str, year: int) -> None:
        f = float(self.data.params.cfg.get("adequacy_states", {}).get("seasonal_peak_factor", 1.0))
        if f > 1.0:
            self.records.states.append(dict(cluster_id=c, year=year, seasonal_peak_backup_mw=(f - 1.0) * self.data.D[(c, year)]))

    # ------------------------------------------------------------------------------------------------------------
    def _site_onsite_index(self, s: str, year: int) -> int:
        """Sequential onsite index of the next pack at a site: completed packs (COD milestone) or ordered.

        Completed means ``cod_year <= year``, the same cutoff as the national COD clock (``LearningState.advance_to``).
        """
        milestone = self.data.params.cfg.get("onsite_learning_milestone", "cod")
        cs = self.committed.get(s, [])
        if milestone == "order":
            return sum(c.packs for c in cs) + 1
        return sum(c.packs for c in cs if c.cod_year <= year) + 1

    def _costs(self, year: int) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        """Factory and per-site onsite costs of the next pack in cost-basis dollars per kWe."""
        f = self.cost_deflator
        fac = {d: self.learning.factory_cost(d) * f for d in self.designs}
        onsite = {s: {d: self.learning.onsite_cost(d, self._site_onsite_index(s, year)) * f for d in self.designs} for s in self.data.sites.site_id}
        return fac, onsite

    def _projects(self, year: int, fac, onsite, *, window_years: int, demand_basis: str) -> pd.DataFrame:
        p = self.data.params
        sites = self.data.sites.copy()
        locked = sites.site_id.map(self.site_design)
        cy = self.data.cluster_frame(year, window_years)
        edges = self.data.resolved_edges
        if p.spatial_constraints:
            edges = edges[edges.delivery_tier.isin(p.allowed_tiers)]
        frames = []
        for d in self.designs:
            sub_sites = sites[locked.isna() | (locked == d)]
            if sub_sites.empty:
                continue
            oc = {d: {s: onsite[s][d] for s in sub_sites.site_id}}
            pr = ev.evaluate_projects(sub_sites, edges[edges.site_id.isin(sub_sites.site_id)], cy, p, {d: fac[d]}, oc, year, design_keys=[d],
                                      demand_basis=demand_basis)
            frames.append(pr)
        proj = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        window_end = min(year + window_years - 1, p.horizon[-1])
        if window_end > year and len(proj):
            later = proj.reason_codes.str.contains("site_not_available") & (proj.earliest_order_year_effective <= window_end)
            proj.loc[later, "reason_codes"] = proj.loc[later, "reason_codes"].map(
                lambda value: ";".join(r for r in value.split(";") if r not in ("site_not_available", "design_not_commercial")))
            clean = proj.loc[later, "reason_codes"].map(
                lambda value: all(r in ("", "price_above_cap", "npv_negative_at_cap") for r in value.split(";"))).astype(bool)
            proj.loc[later, "feasible"] = clean
            proj.loc[later, "price_eligible"] = clean & (proj.loc[later, "buyer_margin_usd_per_mwh"] >= 0)
            proj.loc[later, "finance_eligible"] = clean & (proj.loc[later, "npv_at_cap_usd_per_pack"] >= 0)
        return proj

    def _decision_batch(self, batch: list[int], *, window_years: int) -> None:
        """Plan a multi-year window, execute one year, and retain per-module capital and experience."""
        from smr_dc_learning.integrated.batch_window import BatchWindow

        p = self.data.params
        year = batch[0]
        t0 = time.time()
        self.learning.advance_to(year)
        fac, onsite = self._costs(year)
        for d in self.designs:
            self.records.learning.append(dict(year=year, design=d, units=self.learning.units(d), clock=self.learning.clock,
                                              capex_factory_usd_per_kwe=fac[d], dollar_year=p.cost_basis_year,
                                              batch_start=year, batch_end=batch[-1]))
        proj = self._projects(year, fac, onsite, window_years=window_years, demand_basis="window")
        if not proj.empty:
            for c, g in proj.groupby("cluster_id"):
                self.records.eligibility.append(dict(cluster_id=c, year=year, n_feasible=int(g.feasible.sum()), n_price_eligible=int(g.price_eligible.sum()),
                                                     n_finance_eligible=int(g.finance_eligible.sum())))
        solve_start = len(self.records.solves)
        clusters = self.partition.coupled if self._split_windows else None
        orders = {}
        if clusters is None or clusters:
            window = BatchWindow(self, year, proj, fac, onsite, window_years, clusters=clusters).solve()
            orders = window.commit_orders(set(batch))
            window.record_dispatch(batch)
        self._merge_separable(year, solve_start)
        for y in batch:
            deployed = {d: orders.get(y, {}).get(d, 0) for d in self.designs}
            self._finish_year(y, deployed, fac)
        self.log(f"batch {batch[0]}-{batch[-1]}: solved in {time.time() - t0:.1f}s; units {dict(self.learning.ordered)}")

    # ------------------------------------------------------------------------------------------------------------
    # contracts, commitments, upgrades
    # ------------------------------------------------------------------------------------------------------------
    def _built_mw(self, asset: str, key: str, year: int) -> float:
        return sum(u["mw"] for u in self.built.get((asset, key), []) if u["year_available"] <= year)

    def _built_total(self, asset: str, key: str) -> float:
        return sum(u["mw"] for u in self.built.get((asset, key), []))

    def _record_upgrade(self, asset: str, key: str, year: int, lead: float, mw: float, cost_kw: float) -> None:
        rec = dict(asset=asset, key=key, year_started=year, year_available=year + int(np.ceil(lead)), mw=float(mw), cost_usd_per_kw=float(cost_kw))
        self.built.setdefault((asset, key), []).append(rec)
        self.records.upgrades.append(rec)

    def _finish_year(self, year: int, deployed: dict, fac: dict) -> None:
        p = self.data.params
        national_cap = p.national_cap_mwe.get(year) if p.national_cap_mwe else None
        ordered_mwe = sum(deployed[d] * p.designs[d].cap_mwe for d in self.designs)
        # Integer modules can saturate a MW limit with a positive fractional-module slack.
        smallest_module = min(p.designs[d].cap_mwe for d in self.designs)
        national_bound = bool(national_cap is not None and ordered_mwe > 0
                              and float(national_cap) - ordered_mwe < smallest_module - 1e-6)
        for d in self.designs:
            self.records.annual.append(dict(year=year, design=d, cap_packs=p.caps[d][year], requested_packs=deployed[d],
                                            deployed_packs=deployed[d], cumulative_packs=self.learning.ordered[d], capex_factory_usd_per_kwe=fac[d],
                                            ordered_mwe=deployed[d] * p.designs[d].cap_mwe, national_cap_mwe=national_cap,
                                            national_ordered_mwe=ordered_mwe,
                                            manufacturing_cap_bound=bool(deployed[d] > 0 and deployed[d] >= p.caps[d][year]),
                                            national_cap_bound=national_bound))

    def _record_fuel(self) -> None:
        """Fuel-cycle heavy-metal demand of the executed fleet against the supply path, every horizon year."""
        p = self.data.params
        if not p.fuel_supply:
            return
        for fuel_class, supply in p.fuel_supply.items():
            for y in p.horizon:
                first = sum(c.packs * p.designs[c.design].cap_mwe * p.designs[c.design].first_core_thm_per_mwe
                            for c in self.records.commitments if p.designs[c.design].fuel_class == fuel_class and c.cod_year == y)
                reload = sum(c.packs * p.designs[c.design].cap_mwe * p.designs[c.design].reload_thm_per_mwe_yr
                             for c in self.records.commitments if p.designs[c.design].fuel_class == fuel_class and c.cod_year < y < c.retire_year)
                self.records.fuel.append(dict(year=int(y), fuel_class=fuel_class, first_core_thm=float(first), reload_thm=float(reload),
                                              demand_thm=float(first + reload), supply_thm=float(supply.get(y, np.nan))))
