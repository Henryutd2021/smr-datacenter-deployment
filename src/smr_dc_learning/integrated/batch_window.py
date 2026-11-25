"""Portable batch-contract MILP with lifetime assessment and rolling execution.

Integer orders and continuous flat firm contracts are selected together. Each
contract reserves its delivery and outage-backup volume through plant retirement;
the priced tenor is followed by the explicit tail-price assumption. This annual
procurement approximation is deliberately not an hourly dispatch model.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from smr_dc_learning.integrated import evaluator as ev
from smr_dc_learning.integrated import finance as fin
from smr_dc_learning.integrated import model_backend as mb
from smr_dc_learning.integrated import solver as sv
from smr_dc_learning.integrated import supply_paths as sp
from smr_dc_learning.integrated.module_costs import ModuleCosts

HOURS = 8760.0
SCALE = 1e6


def subset_data(data, clusters):
    """Read-only cluster view; immutable tables and run memos remain shared."""
    selected = set(clusters)
    if not selected <= set(data.clusters):
        raise ValueError("window clusters must be present in ModelData")
    view = copy(data)
    view.clusters = [c for c in data.clusters if c in selected]
    view.supply = copy(data.supply)
    view.supply.data = view
    view.supply.cohorts = {c: data.supply.cohorts[c] for c in view.clusters}
    return view


@dataclass
class Batch:
    key: tuple[str, str, int]
    spec: fin.BatchSpec
    edges: list[str]
    starts: dict[str, int]
    cap_prices: dict[str, float]
    tail_prices: dict[str, float]
    max_packs: int
    export_edge: str | None = None

    @property
    def cod(self):
        return self.key[2] + self.spec.ct

    @property
    def retire(self):
        return self.cod + self.spec.lt

    @property
    def export_start(self):
        return self.starts[self.export_edge] if self.export_edge is not None else self.cod


class BatchWindow:
    """One planning window of the central planner (also the candidate-free dispatch window of the no-SMR baseline)."""

    def __init__(self, coordinator, year, projects, factory, onsite, window_years, *, no_new_orders=False,
                 clusters=None):
        self.co = coordinator
        self.no_new_orders = no_new_orders
        self.data = coordinator.data if clusters is None else subset_data(coordinator.data, clusters)
        self.clusters = None if clusters is None else list(self.data.clusters)
        self.p = self.data.params
        self.year = year
        self.window_years = int(window_years)
        self.factory = factory
        self.onsite = onsite
        self.batches = {}
        self.prescreen_diagnostics = dict(prescreen_applied=False, n_feasible_before_prescreen=0,
            n_feasible_after_prescreen=0, n_prescreen_excluded=0, optimization_scope="all_supplied_feasible_candidates")
        self.old = list(coordinator.contracts.values())
        self.ea = self.data.edge_attr
        self.participation = bool(coordinator.participation)
        if self.participation and self.p.buyer_pooling != "individual":
            raise ValueError("Batch contracts currently require buyer_pooling='individual'; pooled procurement needs a separate allocator")
        self.standby = self.p.standby_usd_per_kw_yr * 1000.0
        if clusters is not None and not projects.empty:
            projects = projects[projects.cluster_id.isin(self.data.clusters)]
        if not no_new_orders and coordinator.smr_allowed and not projects.empty:
            self._candidates(projects, window_years)
        last = max([year + window_years - 1] + [b.retire - 1 for b in self.batches.values()]
                   + [c.retire_year - 1 for c in coordinator.records.commitments])
        if self.p.supply_paths_enabled:
            # the baseline, candidate-free dispatch and candidate MILPs see the same tail.
            last = max(last, self.p.supply_assessment_last_year(year))
        self.years = list(range(year, last + 1))
        self.objective_offset_usd = 0.0
        partition = getattr(coordinator, "partition", None)
        if partition is not None and self.clusters == partition.coupled:
            for records in coordinator._separable_runs.values():
                row = coordinator._separable_solve(records, year)
                if row["assessment_last_year"] != last:
                    raise RuntimeError("independent supply assessment horizon differs from coupled window")
                self.objective_offset_usd += row["objective_usd"]
        engine = str(self.p.cfg.get("engine", "matrix"))
        if engine == "matrix":
            self.m = mb.MatrixBackend(f"batch_{coordinator.mode}_{year}")
            self.model = None
        elif engine == "pyomo":
            self.m = mb.PyomoBackend(f"batch_{coordinator.mode}_{year}")
            self.model = self.m.model
        else:
            raise ValueError(f"model.engine must be pyomo or matrix, got {engine!r}")
        self.bridge = None
        self.allocation = None
        self._build()

    def level_price(self, cluster, years, rate, *, buyer=False, financial=False, option_id=None):
        years = list(years)
        if not years:
            return 0.0
        weights = [(1. + rate) ** -(y - years[0]) for y in years]
        tier = str(self.data.attrs[cluster]["tier"]) if buyer and not financial else None   # read only where it is used
        prices = []
        for y in years:
            option = self.data.supply.reference(cluster, y, option_id)
            value = option.price_usd_per_mwh
            if buyer:
                value += self.p.policy.clean_firm_premium_usd_per_mwh
                if not financial:
                    value += self.p.service_value(tier, option, y)
            prices.append(value)
        return sum(v * weight for v, weight in zip(prices, weights)) / sum(weights)

    def _candidates(self, projects, window_years):
        p, ea = self.p, self.ea
        feasible = projects[projects.feasible].copy()
        before = len(feasible)
        pre = p.cfg.get("evaluator_prescreen", {})
        if pre.get("enabled", True) and len(feasible):
            feasible = ev.prescreen(feasible, int(pre.get("top_edges_per_site", 3)), int(pre.get("top_sites_per_cluster", 12)),
                                    objective=p.objective, export_price_factor=float(p.cfg.get("export_price_factor", 0.8)))
        self.prescreen_diagnostics = dict(prescreen_applied=bool(pre.get("enabled", True) and before),
            n_feasible_before_prescreen=before, n_feasible_after_prescreen=len(feasible), n_prescreen_excluded=before - len(feasible),
            optimization_scope="heuristically_screened_candidates" if len(feasible) < before else "all_supplied_feasible_candidates")
        site_table = self.data.sites.set_index("site_id")
        for (s, d), rows in feasible.groupby(["site_id", "design"]):
            if s in self.co.site_design and self.co.site_design[s] != d:
                continue
            used = sum(c.packs for c in self.co.committed.get(s, []))
            left = int(json.loads(site_table.loc[s].max_modules_by_archetype).get(d, 0)) - used
            if left <= 0:
                continue
            earliest = int(rows.earliest_order_year_effective.min())
            for order in range(self.year, self.year + window_years):
                if order < earliest:
                    continue
                spec = ev.batch_spec(p, d, order, self.factory[d] + self.onsite[s][d],
                                     adder=0.0, haircut=1.0, upgrade_usd_per_kw=0.0, tail_price=0.0)
                edges = list(rows.edge_id.unique())
                starts = {e: order + max(spec.ct, math.ceil(ea[e].lead_years)) for e in edges}
                edges = [e for e in edges if starts[e] < order + spec.ct + spec.lt]
                if not edges:
                    continue
                caps = {e: self.level_price(ea[e].cluster_id,
                            range(starts[e], min(starts[e] + p.ppa_tenor_years, order + spec.ct + spec.lt)), p.buyer_discount_rate,
                            buyer=True, financial=ea[e].asset == "financial") for e in edges}
                tails = {e: self.level_price(ea[e].cluster_id,
                            range(min(starts[e] + p.ppa_tenor_years, order + spec.ct + spec.lt - 1), order + spec.ct + spec.lt),
                            spec.wacc) * p.merchant_tail_factor for e in edges}
                # This is an optimistic upper bound, not a single-edge utilization test.
                optimistic = fin.BatchSpec(**{**spec.__dict__, "tail_price_usd_per_mwh": max(tails.values())})
                if (order != self.year and self.participation and not p.cohort_conversion
                        and optimistic.npv(max(caps.values())) < -1e-6):
                    continue
                key = (s, d, order)
                export_edges = [e for e in edges if ea[e].asset == "grid_access"]
                export_edge = min(export_edges, key=lambda e: (starts[e], e)) if export_edges else None
                self.batches[key] = Batch(key, spec, edges, starts, caps, tails, left, export_edge)

    def _df(self, year, end=True):
        return (1.0 + self.p.social_rate) ** -(year - self.p.start_year + int(end))

    def _old_active(self, contract, year):
        return contract.delivery_start_year <= year < contract.retire_year

    def _old_mw(self, contract):
        return contract.volume_mwh_per_year / HOURS / self.ea[contract.edge_id].haircut

    def _build(self):
        m, p, ea = self.m, self.p, self.ea
        keys = list(self.batches)
        edge_keys = [(s, d, t, e) for (s, d, t), b in self.batches.items() for e in b.edges]
        self.edge_keys = edge_keys
        self.cluster_edges = defaultdict(list)
        self.cluster_old = defaultdict(list)
        for s, d, t, e in edge_keys:
            self.cluster_edges[ea[e].cluster_id].append(((s, d, t), e))
        for contract in self.old:
            self.cluster_old[contract.cluster_id].append(contract)
        self.N = m.var("N", keys, vtype="I")
        self.On = m.var("On", keys, vtype="B")
        self.H = m.var("H", edge_keys)
        self.B = m.var("B", edge_keys)
        self.X = m.var("X", keys)
        # Keep frozen floating-point obligations symbolic (the backend's constant_zero(), the Param FixedZero of the
        # pyomo engine): their feasibility is checked by the solver at its unchanged tolerance, not Python's exact <=.

        def add(expr):
            if isinstance(expr, (bool, np.bool_)):
                if not expr:
                    raise ValueError("Inconsistent fixed commitments in batch window")
            else:
                m.add(expr)

        def le(lhs, rhs):
            """lhs <= rhs where frozen contracts alone may reduce both sides to floats. A constant comparison that
            holds adds no row; one that fails (typically by float round-off of a frozen MWh/MW round trip) is kept
            symbolic through constant_zero() (FixedZero), so the solver judges it with its feasibility tolerance."""
            expr = lhs <= rhs
            if isinstance(expr, (bool, np.bool_)):
                if expr:
                    return
                expr = (m.constant_zero() + lhs) <= rhs
            m.add(expr)

        self.add = add
        self.le = le
        site_pairs = sorted({(s, d) for s, d, _ in keys})
        for s, d in site_pairs:
            bs = [k for k in keys if k[:2] == (s, d)]
            add(sum(self.N[k] for k in bs) <= self.batches[bs[0]].max_packs)
        for k, b in self.batches.items():
            cap = b.spec.cap_mw * b.spec.capacity_factor
            add(self.N[k] <= b.max_packs * self.On[k])
            add(self.N[k] >= self.On[k])
            h = sum(self.H[(*k, e)] for e in b.edges)
            physical = [e for e in b.edges if ea[e].asset != "financial"]
            add(h + self.X[k] <= cap * self.N[k])
            dp = p.designs[k[1]]
            add(h + self.X[k] >= float(dp.msl_frac) * b.spec.cap_mw * self.N[k])
            if not p.cfg.get("allow_export", False) or b.export_edge is None:
                self.X.fix(k, 0.0)
            # Reserve standalone-batch outage cover; never depend on an unexecuted future order.
            if p.cfg.get("adequacy_states", {}).get("pack_outage", True):
                add(sum(self.B[(*k, e)] for e in physical) + cap * (self.N[k] - self.On[k])
                    >= float(p.cfg["firmness"]["critical_share"]) * sum(self.H[(*k, e)] for e in physical))
            for e in b.edges:
                add(self.B[(*k, e)] <= self.H[(*k, e)])
                if ea[e].asset == "financial" or not p.cfg.get("adequacy_states", {}).get("pack_outage", True):
                    self.B.fix((*k, e), 0.0)
            # During staggered edge energization, only whole packs may operate above MSL.
            for y in sorted({b.starts[e] for e in b.edges}):
                active = [e for e in b.edges if b.starts[e] <= y]
                if len(active) == len(b.edges):
                    continue
                a = m.scalar(f"Active_{m.ncomponents()}", vtype="I")
                add(a <= self.N[k])
                q = sum(self.H[(*k, e)] for e in active) + (self.X[k] if b.export_start <= y else 0.0)
                add(q <= cap * a)
                add(q >= float(dp.msl_frac) * b.spec.cap_mw * a)

        self._manufacturing()
        self.module_costs = ModuleCosts(self)
        self._network()
        if p.cohort_conversion:
            self.allocation = sp.CohortAllocation(self)
        elif p.supply_paths_enabled:
            raise ValueError("supply_paths requires existing_load_turnover.case=cohort or evidence")
        self._balances()
        self._finance_and_objective()

    def _manufacturing(self):
        m, p = self.m, self.p
        for d in p.designs:
            for t in sorted({k[2] for k in self.batches}):
                ks = [k for k in self.batches if k[1] == d and k[2] == t]
                if not ks:
                    continue
                used = sum(c.packs for c in self.co.records.commitments if c.design == d and c.order_year == t)
                remaining = max(p.caps[d][t] - used, 0)
                total = sum(self.N[k] for k in ks)
                self.add(total <= remaining)
                minimum = int(p.cfg["participation"].get("manufacturer_min_batch", {}).get(d, 0)) if self.participation else 0
                if minimum > 0:
                    opened = m.scalar(f"Factory_{d}_{t}", vtype="B")
                    self.add(total <= remaining * opened)
                    self.add(total + used >= minimum * opened)
        # national manufacturing ceiling across designs (MWe of new orders per year)
        if p.national_cap_mwe:
            for t in sorted({k[2] for k in self.batches}):
                ks = [k for k in self.batches if k[2] == t]
                used = sum(c.packs * p.designs[c.design].cap_mwe for c in self.co.records.commitments if c.order_year == t)
                self.add(sum(self.N[k] * self.batches[k].spec.cap_mw for k in ks) <= max(p.national_cap_mwe[t] - used, 0.0))
        self._fuel_supply()

    def _fuel_supply(self):
        """Heavy-metal balance per fuel class and year over the assessment horizon: first cores at COD plus reloads
        of the operating fleet (committed packs and the window's candidates) within the supply path."""
        p = self.p
        if not p.fuel_supply:
            return
        for fuel_class, supply in p.fuel_supply.items():
            ks = [k for k in self.batches if p.designs[k[1]].fuel_class == fuel_class]
            committed = [c for c in self.co.records.commitments if p.designs[c.design].fuel_class == fuel_class]
            if not ks and not committed:
                continue
            for y in self.years:
                cap = supply.get(y, supply[max(supply)])
                used = sum(c.packs * p.designs[c.design].cap_mwe * (p.designs[c.design].first_core_thm_per_mwe if c.cod_year == y else 0.0)
                           + c.packs * p.designs[c.design].cap_mwe * (p.designs[c.design].reload_thm_per_mwe_yr if c.cod_year < y < c.retire_year else 0.0)
                           for c in committed)
                terms = []
                for k in ks:
                    b, d = self.batches[k], p.designs[k[1]]
                    if b.cod == y and d.first_core_thm_per_mwe > 0:
                        terms.append(b.spec.cap_mw * d.first_core_thm_per_mwe * self.N[k])
                    if b.cod < y < b.retire and d.reload_thm_per_mwe_yr > 0:        # the first core covers the COD year
                        terms.append(b.spec.cap_mw * d.reload_thm_per_mwe_yr * self.N[k])
                if terms:
                    self.add(sum(terms) <= max(cap - used, 0.0))
                elif used > cap + 1e-9:
                    raise ValueError(f"Committed fleet exceeds the {fuel_class} fuel supply in {y}: {used:.1f} > {cap:.1f} tHM")

    def _network(self):
        m, ea, p = self.m, self.ea, self.p
        relevant = {e for b in self.batches.values() for e in b.edges} | {c.edge_id for c in self.old}
        relevant |= {f["export_edge_id"] for f in self.co.records.project_finance if f.get("export_edge_id") is not None}
        self.assets = {}
        self.edge_asset = {}
        for e in sorted(relevant):
            a = ea[e]
            if a.asset == "financial":
                continue
            key = ("private_wire", e) if a.asset == "new_private_wire" else ("node", a.site_node)
            self.edge_asset[e] = key
            self.assets.setdefault(key, []).append(e)
        self.asset_attr = {}
        # A shared node is an input asset, not a property of the candidates the
        # heuristic retained this year. Preserve the existing conservative
        # max-cost/max-lead convention over its full resolved edge membership.
        node_edges = defaultdict(list)
        for e, attr in ea.items():
            if attr.asset not in ("financial", "new_private_wire"):
                node_edges[attr.site_node].append(e)
        edge_upgrade_cap = self.data.resolved_edges.set_index("edge_id").upgrade_cap_mw_max.to_dict()
        for a, edges in self.assets.items():
            members = node_edges[a[1]] if a[0] == "node" else edges
            self.asset_attr[a] = dict(existing=max(ea[e].existing_mw for e in members),
                                      cap=min(ea[e].upgrade_cap_mw for e in members),
                                      cost=max(ea[e].upgrade_cost_usd_per_kw for e in members),
                                      lead=max(math.ceil(ea[e].lead_years) for e in members))
        ukeys = []
        self.batch_assets = {}
        for k, b in self.batches.items():
            assets = sorted({self.edge_asset[e] for e in b.edges if e in self.edge_asset})
            self.batch_assets[k] = assets
            ukeys.extend([(*k, *a) for a in assets])
        self.U = m.var("U", ukeys)
        for k, assets in self.batch_assets.items():
            for a in assets:
                u = self.U[(*k, *a)]
                if not p.spatial_constraints or not p.cfg.get("allow_tx_upgrades", True):
                    self.U.fix((*k, *a), 0.0)
                owned = sum(self.H[(*k, e)] for e in self.batches[k].edges if self.edge_asset.get(e) == a)
                if self.edge_asset.get(self.batches[k].export_edge) == a:
                    owned += self.X[k]
                self.add(u <= owned)
        if not p.spatial_constraints:
            return
        for a, edges in self.assets.items():
            info = self.asset_attr[a]
            users = [k for k in self.batches if a in self.batch_assets[k]]
            # Every constraint below may reduce to frozen numbers alone (no candidate variable on the asset
            # in that year); le() keeps a failing constant symbolic so the solver, not Python's exact <=, checks it.
            self.le(sum(self.U[(*k, *a)] for k in users), max(info["cap"] - self.co._built_total(*a), 0.0))
            for y in self.years:
                flow = sum(self.H[(*k, e)] for k in users for e in self.batches[k].edges
                           if self.edge_asset.get(e) == a and self.batches[k].starts[e] <= y < self.batches[k].retire)
                flow += sum(self.X[k] for k in users if self.edge_asset.get(self.batches[k].export_edge) == a
                            and self.batches[k].export_start <= y < self.batches[k].retire)
                old = sum(self._old_mw(c) for c in self.old if self.edge_asset.get(c.edge_id) == a and self._old_active(c, y))
                old += sum(f["export_mw"] for f in self.co.records.project_finance if self.edge_asset.get(f.get("export_edge_id")) == a
                           and f.get("export_start_year", 10**9) <= y < f.get("retire_year", -1))
                extra = sum(self.U[(*k, *a)] for k in users if k[2] + info["lead"] <= y)
                room = info["existing"] + self.co._built_mw(*a, y) + extra
                self.le(flow + old, room)
                # Cross-BA haircuts/individual edge limits cannot be bypassed by node pooling.
                if a[0] == "node":
                    for e in edges:
                        q = sum(self.H[(*k, e)] for k in users if e in self.batches[k].edges and self.batches[k].starts[e] <= y < self.batches[k].retire)
                        q += sum(self.X[k] for k in users if self.batches[k].export_edge == e and self.batches[k].export_start <= y < self.batches[k].retire)
                        qo = sum(self._old_mw(c) for c in self.old if c.edge_id == e and self._old_active(c, y))
                        qo += sum(f["export_mw"] for f in self.co.records.project_finance if f.get("export_edge_id") == e
                                  and f.get("export_start_year", 10**9) <= y < f.get("retire_year", -1))
                        self.le(q + qo, ea[e].existing_mw + self.co._built_mw(*a, y) + extra)
                        # Node investment is shared, but it cannot enlarge a
                        # particular edge beyond that edge's own input ceiling.
                        self.le(q + qo, ea[e].existing_mw + float(edge_upgrade_cap[e]))

    def _balances(self):
        m, p, ea = self.m, self.p, self.ea
        cy = [(c, y) for c in self.data.clusters for y in self.years]
        drop_redundant = bool(p.cfg.get("reformulations", {}).get("drop_redundant_rows", False))
        self.Grid = None if p.supply_paths_enabled and drop_redundant else m.var("Grid", cy)
        self.Shed = m.var("Shed", cy)
        self.PeakShed = m.var("PeakShed", cy)
        if p.supply_paths_enabled:
            self.bridge = sp.BridgeWindow(self)
            if drop_redundant:
                self.Grid = self.bridge.grid
        locked_load, locked_by_cluster_year = defaultdict(float), defaultdict(list)
        if self.bridge:
            for c, cohorts in self.data.supply.cohorts.items():
                for cohort in cohorts:
                    for y in self.years:
                        if cohort.available_from_year <= y < cohort.unlock_year:
                            load = self.data.supply.cohort_load(cohort, y)
                            if load > 0:
                                locked_load[c, cohort.current_supply, y] += load
            for key in locked_load:
                locked_by_cluster_year[key[0], key[2]].append(key)
            # A single obligation may use total shedding; several must share it.
            self.LockedShed = m.var("LockedShed", [key for key in locked_load
                                                   if len(locked_by_cluster_year[key[0], key[2]]) > 1])
            for key in self.LockedShed:
                self.LockedShed.setub(key, locked_load[key])
        self.mig_pairs = []
        attrs = self.data.attrs   # cluster attributes as plain dicts (no pandas .loc per cluster pair or year)
        rule = p.migration.get("allowed_pairs", "same_iso")
        for c in self.data.clusters:
            if not any(self.data.Dflex[c, y] > 0 for y in self.years):
                continue
            for j in self.data.clusters:
                if c == j or not any(self.data.receiving_capacity(j, y) > 0 for y in self.years):
                    continue
                if rule in ("same_iso", "same_region"):
                    col = "iso" if rule == "same_iso" else "region"
                    source = str(attrs[c].get(col, "unknown"))
                    target = str(attrs[j].get(col, "unknown"))
                    if source.lower() in ("unknown", "none", "nan", "") or source != target:
                        continue
                self.mig_pairs.append((c, j))
        self.Mig = m.var("Mig", [(c, j, y) for c, j in self.mig_pairs for y in self.years])
        self.delivered, self.matched, self.backup, self.effective = {}, {}, {}, {}
        cfg = p.cfg.get("adequacy_states", {})
        peak = float(cfg.get("seasonal_peak_factor", 1.0))
        receiver_groups = defaultdict(list)
        for c in self.data.clusters:
            receiver_groups[self.data.supply.receiving_node(c)].append(c)
        explicit_node_caps = {}
        for node, clusters in receiver_groups.items():
            explicit = [attrs[c].get("receiving_node_capacity_mw", np.nan) for c in clusters]
            explicit = [float(v) for v in explicit if v is not None and not np.isnan(float(v))]
            if explicit:
                if not all(np.isfinite(v) and v >= 0 and np.isclose(v, explicit[0], rtol=0, atol=1e-6) for v in explicit):
                    raise ValueError(f"inconsistent or invalid receiving node capacity: {node}")
                explicit_node_caps[node] = explicit[0]
        receiver_caps = {}
        for c, y in cy:
            physical, matched, back = [], [], []
            for k, e in self.cluster_edges[c]:
                b = self.batches[k]
                if b.starts[e] <= y < b.retire:
                    a = ea[e]
                    (matched if a.asset == "financial" else physical).append(a.haircut * self.H[(*k, e)])
                    back.append(a.haircut * self.B[(*k, e)])
            for contract in self.cluster_old[c]:
                if self._old_active(contract, y):
                    a = ea[contract.edge_id]
                    (matched if a.asset == "financial" else physical).append(contract.volume_mwh_per_year / HOURS)
                    back.append(contract.backup_mw * a.haircut)
            delivered = sum(physical)
            migration_out = sum(self.Mig[c, j, y] for cc, j in self.mig_pairs if cc == c)
            migration_in = sum(self.Mig[j, c, y] for j, cc in self.mig_pairs if cc == c)
            demand = self.data.D[c, y] - migration_out + migration_in
            self.add(migration_out <= self.data.Dflex[c, y])
            self.add(migration_in <= self.data.receiving_capacity(c, y))
            onsite = self.bridge.onsite[c, y] if self.bridge else 0.0
            self.add(delivered + self.Grid[c, y] + onsite + self.Shed[c, y] == demand)
            # Frozen-only deliveries make these plain floats; le() handles that (see _network).
            self.le(delivered, self.data.D_new_smr[c, y] - migration_out + migration_in + self.data.convertible_existing(c, y))
            if self.allocation:
                self.allocation.limit_new(c, y, self.data.D_new_smr[c, y] - migration_out + migration_in)
            self.le(sum(matched), demand)
            option = self.data.outside_at(c, y)
            outside_cap = cfg.get("outside_capacity_mw_per_cluster")
            grid_cap = float(outside_cap) if outside_cap is not None else self.data.D[c, y] * float(cfg.get("outside_capacity_factor", 1.2))
            if option is None:
                grid_cap = 0.0
            if self.bridge:
                if not drop_redundant:
                    self.add(self.Grid[c, y] == self.bridge.grid[c, y])
                grid_cap = self.bridge.grid_capacity[c, y]
                onsite_cap = self.bridge.onsite_capacity[c, y]
                locked_keys = locked_by_cluster_year[c, y]
                for key in locked_keys:
                    unmet = self.LockedShed[key] if len(locked_keys) > 1 else self.Shed[c, y]
                    self.add(sum(self.bridge.dispatch_by_technology[key]) + unmet >= locked_load[key])
                if len(locked_keys) > 1:
                    self.add(sum(self.LockedShed[key] for key in locked_keys) <= self.Shed[c, y])
                self.add(self.Grid[c, y] + onsite + sum(back) <= grid_cap + onsite_cap)
            else:
                onsite_cap = 0.0
                self.Grid.setub((c, y), max(grid_cap, 0.0))
            limit = cfg.get("backup_cap_mw_per_cluster")
            back_cap = float(limit) if limit is not None else self.data.D[c, y] * float(cfg.get("backup_capacity_factor", 1.0))
            if option is None and not cfg.get("backup_independent_of_outside_availability", False):
                back_cap = 0.0
            self.le(sum(back), max(back_cap, 0.0))
            # A receiving-node proxy is shared by grid, backup and all incoming SMR edges.
            node_cap = attrs[c].get("receiving_node_capacity_mw", np.nan)
            if node_cap is None or not np.isfinite(float(node_cap)):
                node_cap = self.data.D[c, y] * float(cfg.get("receiving_node_capacity_factor", 2.0))
            receiver_caps[c, y] = max(float(node_cap), 0.0)
            if not (drop_redundant and len(receiver_groups[self.data.supply.receiving_node(c)]) == 1):
                self.add(delivered + self.Grid[c, y] + sum(back) <= max(float(node_cap), 0.0))
            # Peak and outage are separate representative states, not a summed worst-case event.
            self.add(delivered + grid_cap + onsite_cap + self.PeakShed[c, y] >= peak * demand)
            self.delivered[c, y], self.matched[c, y] = delivered, sum(matched)
            self.backup[c, y], self.effective[c, y] = sum(back), demand
        for node, clusters in receiver_groups.items():
            for y in self.years:
                # Explicit values describe the shared node once; demand proxies describe
                # each cluster's contribution and must be summed, not maximized.
                cap = explicit_node_caps.get(node, sum(receiver_caps[c, y] for c in clusters))
                self.add(sum(self.delivered[c, y] + self.Grid[c, y] + self.backup[c, y] for c in clusters) <= cap)
                self.add(sum(peak * self.effective[c, y] - self.PeakShed[c, y]
                             - (self.bridge.onsite_capacity[c, y] if self.bridge else 0.0) for c in clusters) <= cap)

    def _finance_terms(self, k):
        b, p = self.batches[k], self.p
        fixed = self.module_costs.scaled(k, b.spec, lambda spec: spec.pv_coefficients(0.0).fixed_usd)
        terms, tenor, support = {}, {}, {}
        for e in b.edges:
            a = self.ea[e]
            delay = b.starts[e] - b.cod
            spec = fin.BatchSpec(**{**b.spec.__dict__, "delivery_delay_years": delay,
                                   "adder_usd_per_mwh": a.adder_usd_per_mwh, "haircut": a.haircut,
                                   "tail_price_usd_per_mwh": b.tail_prices[e]})
            pv_delivery = spec.pv_delivering()
            pv_tenor = spec.pv_delivering(spec.tenor_years)
            eligible = max(min(spec.lt, spec.ptc_years) - delay, 0)
            terms[e] = HOURS * (a.haircut * (b.cap_prices[e] * pv_tenor + b.tail_prices[e] * (pv_delivery - pv_tenor))
                               - (spec.vc_usd_per_mwh + a.adder_usd_per_mwh) * pv_delivery
                               + spec.ptc_usd_per_mwh * spec.pv_delivering(eligible))
            tenor[e] = HOURS * a.haircut * spec.pv_delivering(spec.tenor_years)
            support[e] = spec.ptc_usd_per_mwh * HOURS * fin.annuity(p.social_rate, eligible) * self._df(b.starts[e], end=False)
        network = sum(self.U[(*k, *a)] * self.asset_attr[a]["cost"] * 1000.0 for a in self.batch_assets[k])
        backup = sum(self.B[(*k, e)] * self.ea[e].haircut * self.standby * fin.BatchSpec(**{**b.spec.__dict__, "delivery_delay_years": b.starts[e] - b.cod}).pv_delivering()
                     for e in b.edges)
        export_price = max(b.tail_prices.values()) * float(p.cfg.get("export_price_factor", 0.8)) / max(p.merchant_tail_factor, 1e-12)
        export_spec = fin.BatchSpec(**{**b.spec.__dict__, "delivery_delay_years": b.export_start - b.cod})
        export_eligible = max(min(b.spec.lt, b.spec.ptc_years) - export_spec.delay, 0)
        export_coef = HOURS * ((export_price - b.spec.vc_usd_per_mwh) * export_spec.pv_delivering()
                              + b.spec.ptc_usd_per_mwh * export_spec.pv_delivering(export_eligible))
        npv = fixed + sum(terms[e] * self.H[(*k, e)] for e in b.edges) - network - backup + export_coef * self.X[k]
        if self.allocation:
            npv += sum(self.allocation.revenue(k, e) - b.cap_prices[e] * tenor[e] * self.H[(*k, e)] for e in b.edges)
        fixed_pub = b.spec.cap_mw * 1000.0 * (b.spec.itc * self.module_costs.capex[k] * self._df(b.cod, end=False)
                                             + b.spec.grant_usd_per_kw * self._df(k[2], end=False) * self.N[k])
        export_pub = b.spec.ptc_usd_per_mwh * HOURS * fin.annuity(p.social_rate, export_eligible) * self._df(b.export_start, end=False)
        fiscal = fixed_pub + sum(support[e] * self.H[(*k, e)] for e in b.edges) + export_pub * self.X[k]
        return npv, fiscal, terms, tenor, network, backup, export_price

    def _finance_and_objective(self):
        m, p = self.m, self.p
        self.financial = {k: self._finance_terms(k) for k in self.batches}
        if self.participation:
            for terms in self.financial.values():
                self.add(terms[0] / SCALE >= 0)
        budget = p.policy.public_budget_usd
        if budget is None:
            budget = p.cfg["participation"].get("public_budget_usd")
        if self.participation and budget is not None:
            basis = p.cfg["participation"].get("public_budget_basis", "commitment_pv")
            if basis != "commitment_pv":
                raise ValueError("The integrated budget currently requires public_budget_basis='commitment_pv'")
            self.add(sum(v[1] for v in self.financial.values()) / SCALE <= max(float(budget) - self.co.budget_used, 0.0) / SCALE)
        annual = {y: 0.0 for y in self.years}
        for c in self.data.clusters:
            for y in self.years:
                option = self.data.outside_at(c, y)
                price = option.price_usd_per_mwh if option is not None else 0.0
                annual[y] += HOURS * ((0.0 if self.bridge else price * self.Grid[c, y])
                                     + float(p.cfg.get("unserved_energy_usd_per_mwh", 10000.0)) * self.Shed[c, y])
                if self.bridge:
                    annual[y] += self.bridge.operating[c, y]
                if p.objective == "resource_net_of_service_value":
                    annual[y] -= (self.bridge.service_value(c, y) if self.bridge else
                                  HOURS * self.data.clean_service_value(c) * self.Grid[c, y] if option is not None and option.clean_firm else 0.0)
                annual[y] += float(p.cfg.get("peak_shortfall_usd_per_mw_yr", 1e7)) * self.PeakShed[c, y]
        for c, j in self.mig_pairs:
            for y in self.years:
                annual[y] += HOURS * float(p.cfg.get("migration_penalty_usd_per_mwh", 1.0)) * self.Mig[c, j, y]
        for k, b in self.batches.items():
            cap = b.spec if p.objective == "private_cost" else b.spec.resource_view(p.social_rate)
            charge = self.module_costs.scaled(k, cap, lambda spec: spec.equivalent_annual_capital(net_of_support=p.objective == "private_cost"))
            for y in self.years:
                if b.cod <= y < b.retire:
                    annual[y] += charge + b.spec.fom_usd_per_kw_yr * b.spec.cap_mw * 1000.0 * self.N[k]
                    ptc = b.spec.ptc_usd_per_mwh if p.objective == "private_cost" and y < b.cod + b.spec.ptc_years else 0.0
                    if y >= b.export_start:
                        annual[y] += HOURS * (b.spec.vc_usd_per_mwh - self.financial[k][6] - ptc) * self.X[k]
                for e in b.edges:
                    if b.starts[e] <= y < b.retire:
                        a = self.ea[e]
                        cost = b.spec.vc_usd_per_mwh + a.adder_usd_per_mwh
                        if a.asset == "financial":
                            cost -= self.data.outside[a.cluster_id].price_usd_per_mwh * float(p.cfg.get("export_price_factor", 0.8))
                        elif p.objective == "resource_net_of_service_value":
                            cost -= a.haircut * self.data.smr_service_value(a.cluster_id, y)
                        if p.objective == "private_cost" and y < b.cod + b.spec.ptc_years:
                            cost -= b.spec.ptc_usd_per_mwh
                        annual[y] += HOURS * cost * self.H[(*k, e)] + self.standby * a.haircut * self.B[(*k, e)]
        # Sunk capital is a constant, but existing generation/PTC must remain in the objective audit.
        for c in self.co.records.commitments:
            dp = p.designs[c.design]
            spec = ev.batch_spec(p, c.design, c.order_year, c.capex_factory_usd_per_kwe + c.capex_onsite_usd_per_kwe,
                                 adder=0, haircut=1, upgrade_usd_per_kw=0, tail_price=0)
            cap = spec if p.objective == "private_cost" else spec.resource_view(p.social_rate)
            for y in self.years:
                if c.cod_year <= y < c.retire_year:
                    annual[y] += cap.equivalent_annual_capital(net_of_support=p.objective == "private_cost") + dp.fom_usd_per_kwe_yr * dp.cap_mwe * 1000.0
        for c in self.old:
            a, dp = self.ea[c.edge_id], p.designs[c.design]
            for y in self.years:
                if not self._old_active(c, y):
                    continue
                cost = dp.vc_usd_per_mwh + a.adder_usd_per_mwh
                if a.asset == "financial":
                    cost -= self.data.outside[c.cluster_id].price_usd_per_mwh * float(p.cfg.get("export_price_factor", 0.8))
                elif p.objective == "resource_net_of_service_value":
                    cost -= a.haircut * self.data.smr_service_value(c.cluster_id, y)
                cod = c.order_year + dp.construction_years
                if p.objective == "private_cost" and p.policy.ptc_eligible(c.order_year) and y < cod + p.policy.ptc_years:
                    cost -= p.policy.ptc_value(c.order_year)
                annual[y] += HOURS * cost * self._old_mw(c) + self.standby * a.haircut * c.backup_mw
        for f in self.co.records.project_finance:
            d = p.designs[f["design"]]
            cod = f["order_year"] + d.construction_years
            for y in self.years:
                if f.get("export_start_year", cod) <= y < cod + d.lifetime_years:
                    cost = d.vc_usd_per_mwh - f["export_price_usd_per_mwh"]
                    if p.objective == "private_cost" and p.policy.ptc_eligible(f["order_year"]) and y < cod + p.policy.ptc_years:
                        cost -= p.policy.ptc_value(f["order_year"])
                    annual[y] += HOURS * cost * f["export_mw"]
        self.network_annual = {y: sum(v[4] for k, v in self.financial.items() if k[2] == y)
                              + sum(u["mw"] * u["cost_usd_per_kw"] * 1000.0 for u in self.co.records.upgrades if u["year_started"] == y)
                              for y in self.years}
        for y in self.years:
            for c in self.data.clusters:
                if self.bridge:
                    self.network_annual[y] += self.bridge.cash[c, y]
                if self.allocation:
                    self.network_annual[y] += self.allocation.switch_cash[c, y]
            self.network_annual[y] += sum(r["switching_cost_usd"] for r in self.co.records.cohort_conversions if r["year"] == y)
        network_pv = sum(value * self._df(y, end=False) for y, value in self.network_annual.items())
        self.annual_objective = annual
        self.network_pv = network_pv
        self.objective_expr = (sum(self._df(y) * cost for y, cost in annual.items()) + network_pv) / SCALE
        # Preserve the full-window objective's denominator for relative MIP-gap
        # termination. The offset is already optimized by independent blocks;
        # local cost/audit expressions exclude it so ledger merging counts once.
        m.objective(self.objective_expr + self.objective_offset_usd / SCALE
                    if self.objective_offset_usd else self.objective_expr)

    def value(self, expr) -> float:
        """The value of a variable, an expression of this window or a number at the loaded solution (the backend's value)."""
        return self.m.value(expr)

    def solve(self):
        sol = sv.planner_solver_settings(self.p.cfg.get("solver"))
        if self.bridge and self.participation and self.batches:
            import pandas as pd

            # The candidate-free baseline is built with this window's engine (both read model.engine).
            baseline = BatchWindow(self.co, self.year, pd.DataFrame(), {}, {}, self.window_years,
                                   no_new_orders=True, clusters=self.clusters).solve()
            self.allocation.add_bridge_buyer_limits(baseline)
        t0 = time.time()
        min_days = sol["license_min_days_remaining"]
        if min_days is not None:
            sv.ensure_license_horizon(float(min_days))
        gap_abs_usd = sol["mip_gap_abs_usd"]
        settings = dict(mip_gap=float(sol["mip_gap"]), time_limit=float(sol["time_limit_s"]), threads=int(sol["threads"]),
                        mip_gap_abs=None if gap_abs_usd is None else float(gap_abs_usd) / SCALE,
                        name=str(sol["name"]),
                        gurobi_params=sol.get("gurobi_params") or None)
        cache_hit = False
        if self.model is None:
            # matrix engine: in-process gurobipy, which loads the solution into self.m (Gurobi only, no fallback)
            cache = self.co._window_solution_cache if self.no_new_orders else None
            key = cache.key(self.m, settings) if cache is not None else None
            result = cache.load(key, self.m) if cache is not None else None
            cache_hit = result is not None
            if cache_hit:
                self.co.same_window_cache_hits += 1
            else:
                result = sv.solve_matrix(self.m, **settings)
                if cache is not None:
                    cache.store(key, self.m, result)
            engine = "matrix"
        else:
            engine, result = "pyomo", sv.solve_pyomo(self.model, solver_io=str(sol["io"]), **settings)
        # Penalty terms are part of the objective; report their value so a relative gap on a
        # penalty-dominated objective can be read against the decision-relevant remainder.
        penalty_pv = sum(self._df(y) * (HOURS * float(self.p.cfg.get("unserved_energy_usd_per_mwh", 10000.0)) * self.value(self.Shed[c, y])
                                        + float(self.p.cfg.get("peak_shortfall_usd_per_mw_yr", 1e7)) * self.value(self.PeakShed[c, y]))
                         for c in self.data.clusters for y in self.years) if result.n_solutions else None
        self.co.records.solves.append(dict(year=self.year, mode=self.co.mode, backend=result.backend, engine=engine, status=result.status,
                                           objective_usd=(result.objective * SCALE - self.objective_offset_usd
                                                          if result.objective is not None else None),
                                           penalty_pv_usd=penalty_pv,
                                           wall_s=time.time() - t0, n_vars=self.m.nvariables(), n_constrs=self.m.nconstraints(),
                                           mip_gap=result.mip_gap, mip_gap_abs_usd=gap_abs_usd, n_pairs=len({k[:2] for k in self.batches}),
                                           n_edges=len({e for b in self.batches.values() for e in b.edges}),
                                           objective_mode=self.p.objective, assessment_last_year=self.years[-1],
                                           window_years=len(self.years), **self.prescreen_diagnostics,
                                           **({"solution_cache_hit": cache_hit} if self.p.cfg.get("same_window_cache", False) else {})))
        if result.n_solutions == 0:
            raise RuntimeError(f"Batch window {self.year} has no valid solution ({result.status})")
        return self

    def write_lp(self, path):
        """The window model as an LP file. The pyomo engine writes it with the Pyomo names as labels (regression
        harness: byte-identical files prove that a change left the generated model untouched). The matrix engine
        writes it with Gurobi's own writer (``build_gurobi().write``, generic names): a debugging aid, not
        byte-comparable with the pyomo engine's file."""
        if self.model is None:
            model = self.m.build_gurobi()
            try:
                model.write(str(path))
            finally:
                model.dispose()
            return path
        self.model.write(str(path), io_options={"symbolic_solver_labels": True})
        return path

    def commit_orders(self, execute_years):
        from smr_dc_learning.integrated.coordination import Commitment, Contract

        co, p = self.co, self.p
        deployed = defaultdict(lambda: defaultdict(int))
        for k, b in self.batches.items():
            s, d, order = k
            n = int(round(self.value(self.N[k])))
            if n <= 0 or order not in execute_years:
                continue
            bid = f"B{len(co.records.project_finance) + 1:05d}"
            terms = self.financial[k]
            at_cap = float(self.value(terms[0]))
            denom = (sum(self.value(self.allocation.revenue(k, e)) for e in b.edges) if self.allocation else
                     sum(b.cap_prices[e] * terms[3][e] * self.value(self.H[(*k, e)]) for e in b.edges))
            alpha = max(0.0, 1.0 - at_cap / denom) if denom > 0 else 0.0
            if self.participation and (at_cap < -1.0 or alpha > 1.0 + 1e-7):
                raise RuntimeError(f"Selected batch {k} fails actual-volume financing: NPV {at_cap}")
            network_cost = float(self.value(terms[4]))
            contract_objects = []
            total_h = sum(self.value(self.H[(*k, e)]) for e in b.edges)
            generation = np.where(np.arange(b.spec.lt) >= b.export_start - b.cod, self.value(self.X[k]) * HOURS, 0.0)
            for e in b.edges:
                h = max(0.0, float(self.value(self.H[(*k, e)])))
                if h <= 0. or (not self.allocation and h <= 1e-6):
                    continue
                a = self.ea[e]
                slices = self.allocation.by_edge[k, e] if self.allocation else [None]
                for key in slices:
                    qh = max(float(self.value(self.allocation.cohort_h[key])), 0.) if key is not None else h
                    if qh <= 0. or (key is None and qh <= 1e-6):
                        continue
                    row = self.allocation.rows[key] if key is not None else None
                    cohort = row["cohort"] if row else None
                    cap_price = self.allocation.contract_cap(key) if row else b.cap_prices[e]
                    price = float(self.value(self.allocation.payment[key])) / (row["tenor"] * qh) if row else cap_price
                    switching = row["switching_usd_per_generated_mw"] * qh if row else 0.
                    co._n_contracts += 1
                    cid = f"K{co._n_contracts:05d}"
                    contract = Contract(cid, s, d, a.cluster_id, e, order, b.starts[e], min(p.ppa_tenor_years, b.retire - b.starts[e]),
                                        alpha * price, b.tail_prices[e], qh * a.haircut * HOURS, n, b.retire,
                                        batch_id=bid, backup_mw=max(0.0, float(self.value(self.B[(*k, e)]))) * qh / h,
                                        network_cost_usd=network_cost * qh / total_h if total_h > 0 else 0.0,
                                        cohort_id=cohort.cohort_id if cohort else None,
                                        load_kind=("existing" if cohort else "financial" if a.asset == "financial" else "new") if row else "legacy",
                                        switching_cost_usd=switching, buyer_cap_usd_per_mwh=cap_price)
                    co.contracts[cid] = contract
                    co.records.contracts.append(contract)
                    contract_objects.append(contract)
                    if cohort:
                        mw = qh * a.haircut
                        co.records.cohort_conversions.append(dict(cohort_id=cohort.cohort_id, cluster_id=a.cluster_id,
                            contract_id=cid, batch_id=bid, order_year=order, year=b.starts[e], retire_year=b.retire,
                            mw=mw, current_supply=cohort.current_supply, switching_cost_usd=switching,
                            conversion_cost_usd=mw * 1000. * cohort.conversion_cost_usd_per_kw,
                            exit_cost_usd=mw * 1000. * cohort.exit_cost_usd_per_kw,
                            evidence_status=cohort.evidence_status, contract_case=cohort.contract_case))
                generation[np.arange(b.spec.lt) >= b.starts[e] - b.cod] += h * HOURS
            if not contract_objects and self.value(self.X[k]) <= 1e-6:
                raise RuntimeError("Order has neither a delivery contract nor merchant generation")
            module_costs = self.module_costs.executed(k, n)
            primary = contract_objects[0] if contract_objects else None
            weighted = sum(c.price_usd_per_mwh * c.volume_mwh_per_year for c in contract_objects)
            volume = sum(c.volume_mwh_per_year for c in contract_objects)
            frozen_revenue = sum(c.price_usd_per_mwh * terms[3][c.edge_id] * self._old_mw(c)
                                 for c in contract_objects)
            frozen_npv = at_cap - denom + frozen_revenue
            if self.participation and frozen_npv < -1.:
                raise RuntimeError(f"Frozen contracts for batch {k} fail cost recovery: NPV {frozen_npv}")
            for index, factory_cost, onsite_cost in module_costs:
                commit = Commitment(s, d, order, 1, b.cod, min(b.starts.values()), b.retire,
                                    factory_cost, onsite_cost, b.spec.itc, b.spec.grant_usd_per_kw, b.spec.wacc,
                                    index, p.policy.project_supported(order), p.policy.policy_dependent(order),
                                    primary.contract_id if primary else "", weighted / volume if volume > 0 else 0.0,
                                    primary.cluster_id if primary else None, volume / HOURS / n, batch_id=bid)
                co.committed.setdefault(s, []).append(commit)
                co.records.commitments.append(commit)
            executed_spec = replace(b.spec, capex_usd_per_kw=float(self.value(self.module_costs.capex[k])) / n)
            fiscal = executed_spec.public_support_schedule(generation_mwh=generation, packs=n, discount_rate=p.social_rate,
                                                   order_year=order, pv_base_year=p.start_year)
            public_pv = float(fiscal.pv_total.sum())
            co.budget_used += public_pv
            co.site_design[s] = d
            co.learning.record_orders(order, {d: n}, {d: b.spec.ct})
            co.records.project_finance.append(dict(batch_id=bid, site_id=s, design=d, order_year=order, packs=n,
                npv_usd=frozen_npv, npv_at_contract_usd=frozen_npv,
                npv_at_buyer_cap_usd=at_cap, buyer_cap_compliant=all(
                    c.buyer_cap_usd_per_mwh is None or c.price_usd_per_mwh <= c.buyer_cap_usd_per_mwh + 1e-7 for c in contract_objects),
                budget_commitment_pv_usd=public_pv, pv_base_year=p.start_year,
                itc_obligation_pv_usd=float((fiscal.itc * fiscal.discount_factor).sum()),
                ptc_obligation_pv_usd=float((fiscal.ptc * fiscal.discount_factor).sum()),
                grant_obligation_pv_usd=float((fiscal.grant * fiscal.discount_factor).sum()),
                network_cost_usd=network_cost, ppa_volume_mwh_per_year=volume,
                export_mw=float(self.value(self.X[k])), export_price_usd_per_mwh=terms[6],
                export_start_year=b.export_start, export_edge_id=b.export_edge, retire_year=b.retire,
                generation_mwh_by_operating_year=generation.tolist(),
                finance_basis="flat_contract_and_explicit_tail_forecast", reliability_basis="standalone_batch_outage"))
            for a in self.batch_assets[k]:
                u = max(0.0, float(self.value(self.U[(*k, *a)])))
                if u > 1e-6:
                    info = self.asset_attr[a]
                    co._record_upgrade(*a, order, info["lead"], u, info["cost"])
                    co.records.upgrades[-1]["batch_id"] = bid
            deployed[order][d] += n
        return deployed

    def record_dispatch(self, execute_years):
        co, p = self.co, self.p
        bridge_rows = self.bridge.record(execute_years) if self.bridge else {}
        for y in execute_years:
            if y not in self.years:
                continue
            for c in co.contracts.values():
                if not self._old_active(c, y):
                    continue
                a = self.ea[c.edge_id]
                target = co.records.contract_matched if a.asset == "financial" else co.records.flows
                target.append(dict(edge_id=c.edge_id, site_id=c.site_id, design=c.design, cluster_id=c.cluster_id, year=y,
                                   mw=c.volume_mwh_per_year / HOURS, mw_generated=self._old_mw(c),
                                   ppa_price_usd_per_mwh=c.price_in(y), contract_id=c.contract_id, batch_id=c.batch_id,
                                   cohort_id=c.cohort_id, load_kind=c.load_kind))
                if c.backup_mw > 1e-6:
                    co.records.backup.append(dict(site_id=c.site_id, cluster_id=c.cluster_id, year=y, mw=c.backup_mw,
                                                  mw_delivered=c.backup_mw * a.haircut, edge_id=c.edge_id,
                                                  contract_id=c.contract_id, batch_id=c.batch_id))
            for f in co.records.project_finance:
                d = p.designs[f["design"]]
                cod = f["order_year"] + d.construction_years
                if f["export_mw"] > 1e-6 and f.get("export_start_year", cod) <= y < cod + d.lifetime_years:
                    co.records.export.append(dict(site_id=f["site_id"], design=f["design"], year=y, mw=f["export_mw"],
                                                  price=f["export_price_usd_per_mwh"], batch_id=f["batch_id"], edge_id=f.get("export_edge_id")))
            for c in self.data.clusters:
                option = self.data.outside_at(c, y)
                if self.bridge:
                    for r in bridge_rows[c, y]:
                        co.records.outside.append(dict(cluster_id=c, year=y, mw=r["mw"], price=r["price"],
                                                      option=r["technology"], kind=r["kind"], asset_id=r["asset_id"],
                                                      clean_firm=self.bridge.option_clean[c, r["technology"], y]))
                else:
                    co.records.outside.append(dict(cluster_id=c, year=y, mw=max(0.0, float(self.value(self.Grid[c, y]))),
                                                   price=option.price_usd_per_mwh if option else 0.0,
                                                   option=option.option_id if option else "unavailable", clean_firm=bool(option and option.clean_firm)))
                if not co.smr_allowed:
                    start_cost = float(self.value(self.bridge.cash[c, y])) if self.bridge else 0.
                    end_cost = (float(self.value(self.bridge.operating[c, y] - self.bridge.terminal[c, y])) if self.bridge else
                                HOURS * float(self.value(self.Grid[c, y])) * (option.price_usd_per_mwh if option else 0.))
                    co.records.buyer_counterfactual.append(dict(cluster_id=c, year=y, decision_year=self.year, executed=True,
                        start_year_cost_usd=start_cost, end_year_cost_usd=end_cost,
                        service_value_usd=float(self.value(self.bridge.service_value(c, y))) if self.bridge else
                            (HOURS * float(self.value(self.Grid[c, y])) * self.data.clean_service_value(c) if option and option.clean_firm else 0.0),
                        reference_basis="independent_no_smr_supply_path", unserved_mw=float(self.value(self.Shed[c, y]))))
                co.records.unserved.append(dict(cluster_id=c, year=y, mw=max(0.0, float(self.value(self.Shed[c, y]))),
                    reason="connection_or_capacity_unavailable" if self.bridge else "unserved"))
                co.records.states.append(dict(cluster_id=c, year=y, seasonal_peak_backup_mw=0.0,
                                              peak_shortfall_mw=max(0.0, float(self.value(self.PeakShed[c, y]))),
                                              backup_reserved_mw=float(self.value(self.backup[c, y])),
                                              peak_factor=float(p.cfg.get("adequacy_states", {}).get("seasonal_peak_factor", 1.0))))
            for c, j in self.mig_pairs:
                value = max(0.0, float(self.value(self.Mig[c, j, y])))
                if value > 1e-6:
                    co.records.migration.append(dict(from_cluster=c, to_cluster=j, year=y, mw=value, migration_kind="workload_routing"))
        for y in self.years:
            operating = float(self.value(self.annual_objective[y]))
            network = float(self.value(self.network_annual[y]))
            co.records.window_costs.append(dict(decision_year=self.year, year=y, forecast_operating_cost_usd=operating,
                forecast_network_cost_usd=network, forecast_objective_pv_usd=self._df(y) * operating + self._df(y, end=False) * network,
                executed=y in execute_years))
        reconstructed = sum(self._df(y) * float(self.value(v)) for y, v in self.annual_objective.items()) + float(self.value(self.network_pv))
        maximum = self.m.max_violation()
        co.records.objective_audit.append(dict(year=self.year, objective_usd=float(self.value(self.objective_expr)) * SCALE,
                                                reconstructed_pv_usd=reconstructed,
                                                residual_usd=float(self.value(self.objective_expr)) * SCALE - reconstructed,
                                                maximum_constraint_violation=maximum,
                                                assessment_last_year=self.years[-1],
                                                operating_discount_convention="end_of_operating_year"))
