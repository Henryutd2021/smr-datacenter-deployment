"""Conservative, run-invariant certificates for independent supply windows.

This proves a Cartesian product of feasible sets and an additive objective;
it does not choose among multiple optimal bridge-build schedules. Level-B
decision-ledger equivalence must still be checked when enabling split solves.
All SMR-connected components stay in one window because sites, learning,
manufacturing and participation constraints can couple otherwise distant loads.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import pandas as pd

from .supply_paths import SupplyInputs

if TYPE_CHECKING:
    from .coordination import ModelData


@dataclass(frozen=True)
class Partition:
    coupled: list[str]
    separable_groups: list[list[str]]
    budget_redundant: bool
    reason: str


def _within_roundoff(total: float, limit: float) -> bool:
    # Allocated national budgets can differ by summation/representation error.
    # Use only floating-point roundoff, not a fixed MW feasibility relaxation.
    return total <= limit + 32 * math.ulp(max(total, limit))


def _budget_failure(data, years) -> str | None:
    inp = data.supply
    national = inp.cfg.get("national_new_capacity_mw_by_kind") or {}
    national_active = inp.cfg.get("national_active_new_capacity_mw_by_kind") or {}
    local_active = inp.cfg.get("active_new_capacity_mw_by_cluster_by_kind") or {}
    kinds = sorted({tech["kind"] for tech in inp.technologies.values()})
    for kind in kinds:
        cumulative = {c: 0.0 for c in data.clusters}
        for year in years:
            # Use the actual local constraint, including technology fallback
            # limits, rather than assuming allocation tables are exhaustive.
            local = {c: inp.new_kind_limit(c, kind, year) for c in data.clusters}
            if any(not math.isfinite(value) or value < 0 for value in local.values()):
                return f"invalid local annual {kind} capacity in {year}"
            if kind in national:
                limit = inp.annual_limit(national[kind], year)
                if not _within_roundoff(math.fsum(local.values()), limit):
                    return f"national annual {kind} capacity is not redundant in {year}"
            for c, value in local.items():
                cumulative[c] = math.fsum((cumulative[c], value))
            if kind in national_active:
                # Non-sunk active capacity cannot exceed all gross builds
                # since model start. Ignoring leads/lifetimes only enlarges
                # this bound. An explicit active row may tighten it further.
                bounds = []
                for c in data.clusters:
                    cap = (local_active.get(kind) or {}).get(c)
                    bounds.append(cumulative[c] if cap is None else
                                  min(cumulative[c], inp.annual_limit(cap, year)))
                limit = inp.annual_limit(national_active[kind], year)
                if not _within_roundoff(math.fsum(bounds), limit):
                    return f"national active {kind} capacity is not redundant in {year}"
    return None


def partition_subloads(data: ModelData) -> Partition:
    """Certify independent components using complete run data, never candidates.

    Any unproved global bridge limit disables splitting. Proof years include
    every operating year, not merely the decision years. The cumulative active
    bound assumes the normal Coordinator initial state (no pre-run non-sunk
    bridge investments); callers restoring external state must revalidate it.
    """
    clusters = list(data.clusters)

    def unsplit(reason):
        return Partition(clusters, [], False, reason)

    p = data.params
    if not p.supply_paths_enabled:
        return unsplit("supply paths disabled; independent supply proof unavailable")
    try:
        last = max(max(p.horizon), max(p.supply_assessment_last_year(y)
                   for y in range(p.start_year, p.start_year + p.decision_years)))
        years = range(p.start_year, last + 1)
        # Missing future inputs must never silently mean no migration.
        flexible = {c: any(data.Dflex[c, y] > 0 for y in years) for c in clusters}
        # any() short-circuits; verify coverage separately for flexible loads.
        if any((c, y) not in data.Dflex for c in clusters for y in years):
            return unsplit("incomplete assessment horizon for migration proof")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        return unsplit(f"incomplete assessment horizon: {exc}")
    try:
        failure = _budget_failure(data, years)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return unsplit(f"invalid supply capacity certificate: {exc}")
    if failure:
        return unsplit(failure)

    parent = {c: c for c in clusters}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def join(c, j):
        parent[find(j)] = find(c)

    nodes = {}
    for c in clusters:
        node = data.supply.receiving_node(c)
        if node in nodes:
            join(c, nodes[node])
        else:
            nodes[node] = c
    if any(flexible.values()):
        try:
            receivers = [c for c in clusters if any(data.receiving_capacity(c, y) > 0 for y in years)]
            rule = p.migration.get("allowed_pairs", "same_iso")
            for c in clusters:
                if not flexible[c]:
                    continue
                for j in receivers:
                    if c == j:
                        continue
                    if rule in ("same_iso", "same_region"):
                        column = "iso" if rule == "same_iso" else "region"
                        source = str(data.attrs[c].get(column, "unknown"))
                        target = str(data.attrs[j].get(column, "unknown"))
                        if source.lower() in ("unknown", "none", "nan", "") or source != target:
                            continue
                    join(c, j)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return unsplit(f"incomplete migration coupling proof: {exc}")

    # A site/edge that is unavailable today can become usable in a later
    # rolling window. Seed from all edges supplied to ModelData.
    seeds = set(data.edges.cluster_id) if not data.edges.empty else set()
    smr_components = {find(c) for c in clusters if c in seeds}
    components = defaultdict(list)
    coupled = []
    for c in clusters:
        component = find(c)
        if component in smr_components:
            coupled.append(c)
        else:
            components[component].append(c)
    return Partition(coupled, list(components.values()), True,
                     "national annual and active limits redundant over full assessment horizon; "
                     "components closed under receiving nodes and migration")


def budget_certificate(records, cfg, years) -> pd.DataFrame:
    """Audit executed national annual-build and active-capacity limits in MW.

    ``cfg`` is the supply_paths configuration (or its containing model config).
    ``years`` should contain only fully recorded years: the run ledger does not
    contain unexecuted forecast builds. Active capacity is reconstructed from
    non-sunk investments, availability, retirement and recorded early exits.
    Negative slack is preserved, never clipped into a successful certificate.
    """
    cfg = cfg.get("supply_paths", cfg)
    investments = [r for r in records.bridge_investments if not r["sunk"]]
    exits = defaultdict(list)
    for row in records.bridge_exits:
        exits[row["asset_id"]].append(row)
    years = sorted(set(int(y) for y in years))
    rows = []
    for constraint, key in (("annual_new", "national_new_capacity_mw_by_kind"),
                            ("active_new", "national_active_new_capacity_mw_by_kind")):
        for kind, schedule in sorted((cfg.get(key) or {}).items()):
            for year in years:
                if constraint == "annual_new":
                    used = math.fsum(r["mw"] for r in investments
                                     if r["kind"] == kind and r["year_started"] == year)
                else:
                    used = math.fsum(max(0.0, r["mw"] - math.fsum(e["mw"] for e in exits[r["asset_id"]]
                                                                                if e["year"] <= year))
                                     for r in investments if r["kind"] == kind
                                     and r["year_available"] <= year < r["retire_year"])
                limit = SupplyInputs.annual_limit(schedule, year)
                rows.append(dict(constraint=constraint, kind=kind, year=year,
                                 used_mw=used, limit_mw=limit, slack_mw=limit - used))
    return pd.DataFrame(rows, columns=["constraint", "kind", "year", "used_mw", "limit_mw", "slack_mw"])
