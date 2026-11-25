"""Fixed-delivery source-node feasibility checks, not full optimization equivalence.

Allocation ends at the original receiving/economic node, not at individual
facilities. This check does not infer or validate substation hosting capacity,
site generation, network dispatch, investment timing, or stochastic equivalence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyomo.environ import ConcreteModel, ConstraintList, NonNegativeReals, Objective, Var, minimize

from .solver import solve_pyomo, value


def disaggregate_fixed_deliveries(deliveries, source_demands, mapping, edge_support):
    """Allocate specified edge/subload/year deliveries to explicitly supported nodes.

    ``deliveries`` requires edge_id, cluster_id, year, delivery_mw. ``mapping``
    maps unique source_cluster_id to cluster_id. ``source_demands`` requires
    source_cluster_id, year, demand_pipeline_expected_mw, existing_unlocked_mw.
    Only these last two demand components are serviceable; locked existing stock
    and unannounced residual demand never increase the allocation bound.
    ``edge_support`` lists edge_id/source_cluster_id pairs established by caller.

    A minimum-shortfall LP supplies a constructive witness, or quantifies failure.
    All edges share each source/year bound, preventing duplicated available load.
    Per-site generation and real shared grid capacities require separate checks.
    """
    if mapping.source_cluster_id.isna().any() or mapping.source_cluster_id.duplicated().any():
        raise ValueError("Source mapping must be unique and nonmissing")
    lookup = mapping.set_index("source_cluster_id").cluster_id
    if mapping.cluster_id.isna().any():
        raise ValueError("Source mapping must have nonmissing subload identities")
    if source_demands.duplicated(["source_cluster_id", "year"]).any():
        raise ValueError("Source demand/year rows must be unique")
    if not set(source_demands.source_cluster_id) <= set(lookup.index):
        raise ValueError("Source demand missing from mapping")
    source = source_demands.copy()
    for column in ("demand_pipeline_expected_mw", "existing_unlocked_mw"):
        values = source[column].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Serviceable demand components must be finite and nonnegative")
    source["serviceable_mw"] = source.demand_pipeline_expected_mw + source.existing_unlocked_mw
    if (
        "demand_existing_mw" in source
        and (source.existing_unlocked_mw > source.demand_existing_mw + 1e-7).any()
    ):
        raise ValueError("Unlocked existing demand cannot exceed existing stock")
    bounds = source.set_index(["source_cluster_id", "year"]).serviceable_mw.to_dict()
    empty = pd.DataFrame(
        columns=["edge_id", "cluster_id", "source_cluster_id", "year", "allocation_mw"]
    )
    if deliveries.empty:
        return dict(
            feasible=True,
            backend="not_required",
            status="empty_delivery",
            requested_mw=0.0,
            allocated_mw=0.0,
            shortfall_mw=0.0,
            max_source_overload_mw=0.0,
            allocations=empty,
        )
    if deliveries.duplicated(["edge_id", "year"]).any():
        raise ValueError("Fixed edge/year deliveries must be unique")
    if not set(deliveries.cluster_id) <= set(lookup):
        raise ValueError("Fixed delivery subload missing from source mapping")
    if not np.isfinite(deliveries.delivery_mw).all() or deliveries.delivery_mw.lt(0).any():
        raise ValueError("Fixed deliveries must be finite and nonnegative")
    if not set(edge_support.source_cluster_id) <= set(lookup.index):
        raise ValueError("Edge support source missing from source mapping")
    support = {
        edge: sorted(set(part.source_cluster_id)) for edge, part in edge_support.groupby("edge_id")
    }
    rows = list(deliveries.sort_values(["edge_id", "year"]).itertuples(index=False))
    pairs = [
        (j, cid)
        for j, row in enumerate(rows)
        for cid in support.get(row.edge_id, [])
        if lookup[cid] == row.cluster_id and (cid, row.year) in bounds
    ]
    by_delivery = {j: [] for j in range(len(rows))}
    by_source = {}
    for pair in pairs:
        j, cid = pair
        by_delivery[j].append(pair)
        by_source.setdefault((cid, rows[j].year), []).append(pair)
    model = ConcreteModel()
    model.allocation = Var(pairs, domain=NonNegativeReals)
    model.shortfall = Var(range(len(rows)), domain=NonNegativeReals)
    model.constraints = ConstraintList()
    for j, row in enumerate(rows):
        model.constraints.add(
            sum(model.allocation[pair] for pair in by_delivery[j]) + model.shortfall[j]
            == float(row.delivery_mw)
        )
    for key, variables in by_source.items():
        model.constraints.add(
            sum(model.allocation[pair] for pair in variables) <= float(bounds[key])
        )
    model.objective = Objective(
        expr=sum(model.shortfall[j] for j in range(len(rows))), sense=minimize
    )
    solved = solve_pyomo(model, threads=1)
    if solved.n_solutions == 0:
        raise RuntimeError(f"Fixed-delivery diagnostic LP has no valid solution: {solved.status}")
    allocations = pd.DataFrame(
        [
            dict(
                edge_id=rows[j].edge_id,
                cluster_id=rows[j].cluster_id,
                source_cluster_id=cid,
                year=int(rows[j].year),
                allocation_mw=value(model.allocation[j, cid]),
            )
            for j, cid in pairs
        ],
        columns=empty.columns,
    )
    shortfall = sum(value(model.shortfall[j]) for j in range(len(rows)))
    allocated = allocations.groupby(["source_cluster_id", "year"]).allocation_mw.sum()
    overload = max([0.0, *(float(amount) - bounds[key] for key, amount in allocated.items())])
    return dict(
        feasible=bool(shortfall <= 1e-6 and overload <= 1e-6),
        backend=solved.backend,
        status=solved.status,
        requested_mw=float(deliveries.delivery_mw.sum()),
        allocated_mw=float(allocations.allocation_mw.sum()),
        shortfall_mw=float(shortfall),
        max_source_overload_mw=float(overload),
        allocations=allocations,
    )


def synthetic_price_comparison():
    """Tiny heterogeneous-price assignment fixture with a fixed 60 MW site supply.

    Two 40 MW members pay 120 USD/MWh and one 20 MW member pays 40 USD/MWh.
    All are reachable. Exact economic subloads preserve the detailed optimum;
    merging all demand at its 104 USD/MWh average destroys the dispatch merit order.
    Costs are grid expenditure per hour, with fixed SMR supply held constant.
    """
    outputs = {}
    for name, demands, prices in (
        ("detail", [40.0, 40.0, 20.0], [120.0, 120.0, 40.0]),
        ("subload", [80.0, 20.0], [120.0, 40.0]),
        ("weighted_price", [100.0], [104.0]),
    ):
        model = ConcreteModel()
        model.supply = Var(
            range(len(demands)),
            domain=NonNegativeReals,
            bounds=lambda _model, i, demand_bounds=demands: (0.0, demand_bounds[i]),
        )
        model.constraints = ConstraintList()
        model.constraints.add(sum(model.supply[i] for i in range(len(demands))) <= 60.0)
        model.objective = Objective(
            expr=sum((demands[i] - model.supply[i]) * prices[i] for i in range(len(demands))),
            sense=minimize,
        )
        solved = solve_pyomo(model, threads=1)
        if solved.status != "optimal":
            raise RuntimeError(f"Synthetic assignment comparison did not solve: {solved.status}")
        outputs[name + "_grid_cost_usd_per_hour"] = solved.objective
        outputs[name + "_backend"] = solved.backend
    return dict(
        scope="synthetic_fixed_supply_static_assignment", fixed_site_supply_mw=60.0, **outputs
    )
