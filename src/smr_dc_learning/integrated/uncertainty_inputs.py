"""Apply final hierarchical prior values to runtime inputs without drawing new random numbers.

Integration points:
* project_demand: resolve cluster/record priors, central service shifts and stock activity.
* ModelData.__post_init__: resolve_edge_inputs supplies EdgeAttr fields.
* evaluate_projects: resolve the original edge table once before merging it with cluster/site attributes.

Resolved edge columns already include headroom, draw multipliers and the policy lead-time factor. Consumers read
them directly; applying ModelParams' scalar scales afterwards would count uncertainty twice. Keep the original edge
table for subsequent evaluator calls, or explicitly pass the resolved copy without resolving it again.

Sampler object rows contain final values, including their regional latent factor. region_id is membership metadata,
not another multiplier. Explicit object_type='region' rows provide fallback values for that region. Precedence is
national < region < site < grid_node < edge, or national < region < cluster < demand_record. 'demand' aliases cluster;
record IDs must use demand_record (or record), so equal strings in different namespaces cannot collide.

Only the mappings below are implemented. Scoped construction, learning, finance, buyer and policy values are rejected
by default. scope_activity reports them as unsupported with active=False; supported means a runtime mapping exists,
not that an economic output must change. National values for these parameters remain available to existing consumers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smr_dc_learning.integrated.demand_projection import PROBABILITY_KEYS

#: Headroom factor at which the saved edge table's proxy capacity was built (edges.proxy_capacity.headroom_case
#: central); resolved draws rescale relative to it. params.CENTRAL_HEADROOM["central"] must equal this value.
TABLE_HEADROOM_FACTOR = 0.30
EDGE_PARAMETERS = {
    "grid_headroom_factor": "existing_tx_cap_mw_proxy",
    "interconnection_lead_years_multiplier": "interconnection_lead_years",
    "network_upgrade_cost_multiplier": "network_upgrade_cost_usd_per_kw",
    "delivery_adder_multiplier": "delivery_adder_usd_per_mwh",
}
REALIZATION_PARAMETERS = set(PROBABILITY_KEYS.values())
DEMAND_PARAMETERS = REALIZATION_PARAMETERS | {"service_year_shift_years", "existing_load_growth_rate"}
_ALIASES = {"demand": "cluster", "record": "demand_record"}
_EDGE_SCOPES = {"region", "site", "grid_node", "edge"}
_DEMAND_SCOPES = {"region", "cluster", "demand_record"}
_RESOLVED_EDGE_ATTR = "hierarchical_edge_inputs_resolved"


def _supported(parameter: str, scope: str) -> bool:
    if parameter in EDGE_PARAMETERS:
        return scope in _EDGE_SCOPES
    if parameter in DEMAND_PARAMETERS:
        return scope in _DEMAND_SCOPES and not (parameter == "existing_load_growth_rate" and scope == "demand_record")
    return False


def _value(parameter: str, value) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{parameter}: object and national values must be finite")
    if parameter in REALIZATION_PARAMETERS | {"grid_headroom_factor"} and not 0 <= value <= 1:
        raise ValueError(f"{parameter}: value outside physical bounds [0, 1]")
    if parameter in EDGE_PARAMETERS and value < 0:
        raise ValueError(f"{parameter}: value outside nonnegative bounds")
    if parameter == "existing_load_growth_rate" and value <= -1:
        raise ValueError(f"{parameter}: growth must be greater than -1")
    return value


def _id(value) -> str | None:
    return str(value) if pd.notna(value) and str(value) else None


def _region(row) -> str | None:
    for name in ("region_id", "region", "iso"):
        value = _id(row.get(name))
        if value is not None:
            return value
    return None


class _DrawResolver:
    """Index a draw once per table rather than scanning every object row for every edge or record."""

    def __init__(self, draw: dict, *, strict: bool = True):
        self.base = {k: v for k, v in draw.items() if not k.startswith("_")}
        for parameter in set(self.base) & (set(EDGE_PARAMETERS) | DEMAND_PARAMETERS):
            self.base[parameter] = _value(parameter, self.base[parameter])
        self.index, self.rows = {}, []
        draw_ids = set()
        for raw in draw.get("_object_draws", []):
            row = dict(raw)
            if not {"parameter_id", "object_type", "object_id", "value"}.issubset(row):
                raise ValueError("object draw requires parameter_id, object_type, object_id and value")
            parameter = _id(row["parameter_id"])
            scope = _ALIASES.get(str(row["object_type"]), str(row["object_type"]))
            object_id = _id(row["object_id"])
            if parameter is None or object_id is None:
                raise ValueError("object draw identities must be nonempty")
            if row.get("level", "object") != "object":
                raise ValueError("_object_draws must contain object rows from one draw, not national rows")
            if "draw_id" in row:
                draw_ids.add(row["draw_id"])
            key = (scope, object_id, parameter)
            if key in self.index:
                raise ValueError(f"duplicate object draw: {key}")
            row.update(parameter_id=parameter, object_type=scope, object_id=object_id,
                       value=_value(parameter, row["value"]), region_id=_id(row.get("region_id")))
            if scope == "region" and row["region_id"] not in (None, object_id):
                raise ValueError("region object_id and region_id disagree")
            row["supported"] = _supported(parameter, scope)
            self.index[key] = row
            self.rows.append(row)
        if len(draw_ids) > 1:
            raise ValueError("_object_draws must contain a single draw_id")
        unsupported = sorted({r["parameter_id"] + "/" + r["object_type"] for r in self.rows if not r["supported"]})
        if strict and unsupported:
            raise ValueError("unsupported scoped parameters: " + ", ".join(unsupported))
        self.by_object = {}
        for row in self.rows:
            if row["supported"]:
                self.by_object.setdefault((row["object_type"], row["object_id"]), []).append(row)

    def resolve(self, object_id, *, object_type: str, region_id=None, site_id=None, grid_node_id=None, cluster_id=None) -> dict:
        object_type = _ALIASES.get(object_type, object_type)
        domain = set(EDGE_PARAMETERS) if object_type in _EDGE_SCOPES else DEMAND_PARAMETERS
        region_id = _id(region_id)
        if region_id is None and any(r["supported"] and r["object_type"] == "region" and r["parameter_id"] in domain for r in self.rows):
            raise ValueError(f"{object_type}/{object_id}: runtime region_id is required for regional overrides")
        scopes = [("region", region_id)]
        if object_type in _EDGE_SCOPES:
            scopes += [("site", _id(site_id)), ("grid_node", _id(grid_node_id))]
        else:
            scopes += [("cluster", _id(cluster_id))]
        scopes.append((object_type, _id(object_id)))
        result = dict(self.base)
        for scope in dict.fromkeys(scopes):
            for row in self.by_object.get(scope, []):
                if row["parameter_id"] not in domain:
                    continue
                if region_id is not None and row["region_id"] not in (None, region_id):
                    raise ValueError(f"{scope}: draw region_id {row['region_id']!r} differs from runtime region {region_id!r}")
                result[row["parameter_id"]] = row["value"]
        return result


def resolved_draw(draw: dict, object_id: str, *, object_type: str, region_id=None, site_id=None,
                  grid_node_id=None, cluster_id=None) -> dict:
    """Return a scalar draw for one object, applying explicit ancestor overrides without mutating the input.

    Use the table helpers for many objects: they validate and index the payload only once.
    """
    return _DrawResolver(draw).resolve(object_id, object_type=object_type, region_id=region_id,
                                       site_id=site_id, grid_node_id=grid_node_id, cluster_id=cluster_id)


def scope_activity(draw: dict) -> pd.DataFrame:
    """Describe implementation coverage, independently of the local economic-effect activity test."""
    rows = []
    for r in _DrawResolver(draw, strict=False).rows:
        rows.append(dict(parameter_id=r["parameter_id"], object_type=r["object_type"], object_id=r["object_id"],
                         region_id=r["region_id"], supported=r["supported"], active=pd.NA if r["supported"] else False,
                         activity_status="supported_runtime_mapping" if r["supported"] else "unsupported_scope",
                         reason="runtime mapping available; output sensitivity untested" if r["supported"] else
                                "no runtime mapping; scoped design, construction, buyer, finance and policy effects are not implemented"))
    return pd.DataFrame(rows, columns=["parameter_id", "object_type", "object_id", "region_id", "supported", "active", "activity_status", "reason"])


def resolve_edge_inputs(edges: pd.DataFrame, draw: dict, *, sites: pd.DataFrame | None = None,
                        default_headroom_factor: float = 0.30, policy_lead_time_factor: float = 1.0,
                        deadline_constraints: bool = True) -> pd.DataFrame:
    """Return an independent edge table with four physical/economic columns fully resolved.

    Headroom is relative to the table's central 0.30 factor. Lead time includes the policy factor once and is zero
    when deadlines are disabled. Existing private-wire capacity is zero. Upgrade room, asset type and haircuts stay
    unchanged; private wires and financial edges do not share grid-headroom uncertainty.
    Region comes from region_id/region/iso on the edge, falling back to the site; node identity uses site_node_id,
    grid_node_id, the site's grid_node_id, then site_id. Shared-node headroom must agree across its edges.
    """
    if edges.attrs.get(_RESOLVED_EDGE_ATTR):
        raise ValueError("edge inputs are already resolved; use the original table")
    resolver = _DrawResolver(draw)
    default_headroom_factor = _value("grid_headroom_factor", default_headroom_factor)
    policy_lead_time_factor = _value("interconnection_lead_years_multiplier", policy_lead_time_factor)
    out = edges.copy(deep=True)
    site_lookup = {} if sites is None else sites.set_index("site_id").to_dict("index")
    values = {p: [] for p in EDGE_PARAMETERS}
    node_headroom = {}
    private_wires = []
    for row in edges.to_dict("records"):
        site = site_lookup.get(row["site_id"], {})
        node_id = _id(row.get("site_node_id")) or _id(row.get("grid_node_id")) or _id(site.get("grid_node_id")) or str(row["site_id"])
        local = resolver.resolve(row["edge_id"], object_type="edge", region_id=_region(row) or _region(site),
                                 site_id=row["site_id"], grid_node_id=node_id)
        for parameter in values:
            default = default_headroom_factor if parameter == "grid_headroom_factor" else 1.0
            values[parameter].append(float(local.get(parameter, default)))
        headroom = values["grid_headroom_factor"][-1]
        asset = _id(row.get("delivery_asset"))
        private_wire = asset == "new_private_wire" or (asset is None and row.get("delivery_tier") == "T1")
        financial = asset == "financial" or (asset is None and row.get("delivery_tier") == "T4")
        private_wires.append(private_wire)
        if not private_wire and not financial:
            if node_id in node_headroom and not np.isclose(node_headroom[node_id], headroom, rtol=0.0, atol=1e-12):
                raise ValueError(f"shared node {node_id!r} has conflicting headroom draws; use one grid_node draw")
            node_headroom[node_id] = headroom
    for parameter, column in EDGE_PARAMETERS.items():
        factor = np.asarray(values[parameter], dtype=float)
        if parameter == "grid_headroom_factor":
            factor = factor / TABLE_HEADROOM_FACTOR
        elif parameter == "interconnection_lead_years_multiplier":
            factor = factor * policy_lead_time_factor if deadline_constraints else np.zeros(len(out))
        out[column] = out[column].astype(float) * factor
    out.loc[np.asarray(private_wires, dtype=bool), "existing_tx_cap_mw_proxy"] = 0.0
    out.attrs[_RESOLVED_EDGE_ATTR] = True
    return out
