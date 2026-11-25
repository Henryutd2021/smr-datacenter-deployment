"""Central model parameters assembled from the base configuration, a policy case, an optional Monte Carlo draw and
run-time overrides (experiment cells). One object feeds the evaluator and the central-planner MILP so they see the
same economics, dollar basis, outside options, buyer value and constraints."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from smr_dc_learning.integrated import learning_state as ls
from smr_dc_learning.integrated.policy import PolicyCase

from smr_dc_learning.integrated.uncertainty_inputs import TABLE_HEADROOM_FACTOR

CENTRAL_HEADROOM = {"constrained": 0.15, "central": TABLE_HEADROOM_FACTOR, "optimistic": 0.50}
OBJECTIVES = ("resource_net_of_service_value", "resource_cost", "private_cost")
#: Settings that name a modelling convention: the planner implements exactly one value of each. They are validated
#: instead of being read, so a changed value fails loudly rather than being ignored.
IMPLEMENTED_CONVENTIONS = {
    "contract_volume_model": "flat_firm_through_retirement",
    ("adequacy_states", "reservation_basis"): "standalone_batch",
    ("participation", "public_budget_basis"): "commitment_pv",
}


def validate_active_model_config(cfg: dict) -> None:
    """Reject stale execution/design settings instead of silently changing their meaning."""
    from smr_dc_learning.integrated.site_admission import scenario

    scenario(cfg)
    for key in ("existing_load_eligible", "terminal_demand_extension", "demand_build"):
        if key in cfg:
            raise ValueError(f"removed model setting {key!r}; demand is projected nationally before model initialization")
    batch = cfg.get("batch_years", 1)
    if isinstance(batch, bool) or batch != 1:
        raise ValueError("The active planner is annual only: batch_years must be 1")
    if cfg.get("designs") != ["ipwr77"]:
        raise ValueError("The active planner supports only designs: [ipwr77] (individual 77 MWe modules)")
    for path, implemented in IMPLEMENTED_CONVENTIONS.items():
        keys = (path,) if isinstance(path, str) else path
        node = cfg
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        if node is not None and node != implemented:
            raise ValueError(f"model.{'.'.join(keys)} = {node!r} is not implemented; the planner only supports {implemented!r}")
    participation = cfg.get("participation", {})
    if participation.get("enabled", True):
        for key in ("buyer_bill_constraint", "project_npv_filter"):
            if not participation.get(key, True):
                raise ValueError(f"participation.{key} = false is not implemented: participation.enabled applies the "
                                 "buyer bill constraint and the project NPV filter together (set enabled: false for the technical optimum)")
    solver = cfg.get("solver", {})
    if solver.get("name", "gurobi") != "gurobi":
        raise ValueError(f"solver.name = {solver.get('name')!r} is not supported; Gurobi is the only solver")


def standby_usd_per_kw_yr(p) -> float:
    """Standby (reserved backup) charge per kW-year in cost-basis dollars for ``ModelParams`` or a params-like object."""
    firm = p.cfg["firmness"]
    return float(firm["standby_usd_per_kw_yr"]) * p.deflator(int(firm.get("standby_dollar_year", p.cost_basis_year)))


def _deep_update(d: dict, u: dict) -> dict:
    for k, v in u.items():
        if isinstance(v, dict) and v and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


#: Optional model settings the code reads with ``.get()`` and a default but that base.yaml does not define; they are
#: valid override keys (the state-gate pair is filled from ``candidates`` only when not overridden).
OPTIONAL_MODEL_KEYS = frozenset({"buyer_discount_rate", "first_commercial_gate", "first_commercial_year", "siting_scenario",
                                 "state_gate_class1_blocked", "state_gate_delay_years_table", "edges_build", "site_admission"})


def _free_mapping(base, path: str = "") -> bool:
    """A mapping whose keys are data rather than settings: years, cluster or design ids (non-string keys), an empty
    mapping, or a mapping named ``*_by_*`` (by state, tier, cluster, node, kind, year)."""
    if not isinstance(base, dict):
        return False
    return not base or any(not isinstance(k, str) for k in base) or "_by_" in path.rsplit(".", 1)[-1]


def validate_override_keys(base: dict, overrides: dict, path: str = "model") -> None:
    """Every override key must exist in the base configuration at the same path.

    Data mappings (see ``_free_mapping``) accept new keys, top-level ``OPTIONAL_MODEL_KEYS`` are allowed, and keys that
    start with an underscore are run-time pseudo-settings of the callers. Everything else is a typo: a misspelt
    override would otherwise run silently on the default value."""
    if not isinstance(overrides, dict):
        return
    for key, value in overrides.items():
        if isinstance(key, str) and key.startswith("_"):
            continue
        if key not in base:
            if _free_mapping(base, path) or (path == "model" and key in OPTIONAL_MODEL_KEYS):
                continue
            raise ValueError(f"unknown override key {path}.{key}; it does not exist in the base configuration")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            validate_override_keys(base[key], value, f"{path}.{key}")


def parse_set_overrides(items: list[str] | None) -> dict:
    """``--set a.b.2030=5`` style overrides; all-digit path segments become integer keys so that year-keyed
    mappings (manufacturing caps, fuel supply paths) merge into the base mapping instead of adding a string key."""
    out: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        node = out
        parts = [int(part) if part.isdigit() else part for part in key.split(".")]
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


@dataclass(frozen=True)
class OutsideOption:
    option_id: str
    price_usd_per_mwh: float          # delivered price incl. option adder and the carbon charge on its own emissions
    clean_firm: bool
    available_from_year: int
    emission_t_per_mwh: float


@dataclass
class ModelParams:
    cfg: dict                                   # the resolved ``model`` section
    policy: PolicyCase
    designs: dict[str, ls.DesignParams]
    caps: dict[str, dict[int, int]]             # design -> year -> individual 77 MWe modules (manufacturing)
    first_commercial_year: dict[str, int]
    draw: dict = field(default_factory=dict)
    planner: str = "central"
    migration: dict = field(default_factory=dict)
    root: Path | None = None
    price_index: dict[int, float] = field(default_factory=dict)
    national_cap_mwe: dict[int, float] = field(default_factory=dict)   # year -> MWe of new IPWR77 module orders (empty = no cap)
    fuel_supply: dict[str, dict[int, float]] = field(default_factory=dict)  # fuel class -> year -> tHM (empty = no constraint)

    def __post_init__(self) -> None:
        validate_active_model_config(self.cfg)
        if set(self.designs) != {"ipwr77"}:
            raise ValueError("ModelParams must contain only the ipwr77 design")

    # ---- derived scalars --------------------------------------------------------------------------------------
    @property
    def start_year(self) -> int:
        return int(self.cfg["start_year"])

    @property
    def decision_years(self) -> int:
        return int(self.cfg["decision_years"])

    @property
    def lookahead_years(self) -> int:
        return int(self.cfg["lookahead_years"])

    @property
    def batch_years(self) -> int:
        """Only the current year's orders are executed from each rolling solve."""
        validate_active_model_config(self.cfg)
        return 1

    @property
    def smr_allowed(self) -> bool:
        return bool(self.cfg.get("smr_allowed", True))

    @property
    def participation_enabled(self) -> bool:
        return bool(self.cfg.get("participation", {}).get("enabled", True))

    @property
    def horizon(self) -> range:
        tail = max(d.construction_years + d.lifetime_years for d in self.designs.values())
        return range(self.start_year, self.start_year + self.decision_years + self.lookahead_years + tail)

    def batch_length(self, decision_year: int) -> int:
        """Every annual solve executes exactly its current order year."""
        return self.batch_years

    def supply_assessment_last_year(self, decision_year: int) -> int:
        """Common supply information horizon of every window solved in ``decision_year`` (planner, baseline and
        candidate-free dispatch alike), including years with no SMR candidates: current order year plus the
        lookahead, followed by the construction and operating-lifetime tail."""
        last_order = int(decision_year) + self.batch_length(decision_year) + self.lookahead_years - 1
        tail = max(d.construction_years + d.lifetime_years for d in self.designs.values())
        return last_order + tail - 1

    @property
    def cost_basis_year(self) -> int:
        return int(self.cfg.get("cost_basis_year", 2024))

    @property
    def objective(self) -> str:
        obj = str(self.cfg.get("objective", "resource_net_of_service_value"))
        if obj not in OBJECTIVES:
            raise ValueError(f"unknown objective {obj!r}; choose from {OBJECTIVES}")
        return obj

    @property
    def wacc(self) -> float:
        return float(self.draw.get("wacc", self.cfg["wacc"]))

    @property
    def social_rate(self) -> float:
        return float(self.cfg["discount_rate_social"])

    @property
    def buyer_discount_rate(self) -> float:
        return float(self.cfg.get("buyer_discount_rate", self.wacc))

    @property
    def allowed_tiers(self) -> set[str]:
        return set(self.cfg["allowed_tiers"])

    @property
    def headroom_scale(self) -> float:
        """Multiplier on the table's proxy capacity (built at the central headroom factor)."""
        base = CENTRAL_HEADROOM[self.cfg.get("headroom_case", "central")]
        return float(self.draw.get("grid_headroom_factor", base)) / CENTRAL_HEADROOM["central"]

    @property
    def lead_time_scale(self) -> float:
        return float(self.draw.get("interconnection_lead_years_multiplier", 1.0)) * float(self.policy.lead_time_factor)

    @property
    def adder_scale(self) -> float:
        return float(self.draw.get("delivery_adder_multiplier", 1.0))

    @property
    def upgrade_cost_scale(self) -> float:
        return float(self.draw.get("network_upgrade_cost_multiplier", 1.0))

    @property
    def outside_scale(self) -> float:
        return float(self.draw.get("outside_option_price_multiplier", 1.0))

    @property
    def wtp_scale(self) -> float:
        return float(self.draw.get("buyer_wtp_multiplier", 1.0))

    @property
    def ppa_tenor_years(self) -> int:
        return int(round(float(self.draw.get("ppa_tenor_years", self.cfg.get("ppa_tenor_years", 20)))))

    @property
    def spend_profile(self) -> str:
        return str(self.cfg.get("spend_profile", "level"))

    @property
    def merchant_tail_factor(self) -> float:
        return float(self.cfg.get("merchant_tail_price_factor", 0.8))

    @property
    def spatial_constraints(self) -> bool:
        return bool(self.cfg.get("spatial_constraints", True))

    @property
    def deadline_constraints(self) -> bool:
        return bool(self.cfg.get("deadline_constraints", True))

    @property
    def buyer_pooling(self) -> str:
        return str(self.cfg.get("participation", {}).get("buyer_pooling", "individual"))

    # ---- dollar basis -----------------------------------------------------------------------------------------
    def deflator(self, from_year: int) -> float:
        """Factor converting money of ``from_year`` into the cost-basis year with the configured price index."""
        idx = self.price_index
        if not idx:
            raise ValueError("price_index is empty: money of another dollar year cannot be converted to the cost basis")
        return float(idx[self.cost_basis_year]) / float(idx[int(from_year)])

    @property
    def standby_usd_per_kw_yr(self) -> float:
        """Standby (reserved backup) charge per kW-year in cost-basis dollars."""
        return standby_usd_per_kw_yr(self)

    # ---- outside options --------------------------------------------------------------------------------------
    def outside_options(self, base_price: float, clean_firm_requirement: str, state: str | None = None) -> list[OutsideOption]:
        """Every admissible outside option of a cluster with its own delivered price (base price x scale + option
        adder + carbon price x option emissions) and availability year."""
        opts = self.cfg["outside_options"]
        carbon = float(self.policy.carbon_price_usd_per_t)
        out = []
        for key, o in opts.items():
            if clean_firm_requirement == "required" and not o.get("clean_firm", False):
                continue
            adder = float(o.get("adder_usd_per_mwh", 0.0))
            if key == "grid_cfe_247" and "outside_cfe_adder" in self.draw:
                adder = float(self.draw["outside_cfe_adder"])
            emis = float(o.get("emission_t_per_mwh", 0.0))
            delay = o.get("availability_delay_years_by_state", {}) or {}
            delay_years = int(delay.get(str(state), delay.get("default", 0))) if delay else 0
            avail = int(o.get("available_from_year", self.start_year)) + delay_years
            out.append(OutsideOption(key, float(base_price) * self.outside_scale + adder + carbon * emis, bool(o.get("clean_firm", False)), avail, emis))
        return out

    def outside_option(self, base_price: float, clean_firm_requirement: str, state: str | None = None) -> OutsideOption:
        """Cheapest admissible outside option (the reference for buyer bills and the service-value increment)."""
        opts = self.outside_options(base_price, clean_firm_requirement, state)
        if not opts:
            raise ValueError("no admissible outside option: check outside_options and the clean-firm requirement")
        return min(opts, key=lambda o: o.price_usd_per_mwh)

    def outside_price(self, base_price: float, clean_firm_requirement: str, state: str | None = None) -> float:
        return self.outside_option(base_price, clean_firm_requirement, state).price_usd_per_mwh

    # ---- buyer value ------------------------------------------------------------------------------------------
    def clean_service_value(self, tier: str) -> float:
        """Value per delivered clean-firm MWh, independent of its supply technology."""
        table = self.cfg["wtp"]["cfe_premium_usd_per_mwh_by_tier"]
        return float(table.get(str(tier), table.get("default", 0.0))) * self.wtp_scale

    def service_value(self, tier: str, outside: OutsideOption, delivery_year: int) -> float:
        """Incremental value per delivered MWh of SMR supply over the cluster's outside option: the clean-firm
        premium only when the outside option is not clean-firm, the speed premium only when SMR delivery precedes the
        outside option's availability. Never counts an attribute the outside option already provides."""
        w = self.cfg["wtp"]
        cfe = 0.0 if outside.clean_firm else self.clean_service_value(tier)
        speed = float(w["speed_premium_usd_per_mwh"]) if int(delivery_year) < int(outside.available_from_year) else 0.0
        return cfe + speed * self.wtp_scale

    def buyer_cap(self, tier: str, outside: OutsideOption, delivery_year: int) -> float:
        """Maximum contract price per delivered MWh a buyer accepts: outside price + service value + policy premium."""
        return outside.price_usd_per_mwh + self.service_value(tier, outside, delivery_year) + float(self.policy.clean_firm_premium_usd_per_mwh)

    def construction_years(self, design: str) -> int:
        return int(self.designs[design].construction_years)

    # ---- existing load ----------------------------------------------------------------------------------------
    @property
    def cohort_conversion(self) -> bool:
        return self.cfg.get("existing_load_turnover", {}).get("case", "open") in ("cohort", "evidence")

    @property
    def supply_paths_enabled(self) -> bool:
        return bool(self.cfg.get("supply_paths", {}).get("enabled", False))

    def existing_convertible_share(self, year: int) -> float:
        """Share of existing (operating) load whose supply contract can be switched to an SMR by ``year``:
        open (all), gradual (linear over turnover_years from the start year), new_only (none)."""
        t = self.cfg.get("existing_load_turnover", {}) or {}
        case = str(t.get("case", "open"))
        if case == "open":
            return 1.0
        if case == "new_only":
            return 0.0
        if case in ("cohort", "evidence"):
            raise ValueError("Cohort conversion needs ModelData.convertible_existing and supply_cohorts")
        if case != "gradual":
            raise ValueError(f"unknown existing_load_turnover case {case!r}")
        n = max(int(t.get("turnover_years", 10)), 1)
        return float(min(max((int(year) - self.start_year + 1) / n, 0.0), 1.0))


def build_params(root: Path, base_cfg: dict, policy: PolicyCase, *, draw: dict | None = None, overrides: dict | None = None,
                 migration_cases: dict | None = None) -> ModelParams:
    cfg = copy.deepcopy(base_cfg["model"])
    if overrides:
        validate_override_keys(cfg, overrides)
        _deep_update(cfg, copy.deepcopy(overrides))
    validate_active_model_config(cfg)
    cfg.setdefault("edges_build", copy.deepcopy(base_cfg.get("edges", {})))       # node upgrade cap, tier assets
    # Build-time siting settings that the evaluator and runner also need: one source instead of hidden copies.
    candidates_cfg = base_cfg.get("candidates", {})
    cfg.setdefault("state_gate_delay_years_table", {int(k): int(v) for k, v in candidates_cfg.get("state_gate_delay_years", {1: 6, 2: 2, 3: 0}).items()})
    cfg.setdefault("state_gate_class1_blocked", bool(candidates_cfg.get("state_gate_class1_blocked", False)))
    headroom_table = (cfg["edges_build"].get("proxy_capacity") or {}).get("headroom_factor")
    if headroom_table:
        built_case = (cfg["edges_build"].get("proxy_capacity") or {}).get("headroom_case", "central")
        if abs(float(headroom_table[built_case]) - TABLE_HEADROOM_FACTOR) > 1e-12:
            raise ValueError(f"edges.proxy_capacity.headroom_factor[{built_case}] = {headroom_table[built_case]} but the edge table "
                             f"is interpreted at {TABLE_HEADROOM_FACTOR}; rebuild edges or align TABLE_HEADROOM_FACTOR")
    draw = dict(draw or {})
    index = {int(k): float(v) for k, v in (base_cfg.get("price_index") or cfg.get("price_index") or {}).items()}
    if not index:
        raise ValueError("price_index is missing: every money input must be converted to model.cost_basis_year")
    policy = policy.deflated(index, int(cfg.get("cost_basis_year", 2024)))
    designs = list(cfg["designs"])
    delay = int(round(max(float(draw.get("construction_delay_years", cfg.get("construction_delay_years", 0))), 0.0)))
    dparams = ls.design_params(designs, float(cfg["availability"]), delay, price_index=index,
                               basis_year=int(cfg.get("cost_basis_year", 2024)))
    growth = float(draw.get("manufacturing_growth", cfg.get("manufacturing_growth", 0.2)))
    years = range(int(cfg["start_year"]), int(cfg["start_year"]) + int(cfg["decision_years"]) + int(cfg["lookahead_years"]))
    caps = ls.manufacturing_caps(designs, int(cfg["start_year"]), growth, years, cfg.get("manufacturing_limits"),
                                 paths=cfg.get("manufacturing_capacity_path"))
    fcy = ls.first_commercial_years(designs, cfg.get("first_commercial_year"))
    national = cfg.get("national_manufacturing_cap_mwe_per_yr")
    national_cap = ls.interpolate_path(national, years, scale=float(draw.get("national_manufacturing_cap_multiplier", 1.0))) if national else {}
    tail = max(d.construction_years + d.lifetime_years for d in dparams.values())
    horizon = range(int(cfg["start_year"]), int(cfg["start_year"]) + int(cfg["decision_years"]) + int(cfg["lookahead_years"]) + tail)
    fuel = ls.fuel_supply_paths(cfg.get("fuel_supply"), horizon, multiplier=float(draw.get("fuel_supply_multiplier", 1.0)))
    mig = {}
    if migration_cases:
        mig = dict(migration_cases["cases"][cfg.get("migration_case", migration_cases.get("default_case", "M0"))])
        mig["allowed_pairs"] = migration_cases.get("allowed_pairs", "same_iso")
    return ModelParams(cfg=cfg, policy=policy, designs=dparams, caps=caps, first_commercial_year=fcy, draw=draw,
                       migration=mig, root=root, price_index=index, national_cap_mwe=national_cap, fuel_supply=fuel)


def load_yaml(path: Path | str) -> dict:
    return yaml.safe_load(open(path))
