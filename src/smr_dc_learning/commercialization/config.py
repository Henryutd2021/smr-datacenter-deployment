"""Configuration loading, deep merging and validation."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

from smr_dc_learning.commercialization import ROOT

DEFAULT_CONFIG = ROOT / "config" / "commercialization" / "base.yaml"
LENSES = ("market", "platform", "public_min_support")
LEARNING_FORMS = ("component", "two_bucket", "system_lr")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and value and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def nested(dotted: str, value) -> dict:
    """``("a.b.2030", v)`` -> ``{"a": {"b": {2030: v}}}``: digit parts become int keys (year-keyed maps such as national caps)."""
    keys = [int(q) if q.isdigit() else q for q in dotted.split(".")]
    out: dict = {keys[-1]: value}
    for k in reversed(keys[:-1]):
        out = {k: out}
    return out


def parse_set(items: list[str] | None) -> dict:
    """``["a.b=1", "c=x"]`` -> ``{"a": {"b": 1}, "c": "x"}``; values are parsed as YAML."""
    out: dict = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {item!r}")
        out = deep_merge(out, nested(key, yaml.safe_load(raw)))
    return out


OPEN_MAPS = ("manufacturing.national_cap_mwe_per_yr", "cost.tier_multipliers", "wtp.clean_value_usd_per_mwh", "cost.learning.component_rates")
CHOICES = {
    ("demand", "unknown_ba"): ("assign_candidates", "exclude"),
    ("demand", "reference_price_basis"): ("wholesale_plus_adders", "as_built", "retail"),
    ("demand", "eligibility"): ("all", "model_eligible", "evidence_allowed", "smr_candidate"),
    ("delivery", "colo", "pooling"): ("t1_components", "region"),
    ("delivery", "grid", "noniso_pooling"): ("ba", "macro"),
    ("market", "entry_rule"): ("sequential", "batch"),
    ("wtp", "window", "recontract"): ("cyclic", "open"),
    ("demand", "capacity_value_mode"): ("as_built", "uniform"),
    ("cost", "learning", "case"): ("none", "low", "base", "high"),
    ("cost", "learning", "onsite_clock"): ("plant", "module"),
    ("cost", "learning", "system_lr", "clock"): ("plant", "module"),
}


def _check_keys(base: dict, override: dict, path: str = "") -> None:
    for key, value in override.items():
        where = f"{path}.{key}" if path else str(key)
        if key not in base:
            if path in OPEN_MAPS:
                continue                                  # open maps may gain keys (year anchors, tiers, buyer classes)
            raise KeyError(f"unknown config key {where}")
        if isinstance(base[key], dict) and not isinstance(value, dict):
            raise TypeError(f"config key {where} is a mapping; got {type(value).__name__}")
        if base[key] is None and isinstance(value, dict):
            raise TypeError(f"config key {where} takes a value, not a mapping")
        if isinstance(value, dict) and isinstance(base[key], dict) and base[key]:
            _check_keys(base[key], value, where)


def _get(cfg: dict, path: tuple):
    node = cfg
    for k in path:
        node = node[k]
    return node


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _numeric_domains(cfg: dict) -> None:
    """Reject invalid physical quantities before casts can hide fractional counts or zero-length criteria."""
    def finite(node, path=""):
        for key, value in node.items():
            name = f"{path}.{key}" if path else str(key)
            if isinstance(value, dict):
                finite(value, name)
            elif isinstance(value, (float, str)):
                try:
                    numeric = float(value)
                except ValueError:
                    continue
                _require(math.isfinite(numeric), f"{name} must be finite")

    finite(cfg)
    counts = {
        "plant.modules_per_plant": 1, "plant.construction_years": 1,
        "plant.construction_delay_years": 0, "plant.economic_life_years": 1,
        "finance.contract_years": 1, "criterion.consecutive_years": 1,
        "criterion.line_modules_per_year": 1, "manufacturing.modules_per_year_first": 0,
        "solver.threads": 0, "solver.l3_workers": 1,
        "demand.arrival_first_year": 1, "demand.existing_turnover_start_year": 1,
        "wtp.cfe.available_year": 1, "public_support.sunset_year": 1, "finance.standby_dollar_year": 1,
        **{f"horizon.{k}": 1 for k in cfg["horizon"]},
        **{f"wtp.window.{k}": 0 for k in ("early_years", "wait_years", "lock_years")},
    }
    for name, minimum in counts.items():
        value = _get(cfg, tuple(name.split(".")))
        _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    _require(type(cfg["siting"]["earliest_order_year_shift"]) is int, "siting.earliest_order_year_shift must be an integer")
    for name in ("plant.module_mwe", "demand.price_bin_usd_per_mwh", "solver.time_limit_s"):
        _require(float(_get(cfg, tuple(name.split(".")))) > 0, f"{name} must be > 0")
    for name in ("finance.wacc", "manufacturing.growth", "finance.tail_price_factor", "finance.standby_usd_per_kw_yr"):
        _require(float(_get(cfg, tuple(name.split(".")))) >= 0, f"{name} must be >= 0")
    for name in ("plant.availability", "delivery.grid.haircut", "delivery.colo.haircut"):
        _require(0 < float(_get(cfg, tuple(name.split(".")))) <= 1, f"{name} must lie in (0, 1]")
    _require(0 <= float(cfg["solver"]["mip_gap"]) < 1, "solver.mip_gap must lie in [0, 1)")
    caps = cfg["manufacturing"]["national_cap_mwe_per_yr"]
    _require(bool(caps), "manufacturing.national_cap_mwe_per_yr must not be empty")
    for year, value in caps.items():
        name = f"manufacturing.national_cap_mwe_per_yr.{year}"
        _require(type(year) is int and year > 0 and float(value) >= 0, f"{name} needs an integer year and capacity >= 0")


def validate(cfg: dict) -> None:
    _numeric_domains(cfg)
    _require(cfg["lens"] in LENSES, f"lens must be one of {LENSES}, got {cfg['lens']!r}")
    _require(cfg["cost"]["tier"] in cfg["cost"]["tier_multipliers"], f"cost tier {cfg['cost']['tier']!r} not in tier_multipliers")
    _require(all(float(v) > 0 for v in cfg["cost"]["tier_multipliers"].values()), "cost.tier_multipliers must be positive")
    _require(cfg["cost"]["learning"]["form"] in LEARNING_FORMS, f"learning form must be one of {LEARNING_FORMS}")
    for path, allowed in CHOICES.items():
        _require(_get(cfg, path) in allowed, f"{'.'.join(path)} must be one of {allowed}, got {_get(cfg, path)!r}")
    lc = cfg["cost"]["learning"]
    for name, rate in lc.get("component_rates", {}).items():
        _require(isinstance(name, str) and 0.0 <= float(rate) < 1.0,
                 f"cost.learning.component_rates.{name} needs a component name and rate in [0, 1)")
    _require(0.0 <= float(lc["onsite_transfer"]) <= 1.0, "cost.learning.onsite_transfer must lie in [0, 1]")
    for name, v in (("system_lr.learning_rate", lc["system_lr"]["learning_rate"]), ("two_bucket.factory_lr", lc["two_bucket"]["factory_lr"]),
                    ("two_bucket.onsite_lr", lc["two_bucket"]["onsite_lr"]), ("indirect_learning_rate", lc["indirect_learning_rate"]),
                    ("noak_premium_learning_rate", lc["noak_premium_learning_rate"])):
        _require(0.0 <= float(v) < 1.0, f"cost.learning.{name} must lie in [0, 1)")
    _require(0.0 <= float(lc["system_lr"]["floor_share"]) < 1.0, "cost.learning.system_lr.floor_share must lie in [0, 1)")
    for name in ("factory_lr_multiplier", "onsite_lr_multiplier", "background_multiplier"):
        _require(float(lc[name]) >= 0.0, f"cost.learning.{name} must be >= 0")
    if lc["form"] != "component":
        neutral = dict(factory_lr_multiplier=1.0, onsite_lr_multiplier=1.0, case="base", contingency_follows_learning=False,
                       indirect_learning_rate=0.0, noak_premium_learning_rate=0.0, component_rates={})
        if lc["form"] == "system_lr":
            neutral.update(onsite_clock="plant", onsite_transfer=1.0, onsite_index_cap=None)
        bad = sorted(k for k, v in neutral.items() if lc[k] != v)
        _require(not bad, f"cost.learning keys {bad} act only in other learning forms; they must keep their neutral values under {lc['form']}")
    _require(lc["onsite_index_cap"] is None or float(lc["onsite_index_cap"]) >= 1.0, "cost.learning.onsite_index_cap must be null or >= 1")
    bp = lc["breakpoints"]
    _require(float(bp["max_relative_error"]) > 0.0 and float(bp["max_increment_error"]) > 0.0,
             "cost.learning.breakpoints: max_relative_error and max_increment_error must be > 0")
    _require(int(cfg["plant"]["modules_per_plant"]) >= 1, "plant.modules_per_plant must be >= 1")
    _require(0.0 <= float(cfg["plant"]["min_fill"]) < 1.0, "plant.min_fill must lie in [0, 1)")
    h = cfg["horizon"]
    _require(h["base_year"] <= h["first_order_year"] <= h["last_order_year"] <= h["last_demand_year"],
             "horizon years must satisfy base <= first_order <= last_order <= last_demand")
    _require(0.0 <= float(cfg["finance"]["max_merchant_share"]) <= 1.0, "finance.max_merchant_share must lie in [0, 1]")
    from smr_dc_learning.integrated.finance import SPEND_PROFILES
    _require(cfg["finance"]["spend_profile"] in SPEND_PROFILES, f"finance.spend_profile must be one of {SPEND_PROFILES}")
    w = cfg["wtp"]["window"]
    _require(all(isinstance(w[k], int) and w[k] >= 0 for k in ("early_years", "wait_years", "lock_years")),
             "wtp.window early/wait/lock years must be non-negative integers")
    _require(w["recontract"] == "open" or w["wait_years"] + w["lock_years"] >= 1,
             "wtp.window.recontract cyclic needs wait_years + lock_years >= 1 (the re-tender cycle length)")
    _require(isinstance(w["extend_years"], int) and w["extend_years"] >= 0
             and (w["recontract"] == "open" or w["extend_years"] == 0 or w["extend_years"] < w["lock_years"]),
             "wtp.window.extend_years must be a non-negative integer below lock_years under cyclic recontracting "
             "(an extended window may not reach the next opening)")
    _require(float(cfg["siting"]["slot_multiplier"]) > 0.0, "siting.slot_multiplier must be positive")
    _require(0.0 <= float(cfg["demand"]["unannounced_share"]) <= 1.0 and 0.0 <= float(cfg["demand"]["existing_turnover_per_year"]) <= 1.0,
             "demand shares must lie in [0, 1]")
    _require(0.0 <= float(cfg["demand"]["colocation_share_multiplier"]) <= 1.0,
             "demand.colocation_share_multiplier must lie in [0, 1]: a private-wire pool cannot contract more than its own load")
    _require(float(cfg["demand"]["reference_delivery_adder_usd_per_mwh"]) >= 0.0 and float(cfg["delivery"]["colo"]["bypass_value_usd_per_mwh"]) >= 0.0,
             "demand.reference_delivery_adder_usd_per_mwh and delivery.colo.bypass_value_usd_per_mwh must be >= 0")
    basis = cfg["demand"]["reference_price_basis"]
    _require(not (basis == "retail" and cfg["demand"]["capacity_value_mode"] == "uniform"),
             "demand.capacity_value_mode uniform needs a wholesale-equivalent reference: retail tariffs carry their own capacity cost")
    _require(float(cfg["delivery"]["colo"]["bypass_value_usd_per_mwh"]) == 0.0 or basis == "wholesale_plus_adders",
             "delivery.colo.bypass_value_usd_per_mwh > 0 needs demand.reference_price_basis wholesale_plus_adders: retail "
             "references already include the wires charges a private wire avoids")
    _require(not (cfg["delivery"]["grid"]["noniso_pooling"] == "macro" and cfg["demand"]["unknown_ba"] == "exclude"),
             "demand.unknown_ba exclude needs delivery.grid.noniso_pooling ba: macro pools non-ISO regions before the BA step, "
             "so unknown-BA load has no ':UNKNOWN' key left to exclude")
    _require(isinstance(cfg["solver"]["l3_workers"], int) and cfg["solver"]["l3_workers"] >= 1, "solver.l3_workers must be an integer >= 1")
    if cfg["lens"] == "public_min_support":
        ts, crit = int(cfg["public_support"]["sunset_year"]), cfg["criterion"]
        _require(int(h["first_order_year"]) <= ts <= int(h["last_order_year"]) - int(crit["consecutive_years"]),
                 "public_support.sunset_year must lie in [first_order_year, last_order_year - criterion.consecutive_years] "
                 "so that a criterion window fits after it")
        from smr_dc_learning.commercialization.policy import check_l3_policy
        check_l3_policy(ROOT, cfg)                        # from the policy table, before any input is read


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    if overrides:
        _check_keys(cfg, overrides)
        cfg = deep_merge(cfg, overrides)
    validate(cfg)
    return cfg
