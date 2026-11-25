"""Run one scenario end to end and write its outputs."""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smr_dc_learning.commercialization import assemble, criteria, market, model, results
from smr_dc_learning.commercialization.provenance import (
    ambient_solver_config,
    environment,
    execution_identity,
)
from smr_dc_learning.integrated import solver as isolver

PROVENANCE_PATHS = ("src", "config", "scripts")      # git_dirty looks only at what changes a result


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip("\n")
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_state(root: Path) -> dict:
    """Commit, dirty flag and dirty paths of PROVENANCE_PATHS; when dirty, git_diff_sha256 of their diff against HEAD
    (untracked files are listed but not hashed)."""
    snapshot = Path(root) / "source_snapshot.json"
    if snapshot.is_file():
        record = json.loads(snapshot.read_text())
        expected = record["identity"]
        if execution_identity(Path(root), expected["configs"])["sha256"] != expected["sha256"]:
            raise ValueError("source snapshot changed: code, configuration, inputs or environment differ from its manifest")
        return dict(record["source_git"], code_snapshot=str(Path(root).resolve()),
                    snapshot_identity_sha256=record["execution_identity_sha256"])
    dirty = _git(root, "status", "--porcelain", "--", *PROVENANCE_PATHS)
    out = dict(git_commit=_git(root, "rev-parse", "HEAD"), git_dirty=bool(dirty), git_dirty_paths=[line[3:] for line in dirty.splitlines()])
    if dirty:
        out["git_diff_sha256"] = hashlib.sha256(_git(root, "diff", "HEAD", "--", *PROVENANCE_PATHS).encode()).hexdigest()
    return out


def _gurobi_version() -> str | None:
    try:
        import gurobipy as gp
        return ".".join(map(str, gp.gurobi.version()))
    except ImportError:
        return None


def run_metadata(root: Path, cfg: dict, inputs, *, wall_s: float, policy: str | None = None, **extra) -> dict:
    """run_meta.json of one run or frontier cell: git state (git_state), the input data hashes (inputs.hashes: the input data
    is not in git), solver settings and versions, wall time, lens and policy, creation time, and ``extra``."""
    s = cfg["solver"]
    return dict(**git_state(root), input_hashes=dict(inputs.hashes), gurobi_version=_gurobi_version(), environment=environment(), threads=int(s["threads"]),
                ambient_solver_config=ambient_solver_config(),
                physical_cores=isolver.physical_cores(), solver_settings=dict(s), wall_s=float(wall_s), lens=cfg["lens"],
                policy=policy or cfg["policy"]["case"], created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **extra)


def model_fingerprint(data, cfg: dict) -> str:
    """sha256 (16 hex digits) of everything a solve reads: every ModelData field but meta (frames with their columns and
    dtypes, the learning breakpoints, the criterion, caps and capital factors) and the lens, solver and market settings.
    Equal fingerprints mean the same MILP, hence the same solution; summary fields computed from the configuration, such
    as wtp_policy_uplift_usd_per_mwh, can still differ. experiments_meta.json records runs that share one (duplicate_models)."""
    h = hashlib.sha256()
    for f in dataclasses.fields(data):
        if f.name == "meta":
            continue
        v = getattr(data, f.name)
        h.update(f.name.encode())
        if isinstance(v, pd.DataFrame):
            h.update(json.dumps([list(map(str, v.columns)), list(map(str, v.dtypes))]).encode())
            if len(v):
                h.update(pd.util.hash_pandas_object(v.reset_index(drop=True), index=False).to_numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(np.ascontiguousarray(v, dtype=float).tobytes())
        else:
            h.update(json.dumps(dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v, sort_keys=True, default=str).encode())
    h.update(json.dumps(dict(lens=cfg["lens"], solver=cfg["solver"], market=cfg["market"]), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _record(sol, objective: str) -> dict:
    """Compact record of one L3 solve: its stage-1 value, bound and status, its overall status (npv_status: stage 2 and
    every window start included), its plan's window start, ledger NPV and idle plants, the window starts that could
    still beat its plan, and its wall time."""
    value, bound, status = (sol.meta.get(k) for k in model.STAGE1_KEYS[objective][:3])
    return dict(value_usd=value, lower_bound_usd=bound, status=status, npv_status=sol.status, window_start=sol.meta.get("window_start"),
                ledger_npv_usd=sol.meta.get("ledger_npv_usd"), idle_plants=sol.meta.get("idle_plants"),
                unresolved_starts=sol.meta.get("unresolved_starts"), wall_s=sol.wall_s)


def _zero_gap_bound(sol) -> float | None:
    """Upper bound on the NPV of every L3 plan from a decomposed min_postsunset_gap solve: the largest stage-2 bound of the
    window starts that can still reach a zero gap (neither infeasible nor cut off, stage-1 bound within
    results.ZERO_GAP_TOL_USD); None when one of them has no bound."""
    bounds = [r.get("bound_usd") for r in (sol.meta.get("window_starts") or {}).values()
              if r["status"] not in ("infeasible", "cutoff") and (r.get("postsunset_gap_lower_bound_usd") or 0.0) <= results.ZERO_GAP_TOL_USD]
    return max(bounds) if bounds and None not in bounds else None


def solve_public_min_support(data, kw: dict, *, workers: int = 1) -> tuple:
    """Lens L3, elastic first. The main solve is the decomposed min_postsunset_gap
    (model.solve_public_min_support with ``workers`` processes): stage 1 the smallest post-sunset gap, stage 2 the largest
    NPV at that gap. A gap within results.ZERO_GAP_TOL_USD meets every L3 constraint, so its plan and NPV are the L3 plan
    (bound: _zero_gap_bound), and the no-recovery minimum support (min_presunset_support, with a sunset year) follows.
    Otherwise L3 has no plan: infeasible when stage 1 is proven (optimal or infeasible) or its bound exceeds the
    tolerance, else unresolved with the gap solve's status; the gap solve is then the companion postsunset_gap and, when it
    found a plan, the gap without any pre-sunset support (min_postsunset_gap_unsupported) follows. meta["l3_solves"] holds
    a record of every solve (_record) and wall_s sums them. Returns the L3 solution and the companions ({name: Solution})."""
    def l3(objective: str):
        return model.solve_public_min_support(data, objective=objective, workers=workers, **kw)
    tol = results.ZERO_GAP_TOL_USD
    gap_sol = l3("min_postsunset_gap")
    solves, companions = {"postsunset_gap": _record(gap_sol, "min_postsunset_gap")}, {}
    gap, lb, status1 = (solves["postsunset_gap"][k] for k in ("value_usd", "lower_bound_usd", "status"))
    if gap is not None and float(gap) <= tol:
        bound = _zero_gap_bound(gap_sol)
        sol = dataclasses.replace(gap_sol, bound_usd=bound, mip_gap=model._relgap(gap_sol.objective_usd, bound))
        objectives = ["min_presunset_support"] if data.criterion.sunset_year is not None else []
    else:
        infeasible = status1 in ("optimal", "infeasible") or (lb is not None and float(lb) > tol)
        empty = {f: getattr(gap_sol, f).iloc[:0] for f in ("plants", "contracts", "merchant", "learning", "cohorts")}
        sol = dataclasses.replace(gap_sol, status="infeasible" if infeasible else gap_sol.status, objective_usd=None,
                                  bound_usd=None if infeasible else _zero_gap_bound(gap_sol), mip_gap=None, meta={}, **empty)
        companions["postsunset_gap"] = gap_sol
        objectives = ["min_postsunset_gap_unsupported"] if gap is not None else []
    for objective in objectives:
        name = model.COMPANIONS[objective]
        companions[name] = other = l3(objective)
        solves[name] = _record(other, objective)
    sol.meta = dict(sol.meta, l3_solves=solves)
    sol.wall_s = sum(float(r["wall_s"]) for r in solves.values())
    return sol, companions


def solver_kw(cfg: dict) -> dict:
    """The run's solver settings as solve keywords (threads, mip_gap, time_limit)."""
    s = cfg["solver"]
    return dict(threads=int(s["threads"]), mip_gap=float(s["mip_gap"]), time_limit=float(s["time_limit_s"]))


def solve(data, cfg: dict) -> tuple:
    """The lens's solution and its companion solves ({name: Solution}, written as <name>_plants.csv and <name>_cohorts.csv)."""
    s, kw = cfg["solver"], solver_kw(cfg)
    if cfg["lens"] == "market":
        return market.solve_market(data, entry_rule=cfg["market"]["entry_rule"], **kw), {}
    if cfg["lens"] == "public_min_support":
        return solve_public_min_support(data, kw, workers=int(s["l3_workers"]))
    return model.solve_platform(data, lens=cfg["lens"], **kw), {}


def run(root: Path, cfg: dict, out_dir: Path, *, inputs=None) -> dict:
    """One scenario: build, solve, ledgers, summary and outputs: the solution tables, cash flows, funnel,
    segments, timing table, the private-wire pool tables (results.colo_tables), the L3 companions' plants and cohorts,
    summary.json (with model_fingerprint), config.yaml and run_meta.json."""
    t0 = time.perf_counter()
    if (Path(root) / "source_snapshot.json").is_file():
        git_state(root)  # verify the captured contents before a standalone solve, as the batch entry point does
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, ctx = assemble.build(root, cfg, inputs)
    fingerprint = model_fingerprint(data, cfg)
    sol, companions = solve(data, cfg)
    # a cash ledger needs a whole plan: none after a failed market year, which leaves only the years before it; without
    # one cash_flows.csv keeps the ledger's columns, empty, and the takeoff solves are skipped (the summary reports no
    # takeoff without a whole plan)
    ok = results.whole_plan(sol)
    crit = criteria.evaluate(sol, data, ctx.supported, solver_kw=solver_kw(cfg), takeoff=ok)
    cash = results.cash_flows(sol, data, ctx) if ok else pd.DataFrame(columns=results.LEDGER_COLUMNS)
    fun = results.funnel(ctx, data, sol)
    summ = results.summary(sol, data, ctx, crit, cash, fun)
    summ["model_fingerprint"] = fingerprint
    for name, frame in (("plants", sol.plants), ("contracts", sol.contracts), ("merchant", sol.merchant), ("learning", sol.learning),
                        ("cohorts", sol.cohorts), ("cash_flows", cash), ("funnel", fun), ("segments", ctx.segments),
                        ("timing", results.timing_table(data)), *results.colo_tables(ctx).items()):
        frame.to_csv(out / f"{name}.csv", index=False)
    for name, other in companions.items():
        other.plants.to_csv(out / f"{name}_plants.csv", index=False)
        other.cohorts.to_csv(out / f"{name}_cohorts.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = run_metadata(root, cfg, ctx.inputs, wall_s=time.perf_counter() - t0, policy=ctx.policy.case_id, model_fingerprint=fingerprint)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return summ
