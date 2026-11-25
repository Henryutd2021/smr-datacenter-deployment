"""Targeted refinement of one unclosed 25d L3 frontier cell (stage1_l3/<cell>), read-only on the stage directory.

The production bisection (frontier.required_uplift) stopped at a probe u* whose window starts U stayed undecided after
120 s and a 480 s retry; every other start was proven infeasible at u*, the lower end ``below`` was proven infeasible at
every start and the upper end ``required`` feasible. This script continues that bisection inside (below, required]:

  * the first probe is u* itself, re-solving only U (the other starts' infeasibility at the same uplift is inherited);
    later midpoints solve every window start;
  * each solve uses the cell's own production settings (Threads 1, MIPGap 1e-3, SolutionLimit 1, lens
    public_min_support at one window start) with a longer time limit: --t1 first, then --t2 for the starts still open;
  * a probe is met when one start has a plan, not met when every start is proven infeasible, undecided otherwise (the
    bisection then stops with the bracket settled so far, as production does);
  * the cell's model fingerprint at uplift 0 must equal the original run's before any solve.

Starts are solved latest first in a pool of --workers single-thread processes; a feasible start cancels the starts not
yet begun. Outputs in refine_l3/<cell>/: run_meta.json, window_solves.csv, probes.csv, bracket.json (atomic rewrites).

Usage: python refine_cell.py CELL --workers N [--t1 1200] [--t2 4800] [--budget-h 12]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pkgutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]   # this file: studies/rerun_25d_2026-10-22/refine_l3/refine_cell.py
RUN = Path(os.environ.get("SMR_25D_RUN", ROOT / "results/rerun_25d_2026-10-22"))
STAGE = RUN / "stage1_l3"
OUT_ROOT = RUN / "refine_l3"
TOL = 2.0                      # the production frontier tolerance (bracket_proven: required - below <= 2)
PACKAGES = ("smr_dc_learning.commercialization", "smr_dc_learning.integrated")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def eager_import() -> list[str]:
    """Import every module the solve path could load lazily, so that later edits of src/ cannot reach a running cell."""
    failed = []
    for name in PACKAGES:
        pkg = importlib.import_module(name)
        for info in pkgutil.walk_packages(pkg.__path__, name + "."):
            try:
                importlib.import_module(info.name)
            except Exception as exc:  # noqa: BLE001  (recorded, not fatal: such a module is not on the solve path)
                failed.append(f"{info.name}: {type(exc).__name__}")
    return failed


# ----------------------------------------------------------------------------------------------------------- workers
_W: dict = {}


def _init(cfg_text: str, cancel) -> None:
    eager_import()
    from smr_dc_learning.commercialization import ROOT
    from smr_dc_learning.commercialization.inputs import load_inputs
    _W.update(cfg=yaml.safe_load(cfg_text), cancel=cancel, data={})
    _W["inputs"] = load_inputs(ROOT, _W["cfg"])


def _data(uplift: float):
    from smr_dc_learning.commercialization import ROOT, assemble
    if uplift not in _W["data"]:
        _W["data"].clear()                                   # one uplift at a time per cell
        cfg = copy.deepcopy(_W["cfg"])
        cfg["wtp"]["uplift_usd_per_mwh"] = float(uplift)
        _W["data"][uplift] = (assemble.build(ROOT, cfg, _W["inputs"])[0], cfg)
    return _W["data"][uplift]


def _solve(uplift: float, start: int, time_limit: float, token: int) -> dict:
    from smr_dc_learning.commercialization import model, runner
    rec = dict(uplift=uplift, window_start=start, time_limit_s=time_limit, started_utc=now())
    if _W["cancel"].value == token:                          # a start of this probe already has a plan
        return dict(rec, met=None, status="skipped", wall_s=0.0)
    data, cfg = _data(uplift)
    kw = dict(runner.solver_kw(cfg), time_limit=float(time_limit))
    sol = model.solve_platform(data, lens="public_min_support", window_start=int(start), solution_limit=1, **kw)
    met = True if sol.objective_usd is not None else False if sol.status == "infeasible" else None
    return dict(rec, met=met, status=sol.status, wall_s=float(sol.wall_s), npv_usd=sol.objective_usd,
                bound_usd=sol.bound_usd, gap=sol.mip_gap, solver_kw=json.dumps(kw), fingerprint=runner.model_fingerprint(data, cfg),
                finished_utc=now())


# -------------------------------------------------------------------------------------------------------------- main
def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell")
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--t1", type=float, default=1200.0, help="first time limit per window solve, s (production 120)")
    ap.add_argument("--t2", type=float, default=4800.0, help="retry time limit for starts still open, s (production 480)")
    ap.add_argument("--budget-h", type=float, default=12.0, help="no new pass starts after this many hours")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT, help="for smoke tests only")
    args = ap.parse_args()
    t0 = time.monotonic()
    deadline = t0 + args.budget_h * 3600.0
    src, out = STAGE / args.cell, args.out_root / args.cell
    out.mkdir(parents=True, exist_ok=False)
    failed_imports = eager_import()

    from smr_dc_learning.commercialization import ROOT, assemble, model, provenance, runner
    from smr_dc_learning.commercialization.inputs import load_inputs

    cfg_text = (src / "config.yaml").read_text()
    cfg = yaml.safe_load(cfg_text)
    orig = json.loads((src / "run_meta.json").read_text())["result"]
    probes = pd.read_csv(src / "probes.csv", dtype={"undecided_starts": str})
    assert cfg["lens"] == "public_min_support" and cfg["solver"]["threads"] == 1, cfg["solver"]
    assert not orig["bracket_proven"] and orig["n_undecided"] == 1, orig
    lo, hi, ustar = float(orig["uplift_below_usd_per_mwh"]), float(orig["required_uplift_usd_per_mwh"]), float(orig["undecided_at"])
    row = probes.loc[probes.uplift.eq(ustar)].iloc[0]
    assert pd.isna(row.met) and lo < ustar < hi
    pending = sorted((int(s) for s in str(row.undecided_starts).split(",")), reverse=True)

    inputs = load_inputs(ROOT, cfg)
    base, _ = assemble.build(ROOT, cfg, inputs)
    fp = runner.model_fingerprint(base, cfg)
    assert fp == orig["model_fingerprint"], f"fingerprint {fp} != original {orig['model_fingerprint']}"
    starts = sorted(model.window_starts(base), reverse=True)
    del base

    meta = dict(status="running", cell=args.cell, created_utc=now(), script=str(Path(__file__).resolve()),
                script_sha256=provenance.file_hash(Path(__file__).resolve()), executable=sys.executable,
                git_head=git("rev-parse", "HEAD"), git_status_code=git("status", "--porcelain", "--", "src", "config"),
                execution_identity=provenance.execution_identity(ROOT, [cfg]), failed_eager_imports=failed_imports,
                source=dict(dir=str(src), result=orig, config_sha256=provenance.file_hash(src / "config.yaml"),
                            probes_sha256=provenance.file_hash(src / "probes.csv")),
                model_fingerprint_uplift0=fp, fingerprint_matches_original=True, window_starts=starts,
                settings=dict(workers=args.workers, threads_per_solve=1, t1_s=args.t1, t2_s=args.t2, budget_h=args.budget_h,
                              tol=TOL, numerics="cell's production solver settings; only the time limit is raised",
                              inheritance="at u* the starts other than the original undecided ones keep their proven "
                                          "infeasibility at the same uplift; no inheritance across uplifts"),
                start_bracket=dict(below=lo, required=hi, undecided_at=ustar, undecided_starts=pending))
    write_json(out / "run_meta.json", meta)

    ctx = mp.get_context("spawn")
    cancel = ctx.Value("i", -1)
    solves, trail, stray = [], [], []                        # stray: solves still running when their probe was settled

    def log(rec: dict, late: bool = False) -> None:
        solves.append(dict(rec, late=late))
        pd.DataFrame(solves).to_csv(out / "window_solves.csv", index=False)
        print(json.dumps(dict(event="solve", late=late, **{k: rec.get(k) for k in ("uplift", "window_start", "met", "status", "wall_s")})), flush=True)

    def run_pass(uplift: float, todo: list[int], limit: float, token: int) -> list[dict]:
        """Solve ``todo`` at ``uplift``; returns at the first plan (the starts not begun are skipped, the running ones
        finish in the background and are logged as late) or when every start has an answer."""
        cancel.value = -1
        jobs = [pool.apply_async(_solve, (uplift, s, limit, token)) for s in todo]
        done: list[dict] = []
        while jobs:
            for j in [j for j in stray if j.ready()]:
                stray.remove(j)
                log(j.get(), late=True)
            for j in [j for j in jobs if j.ready()]:
                jobs.remove(j)
                rec = j.get()
                done.append(rec)
                log(rec)
                if rec["met"] is True:
                    cancel.value = token
                    stray.extend(jobs)
                    return done
            time.sleep(2)
        return done

    token = 0
    with ctx.Pool(args.workers, initializer=_init, initargs=(cfg_text, cancel)) as pool:
        uplift, todo = ustar, pending
        while hi - lo > TOL:
            if time.monotonic() > deadline:
                trail.append(dict(uplift=uplift, met=None, status="budget", requested_starts=",".join(map(str, todo))))
                break
            token += 1
            p0 = time.monotonic()
            first = run_pass(uplift, todo, min(args.t1, max(60.0, deadline - time.monotonic())), token)
            met = True if any(r["met"] is True for r in first) else None
            open_ = [r["window_start"] for r in first if r["met"] is None and r["status"] != "skipped"]
            retried = False
            if met is None and open_ and time.monotonic() < deadline:
                token += 1
                retried = True
                again = run_pass(uplift, open_, min(args.t2, max(60.0, deadline - time.monotonic())), token)
                met = True if any(r["met"] is True for r in again) else None
                open_ = [r["window_start"] for r in again if r["met"] is None and r["status"] != "skipped"]
            if met is None and not open_:
                met = False                                   # every requested start proven infeasible (the rest inherited)
            trail.append(dict(uplift=uplift, met=met, requested_starts=",".join(map(str, todo)),
                              undecided_starts=",".join(map(str, open_)) if met is None else "",
                              wall_s=time.monotonic() - p0, decided_by=("retry" if retried else "first") if met is not None else "undecided"))
            pd.DataFrame(trail).to_csv(out / "probes.csv", index=False)
            if met is None:
                break                                         # production rule: an undecided probe stops the bisection
            if met:
                hi = uplift
            else:
                lo = uplift
            bracket = dict(below=lo, required=hi, width=hi - lo, proven=hi - lo <= TOL, updated_utc=now())
            write_json(out / "bracket.json", dict(status="running", **bracket))
            uplift, todo = 0.5 * (lo + hi), starts
    proven = hi - lo <= TOL
    result = dict(status="completed" if proven else "stopped_undecided" if trail and trail[-1]["met"] is None else "budget",
                  uplift_below_usd_per_mwh=lo, required_uplift_usd_per_mwh=hi, bracket_width_usd_per_mwh=hi - lo,
                  bracket_proven=proven, lower_bound_proven_infeasible=True, upper_bound_proven_feasible=True,
                  original_bracket=[float(orig["uplift_below_usd_per_mwh"]), float(orig["required_uplift_usd_per_mwh"])],
                  n_probes=len(trail), n_window_solves=sum(1 for r in solves if r["status"] != "skipped"),
                  n_stray_unlogged=sum(1 for j in stray if not j.ready()),
                  wall_s=time.monotonic() - t0, updated_utc=now())
    write_json(out / "bracket.json", result)
    pd.DataFrame(trail).to_csv(out / "probes.csv", index=False)
    meta.update(status=result["status"], finished_utc=now(), result=result,
                source_unchanged=provenance.file_hash(src / "probes.csv") == meta["source"]["probes_sha256"])
    write_json(out / "run_meta.json", meta)
    print(json.dumps(dict(event="done", **result)), flush=True)


if __name__ == "__main__":
    main()
