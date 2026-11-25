"""Run the whole 25d post-processing chain in dependency order (read-only on the runs; no solves).

  1  make_views.py                       views/ (per-batch views of the 25d stages)
  2  summarize_main.py                   analysis/main_analysis/
  3  verify_batches.py                   analysis/final_verification.json (stages 1-3)
     stage4_check.py                     analysis/stage4_verification.json (stage 4)
  4  derive_min_support.py --overwrite   views/min_support_derivation/
  5  export_l3.py --overwrite --refinements   analysis/l3_analysis/ (with the refine_l3/ cells that have finished)
  6  collect_diagnostics.py <set>        analysis/diagnostics_{complete_plans,fixed,min_support,new_cases,stage4}/
  7  analyze_strata.py                   analysis/diagnostics_complete_plans/analysis_*.csv
  8  analyze_fixed_manufacturing.py,
     plot_fixed_manufacturing.py         (figures only; finalize lists them),
     finalize_fixed_manufacturing.py,
     analyze_collected.py                analysis/fixed_manufacturing/, analysis/diagnostics_fixed/
  9  summarize_support.py --overwrite    analysis/min_support_analysis/
 10  analyze_learning_mechanism.py       analysis/learning/ (repo script; skipped when present)
 11  analyze_new_cases.py                analysis/new_cases/
 12  build_evidence.py                   report/ (data.json, cases.csv, source_manifest.json, data_validation.json)

The steps check first that the current code is accepted as the batch code (code_check.py: model_fingerprints.json
must match the current src/, config/, scripts/, siting/config/ and inputs; rerun model_fingerprints.py after changing
any of them). Each step logs to analysis/logs/<step>.log; a failed step skips the steps that need it and the run ends
with analysis/postprocess_status.json. The collectors and analyze_fixed_manufacturing refuse to overwrite their
folders, so an existing folder is first moved to analysis/_superseded/<start time>/ (never deleted); the other steps
rewrite their outputs in place (the L3 and support steps are passed --overwrite). No step writes into the stage
directories. The views are rebuilt in place. Do not run while the driver is still running a stage the step reads.
The collector uses 16 processes once the driver has finished and 2 while it still runs, unless --workers is given.

After each step, absolute paths inside the repository are rewritten as repository-relative paths in the text files of
analysis/, report/ and views/min_support_derivation/ (relativize()), so the outputs are the same on every machine and
the hashes later steps record are those of the rewritten files; the scripts resolve recorded paths with layout.at.

Usage: python run_postprocess.py [--only STEP[,STEP...]] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout import ANALYSIS, REPORT, ROOT, RUN, VIEWS, rel  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           POLARS_MAX_THREADS="1")
# steps whose scripts refuse an existing output folder -> that folder
FRESH = {**{f"diagnostics_{s}": ANALYSIS / f"diagnostics_{s}" for s in ("complete_plans", "fixed", "min_support", "new_cases", "stage4", "stage4_l3")},
         "analyze_fixed_manufacturing": ANALYSIS / "fixed_manufacturing"}


TEXT = {".json", ".jsonl", ".csv", ".md", ".log", ".txt", ".yaml"}


def driver_running() -> bool:
    return subprocess.run(["pgrep", "-f", f"{RUN.name}/run_all.py"], capture_output=True).returncode == 0


def relativize(folders) -> int:
    """Rewrite absolute paths inside the repository root as repository-relative paths ("<root>/x" -> "x", "<root>" ->
    ".") in the text files under folders; returns the number of files rewritten."""
    root = str(ROOT)
    bare = re.compile(re.escape(root) + r"""(?=["',;)\]\s]|$)""")
    n = 0
    for folder in folders:
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = [d for d in dirnames if d != "_superseded"]
            for name in filenames:
                path = Path(dirpath) / name
                if path.suffix not in TEXT or path.is_symlink():
                    continue
                text = path.read_text()
                if root not in text:
                    continue
                new = bare.sub(".", text.replace(root + "/", ""))
                if new != text:
                    path.write_text(new)
                    n += 1
    return n


def steps(workers: int) -> list[tuple[str, list[str], list[str]]]:
    """(name, command, names of the steps it needs)."""
    p = lambda f: str(HERE / f)  # noqa: E731
    return [
        ("make_views", [PY, p("make_views.py")], []),
        ("summarize_main", [PY, p("summarize_main.py")], ["make_views"]),
        ("verify_batches", [PY, p("verify_batches.py")], ["make_views"]),
        ("stage4_check", [PY, p("stage4_check.py")], ["make_views"]),
        ("derive_min_support", [PY, p("derive_min_support.py"), "--overwrite"], ["make_views"]),
        ("export_l3", [PY, p("export_l3.py"), "--overwrite", "--refinements"], ["derive_min_support"]),
        ("diagnostics_complete_plans", [PY, p("collect_diagnostics.py"), "complete_plans", "--workers", str(workers)], ["make_views"]),
        ("diagnostics_fixed", [PY, p("collect_diagnostics.py"), "fixed", "--workers", str(workers)], ["make_views"]),
        ("diagnostics_min_support", [PY, p("collect_diagnostics.py"), "min_support", "--workers", str(workers)], ["make_views"]),
        ("diagnostics_new_cases", [PY, p("collect_diagnostics.py"), "new_cases", "--workers", str(workers)], ["make_views"]),
        ("diagnostics_stage4", [PY, p("collect_diagnostics.py"), "stage4", "--workers", str(workers)], ["make_views"]),
        ("diagnostics_stage4_l3", [PY, p("collect_diagnostics.py"), "stage4_l3", "--workers", str(workers)], ["stage4_check"]),
        ("analyze_strata", [PY, p("analyze_strata.py"), "--dir", str(ANALYSIS / "diagnostics_complete_plans")], ["diagnostics_complete_plans"]),
        ("analyze_fixed_manufacturing", [PY, p("analyze_fixed_manufacturing.py")], ["make_views"]),
        ("plot_fixed_manufacturing", [PY, p("plot_fixed_manufacturing.py")], ["analyze_fixed_manufacturing"]),
        ("finalize_fixed_manufacturing", [PY, p("finalize_fixed_manufacturing.py")], ["analyze_fixed_manufacturing"]),
        ("analyze_collected", [PY, p("analyze_collected.py")], ["diagnostics_fixed", "analyze_fixed_manufacturing"]),
        ("summarize_support", [PY, p("summarize_support.py"), "--overwrite"], ["derive_min_support", "diagnostics_min_support", "diagnostics_complete_plans"]),
        ("learning", [PY, str(ROOT / "scripts/analyze_learning_mechanism.py"), "--out-dir", str(ANALYSIS / "learning")], []),
        ("new_cases", [PY, p("analyze_new_cases.py")], ["make_views"]),
        ("build_evidence", [PY, p("build_evidence.py")], ["summarize_main", "verify_batches", "export_l3", "analyze_strata",
                                                          "finalize_fixed_manufacturing", "summarize_support", "learning", "new_cases"]),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated step names (their prerequisites are assumed done)")
    ap.add_argument("--workers", type=int, help="processes for the diagnostics collector (default 16, or 2 while the driver runs)")
    args = ap.parse_args()
    running = driver_running()
    if running or not (RUN / "driver_status.json").exists():
        print("WARNING: the 25d driver has not finished; views of unfinished stages are skipped")
    workers = args.workers or (2 if running else 16)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    logs = ANALYSIS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    status: dict = {}
    for name, cmd, needs in steps(workers):
        if only and name not in only:
            continue
        if name == "learning" and (ANALYSIS / "learning" / "run_meta.json").exists():
            status[name] = dict(result="kept", note="analysis/learning already present")
            continue
        blocked = [n for n in needs if (not only or n in only) and status.get(n, {}).get("result") not in ("ok", "kept")]
        if blocked:
            status[name] = dict(result="skipped", blocked_by=blocked)
            print(f"skip {name}: needs {blocked}")
            continue
        moved = None
        if name in FRESH and FRESH[name].exists():
            moved = ANALYSIS / "_superseded" / stamp / FRESH[name].name
            moved.parent.mkdir(parents=True, exist_ok=True)
            FRESH[name].rename(moved)
        t0 = time.time()
        with open(logs / f"{name}.log", "w") as fh:
            rc = subprocess.call(cmd, cwd=HERE, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
        tail = (logs / f"{name}.log").read_text().splitlines()[-3:]
        waiting = any(line.startswith("WAIT") for line in tail)
        rewritten = relativize([ANALYSIS, REPORT, VIEWS / "min_support_derivation"])
        tail = [line.replace(str(ROOT) + "/", "") for line in tail]
        status[name] = dict(result="ok" if rc == 0 and not waiting else "waiting" if waiting else "failed", exit=rc,
                            wall_s=round(time.time() - t0, 1), log=rel(logs / f"{name}.log"), tail=tail,
                            superseded=rel(moved) if moved else None, files_relativized=rewritten)
        print(f"{name}: {status[name]['result']} ({status[name]['wall_s']} s)")
    out = ANALYSIS / "postprocess_status.json"
    if only and out.exists():   # a partial rerun updates the earlier record instead of replacing it
        status = {**json.loads(out.read_text())["steps"], **status}
    out.write_text(json.dumps(dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), views=rel(VIEWS), workers=workers,
                                   steps=status), indent=1))
    print(f"status -> {out}")


if __name__ == "__main__":
    main()
