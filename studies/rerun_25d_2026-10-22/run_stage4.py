"""Stage 4 of the 25d rerun (launched 2026-10-22 after the batch): scenarios_stage4.yaml in two sequential batches.

  stage4_fixed  new_a2_window_extend (2), new_b2_slots_relaxed (2), new_b3_slots_halved (2), diag_p4_no_colo (2)  --workers 8
  stage4_l3     l3_min_support_long (4), new_d_l3_ten_year_long (1); 1800 s per solve, l3_workers 6            --workers 5

The batches run from the commit that added wtp.window.extend_years and siting.slot_multiplier (both no-ops at their
defaults: the model fingerprints of the 25d runs are unchanged). The L3 refinement of refine_l3/ runs alongside; the two
batches together stay within the 64 physical cores with it. Writes stage4.log and stage4_status.json.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # this file: studies/rerun_25d_2026-10-22/run_stage4.py
OUT = ROOT / "results/rerun_25d_2026-10-22"
PY = ROOT / ".venv/bin/python"
SCRIPT = ROOT / "scripts/run_commercialization_experiments.py"
SCENARIOS = Path(__file__).resolve().parent / "scenarios_stage4.yaml"   # the published stage 4 ran the copy in OUT (same content)
STAGES = [("stage4_fixed", ["new_a2_window_extend", "new_b2_slots_relaxed", "new_b3_slots_halved", "diag_p4_no_colo"], 8),
          ("stage4_l3", ["l3_min_support_long", "new_d_l3_ten_year_long"], 5)]


def log(msg: str) -> None:
    with open(OUT / "stage4.log", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def main() -> None:
    status = {}
    log("stage 4 started")
    for stage, experiments, workers in STAGES:
        cmd = [str(PY), str(SCRIPT), *experiments, "--scenarios", str(SCENARIOS), "--out-dir", str(OUT / stage),
               "--workers", str(workers)]
        log(f"start {stage}: {' '.join(experiments)}, workers {workers}")
        t0 = time.time()
        with open(OUT / f"{stage}.log", "w") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        meta_path = OUT / stage / "experiments_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        status[stage] = dict(exit=rc, wall_s=round(time.time() - t0), n_runs=meta.get("n_runs"), n_done=meta.get("n_done"),
                             n_error=meta.get("n_error"), meta_status=meta.get("status"), workers=workers)
        log(f"end {stage}: {status[stage]}")
    (OUT / "stage4_status.json").write_text(json.dumps(dict(status=status, finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    log("stage 4 finished")


if __name__ == "__main__":
    main()
