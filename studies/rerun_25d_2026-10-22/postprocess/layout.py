"""Where the 25d paper batch lives and how its stages map onto the batch layout the analysis scripts expect.

The 25d driver (studies/rerun_25d_2026-10-22/run_all.py) ran its grids in stage directories. make_views.py rebuilds a
per-batch layout from them under views/ (one directory per batch, filtered plan/summary files, symlinked run
directories), so the analysis scripts read results/rerun_25d_2026-10-22/views. Every script takes --base to point at
another layout.

The code lives in studies/rerun_25d_2026-10-22/postprocess; its outputs stay under the results directory.
SMR_25D_RUN points RUN at a copy of the results (to check the chain without touching the published tree).
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent                         # studies/rerun_25d_2026-10-22 (driver, scenario files)
ROOT = HERE.parents[2]                      # repository root
RUN = Path(os.environ.get("SMR_25D_RUN", ROOT / "results/rerun_25d_2026-10-22"))
VIEWS = RUN / "views"                      # per-batch views of the 25d stages
ANALYSIS = RUN / "analysis"                # outputs of the analysis scripts
REPORT = RUN / "report"                    # data.json / cases.csv of the 25d case report
SUPPLEMENT = ROOT / "results/supplement_unannounced_2026-11-24"   # unannounced-load supplement (model_fingerprints.py)

MAIN_GRIDS = ["null_table", "basis_mid", "value", "value_substitute", "carbon", "value_carbon", "frontier_platform_deploy",
              "frontier_market_deploy", "frontier_market_basis", "frontier_policy", "frontier_oat", "frontier_oat_learning",
              "frontier_components", "frontier_manufacturing", "frontier_windows", "frontier_substitute_timing"]
FIXED_GRIDS = ["fixed_b1_threshold_plus20", "fixed_b1_delta150", "fixed_b2_threshold_plus20", "fixed_b2_delta150"]
NEW_FIXED_GRIDS = ["new_a_window_open", "new_b_siting_s8", "new_c_learning", "new_e_policy_equal_delta",
                   "new_f_delta_curve_b1", "new_f_delta_curve_b2"]
NEW_L3_GRIDS = ["new_d_l3_ten_year"]
NEW4_FIXED_GRIDS = ["new_a2_window_extend", "new_b2_slots_relaxed", "new_b3_slots_halved"]   # groups A and B as planned
STAGE4_VIEWS = ("new_fixed4", "diag4", "min_support_long")
# minimum-support batches -> the l3_min_support cell of stage3_l3 (cell order of run_all.L3_CELLS); the run ids hold
# only when every cell had a finite L3 threshold, so views match cells by MIN_SUPPORT_CELLS, not by position
MIN_SUPPORT_CASES = {"low20_s2035": "l3_min_support-0000", "s2040": "l3_min_support-0001",
                     "low15_s2035": "l3_min_support-0002", "high20_s2035": "l3_min_support-0003"}
MIN_SUPPORT_CELLS = {"low20_s2035": ("low", 0.20, 2035), "s2040": ("low", 0.20, 2040),
                     "low15_s2035": ("low", 0.15, 2035), "high20_s2035": ("high", 0.20, 2035)}

# view name -> [(stage directory, experiments)]; a view may draw on two stages (anchors, floor_sensitivity)
VIEW_SOURCES = {
    "main": [("stage1_main", MAIN_GRIDS)],
    "anchors": [("stage1_main", ["anchor_platform", "anchor_market"]), ("stage1_l3", ["anchor_l3"])],
    "l3_frontiers": [("stage1_l3", ["frontier_l3"])],
    "floor_sensitivity": [("stage1_main", ["floor_absolute_platform"]), ("stage1_l3", ["floor_absolute_l3"])],
    "fixed_manufacturing": [("stage2_fixed", FIXED_GRIDS)],
    "new_fixed": [("stage2_fixed", NEW_FIXED_GRIDS)],
    "new_l3": [("stage3_l3", NEW_L3_GRIDS)],
    **{f"min_support_{case}": [("stage3_l3", ["l3_min_support"])] for case in MIN_SUPPORT_CASES},
    # stage 4 (run_stage4.py): checked on their own (stage4_check.py), not by verify_batches
    "new_fixed4": [("stage4_fixed", NEW4_FIXED_GRIDS)],
    "diag4": [("stage4_fixed", ["diag_p4_no_colo"])],
    "min_support_long": [("stage4_l3", ["l3_min_support_long", "new_d_l3_ten_year_long"])],
}
EXPECTED_RUNS = {"main": 292, "anchors": 4, "l3_frontiers": 36, "floor_sensitivity": 6, "fixed_manufacturing": 24,
                 "new_fixed": 20, "new_l3": 2, **{f"min_support_{case}": 1 for case in MIN_SUPPORT_CASES},
                 "new_fixed4": 6, "diag4": 2, "min_support_long": 5}

# config keys added to the model after stages 1-3 ran, at defaults that leave every model unchanged (stages 1-3 saved
# configs without them; model_fingerprints.py shows that resolving them at these defaults rebuilds the same models)
NOOP_KEYS = {"wtp.window.extend_years": 0, "siting.slot_multiplier": 1.0}   # dotted key -> its no-op default


def rel(path) -> str:
    """A path as recorded in outputs: relative to the repository root when inside it, else absolute."""
    path = Path(path).absolute()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def at(recorded) -> Path:
    """A recorded path: absolute as written, or relative to the repository root."""
    return ROOT / recorded
