"""A planner result must identify the demand assumptions it actually used."""
import json
import yaml

from smr_dc_learning.integrated import runner
from test_integrated_model import tiny_cfg, tiny_tables


def test_run_keeps_resolved_demand_config_not_only_model_settings(tmp_path):
    cfg = tiny_cfg(decision_years=1, lookahead_years=1, smr_allowed=False)
    cfg["demand"].update(macro={"scenario": "high"}, projection={"ramp_years": 4},
                         inventory={"source": "national", "radius_km": 100})
    tables = tiny_tables()
    tables["dir"] = tmp_path / "synthetic-inputs"
    out = tmp_path / "run"
    runner.run_case(cfg, tables, run_id="provenance", out_dir=out, policy_id="P1_no_support")
    meta = json.loads((out / "run_meta.json").read_text())
    saved = yaml.safe_load((out / "config.yaml").read_text())
    for container in (meta, saved):
        assert container["resolved_input_config"]["demand"] == cfg["demand"]
        assert container["resolved_input_config"]["inputs"] == cfg["inputs"]
