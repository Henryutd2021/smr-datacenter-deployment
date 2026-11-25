"""The national inventory uses capacity-derived operating-load factors only."""
from pathlib import Path

import pytest
import yaml

from smr_dc_learning.data.dc_load import CLASS_TO_TIER, TierParams


ROOT = Path(__file__).resolve().parents[1]


def test_config_preserves_current_capacity_to_load_factors():
    configured = TierParams.from_dict(
        yaml.safe_load((ROOT / "config/data_layer.yaml").read_text())["load_tiers"]
    )
    assert configured == TierParams.default()
    factors = {k: t.occupancy * t.utilization * t.pue for k, t in configured.tiers.items()}
    assert factors == pytest.approx({
        "H-AI": 0.7245, "H": 0.67275, "W": 0.66825, "R": 0.6, "E": 0.3465, "C": 0.792,
    })
    assert configured.tiers[CLASS_TO_TIER["crypto"]].excluded
    assert CLASS_TO_TIER["unknown"] == "W"


@pytest.mark.parametrize("obsolete", ["calibration", "building_cover_threshold"])
def test_retired_calibration_settings_are_rejected(obsolete):
    with pytest.raises(ValueError, match="unsupported load_tiers"):
        TierParams.from_dict({"tiers": {}, obsolete: 1.0})
