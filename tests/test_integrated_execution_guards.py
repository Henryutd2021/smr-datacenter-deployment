"""Annual execution cannot be widened by stale runtime configuration."""
import pytest

from tests.test_integrated_model import build, coordinator, tiny_cfg, tiny_tables


def test_stale_runtime_batch_mutation_is_rejected():
    data, _ = build(tiny_cfg(), tiny_tables())
    data.params.cfg["batch_years"] = 5
    with pytest.raises(ValueError, match=r"annual.*batch_years.*1"):
        _ = data.params.batch_years


def test_annual_windows_cover_each_decision_year_once():
    data, state = build(tiny_cfg(decision_years=7), tiny_tables())
    planner = coordinator(data, state)
    assert planner.batches == [[year] for year in range(2030, 2037)]
