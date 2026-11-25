"""Explicitly invalid capacity scopes remain unknown through demand preparation."""

import numpy as np
import pandas as pd
import pytest

from smr_dc_learning.data.dc_load import TierParams
from smr_dc_learning.datacenters import national
from smr_dc_learning.integrated import demand
from test_audit_fixes_2026_09_23 import _small_ledger
from test_integrated_demand_inventory import build, inventory
from test_integrated_tables import _dcfg


def _clear(obs_id="cleanview:3", reason="Company aggregate is not this facility's capacity"):
    return pd.DataFrame([dict(action="clear_capacity", obs_id=obs_id, duplicate_of=None,
                              new_capacity_mw=np.nan, new_status=None, reason=reason,
                              evidence_url="https://example.org/primary-source")])


def test_clear_capacity_preserves_status_and_original_value_provenance():
    ledger, pnnl = _small_ledger()
    ledger.loc[ledger.obs_id.eq("cleanview:3"), "capacity_basis"] = "facility_total"
    before = national.build_national(ledger, pnnl)["table"].set_index("row_id")
    result = national.build_national(ledger, pnnl, _clear())
    after = result["table"].set_index("row_id")
    row = after.loc["3"]
    assert pd.isna(row.capacity_mw) and pd.isna(row.it_mw_harmonised)
    assert pd.isna(row.facility_mw_harmonised) and pd.isna(row.campus_capacity_mw)
    assert not row.campus_capacity_complete
    assert row.status == before.loc["3", "status"] == "operating"
    assert row.capacity_source == "curated_invalid_scope"
    assert row.capacity_basis == "unknown"
    for original in ("60.0", "facility_total", "cleanview", "Company aggregate", "https://example.org/primary-source"):
        assert original in row.notes
    pd.testing.assert_frame_equal(before.drop(index="3"), after.drop(index="3"))
    assert national.validate_national(result, n_cleanview=3)["passed"]


def test_clear_capacity_requires_a_reason_and_keeps_stale_guard():
    with pytest.raises(ValueError, match="reason"):
        national.curated_corrections(_clear(reason=None))
    ledger, pnnl = _small_ledger()
    with pytest.raises(ValueError, match="edit rows that are not in the table"):
        national.build_national(ledger, pnnl, _clear(obs_id="cleanview:missing"))


def test_invalid_scope_is_not_refilled_from_linked_pnnl(inventory):
    root, cfg = inventory
    path = root / "national/us_datacenters_clean.csv"
    frame = pd.read_csv(path)
    frame.loc[frame.row_id.isin(["n1", "n2"]), ["it_mw_harmonised", "facility_mw_harmonised"]] = np.nan
    frame.loc[frame.row_id.eq("n1"), "capacity_source"] = "curated_invalid_scope"
    frame.to_csv(path, index=False)
    result = build(root, cfg)
    members = result["members"].set_index("row_id")
    assert pd.isna(members.loc["n1", "it_mw"])
    assert pd.isna(members.loc["n1", "avg_mw_raw"])
    assert not members.loc["n1", "capacity_known"]
    assert members.loc["n1", "pnnl_key"] == "building:1"
    assert members.loc["n2", "it_mw"] == 20  # Ordinary missing values retain the prior fallback.
    assert members.loc["n2", "inventory_capacity_source"] == "pnnl_linked_capacity"
    assert pd.isna(result["national"].set_index("row_id").loc["n1", "it_mw_harmonised"])


def test_invalid_scope_is_not_class_median_imputed():
    frame = pd.DataFrame([dict(row_id=rid, row_role="facility_row", status_group="planned",
                              cluster_id="c1", lat=39.0, lon=-77.4, operator_class="hyperscale",
                              operator_canon="Acme", name=rid, state="VA", capacity_mw=cap,
                              it_mw_harmonised=cap, campus_capacity_mw=cap, year_expected=2029,
                              in_pnnl=False, capacity_source=source)
                          for rid, cap, source in [("known", 100.0, "cleanview"),
                                                   ("missing", np.nan, None),
                                                   ("invalid", np.nan, "curated_invalid_scope")]])
    clusters = pd.DataFrame(dict(site_id=["c1"], lat_load_weighted=[39.0], lon_load_weighted=[-77.4]))
    cfg = _dcfg()
    cfg["unknown_capacity_imputation"] = "class_median"
    pipe, counts, _ = demand.assign_pipeline(frame, clusters, cfg, TierParams.default())
    rows = pipe.set_index("row_id")
    assert rows.loc["missing", "capacity_imputed"]
    assert rows.loc["missing", "avg_load_nominal_mw"] > 0
    assert not rows.loc["invalid", "capacity_imputed"]
    assert not rows.loc["invalid", "capacity_known"]
    assert pd.isna(rows.loc["invalid", "it_mw_harmonised"])
    assert rows.loc["invalid", "avg_load_nominal_mw"] == 0  # Zero allocated load, not zero capacity.
    assert counts["n_imputed"] == 1
