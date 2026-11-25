"""Balancing-authority identity of HIFLD territories whose CNTRL_AREA is missing or lists several BAs."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from smr_dc_learning.integrated.ba_identity import BaIdentity, load_eia861_ba_tables

TERRITORIES = pd.DataFrame(dict(
    NAME=["ONCOR ELECTRIC DELIVERY COMPANY LLC", "PACIFICORP", "SOUTH PLAINS ELECTRIC COOP INC",
          "CLEARWATER POWER COMPANY", "WPPI ENERGY", "WOLVERINE POWER SUPPLY COOP", "GEORGIA POWER CO"],
    ID=[1, 2, 3, 4, 5, 6, 7],
    CNTRL_AREA=["NOT AVAILABLE", "PACW, PACE", "ERCO, SWPP", "AVA, BPAT", "NOT AVAILABLE", None, "SOCO"],
))
STATE_BAS = {(1, "TX"): ("ERCO",), (2, "UT"): ("PACE",), (2, "OR"): ("PACW",), (3, "TX"): ("ERCO", "SWPP"),
             (7, "GA"): ("XXXX",)}
SINGLE_RTO = {5: "MISO"}


def identity() -> BaIdentity:
    return BaIdentity.from_tables(TERRITORIES, STATE_BAS, SINGLE_RTO)


def test_missing_territory_ba_is_completed_from_the_state_record():
    # The five ERCOT wires utilities carry no CNTRL_AREA in HIFLD; EIA-861 reports ERCO for them.
    assert identity().resolve("ONCOR ELECTRIC DELIVERY COMPANY LLC", "NOT AVAILABLE", "TX") == ("ERCO",)


def test_multi_ba_territory_takes_the_ba_of_the_members_state():
    # The zone crosswalk kept the first listed BA (PACW) for every PacifiCorp state; Utah and Wyoming are PACE.
    ident = identity()
    assert ident.resolve("PACIFICORP", "PACW", "UT") == ("PACE",)
    assert ident.resolve("PACIFICORP", "PACW, PACE", "OR") == ("PACW",)


def test_state_record_with_several_bas_keeps_every_ba_as_a_candidate():
    assert identity().resolve("SOUTH PLAINS ELECTRIC COOP INC", "ERCO", "TX") == ("ERCO", "SWPP")


def test_multi_ba_territory_without_a_state_record_keeps_every_listed_ba():
    assert identity().resolve("CLEARWATER POWER COMPANY", "AVA", "ID") == ("AVA", "BPAT")


def test_missing_ba_without_a_state_record_uses_the_only_organised_market_or_stays_unknown():
    ident = identity()
    assert ident.resolve("WPPI ENERGY", "NOT AVAILABLE", "WI") == ("MISO",)
    assert ident.resolve("WOLVERINE POWER SUPPLY COOP", np.nan, "MI") == (None,)


def test_a_single_valid_attribute_is_never_overridden():
    assert identity().resolve("GEORGIA POWER CO", "SOCO", "GA") == ("SOCO",)


def test_territories_outside_the_table_use_their_own_attribute_and_fail_closed():
    ident = identity()
    assert ident.resolve("SOME COOP", "PJM", "OH") == ("PJM",)
    assert ident.resolve("SOME COOP", "PJM, MISO", "OH") == ("MISO", "PJM")
    assert ident.resolve("SOME COOP", "NOT AVAILABLE", "OH") == (None,)
    assert ident.resolve(None, None, "OH") == (None,)


def test_without_eia861_evidence_only_the_hifld_attribute_is_used():
    ident = BaIdentity.from_tables(TERRITORIES, {}, {})
    assert ident.resolve("ONCOR ELECTRIC DELIVERY COMPANY LLC", "NOT AVAILABLE", "TX") == (None,)
    assert ident.resolve("PACIFICORP", "PACW", "UT") == ("PACE", "PACW")


def _xlsx(frames: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet, frame in frames.items():
            frame.to_excel(writer, sheet_name=sheet, header=False, index=False)
    return buffer.getvalue()


def eia861_zip(path, *, sales_rows=(), delivery_rows=(), utility_rows=()):
    """A small EIA-861 archive with the real sheet layouts: group labels, then the header row, then data.

    The retail-price reader (data.eia861.industrial_prices) needs at least one sales row; a row without a BA
    code and without sales stands in when a test supplies none."""
    sales_header = ["Data Year", "Utility Number", "Utility Name", "Part", "Service Type", "Data Type", "State", "Ownership", "BA Code",
                    *[f"v{i}" for i in range(9)]]
    sales_rows = list(sales_rows) or [(999, "Filler", "ZZ", None)]
    sales = pd.DataFrame([["Utility Characteristics"] + [None] * 17, [None] * 18, sales_header,
                          *[[2024, uid, name, "A", "Bundled", "O", state, "Investor Owned", ba, *[0.0] * 9] for uid, name, state, ba in sales_rows]])
    delivery = pd.DataFrame([["Utility Characteristics"] + [None] * 8, [None] * 9, sales_header[:9],
                             *[[2024, uid, name, "C", "Delivery", "O", state, "Investor Owned", ba] for uid, name, state, ba in delivery_rows]])
    groups = ["Utility Characteristics", None, None, None, None, None, "Also operating in other NERC Regions", None, None, None, None,
              None, None, None, "Operating in these RTOs", None, None, None, None, None, None, None, "Other Activities"]
    header = ["Data Year", "Utility Number", "Utility Name", "State", "Ownership Type", "NERC Region",
              "TRE", "FRCC", "MRO", "NPCC", "RFC", "SERC", "SPP", "WECC",
              "CAISO", "ERCOT", "PJM", "NYISO", "SPP", "MISO", "ISONE", "Other", "Generation"]
    rows = []
    for uid, name, state, nerc_spp, rtos in utility_rows:
        flags = {"CAISO": 14, "ERCOT": 15, "PJM": 16, "NYISO": 17, "SPP": 18, "MISO": 19, "ISONE": 20, "Other": 21}
        row = [2024, uid, name, state, "Cooperative", "SERC"] + [None] * 17
        row[12] = "Y" if nerc_spp else None      # the NERC-region SPP column must not be read as the SPP market
        for rto in rtos:
            row[flags[rto]] = "Y"
        rows.append(row)
    utility = pd.DataFrame([groups, header, *rows])
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Sales_Ult_Cust_2024.xlsx", _xlsx({"States": sales}))
        archive.writestr("Sales_Ult_Cust_CS_2024.xlsx", _xlsx({"States": sales.iloc[:3]}))
        archive.writestr("Delivery_Companies_2024.xlsx", _xlsx({"Delivery Companies": delivery}))
        archive.writestr("Utility_Data_2024.xlsx", _xlsx({"States": utility}))
    return path


def test_eia861_state_bas_and_single_markets_are_read_from_the_archive(tmp_path):
    path = eia861_zip(tmp_path / "f861.zip",
                      sales_rows=[(2, "PacifiCorp", "UT", "PACE"), (2, "PacifiCorp", "OR", "PACW"), (3, "South Plains", "TX", "ERCO"),
                                  (3, "South Plains", "TX", "SWPP"), (8, "No BA", "TX", None)],
                      delivery_rows=[(1, "Oncor", "TX", "ERCO")],
                      utility_rows=[(5, "WPPI", "WI", False, ["MISO"]), (6, "Wolverine", "MI", False, ["PJM", "MISO"]),
                                    (9, "Only other", "NC", False, ["Other"]), (10, "SPP region only", "KS", True, []),
                                    (11, "SPP market", "KS", False, ["SPP"]), (12, "Market plus other", "MN", False, ["MISO", "Other"])])
    state_bas, single_rto = load_eia861_ba_tables(path)
    assert state_bas[(1, "TX")] == ("ERCO",)
    assert state_bas[(2, "UT")] == ("PACE",) and state_bas[(2, "OR")] == ("PACW",)
    assert state_bas[(3, "TX")] == ("ERCO", "SWPP")
    assert (8, "TX") not in state_bas
    assert single_rto == {5: "MISO", 11: "SWPP"}


def test_a_missing_archive_gives_no_eia861_evidence(tmp_path):
    assert load_eia861_ba_tables(tmp_path / "missing.zip") == ({}, {})


def test_site_zone_bas_are_completed_and_ambiguous_sites_get_no_ba():
    from smr_dc_learning.integrated.ba_identity import complete_zone_bas

    zones = pd.DataFrame(dict(
        site_id=["oncor", "pacificorp", "south_plains", "georgia"],
        utility_name=["ONCOR ELECTRIC DELIVERY COMPANY LLC", "PACIFICORP", "SOUTH PLAINS ELECTRIC COOP INC", "GEORGIA POWER CO"],
        cntrl_area=["NOT AVAILABLE", "PACW", "ERCO", "SOCO"], iso=["ERCOT", "NONISO_W", "ERCOT", "NONISO_SE"],
        iso_method=["coarse_iso_layer", "hifld_ba", "hifld_ba", "hifld_ba"]))
    out = complete_zone_bas(zones, identity(), states=["TX", "UT", "TX", "GA"], regions=["ERCOT", "WEST", "SPP", "SOUTHEAST"])
    out = out.set_index("site_id")
    assert out.loc["oncor", "cntrl_area"] == "ERCO" and out.loc["oncor", "iso"] == "ERCOT"
    assert out.loc["pacificorp", "cntrl_area"] == "PACE" and out.loc["pacificorp", "iso"] == "NONISO_W"
    # Two BAs inside the state: the site keeps no BA (no same-BA edge) and its market comes from the region layer.
    assert pd.isna(out.loc["south_plains", "cntrl_area"]) and out.loc["south_plains", "iso"] == "SPP"
    assert out.loc["georgia", "cntrl_area"] == "SOCO" and out.loc["georgia", "iso_method"] == "hifld_ba"


def test_candidate_site_zones_use_the_completed_territory_ba():
    from pathlib import Path

    import pytest

    from smr_dc_learning.integrated import candidates
    from smr_dc_learning.integrated.ba_identity import load_territory_attributes

    root = Path(__file__).resolve().parents[1]
    geo, eia = root / "data/raw/geo", root / "data/raw/eia861/f8612024.zip"
    if not (geo / "hifld_electric_retail_service_territories.gpkg").exists() or not eia.exists():
        pytest.skip("real HIFLD / EIA-861 inputs missing")
    sites = pd.DataFrame(dict(site_id=["slc", "atl"], state=["UT", "GA"], lat=[40.76, 33.75], lon=[-111.89, -84.39]))
    ident = BaIdentity.load(load_territory_attributes(geo / "hifld_electric_retail_service_territories.gpkg"), eia)
    zones = candidates.assign_zones(sites, geo, identity=ident).set_index("site_id")
    assert zones.loc["slc", "utility"] == "PACIFICORP" and zones.loc["slc", "balancing_authority"] == "PACE"
    assert zones.loc["atl", "balancing_authority"] == "SOCO"
