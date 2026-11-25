"""Read the frozen runtime inputs."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

MISSING_BA = {"", "none", "nan", "not available"}
NON_CONUS = ("NONISO_AK", "NONISO_HI")
T1_EDGE_COLUMNS = ["site_id", "cluster_id", "interconnection_lead_years", "distance_km"]
CLUSTER_GATES = ("model_eligible", "evidence_class_allowed", "is_smr_candidate", "candidate_tier")   # constant within a cluster
LOAD_COLUMNS = ("demand_existing_mw", "demand_pipeline_expected_mw", "demand_unannounced_mw")       # the load demand.py reads


def region_key(iso, ba) -> str:
    """ISO for organised markets; ``ISO:BA`` for non-ISO areas (``ISO:UNKNOWN`` when the BA is missing)."""
    iso = str(iso)
    if not iso.startswith("NONISO"):
        return iso
    if ba is None or (isinstance(ba, float) and math.isnan(ba)) or str(ba).strip().lower() in MISSING_BA:
        return f"{iso}:UNKNOWN"
    return f"{iso}:{ba}"


def run_regions(region: pd.Series, cfg: dict) -> pd.Series:
    """Region keys of a run: as read, or with delivery.grid.noniso_pooling macro each non-ISO ``ISO:BA`` key pooled to its
    non-ISO area (NONISO_W, NONISO_SE)."""
    if cfg["delivery"]["grid"]["noniso_pooling"] == "ba":
        return region
    return region.str.split(":").str[0]


def check_anchor(anchor: pd.DataFrame, price_paths: pd.DataFrame) -> None:
    """The frozen-input contract the data layer relies on: every cluster has a price path, every row with load
    (LOAD_COLUMNS) has an ISO (region_key would turn a missing one into a CONUS region of its own), and the demand gates
    (CLUSTER_GATES) are constant within each cluster."""
    missing = sorted(set(anchor.cluster_id) - set(price_paths.cluster_id))
    if missing:
        raise ValueError(f"clusters without a price path: {missing[:5]}")
    loaded = anchor[list(LOAD_COLUMNS)].fillna(0.0).gt(0.0).any(axis=1)
    no_iso = sorted(set(anchor.cluster_id[loaded & anchor.iso.isna()]))
    if no_iso:
        raise ValueError(f"clusters with load but no ISO: {no_iso[:5]}")
    varying = anchor.groupby("cluster_id")[list(CLUSTER_GATES)].nunique(dropna=False).gt(1).any()
    if varying.any():
        raise ValueError(f"demand gates {sorted(varying.index[varying])} must be constant within each cluster")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def price_index(root: Path, cfg: dict) -> dict[int, float]:
    raw = yaml.safe_load((Path(root) / cfg["inputs"]["integrated_base"]).read_text())["price_index"]
    return {int(k): float(v) for k, v in raw.items()}


@dataclass
class Inputs:
    root: Path
    processed_dir: Path
    anchor_demand: pd.DataFrame
    price_paths: pd.DataFrame
    sites: pd.DataFrame
    usable_sites: pd.DataFrame
    lead_times: pd.DataFrame
    t1_clusters: frozenset
    price_index: dict
    hashes: dict
    # usable T1 edges (<= 15 km, eligible in the main case) of usable sites: the private-wire pools of colo.py are built on them
    t1_edges: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=T1_EDGE_COLUMNS))


def usable_sites(root: Path, cfg: dict, sites: pd.DataFrame) -> pd.DataFrame:
    """Land-representative sites of ``siting.scenario`` (integrated.runner.select_sites), before the old planner's edge
    admission (usable_edges), which keeps fewer."""
    from smr_dc_learning.integrated import params as iparams
    from smr_dc_learning.integrated import policy as ipolicy
    from smr_dc_learning.integrated import runner as irunner
    from smr_dc_learning.integrated.demand import load_config as load_integrated_config

    root = Path(root)
    icfg = load_integrated_config(root / cfg["inputs"]["integrated_config"])
    cases_path = root / cfg["inputs"]["policy_cases"]
    case = ipolicy.load_policy_cases(cases_path)[ipolicy.default_case(cases_path)]
    prm = iparams.build_params(root, icfg, case)
    sel = irunner.select_sites(icfg, sites, prm, cfg["siting"]["scenario"])
    return sel[~sel.region.str.startswith(NON_CONUS)].reset_index(drop=True)


def load_inputs(root: Path, cfg: dict) -> Inputs:
    from smr_dc_learning.commercialization.provenance import validate_snapshot
    from smr_dc_learning.integrated.demand import load_config as load_integrated_config
    from smr_dc_learning.integrated.input_provenance import validate_integrated_inputs

    root = Path(root)
    proc = root / cfg["inputs"]["processed_dir"]
    files = {name: proc / name for name in ("anchor_demand.parquet", "outside_price_paths.parquet", "smr_candidate_sites.parquet",
                                            "delivery_edges.parquet")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"frozen inputs missing: {missing}")
    # A build made from raw data carries its stage records (build_meta_*.json) and is checked down to its upstream
    # sources. The published input tables come without those records, which name upstream files that are not
    # redistributed; for them the approved-bytes check of the frozen manifest below is the identity check.
    if (proc / "build_meta.json").exists():
        validate_integrated_inputs(root, load_integrated_config(root / cfg["inputs"]["integrated_config"]), proc,
                                   stages=("demand", "sites", "edges", "priors"))
    elif cfg["inputs"].get("frozen_manifest") is None:
        raise FileNotFoundError(f"{proc} has no build records and no frozen_manifest is configured; "
                                "rebuild the inputs or set inputs.frozen_manifest")
    validate_snapshot(root, cfg)
    anchor = pd.read_parquet(files["anchor_demand.parquet"])
    anchor["region"] = [region_key(i, b) for i, b in zip(anchor.iso, anchor.balancing_authority)]
    prices = pd.read_parquet(files["outside_price_paths.parquet"])
    prices = prices.loc[prices.option_id == "grid", ["cluster_id", "year", "price_usd_per_mwh"]].reset_index(drop=True)
    check_anchor(anchor, prices)
    sites = pd.read_parquet(files["smr_candidate_sites.parquet"])
    sites["region"] = [region_key(i, b) for i, b in zip(sites.iso, sites.balancing_authority)]
    edges = pd.read_parquet(files["delivery_edges.parquet"], columns=["site_id", "cluster_id", "delivery_tier", "eligible_main_case",
                                                                      "interconnection_lead_years", "distance_km"])
    usable = usable_sites(root, cfg, sites)
    t1_edges = edges[(edges.delivery_tier == "T1") & edges.eligible_main_case.fillna(False).astype(bool)
                     & edges.site_id.isin(set(usable.site_id))][T1_EDGE_COLUMNS].reset_index(drop=True)
    lead_times = edges[["site_id", "delivery_tier", "interconnection_lead_years"]]
    # colo-eligible load: every cluster with a usable T1 edge (<= 15 km) to a usable site, whatever its SMR-candidate status
    t1 = frozenset(t1_edges.cluster_id)
    hashes = {str(p.relative_to(root)): _sha256(p) for p in files.values()}
    for extra in (cfg["inputs"]["integrated_base"], cfg["inputs"]["integrated_config"], cfg["inputs"]["policy_cases"],
                  "data/inputs/components/SMR-component-learning-rates-integrated-v1.0.xlsx",
                  "data/inputs/components/INL-RPT-24-77048-R1.xlsx"):
        hashes[extra] = _sha256(root / extra)
    return Inputs(root, proc, anchor, prices, sites, usable, lead_times, t1, price_index(root, cfg), hashes, t1_edges=t1_edges)
