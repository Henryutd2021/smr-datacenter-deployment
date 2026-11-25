"""Uncertainty priors: bounded distributions, derived quantiles, factor-structured Latin-hypercube sampling with common
random numbers, scenario overrides and an input-activity check.

* triangular priors are given as low / mode / high inside physical bounds; lognormal as median and p95 (p05 checked);
  the table's p05 / p50 / p95 are derived from the distribution;
* parameters of one correlation group share a standard-normal factor with signed loadings (group rho times the
  parameter loading, scaled by the correlation case); the implied correlation matrix is positive semi-definite;
* draw 0 is the prior-median reference (distinct from the deterministic configuration reference).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from smr_dc_learning.integrated import schema

CORRELATION_CASES = {"independent": 0.0, "moderate": 1.0, "common_shock": None}   # scale on the group rho; None = rho 1


def object_draw_values(draw: dict, parameter_id: str, object_type: str) -> dict[str, float]:
    """Object overrides for a parameter; build once when applying values to a runtime table."""
    values = {}
    for row in draw.get("_object_draws", []):
        if row["parameter_id"] != parameter_id or row["object_type"] != object_type:
            continue
        key, value = str(row["object_id"]), float(row["value"])
        if key in values:
            raise ValueError(f"duplicate object draw for {parameter_id}/{object_type}/{key}")
        if not np.isfinite(value):
            raise ValueError(f"nonfinite object draw for {parameter_id}/{object_type}/{key}")
        values[key] = value
    return values


def object_draw_value(draw: dict, parameter_id: str, object_type: str, object_id: str, default: float) -> float:
    """Select the final object value, falling back to the national draw and then the configured default."""
    return object_draw_values(draw, parameter_id, object_type).get(str(object_id), float(draw.get(parameter_id, default)))


def _dist(row) -> stats.rv_continuous | None:
    kind = str(row["distribution"])
    lo_b, hi_b = (row.get("bounds") or [-np.inf, np.inf]) if isinstance(row.get("bounds"), (list, tuple)) else (-np.inf, np.inf)
    if kind == "triangular":
        low, mode, high = float(row["low"]), float(row["mode"]), float(row["high"])
        if not (low <= mode <= high):
            raise ValueError(f"{row['parameter_id']}: triangular needs low <= mode <= high")
        if low < lo_b - 1e-12 or high > hi_b + 1e-12:
            raise ValueError(f"{row['parameter_id']}: triangular support [{low}, {high}] outside bounds {[lo_b, hi_b]}")
        if high == low:
            return None
        return stats.triang((mode - low) / (high - low), loc=low, scale=high - low)
    if kind == "lognormal":
        med, p95 = float(row["median"]), float(row["p95"])
        if not (p95 > med > 0):
            raise ValueError(f"{row['parameter_id']}: lognormal needs p95 > median > 0")
        sigma = np.log(p95 / med) / stats.norm.ppf(0.95)
        d = stats.lognorm(s=sigma, scale=med)
        if row.get("p05") is not None and not np.isnan(float(row.get("p05"))):
            implied = d.ppf(0.05)
            if abs(implied - float(row["p05"])) > 0.15 * float(row["p05"]):
                raise ValueError(f"{row['parameter_id']}: lognormal p05 {row['p05']} inconsistent with median / p95 (implied {implied:.3f})")
        return d
    if kind == "uniform":
        low, high = float(row["low"]), float(row["high"])
        return stats.uniform(loc=low, scale=high - low)
    if kind == "constant":
        return None
    raise ValueError(f"unsupported distribution {kind!r} for {row['parameter_id']}")


def _constant_value(row) -> float:
    for k in ("value", "mode", "median", "low"):
        if row.get(k) is not None and not (isinstance(row.get(k), float) and np.isnan(row.get(k))):
            return float(row[k])
    raise ValueError(f"{row['parameter_id']}: constant prior needs a value")


@dataclass
class PriorTable:
    priors: pd.DataFrame
    groups: dict[str, float]

    def __post_init__(self):
        self.priors = self.priors.copy()
        if "factor_loading" not in self.priors:
            self.priors["factor_loading"] = np.nan
        missing = self.priors.factor_loading.isna()
        headroom = self.priors.parameter_id.eq("grid_headroom_factor") & self.priors.correlation_group.eq("grid")
        self.priors.loc[missing, "factor_loading"] = np.where(headroom[missing], -1.0, 1.0)
        if "factor_loading_source" not in self.priors:
            self.priors["factor_loading_source"] = "explicit_prior"
        self.priors.loc[missing, "factor_loading_source"] = np.where(
            headroom[missing], "legacy_grid_congestion_convention", "default_positive_loading")
        if not self.priors.factor_loading.between(-1.0, 1.0).all():
            raise ValueError("factor_loading must be finite and within [-1, 1]")
        if any(not np.isfinite(v) or not 0 <= v <= 1 for v in self.groups.values()):
            raise ValueError("group rho must be finite and within [0, 1]")

    @classmethod
    def from_yaml(cls, path: Path | str) -> PriorTable:
        raw = yaml.safe_load(open(path))
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict) -> PriorTable:
        rows = []
        for r in raw["priors"]:
            r = dict(r)
            r["factor_loading_source"] = "explicit_prior" if "factor_loading" in r else "default_positive_loading"
            r.setdefault("factor_loading", 1.0)
            d = _dist(r)
            lo_b, hi_b = r.get("bounds") or [-np.inf, np.inf]
            if d is None:
                v = _constant_value(r)
                q05 = q50 = q95 = v
            else:
                q05, q50, q95 = (float(np.clip(d.ppf(q), lo_b, hi_b)) for q in (0.05, 0.5, 0.95))
            r.update(p05=q05, p50=q50, p95=q95, scenario_overrides=json.dumps(r.get("scenario_overrides") or {}), bounds_low=lo_b, bounds_high=hi_b,
                     bounds=json.dumps(list(r.get("bounds") or [None, None])))
            rows.append(r)
        df = pd.DataFrame(rows)
        for c in ("low", "mode", "high", "median", "value"):
            if c not in df.columns:
                df[c] = np.nan
        groups = {k: float((v or {}).get("rho", 0.0)) for k, v in (raw.get("correlation_groups") or {}).items()}
        return cls(schema.UNCERTAINTY_PRIORS.validate(df), groups)

    @classmethod
    def from_csv(cls, path: Path | str) -> PriorTable:
        df = pd.read_csv(path)
        groups = {}
        if "group_rho" in df.columns:
            groups = df.dropna(subset=["group_rho"]).groupby("correlation_group").group_rho.first().to_dict()
        return cls(schema.UNCERTAINTY_PRIORS.validate(df), groups)

    def to_frame(self) -> pd.DataFrame:
        df = self.priors.copy()
        df["group_rho"] = df.correlation_group.map(self.groups).fillna(0.0)
        return df

    def _row(self, r) -> dict:
        d = r._asdict() if hasattr(r, "_asdict") else dict(r)
        for k in ("bounds",):
            if isinstance(d.get(k), str):
                try:
                    b = json.loads(d[k]); d[k] = [(-np.inf if v is None else float(v)) for v in b]
                except Exception:
                    d[k] = None
        return d

    def central(self) -> dict[str, float]:
        return {r.parameter_id: float(r.p50) for r in self.priors.itertuples(index=False)}

    def ppf(self, parameter_id: str, u: np.ndarray) -> np.ndarray:
        row = self._row(self.priors[self.priors.parameter_id == parameter_id].iloc[0].to_dict())
        d = _dist(row)
        lo_b, hi_b = row.get("bounds") or [-np.inf, np.inf]
        if d is None:
            return np.full_like(np.asarray(u, dtype=float), _constant_value(row))
        return np.clip(d.ppf(np.asarray(u, dtype=float)), lo_b, hi_b)

    def _loading(self, row, correlation_case: str) -> float:
        if correlation_case not in CORRELATION_CASES:
            raise ValueError(f"unknown correlation_case {correlation_case!r}")
        scale = CORRELATION_CASES[correlation_case]
        rho = 1.0 if scale is None else float(self.groups.get(row.correlation_group, 0.0)) * scale
        return rho * float(row.factor_loading)

    def _sample_scores(self, n: int, seed: int, sampler: str, correlation_case: str) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        params = list(self.priors.parameter_id)
        groups = list(dict.fromkeys(self.priors.correlation_group.fillna("").astype(str)))
        dim = len(groups) + len(params)
        if sampler == "latin_hypercube":
            u = stats.qmc.LatinHypercube(d=dim, seed=seed).random(n)
        elif sampler == "random":
            u = np.random.default_rng(seed).random((n, dim))
        else:
            raise ValueError(f"unknown sampler {sampler!r}")
        z = stats.norm.ppf(np.clip(u, 1e-9, 1 - 1e-9))
        zg = {g: z[:, i] for i, g in enumerate(groups)}
        cols = {}
        for j, r in enumerate(self.priors.itertuples(index=False)):
            g = str(r.correlation_group) if isinstance(r.correlation_group, str) else ""
            rho = self._loading(r, correlation_case)
            zp = rho * zg[g] + np.sqrt(max(1.0 - rho ** 2, 0.0)) * z[:, len(groups) + j]
            cols[r.parameter_id] = zp
        return cols

    def sample(self, n: int, seed: int, sampler: str = "latin_hypercube", correlation_case: str = "moderate") -> pd.DataFrame:
        """Return n draws and a separate prior-median reference, using signed factor loadings."""
        cols = {pid: self.ppf(pid, stats.norm.cdf(z)) for pid, z in self._sample_scores(n, seed, sampler, correlation_case).items()}
        draws = pd.DataFrame(cols)
        draws.insert(0, "draw_id", np.arange(1, n + 1))
        ref = pd.DataFrame([self.central()]); ref.insert(0, "draw_id", 0)
        out = pd.concat([ref, draws], ignore_index=True)
        out.insert(1, "draw_kind", np.where(out.draw_id == 0, "prior_median_reference", "sampled"))
        return out

    def parameter_provenance(self) -> pd.DataFrame:
        columns = ["parameter_id", "distribution", "correlation_group", "group_rho", "factor_loading", "factor_loading_source",
                   "apply", "source", "notes", "p05", "p50", "p95", "bounds_low", "bounds_high"]
        return self.to_frame().reindex(columns=columns)

    def sample_hierarchical(self, n: int, seed: int, objects: pd.DataFrame, *,
                            variance_shares: dict[str, float] | None = None, sampler: str = "latin_hypercube",
                            correlation_case: str = "moderate") -> pd.DataFrame:
        """Return final prior values at national and optional object scopes with policy-independent random streams.

        Objects require object_type, object_id and region_id. An optional parameter_id selects a particular prior;
        otherwise object_type selects matching priors. Shared physical resources must use the same object identity.
        Variance shares weight independent normal scores before the prior inverse CDF; they are assumptions, not fits.
        The default is national-only. Runtime consumers replace a scalar with the matching object value, never multiply
        both. MC carries object rows in draw['_object_draws']; all policy cases receive the same rows.
        """
        shares = {k: float((variance_shares if variance_shares is not None else {"national": 1.0}).get(k, 0.0))
                  for k in ("national", "region", "object")}
        if (variance_shares is not None and set(variance_shares) - set(shares)) or any(
                not np.isfinite(v) or v < 0 for v in shares.values()) or not np.isclose(sum(shares.values()), 1.0):
            raise ValueError("hierarchical variance shares must be nonnegative and sum to one")
        required = ["object_type", "object_id", "region_id"]
        if not set(required).issubset(objects.columns):
            raise ValueError("objects require object_type, object_id and region_id")
        objects = objects.copy()
        if objects[required].isna().any().any():
            raise ValueError("object identities and region_id must be explicit")
        objects[required] = objects[required].astype(str)
        if objects[required].eq("").any().any():
            raise ValueError("object identities and region_id must be nonempty")
        keys = ["object_type", "object_id"] + (["parameter_id"] if "parameter_id" in objects else [])
        if objects.duplicated(keys).any():
            raise ValueError("duplicate object identities in hierarchical draw table")
        if "parameter_id" in objects and not objects.parameter_id.isin(self.priors.parameter_id).all():
            raise ValueError("objects reference an unknown parameter_id")
        scores = self._sample_scores(n, seed, sampler, correlation_case)
        normal_cache = {}

        def normal(*key):
            if key not in normal_cache:
                digest = hashlib.sha256(json.dumps([seed, *key], separators=(",", ":")).encode()).digest()
                rng_seed = int.from_bytes(digest[:8], "little")
                u = (stats.qmc.LatinHypercube(d=1, seed=rng_seed).random(n).ravel() if sampler == "latin_hypercube"
                     else np.random.default_rng(rng_seed).random(n))
                normal_cache[key] = stats.norm.ppf(np.clip(u, 1e-9, 1 - 1e-9))
            return normal_cache[key]

        frames = []
        for r in self.priors.itertuples(index=False):
            pid = r.parameter_id
            rho = self._loading(r, correlation_case)
            selected = objects[objects.parameter_id.eq(pid)] if "parameter_id" in objects else objects[objects.object_type.eq(r.object_type)]
            scopes = [("national", "national", "national", "national", scores[pid])]
            for obj in selected.itertuples(index=False):
                score = np.sqrt(shares["national"]) * scores[pid]
                for level, identity in (("region", (obj.region_id,)), ("object", (obj.object_type, obj.object_id))):
                    if shares[level]:
                        z = (rho * normal(level, *identity, "group", r.correlation_group)
                             + np.sqrt(1 - rho ** 2) * normal(level, *identity, "parameter", pid))
                        score = score + np.sqrt(shares[level]) * z
                scopes.append(("object", obj.object_type, obj.object_id, obj.region_id, score))
            for level, object_type, object_id, region_id, score in scopes:
                frames.append(pd.DataFrame(dict(draw_id=np.arange(n + 1),
                    draw_kind=["prior_median_reference"] + ["sampled"] * n, parameter_id=pid, level=level,
                    object_type=object_type, object_id=object_id, region_id=region_id,
                    value=np.r_[float(r.p50), self.ppf(pid, stats.norm.cdf(score))],
                    national_variance_share=shares["national"], region_variance_share=shares["region"], object_variance_share=shares["object"])))
        return pd.concat(frames, ignore_index=True).merge(self.parameter_provenance(), on="parameter_id", validate="many_to_one")

    def apply_overrides(self, draws: pd.DataFrame, scenario_keys: list[str]) -> pd.DataFrame:
        out = draws.copy()
        for r in self.priors.itertuples(index=False):
            ov = json.loads(r.scenario_overrides) if isinstance(r.scenario_overrides, str) else (r.scenario_overrides or {})
            for k in scenario_keys:
                if k in ov:
                    out[r.parameter_id] = float(ov[k])
        return out

    def implied_correlation(self, correlation_case: str = "moderate") -> pd.DataFrame:
        """Correlation matrix of the underlying normals implied by the factor structure (PSD by construction)."""
        params = list(self.priors.parameter_id)
        grp = dict(zip(params, self.priors.correlation_group.fillna("").astype(str)))
        loadings = {r.parameter_id: self._loading(r, correlation_case) for r in self.priors.itertuples(index=False)}
        n = len(params)
        M = np.eye(n)
        for i in range(n):
            for j in range(n):
                if i != j and grp[params[i]] == grp[params[j]]:
                    M[i, j] = loadings[params[i]] * loadings[params[j]]
        return pd.DataFrame(M, index=params, columns=params)


def build_uncertainty_priors(root: Path | str, cfg: dict, priors_yaml: Path | str | None = None, out_dir: Path | str | None = None) -> dict:
    root = Path(root)
    source = priors_yaml if priors_yaml is not None else cfg.get("uncertainty", {}).get("priors_config", "config/integrated/priors.yaml")
    priors_yaml = root / source
    build_cfg = cfg if source == cfg.get("uncertainty", {}).get("priors_config", "config/integrated/priors.yaml") else dict(
        cfg, uncertainty=dict(cfg.get("uncertainty", {}), priors_config=str(source)))
    out_dir = Path(out_dir) if out_dir else root / cfg["output"]["processed_dir"]
    raw = yaml.safe_load(open(priors_yaml))
    additions = cfg.get("uncertainty", {}).get("additional_priors", [])
    replacements = {r["parameter_id"]: r for r in additions}
    raw["priors"] = [replacements.pop(r["parameter_id"], r) for r in raw["priors"]] + list(replacements.values())
    raw.setdefault("correlation_groups", {}).update(cfg.get("uncertainty", {}).get("correlation_groups", {}))
    table = PriorTable.from_mapping(raw)
    structural = pd.DataFrame(raw.get("structural", []))
    structural["choices"] = structural.choices.map(lambda c: "|".join(map(str, c)))
    gaps = pd.DataFrame(raw.get("data_gap_register", []) + cfg.get("uncertainty", {}).get("additional_gaps", []))
    gaps["prior_ids"] = gaps.prior_ids.map(lambda c: "|".join(map(str, c)))
    gaps = schema.DATA_GAP_REGISTER.validate(gaps)
    known = set(table.priors.parameter_id)
    dangling = sorted({p for ids in gaps.prior_ids for p in ids.split("|") if p and p not in known})
    if dangling:
        raise schema.SchemaError(f"data_gap_register references unknown priors {dangling}")
    eig = np.linalg.eigvalsh(table.implied_correlation("moderate").values)
    if eig.min() < -1e-9:
        raise schema.SchemaError("implied correlation matrix is not positive semi-definite")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_frame().to_csv(out_dir / "uncertainty_priors.csv", index=False)
    structural.to_csv(out_dir / "structural_scenarios.csv", index=False)
    gaps.to_csv(out_dir / "data_gap_register.csv", index=False)
    table.implied_correlation("moderate").to_csv(out_dir / "prior_correlation_moderate.csv")
    meta = schema.BuildMeta("uncertainty_priors", inputs={"priors_yaml": str(priors_yaml.relative_to(root)) if priors_yaml.is_relative_to(root) else str(priors_yaml)},
                            row_counts=dict(priors=len(table.priors), structural=len(structural), data_gaps=len(gaps)),
                            parameters=dict(additional_priors=additions, correlation_groups=raw["correlation_groups"]),
                            assumptions=["distribution parameters are inputs; p05 / p50 / p95 are derived quantiles clipped to physical bounds",
                                         "signed parameter loadings multiply the group rho; headroom loads oppositely to congestion delays and costs",
                                         "hierarchical national/region/object variance shares are explicit assumptions; the default remains national-only",
                                         "draw 0 is the prior-median reference, distinct from the deterministic configuration reference"])
    from smr_dc_learning.integrated.input_provenance import bind_stage_provenance
    bind_stage_provenance(meta, "priors", root, build_cfg, out_dir,
                          output_names=["uncertainty_priors.csv", "structural_scenarios.csv",
                                        "data_gap_register.csv", "prior_correlation_moderate.csv"])
    meta.write(out_dir / "build_meta_uncertainty_priors.json", root)
    return dict(priors=table, structural=structural, data_gaps=gaps, meta=meta)
