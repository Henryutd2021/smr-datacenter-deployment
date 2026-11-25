"""Cash flows, peak funding need, demand funnel, timing table and run summary."""
from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from smr_dc_learning.commercialization import criteria, economics, model
from smr_dc_learning.commercialization.demand import DROPS
from smr_dc_learning.commercialization.schema import is_colo
from smr_dc_learning.commercialization.wtp import wtp_table
from smr_dc_learning.integrated.finance import spend_weights

CASH_COLUMNS = ["capex", "itc", "grant", "upgrade", "fixed_om", *economics.REVENUE_PARTS, "variable", "ptc", "standby", "merchant"]
LEDGER_COLUMNS = ["year", *CASH_COLUMNS, "net", "cumulative", "public_support"]   # cash_flows.csv, with or without a plan
GWE_YEARS = (2040, 2050, 2060)
MARKET_SUPPORT = (("carbon_price", "carbon_usd_per_t"), ("mandated_premium", "mandated_premium_usd_per_mwh"))   # general policy
ZERO_GAP_TOL_USD = 1.0          # a post-sunset gap at or below this is zero: 1e-6 x the model's default 1e6-USD scale
NOISE_MW = 1e-6                 # funnel MW closer to 0 than this are float noise (differences of equal totals), reported as 0
# summary fields read from the plan: None without a whole plan (whole_plan), like the cash fields; the GWe clocks hold None by year
PLAN_FIELDS = ("total_modules", "first_order_year", "criterion_passed", "main_criterion_passed",
               *(f"main_window_gwe_{a}_{b}" for a, b in criteria.MAIN_WINDOWS), "first_window_start", "longest_run_years",
               "takeoff_year", "takeoff_undecided_years", "window_start", "idle_plants", "colo_plants", "colo_contracted_mw")
GWE_CLOCKS = ("ordered_gwe_by_year", "inservice_gwe_by_year")


def cash_ledger(solution, data, st, policy, fns, mprice) -> pd.DataFrame:
    """Undiscounted cash of the solution by payment year (2024 USD). Start-of-year items stay in their year; end-of-year
    operating items of calendar year y are paid in y + 1 (BatchSpec convention). Contract revenue is split into
    economics.REVENUE_PARTS. A cash component the ledger does not know raises instead of being dropped, so net always
    reconciles with the objective. attrs["pv"]: the PV of each column (net and public_support included) in the
    objective's convention: order-year cohort t's cash at policy.wacc[t] back to t, then economics.to_base at the base
    WACC; attrs["pv_base_wacc"]: the same at the base WACC throughout (they differ only under a loan guarantee). Columns:
    LEDGER_COLUMNS, also for a plan without cash (a run without a plan writes them empty, without attrs)."""
    rows: dict = defaultdict(lambda: defaultdict(float))
    pvs = {"pv": defaultdict(float), "pv_base_wacc": defaultdict(float)}

    def add(t: int, y: int, key: str, v: float) -> None:
        rows[y][key] += v
        to_t = economics.to_base(t, st.base_year, st.base_wacc)
        pvs["pv"][key] += v * to_t * (1.0 + float(policy.wacc[t])) ** -(y - t)
        pvs["pv_base_wacc"][key] += v * to_t * (1.0 + st.base_wacc) ** -(y - t)

    weights = spend_weights(st.construction_years, st.spend_profile)
    for r in solution.learning.itertuples(index=False):
        t, inc = int(r.year), float(r.capex_increment_usd)
        for j, wj in enumerate(weights):
            add(t, t + j, "capex", -inc * float(wj))
        add(t, t + st.construction_years, "itc", float(policy.itc.get(t, 0.0)) * inc)
    for r in solution.plants.itertuples(index=False):
        comp = economics.plant_fixed_components_for(int(r.year), r.mode, st, policy)
        for key, lag in (("upgrade", 0), ("grant", 0), ("fixed_om", 1)):
            for y, v in comp[key].items():
                add(int(r.year), y + lag, key, v * float(r.n_plants))
    crow = data.contracts.set_index(["segment_id", "mode", "year"])
    for r in solution.contracts.itertuples(index=False):
        c = crow.loc[(r.segment_id, r.mode, int(r.year))]
        comp = economics.contract_components_for(int(r.year), int(c.delivery_year), int(c.arrival_year), c.window, r.mode, st, policy,
                                                 fns[r.segment_id])
        for key, part in comp.items():
            for y, v in part.items():
                add(int(r.year), y + 1, key, v * float(r.mw))
    prow = data.plants.set_index(["region", "mode", "year"])
    for r in solution.merchant.itertuples(index=False):
        d = int(prow.loc[(r.region, r.mode, int(r.year)), "delivery_year"])
        for key, part in economics.merchant_components_for(int(r.year), d, r.mode, st, policy, mprice[r.region]).items():
            for y, v in part.items():
                add(int(r.year), y + 1, key, v * float(r.mw))
    unknown = sorted({k for v in rows.values() for k in v} - set(CASH_COLUMNS))
    if unknown:
        raise ValueError(f"cash components {unknown} are not ledger columns {CASH_COLUMNS}")
    df = pd.DataFrame.from_dict({y: dict(v) for y, v in rows.items()}, orient="index").reindex(columns=CASH_COLUMNS).fillna(0.0)
    df = df.sort_index()
    df["net"] = df[CASH_COLUMNS].sum(axis=1)
    df["cumulative"] = df.net.cumsum()
    df["public_support"] = df.itc + df.grant + df.ptc
    df = df.rename_axis("year").reset_index()
    for name, acc in pvs.items():
        pv = {c: float(acc[c]) for c in CASH_COLUMNS}
        df.attrs[name] = dict(pv, net=sum(pv.values()), public_support=pv["itc"] + pv["grant"] + pv["ptc"])
    return df


def revenue_split(cash: pd.DataFrame) -> dict:
    """Gross revenue PV by stream (cash_ledger's attrs["pv"]): contract years, tail years after the contract, pre-arrival
    sales and merchant sales of uncontracted output. Variable cost, delivery adders, standby and PTC are separate ledger
    columns."""
    pv = cash.attrs.get("pv", {})
    return dict(revenue_contract_pv_usd=pv.get("revenue_contract", 0.0), revenue_tail_pv_usd=pv.get("revenue_tail", 0.0),
                revenue_pre_pv_usd=pv.get("revenue_pre", 0.0), revenue_merchant_pv_usd=pv.get("merchant", 0.0))


def cash_flows(solution, data, ctx) -> pd.DataFrame:
    st = economics.Settings.from_cfg(ctx.cfg, ctx.design, ctx.inputs.price_index)
    return cash_ledger(solution, data, st, ctx.policy, economics.series_lookup(ctx.wtp),
                       economics.merchant_price_functions(ctx.segments, ctx.wtp))


def whole_plan(solution) -> bool:
    """Whether the solution is a plan for every order year, the condition for a cash ledger: the incumbent of a solve
    that ended optimal or at the time limit, without a failed market year (which leaves only the years before it). An
    infeasible or unresolved L3, a solve stopped without an incumbent or a failed market year has none."""
    return (solution.status in ("optimal", "time_limit") and solution.objective_usd is not None
            and solution.meta.get("failed_year") is None)


def _clean(value):
    """``value`` with every float -0.0 as 0.0, through mappings, lists and tuples: no reported float shows -0.0."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clean(v) for v in value)
    return value


def peak_deficit(cash: pd.DataFrame) -> tuple[float, int | None, int | None]:
    """The lowest cumulative cash (0 when it never falls below 0), its year, and the payback year: the first later year
    whose cumulative cash is back to >= 0 (None without a deficit, or when it never comes back)."""
    if cash.empty or float(cash.cumulative.min()) >= 0.0:
        return 0.0, None, None
    i = int(cash.cumulative.idxmin())
    after = cash.loc[i:]
    back = after.year[after.cumulative >= 0.0]
    return float(cash.cumulative.loc[i]), int(cash.year.loc[i]), (int(back.iloc[0]) if len(back) else None)


def ledger_summary(cash: pd.DataFrame) -> dict:
    """The summary's cash fields: public support (undiscounted and PV), guarantee value, revenue_split, peak deficit, its
    year and the payback year (peak_deficit). All None for a run without a cash ledger (no attrs["pv"]: no plan, as for
    an infeasible or unresolved L3, a solve stopped without an incumbent or a failed market year), not 0."""
    deficit, deficit_year, payback = peak_deficit(cash)
    pv, pv_base = cash.attrs.get("pv", {}), cash.attrs.get("pv_base_wacc", {})
    out = dict(public_support_usd=float(cash.public_support.sum()) if "public_support" in cash else 0.0,
               public_support_pv_usd=pv.get("public_support", 0.0), guarantee_value_pv_usd=pv.get("net", 0.0) - pv_base.get("net", 0.0),
               **revenue_split(cash), peak_deficit_usd=deficit, peak_deficit_year=deficit_year, payback_year=payback)
    return out if "pv" in cash.attrs else dict.fromkeys(out)


def open_slot_rows(data) -> pd.DataFrame:
    """Contract rows whose plant can be ordered in that year: a plant slot is open in the row's region and, for a private
    wire, in its pool."""
    c = data.contracts
    if c.empty:
        return c
    slots = data.region_slots.set_index(["region", "year"]).cum_plants.to_dict()
    pools = {(md, int(y)): float(v) for md, y, v in data.colo_slots[["mode", "year", "cum_plants"]].itertuples(index=False)}
    keep = [slots.get((r, int(y)), 0.0) >= 1.0 - 1e-9
            and (not pools or not is_colo(md) or pools.get((md, int(y)), 0.0) >= 1.0 - 1e-9)
            for r, md, y in zip(c.region, c["mode"], c.year)]
    return c[np.array(keep, dtype=bool)]


def contractable_mw(rows: pd.DataFrame, data) -> pd.DataFrame:
    """segment_id, year, mw, grid, haircut: what each segment can contract in an order year through ``rows``: its whole
    volume through a grid row (grid True), else the private-wire cells of its rows, up to its volume (the cells cap a sum
    over years, so this is an upper bound for one year); haircut: that mode's delivered MW per generated MW."""
    if rows.empty:
        return pd.DataFrame(columns=["segment_id", "year", "mw", "grid", "haircut"])
    seg = data.segments.set_index("segment_id")
    cells = {(s, md): float(v) for s, md, v in data.colo_cells[["segment_id", "mode", "cap_mw"]].itertuples(index=False)}
    colo = np.array([is_colo(v) for v in rows["mode"]], dtype=bool)
    cell = np.where(colo, [cells.get(k, 0.0) for k in zip(rows.segment_id, rows["mode"])], 0.0)
    h = rows.haircut.to_numpy(float)
    g = (pd.DataFrame(dict(segment_id=rows.segment_id.to_numpy(), year=rows.year.astype(int).to_numpy(), grid=~colo, cell=cell,
                           h_grid=np.where(colo, 0.0, h), h_colo=np.where(colo, h, 0.0)))
         .groupby(["segment_id", "year"]).agg(grid=("grid", "any"), cell=("cell", "sum"), h_grid=("h_grid", "max"), h_colo=("h_colo", "max"))
         .reset_index())
    vol = g.segment_id.map(seg.volume_mw).to_numpy(float)
    g["mw"] = np.where(g.grid, vol, np.minimum(vol, g.cell.to_numpy(float)))
    g["haircut"] = np.where(g.grid, g.h_grid, g.h_colo)
    return g[["segment_id", "year", "mw", "grid", "haircut"]]


def timing_table(data) -> pd.DataFrame:
    """Per order year: the MW that green-window rows, recontract rows and all rows can contract where
    their region (and private-wire pool) has an open plant slot, each segment counted once per column
    (contractable_mw); the plants the manufacturing cap allows; and the plants that load could fill (the MILP's capacity
    delivered / haircut + merchant <= output): a grid plant takes output x (1 - share) x haircut contracted MW at the
    merchant cap (output x haircut when merchant sales are uncapped), a private-wire plant output x haircut."""
    c = open_slot_rows(data)
    years = pd.Index([int(y) for y in data.years], name="year")
    per_year = lambda df, col: df.groupby("year")[col].sum().reindex(years, fill_value=0.0).to_numpy(float)  # noqa: E731
    tab = pd.DataFrame(index=years)
    for col, window in (("green_mw", "green"), ("recontract_mw", "recontract")):
        tab[col] = per_year(contractable_mw(c if c.empty else c[c.window == window], data), "mw")
    every = contractable_mw(c, data)
    tab["contractable_mw"] = per_year(every, "mw")
    P, share = int(data.modules_per_plant), float(data.merchant_share_max)
    tab["cap_plants"] = [int(float(data.manufacturing_cap_modules.get(y, 0.0)) // P) for y in years]
    contracted = np.where(every.grid.astype(bool), 1.0 - share if share < 1.0 else 1.0, 1.0)   # contracted share of a full plant
    every["plants"] = every.mw.astype(float) / (float(data.plant_output_mw) * every.haircut.astype(float) * contracted)
    tab["fillable_plants"] = np.floor(per_year(every, "plants") + 1e-9).astype(int)
    return tab.reset_index()


def candidate_composition(ctx) -> tuple[float, dict]:
    """Contractable MW from the input build's SMR-candidate clusters (``is_smr_candidate``) and contractable MW by candidate_tier:
    the segment members (ctx.members, demand.MEMBER_COLUMNS) joined to the per-cluster flags ("25b" in the output keys
    names the 2026-09-25b input build that introduced them)."""
    flags = ctx.inputs.anchor_demand.groupby("cluster_id")[["is_smr_candidate", "candidate_tier"]].first()
    m = pd.DataFrame(ctx.members).join(flags, on="cluster_id")
    cand = float(m.mw[m.is_smr_candidate.fillna(False).astype(bool)].sum())
    return cand, {str(k): float(v) for k, v in m.mw.groupby(m.candidate_tier.fillna("unknown").astype(str)).sum().items()}


def funnel(ctx, data, solution) -> pd.DataFrame:
    """Narrative demand funnel. Upper part, which closes exactly (ctx.demand_tally, from demand.increments):

        contractable = national_new_2050 - outside_increment_basis - unannounced_not_contractable
                       + added_existing_turnover - sum(dropped_*)

    national_new_2050 is the 2050 pipeline plus the unannounced residual of every cluster; outside_increment_basis the part
    of it that is no persistent increment from the first arrival year on (load already there in 2026, transient load);
    unannounced_not_contractable the (1 - demand.unannounced_share) share of the unannounced residual's
    increments; added_existing_turnover the existing load re-signing (demand.existing_turnover_per_year), which is not
    new load; dropped_* the data layer's gates (MW of the same increments, the share of the unannounced residual and the
    turnover included). contractable_of_which_25b_smr_candidate is the composition of contractable (MW of the input build's
    SMR-candidate clusters), not a further filter. Lower part: segments with a green-window row whose region has an open
    slot, with recontract rows only, or with no such row (a demand-only region, or windows that never open), which
    partition contractable -> price test -> contracted. price_test_at_final_cost is a per-segment price test at the next
    plant's cost G(N + P) - G(N), N being the solution's final experience, on the contract rows from its last order year
    on (every row without an order), the only years a plant at that cost could be ordered: it ignores merchant revenue
    and plant fill, so it can sit above or below contracted. Without a whole plan (whole_plan) both are None, not 0. MW
    within NOISE_MW of 0 (float noise, such as an outside_increment_basis of equal totals) are 0. The funnel order is
    narrative only; the role of each constraint is read from the one-at-a-time frontier shifts (frontier_oat)."""
    a = ctx.inputs.anchor_demand
    y2050 = a[a.year == 2050]
    seg, tally = ctx.segments, ctx.demand_tally
    vol = lambda ids: float(seg[seg.segment_id.isin(ids)].volume_mw.sum())  # noqa: E731
    national_new = float((y2050.demand_pipeline_expected_mw + y2050.demand_unannounced_mw).sum())
    share = float(ctx.cfg["demand"]["unannounced_share"])
    rows = [("national_expected_2050", float(y2050.demand_expected_mw.sum())), ("national_new_2050", national_new),
            ("outside_increment_basis", national_new - tally["announced_mw"] - tally["unannounced_mw"]),
            ("unannounced_not_contractable", (1.0 - share) * tally["unannounced_mw"]),
            ("added_existing_turnover", tally["existing_turnover_mw"])]
    rows += [(f"dropped_{k.removesuffix('_mw')}", float(tally[k])) for k in DROPS]
    rows.append(("contractable", float(seg.volume_mw.sum())))
    rows.append(("contractable_of_which_25b_smr_candidate", candidate_composition(ctx)[0]))
    c = open_slot_rows(data)
    green = set(c.segment_id[c.window == "green"]) if len(c) else set()
    any_open = set(c.segment_id) if len(c) else set()
    rows += [("green_window_eligible", vol(green)), ("recontract_only", vol(any_open - green)),
             ("no_supply_region", vol(set(seg.segment_id) - any_open))]
    plan = whole_plan(solution)
    if plan and len(data.contracts):
        lrn = solution.learning
        final = float(lrn.cum_modules.max()) if len(lrn) else 0.0
        last = int(lrn.year[lrn.cum_modules.astype(float) >= final].min()) if final > 0.0 else int(data.years[0])
        d_g = criteria.next_plant_capex_usd(data, final)        # the MILP's own next-plant cost
        plants = data.plants.set_index(["region", "mode", "year"])
        c = data.contracts[data.contracts.year >= last]
        per_mw_cost = np.array([(plants.at[(r, m_, y), "fixed_pv_usd"] + data.capex_pv_factor[int(y)] * d_g) / (data.plant_output_mw * h)
                                for r, m_, y, h in zip(c.region, c["mode"], c.year, c.haircut.astype(float))])
        margin = c.coef_pv_usd_per_mw.to_numpy(float) - per_mw_cost
        rows.append(("price_test_at_final_cost", vol(set(c.segment_id[margin >= 0.0]))))
    else:
        rows.append(("price_test_at_final_cost", 0.0 if plan else None))
    rows.append(("contracted", (float(solution.contracts.mw.sum()) if len(solution.contracts) else 0.0) if plan else None))
    rows = [(stage, 0.0 if mw is not None and abs(mw) < NOISE_MW else mw) for stage, mw in rows]
    return pd.DataFrame(rows, columns=["stage", "mw"])


def time_limit_hit(solution) -> bool:
    """Whether a solve of the run stopped at the time limit: the main status, the market's year statuses (meta statuses)
    and each market year's tie-break status (meta year_solves), meta stage2_status and tie_break_status, and the stage-1
    and overall status of every L3 solve (meta["l3_solves"]). A window start that stopped but could not beat the chosen
    plan leaves the overall status optimal."""
    m = solution.meta
    statuses = [solution.status, m.get("stage2_status"), m.get("tie_break_status"), *(m.get("statuses") or {}).values(),
                *(r.get("tie_break_status") for r in (m.get("year_solves") or {}).values())]
    for r in (m.get("l3_solves") or {}).values():
        statuses += [r["status"], r["npv_status"]]
    return "time_limit" in statuses


def gwe_clocks(solution, data, ctx) -> dict:
    """Cumulative GWe by 2040/2050/2060 on two clocks: ordered (order year: the learning and criterion clock) and in
    service (data.plants.delivery_year: construction and the interconnection lead)."""
    gwe = int(data.modules_per_plant) * float(ctx.cfg["plant"]["module_mwe"]) / 1000.0
    built = solution.plants.merge(data.plants[["region", "mode", "year", "delivery_year"]], on=["region", "mode", "year"])
    n = built.n_plants.astype(float)
    cum = lambda when: {y: float(n[when <= y].sum()) * gwe for y in GWE_YEARS}  # noqa: E731
    return dict(ordered_gwe_by_year=cum(built.year), inservice_gwe_by_year=cum(built.delivery_year))


def policy_flags(ctx, sunset: int | None) -> dict:
    """A carbon price or a mandated premium is general policy, not project support, so the criterion
    ignores it; flag that willingness to pay after the support sunset depends on it, and by how much: the volume-weighted
    mean, over segments and the years after the sunset, of wtp_full minus wtp_full without these two terms."""
    terms = {k: float(getattr(ctx.policy, k, 0.0)) for _, k in MARKET_SUPPORT if float(getattr(ctx.policy, k, 0.0)) > 0.0}
    uplift = 0.0
    if terms:
        base = wtp_table(ctx.segments, ctx.segment_prices, ctx.cfg, SimpleNamespace(carbon_usd_per_t=0.0, mandated_premium_usd_per_mwh=0.0))
        w = ctx.wtp[["segment_id", "year", "wtp_full"]].merge(base[["segment_id", "year", "wtp_full"]], on=["segment_id", "year"],
                                                              suffixes=("", "_base"))
        w = w[w.year > sunset] if sunset is not None else w
        vol = w.segment_id.map(ctx.segments.set_index("segment_id").volume_mw).to_numpy(float)
        uplift = float(((w.wtp_full - w.wtp_full_base).to_numpy(float) * vol).sum() / vol.sum()) if vol.sum() > 0 else 0.0
    return dict(market_support=[name for name, k in MARKET_SUPPORT if k in terms], wtp_policy_terms=terms,
                post_sunset_wtp_policy_dependent=bool(terms), wtp_policy_uplift_usd_per_mwh=uplift)


def support_reducible(solves: dict) -> float | None:
    """Post-sunset gap without minus with pre-sunset support (L3 solves postsunset_gap_no_support and postsunset_gap): the
    part of the gap that pre-sunset support removes. Only when both stage-1 values are exact: status optimal, or zero
    within ZERO_GAP_TOL_USD (a gap is >= 0, so a zero gap is optimal whatever the aggregated status says)."""
    def exact(name: str) -> bool:
        r = solves.get(name) or {}
        return r.get("value_usd") is not None and (r.get("status") == "optimal" or abs(float(r["value_usd"])) <= ZERO_GAP_TOL_USD)
    if exact("postsunset_gap") and exact("postsunset_gap_no_support"):
        return float(solves["postsunset_gap_no_support"]["value_usd"]) - float(solves["postsunset_gap"]["value_usd"])
    return None


def l3_summary(solves: dict, cfg: dict) -> dict:
    """Flat summary keys of the L3 solves (meta["l3_solves"], named by model.COMPANIONS), None where a solve did not run:
    per solve its stage-1 value (model.STAGE1_KEYS; the minimum support is an upper bound unless its status is optimal),
    lower bound (the solve's own; summary tightens min_support's), status, plan window start and idle plants; each
    post-sunset gap also valued at its window start (<name>_at_window_usd = value x (1 + base WACC)^(window start - base
    year), which takes out the discounting to the base year of a window that always sits at the horizon end); and the
    support-reducible part of the gap (support_reducible)."""
    w, base = float(cfg["finance"]["wacc"]), int(cfg["horizon"]["base_year"])
    out = {}
    for objective, name in model.COMPANIONS.items():
        key, r = model.STAGE1_KEYS[objective][0], solves.get(name) or {}
        v, start = r.get("value_usd"), r.get("window_start")
        out.update({key: v, f"{name}_lower_bound_usd": r.get("lower_bound_usd"), f"{name}_status": r.get("status"),
                    f"{name}_window_start": start, f"{name}_idle_plants": r.get("idle_plants")})
        if name != "min_support":
            out[f"{name}_at_window_usd"] = None if v is None or start is None else float(v) * (1.0 + w) ** (int(start) - base)
    out["postsunset_gap_support_reducible_usd"] = support_reducible(solves)
    return out


def colo_tables(ctx) -> dict:
    """Private-wire pool composition for the run outputs: pools (with site_regions, the regions their
    sites lie in), their sites, clusters and (segment, pool) cells."""
    co = ctx.colo
    pools = co.pools.copy()
    regions = co.sites.groupby("pool_id").site_region.agg(lambda s: ";".join(sorted(set(map(str, s)))))
    pools["site_regions"] = pools.pool_id.map(regions).fillna("")
    return dict(colo_pools=pools, colo_sites=co.sites, colo_clusters=co.clusters, colo_cells=co.cells)


def colo_summary(solution, ctx) -> dict:
    """Private-wire pools and their use: n_pools; pooled_colo_mw (colo-flagged MW of the pools' clusters); colo_cells_mw
    (what the (segment, pool) cells let the pools contract); unpooled_colo_mw (colo-flagged MW of clusters without a usable
    T1 site); n_pool_sites and n_pool_sites_across_border (sites outside their pool's region; the pool's plants still use
    its own region's slots); colo_plants and colo_contracted_mw, the solution's private-wire plants and contract MW."""
    p, c = solution.plants, solution.contracts
    built = float(p.n_plants[np.array([is_colo(m) for m in p["mode"]], dtype=bool)].sum()) if len(p) else 0.0
    signed = float(c.mw[np.array([is_colo(m) for m in c["mode"]], dtype=bool)].sum()) if len(c) else 0.0
    out = dict(colo_plants=built, colo_contracted_mw=signed)
    co = ctx.colo
    sites = co.sites.merge(co.pools[["pool_id", "region"]], on="pool_id", how="left")
    return dict(out, n_pools=int(len(co.pools)), pooled_colo_mw=float(co.pools.colo_mw.sum()), colo_cells_mw=float(co.cells.cap_mw.sum()),
                unpooled_colo_mw=float(co.unpooled_colo_mw), n_pool_sites=int(len(co.sites)),
                n_pool_sites_across_border=int((sites.site_region.astype(str) != sites.region.astype(str)).sum()))


def summary(solution, data, ctx, criterion: dict, cash: pd.DataFrame, fun: pd.DataFrame) -> dict:
    """Run summary, a flat dict but for the GWe clocks (gwe_clocks), the funnel, the candidate-tier
    composition, the policy terms and solver_meta. Lens public_min_support (runner.solve_public_min_support):
    support_lower_bound_usd = max(0, -bound) is proven (the dual bound, or the objective of an exact optimum; also without
    a plan), support_at_incumbent_usd = max(0, -objective) is what the plan found needs; the L3 solves' keys come from
    l3_summary, but min_support_lower_bound_usd is the larger of the min_support solve's own bound and
    support_lower_bound_usd: every L3 plan's post-sunset cohorts are >= 0, so its no-recovery support is at least
    max(0, -its NPV) (meta l3_solves keeps the solve's own bound). time_limit_hit: time_limit_hit, or, with a whole plan, a
    takeoff-year solve that stopped without settling its year (takeoff_undecided_years; takeoff_year is then an upper
    bound; without a whole plan the run makes no takeoff solves, runner.run); whether a value
    is proven is read from its status. unresolved: a market year failed (for any reason), or there is neither a plan nor a
    proof of infeasibility; it is not zero deployment.
    criterion_passed is the line criterion, main_criterion_passed the old planner's window criterion and
    main_window_gwe_<a>_<b> its unsupported GWe per window (criteria.evaluate). idle_plants: plants whose fill (delivered
    and merchant MW over output) is below model.IDLE_FILL. PVs come from the cash ledger in the objective's
    convention (cash_ledger attrs["pv"]): public_support_pv_usd is ITC, grants and PTC; guarantee_value_pv_usd is the
    plan's NPV minus its NPV at the base WACC throughout (the financing value of a loan guarantee, 0 without one); revenue
    by stream: revenue_split; all cash fields are None without a ledger (ledger_summary). Without a whole plan
    (whole_plan) the PLAN_FIELDS (deployment, criterion and takeoff) are None as well, and the GWe clocks hold None by
    year: not zero deployment (a failed market year's partial plan stays in the solution tables and solver_meta). Peak
    deficit and payback year: peak_deficit; private wires: colo_summary; contractable_by_25b_tier_mw:
    candidate_composition. No float in the summary is -0.0."""
    meta, obj, bnd = solution.meta, solution.objective_usd, solution.bound_usd
    l3 = solution.lens == "public_min_support"
    proven = bnd if bnd is not None else (obj if solution.status == "optimal" else None)   # a dual bound, or an exact optimum
    support_lb = max(0.0, -proven) if l3 and proven is not None else None
    l3_keys = l3_summary(meta.get("l3_solves") or {}, ctx.cfg)
    if support_lb is not None and l3_keys["min_support_lower_bound_usd"] is not None:
        l3_keys["min_support_lower_bound_usd"] = max(l3_keys["min_support_lower_bound_usd"], support_lb)
    ledger = meta.get("ledger_npv_usd")
    if ledger is None and len(solution.cohorts):
        ledger = float(solution.cohorts.npv_pv_usd.sum())
    out = dict(lens=solution.lens, policy=ctx.policy.case_id, status=solution.status,
               unresolved=meta.get("failed_year") is not None or (obj is None and solution.status != "infeasible"),
               failed_year=meta.get("failed_year"),
               objective_usd=obj, ledger_npv_usd=ledger, bound_usd=bnd, mip_gap=solution.mip_gap, solve_wall_s=solution.wall_s,
               time_limit_hit=time_limit_hit(solution) or (whole_plan(solution) and bool(criterion.get("takeoff_undecided_years"))),
               total_modules=criterion["total_modules"], first_order_year=criterion["first_order_year"],
               **gwe_clocks(solution, data, ctx), criterion_passed=criterion["passed"],
               main_criterion_passed=criterion["main_criterion_passed"],
               **{f"main_window_gwe_{a}_{b}": (criterion["main_window_gwe"] or {}).get(f"{a}_{b}") for a, b in criteria.MAIN_WINDOWS},
               first_window_start=criterion["first_window_start"], longest_run_years=criterion["longest_run_years"],
               takeoff_year=criterion["takeoff_year"], takeoff_undecided_years=criterion.get("takeoff_undecided_years") or [],
               sunset_year=criterion["sunset_year"], window_start=meta.get("window_start"),
               support_lower_bound_usd=support_lb,
               support_at_incumbent_usd=(max(0.0, -obj) if l3 and obj is not None else None),
               **l3_keys,
               **policy_flags(ctx, criterion["sunset_year"]),
               **ledger_summary(cash), idle_plants=meta.get("idle_plants"),
               **colo_summary(solution, ctx), contractable_by_25b_tier_mw=candidate_composition(ctx)[1],
               funnel_mw={k: None if pd.isna(v) else v for k, v in zip(fun.stage, fun.mw)}, solver_meta=solution.meta)
    if not whole_plan(solution):
        out.update(dict.fromkeys(PLAN_FIELDS), **{k: dict.fromkeys(GWE_YEARS) for k in GWE_CLOCKS})
    return _clean(out)
