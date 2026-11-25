# %% ed1
# Extended Data Fig. 1 | Candidate data-centre demand: when it arrives nationally (a) and by region (b, a region-by-
# year heat map with the regional totals and the share arrived by 2033 as aligned margins; a sits on the same year
# columns as b), and what buyers pay today (c). The buyer split by region is in Fig. 2c.
from matplotlib.colors import BoundaryNorm, ListedColormap

# Compact layout: a over b on the same year columns, c top right with its right edge on b_by33's; the colour key is
# one strip under b with the class labels inside its cells.
LAYOUT_ED1 = dict(
    height=89,
    a=(22, 1.8, 92, 22), a_ylim=19.3, c=(136, 1.8, 42, 22),
    b=(22, 37.0, 92, 40), b_tot=(118, 37.0, 24, 40), b_by33=(148, 37.0, 30, 40),
    key=(22, 84.6, 45, 3.0),
    heads=dict(a=(0, 0.4, "Six-tenths of candidate load arrives by 2033"), c=(124, 0.4, "Buyers' baseline prices at arrival"),
               b=(0, 34.3, "When each region's candidate load arrives")),
)
ARRIVAL_BOUNDS = [0, 2.5, 5, 10, 15, 100]       # % of a region's own candidate load arriving in the year
ARRIVAL_LABELS = ["<2.5", "2.5–5", "5–10", "10–15", "≥15"]


def ed1():
    L = LAYOUT_ED1
    cv = Canvas("ed1", L["height"])
    for k_, (x_, y_, t_) in L["heads"].items():
        cv.head(k_, x_, y_, t_)
    arr = sd("ED1_arrival_by_region")
    pv = arr.pivot_table(index="region", columns="arrival_year", values="candidate_load_mw", aggfunc="sum")
    pv = pv.reindex(REGION_ORDER) / 1000
    years = pv.columns.to_numpy()
    xlim = (years[0] - 0.5, years[-1] + 0.5)
    xticks = [2027, 2030, 2033, 2036, 2039]

    # ---------------------------------------------------------------------------------------------- a, national arrivals
    yr = pv.sum(axis=0)
    total, by33 = float(yr.sum()), float(yr[yr.index <= 2033].sum())
    assert abs(total - N["candidate_gw"]) < 0.05
    ax = cv.ax("a", L["a"])
    early = yr.index <= 2033
    ax.bar(yr.index[early], yr.values[early], width=0.74, color=C.demand.M, lw=0, zorder=2)
    ax.bar(yr.index[~early], yr.values[~early], width=0.74, color=C.demand.F, lw=0, zorder=2)
    pk = yr.idxmax()
    M.label(ax, pk, yr[pk] + 0.4, fmt(yr[pk]), ha="center", va="bottom")
    M.bracket(ax, years[0] - 0.37, 2033.37, 17.6, 0.8, f"{fmt(by33)} GW by 2033")
    M.bracket(ax, 2033.63, years[-1] + 0.37, 17.6, 0.8, f"{fmt(total - by33)} GW later")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, L["a_ylim"])
    ax.set_yticks([0, 5, 10, 15])
    ax.spines["left"].set_bounds(0, 15)
    ax.set_xticks(xticks)
    ax.set_ylabel("Arriving (GW)")

    # ---------------------------------------------------------------------------------------------- b, region x year
    tot = pv.sum(axis=1)
    share = pv.div(tot, axis=0) * 100
    reg_by33 = share.loc[:, :2033].sum(axis=1)
    n = len(pv)
    ramp = M.seq_cmap("demand", start_white=False)
    cols = [ramp(v) for v in (0.08, 0.3, 0.5, 0.72, 0.95)]
    cmap, norm = ListedColormap(cols), BoundaryNorm(ARRIVAL_BOUNDS, len(cols))
    bx = cv.ax("b", L["b"])
    z = np.ma.masked_invalid(share.to_numpy())
    bx.pcolormesh(np.r_[years - 0.5, years[-1] + 0.5], np.arange(n + 1) - 0.5, z, cmap=cmap, norm=norm,
                  edgecolors=WHITE, linewidth=LW.sep)
    for i, j in zip(*np.where(np.isnan(share.to_numpy()))):     # no load arrives in that region and year: a dash
        bx.plot([years[j] - 0.12, years[j] + 0.12], [i, i], color=C.ctx.M, lw=LW.guide, solid_capstyle="butt")
    bx.set_ylim(n - 0.5, -0.5)
    bx.set_xlim(*xlim)
    bx.set_yticks(range(n))
    bx.set_yticklabels(pv.index)
    bx.set_xticks(xticks)
    for s_ in ("left", "bottom"):
        bx.spines[s_].set_visible(False)
    bx.tick_params(axis="both", length=0)
    bx.set_xlabel("Arrival year")
    bx.axvline(2033.5, color=INK, lw=LW.guide)
    M.label(bx, 2033.35, -0.7, "arrived by 2033", ha="right", va="bottom", clip_on=False)
    bx.axvline(2034.5, color=C.supply.M, lw=LW.guide, ls=DASH.guide)
    M.label(bx, 2034.65, -0.7, "first plant deliveries, 2035", ha="left", va="bottom", clip_on=False)
    # margins: regional total (bar) and share arrived by 2033 (dot, national guide)
    tx = cv.ax("b_tot", L["b_tot"], sharey=bx)
    tx.barh(range(n), tot, height=0.5, color=C.demand.F, lw=0)
    for yi, v in enumerate(tot):
        M.label(tx, v + 0.8, yi, fmt(v))
    tx.set_xlim(0, 36)
    tx.set_xticks([0, 30])
    tx.tick_params(axis="y", left=False, labelleft=False)
    tx.spines["left"].set_visible(False)
    tx.set_xlabel("Total (GW)")
    sx = cv.ax("b_by33", L["b_by33"], sharey=bx)
    nat = by33 / total * 100
    sx.axvline(nat, color=C.ctx.M, lw=LW.guide, ls=DASH.guide)
    M.label(sx, nat, -0.7, f"US {fmt(nat, 0)}", ha="center", va="bottom", clip_on=False)
    sx.hlines(range(n), 0, reg_by33, color=C.demand.F, lw=LW.secondary)
    M.dot(sx, reg_by33, range(n), C.demand.D)
    for yi, v in enumerate(reg_by33):
        M.label(sx, v + 5, yi, f"{fmt(v, 0)}",                  # halo breaks the national line
                bbox=dict(boxstyle="square,pad=0.08", facecolor=WHITE, edgecolor="none"))
    sx.set_xlim(0, 100)
    sx.set_xticks([0, 50, 100])
    sx.tick_params(axis="y", left=False, labelleft=False)
    sx.spines["left"].set_visible(False)
    sx.set_xlabel("Arrived by 2033 (%)")
    # colour key
    kx = cv.ax("key", L["key"])
    for i, c in enumerate(cols):
        kx.add_patch(Rectangle((i, 0), 1, 1, facecolor=c, edgecolor=WHITE, lw=LW.sep))
    kx.set_xlim(0, len(cols))
    kx.set_ylim(0, 1)
    kx.axis("off")
    for i, (lab, c) in enumerate(zip(ARRIVAL_LABELS, cols)):
        M.label(kx, i + 0.5, 0.5, lab, ha="center", va="center", color=M.text_on(c))
    M.label(kx, len(cols) + 0.15, 0.5, "% of the region's candidate load arriving in the year; –, none", va="center")

    # ---------------------------------------------------------------------------------------------- c, baseline price
    bp = sd("ED1_baseline_price_at_arrival").sort_values("baseline_price_usd_per_mwh")
    pr = bp.baseline_price_usd_per_mwh.to_numpy()
    cw = (bp.candidate_load_mw.cumsum() / bp.candidate_load_mw.sum()).to_numpy()
    p50, p90 = (float(pr[np.searchsorted(cw, x)]) for x in (0.5, 0.9))
    buyer = sd("Fig3a_buyer_price").set_index("statistic").usd_per_mwh
    assert abs(p50 - buyer["median"]) < 0.05 and abs(p90 - buyer["90th percentile"]) < 0.05
    assert pr.min() > 25 and pr.max() < 80
    cx = cv.ax("c", L["c"])
    M.buyers_band(cx, p50, p90, orient="v", alpha=0.55)
    cx.step(np.r_[25, pr, 80], np.r_[0, cw, 1] * 100, where="post", color=C.demand.D, lw=LW.primary, zorder=3)
    M.dot(cx, [p50, p90], [50, 90], INK, zorder=5)
    M.label(cx, p50 + 1.5, 47, f"Median {fmt(p50)}", ha="left", va="top")
    M.label(cx, p90 - 1.2, 93, f"90th percentile {fmt(p90)}", ha="right", va="bottom")
    cx.set_xlim(25, 80)
    cx.set_ylim(0, 104)
    cx.set_xticks([30, 50, 70])
    cx.set_yticks([0, 50, 100])
    cx.set_xlabel("Baseline price in arrival year\n(USD per MWh)", linespacing=1.15)
    cx.set_ylabel("Share of load (%)")
    return cv


K.save(ed1().fig, "ed1_demand", OUT_ED)
