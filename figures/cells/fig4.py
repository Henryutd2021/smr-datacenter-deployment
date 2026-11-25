# %% fig4
import matplotlib as mpl  # noqa: E402
import os  # noqa: E402
# Fig. 4 | Two clocks: when demand can be won and when factories and sites can supply it.
# a (hero) the two clocks by order year on one side of one baseline: load open to new orders (bars) under the load that
# factory output can serve (a ceiling line with a light fill), phase brackets on top, the reference ITC as a strip
# under the axis; b the optimised plans on the same year axis, one strip of annual-order bars per revenue level under
# its factory ceiling (dark where orders take the whole factory output), with two margins (plants per plan, cost
# reduction of the last plant); c site positions against factory output on a log axis, with a zero lane for the years
# in which late sites offer no position.
# Compact layout: a and c share their top, zero line and ITC strip; b sits 3 mm under a's axis title; the key for b's
# bars stands in b's header rows above the two margins (key_b, top-left corner in mm).
LAYOUT = dict(
    height=119,
    a=(11.5, 2, 121.5, 37), a_itc=(11.5, 40.4, 121.5, 2.2),
    b=(11.5, 51.9, 121.5, 58), b_tot=(136, 51.9, 15, 58), b_red=(156, 51.9, 18, 58),
    c=(148.5, 2, 30.4, 33.5), c0=(148.5, 36.6, 30.4, 2.4), c_itc=(148.5, 40.4, 30.4, 2.2),   # 2040 label ends at the edge
    key_b=(136, 53.0),
    heads=dict(a=(0, 0.4), b=(0, 50.3), c=(136, 0.4)),
)
ITC_ALPHA = K.ITC_ALPHA                            # opacity by credit rate, shared by every ITC strip (tokens)
CEILING = 25.0          # plants a year at the full height of a row strip in b
ROW_H = 0.85            # share of a row the ceiling of 25 plants reaches


def _itc_strip(ax, years, rates, x_hi=2060):
    for y_, r in zip(years, rates):
        if r > 0 and y_ <= x_hi:
            ax.add_patch(Rectangle((y_ - 0.5, 0), 1.0, 1, color=C.support.M, alpha=ITC_ALPHA[round(r, 3)], lw=0))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2.0)


def _f4_bars(ax, x, h, colour, width=0.72, zorder=2):
    """Bars; with F4A_GRAD=1 each bar fades from transparent at its foot to the bar colour at its top, opacity =
    linspace ** gamma (gamma 3 keeps the lower part almost empty and builds the colour quickly
    near the top). Over white this equals a white-to-colour ramp; over the factory area the area shows through instead of
    white stripes. F4A_GAMMA overrides gamma."""
    if os.environ.get("F4A_GRAD", "0") != "1":
        ax.bar(x, h, width=width, color=colour, lw=0, zorder=zorder)
        return
    gamma = float(os.environ.get("F4A_GAMMA", "3.0"))
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = mpl.colors.to_rgb(colour)
    rgba[:, 0, 3] = np.linspace(0, 1, 256) ** gamma
    for xi, hi in zip(x, h):
        if hi > 0:
            ax.imshow(rgba, extent=(xi - width / 2, xi + width / 2, 0, hi), origin="lower", aspect="auto",
                      interpolation="bilinear", zorder=zorder)


def _phase(ax, x0, x1, y, text, colour, h=0.8):
    """Phase bracket in neutral grey (structure, not data); its label is ink."""
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=colour, lw=LW.secondary, clip_on=False, zorder=6,
            solid_capstyle="butt")
    M.label(ax, (x0 + x1) / 2, y + 0.5, text, ha="center", va="bottom")


def fig4():
    L = LAYOUT
    cv = Canvas("fig4", L["height"])
    t = sd("Fig4a_procurement_and_factory")
    yrs = t.year.to_numpy()
    fp = t.first_purchase_mw.to_numpy() / 1000
    rn = t.renewal_mw.to_numpy() / 1000
    fac = t.factory_contract_gw.to_numpy()
    fplants = t.factory_plants.to_numpy()
    assert not ((fp > 0) & (rn > 0)).any()          # first purchases and renewals never fall in the same year

    # ---------------------------------------------------------------------------------------------- a (hero)
    ax = cv.ax("a", L["a"])
    xs = np.r_[yrs - 0.5, yrs[-1] + 0.5]
    ys = np.r_[fac, fac[-1]]
    ax.fill_between(xs, 0, ys, step="post", color=C.supply.L, lw=0, zorder=1)
    _f4_bars(ax, yrs, fp, C.time.F)
    _f4_bars(ax, yrs, rn, C.demand.F)
    ax.step(xs, ys, where="post", color=C.supply.D, lw=LW.primary, zorder=4)
    ax.set_xlim(2029.5, 2060.5)
    ax.set_xticks(range(2030, 2061, 5))
    ax.tick_params(labelbottom=False)
    ax.set_ylim(0, 33)
    ax.set_yticks([0, 10, 20])
    ax.set_ylabel("Load open to orders (GW)")
    # phase brackets replace a legend for the bars
    first_end = int(yrs[fp > 0].max())
    _phase(ax, 2029.6, first_end + 0.4, 30.0, f"First purchases {yrs[0]}–{str(first_end)[2:]}", INK2)
    _phase(ax, first_end + 0.6, 2054.4, 30.0, "Renewals after 15-year contracts", INK2)
    _phase(ax, 2054.6, 2060.4, 30.0, "Second renewals", INK2)
    # the 2030 contrast in one callout (orders placed in 2030 deliver in 2035)
    M.callout(ax, (2031.1, 21.6), f"{fmt(N['fp_2030_gw'])} vs {fmt(fac[0])} GW",
              "2030: load open to orders\nvs factory output", xy=(2030.25, 15.7))
    # the ceiling line, named where it stands clear of the bars
    M.label(ax, 2052.5, fac[-1] + 0.9, "Load that factory\noutput can serve", ha="center", va="bottom",
            linespacing=1.05)
    over = yrs[fac > (fp + rn)]
    assert set(over) == {2037, 2038, 2050, 2051, 2052, 2053, 2054}, over
    M.label(ax, 2052.5, 7.4, "exceeds\nopenings", ha="center", va="center", linespacing=1.05)
    share = N["renewal_only_share"] * 100
    M.label(ax, 2043.6, 25.2, f"{fmt(share)}% of candidate load\nreachable only at renewal", va="center",
            linespacing=1.1)
    ix = cv.ax("a_itc", L["a_itc"], sharex=ax)
    _itc_strip(ix, yrs, t.itc_rate)
    M.label(ix, 2036.2, 0.5, "Reference ITC: 30% to 2033, then 22.5% and 15%", va="center")
    ix.set_xlabel("Order year (delivery five years later)", labelpad=1.5)
    cv.head("a", *L["heads"]["a"], "Openings come before factory output")

    # ---------------------------------------------------------------------------------------------- b
    op = sd("Fig4b_order_paths")
    levels = sorted(op.additional_revenue.unique())[::-1]            # 150 on top, next to panel a
    mat = op.pivot(index="additional_revenue", columns="order_year", values="plants").reindex(
        index=levels, columns=YEARS, fill_value=0).fillna(0).astype(int)
    nrow = len(levels)
    bx = cv.ax("b", L["b"], sharex=ax)
    base = np.arange(nrow) + 0.42                                      # baseline of each strip (y grows downwards)
    zero_years = [y for y in YEARS if (mat[y] == 0).all()]
    assert zero_years == [2037, 2051, 2052, 2053, 2054, 2059, 2060], zero_years
    n_cap = n_nz = 0
    for i, lv in enumerate(levels):
        top = base[i] - fplants / CEILING * ROW_H
        bx.step(np.r_[YEARS - 0.5, 2060.5], np.r_[top, top[-1]], where="post", color=C.supply.M, lw=LW.secondary,
                zorder=2)
        bx.plot([2029.5, 2060.5], [base[i], base[i]], color=RULE, lw=LW.grid, zorder=1)
        v = mat.loc[lv].to_numpy()
        atcap = (v == fplants) & (v > 0)
        n_cap += atcap.sum()
        n_nz += (v > 0).sum()
        for yr, n, c_ in zip(YEARS, v, atcap):
            if n:
                bx.add_patch(Rectangle((yr - 0.36, base[i]), 0.72, -n / CEILING * ROW_H,
                                       facecolor=C.comp.D if c_ else C.comp.F, lw=0, zorder=3))
    assert (n_cap, n_nz) == (47, 93), (n_cap, n_nz)
    # one scale for every strip (all rows use the same plants-per-row height): 10 plants, in the empty end of the
    # bottom row, below that row's factory ceiling
    i_sc, n_sc = nrow - 1, 10
    assert mat.loc[levels[i_sc], 2050:].sum() == 0 and fplants[-1] > n_sc
    y0_, y1_ = base[i_sc], base[i_sc] - n_sc / CEILING * ROW_H
    bx.plot([2060.0, 2060.0], [y0_, y1_], color=INK2, lw=LW.secondary, zorder=4, solid_capstyle="butt")
    for yv in (y0_, y1_):
        bx.plot([2059.75, 2060.25], [yv, yv], color=INK2, lw=LW.secondary, zorder=4, solid_capstyle="butt")
    M.label(bx, 2059.5, (y0_ + y1_) / 2, f"{n_sc} plants", ha="right", va="center", color=INK2)
    yc = base - 0.5 * ROW_H * 0.5                                      # row label height: middle of a half-full strip
    bx.set_ylim(nrow - 0.45, -1.5)
    bx.set_yticks(yc)
    bx.set_yticklabels([fmt(v, 0 if v == 150 else 1) for v in levels])
    bx.tick_params(axis="y", length=0)
    bx.set_ylabel("Additional revenue (USD per MWh)")
    bx.yaxis.set_label_coords(-0.072, 0.42)
    bx.spines["left"].set_visible(False)
    bx.set_xticks(range(2030, 2061, 5))
    bx.set_xlabel("Order year")
    # years in which no plan orders: named once, above the strips
    # no label over 2037: between the dotted lines it would read as covering 2035-2038, when plans at >=115.5
    # order in 2035, 2036 and 2038
    for x0, x1, ha in [(2051, 2054, "center"), (2059, 2060, "right")]:
        M.label(bx, x1 + 0.45 if ha == "right" else (x0 + x1) / 2, -0.55, "No orders", ha=ha, va="bottom", color=INK2)
    # identical first five years and the renewal-driven order book
    same = [lv for lv in levels if (mat.loc[lv, 2030:2034].to_numpy() == fplants[:5]).all()]
    assert same == [150.0, 135.5, 125.5, 115.5, 105.5], same
    M.bracket(bx, 2029.6, 2034.4, -0.92, -0.14, color=INK2, lw=LW.secondary)
    M.label(bx, 2032.0, -0.99, f"Plans ≥105.5 take the entire\nfactory output: {sum(fplants[:5])} plants",
            ha="center", va="bottom", linespacing=1.05)
    late, tot150 = N["post2039_by_level"]["150.0"], N["plants_by_level"]["150.0"]
    assert late == int(mat.loc[150.0, 2039:].sum())
    M.bracket(bx, 2038.6, 2060.4, -0.92, -0.14, color=INK2, lw=LW.secondary)
    M.label(bx, 2049.5, -0.99, f"From 2039, at renewal: {late} of {tot150} plants at 150", ha="center", va="bottom")
    for xv in (2034.5, 2038.5):
        bx.plot([xv, xv], [nrow - 0.45, -0.78], color=INK2, lw=LW.guide, ls=DASH.guide, zorder=0)
    # key for the bar tiers and the ceiling, stacked in b's header rows above the margins
    kx, ky = L["key_b"]
    for i, (kind, colour, name) in enumerate([("bar", C.comp.D, "Orders = factory output"),
                                               ("bar", C.comp.F, "Below factory output"),
                                               ("line", C.supply.M, "Factory output")]):
        yk = ky + i * 2.45
        if kind == "bar":
            cv.rect(kx, yk - 0.8, 2.4, 1.6, facecolor=colour, lw=0)
        else:
            cv.line([kx, kx + 2.4], [yk, yk], color=colour, lw=LW.secondary)
        cv.text(kx + 3.2, yk, name, va="center")
    # margins on the same rows
    tot = mat.sum(axis=1)
    tl = op.groupby("additional_revenue").time_limited.first()
    tb = cv.ax("b_tot", L["b_tot"], sharey=bx)
    tb.barh(yc, tot.to_numpy(), height=0.36, color=C.comp.F, lw=0)
    for i, lv in enumerate(levels):
        M.label(tb, tot[lv] + 7, yc[i], f"{int(tot[lv])}" + ("†" if tl[lv] else ""), va="center")
    tb.set_xlim(0, 200)
    tb.set_xticks([0, 100, 200])
    tb.tick_params(axis="y", left=False, labelleft=False)
    tb.spines["left"].set_visible(False)
    tb.set_xlabel("Plants")
    lp = sd("Fig4c_last_plant").set_index("additional_revenue")
    for lv in levels:
        assert int(lp.loc[lv, "plants"]) == int(tot[lv]), lv
    red = np.array([(1 - lp.loc[lv, "last_plant_cost"] / N["foak_usd_per_kw"]) * 100 for lv in levels])
    rx = cv.ax("b_red", L["b_red"], sharey=bx)
    rx.plot(red, yc, color=C.comp.F, lw=LW.secondary, zorder=2)
    M.dot(rx, red, yc, C.comp.D, zorder=4)
    for i in range(nrow):
        M.label(rx, red[i] + 1.5, yc[i], fmt(red[i]), va="center")
    rx.set_xlim(0, 22)
    rx.set_xticks([0, 10, 20])
    rx.tick_params(axis="y", left=False, labelleft=False)
    rx.spines["left"].set_visible(False)
    rx.set_xlabel("Last-plant cost\nreduction (%)", linespacing=1.15)
    cv.head("b", *L["heads"]["b"], "Optimized orders follow both clocks")

    # ---------------------------------------------------------------------------------------------- c
    so = sd("Fig4a_site_openings").set_index("earliest_order_year").plant_positions
    yy = np.arange(2030, 2041)
    pos = np.array([so[so.index <= y].sum() for y in yy], dtype=float)
    pos3 = np.array([so[so.index + 3 <= y].sum() for y in yy], dtype=float)
    fac_c = np.cumsum(t.set_index("year").factory_plants.reindex(yy).to_numpy()).astype(float)
    early, by34 = int(pos[yy == 2032][0]), int(fac_c[yy == 2034][0])
    assert (early, by34) == (131, 13), (early, by34)
    cx = cv.ax("c", L["c"])
    xe = np.r_[yy - 0.5, yy[-1] + 0.5]
    st = lambda v: np.r_[v, v[-1]]  # noqa: E731
    cx.step(xe, st(pos), where="post", color=C.supply.M, lw=LW.primary, zorder=3)
    cx.step(xe, st(np.where(pos3 > 0, pos3, np.nan)), where="post", color=C.supply.M, lw=LW.secondary,
            ls=DASH.guide, zorder=3)
    cx.step(xe, st(fac_c), where="post", color=C.supply.D, lw=LW.primary, zorder=4)
    cx.set_yscale("log")
    cx.set_ylim(1, 1e5)
    cx.set_yticks([1, 10, 100, 1000, 10000])
    cx.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    cx.minorticks_off()
    cx.set_xlim(2029.5, 2040.5)
    cx.set_xticks([2030, 2035, 2040])
    cx.tick_params(labelbottom=False)
    cx.set_ylabel("Plants or positions\n(cumulative)", linespacing=1.3)
    # direct labels and the two numbers the article compares (131 early positions, 13 plants by 2034)
    M.label(cx, 2036.0, 3.2e4, "Positions", va="bottom", ha="center")
    M.label(cx, 2035.75, 6.0e3, "3 years\nlater", va="top", linespacing=1.05)
    M.label(cx, 2040.4, 3.0, "Factory\noutput", ha="right", va="bottom", linespacing=1.05)
    M.label(cx, 2031.2, early * 1.45, f"{early}", ha="center", va="bottom")
    M.label(cx, 2034.0, by34 / 1.5, f"{by34}", ha="center", va="top")
    c0 = cv.ax("c0", L["c0"], sharex=cx)
    c0.plot([2029.5, 2032.5], [0.5, 0.5], color=C.supply.M, lw=LW.secondary, ls=DASH.guide)
    c0.set_ylim(0, 1)
    c0.set_yticks([0.5])
    c0.set_yticklabels(["0"])
    c0.tick_params(labelbottom=False, bottom=False)
    c0.spines["bottom"].set_visible(False)
    # the zero lane of the dashed (sites three years later) line: no plant position is open before 2033
    M.label(c0, 2032.75, 0.5, "none open before 2033", va="center", color=INK2)
    cix = cv.ax("c_itc", L["c_itc"], sharex=cx)
    _itc_strip(cix, t.year, t.itc_rate, x_hi=2040)
    # the strip named in place, as in a (the label ends inside the right edge of the canvas)
    M.label(cix, 2035.75, 0.5, "Reference ITC", va="center")
    cix.set_xticks([2030, 2035, 2040])
    cix.set_xlabel("Order year", labelpad=1.5)
    lv3 = N["lever|Sites ready 3 years later|105.5"]
    assert N["plants_by_level"]["105.5"] == 13
    M.label(cx, 2035.75, 1.2e3, f"13 → {lv3['plants']} plants\nat 105.5 USD\nper MWh", va="top", linespacing=1.05)
    cv.head("c", *L["heads"]["c"], "Sites bind only if late")
    return cv


K.save(fig4().fig, "fig4_two_clocks", OUT_MAIN)
