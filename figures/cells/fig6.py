# %% fig6
# Fig. 6 | What adds reactor orders. a (hero) one message: revenue, demand, siting, timing and policy
# move a plan along the reference cost curve; only learning moves the curve down. Every non-learning plan sits on the
# reference curve in its group colour (circles 105.5, squares 150 USD per MWh); the reference plan's revenue ladder is
# written along the curve itself (higher revenue, further along the same curve); one data arrow shows learning lowering
# the curve at the capacity of the 150 plans. 10% system learning, the planning convention, lies below the axis at 100 GW
# (triangle, the shared "beyond the axis" mark), so the cost axis can tighten on the three component curves.
# b every single change by name: a stem from its revenue level's own reference plan to the change, in two windows
# (near entry and at 150; the 150 window is magnified with its own ticks), with the values in two columns.
# Layout: a and b side by side. a is about 92 mm wide with a tall plot so the curves bend; its key sits in two
# columns in the empty lower left of the axes. b has vertical group names on thin brackets in the group colour
# (b_grp_x: label centre and bracket, in mm), row names of at most about 31 characters, and its x axis on a's x axis.
LAYOUT = dict(
    height=92,   # tall enough for every row of b at the common row spacing
    a=(9.2, 2, 83.8, 80), a_xlim=(0.9, 150), a_ylim=(6.95, 10.85),   # 150: fits the all-unannounced plan (132 GW)
    b_top=8.6, b_bottom=82, b_x=129.5, b_lo=(-1.5, 80), b_hi=(84.5, 95.5), b_w=(22.5, 10.5), b_gap=3.0,
    b_cols=(171.6, 178.4), b_grp_x=(100.1, 102.6), b_grp_gap=0.7,
    heads=dict(a=(0, 0.4, "Orders move along the cost curve; learning moves the curve"),
               b=(97.3, 0.4, "What each change adds near entry and at 150 USD per MWh")),   # added demand keeps adding
)
# display groups = the groups of the Source Data (Fig6b_single_changes)
# (plant positions belong to demand and land; siting screen, site timing and factory ramp to timing and supply)
GROUP_OF = {"Reference": "Reference", "Half of unannounced load": "Demand and land",
            "All unannounced load": "Demand and land", "Renewal always open": "Demand and land",
            "Purchase windows 2 years longer": "Demand and land", "Plant positions x100": "Demand and land",
            "Plant positions halved": "Demand and land", "Strict siting screen": "Timing and supply",
            "Sites ready 3 years later": "Timing and supply", "Faster manufacturing ramp": "Timing and supply",
            "Faster learning": "Learning", "Broader learning coverage": "Learning", "No support": "Policy",
            "Extended ITC": "Policy", "Carbon price instead of ITC": "Policy", "ITC plus carbon price": "Policy"}
GROUP_COLOUR = {"Reference": C.comp.D, "Demand and land": C.demand.M, "Timing and supply": C.supply.M,
                "Learning": C.comp.M, "Policy": C.support.M}
FIG6_ORDER = list(GROUP_OF)
# "Purchase windows": the extension applies to the first-purchase window and to every renewal window
ROW_LABEL = {"Plant positions x100": "Plant positions ×100", "Purchase windows 2 years longer": "Purchase windows\n+2 years",
             "Carbon price instead of ITC": "Carbon price, no ITC"}
CARBON = ("Carbon price instead of ITC", "ITC plus carbon price")
# the two plans with half or all of the unannounced load added (supplementary batch supplement_unannounced_2026-11-24)
UNANN = ("Half of unannounced load", "All unannounced load")
# vertical group names in b; the two long names on two lines so each stays within its bracket's rows
GROUP_NAME = {"Demand and land": "Demand\nand land", "Timing and supply": "Timing\nand supply"}


def _colour(change):
    """One colour per change in both panels: carbon price brown (with or without the ITC), else its group colour."""
    return C.carbon.M if change in CARBON else GROUP_COLOUR[GROUP_OF[change]]


def fig6():
    L = LAYOUT
    cv = Canvas("fig6", L["height"])
    pos, cur, single = sd("Fig6a_plan_positions"), sd("Fig6a_cost_curves"), sd("Fig6_single_changes")
    s10 = sd("Fig3d_learning_representations").set_index("representation").loc["System learning 10%"]
    foak = float(cur[(cur.curve == "reference") & (cur.plant == 1)].plant_cost_usd_per_kw.iloc[0]) / 1000
    lo, hi = 105.5, 150.0
    g = lambda ch, lv: pos[(pos.change == ch) & (pos.additional_revenue == lv)].iloc[0]  # noqa: E731
    k = lambda r: r.last_plant_cost_usd_per_kw / 1000  # noqa: E731
    red = lambda c: (1 - c / foak) * 100  # noqa: E731   reduction from the first plant, %

    # ---------------------------------------------------------------------------------------------- a (hero)
    ax = cv.ax("a", L["a"])
    (x0a, x1a), (y0a, y1a) = L["a_xlim"], L["a_ylim"]
    styles = {"reference": (C.comp.D, "-"), "broader": (C.comp.M, DASH.dot), "faster": (C.comp.M, DASH.guide)}
    cy = {}
    xs = np.geomspace(x0a, x1a, 240)
    for key, (col, ls) in styles.items():
        c = cur[cur.curve == key].sort_values("cum_gw")
        cy[key] = lambda x, c=c: np.interp(np.log(x), np.log(c.cum_gw), c.plant_cost_usd_per_kw / 1000)
        ax.plot(xs, cy[key](xs), color=col, ls=ls, lw=LW.primary, zorder=3)
    ref_c = cy["reference"]
    # revenue ladder written along the reference curve: where the reference plan lands at each additional revenue
    lad = pos[pos.group == "Revenue ladder"].sort_values("additional_revenue")
    for r in lad.itertuples():
        if r.additional_revenue == hi:
            continue                                     # the 150 plan is named by the band note
        yc = float(ref_c(r.ordered_gw))
        ax.plot([r.ordered_gw] * 2, [yc + 0.05, yc + 0.13], color=INK2, lw=LW.guide, zorder=3.5)
        M.label(ax, r.ordered_gw, yc + 0.15, fmt(r.additional_revenue, 1 if r.additional_revenue % 1 else 0),
                ha="center", va="bottom", color=INK2)
    # 150: the twelve reference-curve plans as one band on the curve, named with the ladder's unit
    on_ref = pos[(pos.additional_revenue == hi) & (pos.group != "Revenue ladder") & (pos.curve == "reference")
                 & ~pos.change.isin(UNANN)]
    bx0, bx1 = on_ref.ordered_gw.min(), on_ref.ordered_gw.max()
    bxs = np.geomspace(bx0, bx1, 40)
    ax.fill_between(bxs, ref_c(bxs) - 0.075, ref_c(bxs) + 0.075, color=C.comp.F, lw=0, zorder=2.8)
    red150 = red(on_ref.last_plant_cost_usd_per_kw.max() / 1000)
    xb_, yb_ = float(np.sqrt(bx0 * bx1)), float(ref_c(np.sqrt(bx0 * bx1)))
    ua = [g(ch, hi) for ch in UNANN]   # the plans with added unannounced load, further along the same curve
    M.label(ax, x1a * 0.985, 10.3, f"150 USD per MWh: {len(on_ref)} plans\non this curve, {fmt(bx0)}–{fmt(bx1)} GW, −{fmt(red150, 0)}%"
            f"\nSquares to the right: unannounced load, −{fmt(red(k(ua[0])), 0)}%, −{fmt(red(k(ua[1])), 0)}%",
            ha="right", va="bottom", linespacing=1.1)
    M.leader(ax, (xb_, 10.27), (xb_, yb_ + 0.1))
    for r in ua:                       # squares in the other-change grey, named by the note above
        M.dot(ax, r.ordered_gw, k(r), _colour(r.change), marker="s", zorder=6)
    # 105.5: every non-learning plan on the reference curve, in its group colour
    on105 = pos[(pos.additional_revenue == lo) & (pos.curve == "reference") & (pos.group != "Revenue ladder")
                & (pos.change != "Reference") & (pos.ordered_gw > 0)]
    for r in on105.itertuples():
        M.dot(ax, r.ordered_gw, k(r), _colour(r.change), zorder=6)
    ref = g("Reference", lo)
    M.dot(ax, ref.ordered_gw, k(ref), C.comp.D, size="L", zorder=7)
    small = on105[on105.group.isin(["Demand and land", "Timing and supply"])]
    sx0, sx1 = small.ordered_gw.min(), small.ordered_gw.max()
    # named after the two Source Data groups the bracket spans (demand and land, timing and supply)
    M.bracket(ax, sx0, sx1, 10.5, 0.07, f"Demand, land, timing and supply: {fmt(sx0)}–{fmt(sx1)} GW", text_dy=0.03)
    pol = on105[on105.group == "Policy"]
    px0, px1 = pol.ordered_gw.min(), pol.ordered_gw.max()
    M.bracket(ax, px0, px1, 9.55, 0.07)
    M.label(ax, px1, 9.58, "Longer-lasting policy", ha="right", va="bottom")
    # learning: plans on their own, lower curves (circle 105.5, square 150) and one data arrow at the 150 capacity
    for ch in ("Faster learning", "Broader learning coverage"):
        for lv, mk in ((lo, "o"), (hi, "s")):
            r = g(ch, lv)
            M.dot(ax, r.ordered_gw, k(r), C.comp.M, marker=mk, zorder=7)
    fb, ff = g("Broader learning coverage", hi), g("Faster learning", hi)
    xa = ff.ordered_gw
    M.arrow(ax, (xa, float(ref_c(xa)) - 0.11), (xa, k(ff) + 0.08), kind="data", color=C.comp.D, zorder=6.5)
    # the drop is read against the reference plans at the same capacity; both percentages are from the first plant
    M.label(ax, xa * 0.92, 8.77, f"Learning at {fmt(xa, 0)} GW:\n−{fmt(red(k(fb)), 0)} to −{fmt(red(k(ff)), 0)}%\n"
            f"(reference −{fmt(red150, 0)}%)", ha="right", va="center", linespacing=1.1)
    # planning convention: 10% system learning lies below the axis at 100 GW; the triangle's tip touches the bottom
    # spine from inside (offset up by half the marker height plus its edge); the key names it
    from matplotlib.transforms import ScaledTranslation
    up = ScaledTranslation(0, (M.msize("M", "v") / 2 + K.MK.edge / 2) / 72, cv.fig.dpi_scale_trans)
    M.dot(ax, 100, y0a, C.sys.S, marker="v", zorder=7, transform=ax.transData + up)
    M.label(ax, 100 / 1.06, y0a + 0.07, f"−{fmt(s10.reduction_at_100gw * 100)}%, below axis", ha="right", va="center")
    # the panel's message for every non-learning plan, by the reference curve in the empty stretch past the bracket
    M.label(ax, 7.3, 10.1, "Every other change: along this curve", ha="left", va="center", color=INK2)
    # key in two columns in the empty lower left: curves | plan revenue and the planning convention; the ladder's
    # sample tick and number spans both columns underneath
    kx, k2, ky, dy, ln = 0.012, 0.47, 0.205, 0.046, 0.055
    for i, (key, name) in enumerate((("reference", "Component learning (reference)"), ("broader", "Broader learning coverage"),
                                     ("faster", "Faster learning"))):
        col, ls = styles[key]
        M.key_line(ax, kx, ky - i * dy, name, col, ls=ls, length=ln, gap=0.012)
    for i, (mk, colr, txt) in enumerate((("o", INK2, "105.5 USD per MWh"), ("s", INK2, "150 USD per MWh"),
                                         ("v", C.sys.S, "System learning 10%, 100 GW"))):
        M.key_line(ax, k2, ky - i * dy, txt, colr, marker=mk, length=ln, gap=0.012)
    # marker colour, one row above the two columns (learning changes purple, every other change grey)
    other = {_colour(c) for c in FIG6_ORDER if GROUP_OF[c] not in ("Reference", "Learning")}
    assert len(other) == 1, other                      # the role table draws every non-learning change in one grey
    # both entries in the left part of the row, clear of the faster-learning curve and its plans
    t_ = M.key_line(ax, kx, ky + dy, "Learning changes", C.comp.M, marker="o", length=ln, gap=0.012)
    w_ = t_.get_window_extent(cv.fig.canvas.get_renderer()).width / (L["a"][2] / 25.4 * cv.fig.dpi)
    M.key_line(ax, kx + ln + 0.012 + w_ + 0.045, ky + dy, "Other changes", other.pop(), marker="o", length=ln, gap=0.012)
    yk, xt = ky - 3 * dy, kx + ln / 2
    ax.plot([xt, xt], [yk - 0.017, yk - 0.004], color=INK2, lw=LW.guide, transform=ax.transAxes, clip_on=False, zorder=6)
    ax.text(xt, yk - 0.001, "85.5", transform=ax.transAxes, ha="center", va="bottom", fontsize=FS.t2, color=INK2, zorder=6)
    ax.text(kx + ln + 0.012, yk, "Additional revenue of the reference plan (USD per MWh)", transform=ax.transAxes, ha="left",
            va="center", fontsize=FS.t2, color=INK, zorder=6)
    M.log_capacity_axis(ax, lim=(x0a, x1a))
    ax.set_ylim(y0a, y1a)
    ax.set_yticks([7, 8, 9, 10])
    ax.set_ylabel("Cost of the last plant ordered (thousand USD per kW)")
    cv.head("a", *L["heads"]["a"][:2], L["heads"]["a"][2])

    # ---------------------------------------------------------------------------------------------- b
    # one row per change; in each window a stem runs from that revenue level's reference plan to the change
    rows_y, y, last = {}, 0.0, None
    for ch in FIG6_ORDER:
        grp = GROUP_OF[ch]
        if last is not None and grp != last:
            y += L["b_grp_gap"]
        rows_y[ch] = y
        last = grp
        y += 1.0
    ylim = (y - 0.4, -0.7)
    span = ylim[0] - ylim[1]
    T, X0 = L["b_top"], L["b_x"]
    H = L["b_bottom"] - T
    wl, wh = L["b_w"]
    b1 = cv.ax("b1", (X0, T, wl, H))
    b2 = cv.ax("b2", (X0 + wl + L["b_gap"], T, wh, H))
    row_mm = lambda yy: T + (yy - ylim[1]) / span * H  # noqa: E731
    for bx, lim, lv in ((b1, L["b_lo"], lo), (b2, L["b_hi"], hi)):
        q = single[single.additional_revenue == lv].set_index("change")
        ref_v = float(q.loc["Reference"].ordered_gw)
        bx.axvline(ref_v, color=C.comp.D, lw=LW.guide, ls=DASH.dot, zorder=1.5)
        for ch in FIG6_ORDER:
            r = q.loc[ch]
            yy = rows_y[ch]
            if ch != "Reference" and abs(r.ordered_gw - ref_v) < 1e-9:
                M.dot(bx, r.ordered_gw, yy, INK2, marker="o" if lv == lo else "s", filled=False, zorder=5)
                continue
            if r.ordered_gw > lim[1]:                    # beyond the window, the shared beyond-axis mark
                bx.plot([ref_v, lim[1]], [yy, yy], color=_colour(ch), lw=LW.secondary, zorder=2, solid_capstyle="butt")
                M.dot(bx, lim[1], yy, _colour(ch), marker=">", zorder=5, clip_on=False)
                continue
            if ch != "Reference":
                bx.plot([ref_v, r.ordered_gw], [yy, yy], color=_colour(ch), lw=LW.secondary, zorder=2,
                        solid_capstyle="butt")
            M.dot(bx, r.ordered_gw, yy, _colour(ch), marker="o" if lv == lo else "s", zorder=5, clip_on=False)
        bx.set_ylim(*ylim)
        bx.set_xlim(*lim)
        bx.tick_params(axis="y", length=0)
        bx.spines["left"].set_visible(False)
    # average candidate load in the 150 window (ordered capacity is nameplate, candidate load is average demand)
    load = K.ANCHOR.candidate_load_gw
    b2.axvline(load, color=C.ctx.M, ls=DASH.guide, lw=LW.guide, zorder=1.4)
    M.label(b2, load + 0.3, (rows_y["Plant positions halved"] + rows_y["Faster learning"]) / 2,
            f"Candidate load {fmt(load)} (average demand)", ha="left", va="center", rotation=90, color=INK2)
    b1.set_yticks([rows_y[c] for c in FIG6_ORDER])
    b1.set_yticklabels(["" if "\n" in ROW_LABEL.get(c, c) else ROW_LABEL.get(c, c) for c in FIG6_ORDER])
    fs_ = b1.get_yticklabels()[0].get_fontsize()
    for c in FIG6_ORDER:
        if "\n" in ROW_LABEL.get(c, c):
            # centred on its row: with no group gap below it (plant positions belong to demand and land),
            # a first line on the row would leave its second line almost touching the next row's name
            b1.annotate(ROW_LABEL[c], xy=(0, rows_y[c]), xycoords=("axes fraction", "data"),
                        xytext=(-plt.rcParams["ytick.major.pad"], 0), textcoords="offset points",
                        ha="right", va="center", fontsize=fs_, linespacing=1.1, annotation_clip=False)
    b2.set_yticks([])
    b1.set_xticks([0, 20, 40, 60, 80])
    b2.set_xticks([85, 90, 95])
    cv.text(X0 + (wl + L["b_gap"] + wh) / 2, L["b_bottom"] + 4.4, "Ordered capacity (GW)", ha="center", va="top",
            fontsize=plt.rcParams["axes.labelsize"])
    # break marks on the shared baseline: the 150 window is magnified (its own ticks)
    for bx, side, w_ in ((b1, 1.0, wl), (b2, 0.0, wh)):
        w = 0.7 / w_
        bx.plot([side - w, side + w], [-0.012, 0.012], transform=bx.transAxes, color=INK, lw=LW.axis, clip_on=False)
    # window heads
    top = T - 1.2
    # one key line at the top of the panel, level with the value-column head: the dotted reference lines and the
    # open markers (no change from the reference)
    yk, xk = top - 2.6 - 1.05, 104.0
    cv.line([xk, xk + 3.2], [yk, yk], color=C.comp.D, lw=LW.guide, ls=DASH.dot)
    cv.text(xk + 4.0, yk, "Reference plan", ha="left", va="center")
    cv.fig.add_artist(Line2D([cv.fx(xk + 21.6)], [cv.fy(yk)], ls="", marker="o", ms=M.msize("M", "o"), mfc=WHITE,
                             mec=INK2, mew=K.MK.open_edge, transform=cv.fig.transFigure))
    cv.text(xk + 23.0, yk, "No change from reference", ha="left", va="center")
    cv.text(X0, top, "105.5 USD per MWh", ha="left", va="bottom")
    cv.text(X0 + wl + L["b_gap"], top, "150", ha="left", va="bottom")
    # group names: vertical labels on thin brackets in the group colour; the two carbon-price rows (brown, with or
    # without the ITC) carry their own brown stretch of the Policy bracket
    xl, xb = L["b_grp_x"]
    for grp in ("Demand and land", "Timing and supply", "Learning", "Policy"):
        chs = [c for c in FIG6_ORDER if GROUP_OF[c] == grp]
        segs = [(chs, GROUP_COLOUR[grp])]
        if grp == "Policy":
            segs = [([c for c in chs if c not in CARBON], GROUP_COLOUR[grp]), ([c for c in chs if c in CARBON], C.carbon.M)]
            if GROUP_COLOUR[grp] == C.carbon.M:                  # same colour: one continuous bracket
                segs = [(chs, GROUP_COLOUR[grp])]
        for cs, col in segs:
            cv.line([xb, xb], [row_mm(rows_y[cs[0]] - 0.38), row_mm(rows_y[cs[-1]] + 0.38)], color=col, lw=LW.secondary,
                    solid_capstyle="butt")
        two = grp in GROUP_NAME                          # two-line names sit 0.5 mm further left, clear of the bracket
        cv.text(xl - (0.5 if two else 0.0), (row_mm(rows_y[chs[0]]) + row_mm(rows_y[chs[-1]])) / 2,
                GROUP_NAME.get(grp, grp), rotation=90, ha="center", va="center", color=INK2, linespacing=1.15)
    # value columns: GW at 105.5 and 150 (dagger: stopped at the time limit; every plan at 150 did)
    c0, c1 = L["b_cols"]
    cv.text(c1, top - 2.6, "Ordered GW at", ha="right", va="bottom", color=INK2)   # reads "Ordered GW at 105.5 | 150"
    cv.text(c0, top, "105.5", ha="right", va="bottom", color=INK2)
    cv.text(c1, top, "150", ha="right", va="bottom", color=INK2)
    cv.text(c1 + 0.25, top, "†", ha="left", va="bottom", color=INK2)
    for ch in FIG6_ORDER:
        qq = single[single.change == ch].set_index("additional_revenue")
        yy = row_mm(rows_y[ch])
        cv.text(c0, yy, fmt(qq.loc[lo].ordered_gw), ha="right", va="center")
        if qq.loc[lo].time_limited:
            cv.text(c0 + 0.25, yy, "†", ha="left", va="center")
        cv.text(c1, yy, fmt(qq.loc[hi].ordered_gw), ha="right", va="center")
    cv.head("b", *L["heads"]["b"][:2], L["heads"]["b"][2])
    return cv


K.save(fig6().fig, "fig6_levers", OUT_MAIN)
