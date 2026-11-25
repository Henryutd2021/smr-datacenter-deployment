# %% fig3
# Fig. 3 | Learning, new-plant cost and the gap to buyers' prices.
# a (hero) break-even price against cumulative orders, with the distribution of buyers' prices on the same price axis
# and the limits with unlimited experience; b two tracks on one experience axis: cost by category (the items that do
# not learn at the base, flat, so their sum reads as the floor) and the whole-plant learning rate against the same
# measure for 10% system learning; c learning representations on a speed x coverage plane (cost after 100 GW against
# the long-run floor): the diagonal is "nothing left to learn beyond 100 GW", arrows from the reference show speed
# (moves the cost) and coverage (moves the floor), grey dots are the other component-based representations; d what
# moves the additional revenue needed for first orders, labelled as changes.
# Compact layout on a two-column grid: a over c on the left (shared left and right edges), b over d on the right
# (shared letter column), panel letters level with the tops of the axes, rows 3 mm apart. a_inf continues a's capacity
# axis past a break to an "∞" tick with one mark per limit case; the key of the limits sits in a's empty top-right
# corner (a_key, top-left corner in a's axes fraction). a_marg is the buyers' price distribution on a's price axis.
LAYOUT = dict(
    height=130.5,
    a=(11.5, 2, 61.5, 58), a_inf=(74.5, 2, 4.5, 58), a_marg=(80.5, 2, 8, 58), a_key=(0.6, 0.985),
    b=(105, 2, 56, 33), b_lr=(105, 38, 56, 22),
    c=(11.5, 75.5, 76.5, 48), d=(114, 70.9, 65.6, 52.6),
    heads=dict(a=(0, 0.4, "Reactor power stays above buyers' prices"), b=(90.6, 0.4, "Most of the cost does not learn"),
               c=(0, 69.3, "Speed moves cost, coverage moves the floor"), d=(90.6, 69.3, "What moves first orders")),
)
FIG3C_FOCUS = {"Component, reference rates": "Reference", "Component, rates ×2 / ×3": "Faster learning",
               "Contingency + indirects learn": "Broader learning coverage", "Two buckets, fleet-wide": "Two groups, fleet-wide",
               "System learning 10%": "10%", "System learning 15%": "15%", "System learning 20%": "20%"}


def _interval(df, **match):
    q = df
    for k, v in match.items():
        q = q[q[k] == v]
    assert len(q) == 1, match
    return float(q.entry_lower_usd_per_mwh.iloc[0]), float(q.entry_upper_usd_per_mwh.iloc[0])


def _note_under(ax, t, s, **kw):
    """A grey note set directly under the text t, with t's anchor and alignment (call after the limits are set)."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    ha = t.get_ha()
    xd = {"left": bb.x0, "right": bb.x1, "center": (bb.x0 + bb.x1) / 2}[ha]
    x, y = ax.transData.inverted().transform((xd, bb.y0))
    kw.setdefault("linespacing", t._linespacing)
    return M.label(ax, x, y, s, ha=ha, va="top", color=INK2, **kw)


def fig3():
    L = LAYOUT
    cv = Canvas("fig3", L["height"])
    pc = sd("Fig3a_breakeven_price")
    lim = sd("Fig3a_limits")
    buyer = sd("Fig3a_buyer_price").set_index("statistic").usd_per_mwh
    p50, p90 = float(buyer["median"]), float(buyer["90th percentile"])
    ylim = (25, 205)

    def curve(learning, cond):
        c = pc[(pc.learning == learning) & (pc.condition == cond)].sort_values("cum_gwe")
        return c[c.cum_gwe <= 300]

    # ---------------------------------------------------------------------------------------------- a (hero)
    ax = cv.ax("a", L["a"])
    ax.axhspan(p50, p90, color=C.demand.F, alpha=0.45, lw=0, zorder=0.5)
    noitc = curve("Component learning", "No investment credit")
    itc = curve("Component learning", "30% investment credit")
    s10 = curve("System learning 10%", "30% investment credit")
    ax.fill_between(itc.cum_gwe, p90, itc.price_usd_per_mwh, color=C.comp.L, lw=0, zorder=0.6)
    ax.plot(noitc.cum_gwe, noitc.price_usd_per_mwh, color=C.comp.D, lw=LW.secondary, zorder=4)
    ax.plot(itc.cum_gwe, itc.price_usd_per_mwh, color=C.comp.M, lw=LW.primary, zorder=4)
    ax.plot(s10.cum_gwe, s10.price_usd_per_mwh, color=C.sys.S, lw=LW.primary, ls=DASH.long, zorder=4)
    M.vguide(ax, 100, color=C.ctx.M, ymax=0.80)
    M.log_capacity_axis(ax, lim=(0.42, 300))
    ax.set_ylim(*ylim)
    ax.set_yticks(range(40, 200, 20))
    ax.set_ylabel("Plant-gate break-even price (USD per MWh)")
    M.label(ax, 0.47, 183, "Component learning, no credit", va="bottom")
    M.label(ax, 0.47, 148.5, "Component learning, 30% ITC", va="bottom")
    M.label(ax, 0.47, 97, "System learning 10%, 30% ITC", va="top", ha="left")
    # the shading is named in place, just above the buyers' band and under the system-learning label
    M.label(ax, 0.47, p90 + 6.5, "Gap under component learning with ITC", va="center", color=INK2)
    M.label(ax, 0.47, (p50 + p90) / 2, f"Buyers' baseline price,\nmedian to 90th percentile ({fmt(p50)}–{fmt(p90)})",
            va="center", linespacing=1.1)
    v_itc = float(lim[(lim.learning == "Component learning") & (lim.condition == "30% investment credit")].price_at_100_gwe.iloc[0])
    v_s10 = float(lim[(lim.learning == "System learning 10%") & (lim.condition == "30% investment credit")].price_at_100_gwe.iloc[0])
    # the gap at 100 GW: dimension line from the buyers' 90th percentile to the break-even price with the credit
    M.arrow(ax, (100, p90 + 0.4), (100, v_itc - 2.2), kind="dim", color=INK2, zorder=5)
    M.label(ax, 85, 112, f"{fmt(v_itc - p90, sign=True)} above the\n90th percentile", ha="right", va="center",
            linespacing=1.1)
    for v, col in ((v_itc, C.comp.M), (v_s10, C.sys.S)):
        M.dot(ax, 100, v, col, size="L", zorder=6)
    # the two values at 100 GW (the dots sit on the 100 GW guide)
    M.label(ax, 88, 137.5, fmt(v_itc), ha="right", va="bottom")
    M.leader(ax, (89, 138.5), (97.5, v_itc + 1.8))
    M.label(ax, 64, 80.5, fmt(v_s10), ha="right", va="center")
    M.leader(ax, (65.5, 80.8), (95, v_s10 - 1.0))
    # the capacity axis continues past a break to "∞": break-even price with unlimited experience, one short mark per
    # case in its line style; the values sit in a key in a's empty top-right corner
    ix = cv.ax("a_inf", L["a_inf"], sharey=ax)
    ix.axhspan(p50, p90, color=C.demand.F, alpha=0.45, lw=0, zorder=0.5)
    ix.set_xlim(0, 1)
    ix.spines["left"].set_visible(False)
    ix.tick_params(axis="y", left=False, labelleft=False)
    ix.set_xticks([0.5])
    ix.set_xticklabels(["∞"])
    Lc = lim[lim.learning == "Component learning"].set_index("condition").limit_price_infinite_volume
    rows = [("No investment credit", C.comp.D, "-", LW.secondary, "no credit"),
            ("30% investment credit", C.comp.M, "-", LW.primary, "30% ITC"),
            # dotted, so that dashed means system learning only in a
            ("Credit, 5% capital cost, 30-year contract", C.comp.M, DASH.dot, LW.primary, "ITC, 5%, 30 yr")]
    xk, yk = L["a_key"]
    pitch = 2.45 / L["a"][3]                              # one 6 pt line, in a's axes fraction
    M.label(ax, xk, yk, "Unlimited experience (∞)", coords="axes", va="top")
    for i, (cond, col, ls, lw, lab) in enumerate(rows):
        v = float(Lc[cond])
        ix.plot([0.0, 1.0], [v, v], color=col, ls=ls, lw=lw, zorder=4)
        M.key_line(ax, xk, yk - 0.016 - pitch * (i + 1), f"{fmt(v)} {lab}", col, ls=ls, lw=lw, length=4.0 / L["a"][2],
                   gap=0.8 / L["a"][2])
    xa, ya = L["a"][0] + L["a"][2], L["a"][1] + L["a"][3]
    for x_ in (xa, L["a_inf"][0]):                       # break marks on the two ends of the capacity axis
        cv.line([x_ - 0.35, x_ + 0.35], [ya + 0.7, ya - 0.7], color=INK, lw=LW.axis)
    # marginal strip: load-weighted distribution of buyers' baseline price, on the same price axis
    mx = cv.ax("a_marg", L["a_marg"], sharey=ax)
    pr = sd("ED1_baseline_price_at_arrival")
    bins = np.arange(25, 100, 2.5)
    h, edges = np.histogram(pr.baseline_price_usd_per_mwh, bins=bins, weights=pr.candidate_load_mw / 1000)
    mx.barh(edges[:-1], h, height=2.5, align="edge", color=C.demand.F, lw=0)
    mx.axhspan(p50, p90, color=C.demand.F, alpha=0.45, lw=0, zorder=0)
    for v in (p50, p90):
        mx.plot([0, h.max() * 1.05], [v, v], color=C.demand.D, lw=LW.guide, zorder=3)
    pmax = float(pr.baseline_price_usd_per_mwh.max())
    mx.plot([0, h.max() * 1.05], [pmax, pmax], color=INK, lw=LW.guide, zorder=3)
    mx.text(0.0, pmax + 1.2, f"Highest\n{fmt(pmax)}", ha="left", va="bottom", fontsize=FS.t2, color=INK, linespacing=1.0)
    mx.set_xlim(0, h.max() * 1.1)
    mx.axis("off")
    cv.text(L["a_marg"][0], L["a_marg"][1] + L["a_marg"][3] + 1.3, "Buyers' load\nby price", ha="left", va="top",
            color=INK2, linespacing=1.05)
    cv.head("a", *L["heads"]["a"][:2], L["heads"]["a"][2])

    # ---------------------------------------------------------------------------------------------- b (two tracks)
    st = sd("Fig3b_cost_stack_by_experience")
    st = st[st.cum_gw <= 300]
    bx = cv.ax("b", L["b"])
    # the items that do not learn first: constant on every plant, they draw as flat bands whose top is the floor
    layers = [("other_recurring", "Other recurring", C.ctx.F, 0.30), ("indirect_services", "Indirect services", C.ctx.F, 0.6),
              ("contingency", "Contingency", C.ctx.F, 1.0), ("site_learning", "Site work", C.comp.F, 0.45),
              ("factory_learning", "Factory work", C.comp.F, 1.0)]
    base = np.zeros(len(st))
    first = st.iloc[0]
    xg = st.cum_gw.to_numpy()
    for col, name, colour, a in layers:
        top = base + st[col].to_numpy() / 1000
        bx.fill_between(st.cum_gw, base, top, color=colour, alpha=a, lw=0, zorder=1)
        bx.plot(st.cum_gw, top, color=WHITE, lw=LW.sep, zorder=2)
        M.label(bx, 0.47, (base[0] + top[0]) / 2, f"{fmt(first[col] / first.total * 100)}%", va="center")
        mid = np.interp(np.log(250), np.log(xg), (base + top) / 2)
        M.label(bx, 250, mid, name, ha="right", va="center")
        base = top
    floor = float((first.contingency + first.indirect_services + first.other_recurring) / 1000)
    assert abs(floor * 1000 - N["floor_L0_component_base"]) < 0.5, floor
    bx.plot(st.cum_gw, np.full(len(st), floor), color=C.comp.D, lw=LW.guide, ls=DASH.guide, zorder=3)
    bx.plot(st.cum_gw, base, color=C.comp.D, lw=LW.secondary, zorder=3)
    c100 = float(sd("Fig3d_learning_representations").set_index("representation").loc["Component, reference rates",
                                                                                         "new_plant_cost_100gw_usd_per_kw"])
    M.dot(bx, 100, c100 / 1000, C.comp.D, zorder=6)
    M.label(bx, 290, 11.3, f"{fmt(c100, 0)} at 100 GW (−{fmt(N['cost_reduction_100'] * 100)}%)", ha="right", va="bottom")
    M.leader(bx, (100, 11.25), (100, c100 / 1000 + 0.25))
    M.label(bx, 0.47, 12.95, f"First plant {fmt(first.total, 0)} USD per kW", va="top")
    M.log_capacity_axis(bx, lim=(0.42, 300), label=None)
    bx.tick_params(labelbottom=False)
    bx.set_ylim(0, 13.2)
    bx.set_yticks([0, 4, 8, 12])
    bx.set_ylabel("New-plant cost\n(thousand USD per kW)", linespacing=1.2)
    at100 = st.iloc[(st.cum_gw - 100).abs().argmin()]
    share = lambda r: (r.factory_learning + r.site_learning) / r.total * 100  # noqa: E731
    for y0, y1, txt in ((floor + 0.08, first.total / 1000 - 0.08, f"Learns\n{fmt(share(first), 0)}% →\n{fmt(share(at100), 0)}%"),
                        (0.08, floor - 0.08, f"Does not\nlearn\n{fmt(100 - share(first), 0)}% →\n{fmt(100 - share(at100), 0)}%"
                                             f"\n\n= floor\n{fmt(floor * 1000, 0)}")):
        bx.plot([1.025, 1.04, 1.04, 1.025], [y0, y0, y1, y1], color=INK2, lw=LW.leader, transform=bx.get_yaxis_transform(),
                clip_on=False)
        bx.text(1.07, (y0 + y1) / 2, txt, transform=bx.get_yaxis_transform(), ha="left", va="center", fontsize=FS.t2,
                linespacing=1.05)
    # the two bracket shares are at the first plant and at 100 GW
    bx.text(1.07, 13.15, "First plant\n→ 100 GW", transform=bx.get_yaxis_transform(), ha="left", va="top",
            fontsize=FS.t2, color=INK2, linespacing=1.05)
    # lower track: whole-plant learning rate, and the same measure for 10% system learning (like for like)
    lx = cv.ax("b_lr", L["b_lr"], sharex=bx)
    e = sd("Fig3b_effective_learning_rate_compare")
    M.hguide(lx, 10.0, color=C.ctx.M, ls=DASH.guide, lw=LW.guide)
    M.label(lx, 290, 10.25, "Nominal 10%", va="bottom", ha="right", color=INK2)
    styles = {"Component learning, reference": (C.comp.M, "-", "Component"),
              "System learning 10%": (C.sys.S, DASH.long, "System 10%")}
    ends = {}
    for k, (col, ls, _) in styles.items():
        q = e[e.learning == k].sort_values("actual_cumulative_gwe")
        q = q[q.actual_cumulative_gwe <= 300]
        lx.plot(q.actual_cumulative_gwe, q.forward_doubling_lr * 100, color=col, lw=LW.primary, ls=ls, zorder=4)
        n100 = q.iloc[(q.actual_cumulative_gwe - 100).abs().argmin()]
        M.dot(lx, n100.actual_cumulative_gwe, n100.forward_doubling_lr * 100, col, zorder=6)
        ends[k] = (q.forward_doubling_lr.iloc[0] * 100, n100.forward_doubling_lr * 100)
    s0, s1 = ends["System learning 10%"]
    c0, c1 = ends["Component learning, reference"]
    M.label(lx, 1.1, 15.9, f"System learning 10%: {fmt(s0)}% → {fmt(s1)}%", va="top")
    M.label(lx, 0.7, 3.3, f"Component learning: {fmt(c0)}% → {fmt(c1)}%", va="bottom")
    M.log_capacity_axis(lx, lim=(0.42, 300))
    lx.set_ylim(0, 16)
    lx.set_yticks([0, 5, 10, 15])
    lx.set_ylabel("Learning\nrate (%)", linespacing=1.2)
    cv.head("b", *L["heads"]["b"][:2], L["heads"]["b"][2])

    # ---------------------------------------------------------------------------------------------- c (speed x coverage)
    pts = sd("Fig3d_learning_representations").set_index("representation")
    foak = N["foak_usd_per_kw"] / 1000
    cx = cv.ax("c", L["c"])
    x = pts.new_plant_cost_100gw_usd_per_kw / 1000
    y = pts.cost_floor_usd_per_kw / 1000
    # diagonal: floor equal to the cost at 100 GW, nothing left to learn beyond the candidate market
    cx.plot([2.6, 9.4], [2.6, 9.4], color=C.ctx.F, lw=LW.guide, zorder=1)
    (x0c, x1c), (y0c, y1c) = (2.6, 11.2), (-0.4, 9)       # the limits set below; the label follows the diagonal
    slope = np.degrees(np.arctan((L["c"][3] / (y1c - y0c)) / (L["c"][2] / (x1c - x0c))))
    M.label(cx, 3.15, 3.45, "floor = cost at 100 GW", ha="left", va="bottom", color=INK2, rotation=slope,
            rotation_mode="anchor")
    M.vguide(cx, foak)
    M.label(cx, foak - 0.12, 8.93, "First plant", ha="right", va="top", color=INK2)
    ctx = [r for r in pts.index if r not in FIG3C_FOCUS]
    M.dot(cx, x[ctx], y[ctx], C.comp.F, size="S", zorder=3)   # context: the other component representations (blue family)
    # key for the context dots, in the empty corner above the diagonal
    M.dot(cx, 2.83, 8.52, C.comp.F, size="S", zorder=3)
    M.label(cx, 2.98, 8.52, "Other component-based representations", ha="left", va="center")
    M.label(cx, 2.98, 8.52 - 0.47, "(Extended Data Fig. 4)", ha="left", va="center")
    ref = "Component, reference rates"
    rx_, ry_ = float(x[ref]), float(y[ref])
    M.hguide(cx, ry_, color=C.comp.F, ls="-", zorder=1)
    for rep in FIG3C_FOCUS:
        sysl = rep.startswith("System")
        col = C.sys.S if sysl else (C.comp.D if rep == ref else C.comp.M)
        M.dot(cx, x[rep], y[rep], col, size="L" if rep == ref else "M", zorder=6)   # squares are kept for 150 USD per MWh
    for tgt in ("Component, rates ×2 / ×3", "Contingency + indirects learn"):
        M.arrow(cx, (rx_, ry_), (float(x[tgt]), float(y[tgt])), kind="data", color=INK2, shrink=(3.0, 3.0), zorder=5)
    xf = float(x["Component, rates ×2 / ×3"])
    xb, yb = float(x["Contingency + indirects learn"]), float(y["Contingency + indirects learn"])
    M.label(cx, (rx_ + xf) / 2, ry_ + 0.25, "speed", ha="center", va="bottom", color=INK2)
    M.label(cx, (rx_ + xb) / 2 + 0.2, (ry_ + yb) / 2, "coverage", ha="left", va="center", color=INK2)
    M.label(cx, rx_ + 0.15, ry_ + 0.25, "Reference", ha="left", va="bottom")
    t_fast = M.label(cx, xf + 0.2, ry_ - 0.4, "Faster\nlearning", ha="right", va="top", linespacing=1.0)
    t_broad = M.label(cx, xb + 0.25, yb - 0.15, "Broader learning\ncoverage", ha="left", va="top", linespacing=1.0)
    M.label(cx, float(x["Two buckets, fleet-wide"]) + 0.25, 0.05, "Two groups,\nfleet-wide (floor 0)", ha="left",
            va="bottom", linespacing=1.0)
    ys_ = float(y["System learning 10%"])
    for rep in ("System learning 10%", "System learning 15%", "System learning 20%"):
        M.label(cx, float(x[rep]), ys_ + 0.4, FIG3C_FOCUS[rep], ha="center", va="bottom")
    M.label(cx, (float(x["System learning 20%"]) + float(x["System learning 10%"])) / 2, ys_ - 0.45, "System learning",
            ha="center", va="top")
    M.label(cx, 11.1, ry_ - 0.2, "shared\nfloor", ha="right", va="top", color=INK2, linespacing=1.0)
    cx.set_xlim(x0c, x1c)
    cx.set_ylim(y0c, y1c)
    # what each variant changes, in grey under its name (placed once the limits are set)
    _note_under(cx, t_fast, "factory ×2, site ×3")
    _note_under(cx, t_broad, "contingencies and\nindirect services\nalso learn")
    cx.set_xticks([4, 6, 8, 10])
    cx.set_yticks([0, 2, 4, 6, 8])
    cx.set_xlabel("New-plant cost after 100 GW (thousand USD per kW)")
    cx.set_ylabel("Long-run floor\n(thousand USD per kW)", linespacing=1.2)
    top = cx.secondary_xaxis("top", functions=(lambda v: (1 - v / foak) * 100, lambda r: foak * (1 - r / 100)))
    top.set_xticks([0, 20, 40, 60])
    top.set_xticklabels(["0", "20", "40", "60"])
    top.tick_params(labelsize=FS.t2, length=LW.tick_len, pad=1.2)
    top.set_xlabel("Cost reduction at 100 GW (%)", labelpad=2.0)
    cv.head("c", *L["heads"]["c"][:2], L["heads"]["c"][2])

    # ---------------------------------------------------------------------------------------------- d (changes)
    lev = sd("Fig3e_entry_levers")
    pol = sd("Fig5b_policy_entry")
    heat = sd("ED_entry_cost_learning_policy")
    b1 = lev[lev.background == "Mid-cost component learning"]
    ref_lo, ref_hi = _interval(heat, cost_tier="Mid-cost", policy="Reference ITC", learning="Component, reference")
    step = ref_hi - ref_lo
    coord = _interval(pol, background="Mid-cost component learning", policy="Reference ITC",
                      decision_perspective="Coordinated deployment")
    assert np.allclose(coord, (ref_lo, ref_hi))
    rows = [
        ("Demand", "All unannounced load", _interval(b1, change="All unannounced load"), C.finance.D),
        ("Demand", "Renewal always open", _interval(b1, change="Renewal always open"), C.finance.D),
        ("Demand", "Sequential entry", _interval(pol, background="Mid-cost component learning", policy="Reference ITC",
                                                 decision_perspective="Sequential entry"), C.finance.D),
        ("Finance", "30-year contract", _interval(b1, change="30-yr contract"), C.finance.D),
        ("Finance", "Cost of capital 5%", _interval(b1, change="WACC 5%"), C.finance.D),
        ("Finance", "Cost of capital 9%", _interval(b1, change="WACC 9%"), C.finance.D),
        ("Finance", "10-year contract", _interval(b1, change="10-yr contract"), C.finance.D),
        ("Learning", "System learning 10%", _interval(heat, cost_tier="Mid-cost", policy="Reference ITC", learning="System 10%"), C.sys.S),
        ("Learning", "System learning 20%", _interval(heat, cost_tier="Mid-cost", policy="Reference ITC", learning="System 20%"), C.sys.S),
    ]
    dx = cv.ax("d", L["d"])
    ys, yv, last = [], 0.0, None
    for grp, *_ in rows:
        if last is not None and grp != last:
            yv += 0.55
        ys.append(yv)
        last = grp
        yv += 1.0
    ys = np.array(ys)
    dx.axvspan(-3, 0, color=C.demand.F, alpha=0.55, lw=0)
    # one search step either side of the reference interval: changes inside it are not detectable
    dx.axvspan(ref_lo - step, ref_hi + step, color=C.ctx.L, lw=0, zorder=0.5)
    M.vguide(dx, ref_hi, color=C.comp.M, ls="-", lw=LW.secondary, zorder=2)
    for yi, (grp, name, (lo, hi), col) in zip(ys, rows):
        d = hi - ref_hi                                  # change in the upper end, as the article reports it
        detect = lo - ref_hi > 1e-9 or hi - ref_lo < -1e-9
        if not detect:
            M.dot(dx, hi, yi, INK2, filled=False)   # open gray (INK2): no detectable change, as in every figure
            M.label(dx, ref_hi + step + 2.0, yi, "no detectable change", va="center", color=INK2)
        elif abs(d) < 4:
            M.dot(dx, hi, yi, col)
            M.label(dx, ref_hi + step + 3.5, yi, fmt(d, sign=True), va="center")
        else:
            M.arrow(dx, (ref_hi, yi), (hi, yi), kind="data", color=col, zorder=4)
            M.label(dx, hi + (2.0 if d > 0 else -1.8), yi, fmt(d, sign=True), ha="left" if d > 0 else "right", va="center")
    dx.set_yticks(ys)
    dx.set_yticklabels([r[1] for r in rows])
    dx.tick_params(axis="y", length=0, pad=2.5)
    dx.set_ylim(ys.max() + 0.7, -1.6)
    dx.spines["left"].set_visible(False)
    dx.set_xlim(-3, 160)
    dx.set_xticks([0, 25, 50, 75, 100, 125, 150])
    dx.set_xlabel("Additional revenue needed for first orders (USD per MWh)")
    M.label(dx, ref_hi + step + 1.0, -1.25, f"Reference {fmt(ref_hi)}", va="center", ha="left")
    M.label(dx, 1.0, -1.25, "0 = buyers' price", va="center", ha="left", color=INK2)
    # the light band, named in the empty gap between the demand and finance rows, right of the band
    i_seq = [r[1] for r in rows].index("Sequential entry")          # last demand row; the finance rows follow
    M.label(dx, ref_hi + step + 1.0, (ys[i_seq] + ys[i_seq + 1]) / 2, "band = ±1 search step", va="center", ha="left",
            color=INK2)
    # what sequential entry means, in grey under its row name
    dx.annotate("decided year by year", xy=(0, ys[i_seq]), xycoords=("axes fraction", "data"),
                xytext=(-2.5, -FS.t2 * 1.12), textcoords="offset points", ha="right", va="center", fontsize=FS.t2,
                color=INK2, annotation_clip=False)
    cv.head("d", *L["heads"]["d"][:2], L["heads"]["d"][2])
    return cv


K.save(fig3().fig, "fig3_learning_gap", OUT_MAIN)
