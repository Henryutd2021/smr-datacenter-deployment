# %% ed3
# Extended Data Fig. 3 | Regions: candidate load against plant-position capacity (a); plants ordered by region at two
# revenue levels, with ghost ticks at the number each region would get if plants followed its share of candidate load
# (b); and candidate load within private-wire reach in GW on the region's own load track, so small regions show their
# absolute base (c).
# Compact layout: each panel's two-line key sits on the letter row (key_y, centres of the two lines in mm), the axes
# start under it, and the region names (shared by all three panels) start next to the letter column.
LAYOUT_ED3 = dict(
    height=62.5,
    names_right=22.0, a=(23.0, 7.0, 47.0, 48), b=(73.0, 7.0, 54, 48), c=(130.5, 7.0, 49.0, 48),
    key_y=(1.5, 4.5),
    heads=dict(a=(0, 0.4, "Land exceeds load in every region"), b=(69.3, 0.4, "Orders track regional load"),
               c=(127.0, 0.4, "Load within private-wire reach")),
)
PLANT_GW = 0.462


def key_y(box, y_mm):
    """A canvas height in mm as a fraction of the axes box (x, y, w, h), for keys placed above the axes."""
    return 1 + (box[1] - y_mm) / box[3]


def ed3():
    L = LAYOUT_ED3
    cv = Canvas("ed3", L["height"])
    for k_, (x_, y_, t_) in L["heads"].items():
        cv.head(k_, x_, y_, t_)
    reg = sd("Fig2b_regions").set_index("region").loc[REGION_ORDER]
    ro = sd("ED3_regional_orders")
    ro["level"] = ro.additional_revenue.round(1)
    pw = sd("ED3c_private_wire_gw").set_index("region").loc[REGION_ORDER]
    n = len(REGION_ORDER)
    y = np.arange(n)

    def rows(a_):
        a_.set_ylim(n - 0.5, -0.5)
        a_.set_yticks(y)
        a_.set_yticklabels([])
        a_.tick_params(axis="y", length=0)
        a_.spines["left"].set_visible(False)

    for yi, name in zip(y, reg.index):
        cv.text(L["names_right"], L["a"][1] + (yi + 0.5) * L["a"][3] / n, name, ha="right", va="center")

    # ---------------------------------------------------------------------------------------------- a, load vs land
    ax = cv.ax("a", L["a"])
    rows(ax)
    cap = reg.plant_positions * PLANT_GW
    ax.hlines(y, reg.candidate_load_gw, cap, color=RULE, lw=LW.secondary, zorder=1)
    M.dot(ax, reg.candidate_load_gw, y, C.demand.M)
    M.dot(ax, cap, y, C.supply.M)
    for yi, c, r_ in zip(y, cap, reg.position_capacity_to_load):
        M.label(ax, c * 1.35, yi, f"×{fmt(r_, 0)}")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 30000)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0.1", "1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("GW")
    k1, k2 = (key_y(L["a"], v) for v in L["key_y"])
    M.key_line(ax, 0.0, k1, "Candidate load", C.demand.M, marker="o", length=0.03)
    M.key_line(ax, 0.0, k2, "Plant-position capacity (× candidate load)", C.supply.M, marker="o", length=0.03)

    # ---------------------------------------------------------------------------------------------- b, orders
    bx = cv.ax("b", L["b"])
    rows(bx)
    style = {105.5: (C.comp.M, -0.18), 150.0: (C.comp.F, 0.18)}
    tot = ro.groupby("level").plants.sum()
    share = reg.candidate_load_gw / reg.candidate_load_gw.sum()
    for lv, (col, off) in style.items():
        q = ro[ro.level == lv].pivot_table(index="region", columns="delivery", values="plants", aggfunc="sum")
        q = q.reindex(index=REGION_ORDER, columns=["grid", "private wire"]).fillna(0)
        yy = y + off
        bx.barh(yy, q["grid"], height=0.32, color=col, lw=0, zorder=2)
        has = q["private wire"] > 0
        bx.barh(yy[has], q["private wire"][has], left=q["grid"][has], height=0.32, facecolor=WHITE, edgecolor=C.comp.M,
                lw=LW.secondary, zorder=2)
        # plants the region would get in proportion to its candidate load; drawn for the 187-plant plan only, since
        # 13 plants are too few to share out by load
        exp_ = tot[lv] * share.to_numpy() if lv == 150.0 else np.full(n, np.nan)
        bx.vlines(exp_, yy - 0.2, yy + 0.2, color=INK, lw=LW.secondary, zorder=3)
        for yi, gv, pv, e in zip(yy, q["grid"], q["private wire"], exp_):
            end = gv + pv
            x_ = e + 2.0 if end < e < end + 9 else end + 1.2      # keep the label clear of the tick
            txt = f"{int(gv + pv)}" + (f" ({int(pv)} by private wire)" if pv > 0 else "")
            M.label(bx, x_, yi, txt)
    bx.set_xlim(0, 115)
    bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_xlabel("Plants ordered")
    k1, k2 = (key_y(L["b"], v) for v in L["key_y"])
    M.key_patch(bx, 0.0, k1, f"105.5 USD per MWh, {tot[105.5]} plants", C.comp.M, w=0.03, h=0.045)
    M.key_patch(bx, 0.0, k2, f"150 USD per MWh, {tot[150.0]} plants†", C.comp.F, w=0.03, h=0.045)
    bx.add_patch(Rectangle((0.42, 0.20 - 0.0225), 0.03, 0.045, facecolor=WHITE, edgecolor=C.comp.M, lw=LW.secondary,
                           transform=bx.transAxes, clip_on=False, zorder=6))
    M.label(bx, 0.462, 0.20, "Private wire", coords="axes")
    bx.plot([0.435, 0.435], [0.075, 0.125], color=INK, lw=LW.secondary, transform=bx.transAxes, clip_on=False)
    M.label(bx, 0.462, 0.10, "Plants in proportion\nto candidate load", coords="axes", linespacing=1.05)

    # ---------------------------------------------------------------------------------------------- c, private wire
    import os as _os
    ED3C_WHOLE, ED3C_PART = ((C.demand.F, C.supply.M) if _os.environ.get("ED3C_FIX", "0") == "1" else (C.demand.L, C.supply.F))
    cx = cv.ax("c", L["c"])
    rows(cx)
    cx.barh(y, pw.candidate_load_gw, height=0.6, color=ED3C_WHOLE, lw=0, zorder=1)
    cx.barh(y, pw.private_wire_gw, height=0.6, color=ED3C_PART, lw=0, zorder=2)
    for yi, g_, s_, tot_ in zip(y, pw.private_wire_gw, pw.private_wire_share, pw.candidate_load_gw):
        if g_ == 0:
            txt = "0"
        elif g_ < 0.1:                               # ISO-NE: 5 MW, printed in the column's unit
            txt = f"{fmt(g_, 3)} ({fmt(s_ * 100, 0)}%)"
        else:
            txt = f"{fmt(g_)} ({fmt(s_ * 100, 0)}%)"
        M.label(cx, tot_ + 0.8, yi, txt)
    cx.set_xlim(0, 41)
    cx.set_xticks([0, 10, 20, 30])
    cx.set_xlabel("GW")
    nat_gw, nat_sh = pw.private_wire_gw.sum(), pw.private_wire_gw.sum() / pw.candidate_load_gw.sum()
    k1, k2 = (key_y(L["c"], v) for v in L["key_y"])
    M.key_patch(cx, 0.0, k1, "Within private-wire reach", ED3C_PART, w=0.05, h=0.045)
    M.key_patch(cx, 0.0, k2, "Candidate load", ED3C_WHOLE, w=0.05, h=0.045)
    M.label(cx, 0.98, 0.10, f"US {fmt(nat_gw)} GW\n({fmt(nat_sh * 100, 0)}% of load)", coords="axes", ha="right",
            linespacing=1.05)
    return cv


K.save(ed3().fig, "ed3_regions", OUT_ED)
