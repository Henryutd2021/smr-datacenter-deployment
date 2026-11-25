# %% ed9
# Extended Data Fig. 9 | Faster manufacturing ramps: how much earlier and how many more plants. A factorial dot plot:
# one row per variant of each of the four reference plans, so ties sit on adjacent rows instead of on top of each
# other; changes in ordered capacity are whole plants (one plant is 7.7% of the 13-plant plan but 0.5% of a 187-plant
# plan), with the percentage given only for the small plan. Groups solved only to the time limit are shaded.
# No key: each row names its growth and limit ("×1, ×2" when both limits give the same plan) and each group
# its revenue level (circle near entry, square 150); the figure legend gives the symbols, the zero lines and the shading.
# Compact layout: the header row of the axes (growth, limit, later / earlier) sits right under the letters; b closes up
# on a.
LAYOUT = dict(
    height=70.6,
    a=(50.5, 4, 62.5, 60), b=(117, 4, 62.6, 60),
    group_x=0.2, variant_x=35.5, limit_dx=6.6,
    heads=dict(a=(0, 0.4), b=(114.5, 0.4)),
)
PLANT_GW = 0.462
_GROUPS = [("Mid-cost component learning", "Near entry (entry + 20)", "Mid-range first-plant cost,\ncomponent learning", "near entry"),
           ("Low-cost 20% system learning", "Near entry (entry + 20)", "Low first-plant cost,\n20% system learning", "near entry"),
           ("Mid-cost component learning", "High revenue (150)", "Mid-range first-plant cost,\ncomponent learning", "150"),
           ("Low-cost 20% system learning", "High revenue (150)", "Low first-plant cost,\n20% system learning", "150")]
_VARIANTS = [(0.3, 1), (0.4, 1), (0.2, 2), (0.3, 2), (0.4, 2)]
_COL = {"Mid-cost component learning": C.comp.M, "Low-cost 20% system learning": C.sys.S}


def _rows(q):
    """Rows of one group in variant order; a growth rate whose two limits give the same plan becomes one row."""
    out = []
    for g, cap in _VARIANTS:
        r = q[(q.factory_growth.round(1) == g) & (q.national_cap_multiplier == cap)].iloc[0]
        if cap == 2 and (g, 1) in _VARIANTS:
            r1 = q[(q.factory_growth.round(1) == g) & (q.national_cap_multiplier == 1)].iloc[0]
            if np.isclose(r1.advance_years, r.advance_years) and np.isclose(r1.gw, r.gw):
                continue                                   # already drawn as the merged ×1 row
        both = False
        if cap == 1:
            r2 = q[(q.factory_growth.round(1) == g) & (q.national_cap_multiplier == 2)].iloc[0]
            both = bool(np.isclose(r2.advance_years, r.advance_years) and np.isclose(r2.gw, r.gw))
        out.append((r, "both" if both else cap))
    return out


def _mark(ax, x, y, col, marker="o"):
    """Every variant is a filled marker in its background's colour (circle near entry, square at 150; the Limit
    column names the limit). A change of exactly zero is an open grey marker of the same shape, the paper's shared
    "no change" mark (as in Fig. 6b and Extended Data Fig. 7)."""
    if x == 0:
        M.dot(ax, x, y, INK2, filled=False, zorder=4, marker=marker)
    else:
        M.dot(ax, x, y, col, zorder=4, marker=marker)


def ed9():
    L = LAYOUT
    cv = Canvas("ed9", L["height"])
    m = sd("ED9_manufacturing").copy()
    m["dpl"] = np.rint((m.gw - m.ref_gw) / PLANT_GW).astype(int)
    m["ref_pl"] = np.rint(m.ref_gw / PLANT_GW).astype(int)
    assert np.allclose(m.dpl * PLANT_GW, m.gw - m.ref_gw, atol=1e-6)      # changes are whole plants
    ax = cv.ax("a", L["a"])
    bx = cv.ax("b", L["b"], sharey=ax)
    y, gap = 0.0, 0.9
    n_merged = 0
    for bg, lv, name, where in _GROUPS:
        q = m[(m.background == bg) & (m.revenue_level == lv)]
        col = _COL[bg]
        mk = "o" if where == "near entry" else "s"
        rows = _rows(q)
        n_merged += sum(k == "both" for _, k in rows)
        y0 = y
        for r, kind in rows:
            lab = f"{int(round(r.factory_growth * 100))}%"
            lim = "×1, ×2" if kind == "both" else f"×{kind}"
            ax.text(L["variant_x"] + L["limit_dx"] - 1.0, y, lab, ha="right", va="center", color=INK2, fontsize=FS.t2,
                    transform=_canvas_y(cv, ax), clip_on=False)
            ax.text(L["variant_x"] + L["limit_dx"], y, lim, ha="left", va="center", color=INK2, fontsize=FS.t2,
                    transform=_canvas_y(cv, ax), clip_on=False)
            ax.plot([0, r.advance_years], [y, y], color=col, lw=LW.secondary, zorder=2, solid_capstyle="butt")
            _mark(ax, r.advance_years, y, col, mk)
            bx.plot([0, r.dpl], [y, y], color=col, lw=LW.secondary, zorder=2, solid_capstyle="butt")
            _mark(bx, r.dpl, y, col, mk)
            txt = fmt(r.dpl, 0, sign=True)
            if r.ref_pl < 50 and r.dpl != 0:
                txt += f" ({fmt(r.capacity_change * 100, 0, sign=True)}%)"
            M.label(bx, max(r.dpl, 0) + 0.4, y, txt, va="center", color=INK2)
            y += 1
        tl = not bool(q.both_solved_to_optimality.iloc[0])
        if tl:
            for a_ in (ax, bx):
                a_.axhspan(y0 - 0.5, y - 0.5, color=GRID, alpha=0.6, lw=0, zorder=0)
        ref, rev = int(q.ref_pl.iloc[0]), float(q.additional_revenue.iloc[0])
        yt = (y0 + y - 1) / 2
        tr = _canvas_y(cv, ax)
        ax.add_patch(Rectangle((L["group_x"], y0 - 0.4), 0.8, y - y0 - 0.2, facecolor=col, lw=0, transform=tr,
                               clip_on=False))
        rev_s = f"near entry, {fmt(rev, 1)}" if where == "near entry" else "150"
        ax.text(L["group_x"] + 2.0, yt, f"{name}\n{rev_s} USD per MWh\nreference {ref} plants{'†' if tl else ''}",
                ha="left", va="center", linespacing=1.1, fontsize=FS.t2, color=INK, transform=tr, clip_on=False)
        y += gap
    assert n_merged == 2, n_merged                       # mid-cost near entry: ×1 and ×2 coincide at 30% and 40%
    ymax = y - gap
    for a_ in (ax, bx):
        a_.set_ylim(ymax - 0.4, -1.0)
        a_.tick_params(axis="y", left=False, labelleft=False)
        a_.spines["left"].set_visible(False)
        M.vguide(a_, 0, color=INK2, zorder=1)
    for dx_, head, ha in ((L["limit_dx"] - 1.0, "Growth", "right"), (L["limit_dx"], "Limit", "left")):
        ax.text(L["variant_x"] + dx_, -1.0, head, ha=ha, va="bottom", color=INK2, fontsize=FS.t2,
                transform=_canvas_y(cv, ax), clip_on=False)
    ax.set_xlim(-0.75, 3.7)
    ax.set_xticks([-0.5, 0, 1, 2, 3])
    ax.set_xticklabels(["−0.5", "0", "1", "2", "3"])
    M.label(ax, -0.06, -0.95, "← later", ha="right", va="bottom", color=INK2)
    M.label(ax, 0.06, -0.95, "earlier →", ha="left", va="bottom", color=INK2)
    ax.set_xlabel("Change in mean order year (years earlier, capacity-weighted)")
    bx.set_xlim(-2.8, 6.4)
    bx.set_xticks(range(-2, 6))
    bx.set_xticklabels([fmt(v, 0) for v in range(-2, 6)])
    bx.set_xlabel("Change in ordered plants")
    cv.head("a", *L["heads"]["a"], "How much earlier")
    cv.head("b", *L["heads"]["b"], "How many more plants")
    return cv


def _canvas_y(cv, ax):
    """Blended transform: x in canvas millimetres, y in the data coordinates of ax (for row labels left of a panel)."""
    from matplotlib.transforms import Affine2D, blended_transform_factory
    mm_x = Affine2D().scale(1 / cv.w, 1) + cv.fig.transFigure
    return blended_transform_factory(mm_x, ax.transData)


K.save(ed9().fig, "ed9_manufacturing", OUT_ED)
