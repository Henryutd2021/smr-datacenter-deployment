# %% ed5
# Extended Data Fig. 5 | Coordination and competing clean supply.
# a the requirement under coordinated deployment for each policy (the absolute anchor, value printed) and, in a column
# at the right, what sequential entry adds to it as a stem from 0: the two perspectives differ by 1.2-10.5 USD per MWh
# under component learning, too little to read as two markers on the full axis. b the year competing clean supply
# becomes available, on the same USD per MWh axis: three of the four cases do not move, so each is one point, and the
# one that moves is an arrow through its three years. Blue: mid-range first-plant cost with component learning; red:
# low first-plant cost with 20% system learning (as in Fig. 5b); circles for both.
# Reading aids: each column of a says what it holds ("Required under coordinated deployment", "Added by
# sequential entry"), the search-floor triangles carry "at buyers' price" in place, and b's header names what varies
# (the year competing clean supply arrives). The definitions and the competing-supply mechanism are in the figure legend.
# Compact layout: one key row at the top, the column headers on the line above the axes, the column of what sequential
# entry adds 3 mm right of a, and b's change column on the same left edge; rows 3 mm apart.
LAYOUT = dict(
    height=81.2,
    a=(31.8, 7.6, 110.2, 43), a_col=(145, 7.6, 31.6, 43), a_key=(0.4, 2.4),
    b=(31.8, 62.2, 110.2, 12), b_col=145.0,
    heads=dict(a=(0, 0.4), b=(0, 57.6)),
)
ED5_ORDER = ["No support", "PTC", "Reference ITC", "Extended ITC", "Carbon price", "ITC + loan guarantee", "ITC + carbon price"]
ED5_BG = [("Mid-cost component learning", C.comp, "o", -0.19), ("Low-cost 20% system learning", C.sys, "o", 0.19)]
ED5_XLIM = (-8, 135)


def _ed5_floor(ax, y, fam, note="at buyers' price"):
    """First orders already at the buyers' baseline price: the search cannot go lower (left-pointing triangle),
    labelled in place."""
    M.dot(ax, 0.9, y, getattr(fam, "S", fam.M), marker="<", zorder=4, clip_on=False)
    M.label(ax, 3.0, y, note, va="center", color=INK2)


def ed5():
    L = LAYOUT
    cv = Canvas("ed5", L["height"])
    pe = sd("Fig5b_policy_entry").set_index(["background", "decision_perspective", "policy"]).entry_upper_usd_per_mwh

    # ---------------------------------------------------------------------------------------------- a
    ax = cv.ax("a", L["a"])
    kx = cv.ax("a_col", L["a_col"], sharey=ax)
    yy = np.arange(len(ED5_ORDER), dtype=float)
    ax.plot([0, 0], [-0.62, len(ED5_ORDER) - 0.4], color=INK2, lw=LW.guide, zorder=1.5)
    kx.plot([0, 0], [-0.62, len(ED5_ORDER) - 0.4], color=INK2, lw=LW.guide, zorder=1.5)
    for bg, fam, mk, off in ED5_BG:
        for yi, pol in zip(yy + off, ED5_ORDER):
            a, b = pe.loc[(bg, "Coordinated deployment", pol)], pe.loc[(bg, "Sequential entry", pol)]
            assert b > a
            # anchor: the requirement under coordinated deployment
            if a > 0:
                M.dot(ax, a, yi, getattr(fam, "S", fam.M), marker=mk)
                M.label(ax, a + 2.2, yi, fmt(a), va="center")
            else:
                _ed5_floor(ax, yi, fam)
            # what sequential entry adds (at least that much when the coordinated value sits on the search floor)
            kx.plot([0, b - a], [yi, yi], color=getattr(fam, "S", fam.M), lw=LW.secondary, solid_capstyle="butt", zorder=2)
            if a > 0:
                M.dot(kx, b - a, yi, getattr(fam, "S", fam.M), marker=mk)
                M.label(kx, b - a + 1.8, yi, f"+{fmt(b - a)}", va="center")
            else:
                M.dot(kx, b - a + 0.6, yi, getattr(fam, "S", fam.M), marker=">", zorder=4)
                M.label(kx, b - a + 2.6, yi, f"≥+{fmt(b - a)}", va="center")
    ax.set_yticks(yy)
    ax.set_yticklabels(ED5_ORDER)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(ED5_ORDER) - 0.4, -0.62)
    ax.set_xlim(*ED5_XLIM)
    ax.set_xticks([0, 25, 50, 75, 100, 125])
    ax.set_xlabel("Additional revenue needed for first orders (USD per MWh)")
    M.label(ax, 0.0, -0.66, "0 = buyers' price", ha="left", va="bottom", color=INK2, clip_on=False)
    kx.set_xlim(0, 62)
    kx.set_xticks([0, 25, 50])
    kx.tick_params(axis="y", left=False, labelleft=False)
    kx.spines["left"].set_visible(False)
    kx.set_xlabel("USD per MWh")
    # column headers: what each column holds
    cv.text(L["a_col"][0] + L["a_col"][2] / 2, L["a_col"][1] - 0.6, "Added by sequential entry", ha="center",
            va="bottom")
    cv.text(L["a"][0] + L["a"][2] / 2 + 6, L["a"][1] - 0.6, "Required under coordinated deployment", ha="center",
            va="bottom")
    # key: one row, the two cases (colour)
    ky0, kh = L["a_key"]
    kk = cv.ax("a_key", (L["a"][0], ky0, 120, kh))
    kk.set_axis_off()
    kk.set_xlim(0, 120)
    kk.set_ylim(kh, 0)
    xk, yk = 0.0, kh / 2
    for txt, col in (("Mid-range first-plant cost, component learning", C.comp.M),
                     ("Low first-plant cost, 20% system learning", C.sys.S)):
        M.dot(kk, xk + 1.0, yk, col, clip_on=False)
        M.label(kk, xk + 2.6, yk, txt)
        xk += 2.6 + 1.06 * len(txt) + 5.0
    cv.head("a", *L["heads"]["a"], "Coordinated deployment against sequential entry")

    # ---------------------------------------------------------------------------------------------- b
    st = sd("ED_substitute_timing").set_index(["background", "policy", "competing_clean_supply_year"])
    st = st.entry_upper_usd_per_mwh
    years = [2034, 2040, 2045]
    rows = [("Mid-cost component learning", "Reference ITC", "Component, ITC"),
            ("Mid-cost component learning", "ITC + carbon price", "Component, ITC + carbon price"),
            ("Low-cost 20% system learning", "Reference ITC", "System 20%, ITC"),
            ("Low-cost 20% system learning", "ITC + carbon price", "System 20%, ITC + carbon price")]
    fams = {bg: (fam, mk) for bg, fam, mk, _ in ED5_BG}
    bx = cv.ax("b", L["b"])
    bx.plot([0, 0], [-0.55, len(rows) - 0.45], color=INK2, lw=LW.guide, zorder=1.5)
    for i, (bg, pol, _) in enumerate(rows):
        fam, mk = fams[bg]
        v = np.array([st.loc[(bg, pol, y)] for y in years])
        # Fig. 5b shows the same cases at the reference timing (competing supply from 2034)
        assert v[0] == pe.loc[(bg, "Coordinated deployment", pol)]
        if np.all(v == v[0]):
            if v[0] > 0:
                M.dot(bx, v[0], i, getattr(fam, "S", fam.M), marker=mk)
                M.label(bx, v[0] + 3.0, i, "same in all three years", va="center", color=INK2)
            else:
                _ed5_floor(bx, i, fam, note="at buyers' price in all three years")
            ch = "0" if v[0] > 0 else "at buyers' price"
        else:
            assert np.all(np.diff(v) < 0)
            for k in range(len(years) - 1):
                M.arrow(bx, (v[k] - 1.6, i), (v[k + 1] + 1.6, i), kind="data", color=getattr(fam, "S", fam.M))
            for y, x in zip(years, v):
                M.dot(bx, x, i, getattr(fam, "S", fam.M), marker=mk)
                M.label(bx, x, i - 0.42, f"{y}", ha="center", va="bottom", color=INK2)
            M.label(bx, v[0] + 3.0, i, f"{fmt(v[0])} → {fmt(v[1])} → {fmt(v[2])}", va="center")
            M.label(bx, 136, i, "competing supply caps the buyers' price", ha="right", va="center", color=INK2)
            ch = f"−{fmt(v[0] - v[-1])}"
        cv.text(L["b_col"], L["b"][1] + (i + 0.55) / (len(rows) + 0.1) * L["b"][3], ch, ha="left", va="center")
    cv.text(L["b_col"], L["b"][1] - 0.6, "Change, 2034 to 2045", ha="left", va="bottom")
    cv.text(L["b"][0] + L["b"][2] / 2 + 6, L["b"][1] - 0.6, "Competing clean supply from 2034, 2040 or 2045",
            ha="center", va="bottom")
    bx.set_yticks(range(len(rows)))
    bx.set_yticklabels([r[2] for r in rows])
    bx.tick_params(axis="y", length=0, pad=2.5)
    bx.spines["left"].set_visible(False)
    bx.set_ylim(len(rows) - 0.45, -0.55)
    bx.set_xlim(*ED5_XLIM)
    bx.set_xticks([0, 25, 50, 75, 100, 125])
    bx.set_xlabel("Additional revenue needed for first orders (USD per MWh)")
    cv.head("b", *L["heads"]["b"], "Delaying competing clean supply matters only with a carbon price")
    return cv


K.save(ed5().fig, "ed5_perspectives", OUT_ED)
