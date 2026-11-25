# %% ed4
# Extended Data Fig. 4 | Learning representations (a, small multiples grouped by what each representation changes,
# each against the reference component curve, with a line-end strip giving the reduction at 100 GW and the long-run
# floor of every representation) and all 15 cost items that learn, ranked by what one point of extra learning saves (b).
# Compact layout: the letter sits level with the column heads of the first row, rows 3 mm apart, each group head just
# above its plot (head_dy, mm), the floor column close to the reduction column.
LAYOUT = dict(
    height=144.0,
    a1=(13, 5.3, 29, 37), a2=(99.2, 5.3, 29, 37), a3=(13, 51.0, 29, 37), a4=(99.2, 51.0, 29, 37),
    names_dx=3.3, red_x=36.2, floor_x=51.4,          # mm from the plot's right edge: name start, right edges of the numbers
    head_dy=1.0,
    b=(70, 100.4, 78, 36), b_rate=153,
    label_gap=1.12,
    heads=dict(a=(0, 0.4, "Cost at 100 GW falls 6.2–44.7% under component learning, 48.4–68.9% under system learning"),
               b=(0, 97.2, "What one point of extra learning saves, for each cost item that learns")),
)
ED4_GROUPS = [
    ("Speed of learning", ["Component, rates ×0.5 / 0", "Component, rates ×2 / ×3"]),
    ("What learns", ["Contingency scales with cost", "Contingency + indirects learn", "first-plant premium learns",
                     "Two buckets, fleet-wide"]),
    ("How experience is counted", ["Onsite experience not shared", "Two buckets, onsite per site",
                                   "Onsite experience counted per module"]),
    ("System learning", ["System learning 10%", "System learning 15%", "System learning 20%"]),
]
# drawn as a row of the strip but not as a line: its curve stays within 56 USD per kW of the reference everywhere
ED4_ON_REFERENCE = {"Onsite experience counted per module"}
ED4_NAME = {
    "Component, reference rates": "Reference",
    "Component, rates ×0.5 / 0": "Slower learning\n(factory ×0.5, site 0)",
    "Component, rates ×2 / ×3": "Faster learning\n(factory ×2, site ×3)",
    "Contingency scales with cost": "Contingency scales\nwith cost",
    "Contingency + indirects learn": "Broader learning coverage\n(contingency, indirects)",
    "first-plant premium learns": "First-plant premium\nlearns",
    "Two buckets, fleet-wide": "Two groups (16%/5%),\nfleet-wide",
    "Onsite experience counted per module": "Site experience\nper module ≈ reference",
    "Onsite experience not shared": "Site experience\nnot shared",
    "Two buckets, onsite per site": "Two groups, site\nexperience per site",
    "System learning 10%": "System 10%", "System learning 15%": "System 15%", "System learning 20%": "System 20%",
}
ED4_DASH = ["-", DASH.long, DASH.dot, (0, (4.0, 1.2, 0.8, 1.2))]
# line styles follow the meaning another figure gives them: broader learning coverage dotted and faster learning
# dashed, as in Fig. 6a; the first-plant premium is dash-dot-dot so that it repeats neither
ED4_LS = {"Contingency + indirects learn": DASH.dot, "Component, rates ×2 / ×3": DASH.long,
          "first-plant premium learns": (0, (4.0, 1.2, 0.8, 1.2, 0.8, 1.2))}
COA_ACCOUNT = {"18": "Other pre-construction", "21": "Structures", "22": "Reactor system", "23": "Energy conversion",
               "24": "Electrical equipment", "25": "Initial fuel", "26": "Miscellaneous equipment", "28": "Simulator",
               "35": "Engineering services", "41": "Staff recruitment and training"}
COA_CHANNEL = {"site_labor": "site labor", "factory_manufacturing": "factory work", "site_material": "site materials",
               "fuel_fabrication": "fabrication", "ongoing_engineering": "ongoing work",
               "repeatable_preconstruction_services": "repeatable services", "simulator_hardware": "hardware", "account": None}


def _coa_name(code: str) -> str:
    """'21.site_labor' -> 'Structures, site labor (account 21)'."""
    acct, ch = code.split(".", 1)
    sub = COA_CHANNEL.get(ch, ch.replace("_", " "))
    if code == "26.account":      # the 8% item of account 26 is its factory work
        sub = "factory work"
    return f"{COA_ACCOUNT[acct]}{', ' + sub if sub else ''} (account {acct})"


def _spread(vals, gap):
    """Move label positions apart so neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(vals)[::-1]
    y = np.asarray(vals, float)[order].copy()
    for _ in range(500):
        moved = False
        for i in range(1, len(y)):
            if y[i - 1] - y[i] < gap - 1e-9:
                m = (y[i - 1] + y[i]) / 2
                y[i - 1], y[i] = m + gap / 2, m - gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def _pct(v: float) -> str:
    return f"{round(v * 100, 1):g}%"


def ed4():
    L = LAYOUT
    cv = Canvas("ed4", L["height"])
    cur = sd("ED4_learning_curves")
    cur = cur[cur.cum_gwe <= 300]
    pts = sd("Fig3d_learning_representations").set_index("representation")

    def line(rep):
        q = cur[cur.representation == rep].sort_values("cum_gwe")
        return q.cum_gwe.to_numpy(), q.plant_cost_usd_per_kw.to_numpy() / 1000

    # ---------------------------------------------------------------------------------------------- a
    xr, yr = line("Component, reference rates")
    for rep in ED4_ON_REFERENCE:
        assert np.abs(line(rep)[1] - yr).max() * 1000 < 56.0, rep
    for g, (box, (head, reps)) in enumerate(zip(("a1", "a2", "a3", "a4"), ED4_GROUPS)):
        bx_ = L[box]
        ax = cv.ax(box, bx_)
        fam = C.sys if head.startswith("System") else C.comp
        M.vguide(ax, 100, color=C.ctx.M)
        ax.plot(xr, yr, color=C.comp.D, lw=LW.primary, zorder=4)
        ends = {"Component, reference rates": yr[-1]}
        k = 0
        for rep in reps:
            if rep in ED4_ON_REFERENCE:
                ends[rep] = yr[-1]
                continue
            x, y = line(rep)
            ax.plot(x, y, color=getattr(fam, "S", fam.M), lw=LW.primary, ls=ED4_LS.get(rep, ED4_DASH[k % len(ED4_DASH)]),
                    zorder=3)
            ends[rep] = y[-1]
            k += 1
        keys = list(ends)
        ly = _spread([ends[r] - 0.001 * i for i, r in enumerate(keys)], L["label_gap"])
        tr = ax.get_yaxis_transform()
        w = bx_[2]
        x_name, x_red, x_floor = (1 + L["names_dx"] / w, 1 + L["red_x"] / w, 1 + L["floor_x"] / w)
        for r, yl in zip(keys, ly):
            ax.plot([1.0, 1.0 + 0.9 / w, 1.0 + 2.6 / w], [ends[r], yl, yl], color=INK2, lw=LW.leader, transform=tr,
                    clip_on=False)
            ax.text(x_name, yl, ED4_NAME[r], transform=tr, ha="left", va="center", fontsize=FS.t2, color=INK,
                    linespacing=1.05)
            p = pts.loc[r]
            ax.text(x_red, yl, f"{fmt(p.reduction_at_100gw * 100)}%", transform=tr, ha="right", va="center",
                    fontsize=FS.t2, color=INK)
            ax.text(x_floor, yl, fmt(p.cost_floor_usd_per_kw, 0), transform=tr, ha="right", va="center",
                    fontsize=FS.t2, color=INK)
        if g < 2:                                     # column heads once, over the top row (the columns align)
            top = 11.4 + 0.15
            ax.text(x_red, top, "Reduction\nat 100 GW", transform=tr, ha="right", va="bottom", fontsize=FS.t2,
                    color=INK2, linespacing=1.0)
            ax.text(x_floor, top, "Floor\n(USD per kW)", transform=tr, ha="right", va="bottom", fontsize=FS.t2,
                    color=INK2, linespacing=1.0)
        M.log_capacity_axis(ax, lim=(0.42, 300), label="Cumulative ordered capacity (GW)" if g >= 2 else None)
        ax.set_ylim(2.5, 11.4)
        ax.set_yticks([4, 6, 8, 10])
        if g % 2 == 0:
            ax.set_ylabel("New-plant cost\n(thousand USD per kW)", linespacing=1.2)
        M.label(ax, 0.0, 1.0 + L["head_dy"] / bx_[3], head, coords="axes", ha="left", va="bottom")
        if g == 0:
            M.label(ax, 0.62, 3.0, f"First plant\n{fmt(N['foak_usd_per_kw'], 0)} USD per kW", va="bottom", ha="left",
                    linespacing=1.1)
            M.label(ax, 100 * 0.92, 11.3, "100 GW", ha="right", va="top", color=INK2)
    for is_sys in (False, True):
        r_ = pts[pts.index.str.startswith("System") == is_sys].reduction_at_100gw * 100
        assert f"{fmt(r_.min())}–{fmt(r_.max())}%" in L["heads"]["a"][2], (is_sys, r_.min(), r_.max())
    cv.head("a", *L["heads"]["a"][:2], L["heads"]["a"][2])

    # ---------------------------------------------------------------------------------------------- b
    rk = sd("ED_component_ranking")
    t = rk[(rk.intervention_type == "component_plus_1pp") & (rk.target_gwe == 100)].sort_values("saving_usd_per_kw",
                                                                                             ascending=False)
    assert len(t) == 15
    bx = cv.ax("b", L["b"])
    yy = np.arange(len(t))
    bx.hlines(yy, 0, t.saving_usd_per_kw, color=C.comp.M, lw=LW.secondary, zorder=2)
    M.dot(bx, t.saving_usd_per_kw, yy, C.comp.M)
    for yi, r in zip(yy, t.itertuples()):
        s = fmt(r.saving_usd_per_kw, 0) if r.saving_usd_per_kw >= 0.5 else "<1"
        M.label(bx, r.saving_usd_per_kw + 1.6, yi, s, va="center")
    rx = bx.get_yaxis_transform()
    xr_ = (L["b_rate"] - L["b"][0]) / L["b"][2]
    for yi, r in zip(yy, t.itertuples()):
        bx.text(xr_, yi, f"{_pct(r.baseline_lr)} → {_pct(r.scenario_lr)}", transform=rx, ha="left", va="center",
                fontsize=FS.t2, color=INK)
    bx.text(xr_, -1.15, "Learning rate", transform=rx, ha="left", va="center", fontsize=FS.t2, color=INK2)
    total = float(t.saving_usd_per_kw.sum())
    gap = float(pts.loc["Component, reference rates", "new_plant_cost_100gw_usd_per_kw"]
                - pts.loc["System learning 10%", "new_plant_cost_100gw_usd_per_kw"])
    M.label(bx, 69, 11.6, f"Sum of the 15 single-item savings: {fmt(total, 0)} USD per kW,\n"
            f"{fmt(total / gap * 100)}% of the gap to 10% system learning", ha="right", va="center", linespacing=1.15)
    bx.set_yticks(yy)
    bx.set_yticklabels([_coa_name(c) for c in t.component])
    bx.tick_params(axis="y", length=0, pad=2.5)
    bx.spines["left"].set_visible(False)
    bx.set_xlim(-0.9, 70)
    bx.set_ylim(len(t) - 0.4, -0.7)
    bx.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    bx.set_xlabel("Saving at 100 GW per percentage-point rise in one item's learning rate (USD per kW)")
    cv.head("b", *L["heads"]["b"][:2], L["heads"]["b"][2])
    return cv


K.save(ed4().fig, "ed4_learning", OUT_ED)
