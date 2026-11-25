# %% ed6
# Extended Data Fig. 6 | Additional revenue needed for first orders by learning representation, one small multiple per
# first-plant cost tier. Each facet pairs an absolute anchor (the requirement with the reference ITC, a dot with its
# value on a shared 0-150 axis) with a narrow column of stems from 0 giving the ITC's effect (no support minus the
# reference ITC). When the no-support requirement lies above the 150 USD per MWh search ceiling the effect is only a
# lower bound: the stem stops at that bound and ends in a triangle ("≥"). Every learning representation has its
# own row; none is merged.
# No key: the axis title names the dots and stems, the column heads name the stems, the "≥" labels mark the bounds,
# and the figure legend gives the symbols. Compact layout: the letters on the top line, level with the column heads.
LAYOUT = dict(
    height=53.6,
    labels_x=0.1, top=8.6, facet_h=36,
    # per facet: (x of the level axis, its width, x of the effect column, its width); the row names end 3 mm left of
    # the first level axis and the last column's labels end at the right edge
    facets=[(39.1, 27.6, 69.7, 11.5), (88.2, 27.6, 118.8, 11.5), (137.3, 27.6, 167.9, 11.5)],
    heads=[(35.6, 0.4, "Low first-plant cost (×0.75)"), (84.7, 0.4, "Mid-range first-plant cost (×1)"),
           (133.8, 0.4, "High first-plant cost (×1.5)")],
)
ED6_ROWS = [("Component, reference rates", "Component, reference"),
            ("Component, high-end rates", "Component, high priors"),
            ("Component, first-plant premium learns", "Component + first-plant premium learns"),
            ("System learning 10%", "System 10%"), ("System learning 15%", "System 15%"),
            ("System learning 20%", "System 20%")]
ED6_TIERS = ["Low-cost", "Mid-cost", "High-cost"]
ED6_CEILING = 150.0
ED6_EFFECT_MAX = 40.0


def ed6():
    L = LAYOUT
    cv = Canvas("ed6", L["height"])
    h = sd("ED_entry_cost_learning_policy")
    v = h.set_index(["learning", "cost_tier", "policy"]).entry_upper_usd_per_mwh
    assert v.xs("Reference ITC", level="policy").notna().all()
    ypos = np.array([0.0, 1.0, 2.0, 3.4, 4.4, 5.4])
    ylim = (ypos[-1] + 0.6, -0.6)
    lab = cv.ax("labels", (L["labels_x"], L["top"], L["facets"][0][0] - L["labels_x"] - 3, L["facet_h"]))
    lab.set_xlim(0, 1)
    lab.set_ylim(*ylim)
    lab.axis("off")
    for (name, _), yy in zip(ED6_ROWS, ypos):
        M.label(lab, 1.0, yy, name, ha="right", va="center")
    for j, (tier, (x0, w0, x1, w1)) in enumerate(zip(ED6_TIERS, L["facets"])):
        ax = cv.ax(f"level{j}", (x0, L["top"], w0, L["facet_h"]))
        ex = cv.ax(f"effect{j}", (x1, L["top"], w1, L["facet_h"]))
        ax.axvspan(-8, 0, color=C.demand.F, lw=0, zorder=0)
        for (name, key), yy in zip(ED6_ROWS, ypos):
            fam = C.sys if key.startswith("System") else C.comp
            col = C.comp.D if key == "Component, reference" else getattr(fam, "S", fam.M)
            itc = float(v[(key, tier, "Reference ITC")])
            ns = v[(key, tier, "No support")]
            M.dot(ax, itc, yy, col)
            M.label(ax, itc - 6.0, yy, fmt(itc), ha="right", va="center")
            # effect of the credit: exact when both requirements are inside the search range, a lower bound otherwise
            if pd.isna(ns):
                eff, txt = ED6_CEILING - itc, "≥" + fmt(ED6_CEILING - itc)
            else:
                eff, txt = float(ns) - itc, fmt(float(ns) - itc)
            assert 0 < eff < ED6_EFFECT_MAX, (key, tier, eff)
            ex.plot([0, eff], [yy, yy], color=getattr(fam, "S", fam.M), lw=LW.primary, solid_capstyle="butt", zorder=3)
            if pd.isna(ns):                               # a lower bound: the stem ends in a triangle
                M.dot(ex, eff, yy, getattr(fam, "S", fam.M), marker=">", zorder=4)
            M.label(ex, eff + (4.0 if pd.isna(ns) else 2.6), yy, txt, ha="left", va="center")
        ax.set_xlim(-8, 155)
        ax.set_ylim(*ylim)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 50, 100, 150])
        ex.set_xlim(0, ED6_EFFECT_MAX)
        ex.set_ylim(*ylim)
        ex.set_yticks([])
        ex.spines["left"].set_visible(False)
        ex.axvline(0, color=INK, lw=LW.axis, zorder=2)
        ex.set_xticks([0, 20])
        M.label(ex, 0.0, -0.75, "Lowered\nby ITC", ha="left", va="bottom", color=INK2, linespacing=1.0)
        if j == 0:
            M.label(ax, -6.0, -0.75, "0 = buyers' price", ha="left", va="bottom", color=INK2)
        cv.head("abc"[j], *L["heads"][j][:2])
        # the facet's cost tier, on the letter line (a category name, like ED10's tier names; not a panel title)
        cv.text(L["heads"][j][0] + 3.6, L["heads"][j][1] + 0.45, L["heads"][j][2], ha="left", va="top")
    cv.text(L["facets"][1][0] + L["facets"][1][1] / 2, L["top"] + L["facet_h"] + 5.2,
            "Additional revenue needed for first orders with the reference ITC, and the part the ITC removes "
            "(USD per MWh)", ha="center", va="top", fontsize=plt.rcParams["axes.labelsize"])  # an axis title
    return cv


K.save(ed6().fig, "ed6_entry_heatmap", OUT_ED)
