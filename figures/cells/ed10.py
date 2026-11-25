# %% ed10
# Extended Data Fig. 10 | Revenue needed to sustain orders after support ends.
# Per first-plant cost tier, two aligned columns: the requirement when support ends in 2035 (the absolute anchor, value
# printed, on one USD per MWh axis shared by the tiers) and what ending support in 2040 instead changes, as a stem from
# 0. Under component learning the two end years differ by only 2.3-7.0 USD per MWh, too little to read as two markers on
# the full axis. Requirements above the search ceiling of 150 USD per MWh are triangles in the grey band beyond it; a
# change bounded by the ceiling ends in a triangle and is printed with "<=", and none is drawn when both are above it.
# Blue: component learning; red: system learning.
# No key: column heads name the two columns ("Support ends 2035", "Change if ends 2040"), the ceiling band is labelled
# where its triangles are, and the figure legend gives the triangle symbols. The change stems are plain (as in Extended Data
# Fig. 6); a stem bounded by the ceiling ends in a triangle.
# Compact layout: tier names on the top line, column heads under them, then the axes; row labels close to the left
# edge. The two 2035 values cited in the article are boxed (thin grey outline), as bold is kept for panel letters.
LAYOUT = dict(
    height=48.9,
    x0=36.7, w_abs=30.6, gap_in=1.4, w_chg=8.4, w_lab=5.6, gap=2.4, top=8.4, h=33.0,
    title=(0, 1), tier_y=2.4,
)
ED10_ROWS = [("Component, reference", "Component, reference rates"), ("Component, high priors", "Component, high-end rates"),
             ("Component + first-plant premium learns", "Component, first-plant premium learns"),
             ("System 10%", "System learning 10%"), ("System 15%", "System learning 15%"), ("System 20%", "System learning 20%")]
ED10_TIERS = [("Low-cost", "Low first-plant cost (×0.75)"), ("Mid-cost", "Mid-range first-plant cost (×1)"),
              ("High-cost", "High first-plant cost (×1.5)")]
ED10_CITED = {("Component, reference", "Mid-cost"), ("System 20%", "Mid-cost")}  # 2035 values cited in the article
ED10_CEIL, ED10_XMIN, ED10_XMAX = 150.0, -8.0, 168.0
ED10_CMIN = -19.0  # change axis, USD per MWh


def ed10():
    L = LAYOUT
    cv = Canvas("ed10", L["height"])
    m = sd("ED10_continuity_matrix")
    q = m.set_index(["learning", "first_plant_cost", "support_ends"])
    assert (m[m.upper_usd_per_mwh.isna()].lower_usd_per_mwh >= ED10_CEIL).all()
    yy = np.array([0, 1, 2, 3.35, 4.35, 5.35])
    ylim = (5.9, -0.6)
    span = L["w_abs"] + L["gap_in"] + L["w_chg"] + L["w_lab"]
    changes = {"comp": [], "sys": []}
    for j, (tier, tname) in enumerate(ED10_TIERS):
        xa0 = L["x0"] + j * (span + L["gap"])
        ax = cv.ax(f"t{j}", (xa0, L["top"], L["w_abs"], L["h"]))
        cx = cv.ax(f"c{j}", (xa0 + L["w_abs"] + L["gap_in"], L["top"], L["w_chg"], L["h"]))
        ax.axvspan(ED10_CEIL, ED10_XMAX, color=C.demand.L, lw=0, zorder=0)
        cx.plot([0, 0], [ylim[1], ylim[0] - 0.3], color=INK2, lw=LW.guide, zorder=1.5)
        for i, (key, _) in enumerate(ED10_ROWS):
            fam = C.sys if key.startswith("System") else C.comp
            y = yy[i]
            a, b = q.loc[(key, tier, 2035), "upper_usd_per_mwh"], q.loc[(key, tier, 2040), "upper_usd_per_mwh"]
            ca, cb = pd.isna(a), pd.isna(b)
            assert not (cb and not ca)  # a later end date never needs more revenue
            # anchor: support ends in 2035
            if ca:                                          # above the search ceiling: triangle in the band
                M.dot(ax, ED10_CEIL + 4.0, y, getattr(fam, "S", fam.M), marker=">", zorder=4)
            else:
                M.dot(ax, a, y, getattr(fam, "S", fam.M), zorder=4)
                if (key, tier) in ED10_CITED:
                    # boxed; to the left of the dot where the box would run into the ceiling band
                    left = a > 100
                    M.note_box(ax, (a - 10.0 if left else a + 10.0, y), fmt(a), ha="right" if left else "left", va="center")
                else:
                    M.label(ax, a + 6.5, y, fmt(a), ha="left", va="center")
            # change when support ends in 2040 instead
            xl = L["w_chg"] + 0.5  # label column, in mm right of the change axis origin
            if ca and cb:
                M.label(ax, ED10_CEIL - 2.0, y, "both above 150", ha="right", va="center", color=INK2)
                cv.text(xa0 + L["w_abs"] + L["gap_in"] + xl, L["top"] + (y - ylim[1]) / (ylim[0] - ylim[1]) * L["h"],
                        "–", ha="left", va="center", color=INK2)
                continue
            if ca:
                # 2035 above the ceiling: the change is at most the 2040 value minus the ceiling
                d = b - ED10_CEIL
                cx.plot([0, d], [y, y], color=getattr(fam, "S", fam.M), lw=LW.primary, solid_capstyle="butt", zorder=2)
                M.dot(cx, d - 0.6, y, getattr(fam, "S", fam.M), size="S", marker="<", zorder=4)
                txt = f"≤{fmt(d)}"
            else:
                d = b - a
                assert d < 0
                changes["sys" if key.startswith("System") else "comp"].append(round(-d, 1))
                cx.plot([0, d], [y, y], color=getattr(fam, "S", fam.M), lw=LW.primary, solid_capstyle="butt", zorder=2)
                txt = fmt(d)
            cv.text(xa0 + L["w_abs"] + L["gap_in"] + xl, L["top"] + (y - ylim[1]) / (ylim[0] - ylim[1]) * L["h"], txt,
                    ha="left", va="center")
        ax.set_xlim(ED10_XMIN, ED10_XMAX)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 50, 100, 150])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_yticks(yy)
        ax.set_yticklabels([r[1] for r in ED10_ROWS] if j == 0 else [])
        cx.set_xlim(ED10_CMIN, 0.6)
        cx.set_ylim(*ylim)
        cx.set_xticks([-15, 0])
        cx.set_yticks([])
        cx.spines["left"].set_visible(False)
        cv.text(xa0, L["tier_y"], tname, ha="left", va="bottom")
        cv.text(xa0 + L["w_abs"] + L["gap_in"] + (L["w_chg"] + L["w_lab"]) / 2, L["top"] - 0.6, "Change if\nends 2040",
                ha="center", va="bottom", color=INK2, linespacing=1.05)
        cv.text(xa0 + L["w_abs"] * (75 - ED10_XMIN) / (ED10_XMAX - ED10_XMIN), L["top"] - 0.6, "Support\nends 2035",
                ha="center", va="bottom", color=INK2, linespacing=1.05)
        if j == 2:
            M.label(ax, (ED10_CEIL + ED10_XMAX) / 2, -0.95, "Above\nceiling", ha="center", va="bottom", fs=FS.t2,
                    color=INK2, linespacing=1.0, clip_on=False)
    # the ranges quoted in the figure legend
    assert (min(changes["comp"]), max(changes["comp"]), min(changes["sys"]), max(changes["sys"])) == (2.3, 7.0, 8.2, 16.4)
    cv.text(L["x0"] + 1.5 * span + L["gap"], L["top"] + L["h"] + 4.6,
            "Additional revenue needed for five years of continued orders (USD per MWh)", ha="center", va="top",
            fontsize=plt.rcParams["axes.labelsize"])
    # no figure title in the panel: the figure legend names it
    return cv


K.save(ed10().fig, "ed10_continuity", OUT_ED)
