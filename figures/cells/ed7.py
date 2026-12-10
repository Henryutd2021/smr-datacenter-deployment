# %% ed7
# Extended Data Fig. 7 | Every single-factor change in the additional revenue needed for first orders, as a change
# from each background's reference on one axis, both backgrounds in the same row: mid-range first-plant cost with
# component learning (upper bar) and low first-plant cost with 20% system learning (lower bar), both with the
# reference ITC. Bars are the search intervals of the change. A change that is not detectable is an open grey dot at 0
# ("≈0"); changes not detectable in either background are listed in one line per group, behind the same symbol.
# Labels are the difference of the upper ends of the two search intervals; where the requirement reached the search
# floor of 0 the label is instead the upper bound of the change interval ("≤").
import textwrap

LAYOUT = dict(
    row=2.6, txt=2.2, top=11.6, bottom=13,                  # mm per plotted row, per wrapped text line
    key_dy=10.2,                                            # first key row, mm above the plot (on the top line)
    x_lab=2, x_plot=66, w_plot=84, x_num=153,
    xlim=(-76, 64), title=(0, 1),
)
ED7_NAME = {"Lock-in 5 yr": "Lock-in 5 years", "Lock-in 10 yr": "Lock-in 10 years", "Lock-in 20 yr": "lock-in 20 years",
            "Buyer waits up to 2 yr": "Buyer waits up to 2 years", "Buyer waits up to 3 yr": "Buyer waits up to 3 years",
            "Sites open 3 yr earlier": "sites ready 3 years earlier", "Sites open 3 yr later": "Sites ready 3 years later",
            "WACC 5%": "Cost of capital 5%", "WACC 9%": "Cost of capital 9%", "10-yr contract": "10-year contract",
            "30-yr contract": "30-year contract", "Grid adder 12": "Grid delivery adder 12 USD per MWh",
            "Private-wire bypass value 20": "private wire bypass value 20 USD per MWh",
            "Speed-to-power value 50": "Speed-to-power value 50 USD per MWh",
            "Clean substitute premium 10": "Clean substitute premium 10 USD per MWh",
            "Onsite experience not shared": "site experience not shared", "Renewal always open": "renewal always open",
            "Half of unannounced load": "half or", "All unannounced load": "all unannounced load",
            "Strict eligibility": "strict eligibility", "Exclude loads without a balancing authority": "loads without a BA excluded",
            "Merchant sales up to 50%": "merchant sales up to 50%", "No merchant sales": "no merchant sales",
            "Connection cost 450 USD per kW": "connection cost 450 USD per kW", "Non-ISO regions pooled": "non-ISO regions pooled",
            "Private-wire pools by region": "private wire pools by region", "No minimum contract fill": "no minimum sales requirement",
            "Contingency follows learning": "contingency scales with cost",
            # names as in Extended Data Fig. 4 and the article's Methods (the figure data keep the run names)
            "Retail reference price": "Retail baseline price",
            # no hyphen in open compounds (the Source Data keep the run name "No clean-power value")
            "No clean-power value": "No clean energy value", "As-built reference price": "Retail prices outside markets"}
ED7_CATS = ["Procurement timing", "Demand volume", "Site access", "Finance", "Contract term", "Delivery", "Plant",
            "Cost and learning", "Buyer value"]
ED7_BG = [("Mid-cost component learning", C.comp, -0.19, "Mid-range"),
          ("Low-cost 20% system learning", C.sys, 0.19, "Low")]


def _ed7_rows(lev, L):
    """Rows in mm from the top of the plot: group heads, detectable changes, and one wrapped line per group for the
    changes that are not detectable in either background."""
    det_any = lev.groupby("change").det.any()
    mid_mid = lev[lev.background == ED7_BG[0][0]].set_index("change").mid
    items, y = [], 0.0
    for cat in ED7_CATS:
        chs = list(dict.fromkeys(lev[lev.category == cat].change))
        shown = sorted([c for c in chs if det_any[c]], key=lambda c: mid_mid.get(c, 0.0))
        hidden = [c for c in chs if not det_any[c]]
        items.append(("head", y, cat))
        y += L["txt"] + 0.3
        for c in shown:
            items.append(("row", y + L["row"] / 2 - L["txt"] / 2, c))
            y += L["row"]
        if hidden:
            s = "no detectable change: " + ", ".join(ED7_NAME.get(c, c) for c in hidden)
            s = s.replace("half or, all", "half or all")
            # keep the two-word term "private wire" on one line (a no-break space during wrapping only)
            lines = [ln.replace(" ", " ") for ln in textwrap.wrap(s.replace("private wire", "private wire"), 58)]
            items.append(("none", y, lines))
            y += L["txt"] * len(lines)
        y += 1.6
    return items, y - 1.6


def ed7():
    L = LAYOUT
    lev = sd("Fig3e_entry_levers").copy()
    lev["det"] = (lev.change_lower_usd_per_mwh > 1e-9) | (lev.change_upper_usd_per_mwh < -1e-9)
    lev["mid"] = (lev.change_lower_usd_per_mwh + lev.change_upper_usd_per_mwh) / 2
    items, hplot = _ed7_rows(lev, L)
    cv = Canvas("ed7", L["top"] + hplot + L["bottom"])
    top = L["top"]
    lab = cv.ax("lab", (L["x_lab"], top, L["x_plot"] - L["x_lab"] - 2, hplot))
    lab.set_xlim(0, 1)
    lab.set_ylim(hplot, 0)
    lab.axis("off")
    ax = cv.ax("plot", (L["x_plot"], top, L["w_plot"], hplot))
    ax.set_ylim(hplot, 0)
    ax.patch.set_visible(False)
    num = cv.ax("num", (L["x_num"], top, 180 - L["x_num"], hplot))
    num.set_xlim(0, 1)
    num.set_ylim(hplot, 0)
    num.axis("off")
    step = 150 / 128
    # reference intervals: change_upper = entry_upper - reference_lower
    refs = {}
    for bg, *_ in ED7_BG:
        q = lev[lev.background == bg]
        ref_lo = float((q.entry_upper_usd_per_mwh - q.change_upper_usd_per_mwh).iloc[0])
        refs[bg] = (ref_lo, ref_lo + step)
    # buyer-value block, a sensitivity: tinted band across the figure
    yb = [y for k, y, p in items if k == "head" and p == "Buyer value"][0]
    cv.rect(0.5, top + yb - 0.8, 179, hplot - yb + 1.4, color=C.demand.L, lw=0, zorder=0)
    ax.axvspan(-step, step, color=C.ctx.F, alpha=0.45, lw=0, zorder=0.5)
    M.vguide(ax, 0, color=INK, ls="-", lw=LW.axis, zorder=2)          # the zero line is the axis of the changes
    # the change that brings the low-cost system background to the buyers' price (requirement 0)
    to_zero = -refs[ED7_BG[1][0]][1]
    M.vguide(ax, to_zero, color=C.sys.S, ls=DASH.guide, lw=LW.guide, zorder=1)
    for kind, y, p in items:
        if kind == "head":
            M.label(lab, 0, y + L["txt"] / 2, "Buyer value (sensitivity)" if p == "Buyer value" else p, va="center",
                    fs=FS.t1)
        elif kind == "none":
            M.dot(lab, 0.012, y + L["txt"] * 0.5, INK2, size="S", filled=False, clip_on=False)
            for i, ln in enumerate(p):
                M.label(lab, 0.04, y + L["txt"] * (i + 0.5), ln[0].upper() + ln[1:] if i == 0 else ln, va="center",
                        color=INK2)
        else:
            yc = y + L["txt"] / 2
            nm = ED7_NAME.get(p, p)
            M.label(lab, 0.04, yc, nm[0].upper() + nm[1:], va="center")
            for j, (bg, fam, dy, _) in enumerate(ED7_BG):
                q = lev[(lev.background == bg) & (lev.change == p)]
                xn = 0.08 + 0.54 * j
                if q.empty:
                    M.label(num, xn, yc, "not run", va="center", color=INK2)
                    continue
                r = q.iloc[0]
                lo, hi = float(r.change_lower_usd_per_mwh), float(r.change_upper_usd_per_mwh)
                yb_ = yc + dy * L["row"]
                if not r.det:                               # within one search step of the reference: open grey dot
                    M.dot(ax, 0.0, yb_, INK2, size="S", filled=False, zorder=4)
                    M.label(num, xn, yc, "≈0", va="center", color=INK2)
                    continue
                # stem from 0 to the interval, so magnitude reads from 0
                ax.plot([0, hi if hi < 0 else lo], [yb_, yb_], color=fam.F, lw=LW.secondary, zorder=2.5,
                        solid_capstyle="butt")
                ax.add_patch(Rectangle((lo, yb_ - 0.34), hi - lo, 0.68, color=getattr(fam, "S", fam.M), lw=0, zorder=3))
                if float(r.entry_upper_usd_per_mwh) == 0.0:   # requirement at the search floor: bound of the change
                    M.dot(ax, lo - 0.6, yb_, fam.D, size="S", marker="<", zorder=4)
                    txt = "≤ " + fmt(hi)
                else:                                       # difference of the upper ends (both intervals one step wide)
                    assert abs(r.mid - (r.entry_upper_usd_per_mwh - refs[bg][1])) < 1e-3  # CSV rounding
                    txt = fmt(r.mid, sign=True)
                M.label(num, xn, yc, txt, va="center")
    ax.set_xlim(*L["xlim"])
    ax.set_xticks([-60, -40, -20, 0, 20, 40, 60])
    ax.set_xticklabels(["−60", "−40", "−20", "0", "+20", "+40", "+60"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in additional revenue needed for first orders\n(USD per MWh, from each reference)",
                  linespacing=1.15)
    # title, keys and column heads
    # no figure title in the panel: the figure legend names it
    for j, (bg, fam, _, short) in enumerate(ED7_BG):
        name = ("Mid-range first-plant cost, component learning" if j == 0
                else "Low first-plant cost, 20% system learning")
        M.key_patch(lab, 0.0, 1.0 + (L["key_dy"] - 3.0 * j) / hplot, f"{name} (reference {fmt(refs[bg][1])} USD per MWh)",
                    getattr(fam, "S", fam.M), w=0.045, h=1.3 / hplot)
        num.add_patch(Rectangle((0.08 + 0.54 * j - 0.08, -2.0), 0.06, 1.1, color=getattr(fam, "S", fam.M), lw=0, clip_on=False))
        M.label(num, 0.08 + 0.54 * j, -1.45, short, va="center")
    M.label(num, 0.0, -3.6, "Change", va="center", color=INK2)
    M.label(ax, step + 0.8, -0.9, "±1 search step", va="bottom", color=INK2)
    M.label(ax, to_zero - 0.8, -0.9, "Low first-plant cost\nreaches buyers' price", ha="right", va="bottom", color=INK2,
            linespacing=1.0)
    return cv


K.save(ed7().fig, "ed7_single_factors", OUT_ED)
