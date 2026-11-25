# %% ed8
# Extended Data Fig. 8 | Optimised paths at every revenue level. Capacity in service is cumulative orders moved five
# years later in every plan, so one panel carries both: order year on the bottom axis, year in service on the top
# axis. Capacity is on a log axis so the three low plans (2.8-6.0 GW) separate from the high ones (up to 86 GW).
# Compact layout: the top axis title starts at the top edge; the panel is taller so the log paths separate.
LAYOUT = dict(
    height=66,
    a=(11.1, 7.0, 143.4, 52),
    end_mm=dict(leader=(0.4, 3.4, 6.4), rev=7.6, plants=15.6),   # end-label columns, mm right of the axis end
    head=(0, 1),
)
LEAD = 5                  # years from order to service in every path (checked below)
PLANT_GW = 0.462


def ed8():
    from matplotlib.colors import LinearSegmentedColormap
    L = LAYOUT
    cv = Canvas("ed8", L["height"])
    op = sd("Fig4b_order_paths")
    pc = sd("Fig4c_path_cost")
    levels = sorted(op.additional_revenue.unique())
    ramp = LinearSegmentedColormap.from_list("rev", [C.comp.F, C.comp.M, C.comp.D])
    col = {lv: ramp(i / (len(levels) - 1)) for i, lv in enumerate(levels)}
    yrs = YEARS
    ax = cv.ax("a", L["a"])
    ax.axvspan(2029.5, 2034.5, color=C.supply.L, lw=0, zorder=0)
    cum, ends = {}, {}
    for lv in levels:
        q = op[op.additional_revenue == lv].set_index("order_year").plants.reindex(yrs, fill_value=0)
        c = q.cumsum() * PLANT_GW
        cum[lv] = c
        ins = pd.Series(c.values, index=yrs + LEAD)
        given = pc[pc.additional_revenue == lv].set_index("order_year").in_service_gw
        chk = ins.reindex(given.index).ffill().fillna(0.0)
        assert np.allclose(chk.values, given.values, atol=1e-6), lv
        ax.step(np.r_[yrs - 0.5, 2060.5], np.r_[c.values, c.values[-1]], where="post", color=col[lv], lw=LW.primary,
                zorder=3 + len(levels) - levels.index(lv) * 0.1)
        tl = bool(op[op.additional_revenue == lv].time_limited.iloc[0])
        ends[lv] = (float(c.values[-1]), f"{fmt(lv, 0 if lv == 150 else 1)}{'†' if tl else ''}", int(q.sum()))
    ax.set_yscale("log")
    ax.set_ylim(0.7, 130)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlim(2029.5, 2060.5)
    ax.set_xticks(range(2030, 2061, 5))
    ax.set_xlabel("Order year")
    ax.set_ylabel("Cumulative orders = capacity\nin service five years later (GW)", linespacing=1.25)
    top = ax.secondary_xaxis("top", functions=(lambda x: x + LEAD, lambda x: x - LEAD))
    top.set_xticks(range(2035, 2066, 5))
    top.set_xlabel("Year in service", labelpad=2.5)
    top.tick_params(axis="x", length=LW.tick_len, width=LW.tick)
    top.spines["top"].set_linewidth(LW.axis)
    # candidate load (average demand; ordered capacity is nameplate)
    M.hguide(ax, N["candidate_gw"])
    M.label(ax, 2036.0, N["candidate_gw"] * 1.07, f"Candidate load {fmt(N['candidate_gw'])} GW", va="bottom",
            color=INK2)
    M.label(ax, 2032.0, 30, "Factory\nramp", ha="center", va="center", linespacing=1.05)
    # 7.9 GW in service by 2040: every plan from 115.5 up has ordered 17 plants by 2035
    v35 = {lv: float(cum[lv][2035]) for lv in levels}
    hi = [lv for lv in levels if abs(v35[lv] - 7.854) < 1e-6]
    assert hi == [115.5, 125.5, 135.5, 150.0], hi
    M.dot(ax, 2035, 7.854, INK, zorder=12)
    M.leader(ax, (2035.15, 7.3), (2036.6, 2.05))
    M.label(ax, 2036.9, 2.05, f"{fmt(7.854)} GW in service by 2040", va="center")   # the figure legend names the plans
    # end labels, pushed apart in log space from the bottom up; columns in mm right of the axis end (xm: mm -> year)
    E = L["end_mm"]
    xm = lambda mm: 2060.5 + mm * 31.0 / L["a"][2]  # noqa: E731
    gap = 0.075
    pos, prev = {}, -1e9
    for lv in levels:
        pos[lv] = max(np.log10(ends[lv][0]), prev + gap)
        prev = pos[lv]
    for lv in levels:
        y0, y1 = ends[lv][0], 10 ** pos[lv]
        ax.plot([xm(v) for v in E["leader"]], [y0, y1, y1], color=col[lv], lw=LW.leader, clip_on=False)
        M.label(ax, xm(E["rev"]), y1, ends[lv][1], va="center", clip_on=False)
        M.label(ax, xm(E["plants"]), y1, f"{ends[lv][2]} plants", va="center", clip_on=False, color=INK2)
    M.label(ax, xm(E["rev"]), 10 ** (pos[levels[-1]] + 0.16), "Additional revenue\n(USD per MWh)", va="bottom",
            linespacing=1.1, clip_on=False)
    # no figure title in the panel: the figure legend names it
    return cv


K.save(ed8().fig, "ed8_paths", OUT_ED)
