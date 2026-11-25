# %% fig5
# Fig. 5 | Policy duration: entry, deployment paths and the support needed to keep orders going.
# a (hero) cumulative orders under three policies with equal line weights; what a longer credit adds (purple) and what
# a carbon price adds on top (brown) are the areas between the paths, labelled with their plant counts; the policy
# periods run below the time axis. b the drop in the revenue needed for first orders from each background's
# no-support value, single instruments above combinations; circles for both backgrounds (squares are kept for the
# 150 USD per MWh plans of Fig. 6), colour tells component (blue) from system learning (red). c the least-support
# paths: one lane per path, each self-described by its support bar and a title on the same line; annual orders as
# 0 / 1 / >=2 cells in neutral greys with the count in the cell (red is reserved for system learning); one box marks
# the whole run of years with at least two orders that starts with the first five-year window after support, labelled
# with its length and how it ends; the numbers sit in a table on the right aligned with the lanes.
# Compact layout: a and c share one year axis (same left and right edges); a's line-end labels sit inside the plot at
# the right end, each with its policy's public spending; b has a left column of policy names on a strict row grid, its
# axis on the line of a's ribbon axis; c's target note and table headers share one line above the lanes, and the
# count key sits under the table. One bar thickness (BAR_MM) for the policy periods, the drops in b and the support
# bars in c.
# The carbon price is teal grey (role A3), apart from the learning colours; the reference-ITC strip in a is the
# neutral grey of Figs 1b and 4a/4c.
import os  # noqa: E402
import matplotlib as mpl  # noqa: E402
from figkit import LAND, MK  # noqa: E402

LAYOUT = dict(
    height=121.6,
    a=(18, 2, 88, 57), a_rib=(18, 60.5, 88, 9.0),
    b=(131, 13.2, 48.7, 56.3), b_key=(112.5, 1.6), b_names=110.0,
    c=(18, 82.3, 88, 32.0), c_lane=10.8, c_head_y=(78.4, 80.8), c_tab=110.5, c_col=dict(sys=118.0, rev=140.0, sup=155.5, ten=179.7),
    c_key=(110.5, 113.2, 116.2), c_rule_y=83.3,
    heads=dict(a=(0, 0.4), b=(108.5, 0.4), c=(0, 77.0)),
)
BAR_MM = 1.8                     # one bar thickness in Fig. 5: policy periods (a), drops (b), support periods (c)
F5_B_ORDER = ["PTC", "Reference ITC", "Carbon price", "Extended ITC", "ITC + loan guarantee", "ITC + carbon price"]
F5_BG = [("Mid-cost component learning", C.comp, "o"), ("Low-cost 20% system learning", C.sys, "o")]
# annual orders in c: none, one, two or more in the system-learning family (all four paths are system-learning paths,
# the red background of b), counts in ink or white by contrast
F5_COUNT = (LAND, C.sys.F, C.sys.M)


def _f5_steps(series):
    """Cumulative plants with each year's orders counted within that year: x edges and y for step(where='post')."""
    cum = series.cumsum().to_numpy()
    return np.r_[YEARS - 0.5, YEARS[-1] + 0.5], np.r_[cum, cum[-1]]


def _f5_run(o, start):
    """Run of consecutive years with at least two orders that starts with the qualifying window: (end, censored)."""
    for y in YEARS[YEARS >= start]:
        if o[y] < 2:
            return y - 1, False
    return int(YEARS[-1]), True


# --- area style: the large 5a areas as a vertical fade (F5A_STYLE=vfade, as published), white at the panel's foot ---
F5A_STYLE = os.environ.get("F5A_STYLE", "solid")
F5A_START = float(os.environ.get("F5A_START", "0.95"))   # tint at the foot: 0 = full colour, 1 = white
F5A_GAMMA = float(os.environ.get("F5A_GAMMA", "1.8"))    # > 1 keeps the lower part light for longer (more white)


def _f5_tint(colour, t):
    c = np.array(mpl.colors.to_rgb(colour))
    return tuple(c + (1 - c) * t)


def _f5_area(ax, xs, lo, hi, colour, zorder=1):
    """Area between two cumulative step paths: flat fill (solid) or a vertical fade from near-white at y = 0 to the
    full colour at the top of the panel's data (vfade), clipped to the area."""
    if F5A_STYLE == "solid":
        ax.fill_between(xs, lo, hi, step="post", color=colour, alpha=0.6, lw=0, zorder=zorder)
        return
    from matplotlib.colors import LinearSegmentedColormap
    poly = ax.fill_between(xs, lo, hi, step="post", color="none", lw=0, zorder=zorder)
    cmap = LinearSegmentedColormap.from_list("f5", [_f5_tint(colour, F5A_START), colour])
    img = (np.linspace(0, 1, 512) ** F5A_GAMMA)[:, None]
    im = ax.imshow(img, extent=(float(xs[0]), float(xs[-1]), 0.0, float(np.max(hi))), origin="lower", aspect="auto",
                   cmap=cmap, vmin=0, vmax=1, interpolation="bilinear", zorder=zorder)
    im.set_clip_path(poly.get_paths()[0], transform=ax.transData)


def fig5():
    L = LAYOUT
    cv = Canvas("fig5", L["height"])
    pp = sd("Fig5a_policy_paths")
    info = sd("Fig5a_policy_summary").set_index("policy")
    itc = sd("Fig5a_itc_schedule")

    def path(pol):
        return pp[pp.policy == pol].set_index("order_year").plants.reindex(YEARS, fill_value=0)

    # ---------------------------------------------------------------------------------------------- a (hero)
    ax = cv.ax("a", L["a"])
    xs, ref = _f5_steps(path("Reference ITC"))
    _, ext = _f5_steps(path("Extended ITC"))
    _, car = _f5_steps(path("Carbon price"))
    for pol, y in (("Reference ITC", ref), ("Extended ITC", ext), ("Carbon price", car)):
        assert y[-1] == info.loc[pol, "plants"], pol
    assert (path("No support") == 0).all() and info.loc["No support", "plants"] == 0
    # what each longer or broader policy adds is the area between two paths
    _f5_area(ax, xs, ref, ext, C.support.F)
    _f5_area(ax, xs, ext, car, _f5_tint(C.carbon.F, 0.25))  # teal at 75% over white, near the weight of the blue area
    ax.plot([2029.5, 2060.5], [0, 0], color=C.ctx.M, lw=LW.primary, zorder=3, solid_capstyle="butt")
    ax.step(xs, car, where="post", color=C.carbon.M, lw=LW.primary, zorder=3)
    ax.step(xs, ext, where="post", color=C.support.M, lw=LW.primary, zorder=4)
    ax.step(xs, ref, where="post", color=C.support.D, lw=LW.primary, zorder=5)
    # the coincidences (same orders to 2034 and 2043) are stated in the figure legend; checked here
    same3 = int(YEARS[(path("Reference ITC") != path("Extended ITC")).to_numpy()][0]) - 1
    same2 = int(YEARS[(path("Extended ITC") != path("Carbon price")).to_numpy()][0]) - 1
    assert (same3, same2) == (2034, 2043)
    gain_ext = int(ext[-1] - ref[-1])
    early = int((path("Carbon price") - path("Extended ITC")).loc[2044:2048].sum())
    late = int((path("Carbon price") - path("Extended ITC")).loc[2055:2057].sum())
    assert (gain_ext, early, late, early + late) == (123, 13, 21, int(car[-1] - ext[-1]))
    assert (path("Extended ITC").loc[2051:] == 0).all() and (path("Carbon price").loc[2051:2054] == 0).all()
    lh = 2.43 / L["a"][3] * 195                                # one 6 pt line in data units
    # the scenario and the two coincidences in the empty upper left (reading aids: the hidden lines are not missing)
    M.label(ax, 2030.0, 187, "105.5 USD per MWh, mid-range first-plant cost,\ncomponent learning", ha="left", va="top",
            color=INK2, linespacing=1.15)
    M.label(ax, 2030.0, 187 - 2 * lh - 2.5, f"Same orders: all three to {same3},\nextended ITC and carbon price to {same2}",
            ha="left", va="top", color=INK2, linespacing=1.15)
    # the plants each area adds, inside the area
    M.label(ax, 2055.5, 74, f"+{gain_ext} plants", ha="center", va="center")
    # the carbon price's gain over the extended credit, where the brown area is that high (the figure legend names the phases)
    M.label(ax, 2058.3, (ext[-1] + car[-1]) / 2, f"+{early + late} plants", ha="center", va="center")
    M.vguide(ax, 2050.5, color=INK2, lw=LW.guide)
    ax.set_ylim(-5, 190)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("Plants ordered (cumulative)")
    M.year_axis(ax, label=None)
    ax.tick_params(labelbottom=False)
    # line-end labels inside the plot, right-aligned at the end of each path: plants, policy and ordered capacity, then
    # the policy's public spending, the total and the amount per GW on lines of their own (each with its unit) so that
    # every line stays right of the 2050 guide; carbon price above its path, the others where their area leaves room
    sup, per = info.public_support_pv_billion, info.support_pv_per_gw_billion
    cost = {pol: [f"{fmt(sup[pol])} billion USD,", f"{fmt(per[pol], 2)} billion USD per GW"]
            for pol in ("Reference ITC", "Extended ITC")}
    cost["Carbon price"] = ["No public spending"]
    # right ends overhang the plot so the labels clear the 2050 guide; with F5A_LABELS_IN=1 they sit inside the plot,
    # right-aligned 0.15 year inside the areas' right edge (the longest line still clears the guide by about 1 mm)
    xe = 2060.35 if os.environ.get("F5A_LABELS_IN", "0") == "1" else 2061.0
    ends = [("Carbon price", 170, f"Carbon price†, {fmt(info.loc['Carbon price', 'ordered_gw'])} GW", "above"),
            ("Extended ITC", 136, f"Extended ITC, {fmt(info.loc['Extended ITC', 'ordered_gw'])} GW", "below"),
            ("Reference ITC", 13, f"Reference ITC, {fmt(info.loc['Reference ITC', 'ordered_gw'])} GW", "above")]
    for pol, v, txt, side in ends:
        lines = [f"{v} {txt}"] + cost[pol]                     # top to bottom
        if side == "above":                                    # the block ends just above the path
            for k, t_ in enumerate(reversed(lines)):
                M.label(ax, xe, v + 2.5 + k * lh, t_, ha="right", va="bottom")
        else:                                                  # the block starts just below the path
            for k, t_ in enumerate(lines):
                M.label(ax, xe, v - 3.0 - k * lh, t_, ha="right", va="top")
    M.label(ax, xe, 6.6, "0 No support", ha="right", va="center")
    cv.head("a", *L["heads"]["a"], "Longer support reaches later buyers")

    # policy periods below the time axis
    rb = cv.ax("a_rib", L["a_rib"], sharex=ax)
    rlim = (-0.6, 2.6)
    h = BAR_MM / L["a_rib"][3] * (rlim[1] - rlim[0])
    ref_rate = itc[itc.policy == "Reference ITC"].set_index("order_year").itc_rate
    ext_rate = itc[itc.policy == "Extended ITC"].set_index("order_year").itc_rate
    for yr in YEARS:
        r = ref_rate.get(yr, 0.0)
        if r > 0:
            # the reference ITC in the neutral grey of Figs 1b and 4a/4c (same opacity by rate); the extended
            # credit keeps the support blue of the area it adds
            rb.add_patch(Rectangle((yr - 0.5, 2.0 - h / 2), 1, h, color=C.ctx.M, alpha=K.ITC_ALPHA[round(r, 3)], lw=0))
        if ext_rate.get(yr, 0.0) > 0:
            rb.add_patch(Rectangle((yr - 0.5, 1.0 - h / 2), 1, h, color=C.support.M, lw=0))
    assert int(ext_rate[ext_rate > 0].index.max()) == 2050 and int(ref_rate[ref_rate > 0].index.max()) == 2035
    rb.add_patch(Rectangle((2029.5, -h / 2), 31, h, color=C.carbon.F, lw=0))
    M.label(rb, 2036.0, 2.0, "30% to 2033, then 22.5% and 15%", va="center")
    M.label(rb, 2051.0, 1.0, "30% to 2050", va="center")
    M.label(rb, 2030.0, 0.0, "190 USD per metric ton, whole horizon", va="center")
    M.vguide(rb, 2050.5, color=INK2, lw=LW.guide)
    rb.set_ylim(*rlim)
    rb.set_yticks([2.0, 1.0, 0.0])
    rb.set_yticklabels(["Reference ITC", "Extended ITC", "Carbon price"])
    rb.tick_params(axis="y", length=0, pad=2.0)
    rb.spines["left"].set_visible(False)
    M.year_axis(rb, label=None)                                # c carries the year axis title

    # ---------------------------------------------------------------------------------------------- b
    pe = sd("Fig5b_policy_entry")
    pe = pe[pe.decision_perspective == "Coordinated deployment"].set_index(["background", "policy"])
    bx = cv.ax("b", L["b"])
    # one row per policy on a strict grid: name in the left column, the two backgrounds as two sub-rows
    pitch, sub, gsep = 2.2, 0.84, 0.55
    hdr = {p: k * pitch + (gsep if k >= 4 else 0.0) for k, p in enumerate(F5_B_ORDER)}
    base = {bg: pe.loc[(bg, "No support"), "entry_upper_usd_per_mwh"] for bg, _, _ in F5_BG}
    assert (fmt(base[F5_BG[0][0]]), fmt(base[F5_BG[1][0]])) == ("114.8", "34.0")
    ylo, yhi = hdr[F5_B_ORDER[-1]] + sub + 0.75, -0.5
    hb = BAR_MM / L["b"][3] * (ylo - yhi)                      # the bar thickness in data units
    for p in F5_B_ORDER:
        y0 = hdr[p]
        # the two reference values (no support in each background) and the buyers' price, as one ladder per policy
        for bg, fam, _ in F5_BG:
            bx.plot([base[bg]] * 2, [y0 - 0.42, y0 + sub + 0.42], color=getattr(fam, "S", fam.M), lw=LW.guide, ls=DASH.dot, zorder=1.5)
        bx.plot([0, 0], [y0 - 0.42, y0 + sub + 0.42], color=INK2, lw=LW.guide, zorder=1.5)
        for k, (bg, fam, mk) in enumerate(F5_BG):
            yy = y0 + sub * k
            v, b0 = pe.loc[(bg, p), "entry_upper_usd_per_mwh"], base[bg]
            bx.add_patch(Rectangle((v, yy - hb / 2), b0 - v, hb, facecolor=fam.F, lw=0, zorder=2))
            if v > 0:
                M.dot(bx, v, yy, getattr(fam, "S", fam.M), marker=mk, zorder=4)
                M.label(bx, v - 3.0, yy, fmt(v), ha="right", va="center")
                d = f"−{fmt(b0 - v)}"
            else:
                # first orders already at the buyers' baseline price: the search cannot go lower
                M.dot(bx, 0.9, yy, getattr(fam, "S", fam.M), marker="<", zorder=4, clip_on=False)
                d = f"≤−{fmt(b0)}"
            M.label(bx, b0 + 2.2, yy, d, ha="left", va="center", color=INK2)
    bx.set_yticks([hdr[p] + sub / 2 for p in F5_B_ORDER])
    bx.set_yticklabels(F5_B_ORDER)
    bx.tick_params(axis="y", length=0, pad=2.5)
    ysep = (hdr["Extended ITC"] + sub + 0.42 + hdr["ITC + loan guarantee"] - 0.42) / 2
    bmm = lambda v: L["b"][1] + (v - yhi) / (ylo - yhi) * L["b"][3]  # noqa: E731
    cv.line([L["b_names"], L["b"][0] + L["b"][2]], [bmm(ysep)] * 2, color=RULE, lw=LW.sep)
    M.label(bx, -1.5, -0.55, "Buyers'\nprice", ha="right", va="bottom", color=INK2, linespacing=1.05, clip_on=False)
    for bg, _, _ in F5_BG:
        M.label(bx, base[bg], -0.55, f"No support\n{fmt(base[bg])}", ha="center", va="bottom", linespacing=1.05,
                clip_on=False)
    bx.set_ylim(ylo, yhi)
    bx.set_xlim(-6, 138)
    bx.set_xticks([0, 50, 100])
    bx.spines["left"].set_visible(False)
    bx.set_xlabel("Additional revenue needed for first orders (USD per MWh)")
    # one line, centred on the block of names and plot
    xc = ((L["b_names"] + L["b"][0] + L["b"][2]) / 2 - L["b"][0]) / L["b"][2]
    bx.xaxis.set_label_coords(xc, -4.34 / L["b"][3])
    # keys at the top of the block
    kx, ky = L["b_key"]
    for k, (bg, fam, mk) in enumerate(F5_BG):
        yk = ky + 2.45 * k
        cv.fig.add_artist(Line2D([cv.fx(kx)], [cv.fy(yk)], ls="", marker=mk, ms=M.msize("M", mk), mfc=getattr(fam, "S", fam.M), mec=WHITE,
                                 mew=MK.edge, transform=cv.fig.transFigure))
        cv.text(kx + 1.8, yk, ["Mid-range first-plant cost, component learning",
                               "Low first-plant cost, 20% system learning"][k], ha="left", va="center")
    # the triangle (value at the search floor), a third key row in neutral grey: the shape is the meaning
    yk = ky + 2.45 * 2
    cv.fig.add_artist(Line2D([cv.fx(kx)], [cv.fy(yk)], ls="", marker="<", ms=M.msize("M", "<"), mfc=INK2, mec=WHITE,
                             mew=MK.edge, transform=cv.fig.transFigure))
    cv.text(kx + 1.8, yk, "At search floor (buyers' baseline price)", ha="left", va="center")
    cv.head("b", *L["heads"]["b"], "Drop in the entry threshold")

    # ---------------------------------------------------------------------------------------------- c
    mp = sd("Fig5c_minimum_support_paths")
    ft = sd("Fig5d_five_vs_ten_years")
    allp = list(dict.fromkeys(mp.path))
    orders = {p: mp[mp.path == p].set_index("order_year").plants.reindex(YEARS, fill_value=0) for p in allp}
    first = {p: mp[mp.path == p].iloc[0] for p in allp}
    p20, p15 = "Low first-plant cost, system 20%, to 2035", "Low first-plant cost, system 15%, to 2035"
    # the two low-cost paths with support to 2035 order exactly the same plants in every year: one lane
    assert (orders[p20] == orders[p15]).all()
    for col in ("sunset", "window_start", "window_end", "first_lapse"):
        assert first[p20][col] == first[p15][col] or (pd.isna(first[p20][col]) and pd.isna(first[p15][col])), col
    lanes = [[p20, p15], ["Low first-plant cost, system 20%, to 2040"], ["High first-plant cost, system 20%, to 2035"]]
    box = L["c"]
    cx = cv.ax("c", box)
    cx.set_ylim(box[3], 0)  # y in mm from the top of the lanes
    cell_h, cw, pad = 3.4, 0.88, 0.45                          # cell height (mm), cell width (years), box margin (mm)
    tab, col = L["c_tab"], L["c_col"]

    def rate(p):
        return p.split("system ")[1].split(",")[0]

    def ten_years(p):
        """Increase in the least net support for ten years of orders instead of five, as a range: both supports lie in
        search intervals (ten-year low over five-year high to ten-year high over five-year low)."""
        g = ft[ft.background == p.rsplit(", to", 1)[0]].set_index("years")
        return (g.loc[10, "lo"] / g.loc[5, "hi"] - 1) * 100, (g.loc[10, "hi"] / g.loc[5, "lo"] - 1) * 100

    for i, group in enumerate(lanes):
        p = group[0]
        r, o = first[p], orders[p]
        sunset = int(r.sunset)
        y_t = i * L["c_lane"] + 1.15                           # title line: support bar, then the lane's title
        y_c = y_t + 1.1 + 0.6 + pad + cell_h / 2               # cells
        y_r = y_c + cell_h / 2 + pad + 0.35 + 1.1              # the run's label
        cx.add_patch(Rectangle((2029.5, y_t - BAR_MM / 2), sunset - 2029, BAR_MM, color=C.support.M, lw=0))
        tier = "Low" if p.startswith("Low") else "High"
        rates = " or ".join(rate(q) for q in group) + (" (same orders)" if len(group) > 1 else "")
        M.label(cx, sunset + 0.9, y_t, f"Support to {sunset}, {tier.lower()} first-plant cost, system {rates}",
                va="center")
        for yr in YEARS:
            v = int(o[yr])
            fc = F5_COUNT[min(v, 2)]
            cx.add_patch(Rectangle((yr - cw / 2, y_c - cell_h / 2), cw, cell_h, facecolor=fc, lw=0))
            if v > 0:
                M.label(cx, yr, y_c + 0.1, str(v), ha="center", va="center", fs=FS.t3,
                        color=M.text_on(mpl.colors.to_rgb(fc)))
        # one box: the run of years with at least two orders that opens with the first five-year window after support
        ws, we = int(r.window_start), int(r.window_end)
        assert ws > sunset and we == ws + 4
        re_, cens = _f5_run(o, ws)
        cx.add_patch(Rectangle((ws - 0.5, y_c - cell_h / 2 - pad), re_ - ws + 1, cell_h + 2 * pad, facecolor="none",
                               edgecolor=INK, lw=LW.secondary, zorder=4))
        n = re_ - ws + 1
        if cens:
            assert pd.isna(r.first_lapse)
            run = f"{n} years, model ends in {re_}"
        else:
            lapse = int(r.first_lapse)
            assert lapse == re_ + 1
            k = int(o[lapse])
            run = f"{n} years, then {'no plant' if k == 0 else f'{k} plant'} in {lapse}"
        M.label(cx, re_ + 0.5, y_r, run, ha="right", va="center")
        # table: each lane's rows centred on its block (title line to run label); the merged lane has one row per rate,
        # centred as a pair; the ten-year increase was computed only for the merged lane ("–" elsewhere)
        mm = lambda y: box[1] + y  # noqa: E731
        y_m = (y_t - 1.15 + y_r + 1.1) / 2
        for q_, y_ in zip(group, (y_m - 1.45, y_m + 1.45) if len(group) > 1 else (y_m,)):
            q = first[q_]
            cv.text(col["sys"], mm(y_), rate(q_), ha="right", va="center")
            cv.text(col["rev"], mm(y_), fmt(q.additional_revenue), ha="right", va="center")
            gap = q.relative_gap > 0.01                        # plan stopped at the time limit: support as a range
            s_ = (f"{fmt(q.net_support_low_bn, 2)}–{fmt(q.net_support_high_bn, 2)}" if gap
                  else fmt(q.net_support_high_bn, 2))
            cv.text(col["sup"], mm(y_), s_, ha="right", va="center")
            if gap:                                            # the dagger hangs right of the column
                cv.text(col["sup"] + 0.15, mm(y_), "†", ha="left", va="center")
            if len(group) > 1:
                assert sunset == 2035
                a_, b_ = ten_years(q_)
                cv.text(col["ten"], mm(y_), f"+{fmt(a_)}–{fmt(b_)}%", ha="right", va="center")
            else:
                cv.text(col["ten"], mm(y_), "–", ha="right", va="center")
        if i > 0:                                              # thin rule between lane groups, in the gap between lanes
            ys_ = mm(i * L["c_lane"] - 0.55)
            cv.line([tab, col["ten"]], [ys_, ys_], color=RULE, lw=LW.sep)
    # target note over the lanes; the table's two-line column headers on the right, under b's axis title
    h1, h2 = L["c_head_y"]
    cv.text(box[0], h1, "Least net support for five years of ≥2 orders a year after support ends",
            ha="left", va="center", color=INK2)
    for x_, (a_, b_) in ((col["sys"], ("System", "learning")), (col["rev"], ("Additional revenue", "(USD per MWh)")),
                         (col["sup"], ("Net support", "(billion USD)")), (col["ten"], ("Rise in net support", "for ten years, not five"))):
        cv.text(x_, h1, a_, ha="right", va="center", color=INK2)
        cv.text(x_, h2, b_, ha="right", va="center", color=INK2)
    cv.line([tab, col["ten"]], [L["c_rule_y"]] * 2, color=INK2, lw=LW.leader)
    cx.set_yticks([])
    cx.spines["left"].set_visible(False)
    M.year_axis(cx)
    # keys under the table, two lines: the order counts; the run box and the support period
    kx, ky, ky2 = L["c_key"]
    sw = 2.2                                                   # swatch height, mm
    for k_, (fc, s) in enumerate(zip(F5_COUNT, ("", "1", "2"))):
        cv.rect(kx + k_ * 3.0, ky - sw / 2, 2.6, sw, facecolor=fc, lw=0)
        if s:
            cv.text(kx + k_ * 3.0 + 1.3, ky + 0.05, s, ha="center", va="center", fontsize=FS.t3,
                    color=M.text_on(mpl.colors.to_rgb(fc)))
    cv.text(kx + 9.6, ky, "0, 1 and at least 2 plants ordered a year", ha="left", va="center")
    cv.rect(kx + 0.2, ky2 - sw / 2, 8.2, sw, facecolor="none", edgecolor=INK, lw=LW.secondary)
    cv.text(kx + 9.6, ky2, "Run of ≥2 orders a year after support", ha="left", va="center")
    cv.rect(col["ten"] - 20.8, ky2 - BAR_MM / 2, 5.0, BAR_MM, facecolor=C.support.M, lw=0)
    cv.text(col["ten"], ky2, "Support period", ha="right", va="center")             # flush with the table's right edge
    cv.head("c", *L["heads"]["c"], "Support can buy a later five-year window")
    return cv


K.save(fig5().fig, "fig5_policy", OUT_MAIN)
