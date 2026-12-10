# %% fig2
# Fig. 2 | Data-centre demand and usable reactor land: the national order book.
# a (hero) where candidate load and usable reactor land are: demand merged by map location (dark circles) over a
# three-class hexagon ground of plant positions, whose key is the share of all positions in each class;
# b how national load becomes candidate load and when it can first contract, as nested bars on one GW axis (the
# 4.0 GW exit stays visible and labelled);
# c by region, three aligned columns: candidate load, the clean-energy share of buyers (national guide), and plant-
# position capacity over load on a log axis that starts at parity (x1, capacity = load).
import geopandas as gpd
from matplotlib.collections import PatchCollection
from matplotlib.patches import ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap

# Compact layout, column-major: a (map and its keys) over b on the left, c on the right. The top of c's header is level
# with the map top and c's x axes share b's baseline; b's right edge is the map's right edge.
LAYOUT = dict(
    height=113.5,
    a=(6, 2.0, 114, 71.4),                      # map: x-range 4.67e6 m over 114 mm keeps the equal-area aspect;
                                                # 6 mm on the left and 3 mm below hold the graticule labels
    map_x=(-2.38e6, 2.29e6), map_y=(2.5e5, 3.183e6),
    a_key=(2, 77.5, 118, 8.5), key_x=(52.0, 94.0),  # keys of the map, in mm; key_x: left of the circle and diamond keys
    b=(25, 88.4, 95, 21.0), b_rows=(15.0, 4.6), b_h=5.6, b_xmax=190.0,
    c_names_right=138.0, c_top=12.4, c_h=97.0,  # c's axes end on b's baseline (88.4 + 21.0); two-line region names
    c_cols=dict(load=(139.0, 12.0), clean=(154.0, 10.5), ratio=(167.5, 12.2)),   # the ratio axis ends 0.3 mm from the edge
    heads=dict(a=(0, 0.4, "Demand sits on ample reactor land"), b=(0, 88.2, "From national load to procurement opportunities"),
               c=(126.5, 0.4, "Buyers and land headroom by region")),
)
# region names in c on two lines where long, so the name column stays narrow
C_NAME = {"Non-ISO West": "Non-ISO\nWest", "Non-ISO Southeast": "Non-ISO\nSoutheast"}
# overview -> zoom inset at three times the map scale, with the same load per circle area, for the densest cluster
# (Washington, DC area: 29 overlapping locations, 10.1 GW): (place, centre x_m, centre y_m, inset box in mm). It sits
# on open sea, where no hexagon, circle or diamond lies under it. A second inset for north-central Texas (15 locations)
# would need connectors across the whole Southwest, so it is left out.
ZOOM = 3.0
ZOOMS = [("Washington,\nDC area", 1.597e6, 1.8545e6, (107.1, 43.9, 17.0, 22.5))]
HEX_BREAKS = [1, 10, 40]                        # plant positions per hexagon (lower edges of the classes)
HEX_LABELS = ["1–9", "10–39", "≥40"]
LOAD_PER_PT2 = 22.0                             # MW of candidate load per pt^2 of marker size (matplotlib s, the
                                                # squared diameter; circle area stays proportional to load): 3.1 GW -> 4.2 mm
SIZE_KEY_MW = (100, 500, 2000)                  # median location 87 MW, 90th percentile 447 MW, largest 3,095 MW
MIN_DOT_PT = 2.0                                # smallest circle diameter: locations under 88 MW (half of them) share it
CALLOUT_XY = ((0.03, 0.193), (0.03, 0.077))     # Fig. 2a key numbers, see the map section
HEX_EDGE = LW.sep                               # white hairline between neighbouring hexagons (0 merges them)


def _area(mw):
    """Scatter size (pt^2, the squared diameter) for a location's load: area proportional to load, never below
    MIN_DOT_PT across."""
    return np.maximum(np.asarray(mw, float) / LOAD_PER_PT2, MIN_DOT_PT ** 2)  # size-encoded
# graticule: meridians every 10 degrees and two parallels, light grey under the land, clipped by a thin frame that
# carries the degree labels outside it (M.graticule, shared with Extended Data Fig. 2a)
GRATICULE = dict(lons=(-120, -110, -100, -90, -80, -70), lats=(30, 40))


def _hex_colours():
    cm = LinearSegmentedColormap.from_list("supply", [C.supply.L, C.supply.F, C.supply.M])
    return [cm(v) for v in (0.22, 0.48, 0.72)]


def fig2():
    L = LAYOUT
    cv = Canvas("fig2", L["height"])
    for k_, (x_, y_, t_) in L["heads"].items():
        cv.head(k_, x_, y_, t_)

    # ---------------------------------------------------------------------------------------------- a (hero) map
    states = gpd.read_file(SD / "Fig2a_states.geojson")
    hexes = sd("Fig2a_site_hexbin")
    loc = sd("Fig2a_demand_locations").sort_values("candidate_load_mw", ascending=False)
    use = sd("Fig2a_usable_sites")
    early = use[use.earliest_order_year < 2033]
    assert len(early) == N["early_sites"] and int(hexes.plant_positions.sum()) == N["n_slots"]
    cols = _hex_colours()
    cls = np.searchsorted(HEX_BREAKS, hexes.plant_positions.to_numpy(), side="right") - 1

    def layers(a_):
        states.plot(ax=a_, color=K.style.LAND, edgecolor=WHITE, linewidth=LW.sep, zorder=1)
        polys = [RegularPolygon((x, y), numVertices=6, radius=r)
                 for x, y, r in zip(hexes.x_m, hexes.y_m, hexes.hex_radius_m)]
        a_.add_collection(PatchCollection(polys, facecolors=[cols[c] for c in cls], edgecolors=WHITE, linewidths=HEX_EDGE,
                                          zorder=2))
        a_.scatter(loc.x_m, loc.y_m, s=_area(loc.candidate_load_mw), facecolor=C.demand.D, alpha=0.78,
                   edgecolor=WHITE, linewidths=K.MK.edge_s, zorder=3)
        M.dot(a_, early.x_m, early.y_m, C.supply.D, marker="D", zorder=4)
        a_.set_aspect("equal")

    ax = cv.ax("a", L["a"])
    layers(ax)
    ax.set_xlim(*L["map_x"])
    ax.set_ylim(*L["map_y"])
    cv.fig.canvas.draw()                         # fixes the equal-aspect map box before the insets are placed
    m_per_mm = (L["map_x"][1] - L["map_x"][0]) / (ax.get_position().width * cv.w)
    # overview -> zoom insets: a box on the map, the same layers at three times the scale, two thin connectors
    for place, xc, yc, (ix, iy, iw, ih) in ZOOMS:
        hw, hh = iw / 2 * m_per_mm / ZOOM, ih / 2 * m_per_mm / ZOOM
        zx = cv.ax(f"a_zoom_{place}", (ix, iy, iw, ih), zorder=5)
        layers(zx)
        zx.set_xlim(xc - hw, xc + hw)
        zx.set_ylim(yc - hh, yc + hh)
        zx.set_xticks([])
        zx.set_yticks([])
        for sp in zx.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(LW.leader)
            sp.set_color(INK2)
        zx.set_facecolor(WHITE)
        ax.add_patch(Rectangle((xc - hw, yc - hh), 2 * hw, 2 * hh, facecolor="none", edgecolor=INK2, lw=LW.leader,
                               zorder=5))
        M.label(zx, 0.04, 0.965, place, coords="axes", ha="left", va="top", linespacing=1.05,
                bbox=dict(boxstyle="square,pad=0.1", facecolor=WHITE, edgecolor="none"))
        # connectors from the two box corners that face the inset
        right = ix > 50                          # inset to the right of its box: connect the facing edges
        for fy in (0, 1):
            xa = xc + hw if right else xc - hw
            con = ConnectionPatch(xyA=(xa, yc - hh + 2 * hh * fy), coordsA=ax.transData,
                                  xyB=(0 if right else 1, fy), coordsB=zx.transAxes, color=INK2, lw=LW.leader,
                                  zorder=4.5)
            cv.fig.add_artist(con)
    # key numbers in the lower left of the map (no land is drawn there), two lines each: the number and one line of
    # text. The graticule is drawn after them and leaves out their text boxes, as Extended Data Fig. 2a does for its key,
    # so no line crosses the words (CALLOUT_XY: left edge, top of each small text, axes fraction)
    boxes = []
    for xy_, big_, small_ in ((CALLOUT_XY[0], f"{fmt(N['candidate_gw'])} GW", f"candidate load at {len(loc)} locations"),
                              (CALLOUT_XY[1], fmt(N["n_slots"], 0),
                               f"plant positions at {fmt(N['n_usable'], 0)} usable sites")):
        boxes += M.callout(ax, xy_, big_, small_, coords="axes", linespacing=1.1)
    cv.fig.canvas.draw()
    pad = 0.6 / 25.4 * cv.fig.dpi                              # 0.6 mm clear of the words on every side
    inv = ax.transData.inverted()
    avoid = []
    for t_ in boxes:
        bb = t_.get_window_extent()
        (x0_, y0_), (x1_, y1_) = inv.transform([(bb.x0 - pad, bb.y0 - pad), (bb.x1 + pad, bb.y1 + pad)])
        avoid.append((x0_, y0_, x1_, y1_))
    M.graticule(ax, L["map_x"], L["map_y"], avoid=avoid, **GRATICULE)

    # keys under the map: hexagon classes as the share of all plant positions, circle sizes, brownfield marker
    kx = cv.ax("a_key", L["a_key"])
    kw, kh = L["a_key"][2], L["a_key"][3]
    kx.set_xlim(0, kw)
    kx.set_ylim(0, kh)
    kx.axis("off")
    pos_share = np.bincount(cls, weights=hexes.plant_positions, minlength=len(HEX_BREAKS)) / hexes.plant_positions.sum()
    M.label(kx, 0, kh - 0.9, "Plant positions per hexagon (share of all positions)", va="center")
    x_, bw_ = 0.3, 40.0
    for c, lab, s_ in zip(cols, HEX_LABELS, pos_share):
        kx.add_patch(Rectangle((x_, 3.0), bw_ * s_, 2.6, facecolor=c, edgecolor=WHITE, lw=LW.sep))
        M.label(kx, x_ + bw_ * s_ / 2, 2.4, lab, ha="center", va="top")
        M.label(kx, x_ + bw_ * s_ / 2, 4.3, f"{fmt(s_ * 100, 0)}%", ha="center", va="center", color=M.text_on(c))
        x_ += bw_ * s_
    x0 = L["key_x"][0]
    M.label(kx, x0, kh - 0.9, "Candidate load per location", va="center")
    xx = x0
    for mw in SIZE_KEY_MW:
        r_mm = np.sqrt(mw / LOAD_PER_PT2 / np.pi) * 25.4 / 72      # spacing of the key entries (not the drawn radius)
        kx.scatter([xx + r_mm + 0.3], [3.6], s=_area(mw), facecolor=C.demand.D, alpha=0.78, edgecolor=WHITE,
                   linewidths=K.MK.edge_s)
        M.label(kx, xx + 2 * r_mm + 1.1, 3.6, f"{mw:,} MW", va="center")
        xx += 2 * r_mm + 1.1 + 0.95 * len(f"{mw:,} MW") + 2.2
    x1 = L["key_x"][1]
    M.dot(kx, x1 + 1.0, 5.2, C.supply.D, marker="D")
    M.label(kx, x1 + 2.6, 5.2, "Brownfield site open", va="center")
    M.label(kx, x1 + 2.6, 2.8, f"to orders before 2033 ({N['early_sites']})", va="center")

    # ---------------------------------------------------------------------------------------------- b nested bars
    flow = sd("Fig2c_demand_flow").set_index("stage").gw
    tot, cand = flow["National expected load, 2050"], flow["Candidate load"]
    fp, rn = flow["Reachable in first-purchase window"], flow["Reachable only at renewal"]
    exits = [("Outside study scope", -flow["Outside study scope"]), ("Unannounced", -flow["Unannounced load"]),
             ("Operating", -flow["Operating load"])]
    assert abs(cand + sum(g for _, g in exits) - tot) < 0.01 and abs(fp + rn - cand) < 0.01
    bx = cv.ax("b", L["b"])
    bx.set_xlim(0, L["b_xmax"])
    bx.set_ylim(0, L["b"][3])
    for s_ in ("left", "top", "right"):
        bx.spines[s_].set_visible(False)
    bx.tick_params(axis="y", left=False, labelleft=False)
    bx.set_xticks([0, 50, 100, 150])
    bx.set_xlabel("GW", labelpad=1.0)
    bx.xaxis.set_label_coords(1.0, -0.062)       # on the tick-label row, ending at the axis end
    bx.xaxis.label.set_ha("right")
    y1, y2 = L["b_rows"]
    h = L["b_h"]

    def seg(x, w, y, colour, text, edge=WHITE):
        bx.add_patch(Rectangle((x, y - h / 2), w, h, facecolor=colour, edgecolor=edge, lw=LW.sep))
        if text:
            M.label(bx, x + w / 2, y, text, ha="center", va="center", linespacing=1.05)

    pct = lambda v, of: f"{fmt(v)} ({fmt(v / of * 100, 0)}%)"  # noqa: E731
    seg(0, cand, y1, C.demand.F, f"Candidate load\n{pct(cand, tot)}")
    x = cand
    for name, gw in exits:
        small = gw < 10
        seg(x, gw, y1, C.demand.L, None if small else f"{name}\n{pct(gw, tot)}")
        if small:                                # the 4.0 GW exit: drawn to scale and labelled above with a leader
            bx.plot([x + gw / 2] * 2, [y1 + h / 2, y1 + h / 2 + 1.5], color=INK2, lw=LW.leader)
            M.label(bx, x + gw / 2 - 0.6, y1 + h / 2 + 2.4, f"{name} {pct(gw, tot)}", ha="left", va="center")
        x += gw
    seg(0, fp, y2, C.time.F, f"First purchase\n{pct(fp, cand)}")
    seg(fp, rn, y2, getattr(C, "renewal", C.demand).F, f"Renewal only\n{pct(rn, cand)}")
    for xx_ in (0, cand):                        # the candidate segment, carried down to the row that splits it
        bx.plot([xx_, xx_], [y1 - h / 2, y2 + h / 2], color=INK2, lw=LW.leader, ls=DASH.guide)
    bx.plot([100, 100], [0, y1 - h / 2 - 0.4], color=INK2, lw=LW.guide, ls=DASH.guide)
    M.label(bx, 101.5, y2, "100 GW, the scale used\nto compare learning", ha="left", va="center", linespacing=1.05)
    bt = L["b"][1]
    cv.text(L["b"][0] - 1.5, bt + L["b"][3] - y1, f"National expected\nload, 2050:\n{fmt(tot)} GW", ha="right",
            va="center", linespacing=1.05)
    cv.text(L["b"][0] - 1.5, bt + L["b"][3] - y2, "Candidate load\nby first chance\nto contract", ha="right",
            va="center", linespacing=1.05)

    # ---------------------------------------------------------------------------------------------- c regions
    reg = sd("Fig2b_regions").set_index("region").loc[REGION_ORDER]
    seg_ = sd("ED1_segments")
    mix = (seg_.groupby(["region", "buyer"]).candidate_load_mw.sum() / 1000).unstack(fill_value=0.0).loc[REGION_ORDER]
    assert np.allclose(mix.sum(axis=1).to_numpy(), reg.candidate_load_gw.to_numpy(), atol=0.05), "buyer split vs regions"
    clean = mix["Clean-energy buyer"] / mix.sum(axis=1) * 100
    nat_clean = mix["Clean-energy buyer"].sum() / mix.to_numpy().sum() * 100
    n = len(reg)
    y = np.arange(n)
    top, hgt = L["c_top"], L["c_h"]
    axs = {}
    for k_, (x_, w_) in L["c_cols"].items():
        a_ = cv.ax(f"c_{k_}", (x_, top, w_, hgt))
        a_.set_ylim(n - 0.5, -0.5)
        a_.spines["left"].set_visible(False)
        a_.tick_params(axis="y", left=False, labelleft=False)
        axs[k_] = a_
    for yi, name in zip(y, reg.index):
        cv.text(L["c_names_right"], top + (yi + 0.5) * hgt / n, C_NAME.get(name, name), ha="right", va="center",
                linespacing=1.05)
    lx = axs["load"]
    lx.barh(y, reg.candidate_load_gw, height=0.46, color=C.demand.F, lw=0, zorder=2)
    for yi, v in zip(y, reg.candidate_load_gw):
        M.label(lx, v + 0.8, yi, fmt(v))
    lx.set_xlim(0, 36)
    lx.set_xticks([0, 30])
    cx_ = axs["clean"]
    cx_.axvline(nat_clean, color=C.ctx.M, lw=LW.guide, ls=DASH.guide, zorder=1)
    cx_.hlines(y, 0, clean, color=C.demand.F, lw=LW.secondary, zorder=2)
    M.dot(cx_, clean, y, C.demand.D, clip_on=False)
    for yi, v in zip(y, clean):
        M.label(cx_, v + 9, yi, f"{fmt(v, 0)}", ha="left", va="center",   # halo breaks the national line
                bbox=dict(boxstyle="square,pad=0.08", facecolor=WHITE, edgecolor="none"))
    cx_.set_xlim(-4, 100)
    cx_.set_xticks([0, 50, 100])
    cx_.set_xticklabels(["0", "50", ""])
    M.label(cx_, nat_clean, -0.55, f"US {fmt(nat_clean, 0)}", ha="center", va="bottom", clip_on=False,
            bbox=dict(boxstyle="square,pad=0.05", facecolor=WHITE, edgecolor="none"))
    rx = axs["ratio"]
    rx.set_xscale("log")
    rx.set_xlim(0.8, 1000)
    rx.axvline(1, color=C.supply.D, lw=LW.secondary, zorder=1)
    rx.hlines(y, 1, reg.position_capacity_to_load, color=C.supply.F, lw=LW.secondary, zorder=1.5)
    M.dot(rx, reg.position_capacity_to_load, y, C.supply.M)
    for yi, v in zip(y, reg.position_capacity_to_load):
        M.label(rx, v / 1.45, yi - 0.08, f"×{fmt(v, 0)}", ha="right", va="bottom")
    rx.set_xticks([1, 10, 100, 1000])
    rx.set_xticklabels(["×1", "", "×100", ""])
    rx.minorticks_off()
    M.label(rx, 1.15, n - 0.5 - 0.06, "capacity\n= load", ha="left", va="bottom", linespacing=1.0)
    hy = top - 3.3
    heads_c = dict(load="Candidate\nload (GW)", clean="Clean energy\nbuyers (%)", ratio="Position\ncapacity ÷\nload (log)")
    for k_, (x_, _) in L["c_cols"].items():
        cv.text(x_, hy, heads_c[k_], ha="left", va="bottom", linespacing=1.05)
    return cv


K.save(fig2().fig, "fig2_order_book", OUT_MAIN)
