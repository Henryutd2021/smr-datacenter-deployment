# %% ed2
# Extended Data Fig. 2 | National siting screen. The strict screen keeps a subset of the points the reference screen
# keeps, so one map shows both as nested classes (a); b, plant positions open to orders over time, cumulative on a log
# axis, against the 13 plants that factories can supply for orders placed in 2030-2034.
import geopandas as gpd

# Compact layout: the framed map (graticule and degree labels as in Fig. 2a) under its letter, b beside it with
# its x-axis title ending at the map's bottom.
LAYOUT_ED2 = dict(
    height=64.5,
    a=(6, 2.0, 93.7, 58.85),                    # equal-area map; 4.67e6 m over 93.7 mm; 6 mm on the left and 3 mm
    map_x=(-2.38e6, 2.29e6), map_y=(2.5e5, 3.183e6),  # below hold the graticule labels, as in Fig. 2a
    a_key=(6.3, 46.4, 31, 14.1),                # inside the frame's lower-left corner, no ground
    b=(115.5, 2.0, 64.0, 55),                   # b's letter and y-axis title clear the map frame by 3 mm;
                                                # the right end of b sits 0.5 mm inside the canvas
    heads=dict(a=(0, 0.4, "The strict screen keeps a subset of the reference screen"),
               b=(102.5, 0.4, "Early positions far exceed early factory output")),
)


def ed2():
    L = LAYOUT_ED2
    cv = Canvas("ed2", L["height"])
    for k_, (x_, y_, t_) in L["heads"].items():
        cv.head(k_, x_, y_, t_)
    states = gpd.read_file(SD / "Fig2a_states.geojson")
    pts = sd("ED2_candidate_points_screens")
    use = sd("Fig2a_usable_sites")
    assert not (pts.strict_screen & ~pts.reference_screen).any(), "strict screen must be nested in the reference screen"
    assert len(pts) == N["n_candidate"] and int(pts.strict_screen.sum()) == N["strict_screen_points"]

    # ---------------------------------------------------------------------------------------------- a, nested map
    ax = cv.ax("a", L["a"])
    states.plot(ax=ax, color=K.style.LAND, edgecolor=WHITE, linewidth=LW.sep, zorder=1)
    excl = pts[~pts.reference_screen]
    refo = pts[pts.reference_screen & ~pts.strict_screen]
    strict = pts[pts.strict_screen]
    # point cloud: diameters 1.0, 1.2 and 1.5 pt (s = d squared), legible in print without merging into a blob
    ax.scatter(excl.x_m, excl.y_m, s=1.0, color=C.ctx.F, lw=0, rasterized=True, zorder=2)  # point-cloud
    ax.scatter(refo.x_m, refo.y_m, s=1.44, color=C.supply.F, lw=0, rasterized=True, zorder=3)  # point-cloud
    ax.scatter(strict.x_m, strict.y_m, s=2.25, color=C.supply.D, lw=0, rasterized=True, zorder=4)  # point-cloud
    ax.set_xlim(*L["map_x"])
    ax.set_ylim(*L["map_y"])
    ax.set_aspect("equal")
    # the graticule and framed degree labels of Fig. 2a; its lines leave out the key's text box, which has no ground
    (mx, my, mw, mh), (qx, qy, qw, qh) = L["a"], L["a_key"]
    to_x = lambda v: L["map_x"][0] + (v - mx) / mw * (L["map_x"][1] - L["map_x"][0])  # noqa: E731
    to_y = lambda v: L["map_y"][1] - (v - my) / mh * (L["map_y"][1] - L["map_y"][0])  # noqa: E731
    M.graticule(ax, L["map_x"], L["map_y"], avoid=[(to_x(qx), to_y(qy + qh), to_x(qx + qw), to_y(qy))])
    kx = cv.ax("a_key", L["a_key"])
    kw, kh = L["a_key"][2], L["a_key"][3]
    kx.set_xlim(0, kw)
    kx.set_ylim(kh, 0)
    kx.axis("off")
    rows = ((C.supply.D, f"Both screens, {fmt(len(strict), 0)}"),
            (C.supply.F, f"Reference screen only, {fmt(len(refo), 0)}"),
            (C.ctx.F, f"Excluded, {fmt(len(excl), 0)}"))
    for i, (col, txt) in enumerate(rows):
        M.dot(kx, 1.0, 2 + i * 3.4, col, size="S")
        M.label(kx, 2.6, 2 + i * 3.4, txt)
    M.label(kx, 0.2, 12.6, f"of {fmt(len(pts), 0)} candidate points", color=INK2)

    # ---------------------------------------------------------------------------------------------- b, positions open
    g = use.groupby("earliest_order_year").plant_positions.sum().reindex(range(2030, 2041), fill_value=0)
    cum = g.cumsum()
    early = use[use.earliest_order_year < 2033]
    assert int(cum.loc[2032]) == N["early_positions"] and int(cum.iloc[-1]) == N["n_slots"]
    fac = sd("Fig4a_procurement_and_factory").set_index("year").factory_plants
    fac_early = int(fac.loc[2030:2034].sum())
    bx = cv.ax("b", L["b"])
    yrs = cum.index.to_numpy()
    bx.fill_between([2029.5, 2032.5], 8, [cum.loc[2032]] * 2, color=C.supply.L, lw=0, zorder=0)
    bx.step(np.r_[2029.5, yrs + 0.5], np.r_[cum.iloc[0], cum.to_numpy()], where="pre", color=C.supply.M, lw=LW.primary,
            zorder=3)
    for yv in g.index[g > 0]:
        M.dot(bx, yv, cum[yv], C.supply.D if yv < 2033 else C.supply.M, size="S")
    M.label(bx, 2032.9, cum.loc[2032], f"← {fmt(cum.loc[2032], 0)} positions at {len(early)} brownfield\n"
                                       f"    sites, 2030–2032", ha="left", va="center", linespacing=1.05)
    M.label(bx, 2033.3, cum.loc[2033] * 0.62, f"{fmt(cum.loc[2033], 0)} by 2033", ha="left", va="top")
    M.label(bx, 2040.4, cum.iloc[-1] * 1.18, fmt(cum.iloc[-1], 0), ha="right", va="bottom")
    M.label(bx, 2040.4, 1000, "Strict screen: none before 2033", ha="right", va="center")
    bx.axhline(fac_early, color=INK2, lw=LW.guide, ls=DASH.guide)
    M.label(bx, 2040.4, fac_early * 1.12, f"{fac_early} plants: factory output for orders in 2030–2034", ha="right",
            va="bottom")
    bx.set_yscale("log")
    bx.set_ylim(8, 1e5)
    bx.set_yticks([10, 100, 1000, 10000, 100000])
    bx.set_yticklabels(["10", "100", "1,000", "10,000", "100,000"])
    bx.minorticks_off()
    bx.set_xlim(2029.5, 2040.5)
    bx.set_xticks([2030, 2033, 2036, 2039])
    bx.set_xlabel("Earliest order year")
    bx.set_ylabel("Cumulative plant positions")
    return cv


K.save(ed2().fig, "ed2_siting", OUT_ED)
