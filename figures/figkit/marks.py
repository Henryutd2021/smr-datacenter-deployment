"""Reusable marks: axes conventions, guides, the recurring anchors and the annotation grammar.

Annotation grammar: text is ink (or a family's D tier when a label must carry its series colour); a key number is
7 pt bold with a 6 pt note under it (in compact figures it is 6 pt regular, like all their text); leaders are 0.4 pt
grey; no sentences inside figures.
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .style import ANCHOR, ARROW, C, DASH, FS, GRID, INK, INK2, LW, MK, RULE, STYLE, WHITE, fmt


# axes conventions ------------------------------------------------------------------------------------------
def spines(ax, left=True, bottom=True):
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.tick_params(left=False, labelleft=False)
    if not bottom:
        ax.tick_params(bottom=False, labelbottom=False)


def ygrid(ax):
    """No background grid (Nature figure guide); kept as a no-op so figure code reads the same. Use reference lines."""
    ax.yaxis.grid(False)


def xgrid(ax):
    """No background grid (Nature figure guide); see ygrid."""
    ax.xaxis.grid(False)


def log_capacity_axis(ax, which="x", lim=(0.4, 300), label="Cumulative ordered capacity (GW)"):
    """The paper's one cumulative-capacity axis: log scale, ticks 1, 10, 100."""
    set_scale = ax.set_xscale if which == "x" else ax.set_yscale
    set_scale("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(*lim)
    ticks = [t for t in (1, 10, 100) if lim[0] <= t <= lim[1]]
    (ax.set_xticks if which == "x" else ax.set_yticks)(ticks)
    (ax.set_xticklabels if which == "x" else ax.set_yticklabels)([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    if label:
        (ax.set_xlabel if which == "x" else ax.set_ylabel)(label)


def year_axis(ax, lo=2030, hi=2060, step=5, label="Order year", pad=0.5):
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xticks(range(lo, hi + 1, step))
    if label:
        ax.set_xlabel(label)


# guides and anchors ----------------------------------------------------------------------------------------
def vguide(ax, x, color=None, ls=None, lw=None, zorder=1.5, **kw):
    return ax.axvline(x, color=color or C.ctx.M, ls=ls or DASH.guide, lw=lw or LW.guide, zorder=zorder, **kw)


def hguide(ax, y, color=None, ls=None, lw=None, zorder=1.5, **kw):
    return ax.axhline(y, color=color or C.ctx.M, ls=ls or DASH.guide, lw=lw or LW.guide, zorder=zorder, **kw)


def candidate_load(ax, label=True, y=0.98, ha="right", dx=0.93, text="Candidate load"):
    """Vertical guide at the candidate load (92.8 GW) on a cumulative-capacity axis."""
    vguide(ax, ANCHOR.candidate_load_gw)
    if label:
        ax.text(ANCHOR.candidate_load_gw * (dx if ha == "right" else 1 / dx), y, f"{text}\n{fmt(ANCHOR.candidate_load_gw)} GW",
                transform=ax.get_xaxis_transform(), ha=ha, va="top", color=INK2, fontsize=FS.t2, linespacing=1.1)


def buyers_band(ax, p50, p90, label=None, x=None, orient="h", **kw):
    """The buyers' baseline price band (load-weighted median to 90th percentile)."""
    if orient == "h":
        ax.axhspan(p50, p90, color=C.demand.F, lw=0, zorder=0.5, **kw)
    else:
        ax.axvspan(p50, p90, color=C.demand.F, lw=0, zorder=0.5, **kw)
    if label:
        ax.text(x, (p50 + p90) / 2, label, ha="left", va="center", color=INK, fontsize=FS.t2, zorder=3)


def support_band(ax, start, end, y0, h, alpha_by_rate=None, color=None, **kw):
    """Support years drawn as a band in data coordinates (x = years)."""
    col = color or C.support.M
    if alpha_by_rate is None:
        ax.add_patch(Rectangle((start - 0.5, y0), end - start + 1, h, color=col, lw=0, **kw))
        return
    for yr, a in alpha_by_rate.items():
        ax.add_patch(Rectangle((yr - 0.5, y0), 1, h, color=col, alpha=a, lw=0, **kw))


# annotation grammar ----------------------------------------------------------------------------------------
def callout(ax, xy_text, big, small=None, xy=None, ha="left", va="bottom", color=INK, coords="data", leader_kw=None,
            linespacing=1.15, zorder=6):
    """Key number in 7 pt bold with an optional 6 pt note (6 pt regular in compact figures); optional leader to xy."""
    tr = ax.transData if coords == "data" else ax.transAxes
    weight = "bold" if STYLE.bold_numbers else "normal"
    if small:
        t = ax.text(*xy_text, small, ha=ha, va="top" if va == "bottom" else va, fontsize=FS.t2, color=color,
                    transform=tr, zorder=zorder, linespacing=linespacing)
        tb = ax.annotate(big, xy=(0, 1), xycoords=t, xytext=(0, 0.6), textcoords="offset points",
                         ha=ha if ha != "center" else "center", va="bottom", fontsize=FS.t1, fontweight=weight,
                         color=color, zorder=zorder)
        if ha == "center":
            tb.set_position((0, 0.6))
            tb.xy = (0.5, 1)
        elif ha == "right":
            tb.xy = (1, 1)
    else:
        t = ax.text(*xy_text, big, ha=ha, va=va, fontsize=FS.t1, fontweight=weight, color=color, transform=tr,
                    zorder=zorder)
        tb = t
    if xy is not None:
        kw = dict(color=INK2, lw=LW.leader)
        kw.update(leader_kw or {})
        ax.annotate("", xy=xy, xycoords=tr, xytext=xy_text, textcoords=tr,
                    arrowprops=dict(arrowstyle="-", shrinkA=1.5, shrinkB=1.0, **kw), zorder=zorder - 0.5)
    return t, tb


def label(ax, x, y, s, color=INK, ha="left", va="center", fs=None, coords="data", **kw):
    tr = ax.transData if coords == "data" else ax.transAxes
    kw.setdefault("zorder", 6)
    return ax.text(x, y, s, ha=ha, va=va, color=color, fontsize=fs or FS.t2, transform=tr, **kw)


def leader(ax, xy_from, xy_to, coords="data", color=INK2, lw=None):
    tr = ax.transData if coords == "data" else ax.transAxes
    ax.annotate("", xy=xy_to, xycoords=tr, xytext=xy_from, textcoords=tr,
                arrowprops=dict(arrowstyle="-", color=color, lw=lw or LW.leader, shrinkA=0, shrinkB=0))


def key_line(ax, x, y, s, color, ls="-", lw=None, length=0.05, gap=0.012, coords="axes", fs=None, marker=None):
    """Legend entry drawn in place: a short line (or marker) and an ink label, in axes or data coordinates."""
    tr = ax.transAxes if coords == "axes" else ax.transData
    if marker:
        dot(ax, [x + length / 2], [y], color, marker=marker, transform=tr, clip_on=False, zorder=6)
    else:
        ax.add_line(Line2D([x, x + length], [y, y], color=color, ls=ls, lw=lw or LW.primary, transform=tr,
                           clip_on=False, zorder=6))
    return ax.text(x + length + gap, y, s, ha="left", va="center", fontsize=fs or FS.t2, color=INK, transform=tr,
                   zorder=6)


def key_patch(ax, x, y, s, color, w=0.035, h=0.05, gap=0.012, coords="axes", fs=None, hatch=None, edge=None):
    tr = ax.transAxes if coords == "axes" else ax.transData
    ax.add_patch(Rectangle((x, y - h / 2), w, h, facecolor=color, edgecolor=edge or "none", lw=0.4 if edge else 0,
                           hatch=hatch, transform=tr, clip_on=False, zorder=6))
    return ax.text(x + w + gap, y, s, ha="left", va="center", fontsize=fs or FS.t2, color=INK, transform=tr, zorder=6)


def bracket(ax, x0, x1, y, h, text=None, coords="data", color=INK2, va="bottom", fs=None, lw=None, text_dy=0.0):
    """Horizontal bracket from x0 to x1 at height y with ticks of length h (negative h opens downwards)."""
    tr = ax.transData if coords == "data" else ax.transAxes
    ax.add_line(Line2D([x0, x0, x1, x1], [y - h, y, y, y - h], color=color, lw=lw or LW.leader, transform=tr,
                       clip_on=False, zorder=6))
    if text:
        ax.text((x0 + x1) / 2, y + text_dy, text, ha="center", va=va, fontsize=fs or FS.t2, color=INK, transform=tr,
                zorder=6)


MS_ = MK.M


def msize(size="M", marker="o") -> float:
    """Marker size in pt for a role (S context, M standard, L emphasis) and shape, scaled to the circle's area."""
    return getattr(MK, size) * MK.scale.get(marker, 1.0)


def dot(ax, x, y, color, size="M", marker="o", filled=True, mec=WHITE, zorder=5, ms=None, **kw):
    """Data marker by role (tokens "marker"): size "S", "M" or "L"; filled markers have a white edge, open ones
    (filled=False) a white fill and a coloured edge of the secondary stroke; crosses use the secondary stroke.
    `ms` is accepted only for size-encoded data (map dots); every other marker takes its size from the role."""
    ms = ms or msize(size, marker)
    kw.pop("mew", None)                                   # edges follow the role, never a per-call width
    if marker in ("x", "X", "+"):
        return ax.plot(np.atleast_1d(x), np.atleast_1d(y), ls="", marker=marker, ms=ms, mec=color, mew=LW.secondary,
                       zorder=zorder, **kw)
    if filled:
        mew = MK.edge_s if size == "S" else MK.edge
        return ax.plot(np.atleast_1d(x), np.atleast_1d(y), ls="", marker=marker, ms=ms, mfc=color, mec=mec, mew=mew,
                       zorder=zorder, **kw)
    return ax.plot(np.atleast_1d(x), np.atleast_1d(y), ls="", marker=marker, ms=ms, mfc=WHITE, mec=color,
                   mew=MK.open_edge, zorder=zorder, **kw)


def arrow(ax, xy0, xy1, kind="note", color=INK2, lw=None, coords="data", shrink=(0, 0), zorder=5, **kw):
    """Arrow from xy0 to xy1 with the head of its kind (tokens "arrow"): "data" (1 pt, a change), "note" (annotation,
    0.5-0.75 pt) or "dim" (two-headed dimension arrow, 0.5 pt)."""
    from matplotlib.patches import FancyArrowPatch
    lw = lw or {"data": LW.primary, "note": LW.secondary, "dim": LW.guide}[kind]
    tr = ax.transData if coords == "data" else ax.transAxes
    p = FancyArrowPatch(xy0, xy1, arrowstyle=getattr(ARROW, kind), color=color, lw=lw, shrinkA=shrink[0],
                        shrinkB=shrink[1], transform=tr, zorder=zorder, **kw)
    ax.add_patch(p)
    return p


def white_halo(t, w=2.0):
    import matplotlib.patheffects as pe
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=WHITE)])
    return t


# heat maps ---------------------------------------------------------------------------------------------------
def seq_cmap(family: str = "comp", start_white: bool = True):
    """Sequential ramp of one colour family (white or L tier to D tier); one ramp per meaning."""
    from matplotlib.colors import LinearSegmentedColormap
    f = getattr(C, family)
    return LinearSegmentedColormap.from_list(f"seq_{family}", ([WHITE] if start_white else []) + [f.L, f.F, f.M, f.D])


def text_on(rgb) -> str:
    """Ink or white for a label on a filled cell, whichever has the higher contrast (both stay >= 4.5:1 on these ramps)."""
    def lum(c):
        c = np.asarray(c[:3], dtype=float)
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    l_bg = lum(rgb)
    l_ink = lum([int(INK[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return WHITE if 1.05 / (l_bg + 0.05) > (l_bg + 0.05) / (l_ink + 0.05) else INK


def dual_key(cv, box, norm, label, families=(("comp", "Component"), ("sys", "System")), ticks=(0, 50, 100, 150)):
    """Two adjacent colour bars sharing one scale (component and system learning ramps)."""
    import matplotlib as mpl
    x, y, w, h = box
    bw = w / len(families) - 0.4
    axes = []
    for i, (fam, name) in enumerate(families):
        k = cv.ax(f"key_{fam}", (x + i * (bw + 0.8), y, bw, h))
        mpl.colorbar.ColorbarBase(k, cmap=seq_cmap(fam), norm=norm, ticks=list(ticks))
        for s_ in k.spines.values():
            s_.set_visible(False)
        k.tick_params(length=0, labelright=False, labelleft=False)
        cv.text(x + i * (bw + 0.8) + bw / 2, y - 1.0, name, ha="center", va="bottom", rotation=90, fontsize=FS.t2)
        axes.append(k)
    k = axes[-1]
    k.tick_params(right=True, labelright=True, length=LW.tick_len, width=LW.tick)
    k.set_ylabel(label, linespacing=1.15)
    k.yaxis.set_label_position("right")
    return axes


def note_box(ax, xy, s, xy_to=None, coords="data", ha="left", va="center", fs=None, bold_first=False, zorder=7):
    """Boxed key-number note (white, square corners, 0.4 pt ink-grey edge) with an optional straight leader;
    use for at most one or two numbers per figure that carry the argument."""
    tr = ax.transData if coords == "data" else ax.transAxes
    t = ax.text(*xy, s, transform=tr, ha=ha, va=va, fontsize=fs or FS.t2, color=INK, zorder=zorder, linespacing=1.15,
                bbox=dict(boxstyle="square,pad=0.35", facecolor=WHITE, edgecolor=INK2, linewidth=LW.leader))
    if xy_to is not None:
        ax.annotate("", xy=xy_to, xycoords=tr, xytext=xy, textcoords=tr, zorder=zorder - 1,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=LW.leader, shrinkA=0, shrinkB=1.0))
    return t


# maps ----------------------------------------------------------------------------------------------------------
GRATICULE_COLOUR = "#D2D2D2"


def graticule(ax, xlim, ylim, lons=(-120, -110, -100, -90, -80, -70), lats=(30, 40), crs="EPSG:5070", zorder=0.5,
              avoid=()):
    """Light-grey graticule under the land (so it shows only outside it), clipped by a thin frame that carries the
    degree labels outside: meridians labelled on the bottom edge, parallels on the left edge (5 pt, ink2). Used by
    every map of the paper (Fig. 2a, Extended Data Fig. 2a) so they read alike. `avoid`: boxes (x0, y0, x1, y1) in
    data coordinates, such as a key's text, that the lines leave out; nothing else is hidden."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    from pyproj import Transformer
    clip = None
    if avoid:
        verts, codes = [], []
        for (a0, b0, a1, b1), rev in [((xlim[0], ylim[0], xlim[1], ylim[1]), False)] + [(b, True) for b in avoid]:
            ring = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
            ring = ring[::-1] if rev else ring           # opposite winding: the boxes are holes in the frame
            verts += ring + [ring[0]]
            codes += [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
        clip = PathPatch(MPath(verts, codes), transform=ax.transData, facecolor="none", lw=0)
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lines = [("lon", lon, *to_map.transform(np.full(400, lon), np.linspace(10, 60, 400))) for lon in lons]
    lines += [("lat", lat, *to_map.transform(np.linspace(-140, -50, 400), np.full(400, lat))) for lat in lats]
    for kind, v, x, y in lines:
        ln, = ax.plot(x, y, color=GRATICULE_COLOUR, lw=LW.grid, zorder=zorder, solid_capstyle="butt")
        if clip is not None:
            ln.set_clip_path(clip)
        if kind == "lon":
            i = np.where(np.diff(np.sign(y - ylim[0])))[0]
            xb = np.interp(ylim[0], y[i[0]:i[0] + 2], x[i[0]:i[0] + 2]) if len(i) else None
            if xb is not None and xlim[0] < xb < xlim[1]:
                ax.text(xb, ylim[0], f"{-v}°W", ha="center", va="top", fontsize=FS.t3, color=INK2,
                        transform=ax.transData, clip_on=False).set_y(ylim[0] - 0.012 * (ylim[1] - ylim[0]))
            continue
        i = np.where(np.diff(np.sign(x - xlim[0])))[0]
        if len(i):
            yl = np.interp(xlim[0], x[i[0]:i[0] + 2], y[i[0]:i[0] + 2])
            if ylim[0] < yl < ylim[1]:
                ax.text(xlim[0] - 0.008 * (xlim[1] - xlim[0]), yl, f"{v}°N", ha="right", va="center", fontsize=FS.t3,
                        color=INK2, clip_on=False)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(LW.leader)
        sp.set_edgecolor(RULE)
