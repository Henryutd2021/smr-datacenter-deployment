"""Visual language shared by every Python figure, read from tokens/tokens.json.

Figures are drawn at their printed size (180 mm wide), so every size below is the size a reader sees in the
journal (Nature Energy asks for 5-7 pt sans-serif text).
"""
from __future__ import annotations

import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl

_ROOT = Path(__file__).resolve().parents[1]
TOKENS = json.loads((_ROOT / "tokens/tokens.json").read_text())
# design scheme: tokens/schemes/<name>.json replaces the colour families (and may set neutrals or style keys); chosen by
# the FIG_SCHEME environment variable, else by "scheme" in tokens.json. FIG_FRAME overrides the axis frame style.
SCHEME = os.environ.get("FIG_SCHEME", TOKENS.get("scheme", "")).strip()
if SCHEME:
    _sch = json.loads((_ROOT / "tokens/schemes" / f"{SCHEME}.json").read_text())
    for _fam, _tiers in _sch.get("family", {}).items():
        TOKENS["family"][_fam].update(_tiers)
    TOKENS["neutral"].update(_sch.get("neutral", {}))
    TOKENS.setdefault("style", {}).update(_sch.get("style", {}))
if os.environ.get("FIG_FRAME"):
    TOKENS.setdefault("style", {})["frame"] = os.environ["FIG_FRAME"]
# frame: "open" (left and bottom spines), "box" (all four spines, ticks inward) or "minimal" (no value-axis spine)
STYLE = SimpleNamespace(**{"frame": "open", "panel_titles": False, **TOKENS.get("style", {})})
MM = 1 / 25.4
WIDTH_MM = TOKENS["canvas"]["width_mm"]
MAX_HEIGHT_MM = TOKENS["canvas"]["max_height_mm"]

_f = TOKENS["font"]
FS = SimpleNamespace(letter=_f["letter_pt"], t1=_f["t1_pt"], t2=_f["t2_pt"], t3=_f["t3_pt"])
FONT = _f["family"]
COMPACT = TOKENS.get("compact", {})
STYLE.bold_numbers = True

C = SimpleNamespace(**{k: SimpleNamespace(**{t: v[t] for t in "LFMD"}) for k, v in TOKENS["family"].items()})
_n = TOKENS["neutral"]
INK, INK2, RULE, GRID, LAND, WHITE = _n["ink"], _n["ink2"], _n["rule"], _n["grid"], _n["land"], _n["white"]
# neutral context (reference bands, guides, "no change", non-focus background): today the demand greys, so drawing a
# context mark with C.ctx instead of C.demand changes nothing until a role chord is applied
C.ctx = SimpleNamespace(**{t: TOKENS["family"]["demand"][t] for t in "LFMD"})
# finance (Fig. 3d contract and capital-cost rows): no family of its own today, drawn in ink2 = the demand D tier, so
# C.finance.D reproduces the current figure; the role table may give it a role
C.finance = SimpleNamespace(**{t: TOKENS["family"]["demand"][t] for t in "LFMD"})
_BASE = {k: SimpleNamespace(**vars(v)) for k, v in vars(C).items()}
# role-based colour: FIG_ROLES names a chord file {"roles": {P, K, A1, A2, A3, N: {L, F, M, D}}} and
# FIG_ROLE_TABLE a table {"figures": {<figure>: {<family>: <role>}}}; before a figure is drawn, use_roles(<figure>)
# rebinds every family the table names to its role's tiers and C.ctx to the neutral role N. A table entry may also
# be {"role": R, "tiers": {"F": "M"}}: the family's F tier takes the role's M tier (a tier shift for this figure).
ROLES = None
if os.environ.get("FIG_ROLES"):
    ROLES = json.loads(Path(os.environ["FIG_ROLES"]).read_text())
    ROLES["figures"] = json.loads(Path(os.environ["FIG_ROLE_TABLE"]).read_text())["figures"]


def use_roles(name: str) -> None:
    """Rebind the colour families for figure `name` (no-op without FIG_ROLES)."""
    for k, v in _BASE.items():
        setattr(C, k, SimpleNamespace(**vars(v)))
    if ROLES is None:
        return
    r = ROLES["roles"]
    C.ctx = SimpleNamespace(**{t: r["N"][t] for t in "LFMD"})
    for fam, spec in ROLES["figures"].get(name, {}).items():
        if fam.startswith("_"):
            continue
        role, shift = (spec, {}) if isinstance(spec, str) else (spec["role"], spec.get("tiers", {}))
        setattr(C, fam, SimpleNamespace(**{t: r[role][shift.get(t, t)] for t in "LFMD"}))
        getattr(C, fam).S = r[role].get("S", getattr(C, fam).M)

_s = {k: v for k, v in TOKENS["stroke_pt"].items() if not k.startswith("_")}
LW = SimpleNamespace(axis=_s["axis"], tick=_s["tick"], tick_len=_s["tick_len"], primary=_s["primary"],
                     secondary=_s["secondary"], guide=_s["guide"], grid=_s["grid"], leader=_s["leader"], sep=_s["separator"])
DASH = SimpleNamespace(**{k: (0, tuple(v)) for k, v in TOKENS["dash"].items()})
MS = TOKENS["marker"]["size_pt"]
MEW = TOKENS["marker"]["edge_pt"]
_mk = TOKENS["marker"]
# marker sizes by role (S context, M standard, L emphasis), edges, and the equal-area scale of each shape
MK = SimpleNamespace(**_mk["sizes_pt"], edge=_mk["edge_pt"], edge_s=_mk["edge_small_pt"], open_edge=_mk["open_edge_pt"],
                     scale=_mk["shape_scale"])
# arrowheads by the stroke they sit on: data (1 pt change arrows), note (annotation arrows), dim (dimension arrows)
ARROW = SimpleNamespace(**{k: f"{'<|-|>' if k == 'dim' else '-|>'},head_length={v['head_length']},head_width={v['head_width']}"
                           for k, v in TOKENS["arrow"].items() if not k.startswith("_")})
STROKES = sorted({v for k, v in _s.items() if k not in ("tick_len",) and not k.startswith("_")})
SP = SimpleNamespace(**TOKENS["space_mm"])
# opacity of the support color by credit rate, shared by every ITC strip
ITC_ALPHA = {round(float(k), 3): v for k, v in TOKENS["support_rate_alpha"].items() if not k.startswith("_")}
ANCHOR = SimpleNamespace(**TOKENS["anchors"])

# colours allowed for text: Nature asks for black or white text, never coloured text; colour belongs to the marks
TEXT_COLOURS = {INK, INK2, WHITE}


def apply() -> None:
    """Set matplotlib defaults to the token values."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "Helvetica", "DejaVu Sans"],
        "font.size": FS.t2,
        "axes.labelsize": FS.t1,
        "axes.titlesize": FS.t1,
        "xtick.labelsize": FS.t2,
        "ytick.labelsize": FS.t2,
        "legend.fontsize": FS.t2,
        "legend.title_fontsize": FS.t2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": LW.axis,
        "xtick.major.width": LW.tick,
        "ytick.major.width": LW.tick,
        "xtick.minor.width": LW.tick * 0.8,
        "ytick.minor.width": LW.tick * 0.8,
        "xtick.major.size": LW.tick_len,
        "ytick.major.size": LW.tick_len,
        "xtick.minor.size": LW.tick_len * 0.6,
        "ytick.minor.size": LW.tick_len * 0.6,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.labelpad": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "lines.linewidth": LW.primary,
        "lines.markersize": MS,
        "lines.markeredgewidth": MEW,
        "lines.solid_capstyle": "butt",
        "patch.linewidth": 0.0,
        "hatch.linewidth": 0.4,
        "hatch.color": WHITE,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "mathtext.default": "regular",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.facecolor": WHITE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "figure-system",
        "axes.grid": False,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
    })


def typeset(name: str) -> bool:
    """Set the type scale for the figure about to be drawn, and say whether it is a compact figure. Figures listed in
    tokens "compact.figures" use the compact scale: axis titles at compact.axis_pt, all other text (key numbers
    included, not bold) at compact.text_pt. The others keep the standard scale (7 pt axis titles, 7 pt bold key numbers).
    Canvas calls this when a figure starts."""
    compact = name in COMPACT.get("figures", [])
    FS.t1 = COMPACT["text_pt"] if compact else _f["t1_pt"]
    STYLE.bold_numbers = not compact
    axis = COMPACT["axis_pt"] if compact else _f["t1_pt"]
    mpl.rcParams["axes.labelsize"] = axis
    mpl.rcParams["axes.titlesize"] = axis
    return compact


def fmt(v: float, nd: int = 1, sign: bool = False, thousands: bool = True) -> str:
    """Number as printed in the text: rounded half up, thousands separators, Unicode minus."""
    q = Decimal(repr(float(v))).quantize(Decimal(1) if nd == 0 else Decimal("1." + "0" * nd), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    s = f"{q:,}" if thousands else f"{q}"
    if sign and q > 0:
        s = "+" + s
    return s.replace("-", "−")
