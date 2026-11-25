"""Automatic checks on exported figures.

audit_pdf: page size, fonts, sizes, bold use, text colours and text-on-text collisions, read from the PDF itself.
blank_bands: the widest blank strip across the whole width and down the whole height, read from the PNG.
near_misses: axis edges that almost line up (0.2-2 mm apart), read from the layout file that io.save writes.
cvd_sheet: the PNG as seen with deuteranopia, protanopia and tritanopia (Machado et al. 2009, severity 1).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .style import FONT, STROKES, TEXT_COLOURS

PT_PER_MM = 72 / 25.4
ALLOWED_SIZES = {5.0, 6.0, 7.0, 8.0}
COMPACT_SIZES = {5.0, 6.0, 6.5, 8.0}  # compact figures: 6 pt text, 6.5 pt axis titles, 5 pt where space is limited, 8 pt letters


def _hex(c: int) -> str:
    return f"#{c:06X}"


def audit_pdf(path: Path, max_height_mm: float = 170.0, width_mm: float = 180.0, compact: bool = False) -> dict:
    import pymupdf
    doc = pymupdf.open(str(path))
    page = doc[0]
    W, H = page.rect.width / PT_PER_MM, page.rect.height / PT_PER_MM
    spans = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                if s["text"].strip():
                    spans.append(s)
    fonts = Counter(s["font"] for s in spans)
    sizes = Counter(round(s["size"], 2) for s in spans)
    bold = [(s["text"], round(s["size"], 1)) for s in spans if "Bold" in s["font"]]
    colours = Counter(_hex(s["color"]) for s in spans)
    issues = []
    if abs(W - width_mm) > 0.05:
        issues.append(f"width {W:.2f} mm")
    if H > max_height_mm + 0.05:
        issues.append(f"height {H:.2f} mm > {max_height_mm}")
    for f in fonts:
        if FONT not in f.replace("MT", "").replace("-", ""):
            issues.append(f"font {f}")
    for z in sizes:
        if min(abs(z - a) for a in (COMPACT_SIZES if compact else ALLOWED_SIZES)) > 0.06:
            issues.append(f"size {z} pt")
    for t, z in bold:
        if z not in ((8.0,) if compact else (7.0, 8.0)):
            issues.append(f"bold at {z} pt: {t!r}")
    for c in colours:
        if c.upper() not in {x.upper() for x in TEXT_COLOURS}:
            issues.append(f"text colour {c}")
    # text-on-text collisions: shrink each box (glyph boxes include ascender/descender space)
    boxes = []
    for s in spans:
        x0, y0, x1, y1 = s["bbox"]
        h = y1 - y0
        boxes.append((x0 + 0.3, y0 + 0.22 * h, x1 - 0.3, y1 - 0.22 * h, s["text"]))
    hits = []
    for i in range(len(boxes)):
        a = boxes[i]
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                hits.append((a[4], b[4]))
    for t in hits:
        issues.append(f"text overlap: {t[0]!r} / {t[1]!r}")
    out = []
    for s in spans:
        # glyph box: the span box less the ascender/descender space, as in the collision check (the export trims the
        # figure to 0.3 mm above the first glyph, which the full span box of an 8 pt letter overshoots)
        x0, y0, x1, y1 = s["bbox"]
        h = y1 - y0
        y0, y1 = y0 + 0.22 * h, y1 - 0.22 * h
        if x0 < -0.5 or y0 < -0.5 or x1 > page.rect.width + 0.5 or y1 > page.rect.height + 0.5:
            out.append(s["text"])
    for t in out:
        issues.append(f"text outside canvas: {t!r}")
    # pattern fills are not allowed (Nature figure guide): look for hatch patterns in the PDF content
    raw = b"".join(page.read_contents() for page in doc)
    if b"/Pattern" in raw or b" scn" in raw:
        issues.append("pattern fill (hatching) present")
    # stroked lines must stay within 0.25-1 pt (thicker marks are drawn as filled shapes)
    heavy = Counter(round(d["width"], 2) for d in page.get_drawings()
                    if "s" in (d.get("type") or "") and (d.get("width") or 0) > 1.05)
    for w, n in sorted(heavy.items()):
        issues.append(f"stroke {w} pt > 1 pt ({n} paths)")
    # every stroke uses one of the five token weights (tokens "stroke_pt")
    if compact:
        odd = Counter(round(d["width"], 2) for d in page.get_drawings()
                      if "s" in (d.get("type") or "") and (d.get("width") or 0) > 0.01
                      and min(abs(d["width"] - a) for a in STROKES) > 0.03)
        for w, n in sorted(odd.items()):
            issues.append(f"stroke {w} pt is not a token weight {STROKES} ({n} paths)")
    return dict(file=Path(path).name, width_mm=round(W, 2), height_mm=round(H, 2), n_text=len(spans), fonts=dict(fonts),
                sizes=dict(sizes), bold=bold, colours=dict(colours), issues=issues)


def blank_bands(png: Path, dpi: int = 600, white: int = 250) -> tuple[float, float]:
    """Widest blank band inside the figure, in mm: rows blank across the full width (between the first and last row
    with any mark), and columns blank down the full height. A pixel darker than `white` counts as a mark, so light
    fills count."""
    from PIL import Image
    a = np.asarray(Image.open(png).convert("L")) < white
    out = []
    for used in (a.any(axis=1), a.any(axis=0)):
        idx = np.flatnonzero(used)
        run = best = 0
        for u in used[idx[0]:idx[-1] + 1]:
            run = 0 if u else run + 1
            best = max(best, run)
        out.append(round(best / dpi * 25.4, 1))
    return out[0], out[1]


def near_misses(axes: list[dict], lo: float = 0.2, hi: float = 2.0) -> list[str]:
    """Pairs of drawn axis edges that almost line up: left ends of y axes, tops of y axes, and both ends of x axes.
    Edges either line up (within lo mm) or are clearly apart (at least hi mm)."""
    edges = {"left": [(a["gid"], a["x0"]) for a in axes if "left" in a["spines"]],
             "top": [(a["gid"], a["top"]) for a in axes if "left" in a["spines"]],
             "bottom": [(a["gid"], a["bottom"]) for a in axes if "bottom" in a["spines"]],
             "right": [(a["gid"], a["x1"]) for a in axes if "bottom" in a["spines"]]}
    out = []
    for kind, es in edges.items():
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                d = abs(es[i][1] - es[j][1])
                if lo < d < hi:
                    out.append(f"{kind} edges {d:.1f} mm apart: {es[i][0]} {es[i][1]} / {es[j][0]} {es[j][1]}")
    return out


_M = {"deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
      "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
      "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def _to_lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)


def cvd_sheet(png: Path, out: Path, scale: float = 0.35) -> Path:
    from PIL import Image, ImageDraw
    im = Image.open(png).convert("RGB")
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    a = _to_lin(np.asarray(im, dtype=float) / 255)
    tiles = [("normal", im)]
    for k, m in _M.items():
        b = _to_srgb(a @ m.T)
        tiles.append((k, Image.fromarray((b * 255).round().astype("uint8"))))
    w, h = im.size
    sheet = Image.new("RGB", (2 * w, 2 * h + 40), "white")
    d = ImageDraw.Draw(sheet)
    for i, (k, t) in enumerate(tiles):
        x, y = (i % 2) * w, (i // 2) * (h + 20) + 20
        sheet.paste(t, (x, y))
        d.text((x + 4, y - 16), k, fill="black")
    sheet.save(out)
    return out


def report(results: list[dict]) -> str:
    lines = []
    for r in results:
        head = f"{r['file']}: {r['width_mm']} x {r['height_mm']} mm, {r['n_text']} text items, sizes {sorted(r['sizes'])}"
        if "blank_mm" in r:
            head += f", widest blank {r['blank_mm'][0]} mm across / {r['blank_mm'][1]} mm down"
        if "outer_mm" in r:
            head += ", outer L/R/T/B " + "/".join(f"{v}" for v in r["outer_mm"]) + " mm"
        if r.get("compact"):
            head += " [compact]"
        lines.append(head + ("  OK" if not r["issues"] else ""))
        lines += [f"    - {i}" for i in r["issues"]]
    return "\n".join(lines)


def lint_cells(folder: Path) -> list[str]:
    """Hard-coded mark sizes in the figure code: stroke widths, marker sizes, marker edges and arrowheads must come
    from the tokens (LW, MK and M.dot sizes, ARROW and M.arrow). Zero widths are allowed; a line ending in
    '# size-encoded' (marker size that encodes data, such as map dots) is exempt."""
    import re
    pat = re.compile(r"\b(lw|linewidth|linewidths|mew|markeredgewidth|ms|markersize|head_length|head_width|edge_lw)\s*=\s*"
                     r"(\d+(?:\.\d+)?)")
    out = []
    for f in sorted(Path(folder).glob("*.py")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if "# size-encoded" in line:
                continue
            for k, v in pat.findall(line):
                if float(v) != 0:
                    out.append(f"{f.name}:{i}: {k}={v} (use the tokens)")
    return out


def outer_margins(png: Path, dpi: int = 600, white: int = 250) -> tuple[float, float, float, float]:
    """Blank between the canvas edge and the first mark, in mm: left, right, top, bottom."""
    from PIL import Image
    a = np.asarray(Image.open(png).convert("L")) < white
    ys, xs = np.flatnonzero(a.any(axis=1)), np.flatnonzero(a.any(axis=0))
    k = dpi / 25.4
    return (round(xs[0] / k, 1), round((a.shape[1] - 1 - xs[-1]) / k, 1), round(ys[0] / k, 1),
            round((a.shape[0] - 1 - ys[-1]) / k, 1))
