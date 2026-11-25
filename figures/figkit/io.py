"""Export: every figure as PDF (vector, TrueType text; the file for publication) + PNG (600 dpi preview)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from .style import STYLE


def frame(fig) -> None:
    """Apply the scheme's axis frame to every data axes that shows both a left and a bottom spine: "box" closes the
    frame and turns ticks inward, "minimal" drops the value-axis spine and its ticks; "open" leaves the axes as drawn.
    Strips, margins and keys that hide a spine are left alone."""
    if STYLE.frame == "open":
        return
    for ax in fig.axes:
        sp = ax.spines
        if not ax.axison or ax.name != "rectilinear" or not (sp["left"].get_visible() and sp["bottom"].get_visible()):
            continue
        if STYLE.frame == "box":
            for s in ("top", "right"):
                if not sp[s].get_visible():
                    sp[s].set_visible(True)
                    sp[s].set_linewidth(sp["left"].get_linewidth())
                    sp[s].set_edgecolor(sp["left"].get_edgecolor())
            ax.tick_params(which="both", direction="in")
        elif STYLE.frame == "minimal":
            sp["left"].set_visible(False)
            ax.tick_params(axis="y", which="both", length=0)


def axes_edges(fig) -> list[dict]:
    """Drawn edges of every visible data axes in mm from the canvas top-left corner, for the alignment check: the
    plot box, and which spines are shown."""
    W, H = fig.get_size_inches() * 25.4
    out = []
    for ax in fig.axes:
        if not ax.axison or ax.name != "rectilinear":
            continue
        b = ax.get_position()
        out.append(dict(gid=ax.get_gid() or "", x0=round(b.x0 * W, 2), x1=round(b.x1 * W, 2),
                        top=round((1 - b.y1) * H, 2), bottom=round((1 - b.y0) * H, 2),
                        spines=[s for s in ("left", "bottom", "right", "top") if ax.spines[s].get_visible()]))
    return out


OUTER_PAD_MM = 0.3                              # blank kept above the first and below the last mark


def vertical_crop(fig, pad_mm: float = OUTER_PAD_MM):
    """Bounding box (inches) that keeps the full 180 mm width and trims the blank above the first and below the last
    mark to pad_mm, read from a 600-dpi render of what is drawn (the PNG resolution); None when there is nothing to trim. Every figure
    so has the same thin blank at the top and bottom; the left and right edges are set by the layout."""
    import io

    import numpy as np
    from matplotlib.transforms import Bbox
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600)
    a = np.asarray(Image.open(buf).convert("L")) < 250
    rows = np.flatnonzero(a.any(axis=1))
    if not len(rows):
        return None
    W, H = fig.get_size_inches()
    px = H / a.shape[0]                           # inches per pixel row
    top = max(0.0, rows[0] * px - pad_mm / 25.4)
    bottom = min(H, (rows[-1] + 1) * px + pad_mm / 25.4)
    if top < 0.05 / 25.4 and H - bottom < 0.05 / 25.4:
        return None
    return Bbox.from_extents(0, H - bottom, W, H - top)


def save(fig, name: str, outdir: Path, png_dpi: int = 600) -> list[Path]:
    import json
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frame(fig)
    # axis edges for QA, next to the output folders
    lay = outdir.parent / "layout"
    lay.mkdir(exist_ok=True)
    (lay / f"{name}.json").write_text(json.dumps(dict(compact=getattr(fig, "compact", False), axes=axes_edges(fig)),
                                                 indent=1) + "\n")
    crop = vertical_crop(fig)
    if crop is not None:                          # the layout file reports edges in the trimmed figure
        top_mm = (fig.get_size_inches()[1] - crop.y1) * 25.4
        lay_doc = json.loads((lay / f"{name}.json").read_text())
        for a in lay_doc["axes"]:
            a["top"], a["bottom"] = round(a["top"] - top_mm, 2), round(a["bottom"] - top_mm, 2)
        (lay / f"{name}.json").write_text(json.dumps(lay_doc, indent=1) + "\n")
    paths = []
    for ext in ("pdf", "png"):
        p = outdir / f"{name}.{ext}"
        kw = dict(dpi=png_dpi) if ext == "png" else {}
        if crop is not None:
            kw["bbox_inches"] = crop
        if ext == "pdf":
            kw["metadata"] = {"Creator": None, "Producer": None, "CreationDate": None}
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths
