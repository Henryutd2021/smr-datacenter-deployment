"""Millimetre layout engine.

Every panel is placed by an absolute box measured in millimetres from the top-left corner of the canvas, so any
element can be moved by changing one number in the figure's LAYOUT dictionary. No tight_layout, no bbox cropping:
the saved file is exactly as wide as the printed figure.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from .style import FS, INK, MM, STYLE, WIDTH_MM, typeset


class Canvas:
    """A figure of the printed width and a given height, with millimetre helpers. Creating it sets the figure's type
    scale (compact or standard, see style.typeset)."""

    def __init__(self, name: str, height_mm: float, width_mm: float = WIDTH_MM):
        self.name = name
        self.compact = typeset(name)
        self.w, self.h = width_mm, height_mm
        self.fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
        self.fig.set_gid(name)
        self.fig.compact = self.compact

    # coordinates -------------------------------------------------------------------------------------------
    def fx(self, x: float) -> float:
        return x / self.w

    def fy(self, y: float) -> float:
        return 1 - y / self.h

    # panels ------------------------------------------------------------------------------------------------
    def ax(self, key: str, box: tuple[float, float, float, float], **kw):
        """Axes whose plot area is box = (x, y, w, h) in mm from the canvas top-left corner."""
        x, y, w, h = box
        a = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)
        a.set_gid(f"{self.name}/{key}")
        return a

    def letter(self, s: str, x: float, y: float):
        """Bold lower-case panel letter whose top-left corner sits at (x, y) mm."""
        t = self.fig.text(self.fx(x), self.fy(y), s, fontsize=FS.letter, fontweight="bold", ha="left", va="top",
                          color=INK)
        t.set_gid(f"{self.name}/letter_{s}")
        return t

    def head(self, s: str, x: float, y: float, title: str = "", gap: float = 3.6):
        """Panel letter, with a one-line 7 pt header after it only when style.panel_titles is on. The figures carry no
        panel titles (the figure legends name each panel), so by default this draws the letter alone."""
        t = self.letter(s, x, y)
        if not (STYLE.panel_titles and title):
            return t
        t = self.fig.text(self.fx(x + gap), self.fy(y + 0.45), title, fontsize=FS.t1, ha="left", va="top", color=INK)
        t.set_gid(f"{self.name}/head_{s}")
        return t

    def text(self, x: float, y: float, s: str, **kw):
        kw.setdefault("fontsize", FS.t2)
        kw.setdefault("color", INK)
        return self.fig.text(self.fx(x), self.fy(y), s, **kw)

    def line(self, xs, ys, **kw):
        """A line in canvas millimetres (for brackets and connectors that cross panels)."""
        from matplotlib.lines import Line2D
        ln = Line2D([self.fx(x) for x in xs], [self.fy(y) for y in ys], transform=self.fig.transFigure, **kw)
        self.fig.add_artist(ln)
        return ln

    def rect(self, x, y, w, h, **kw):
        from matplotlib.patches import Rectangle
        r = Rectangle((self.fx(x), self.fy(y + h)), w / self.w, h / self.h, transform=self.fig.transFigure, **kw)
        self.fig.add_artist(r)
        return r
