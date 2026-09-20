"""One visual system for every figure in the report.

The palette is not a matter of taste: the categorical slots, the ordinal ramp and the diverging
pair below were each run through a colour-vision validator (adjacent-pair separation under
deuteranopia/protanopia/tritanopia, chroma floor, lightness band, contrast against the surface).
Radius is an *ordered* quantity, so it gets one hue light-to-dark; swarm size is an identity, so it
gets distinct hues; an ablation delta has a sign, so it gets a diverging pair around a neutral grey.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7",
               "#e34948")
"""Eight hues in a fixed order. The order is the accessibility mechanism, not decoration: it was
chosen so that every *adjacent* pair stays separable under deuteranopia, protanopia and
tritanopia, which is the pairlist that matters for lines and bars. Assign slots in order and never
cycle past the eighth -- a ninth series folds into "other" or the chart becomes small multiples."""

SIZE_COLORS = {150: "#2a78d6", 300: "#eb6834", 600: "#1baf7a"}
"""Categorical slots 1-3: the only three that clear every all-pairs colour-vision gate."""

RADIUS_RAMP = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
"""Ordinal blue ramp, four steps. More steps than this stop being separable, so the curve figures
emphasise four radii and draw the rest as grey context lines."""

POSITIVE, NEGATIVE, NEUTRAL = "#2a78d6", "#e34948", "#f0efec"
CONTROL = "#b8b6ad"
"""The random baseline is context, never a series: it is drawn as a grey band behind everything."""

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}


def use_report_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SOFT,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",          # dashed grids read as thresholds; these are just grids
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": INK_SOFT,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "figure.titlesize": 13,
            "figure.titleweight": "semibold",
        }
    )


def strip(axis, left: bool = True) -> None:
    """Hairline chrome: keep the axes recessive so the data carries the figure."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_linewidth(0.8)
    if not left:
        axis.spines["left"].set_visible(False)


def label_end(axis, x, y, text: str, color: str, *, dx: float = 0.0, size: float = 8.5) -> None:
    """Direct label at the end of a series -- identity without relying on colour alone."""
    axis.annotate(
        text,
        xy=(x, y),
        xytext=(4 + dx, 0),
        textcoords="offset points",
        color=color,
        fontsize=size,
        va="center",
        fontweight="semibold",
    )
