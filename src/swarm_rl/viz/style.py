"""One visual system for every figure in the report, sized for a two-column paper.

Geometry is IEEEtran's: ``COL_W`` is ``\\columnwidth`` and ``FULL_W`` is ``\\textwidth``, so a
figure is included at its natural size and never scaled. Prose belongs in the LaTeX caption,
not inside the axes, so the figures here carry panel tags and short labels only.

The palette is not a matter of taste: the categorical slots, the ordinal ramp and the diverging
pair below were each run through a colour-vision validator (adjacent-pair separation under
deuteranopia/protanopia/tritanopia, chroma floor, lightness band, contrast against the surface).
Radius is an *ordered* quantity, so it gets one hue light-to-dark; swarm size is an identity, so it
gets distinct hues; an ablation delta has a sign, so it gets a diverging pair around a neutral grey.
Colour is never the only channel: every method also carries a marker and a dash pattern, which is
what survives a greyscale print.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

COL_W, FULL_W = 3.5, 7.16
"""IEEEtran two-column geometry in inches: one column, and the full text width."""

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SOFT = "#3d3d3d"
MUTED = "#6e6e6e"
GRID = "#dcdcdc"
AXIS = "#9a9a9a"

CATEGORICAL = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
"""Eight hues in a fixed order. The order is the accessibility mechanism, not decoration: it was
chosen so that every *adjacent* pair stays separable under deuteranopia, protanopia and
tritanopia, which is the pairlist that matters for lines and bars. Assign slots in order and never
cycle past the eighth -- a ninth series folds into "other" or the chart becomes small multiples."""

SIZE_COLORS = {150: "#2a78d6", 300: "#eb6834", 600: "#1baf7a"}
"""Categorical slots 1-3: the only three that clear every all-pairs colour-vision gate."""

RADIUS_RAMP = ("#44bf70", "#228b8d", "#3a548c", "#471063")
"""Ordinal ramp, four steps, sampled from viridis. It varies hue *and* lightness rather than
lightness alone: four blues put the top two steps at a contrast of 6.6 and 13.6 against white but
left the lightest at 1.9, so the small-radius curve was barely on the page. These run 2.4, 4.1,
7.4, 13.8, stay perceptually ordered, and separate far better where the curves overlap.
More steps than four stop being separable, so the curve figures emphasise four radii and draw the
rest as grey context lines."""

RADIUS_CONTEXT = "#b9b9b9"
"""The radii that are not emphasised. Grey and thin, but dark enough to read as a line."""

FIELD_COLORS = ("#cfe0f2", "#8fb4d9", "#4f7fae", "#1f4568")
"""The arena's distance-estimate ramp. Deliberately low-chroma: by the end of a run almost every
agent sits at the goal with an estimate near zero, so the encoding has little left to say and
should not outshout who arrived, who never heard anything, and where the walls are."""

MARKERS = ("o", "s", "^", "D", "v", "P")
"""Marker slots for an ordinal series (radius, swarm size): identity that survives greyscale."""

POSITIVE, NEGATIVE = "#2a78d6", "#e34948"
CONTROL = "#b8b6ad"
"""The random baseline is context, never a series: it is drawn as a grey band behind everything."""

METHOD = {
    "reference": (CATEGORICAL[0], "o", "-"),
    "shared_table": (CATEGORICAL[1], "s", "--"),
    "gnn": (CATEGORICAL[2], "^", ":"),
    "gnn_local": (CATEGORICAL[3], "v", (0, (3, 1, 1, 1))),
    "reward_local": (CATEGORICAL[4], "D", "-."),
    # Not indigo: drawn next to the blue reference, the two read as one series.
    "dtde_position_local": (CATEGORICAL[6], "P", "--"),
    "obs_position": (CATEGORICAL[5], "X", "-."),
    "eps_end_001": (CATEGORICAL[3], "v", ":"),
    "eps_end_020": (CATEGORICAL[6], "X", (0, (3, 1, 1, 1))),
    "random_control": (CONTROL, "", "-"),
}
"""Condition -> (colour, marker, dash). A *stable* map, keyed by the case name, so the same
condition is drawn the same way in every figure. The previous ``palette[index % len]`` assigned
colour by dict iteration order, which meant adding a condition silently recoloured the others."""


def method_style(case: str) -> tuple[str, str, object]:
    """Colour, marker and dash for one condition, falling back to a distinct eighth slot."""
    return METHOD.get(case, (CATEGORICAL[7], "*", "-"))


def use_report_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            # Times metrics, which is what IEEEtran sets the body in. Liberation Serif leads
            # because it is a TrueType Times clone: URW's Nimbus Roman is CFF-flavoured OpenType,
            # which matplotlib embeds under a TrueType descriptor, and checkers (poppler, IEEE
            # PDF eXpress) flag that mismatch. The rest are fallbacks.
            "font.serif": [
                "Liberation Serif",
                "Tinos",
                "Times New Roman",
                "Nimbus Roman",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 9,
            "axes.titleweight": "normal",  # bold inside a figure reads as a heading, not a label
            "axes.titlelocation": "left",
            "axes.titlepad": 3.0,
            "axes.labelsize": 9,
            "axes.linewidth": 0.6,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.4,
            "grid.linestyle": "-",  # dashed grids read as thresholds; these are just grids
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_SOFT,
            "ytick.labelcolor": INK_SOFT,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "legend.labelcolor": INK,
            "legend.handlelength": 1.9,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "legend.borderaxespad": 0.2,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.2,
            "lines.markeredgewidth": 0.7,
            "lines.solid_capstyle": "round",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
            # Type-42 (TrueType) rather than Type-3 bitmaps: what IEEE PDF eXpress requires.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


PDF_METADATA = {"CreationDate": None}
"""No timestamp in the PDF, so a regenerated figure is byte-identical and diffs stay clean."""


def save(figure: Figure, path: Path) -> Path:
    """Write the vector PDF the paper includes and the PNG the markdown report previews."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), metadata=PDF_METADATA)
    figure.savefig(path)
    plt.close(figure)
    return path


def strip(axis: Axes, left: bool = True) -> None:
    """Hairline chrome: keep the axes recessive so the data carries the figure."""
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_linewidth(0.6)
    if not left:
        axis.spines["left"].set_visible(False)


def panel(axis: Axes, tag: str) -> None:
    """A panel tag. The caption says what the panel means; the figure only has to index it."""
    axis.set_title(tag, loc="left", fontsize=9, color=INK)
