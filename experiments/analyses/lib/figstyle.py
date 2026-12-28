"""One plotting style for every new panel of the revision (main-figure rows and response figures).

It follows the submitted figures (Arial-metric font, the paper's method colours, bold titles and panel
letters) and a few rules from the dataviz guide: thin lines, solid markers of one kind per series, bars
without outlines, light solid gridlines, labels at line ends when there are few series, and one fixed
colour per entity. Methods keep the paper's colours. Conditions that are not methods (designs, losses,
trees) use the HCRC-Compress green for the main analysis and greys for the alternatives. Ordered
conditions (targets) use one green ramp from dark to light.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for ttf in Path(__file__).resolve().parent.parent.joinpath("fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(ttf))

WIDTH = 454.32 / 72                         # inches, the width of the submitted figure PDFs
INK, MUTED, GRID = "#202124", "#5f6368", "#e6e6e6"
COMPRESS, LEAF, SCC, COVER = "#007a5e", "#0072b2", "#a83e78", "#c95200"   # the paper's method colours
DARK_GREY, MID_GREY, LIGHT_GREY, PALE = "#3c4043", "#80868b", "#bdc1c6", "#dadce0"
GREEN_RAMP = ["#004d3b", "#1f8f71", "#7cc4ad"]                            # ordered targets, dark to light

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlepad": 6, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "text.color": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4,
})


def letter(ax, text, x=-0.2):
    ax.text(x, 1.08, text, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def alpha_axis(ax, alphas, label=True):
    """Targets as evenly spaced categories, labelled as in the paper."""
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:g}" for a in alphas])
    ax.set_xlim(-0.4, len(alphas) - 0.6)
    if label:
        ax.set_xlabel("Target risk level α")


def end_label(ax, x, y, text, color=INK, dx=4, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=color,
                va="center", ha=ha)


def reference_line(ax, y=None, x=None):
    """The target or a default, as a thin dark dotted rule (the only dashed element)."""
    kw = dict(color=INK, lw=0.8, ls=(0, (2, 2)), zorder=1)
    if y is not None:
        ax.axhline(y, **kw)
    if x is not None:
        ax.axvline(x, **kw)


def save(fig, *paths):
    for path in paths:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)
        print("wrote", path)
    plt.close(fig)
