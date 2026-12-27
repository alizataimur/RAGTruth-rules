"""One figure style for the paper: IEEE single-column width, 300 dpi, readable in greyscale.

Series differ by colour AND marker AND line style, so figures survive black-and-white printing.
Colours: validated categorical slots (blue, orange, aqua); text stays in neutral inks.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FIGURES

SERIES = [  # (colour, marker, linestyle)
    ("#257de0", "o", "-"),
    ("#f47230", "s", "--"),
    ("#00b894", "^", ":"),
]
GREY = "#8a8a8a"
INK = "#191919"
INK2 = "#666666"
COL_W = 3.45  # inches, IEEE single column

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf and .png")


def minsup_axis(ax, minsups):
    """Log x-axis labelled at the exact minsup values tested (in %), high to low."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([m * 100 for m in minsups]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.invert_xaxis()
    ax.set_xlabel("Minimum support (%)")
