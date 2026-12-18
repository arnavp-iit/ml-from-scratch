"""One visual style for every notebook and the docs figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

BLUE, ORANGE, GREEN, GOLD, RED, PURPLE, GREY = (
    "#3B6EA5", "#E07A1F", "#3A9D5D", "#C9A227", "#C0392B", "#7B5EA7", "#666666")
PALETTE = [BLUE, ORANGE, GREEN, PURPLE, GOLD, RED]
LIGHT_REGIONS = ListedColormap(["#D6E4F2", "#F9DFC5", "#D5EDDD", "#E6DDF2"])

REPORT_FIGURES = Path(__file__).resolve().parents[2] / "reports" / "figures"


def use() -> None:
    """Apply the house style to matplotlib (and seaborn, if installed)."""
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "axes.facecolor": "#FFFDF5", "figure.facecolor": "white", "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    })
    try:
        import seaborn as sns
        sns.set_palette(PALETTE)
    except ImportError:
        pass


def title(ax, headline: str, takeaway: str | None = None) -> None:
    """Bold headline plus an optional grey one-line takeaway: tell the reader what to notice."""
    ax.set_title(headline, pad=24 if takeaway else 8)
    if takeaway:
        ax.text(0, 1.02, takeaway, transform=ax.transAxes, fontsize=10, color=GREY, va="bottom")


def save(fig, name: str) -> Path:
    """Save a figure into reports/figures/ so it can be used in the written report."""
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    path = REPORT_FIGURES / f"{name}.png"
    fig.savefig(path)
    return path
