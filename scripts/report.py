"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
TARGET = 100 * (1 - R["alpha"])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def target_line(ax):
    ax.axhline(TARGET, color=INK, lw=1, ls=":")


def bars(ax, labels, values, colors, fmt="{:.1f}", fontsize=8.5):
    ax.bar(range(len(labels)), values, 0.7, color=colors)
    for i, v in enumerate(values):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)), labels, fontsize=fontsize)
    ax.grid(axis="x", visible=False)
