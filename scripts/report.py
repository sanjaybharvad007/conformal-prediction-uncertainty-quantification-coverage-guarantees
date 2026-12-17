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


def fig_guarantee():
    rows = R["guarantee"]["by_size"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    x = [str(r["n"]) for r in rows]
    axes[0].plot(x, [100 * r["theory_mean"] for r in rows], color=ORANGE, lw=5, alpha=0.5, label="theory: average")
    axes[0].plot(x, [100 * r["mean"] for r in rows], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="measured: average over calibration sets")
    axes[0].plot(x, [100 * r["p05"] for r in rows], color=REF, lw=2, marker="o", ms=5, mec="white", label="measured: an unlucky calibration set (5th percentile)")
    target_line(axes[0])
    axes[0].set_xlabel("calibration points")
    axes[0].set_ylabel("coverage of new points, percent")
    axes[0].set_title("The guarantee, and how much luck is left")
    axes[0].set_ylim(70, 100)
    axes[0].legend(loc="lower right", fontsize=8.5)
    naive = R["guarantee"]["naive"]
    xs = np.arange(len(naive))
    axes[1].bar(xs - 0.2, [100 * r["training_residuals"] for r in naive], 0.38, color=ORANGE, label="threshold from the training errors")
    axes[1].bar(xs + 0.2, [100 * r["split_conformal"] for r in naive], 0.38, color=BLUE, label="threshold from held-out errors (split conformal)")
    for xi, r in zip(xs, naive):
        axes[1].text(xi - 0.2, 100 * r["training_residuals"], f"{100 * r['training_residuals']:.0f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(xi + 0.2, 100 * r["split_conformal"], f"{100 * r['split_conformal']:.0f}", ha="center", va="bottom", fontsize=8)
    target_line(axes[1])
    axes[1].set_xticks(xs, [r["model"] for r in naive])
    axes[1].set_ylim(0, 112)
    axes[1].set_title("Why the calibration data must be held out")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    save(fig, "fig1_guarantee.png")


def fig_adaptivity():
    d = R["adaptivity"]
    style = {"split conformal": ORANGE, "normalised": AQUA, "quantile regression (CQR)": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for name, color in style.items():
        m = d["methods"][name]
        axes[0].plot(d["groups"], [100 * v for v in m["by_group"]], color=color, lw=2, marker="o", ms=5, mec="white", label=name)
        axes[1].plot(d["groups"], m["width_by_group"], color=color, lw=2, marker="o", ms=5, mec="white", label=name)
    axes[1].plot(d["groups"], d["ideal_width_by_group"], color=INK, lw=1.5, ls=":", label="ideal, knowing the true noise")
    target_line(axes[0])
    axes[0].set_ylabel("coverage, percent")
    axes[0].set_title("Coverage where the data are quiet and where they are noisy")
    axes[0].set_ylim(40, 102)
    axes[1].set_ylabel("mean interval width")
    axes[1].set_title("Interval width")
    axes[1].legend(loc="upper left", fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("region of the input (noise grows to the right)")
    save(fig, "fig2_adaptivity.png")


def fig_classification():
    m = R["classification"]["methods"]
    names = list(m)
    import textwrap
    short = ["\n".join(textwrap.wrap(n, 11)) for n in names]
    colors = [BLUE if "APS" in n or n == "RAPS" else ORANGE for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    bars(axes[0], short, [100 * m[n]["coverage"] for n in names], colors, fontsize=7.5)
    target_line(axes[0]); axes[0].set_ylim(70, 100); axes[0].set_title("Coverage, percent")
    bars(axes[1], short, [m[n]["size"] for n in names], colors, "{:.2f}", fontsize=7.5)
    axes[1].set_title("Labels per set")
    bars(axes[2], short, [100 * m[n]["worst_class"] for n in names], colors, fontsize=7.5)
    target_line(axes[2]); axes[2].set_ylim(60, 100); axes[2].set_title("Coverage of the worst digit, percent")
    save(fig, "fig3_classification.png")


def fig_shift():
    rows = R["covariate_shift"]
    x = [f"{r['shift']:g}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    axes[0].plot(x, [100 * r["plain"] for r in rows], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="ordinary conformal")
    axes[0].plot(x, [100 * r["true_weights"] for r in rows], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="weighted, true density ratio")
    axes[0].plot(x, [100 * r["estimated_weights"] for r in rows], color=AQUA, lw=2, ls="--", marker="o", ms=5, mec="white", label="weighted, ratio learned from the inputs")
    target_line(axes[0])
    axes[0].set_ylabel("coverage on the shifted test data, percent")
    axes[0].set_title("Test inputs drift away from the calibration inputs")
    axes[0].set_ylim(55, 100)
    axes[0].legend(loc="lower left", fontsize=8.5)
    axes[1].plot(x, [r["effective_sample_size"] for r in rows], color=BLUE, lw=2, marker="o", ms=5, mec="white")
    axes[1].set_ylabel("calibration points the weighted sample is worth (of 1,000)")
    axes[1].set_title("The price: fewer effective calibration points")
    axes[1].set_ylim(0, 1050)
    for ax in axes:
        ax.set_xlabel("shift of the test inputs, in standard deviations")
    save(fig, "fig4_covariate_shift.png")
