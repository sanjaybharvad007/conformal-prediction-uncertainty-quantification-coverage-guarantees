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


def fig_drift():
    style = {"calibrate once": (ORANGE, "-"), "rolling window": (YELLOW, "-"), "adaptive, gamma 0.005": (BLUE, "-"), "adaptive, gamma 0.02": (AQUA, "--")}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, kind, title in ((axes[0], "ramp", "Errors grow steadily to three times their size"), (axes[1], "jump", "Errors double for the middle third")):
        for name, (color, ls) in style.items():
            y = 100 * np.array(R["drift"][kind][name]["curve"])
            ax.plot(600 + 50 * np.arange(len(y)), y, color=color, ls=ls, lw=2, label=name)
        target_line(ax)
        ax.set_title(title)
        ax.set_xlabel("time step")
    axes[0].set_ylabel("coverage over the last 250 steps, percent")
    axes[0].set_ylim(30, 100)
    axes[0].legend(loc="lower left", fontsize=8.5)
    save(fig, "fig5_drift.png")


def tables():
    p = lambda v: f"{100 * v:.1f}%"
    out = ["# Result tables", "", f"Generated by `scripts/report.py`. Target coverage {TARGET:.0f}% throughout.", "", "## The guarantee", "",
           "Coverage of 2,000 new points, over 5,000 random calibration sets.", "", "| Calibration points | Mean coverage | Theory | Spread (sd) | Theory, calibration only | 5th percentile | Sets with coverage below target |", "|---:|" + "---:|" * 6]
    out += [f"| {r['n']:,} | {p(r['mean'])} | {p(r['theory_mean'])} | {100 * r['sd']:.1f} | {100 * r['theory_sd']:.1f} | {p(r['p05'])} | {p(r['below_target'])} |" for r in R["guarantee"]["by_size"]]
    out += ["", "### Threshold from training errors against held-out errors", "", "| Model | Training errors | Split conformal |", "|---|---:|---:|"]
    out += [f"| {r['model']} | {p(r['training_residuals'])} | {p(r['split_conformal'])} |" for r in R["guarantee"]["naive"]]
    d = R["adaptivity"]
    out += ["", "## Coverage and width by region (noise grows with |x|)", "", "| Method | Overall | Mean width | " + " | ".join(d["groups"]) + " |", "|---|---:|---:|" + "---:|" * 5]
    out += [f"| {n} | {p(m['coverage'])} | {m['width']:.2f} | " + " | ".join(p(v) for v in m["by_group"]) + " |" for n, m in d["methods"].items()]
    out += ["", "Mean width by region:", "", "| Method | " + " | ".join(d["groups"]) + " |", "|---|" + "---:|" * 5]
    out += [f"| {n} | " + " | ".join(f"{v:.2f}" for v in m["width_by_group"]) + " |" for n, m in d["methods"].items()]
    out += ["| ideal, knowing the true noise | " + " | ".join(f"{v:.2f}" for v in d["ideal_width_by_group"]) + " |"]
    out += ["", "## Small data (diabetes: 200 points to work with, linear model, 200 random draws)", "", "| Method | Coverage | sd across draws | Mean width | sd across draws |", "|---|---:|---:|---:|---:|"]
    out += [f"| {n} | {p(v['coverage'])} | {100 * v['coverage_sd']:.1f} | {v['width']:.0f} | {v['width_sd']:.0f} |" for n, v in R["small_data"].items()]
    c = R["classification"]
    out += ["", f"## Prediction sets on noisy digits (classifier accuracy {p(c['accuracy'])})", "", "| Method | Coverage | Labels per set | Worst digit | Sets with one label | Empty sets | Coverage when the set has 1 / 2 / 3 / 4+ labels |", "|---|" + "---:|" * 5 + "---|"]
    out += [f"| {n} | {p(m['coverage'])} | {m['size']:.2f} | {p(m['worst_class'])} | {p(m['singletons'])} | {p(m['empty'])} | " + " / ".join(p(v) for v in m["by_size"].values()) + " |" for n, m in c["methods"].items()]
    out += ["", "## Covariate shift", "", "| Shift | Ordinary | Weighted, true ratio | Weighted, learned ratio | Width, ordinary | Width, weighted (finite ones) | Infinite intervals | Effective calibration points |", "|---:|" + "---:|" * 7]
    out += [f"| {r['shift']:g} | {p(r['plain'])} | {p(r['true_weights'])} | {p(r['estimated_weights'])} | {r['plain_width']:.2f} | {r['weighted_width']:.2f} | {p(r['infinite_share'])} | {r['effective_sample_size']:.0f} |" for r in R["covariate_shift"]]
    names = {"stable": "No drift", "ramp": "Errors grow to three times their size", "jump": "Errors double for the middle third"}
    for kind, dd in R["drift"].items():
        out += ["", f"## Drift: {names[kind].lower()}", "", "| Method | Coverage | Worst 250-step window | Mean threshold | Steps with an infinite interval |", "|---|---:|---:|---:|---:|"]
        out += [f"| {n} | {p(v['coverage'])} | {p(v['worst_window'])} | {v['threshold']:.2f} | {p(v['infinite_share'])} |" for n, v in dd.items()]
    out += ["", "## Model quality", "", "| Model | Its error (RMSE) | Coverage | Mean width |", "|---|---:|---:|---:|"]
    out += [f"| {n} | {v['rmse']:.2f} | {p(v['coverage'])} | {v['width']:.2f} |" for n, v in R["model_quality"].items()]
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_guarantee(); fig_adaptivity(); fig_classification(); fig_shift(); fig_drift(); tables()
    print("wrote 5 figures and tables.md")
