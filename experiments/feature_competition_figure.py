"""Plot held-out bottleneck probe scores from the recorded feature competition runs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
STYLES = {
    "favor_a": {"color": "#A64328", "linestyle": "-", "marker": "o"},
    "balanced": {"color": "#295675", "linestyle": "--", "marker": "s"},
}


def draw(source, output):
    records = json.loads(source.read_text(encoding="utf-8"))
    config = records["config"]
    steps = np.asarray(config["observed_steps_after_fork"])
    feature = config["factor_order"].index("b")
    seeds = config["seeds"]
    architectures, widths = config["architecture"], config["bottleneck_widths"]
    fig, panels = plt.subplots(len(architectures), len(widths), figsize=(8.6, 6.5),
                               sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.975, top=.775, bottom=.185, hspace=.54, wspace=.17)
    ink = "#1D2A31"
    muted = "#495961"
    fig.text(.09, .942, "How well can a linear probe recover feature B?",
             fontsize=18, fontweight="bold", color=ink)
    handles = []
    for arm, style in STYLES.items():
        weight = config["factor_a_weight"][arm]
        name = "Favor A" if arm == "favor_a" else "Balanced"
        label = rf"{name}   (${weight:.1f}L_A + {1-weight:.1f}L_B$)"
        handles.append(Line2D([], [], label=label, **style, linewidth=2, markersize=4.5,
                              markerfacecolor="white" if arm == "balanced" else style["color"]))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.085, .873), ncol=2,
               frameon=False, fontsize=10, handlelength=2.8, borderaxespad=0, columnspacing=2.5)

    for row, arch in enumerate(architectures):
        for col, width in enumerate(widths):
            ax = panels[row, col]
            runs = [r for r in records["runs"] if r["architecture"] == arch and r["width"] == width]
            if sorted(r["seed"] for r in runs) != sorted(seeds):
                raise ValueError(f"Incomplete or duplicated seeds for {arch} at width {width}")
            endpoints = []
            for arm, style in STYLES.items():
                values = np.asarray([[r["arms"][arm][str(t)]["test_probe_r2"]["bottleneck"][feature]
                                      for t in steps] for r in runs])
                mean = values.mean(axis=0)
                if len(seeds) > 1:
                    error = values.std(axis=0, ddof=1) / np.sqrt(len(seeds))
                    ax.fill_between(steps, mean - error, mean + error, color=style["color"],
                                    alpha=.14, linewidth=0)
                ax.plot(steps, mean, **style, linewidth=1.85, markersize=4,
                        markerfacecolor="white" if arm == "balanced" else style["color"])
                endpoints.append(f"{mean[-1]:.3f}")
            ax.set_title(f"{arch.upper()}   ·   Width {width}", loc="left", fontsize=12,
                         fontweight="bold", color=ink, pad=6)
            ax.text(1, 1.045, f"Step {steps[-1]}   " + "  /  ".join(endpoints), transform=ax.transAxes,
                    ha="right", fontsize=8, color=muted)
            ax.set_xlim(-2, steps[-1] + 2)
            ax.set_ylim(-.04, 1.055)
            ax.set_xticks([0, 16, 48, 96])
            ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#A9B4B8")
            ax.tick_params(colors=muted, labelsize=9, length=3)
            ax.grid(axis="y", color="#DBE1E3", linewidth=.65)
            ax.set_axisbelow(True)
    fig.text(.028, .48, "Held-out linear probe  $R^2$  for B", rotation=90, va="center",
             fontsize=11, color=ink)
    fig.text(.54, .103, "SGD steps after the loss weights were assigned", ha="center",
             fontsize=10.5, color=ink)
    fit_n, test_n = config["train_fit_test_n"][1:]
    fig.text(.09, .037, f"Lines show means across {len(seeds)} paired seeds. Shading shows ±1 SE.  "
             f"Each probe used {fit_n:,} fit and {test_n:,} test examples.", fontsize=8.6, color=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/feature_competition.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/feature_competition.png")
    args = parser.parse_args()
    draw(args.input, args.output)
