"""Render the named, pre-evaluation forecast for factor B in plain MLP seed 8204."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .depth_eval import MIN_RUN, THRESHOLD, score_events


ROOT = Path(__file__).resolve().parents[1]
CASE = ("plain", 8204, "favor")
BLUE, RUST, INK = "#295675", "#A64328", "#1D2A31"


def select(rows):
    match, = (r for r in rows if (r["arch"], r["seed"], r["arm"]) == CASE)
    return match


def draw(forecast_path, observations_path, output):
    locked = forecast_path.read_bytes()
    observations = json.loads(observations_path.read_text(encoding="utf-8"))
    if hashlib.sha256(locked).hexdigest() != observations["forecast_sha256"]:
        raise ValueError("The observations refer to a different forecast.")
    predicted = np.asarray(select(json.loads(locked)["runs"])["predictions"]["quadratic"])
    observed = np.asarray(select(observations["runs"])["delta"])
    predicted_events, observed_events = score_events(predicted), score_events(observed)
    times = np.arange(len(observed))
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 4.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.1, right=.979, bottom=.28, top=.66, wspace=.17)
    fig.text(.075, .916, "Where did the readout of feature B deteriorate?", fontsize=19,
             fontweight="bold", color=INK)
    fig.text(.075, .848, "Plain MLP    ·    Seed 8204    ·    95% weight on the loss for A"
             "    ·    Case named before evaluation", fontsize=10, color="#495961")
    legends = [Line2D([], [], color=BLUE, lw=2.3, label="Observed"),
               Line2D([], [], color=RUST, lw=2, ls="--", label="Second-order forecast"),
               Line2D([], [], color="#747E81", lw=1, ls=":", label="Event threshold")]
    fig.legend(handles=legends, bbox_to_anchor=(.07, .763), loc="center left", ncol=3,
               frameon=False, fontsize=10, handlelength=2.5, columnspacing=2, borderaxespad=0)
    for layer, ax in enumerate(axes):
        ax.axhline(THRESHOLD, color="#747E81", lw=1, ls=":")
        ax.plot(times, predicted[:, layer, 1], color=RUST, lw=2, ls="--")
        ax.plot(times, observed[:, layer, 1], color=BLUE, lw=2.3)
        ax.set_title(f"Layer {layer + 1}", loc="left", fontsize=12, fontweight="bold", color=INK)
        for data, events, color, offset in ((predicted, predicted_events, RUST, (-3, -17)),
                                            (observed, observed_events, BLUE, (-3, 10))):
            event = events["cells"][layer * 2 + 1]
            t = event["onset"]
            if t is not None:
                if not event["right_censored"]:
                    raise ValueError("The case caption requires every displayed event to be right-censored.")
                pos = t, data[t, layer, 1]
                is_primary = event == events["primary"]
                ax.plot(*pos, "o", color=color, ms=5.5 if is_primary else 4,
                        mfc=color if is_primary else "white", mec=color, mew=.9)
                ax.annotate(f"t = {t}", xy=pos, xytext=offset, textcoords="offset points",
                            ha="right", color=color, fontsize=9 if is_primary else 8.2,
                            fontweight="bold" if is_primary else "normal")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A9B4B8")
        ax.tick_params(colors="#495961", labelsize=9, length=3)
        ax.set(xlim=(-.5, 32.5), xticks=[0, 8, 16, 24, 32],
               ylim=(-.0102, .0006), yticks=[-.010, -.008, -.006, -.004, -.002, 0])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: "0" if y == 0 else f"{y:.3f}"))
        ax.grid(axis="y", color="#DFE4E6", linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"Change in readout $R^2$ for B", color=INK, fontsize=11)
    fig.text(.54, .172, "SGD steps after reweighting", ha="center", fontsize=10.5, color=INK)
    fig.text(.075, .092,
             f"Dots mark the start of ≥{MIN_RUN} consecutive steps at or below {THRESHOLD:.3f}. "
             "Filled dots identify the shallowest qualifying layer.",
             fontsize=9.3, color="#495961")
    fig.text(.075, .043, "Every marked event persisted through step 32. Its duration is right-censored.",
             fontsize=9.3, color="#495961")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=ROOT / "results/depth_predictions.json")
    parser.add_argument("--observed", type=Path, default=ROOT / "results/depth_trajectories.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/depth_case.png")
    args = parser.parse_args()
    draw(args.forecast, args.observed, args.output)
