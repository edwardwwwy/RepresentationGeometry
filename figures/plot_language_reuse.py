"""Rebuild the README figure from the archived four-position Qwen experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURES = Path(__file__).resolve().parent
STUDY = FIGURES.parent / "study" / "language_suffix"
HEIGHT = "#007673"
AGE = "#8a5079"
TEXT = "#203039"


def age_results():
    rows = json.loads((STUDY / "rows.json").read_text(encoding="utf-8"))
    age = np.array([row["panel"] == "age" for row in rows])
    ask_older = np.array([row["ask_high"] for row in rows])
    # Each fact has two questions. Orient each natural displacement as older minus younger.
    once_per_fact = np.flatnonzero(age & ask_older)
    with np.load(STUDY / "scores.npz", allow_pickle=False) as data:
        opposite = data["opposite"][once_per_fact]
        states = data["h"].astype(float)
        change = states[once_per_fact] - states[opposite]
        unit_change = change / np.linalg.norm(change, axis=-1, keepdims=True)
        alignments = {}
        for task in ("height", "age"):
            direction = data["directions"][data["panels"].tolist().index(task)].astype(float)
            unit_direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
            alignments[task] = (unit_change * unit_direction).sum(axis=-1).mean(axis=0)

        # Each signed effect is the change in log odds of the opposite question's answer.
        margins = dict(zip(data["arms"].tolist(), data["margin"][:, age].astype(float)))
        sign = np.where(ask_older[age], -1, 1)
        gains = {arm: np.mean(sign * (margins[arm] - margins["clean"]))
                 for arm in ("source", "native", "null0", "null1", "null2", "null3")}
    return alignments, gains


def main():
    alignments, gains = age_results()
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans",
                         "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT})
    fig, (geometry, behavior) = plt.subplots(1, 2, figsize=(11, 3.65))
    fig.subplots_adjust(left=.14, right=.96, bottom=.22, top=.78, wspace=.55)
    positions = np.arange(4)
    heights = alignments["height"]
    ages = alignments["age"]
    geometry.hlines(positions, heights, ages, color="#b6c3c9", linewidth=2)
    geometry.scatter(heights, positions, s=58, color=HEIGHT, zorder=3, label="Height direction")
    geometry.scatter(ages, positions, s=52, color=AGE, marker="D", zorder=3, label="Age direction")
    geometry.set(yticks=positions, yticklabels=["Comparison word", "Question ending", "Answer", "Colon"],
                 ylim=(3.4, -.4), xlim=(0, 1.02), xticks=[0, .25, .5, .75, 1],
                 xlabel="Cosine with the natural age-question shift")
    geometry.set_title("Which direction fits the shift?", loc="left", fontsize=14, fontweight="bold", pad=13)
    geometry.legend(loc="lower left", bbox_to_anchor=(-.02, 1.24), frameon=False,
                    ncols=2, fontsize=11, handlelength=1.1, columnspacing=1)

    for y, (key, marker, color) in enumerate([("source", "o", HEIGHT), ("native", "D", AGE)]):
        value = gains[key]
        behavior.hlines(y, 0, value, color=color, linewidth=2, alpha=.48)
        behavior.scatter(value, y, s=62, marker=marker, color=color, zorder=3)
        behavior.annotate(f"{value:.2f}", (value, y), xytext=(9, 0),
                          textcoords="offset points", va="center", color=color, fontweight="bold")
    controls = [gains[f"null{i}"] for i in range(4)]
    behavior.scatter(controls, [2] * 4, marker="x", s=52, color="#586973", linewidths=1.8)
    behavior.set(yticks=[0, 1, 2], yticklabels=["From height", "From age", "Sign-flipped fits"],
                 ylim=(2.45, -.45), xlim=(-.035, 3.18), xticks=[0, 1, 2, 3],
                 xlabel="Gain in opposite-name log odds")
    behavior.set_title("Which moves the answer scores?", loc="left", fontsize=14, fontweight="bold", pad=13)
    for ax in (geometry, behavior):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a1b0b7")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde4e7", linewidth=.8)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.xaxis.labelpad = 10
    fig.savefig(FIGURES / "language_reuse.png", dpi=160, facecolor="white",
                bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


if __name__ == "__main__":
    main()
