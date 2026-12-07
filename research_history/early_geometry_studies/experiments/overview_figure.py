"""Rebuild the README figure from the saved, per-checkpoint losses."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
INK = "#21323d"
MUTED = "#4b626e"
GRID = "#dce4e7"
BLUE = "#226a86"
RUST = "#a44732"


def load_result(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def digits_effects():
    saved = load_result("step_check.json")
    effects = {}
    for arch in ("cnn", "transformer"):
        rows = sorted((r for r in saved["runs"] if r["arch"] == arch and r["cohort"] == "new"),
                      key=lambda r: r["seed"])
        seeds = [r["seed"] for r in rows]
        if seeds != list(range(101, 109)):
            raise ValueError(f"Incomplete or duplicated new-initialization cohort for {arch}.")
        differences = []
        for row in rows:
            pair = row["rank_pairs"]["2"]
            np.testing.assert_allclose(pair["plus"]["budget"], pair["minus"]["budget"], rtol=1e-5)
            differences.append(pair["plus"]["test_gain"] - pair["minus"]["test_gain"])
        effects[arch] = (seeds, differences)
    return effects


def cifar_effects(name, source):
    saved = load_result(name)
    if saved["source_colour"] != source or saved["rank"] != 2:
        raise ValueError("The saved run does not match the indicated pretraining or rank.")
    rows = sorted(saved["runs"], key=lambda r: r["seed"])
    seeds = [r["seed"] for r in rows]
    if seeds != list(range(11, 16)):
        raise ValueError("Incomplete or duplicated CIFAR-10 cohort.")
    differences = []
    for row in rows:
        plus, minus = row["test"]["plus"], row["test"]["minus"]
        np.testing.assert_equal(plus["0"]["vehicles"]["ce"], minus["0"]["vehicles"]["ce"])
        differences.append(minus["1"]["vehicles"]["ce"] - plus["1"]["vehicles"]["ce"])
    return seeds, differences


def toy_panel(ax):
    # docs/geometry.md, section 2. Each point corresponds to a rank-one input direction.
    theta = np.linspace(-np.pi / 2, np.pi / 2, 601)
    x, y = np.cos(theta), np.sin(theta)
    budget, response = 4 * x**2 + y**2, 2 * x * y
    ax.plot(budget, response, lw=2.5, color="#92a5af")
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.vlines(2.5, -1, 1, color=BLUE, linestyle=(0, (3, 3)), lw=1.5)
    for sign, label, dy in ((1, r"$q_+$", 7), (-1, r"$q_-$", -7)):
        q = np.array([1, sign]) / np.sqrt(2)
        b = q @ np.diag([4, 1]) @ q
        m = q @ np.array([[0, 1], [1, 0]]) @ q
        np.testing.assert_allclose((b, m), (2.5, sign))
        ax.scatter(b, m, s=66, facecolor=BLUE, edgecolor="white", lw=1, zorder=3)
        ax.annotate(label + f"   ({b:.1f}, {sign:+d})", (b, m), (0, dy),
                    textcoords="offset points", ha="center", va="bottom" if sign == 1 else "top",
                    color=INK, fontsize=11)
    ax.set(xlim=(0.70, 4.3), ylim=(-1.5, 1.5), xticks=[1, 2.5, 4],
           yticks=[-1, 0, 1], xlabel="Joint improvement rate  $B$",
           ylabel="Subgroup improvement rate  $M$")
    ax.set_box_aspect(0.83)


def effect_panel(ax, seeds, raw, title):
    # A gain is CE(before) - CE(after), so gain(+) - gain(-) equals CE(-) - CE(+).
    values = np.asarray(raw, dtype=float) * 1000
    if not np.isfinite(values).all():
        raise ValueError("An empirical contrast is missing.")
    seeds = np.asarray(seeds)
    low = min(0.0, float(values.min()))
    high = max(0.0, float(values.max()))
    span = max(high - low, 1e-12)
    lower_padding = 0.36 if low < 0 else 0.18
    ax.set_ylim(low - lower_padding * span, high + 0.14 * span)
    ax.axhline(0, lw=1.1, color=MUTED, zorder=2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    positive = values >= 0
    ax.scatter(seeds[positive], values[positive], s=44, color=BLUE, zorder=4)
    ax.scatter(seeds[~positive], values[~positive], s=52, marker="v",
               facecolor="white", edgecolor=RUST, lw=1.6, zorder=4)
    # Label the sign and magnitude when a small negative sits immediately below the zero line.
    for seed, value in zip(seeds[~positive], values[~positive]):
        ax.annotate(f"{value:.3f}".replace("-", "−"), (seed, value), (7, -2),
                    textcoords="offset points", va="top", color=RUST, fontsize=9.5)
    ax.set(xticks=seeds, xlim=(seeds[0] - 0.6, seeds[-1] + 0.6))
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold", pad=6)


def draw():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5, "xtick.major.size": 3, "ytick.major.size": 3,
        "savefig.facecolor": "white", "axes.facecolor": "white",
    })
    digits = digits_effects()
    gray = cifar_effects("cifar_transfer.json", "gray")
    rgb = cifar_effects("cifar_rgb_control.json", "rgb")
    fig = plt.figure(figsize=(12.3, 6.45))
    fig.text(.06, .94, "Subgroup response to a low-rank rotation",
             size=22, weight="semibold", va="top")
    fig.text(.06, .865, "A two-dimensional construction and one-step tests on held-out images.",
             size=12, color=MUTED)

    fig.text(.06, .78, "A   Equal-budget geometry", size=14, weight="semibold")
    fig.text(.06, .73, r"Unit direction $q=(x,y)$ in two dimensions", size=10.5, color=MUTED)
    fig.text(.06, .68, r"$B=4x^2+y^2$      $M=2xy$", size=13)
    toy_panel(fig.add_axes([.078, .28, .26, .355]))
    fig.text(.06, .18, r"$q_{\pm}=(1,\,\pm1)/\sqrt{2}$", size=13)
    fig.text(.06, .127, "Both rotations spend 2.5 units of joint budget.\nTheir subgroup slopes have opposite signs.",
             size=10.5, linespacing=1.5, color=MUTED, va="top")

    left, right = .423, .73
    fig.text(left, .78, "B   Digits  ·  cue-conflicting inputs", size=14, weight="semibold")
    fig.text(left, .733, "Budget matched on the update batch. Eight new model seeds.",
             size=10.5, color=MUTED)
    fig.text(left, .415, "C   CIFAR-10  ·  vehicles", size=14, weight="semibold")
    fig.text(left, .368, "Budget matched on calibration data. Five CNN seeds per condition.",
             size=10.5, color=MUTED)
    options = [(left, .505, digits["cnn"], "CNN"),
               (right, .505, digits["transformer"], "Transformer"),
               (left, .146, gray, "Grayscale pretraining"),
               (right, .146, rgb, "Color pretraining")]
    for x0, y0, data, name in options:
        ax = fig.add_axes([x0, y0, .222, .157])
        effect_panel(ax, *data, name)
    fig.text(left, .061, "Each point is a model seed. Test cross-entropy difference = CE(−) − CE(+), in 10⁻³ nats.",
             size=10.5)
    fig.text(left, .021, "Above zero favors the + arm. Each panel uses its own vertical scale.",
             size=10, color=MUTED)
    out = ROOT / "figures" / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, metadata={"Description": "Per-checkpoint paired one-step test effects."})
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw())
