"""Compare checkpoint forecasts with held-out readout trajectories from the depth task."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
HORIZONS = np.array([1, 2, 4, 8, 16, 32])
INK = "#1D2A31"
MUTED = "#495961"
BLUE = "#295675"
RUST = "#A64328"
TEAL = "#197D71"


def indexed_runs(source):
    rows = json.loads(source.read_text(encoding="utf-8"))["runs"]
    keyed = {(row["arch"], row["seed"], row["arm"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate architecture, seed and arm in {source}")
    return keyed


def trajectory(array):
    a = np.asarray(array, dtype=float)
    if a.shape != (33, 3, 2) or not np.isfinite(a).all() or np.any(a[0] != 0):
        raise ValueError("Expected 33 finite step-relative changes for three layers and two factors")
    return a


def draw(forecast_path, observed_path, output_path):
    forecast = indexed_runs(forecast_path)
    observed = indexed_runs(observed_path)
    if forecast.keys() != observed.keys():
        raise ValueError("The forecast keys and the held-out run keys differ")
    expected = {(arch, seed, arm) for arch in ("plain", "residual") for seed in range(8201, 8209)
                for arm in ("balanced", "favor", "slow", "fast", "switch")}
    if forecast.keys() != expected:
        raise ValueError("The figure requires all 80 protocol runs")
    keys = sorted(expected)
    actual = np.stack([trajectory(observed[k]["delta"]) for k in keys])
    predicted = {m: np.stack([trajectory(forecast[k]["predictions"][m]) for k in keys])
                 for m in ("first", "scheduled", "quadratic")}
    predicted["zero"] = np.zeros_like(actual)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.65))
    fig.subplots_adjust(left=.085, right=.975, top=.79, bottom=.27, wspace=.34)
    left.set_title("A    Factor B in the deepest layer", loc="left", fontweight="bold", fontsize=13, pad=28, color=INK)
    right.set_title("B    Forecast error by horizon", loc="left", fontweight="bold", fontsize=13, pad=28, color=INK)
    left.text(0, 1.045, "Plain network · seed 8201", transform=left.transAxes, color=MUTED, fontsize=9)
    right.text(0, 1.045, "Both networks · all loss schedules and layers", transform=right.transAxes, color=MUTED, fontsize=9)

    idx_favor, idx_switch = [keys.index(("plain", 8201, arm)) for arm in ("favor", "switch")]
    if not np.allclose(predicted["first"][idx_favor], predicted["first"][idx_switch], rtol=1e-10, atol=1e-14):
        raise ValueError("Arms sharing the same first update have different first-step forecasts")
    time = np.arange(33)
    left.axhline(0, color="#A9B4B8", lw=.8)
    left.axvline(8.5, color="#A9B4B8", lw=1, ls=":")
    left.text(8.95, .98, "Weights switch", transform=left.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
    left.plot(time, actual[idx_favor, :, -1, 1], color=RUST, lw=2.2, marker="o", markevery=4,
              ms=3.5, label="Keep favoring A")
    left.plot(time, actual[idx_switch, :, -1, 1], color=BLUE, lw=2, ls="--", marker="s", markevery=4,
              ms=3.5, mfc="white", label="Switch to favor B")
    left.plot(time, predicted["first"][idx_favor, :, -1, 1], color=INK, lw=1.65, ls="-.",
              label="Shared first-step forecast")
    left.set(xlim=(-.5, 32.5), xticks=[0, 8, 16, 24, 32], xlabel="SGD steps after the fork",
             ylabel=r"Change in test $R^2$ for B")

    styles = {"first": ("First-step extrapolation", INK, "-.", "d"),
              "scheduled": ("First order, given schedule", BLUE, "--", "s"),
              "quadratic": ("Second order, given schedule", RUST, "-", "o"),
              "zero": ("Zero change", TEAL, ":", "^")}
    for method, (label, color, line, marker) in styles.items():
        # Equal weights for each complete trajectory and its six readout cells.
        error = np.abs(predicted[method][:, HORIZONS] - actual[:, HORIZONS]).mean(axis=(0, 2, 3))
        if np.any(error <= 0):
            raise ValueError("A pooled error is zero; the logarithmic error axis needs revision")
        right.plot(HORIZONS, error, color=color, ls=line, marker=marker, lw=1.9, ms=4.8,
                   mfc="white" if method in ("scheduled", "zero") else color, label=label)
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(HORIZONS)
    right.xaxis.set_major_formatter(ScalarFormatter())
    right.set(xlabel="Forecast horizon (SGD steps)", ylabel=r"Mean absolute error in $\Delta R^2$")

    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A9B4B8")
        ax.tick_params(colors=MUTED, length=3, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE1E3", linewidth=.65)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), frameon=False, ncol=2,
                  fontsize=8.4, columnspacing=1.0, handlelength=2.4, handletextpad=.55)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=ROOT / "results/depth_predictions.json")
    parser.add_argument("--observed", type=Path, default=ROOT / "results/depth_trajectories.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/depth_forecast.png")
    args = parser.parse_args()
    draw(args.forecast, args.observed, args.output)
