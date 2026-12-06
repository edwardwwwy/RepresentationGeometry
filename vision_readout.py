"""Read the archived vision interventions used in the language notebook follow-up."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


STUDY = Path(__file__).resolve().parent / "archive" / "vision" / "study"


def _image_cross_entropy(logits, labels):
    """Return one loss per image; logits end in (images, classes)."""
    z = logits.astype(np.float64)
    true_logits = z[..., np.arange(len(labels)), labels]
    return np.logaddexp.reduce(z, axis=-1) - true_logits


def resnet_repairs():
    """Compare displacement energy and paired clean-state repairs on the same test images."""
    with np.load(STUDY / "task_value.npz", allow_pickle=False) as run:
        coverage = run["test_energy"].sum(axis=-1) / run["test_total"].sum(axis=-1)[:, None]
        loss = _image_cross_entropy(run["test_patch_scores"], run["test_y"]).mean(axis=-1)
        # The first intervention arm is the damaged representation with no repair.
        ce_gain = loss[:, :1] - loss[:, 1:]
        return run["conditions"].tolist(), run["candidates"].tolist(), coverage, ce_gain


def plot_resnet_repairs(conditions, bases, coverage, ce_gain):
    labels = {"gray": "Grayscale", "blur": "Blur", "gray_blur": "Grayscale + blur"}
    styles = {"gray": ("#007673", "o"), "blur": ("#905477", "D")}
    y = np.arange(len(conditions))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.15), sharey=True, layout="constrained")
    for ax, values, title, unit in zip(
        axes, (coverage, ce_gain), ("How much is restored?", "What does the classifier gain?"),
        ("Fraction of displacement energy", "Reduction in mean cross-entropy (nats)"), strict=True
    ):
        ax.hlines(y, values.min(axis=1), values.max(axis=1), color="#b9c1c7", linewidth=2)
        for j, basis in enumerate(bases):
            color, marker = styles[basis]
            ax.scatter(values[:, j], y, s=54, marker=marker, color=color,
                       label=f"{labels[basis]} basis", zorder=3)
        ax.set(yticks=y, yticklabels=[labels[c] for c in conditions], ylim=(len(y)-0.5, -0.5),
               xlim=(0, values.max() * 1.12), xlabel=unit, title=title)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce2e5", linewidth=0.8)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=0)
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=2, frameon=False)
    return fig


def deit_interventions():
    """For each matched write, return its RMS and mean squared centered breed-logit change."""
    with np.load(STUDY / "pet_interference" / "scores.npz", allow_pickle=False) as run:
        reference = run["cal_rms_original"]
        metrics = {}
        for arm in ("original", "sham", "safe"):
            rms = run[f"cal_rms_{arm}"]
            np.testing.assert_allclose(rms, reference, rtol=2e-5, atol=0)
            metrics[arm] = (rms.mean(dtype=np.float64), run[f"cal_{arm}"].mean(dtype=np.float64))
        return metrics


def deit_task_scores():
    """Foreground IoU and true-breed cross-entropy on the separate official test panel."""
    with np.load(STUDY / "pet_interference" / "scores.npz", allow_pickle=False) as run:
        families = run["families"].tolist()
        iou = run["iou"].mean(axis=(0, 2), dtype=np.float64)
        ce = _image_cross_entropy(run["old_logits"], run["test_breeds"]).mean(axis=(0, 2))
        return {arm: (iou[families.index(arm)], ce[families.index(arm)])
                for arm in ("head", "free", "safe")}
