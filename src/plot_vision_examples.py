"""Rebuild the two example images from the first test item in each archived panel.

From the repository root, run `python src/plot_vision_examples.py` with the
environment in research_history/vision_models. Use --data-root for an existing
torchvision data directory, or --download to obtain the original CIFAR-10 and
Oxford-IIIT Pet datasets. The pet predictions are saved masks from the original run.

CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/
"""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from torchvision.datasets import CIFAR10

from project_paths import FIGURES, PROJECT_ROOT, VISION_ARCHIVE

sys.path.insert(0, str(VISION_ARCHIVE))
from geometry_data import VALUE_SPLIT_HASHES, view_batch
from pet_data import make_pet_panels


def display_rgb(tensor):
    """Undo ImageNet channel normalization, leaving the model's resize intact."""
    rgb = tensor.permute(1, 2, 0).numpy()
    rgb = rgb * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def image_row(images, titles):
    fig, axes = plt.subplots(1, len(images), figsize=(9.0, 2.7), layout="constrained")
    for ax, image, title in zip(axes, images, titles, strict=True):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    return fig


def cifar_views(root, download):
    test = CIFAR10(root, train=False, download=download)
    with np.load(VISION_ARCHIVE / "study" / "task_value.npz", allow_pickle=False) as run:
        ids = run["test_ids"]
        assert sha256(ids.astype("<i8").tobytes()).hexdigest() == VALUE_SPLIT_HASHES["test"]
        np.testing.assert_array_equal(np.asarray(test.targets)[ids], run["test_y"])
    index = int(ids[0])
    images = [display_rgb(view_batch(test, [index], condition)[0])
              for condition in ("clean", "gray", "blur", "gray_blur")]
    fig = image_row(images, ["Clean", "Grayscale", "Blur", "Grayscale + blur"])
    label = test.classes[test.targets[index]]
    source = f"CIFAR-10 official test[{index}], {label}; first task_value test ID."
    fig.savefig(FIGURES / "cifar10_input_views.png", dpi=150, bbox_inches="tight",
                metadata={"Description": source})
    plt.close(fig)
    print(source)


def pet_segmentation(root, download):
    panel = make_pet_panels(root, download=download)["test"]
    image, breed, mask, row = panel[0]
    truth = mask.numpy()
    # Show binary prediction masks as saved. The annotation also has an ignored boundary.
    colours = ["#edf2f2", "#007673", "#daa25a"]
    palette = np.array([matplotlib.colors.to_rgb(c) for c in colours])
    images = [display_rgb(image), palette[np.where(truth == 255, 2, truth)]]
    titles = ["Input photograph", "Foreground annotation"]
    with np.load(VISION_ARCHIVE / "study" / "pet_interference" / "scores.npz", allow_pickle=False) as run:
        np.testing.assert_array_equal(panel.image_names, run["test_ids"])
        assert row == run["test_rows"][0] and breed == run["test_breeds"][0]
        np.testing.assert_array_equal(truth, run["example_truth"])
        seed = int(run["seeds"][0])
        for arm, label in (("head", "Head only"), ("free", "Unrestricted adapter")):
            prediction = run["example_" + arm]
            valid_prediction = prediction & (truth != 255)
            target = truth == 1
            iou = (valid_prediction & target).sum() / (valid_prediction | target).sum()
            arm_index = run["families"].tolist().index(arm)
            np.testing.assert_allclose(iou, run["iou"][0, arm_index, 0], atol=3e-8, rtol=0)
            images.append(palette[prediction.astype(int)])
            titles.append(f"{label}\nIoU {iou:.4f}")
    fig = image_row(images, titles)
    labels = ["Background", "Pet", "Unscored border in annotation"]
    fig.legend(handles=[Patch(color=c, label=label) for c, label in zip(colours, labels)],
               loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    source = f"Oxford-IIIT Pet official test[{row}], {panel.image_names[0]}; first test image, seed {seed}."
    fig.savefig(FIGURES / "oxford_pet_segmentation.png", dpi=150, bbox_inches="tight",
                metadata={"Description": source})
    plt.close(fig)
    print(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    cifar_views(args.data_root, args.download)
    pet_segmentation(args.data_root, args.download)
