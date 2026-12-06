"""Rebuild the image panels for the post-V2 method and corruption comparisons."""

from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from geometry_data import _used_ids_through_task_value, middle_maps, tail_vectors


def _training_images(data_root):
    root = Path(data_root or os.environ.get("CIFAR10_ROOT", "data")).expanduser()
    if root.name == "cifar-10-batches-py":
        root = root.parent
    return CIFAR10(root, train=True, download=True)


def _used_through_v2(study_dir):
    study_dir = Path(study_dir)
    used, _ = _used_ids_through_task_value(study_dir)
    for filename, field in [("upstream_objective.npz", "fit_ids"), ("input_filter.npz", "cal_ids")]:
        with np.load(study_dir / filename, allow_pickle=False) as old:
            used = np.union1d(used, old[field])
    return used


def _comparison_ids(labels, used):
    pool = np.setdiff1d(np.arange(len(labels)), used)
    rng = np.random.default_rng(7853)
    parts = [rng.choice(pool[labels[pool] == label], 150, replace=False) for label in range(10)]
    ids = rng.permutation(np.concatenate(parts))
    assert np.unique(ids).size == len(ids) and not np.intersect1d(used, ids).size
    np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [150] * 10)
    digest = sha256(ids.astype("<i8").tobytes()).hexdigest()
    assert digest == "9eac5a03ce04005a8bf4e4c8aa40a240f4e154c35e35ecfc8216439c3dbe0ecf"
    return ids


def _encoder_parts():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().requires_grad_(False)
    layers = list(encoder.children())
    front = nn.Sequential(*layers[:7]).eval()
    tail = nn.Sequential(*layers[7:-1], nn.Flatten(1)).eval()
    return front, tail


def extract_comparison_panel(data_root=None, study_dir=Path("study")):
    """Extract paired clean and gray-blur features from 150 unused train rows per class."""
    train = _training_images(data_root)
    labels = np.asarray(train.targets, dtype=np.int64)
    ids = _comparison_ids(labels, _used_through_v2(study_dir))
    front, tail = _encoder_parts()
    panel = {"ids": ids, "labels": labels[ids]}
    for key, view in [("clean", "clean"), ("damaged", "gray_blur")]:
        panel[key] = tail_vectors(tail, middle_maps(front, train, ids, view)).numpy()
    return panel


def extract_paired_conditions(data_root=None, study_dir=Path("study")):
    """Extract clean, gray-blur and blur features on shared fit, calibration and test images."""
    train = _training_images(data_root)
    labels = np.asarray(train.targets, dtype=np.int64)
    used = _used_through_v2(study_dir)
    used = np.union1d(used, _comparison_ids(labels, used))
    pool = np.setdiff1d(np.arange(len(labels)), used)
    rng = np.random.default_rng(7855)
    orders = [rng.permutation(pool[labels[pool] == label]) for label in range(10)]
    splits = [
        ("fit", "c7a8cdfc24b905fc4eaa9a753a48dada0cc14e3bf5f8e52c257c9e2ef6dc7b6f"),
        ("cal", "0c6c9fef0214435f4c2ef5aea27610e4bef8bc927c4c98abe6e72f405988b1b4"),
        ("test", "876ec1ec1ae20857e75c163847663f1c36e176cf6200440ccbe843ecce14f626"),
    ]
    front, tail = _encoder_parts()
    panel = {}
    for i, (name, expected_digest) in enumerate(splits):
        parts = [order[100 * i:100 * (i + 1)] for order in orders]
        ids = rng.permutation(np.concatenate(parts))
        assert not np.intersect1d(used, ids).size and np.unique(ids).size == len(ids)
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [100] * 10)
        assert sha256(ids.astype("<i8").tobytes()).hexdigest() == expected_digest
        used = np.union1d(used, ids)
        panel[f"{name}_ids"] = ids
        panel[f"{name}_labels"] = labels[ids]
        for view in ("clean", "gray_blur", "blur"):
            maps = middle_maps(front, train, ids, view)
            panel[f"{name}_{view}"] = tail_vectors(tail, maps).numpy()
    return panel
