"""CIFAR-10 splits and image views for the task-subspace experiment."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


SPLIT_HASHES = {
    "head": "6036a601a7bd50c06779725ce18ff8d862eb6bc583d3bb76a5d58edd752070b4",
    "axes": "ca951e83f1eb3d43e4e613e2d14d1ef32c4a01c61634247fffce6b36d19a52b9",
    "fit": "452065f694a48a613135dbf73bc4e25b68f28af9f06bc3888b553c488dfcb8d3",
    "test": "89ee327f0986424512377eab71e222c5ec1f937b855a65a29e4ed2a567e82522",
}


def make_splits(raw_train, raw_test, study_dir=Path("study")):
    """Return disjoint, class-balanced indices within the two official CIFAR-10 splits."""
    study_dir = Path(study_dir)
    train_labels = np.asarray(raw_train.targets)
    test_labels = np.asarray(raw_test.targets)
    with np.load(study_dir / "animal_vehicle_pair.npz", allow_pickle=False) as run:
        old_train = np.union1d(run["train_indices"], run["val_indices"])
        old_test_parts = [run["test_indices"]]
    for file_name, field in [
        ("head_swap_holdout.npz", "test_indices"),
        ("fixed_head_scope.npz", "test_indices"),
        ("threshold_control.npz", "new_ids"),
    ]:
        with np.load(study_dir / file_name, allow_pickle=False) as run:
            old_test_parts.append(run[field])
    old_test = np.unique(np.concatenate(old_test_parts))

    rng = np.random.default_rng(4581)
    train_parts = {"head": [], "axes": [], "fit": []}
    for label in range(10):
        candidates = np.setdiff1d(np.flatnonzero(train_labels == label), old_train)
        order = rng.permutation(candidates)
        train_parts["head"].append(order[:250])
        train_parts["axes"].append(order[250:310])
        train_parts["fit"].append(order[310:470])
    splits = {name: rng.permutation(np.concatenate(parts)) for name, parts in train_parts.items()}

    rng = np.random.default_rng(2381)
    test_parts = []
    for label in range(10):
        candidates = np.setdiff1d(np.flatnonzero(test_labels == label), old_test)
        test_parts.append(rng.choice(candidates, 100, replace=False))
    splits["test"] = rng.permutation(np.concatenate(test_parts))

    train_ids = np.concatenate([splits[name] for name in train_parts])
    assert len(np.unique(train_ids)) == len(train_ids)
    assert not np.intersect1d(train_ids, old_train).size
    assert len(np.unique(splits["test"])) == len(splits["test"])
    assert not np.intersect1d(splits["test"], old_test).size
    for name, count in {"head": 250, "axes": 60, "fit": 160, "test": 100}.items():
        ids = splits[name]
        labels = test_labels if name == "test" else train_labels
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [count] * 10)
        assert sha256(ids.astype("<i8").tobytes()).hexdigest() == SPLIT_HASHES[name], name
    return splits


def view_batch(raw, ids, condition):
    """Transform a batch at 32×32, resize to 64×64, then apply ImageNet normalization."""
    rgb = torch.from_numpy(raw.data[np.asarray(ids, dtype=np.int64)]).permute(0, 3, 1, 2)
    rgb = rgb.float().div_(255)
    if condition == "gray":
        weights = rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (rgb * weights).sum(dim=1, keepdim=True)
        rgb = gray.expand(-1, 3, -1, -1)
    elif condition == "blur":
        rgb = F.avg_pool2d(F.pad(rgb, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    elif condition != "clean":
        raise ValueError(f"Unknown image condition {condition!r}; expected 'clean', 'gray' or 'blur'.")
    rgb = F.interpolate(rgb, size=(64, 64), mode="bilinear", align_corners=False, antialias=True)
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((rgb - mean) / std).contiguous()


@torch.no_grad()
def middle_maps(front, raw, ids, condition):
    """Apply the frozen CPU feature extractor in batches of 64, preserving image order."""
    batches = []
    for start in range(0, len(ids), 64):
        images = view_batch(raw, ids[start:start + 64], condition)
        batches.append(front(images).cpu())
    return torch.cat(batches)


@torch.no_grad()
def tail_vectors(tail, maps):
    """Apply the frozen network tail to cached feature maps in batches of 64."""
    return torch.cat([tail(batch).cpu() for batch in maps.split(64)])
