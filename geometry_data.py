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


VALUE_SPLIT_HASHES = {
    "cal": "6a5f2e2e2c447b81f05b1736b1a61354d3e1a209bd07cf40882561a06ef5cc39",
    "fit": "339c8c55dfeebd9512b1646d84def53cf4ab9892abebbcfcd26ef0639e8548b1",
    "test": "6d4c917738fc3b86bf652dda817540e1dae27c1beaf55c6c999300e137821419",
}


def _binary_used_ids(study_dir):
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
    return old_train, np.unique(np.concatenate(old_test_parts))


def _stratified_splits(raw_train, raw_test, used_ids, train_counts, seeds, hashes):
    train_labels = np.asarray(raw_train.targets)
    test_labels = np.asarray(raw_test.targets)
    old_train, old_test = used_ids
    rng = np.random.default_rng(seeds[0])
    train_parts = {name: [] for name in train_counts}
    for label in range(10):
        candidates = np.setdiff1d(np.flatnonzero(train_labels == label), old_train)
        order = rng.permutation(candidates)
        start = 0
        for name, count in train_counts.items():
            train_parts[name].append(order[start:start + count])
            start += count
    splits = {name: rng.permutation(np.concatenate(parts)) for name, parts in train_parts.items()}

    rng = np.random.default_rng(seeds[1])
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
    for name, count in {**train_counts, "test": 100}.items():
        ids = splits[name]
        labels = test_labels if name == "test" else train_labels
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [count] * 10)
        assert sha256(ids.astype("<i8").tobytes()).hexdigest() == hashes[name], name
    return splits


def make_splits(raw_train, raw_test, study_dir=Path("study")):
    """Return disjoint, class-balanced indices for the original crossover experiment."""
    return _stratified_splits(
        raw_train, raw_test, _binary_used_ids(Path(study_dir)),
        {"head": 250, "axes": 60, "fit": 160}, (4581, 2381), SPLIT_HASHES,
    )


def make_value_splits(raw_train, raw_test, study_dir=Path("study")):
    """Draw fresh calibration, adapter-fit and test images after both previous experiments."""
    study_dir = Path(study_dir)
    old_train, old_test = _binary_used_ids(study_dir)
    with np.load(study_dir / "subspace_crossover.npz", allow_pickle=False) as run:
        old_train = np.concatenate([old_train, run["head_ids"], run["axes_ids"], run["fit_ids"]])
        old_test = np.concatenate([old_test, run["test_ids"]])
    return _stratified_splits(
        raw_train, raw_test, (old_train, old_test),
        {"cal": 60, "fit": 160}, (8107, 8108), VALUE_SPLIT_HASHES,
    )


def view_batch(raw, ids, condition):
    """Transform a batch at 32×32, resize to 64×64, then apply ImageNet normalization."""
    rgb = torch.from_numpy(raw.data[np.asarray(ids, dtype=np.int64)]).permute(0, 3, 1, 2)
    rgb = rgb.float().div_(255)
    if condition not in ("clean", "gray", "blur", "gray_blur"):
        raise ValueError(f"Unknown image condition {condition!r}")
    if condition in ("gray", "gray_blur"):
        weights = rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (rgb * weights).sum(dim=1, keepdim=True)
        rgb = gray.expand(-1, 3, -1, -1)
    if condition in ("blur", "gray_blur"):
        rgb = F.avg_pool2d(F.pad(rgb, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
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


def _used_ids_through_task_value(study_dir):
    used_train, used_test = _binary_used_ids(study_dir)
    for filename, train_fields in [
        ("subspace_crossover.npz", ("head_ids", "axes_ids", "fit_ids")),
        ("task_value.npz", ("cal_ids", "fit_ids")),
    ]:
        with np.load(study_dir / filename, allow_pickle=False) as run:
            used_train = np.concatenate([used_train, *(run[key] for key in train_fields)])
            used_test = np.concatenate([used_test, run["test_ids"]])
    return used_train, used_test


def make_objective_splits(raw_train, raw_test, study_dir=Path("study")):
    """Return fresh fit and test indices for the upstream-objective pilot."""
    used_train, used_test = _used_ids_through_task_value(Path(study_dir))

    splits = {}
    for name, dataset, used, count, seed, digest in [
        ("fit", raw_train, used_train, 100, 61101,
         "d096bd78e239e7009b09e624802448a044ce1f71a800859b4844987f334a5dea"),
        ("test", raw_test, used_test, 80, 61102,
         "8cc7a3399d4606476ea4a7180dd077d46976a123f8db69637f0c8e02a3c0adab"),
    ]:
        labels = np.asarray(dataset.targets)
        rng = np.random.default_rng(seed)
        parts = []
        for label in range(10):
            pool = np.setdiff1d(np.flatnonzero(labels == label), used)
            if name == "fit":
                parts.append(rng.permutation(pool)[:count])
            else:
                parts.append(rng.choice(pool, count, replace=False))
        indices = rng.permutation(np.concatenate(parts))
        assert len(np.unique(indices)) == len(indices) and not np.intersect1d(indices, used).size
        np.testing.assert_array_equal(np.bincount(labels[indices], minlength=10), [count] * 10)
        assert sha256(indices.astype("<i8").tobytes()).hexdigest() == digest, name
        splits[name] = indices
    return splits


def feature_filter_panels(raw_train, raw_test, front, tail, study_dir=Path("study")):
    """Extract paired pooled features for calibration (train) and evaluation (test).

    Both class-balanced panels exclude every earlier panel in their respective
    official CIFAR-10 partition. Pass the frozen CPU front and tail from the pilot.
    """
    study_dir = Path(study_dir)
    used_train, used_test = _used_ids_through_task_value(study_dir)
    with np.load(study_dir / "upstream_objective.npz", allow_pickle=False) as previous:
        used_train = np.union1d(used_train, previous["fit_ids"])
        used_test = np.union1d(used_test, previous["test_ids"])

    panels = {}
    for name, dataset, used, count, seed, digest in [
        ("cal", raw_train, used_train, 100, 6842,
         "81bcca2c5deb31e9690efa11206884350e863d7df7d3376675ff4a7e303a5007"),
        ("test", raw_test, used_test, 45, 6841,
         "e85082f3da37ec067f192e25525ef4eea722261762ebb3f2fa841267b09876b8"),
    ]:
        labels = np.asarray(dataset.targets)
        pool = np.setdiff1d(np.arange(len(labels)), used)
        rng = np.random.default_rng(seed)
        parts = [rng.choice(pool[labels[pool] == label], count, replace=False)
                 for label in range(10)]
        ids = rng.permutation(np.concatenate(parts))
        assert not np.intersect1d(ids, used).size and np.unique(ids).size == len(ids)
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [count] * 10)
        assert sha256(ids.astype("<i8").tobytes()).hexdigest() == digest, name
        panels[f"{name}_ids"] = ids
        panels[f"{name}_labels"] = labels[ids]
        for view, condition in [("clean", "clean"), ("damaged", "gray_blur")]:
            maps = middle_maps(front, dataset, ids, condition)
            panels[f"{name}_{view}"] = tail_vectors(tail, maps).numpy()
    return panels
