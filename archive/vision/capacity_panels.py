"""Independent CIFAR-10 evaluation panels and exact-pixel overlap checks."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from comparison_panels import _encoder_parts, _training_images
from geometry_data import _used_ids_through_task_value, middle_maps, tail_vectors


def _extract_unseen_panel(data_root, study_dir, count, seed, expected_digest, later_train_ids=(),
                          include_chroma=False):
    train = _training_images(data_root)
    test = CIFAR10(train.root, train=False, download=False)
    labels = np.asarray(train.targets, dtype=np.int64)
    study_dir = Path(study_dir)
    past_train, past_test = _used_ids_through_task_value(study_dir)
    records = [
        ("upstream_objective.npz", ("fit_ids",), ("test_ids",)),
        ("input_filter.npz", ("cal_ids",), ("test_ids",)),
        ("joint_ridge.npz", ("ids",), ()),
        ("paired_ridge.npz", ("fit_ids", "cal_ids", "test_ids"), ()),
    ]
    records.extend((filename, fields, ()) for filename, fields in later_train_ids)
    for filename, train_fields, test_fields in records:
        with np.load(study_dir / filename, allow_pickle=False) as record:
            for field in train_fields:
                past_train = np.union1d(past_train, record[field])
            for field in test_fields:
                past_test = np.union1d(past_test, record[field])

    pool = np.setdiff1d(np.arange(len(train)), past_train)
    rng = np.random.default_rng(seed)
    parts = [rng.choice(pool[labels[pool] == k], count, replace=False) for k in range(10)]
    ids = rng.permutation(np.concatenate(parts))
    np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [count] * 10)
    assert not np.intersect1d(ids, past_train).size
    assert sha256(ids.astype("<i8").tobytes()).hexdigest() == expected_digest

    def pixel_hashes(dataset, rows):
        return {sha256(dataset.data[i].tobytes()).digest() for i in rows}

    chosen = pixel_hashes(train, ids)
    assert len(chosen) == len(ids)
    assert chosen.isdisjoint(pixel_hashes(train, past_train))
    assert chosen.isdisjoint(pixel_hashes(test, past_test))
    front, tail = _encoder_parts()
    panel = {"ids": ids, "labels": labels[ids]}
    if include_chroma:
        rgb_mean = train.data[ids].mean(axis=(1, 2), dtype=np.float64)
        panel["chroma"] = (rgb_mean[:, 0] - rgb_mean[:, 2]) / 255
    for view in ("clean", "gray_blur", "blur"):
        maps = middle_maps(front, train, ids, view)
        panel[view] = tail_vectors(tail, maps).numpy()
    return panel


def extract_capacity_panel(data_root=None, study_dir=Path("study")):
    """Extract the 1,200 held-out images used to evaluate direction selection."""
    return _extract_unseen_panel(data_root, study_dir, 120, 8641,
                                 "3c471791a9219d765223960bfd403d836f700e4850c1ec81903a41c1ec50e000")


def extract_lift_panel(data_root=None, study_dir=Path("study")):
    """Extract the 1,000 subsequent held-out images with their raw red–blue targets."""
    return _extract_unseen_panel(
        data_root, study_dir, 100, 8651,
        "ef923efdc0ae42c61af9f3e5a2580ff91e26a7cb412d83e35aace9f00174218c",
        later_train_ids=[("reliable_directions.npz", ("ids",)),
                         ("reuse_readout.npz", ("probe_ids", "eval_ids"))],
        include_chroma=True,
    )
