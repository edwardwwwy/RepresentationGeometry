"""Rebuild the independent CIFAR-10 panel for the capacity-allocation experiment."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from comparison_panels import _encoder_parts, _training_images
from geometry_data import _used_ids_through_task_value, middle_maps, tail_vectors


def extract_capacity_panel(data_root=None, study_dir=Path("study")):
    """Extract three paired views of 1,200 previously unused official train images."""
    study_dir = Path(study_dir)
    train = _training_images(data_root)
    test = CIFAR10(train.root, train=False, download=False)
    labels = np.asarray(train.targets, dtype=np.int64)
    past_train, past_test = _used_ids_through_task_value(study_dir)
    # The two ridge experiments used official training rows for their holdouts.
    for filename, train_fields, test_fields in [
        ("upstream_objective.npz", ("fit_ids",), ("test_ids",)),
        ("input_filter.npz", ("cal_ids",), ("test_ids",)),
        ("joint_ridge.npz", ("ids",), ()),
        ("paired_ridge.npz", ("fit_ids", "cal_ids", "test_ids"), ()),
    ]:
        with np.load(study_dir / filename, allow_pickle=False) as record:
            for field in train_fields:
                past_train = np.union1d(past_train, record[field])
            for field in test_fields:
                past_test = np.union1d(past_test, record[field])

    pool = np.setdiff1d(np.arange(len(train)), past_train)
    rng = np.random.default_rng(8641)
    parts = [rng.choice(pool[labels[pool] == k], 120, replace=False) for k in range(10)]
    ids = rng.permutation(np.concatenate(parts))
    np.testing.assert_array_equal(np.bincount(labels[ids], minlength=10), [120] * 10)
    assert not np.intersect1d(ids, past_train).size
    assert sha256(ids.astype("<i8").tobytes()).hexdigest() == (
        "3c471791a9219d765223960bfd403d836f700e4850c1ec81903a41c1ec50e000"
    )

    def pixel_hashes(dataset, rows):
        return {sha256(dataset.data[i].tobytes()).digest() for i in rows}

    chosen = pixel_hashes(train, ids)
    assert len(chosen) == len(ids)
    assert chosen.isdisjoint(pixel_hashes(train, past_train))
    assert chosen.isdisjoint(pixel_hashes(test, past_test))

    front, tail = _encoder_parts()
    panel = {"ids": ids, "labels": labels[ids]}
    for view in ("clean", "gray_blur", "blur"):
        panel[view] = tail_vectors(tail, middle_maps(front, train, ids, view)).numpy()
    return panel
