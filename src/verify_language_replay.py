"""Check the existing three Qwen runs against the release, on the reference setup."""

import json

import numpy as np

from project_paths import QWEN_RESULTS, QWEN_RUNS


def verify_run(name, reference_root, replay_root):
    reference = reference_root / name
    replay = replay_root / name
    if not (replay / "scores.npz").exists() or not (replay / "rows.json").exists():
        raise SystemExit(f"{replay}: run the notebook with rerun_model=True first.")
    rows = json.loads((reference / "rows.json").read_text(encoding="utf-8"))
    actual_rows = json.loads((replay / "rows.json").read_text(encoding="utf-8"))
    if actual_rows != rows:
        raise SystemExit(f"{name}: row identities, token metadata or recorded predictions differ.")

    with np.load(reference / "scores.npz", allow_pickle=False) as expected, \
         np.load(replay / "scores.npz", allow_pickle=False) as actual:
        if set(actual.files) != set(expected.files):
            raise SystemExit(f"{name}: archive fields differ.")
        for key in expected.files:
            left, right = expected[key], actual[key]
            numeric = np.issubdtype(left.dtype, np.inexact)
            if left.dtype != right.dtype or not np.array_equal(left, right, equal_nan=numeric):
                raise SystemExit(f"{name}/{key}: exact replay differs. Check device, precision and batch size.")
        print(f"{name}: {len(rows)} rows and {len(expected.files)} arrays match.")


if __name__ == "__main__":
    for run in ("single_position", "worked_examples", "four_position_edits"):
        verify_run(run, QWEN_RESULTS, QWEN_RUNS)
