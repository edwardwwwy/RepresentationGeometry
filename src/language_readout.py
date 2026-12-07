"""Read the released prompt-level results and evaluate their paired log-odds changes."""

import json
from pathlib import Path

import numpy as np

from project_paths import QWEN_RESULTS


def read_run(folder, root=QWEN_RESULTS):
    path = Path(root) / folder
    rows = json.loads((path / "rows.json").read_text(encoding="utf-8"))
    with np.load(path / "scores.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    return rows, arrays


def fields(rows, key):
    return np.array([row[key] for row in rows])


def signed_gains(rows, arrays):
    """Increase in log odds of the opposite question's answer, relative to clean."""
    margins = dict(zip(arrays["arms"], arrays["margin"].astype(float), strict=True))
    sign = np.where(fields(rows, "ask_high"), -1.0, 1.0)
    return {arm: sign * (margin - margins["clean"]) for arm, margin in margins.items()}


def panel_result(rows, a, key):
    """Summarize one held-out panel of the single-position experiments."""
    use = fields(rows, "panel") == key
    pair = fields(rows, "pair")[use]
    ask = fields(rows, "ask_high")[use]
    sign = np.where(ask, 1, -1)
    raw = dict(zip(a["arms"], a["margin"].astype(float), strict=True))
    baseline = raw["clean"][use]
    clean = sign * baseline
    gains = signed_gains(rows, a)
    write = gains["height"][use]
    nulls = np.stack([gains[f"null{i}"][use] for i in range(4)])
    compared = write - nulls.mean(axis=0)
    wins = sum(compared[pair == name].mean() > 0 for name in np.unique(pair))
    opposite = raw["clean"][a["opposite"][use]]
    ids_hi, ids_lo = fields(rows, "high_id")[use], fields(rows, "low_id")[use]
    raw_top = a["top_id"][a["arms"].tolist().index("clean"), use]
    second = np.where(fields(rows, "fact_high")[use], ids_lo, ids_hi)
    right = int((clean > 0).sum())
    signed = [write[ask].mean(), write[~ask].mean()]
    return dict(
        n=len(clean), right=right, ties=int((clean == 0).sum()),
        flips=int(((clean > 0) & (sign * raw["height"][use] < 0)).sum()),
        both=int(((baseline > 0) & (opposite < 0) & ask).sum()), facts=int(ask.sum()),
        second=int((raw_top == second).sum()), full_ok=int((raw_top == np.where(ask, ids_hi, ids_lo)).sum()),
        direct=(-sign * (opposite - baseline)).mean(), write=write.mean(), null=nulls.mean(),
        patch=gains["paired"][use].mean(), wins=wins, signed=signed,
        passes=(right / len(clean) >= 0.75 and wins >= 10 and min(signed) > 0),
    )
