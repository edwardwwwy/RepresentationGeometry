"""Choose checkpoints on validation data and estimate paired image uncertainty."""

import numpy as np


def select_checkpoints(histories):
    """Select one checkpoint per method family from a single seed's validation runs."""
    families = {name: (name,) for name in ("head", "free", "safe", "sham", "post")}
    families["lwf"] = ("lwf03", "lwf3")
    floor = max(float(entry["iou"]) for entry in histories["free"]) - 0.01
    selected = {}
    for family, arms in families.items():
        candidates = []
        for arm in arms:
            for entry in histories[arm]:
                iou, ce = float(entry["iou"]), float(entry["old_ce"])
                if not np.isfinite(iou) or not np.isfinite(ce):
                    raise ValueError(f"Nonfinite validation metric in {arm}")
                candidates.append({"arm": arm, "epoch": int(entry["epoch"]),
                                   "val_iou": iou, "val_ce": ce})

        eligible = [row for row in candidates if row["val_iou"] >= floor]

        def priority(row):
            ce, negative_iou = round(row["val_ce"], 7), -row["val_iou"]
            scores = (ce, negative_iou) if eligible else (negative_iou, ce)
            # The smaller distillation weight comes first only after the epoch tie.
            return (*scores, row["epoch"], arms.index(row["arm"]))

        choice = min(eligible or candidates, key=priority)
        selected[family] = {**choice, "eligible": bool(eligible), "floor": floor}
    return selected


def stratified_ci(differences, breeds, seed=9140, draws=4000):
    """Percentile interval for a paired mean, conditional on the observed training seeds.

    Each column must refer to the same test image across seeds. Averaging the seeds
    first is equivalent to using one shared resampled image index in every seed.
    Each breed contributes its original image count to every bootstrap sample.
    """
    differences = np.asarray(differences, dtype=np.float64)
    breeds = np.asarray(breeds)
    if differences.ndim not in (1, 2) or differences.size == 0 or not np.isfinite(differences).all():
        raise ValueError("Supply finite paired differences with shape (images,) or (seeds, images)")
    if breeds.ndim != 1 or differences.shape[-1] != len(breeds) or draws < 1:
        raise ValueError("Supply one breed per image and at least one bootstrap draw")
    by_image = differences.mean(axis=0) if differences.ndim == 2 else differences
    totals = np.zeros(draws)
    rng = np.random.default_rng(seed)
    for breed in np.unique(breeds):
        values = by_image[breeds == breed]
        samples = rng.integers(len(values), size=(draws, len(values)))
        totals += values[samples].sum(axis=1)
    lower, upper = np.quantile(totals / len(by_image), [0.025, 0.975])
    return float(by_image.mean()), float(lower), float(upper)
