"""Rank-four hidden repairs that give the same centered classifier scores."""

import numpy as np

from capacity_ridge import ridge_paths


def fit_score_lifts(train_h, train_clean, cal_h, cal_clean, Wc):
    """Return training means, shared left and score factors, and three hidden right factors.

    For a damaged row h, z = (h - mean_x) @ left is the direct score forecast's
    low-dimensional coordinate. Each hidden repair is h + mean_d + z @ hidden_right.
    The calibration images supply paired hidden targets; none of the lifts uses labels.
    """
    train_h, train_clean, cal_h, cal_clean, head = (
        np.asarray(a, dtype=np.float64) for a in (train_h, train_clean, cal_h, cal_clean, Wc)
    )
    if train_h.ndim != 2 or cal_h.ndim != 2 or head.ndim != 2:
        raise ValueError("Hidden features and classifier weights must be matrices")
    if train_h.shape != train_clean.shape or cal_h.shape != cal_clean.shape:
        raise ValueError("Each clean target must match its damaged feature panel")
    if cal_h.shape[1] != train_h.shape[1] or head.shape[1] != train_h.shape[1]:
        raise ValueError("All hidden dimensions must agree")
    if min(*train_h.shape, *cal_h.shape, head.shape[0]) < 1:
        raise ValueError("The panels and classifier must be nonempty")

    # Subtracting the common class weight centers the scores of each image.
    head = head - head.mean(axis=0)
    mean_x = train_h.mean(axis=0)
    train_d = train_clean - train_h
    mean_d = train_d.mean(axis=0)
    target_scores = (train_d - mean_d) @ head.T
    _, (left, score_right) = ridge_paths(train_h - mean_x, target_scores, [1.0], rank=4)[1.0]

    # The minimum-norm lift is score_right @ pinv(head.T). The same SVD gives
    # an orthonormal basis for the hidden directions visible to the classifier.
    u, s, vt = np.linalg.svd(head, full_matrices=False)
    keep = s > np.finfo(head.dtype).eps * max(head.shape) * s[0]
    visible_basis = vt[keep]
    visible = ((score_right @ u[:, keep]) / s[keep]) @ visible_basis

    def null_part(rows):
        return rows - (rows @ visible_basis.T) @ visible_basis

    cal_d = cal_clean - cal_h - mean_d
    hidden_target = null_part(cal_d)
    coordinates = {
        "target_lift": (cal_d @ head.T) @ score_right.T,
        "forecast_lift": (cal_h - mean_x) @ left,
    }
    hidden_rights = {"visible": visible}
    for name, z in coordinates.items():
        null_right = np.linalg.lstsq(z, hidden_target, rcond=None)[0]
        hidden_rights[name] = visible + null_part(null_right)

    return mean_x, mean_d, left, score_right, hidden_rights
