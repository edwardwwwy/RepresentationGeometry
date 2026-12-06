"""Allocate four repair directions from out-of-fold predictions of task-weighted residuals."""

import numpy as np

from capacity_ridge import ridge_paths


METHODS = ("target_energy", "prediction_energy", "benefit", "joint_ridge", "calibrated_map", "direct")
Q_GRID = (0.0, 0.1, 1.0, 10.0, 100.0)


def _projection_space(moment):
    """Largest positive eigenspace, up to four dimensions."""
    eig, vec = np.linalg.eigh((moment + moment.T) / 2)
    tolerance = np.finfo(eig.dtype).eps * len(eig) * np.max(np.abs(eig))
    index = np.flatnonzero(eig > tolerance)[::-1][:4]
    return vec[:, index], eig[::-1]


def _select_directions(predicted, target):
    n = len(target)
    target_moment = target.T @ target / n
    error = target - predicted
    benefit = target_moment - error.T @ error / n
    moments = (target_moment, predicted.T @ predicted / n, benefit)
    spaces, reductions = {}, []
    for method, moment in zip(METHODS[:3], moments):
        basis, eigenvalues = _projection_space(moment)
        spaces[method] = basis
        # Confirm that the trace predicts the observed gain in summed error per image.
        residual = target - (predicted @ basis) @ basis.T
        improvement = (np.sum(target**2) - np.sum(residual**2)) / n
        trace = np.sum(basis * (benefit @ basis))
        np.testing.assert_allclose(trace, improvement, rtol=1e-9, atol=1e-10 * max(1, np.trace(target_moment)))
        reductions.append(improvement)

    # The last moment is the benefit matrix. Its positive leading eigenvalues
    # maximize the trace among orthogonal projectors of rank at most four.
    best = np.maximum(eigenvalues[:4], 0).sum()
    tolerance = 1e-10 * max(1, np.trace(target_moment))
    np.testing.assert_allclose(reductions[-1], best, atol=tolerance, rtol=1e-9)
    assert max(reductions) <= reductions[-1] + tolerance
    b, p = spaces["benefit"], spaces["prediction_energy"]
    pairs = min(b.shape[1], p.shape[1])
    overlap = np.sum((b.T @ p)**2) / pairs if pairs else np.nan
    diagnostics = {
        "projector_ranks": np.array([v.shape[1] for v in spaces.values()]),
        "oof_projector_gains": np.array(reductions),
        "benefit_eigenvalues": eigenvalues,
        "benefit_prediction_overlap": np.asarray(overlap),
    }
    return spaces, diagnostics


def fit_capacity_models(h, clean, Wc, R, fold_ids):
    """Return (mean_x, mean_d, models, diagnostics), fit only to supplied image pairs.

    For a new, centered input x, (x @ left) @ right gives the per-image correction.
    All right factors return hidden coordinates except 'direct', which returns centered
    score coordinates. R is the invertible factor of the task metric G = R @ R.T.
    """
    h, clean, Wc, R = (np.asarray(a, dtype=np.float64) for a in (h, clean, Wc, R))
    fold_ids = np.asarray(fold_ids)
    if h.ndim != 2 or clean.shape != h.shape or fold_ids.shape != (len(h),):
        raise ValueError("clean and damaged features must match with one fold ID per image")
    folds = np.unique(fold_ids)
    dim = h.shape[1]
    if len(folds) < 2 or R.shape != (dim, dim) or Wc.ndim != 2 or Wc.shape[1] != dim:
        raise ValueError("supply at least two folds and compatible readout and metric matrices")

    d = clean - h
    prediction, target = np.empty_like(h), np.empty_like(h)
    # Sufficient statistics for fitting one nonnegative gain per method and q.
    cross, power = np.zeros((2, len(Q_GRID))), np.zeros((2, len(Q_GRID)))
    target_power = np.zeros(2)
    for fold in folds:
        held = fold_ids == fold
        mx, md = h[~held].mean(0), d[~held].mean(0)
        train_x, held_x = h[~held] - mx, h[held] - mx
        train_d, held_d = d[~held] - md, d[held] - md
        for j, transform in enumerate((R, Wc.T)):
            train_y, held_y = train_d @ transform, held_d @ transform
            path = ridge_paths(train_x, train_y, Q_GRID)
            if j == 0:
                target[held] = held_y
                prediction[held] = held_x @ path[1.0][0]
            target_power[j] += np.sum(held_y**2)
            for k, q in enumerate(Q_GRID):
                left, right = path[q][1]
                update = (held_x @ left) @ right
                cross[j, k] += np.sum(update * held_y)
                power[j, k] += np.sum(update**2)

    gains = np.maximum(0, np.divide(cross, power, out=np.zeros_like(power), where=power > 0))
    elements = len(h) * np.array([dim, Wc.shape[0]])
    losses = (target_power[:, None] - 2 * gains * cross + gains**2 * power) / elements[:, None]
    best = np.argmin(losses, axis=1)
    best_q = np.asarray(Q_GRID)[best]
    best_gain = gains[np.arange(2), best]

    mx, md = h.mean(0), d.mean(0)
    x, centered_d = h - mx, d - md
    joint_path = ridge_paths(x, centered_d @ R, np.unique([1.0, best_q[0]]))
    base = joint_path[1.0][0]
    spaces, diagnostics = _select_directions(prediction, target)
    def hidden_right(weighted):
        return np.linalg.solve(R.T, weighted.T).T

    models = {name: (base @ basis, hidden_right(basis.T)) for name, basis in spaces.items()}
    left, right = joint_path[best_q[0]][1]
    models["joint_ridge"] = (best_gain[0] * left, hidden_right(right))
    # A general rank-four map of the same out-of-fold predictions; no intercept.
    left, right = ridge_paths(prediction, target, [1.0])[1.0][1]
    models["calibrated_map"] = (base @ left, hidden_right(right))
    left, right = ridge_paths(x, centered_d @ Wc.T, [best_q[1]])[best_q[1]][1]
    models["direct"] = (best_gain[1] * left, right)
    diagnostics.update(q_grid=np.asarray(Q_GRID), cv_selected_q=best_q, cv_selected_gain=best_gain,
                       cv_gains=gains, cv_losses=losses)
    return mx, md, models, diagnostics
