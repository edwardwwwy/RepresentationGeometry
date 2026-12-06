"""Full and reduced-rank ridge coefficients for already centered data."""

import numpy as np


def _numerical_rank(singular_values, shape):
    if not singular_values.size:
        return 0
    tolerance = np.finfo(singular_values.dtype).eps * max(shape) * singular_values[0]
    return int(np.count_nonzero(singular_values > tolerance))


def ridge_paths(x_fit, y_fit, q_grid, rank=4):
    """Return {q: (full_coefficient, (left, right))} with rank(left @ right) <= rank.

    Each q multiplies the mean squared input singular value (including null
    input directions). The caller supplies centered training data and handles
    intercepts at prediction time. At q=0 the full fit is minimum norm.
    """
    x = np.asarray(x_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or min(*x.shape, *y.shape) < 1:
        raise ValueError("x_fit and y_fit must be nonempty matrices with matching rows")
    if not isinstance(rank, (int, np.integer)) or rank < 0:
        raise ValueError("rank must be a nonnegative integer")

    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    base_tau = (singular @ singular) / x.shape[1]
    input_rank = _numerical_rank(singular, x.shape)
    singular = singular[:input_rank]
    input_basis = vt[:input_rank].T
    response = u[:, :input_rank].T @ y

    paths = {}
    for q in q_grid:
        q = float(q)
        if not np.isfinite(q) or q < 0:
            raise ValueError("ridge scales must be finite and nonnegative")
        denom = np.sqrt(singular**2 + q * base_tau)
        target = (singular / denom)[:, None] * response
        full = input_basis @ (target / denom[:, None])
        # Truncate the ridge-weighted fitted response in output space.
        _, strength, directions = np.linalg.svd(target, full_matrices=False)
        retained = min(rank, _numerical_rank(strength, target.shape))
        right = directions[:retained]
        paths[q] = full, (full @ right.T, right)
    return paths
