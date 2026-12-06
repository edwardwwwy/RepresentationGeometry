"""Compare the exact fixed-budget frontier to its local expansion and a mirror pair."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, linprog


SEED = 381588
RANK = 3
RELATIVE_DEFICITS = (0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001)


def projected_trace(matrix, frame):
    return float(np.sum(frame * (matrix @ frame)))


def fixed_budget_maximum(budget_matrix, response_matrix, rank, budget):
    """Solve the spectral dual. Used for generic, gapped interior solutions.

    At a smooth optimum the top-r eigenspace of T + alpha*S has budget b.
    This gives a primal projector and a dual upper bound from the same solve.
    The optimum search never uses a predicted small-deficit coefficient.
    """
    def solution(alpha):
        values, basis = np.linalg.eigh(response_matrix + alpha * budget_matrix)
        frame = basis[:, -rank:]
        residual = projected_trace(budget_matrix, frame) - budget
        return residual, frame, values[-rank:].sum() - alpha * budget

    bound = 1.0
    for _ in range(60):
        if solution(-bound)[0] <= 0 <= solution(bound)[0]:
            break
        bound *= 2
    else:
        raise RuntimeError("The budget did not bracket an interior solution.")
    alpha = brentq(lambda a: solution(a)[0], -bound, bound, xtol=1e-12, rtol=1e-13)
    residual, frame, dual = solution(alpha)
    primal = projected_trace(response_matrix, frame)
    # A kink can defeat a derivative-root solve. Reject non-feasible witnesses.
    if abs(residual) > 1e-9 or abs(primal - dual) > 2e-7:
        raise ArithmeticError("A feasible primal/dual certificate was not obtained.")
    return dict(response=primal, dual=float(dual), multiplier=float(alpha),
                budget_residual=residual, certificate_gap=float(abs(primal - dual)))


def one_gap_case(rotation, response_matrix, gap):
    spectrum = np.array([5, 4, 3, 3 - gap, 1.35, 0.90, 0.51, 0.25])
    budget_matrix = (rotation * spectrum) @ rotation.T
    top = rotation[:, :RANK]
    complement = rotation[:, RANK:]
    best_budget = projected_trace(budget_matrix, top)
    cross = complement.T @ response_matrix @ top
    costs = spectrum[:RANK][None, :] - spectrum[RANK:][:, None]
    coefficient = float(np.sum(cross**2 / costs))
    left, _, right_t = np.linalg.svd(cross, full_matrices=False)
    partner = complement @ (left @ right_t)
    mirror_cost = best_budget - projected_trace(budget_matrix, partner)
    rows = []
    for relative in RELATIVE_DEFICITS:
        deficit = gap * relative
        budget = best_budget - deficit
        high = fixed_budget_maximum(budget_matrix, response_matrix, RANK, budget)
        neg_low = fixed_budget_maximum(budget_matrix, -response_matrix, RANK, budget)
        width = high["response"] + neg_low["response"]
        sin_theta = np.sqrt(deficit / mirror_cost)
        cos_theta = np.sqrt(1 - sin_theta**2)
        plus = cos_theta * top + sin_theta * partner
        minus = cos_theta * top - sin_theta * partner
        mirror_width = (projected_trace(response_matrix, plus)
                        - projected_trace(response_matrix, minus))
        mirror_budget_residual = max(abs(projected_trace(budget_matrix, f) - budget)
                                     for f in (plus, minus))
        if mirror_width > width + 2e-7 or mirror_budget_residual > 1e-10:
            raise AssertionError("The mirror pair exceeded the certified frontier or budget.")
        rows.append(dict(deficit=deficit, target_budget=budget, upper=high,
                         upper_for_negative_response=neg_low, frontier_width=width,
                         sqrt_width_ratio=width / (4 * np.sqrt(coefficient * deficit)),
                         mirror_width=mirror_width, mirror_share=mirror_width / width,
                         mirror_budget_residual=mirror_budget_residual))
    log_slope = np.polyfit(np.log([row["deficit"] for row in rows[-3:]]),
                           np.log([row["frontier_width"] for row in rows[-3:]]), 1)[0]
    if abs(rows[-1]["sqrt_width_ratio"] - 1) > 0.005 or abs(log_slope - 0.5) > 0.01:
        raise AssertionError("The exact small-deficit widths failed the asymptotic check.")
    return dict(cutoff_gap=gap, eigenvalues=spectrum.tolist(), coefficient=coefficient,
                log_slope_smallest_three=float(log_slope), measurements=rows)


def diagonal_control(spectrum, response, deficits):
    """For rank one, p_i = v_i^2 parametrizes all budgets and responses exactly."""
    constraints = np.vstack([np.ones_like(spectrum), spectrum])
    rows = []
    for deficit in deficits:
        budget = max(spectrum) - deficit
        bounds = []
        for sign in (1, -1):
            solve = linprog(sign * np.asarray(response), A_eq=constraints,
                            b_eq=[1, budget], bounds=(0, 1), method="highs")
            if not solve.success:
                raise RuntimeError(solve.message)
            frame = np.sqrt(np.maximum(solve.x, 0))
            attained_budget = float(np.dot(spectrum, frame**2))
            if abs(attained_budget - budget) > 1e-9:
                raise AssertionError("The full-space rank-one witness missed its budget.")
            bounds.append(float(np.dot(response, frame**2)))
        low, high = bounds
        rows.append(dict(deficit=deficit, target_budget=budget, minimum=low,
                         maximum=high, width=high - low))
    return dict(budget_spectrum=spectrum, response_diagonal=response, measurements=rows)


def run():
    rng = np.random.default_rng(SEED)
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    raw = rng.normal(size=(8, 8))
    local_response = (raw + raw.T) / 2
    local_response[RANK - 1, RANK] += 0.7
    local_response[RANK, RANK - 1] += 0.7
    response_matrix = rotation @ local_response @ rotation.T
    cases = [one_gap_case(rotation, response_matrix, g) for g in (1.25, 0.2, 0.025)]
    zero = diagonal_control([3, 2, 1], [1, -1, 1], [0, 0.001, 0.01, 0.1, 1])
    tied = diagonal_control([3, 3, 1], [2, -1, 0], [0, 0.001, 0.01, 0.1])
    for row in zero["measurements"]:
        np.testing.assert_allclose(row["width"], 2 * row["deficit"], atol=1e-10)
    for row in tied["measurements"]:
        np.testing.assert_allclose(row["width"], 3 - 1.5 * row["deficit"], atol=1e-10)
    return dict(seed=SEED, numpy_version=np.__version__, scipy_version=scipy.__version__,
                dense_dimensions=[8, RANK], response_in_budget_eigenbasis=local_response.tolist(),
                dense_cases=cases, zero_cross_block=zero, tied_cutoff=tied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_path = Path(__file__).resolve().parents[1] / "results" / "frontier_check.json"
    parser.add_argument("--output", type=Path, default=default_path)
    destination = parser.parse_args().output
    result = run()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for case in result["dense_cases"]:
        row = case["measurements"][-1]
        print(f"gap={case['cutoff_gap']:.3g}  slope={case['log_slope_smallest_three']:.6f}  "
              f"sqrt ratio={row['sqrt_width_ratio']:.8f}  mirror share={row['mirror_share']:.4f}")
    print(f"Saved {destination}")
