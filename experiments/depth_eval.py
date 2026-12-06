"""Score depth and duration forecasts on a 32-step window of probe R² changes.

Axis order is time, then layer (shallowest first), then factor (A, B). For each
cell the endpoint is its first run of at least three values at or below −0.002.
Duration counts consecutive observed steps, including the onset. A run reaching
step 32 is right-censored; shorter late runs do not meet the endpoint.
"""

import numpy as np


STEPS = 32
LAYERS = 3
FACTORS = 2
THRESHOLD = -0.002
MIN_RUN = 3
HORIZONS = (1, 2, 4, 8, 16, 32)


def _trajectory(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (STEPS + 1, LAYERS, FACTORS):
        raise ValueError("Expected a [33, 3, 2] array of changes relative to step zero.")
    if not np.isfinite(values).all() or np.any(values[0] != 0):
        raise ValueError("Changes must be finite and the step-zero row must be zero.")
    return values


def _first_run(cell, layer, factor):
    record = {"layer": layer, "factor": factor, "onset": None, "duration": 0,
              "right_censored": False, "first_window_sum": None}
    below = cell <= THRESHOLD
    padded = np.r_[False, below, False].astype(int)
    transitions = np.diff(padded)
    for start, stop in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        if stop - start >= MIN_RUN:
            record.update(onset=int(start), duration=int(stop - start),
                          right_censored=bool(stop == len(cell)),
                          first_window_sum=float(cell[start:start + MIN_RUN].sum()))
            break
    return record


def score_events(deltas):
    """Compute the event endpoint from one trajectory; can be used before outcomes exist."""
    values = _trajectory(deltas)
    cells = [_first_run(values[:, layer, factor], layer, factor)
             for layer in range(LAYERS) for factor in range(FACTORS)]
    observed = [cell for cell in cells if cell["onset"] is not None]
    primary = min(observed, key=lambda cell: (cell["layer"], cell["onset"],
                  cell["first_window_sum"], cell["factor"]), default=None)
    return {"primary": primary, "cells": cells}


def _confusion(predicted, observed):
    p, o = np.asarray(predicted, dtype=bool), np.asarray(observed, dtype=bool)
    return {"tp": int(np.sum(p & o)), "fp": int(np.sum(p & ~o)),
            "fn": int(np.sum(~p & o)), "tn": int(np.sum(~p & ~o))}


def evaluate_run(forecast, observed):
    """Pair one prospectively fixed forecast with its eventual observed trajectory."""
    forecast, observed = _trajectory(forecast), _trajectory(observed)
    predicted_events, actual_events = score_events(forecast), score_events(observed)
    primary = predicted_events["primary"]
    same_cell = None
    if primary is not None:
        same_cell = actual_events["cells"][primary["layer"] * FACTORS + primary["factor"]]
    by_horizon = {}
    for step in HORIZONS:
        pred, actual = forecast[step], observed[step]
        error = pred - actual
        predicted_slope = pred - forecast[step - 1]
        actual_slope = actual - observed[step - 1]
        confirmed = [[c["onset"] is not None and c["onset"] + MIN_RUN - 1 <= step
                      for c in table["cells"]] for table in (predicted_events, actual_events)]
        by_horizon[str(step)] = {
            "mae": float(np.abs(error).mean()),
            "mse": float((error ** 2).mean()),
            "magnitude_mae": float(np.abs(np.abs(pred) - np.abs(actual)).mean()),
            "bias": float(error.mean()),
            "no_change_mae": float(np.abs(actual).mean()),
            "sign_accuracy": float((np.sign(pred) == np.sign(actual)).mean()),
            "no_change_sign_accuracy": float((actual == 0).mean()),
            "step_sign_accuracy": float((np.sign(predicted_slope) == np.sign(actual_slope)).mean()),
            "step_no_change_sign_accuracy": float((actual_slope == 0).mean()),
            "event_confusion": _confusion(*confirmed),
        }
    return {"forecast": predicted_events, "observed": actual_events,
            "predicted_cell_outcome": same_cell, "by_horizon": by_horizon}


def _mean(values):
    return float(np.mean(values)) if values else None


def aggregate(rows):
    """Pool complete paired runs, weighting each run and its six cells equally.

    Horizon event counts include only events confirmed by that time. Sign matches
    use negative, zero and positive signs with zero tolerance; step signs use
    change from the immediately preceding step. Duration errors compare the
    first runs truncated at 32, scoring absence as zero; onset errors compare
    only pairs where both recorded events exist. A missing forecast nominates
    no cell and is omitted from the nominated-cell error.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("At least one paired run is required.")
    pred = [r["forecast"]["primary"] for r in rows]
    actual = [r["observed"]["primary"] for r in rows]
    both = [(p, o) for p, o in zip(pred, actual) if p is not None and o is not None]
    located = sum(p["layer"] == o["layer"] and p["factor"] == o["factor"] for p, o in both)
    layer_hits = sum(p["layer"] == o["layer"] for p, o in both)
    no_event_hits = sum(p is None and o is None for p, o in zip(pred, actual))
    n_observed = sum(o is not None for o in actual)
    n_absent = len(rows) - n_observed
    nomination = [(p, r["predicted_cell_outcome"]) for p, r in zip(pred, rows) if p is not None]
    cells = [(p, o) for r in rows for p, o in zip(r["forecast"]["cells"], r["observed"]["cells"])]

    def duration_scores(pairs):
        matches = [(p, o) for p, o in pairs if p["onset"] is not None and o["onset"] is not None]
        return {"n": len(pairs), "both_events": len(matches),
                "predicted_right_censored": sum(p["right_censored"] for p, _ in pairs),
                "observed_right_censored": sum(o["right_censored"] for _, o in pairs),
                "truncated_duration_mae": _mean([abs(p["duration"] - o["duration"]) for p, o in pairs]),
                "no_change_duration_mae": _mean([o["duration"] for _, o in pairs]),
                "onset_mae_both_events": _mean([abs(p["onset"] - o["onset"]) for p, o in matches])}

    by_horizon = {}
    for step in HORIZONS:
        metrics = [row["by_horizon"][str(step)] for row in rows]
        averages = {name: _mean([m[name] for m in metrics]) for name in
                    ("mae", "magnitude_mae", "bias", "sign_accuracy", "no_change_mae",
                     "no_change_sign_accuracy", "step_sign_accuracy", "step_no_change_sign_accuracy")}
        averages["rmse"] = float(np.sqrt(_mean([m["mse"] for m in metrics])))
        averages["event_confusion"] = {k: sum(m["event_confusion"][k] for m in metrics)
                                       for k in ("tp", "fp", "fn", "tn")}
        by_horizon[str(step)] = averages
    return {"n_runs": len(rows), "n_cells": len(cells),
            "any_event_confusion": _confusion([p is not None for p in pred],
                                              [o is not None for o in actual]),
            "location": {"both_events": len(both), "correct_layer": layer_hits,
                         "correct_layer_and_factor": located, "correct_no_event": no_event_hits,
                         "predicted_event_runs": len(nomination), "observed_event_runs": n_observed,
                         "observed_no_event_runs": n_absent,
                         "forecast_coverage": len(nomination) / len(rows),
                         "coverage_given_observed_event": len(both) / n_observed if n_observed else None,
                         "exact_given_observed_event": located / n_observed if n_observed else None,
                         "correct_given_no_event": no_event_hits / n_absent if n_absent else None,
                         "exact_including_no_event": (located + no_event_hits) / len(rows)},
            "nominated_cell": duration_scores(nomination), "all_cells": duration_scores(cells),
            "scoring": {"float": "float64", "sign_atol": 0.0, "sign": "negative/zero/positive",
                        "sign_accuracy": "relative to step 0",
                        "step_sign_accuracy": "relative to the immediately preceding step",
                        "event_threshold_inclusive": THRESHOLD, "minimum_event_steps": MIN_RUN},
            "by_horizon": by_horizon}
