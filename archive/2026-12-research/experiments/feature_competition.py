"""Feature competition under a change in loss weights on identical examples.

Run `python experiments/feature_competition.py` from the project directory.
All examples, including independent readout-fitting and test sets, are synthetic.
The fitted probe on the calibration set supplies the pre-step forecast. Test
targets are used only to score predictions from freshly fitted calibration probes.
"""

import argparse
import copy
import json
import math
import statistics
from pathlib import Path

import torch
from torch import nn


ARCHITECTURES = ("mlp", "cnn")
WIDTHS = (1, 4)
WEIGHTS = {"favor_a": 0.9, "balanced": 0.5, "favor_b": 0.1}
SEEDS = tuple(range(2401, 2409))
THRESHOLD_HOLDOUT_SEEDS = (3101, 3102, 3103, 3104)
WARM_STEPS = 64
OBSERVE = (0, 1, 4, 16, 48, 96)
BATCH = 96
LR = 0.055
SWEEP_WEIGHTS = tuple(i / 40 for i in range(41))


def pictures(n, generator):
    """Two local templates with equal energy and disjoint supports, plus noise."""
    y = torch.randn(n, 2, generator=generator)
    x = 0.22 * torch.randn(n, 1, 6, 6, generator=generator)
    stamp = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    x[:, 0, 1:3, 1:3] += y[:, 0, None, None] * stamp
    x[:, 0, 3:5, 3:5] += y[:, 1, None, None] * stamp
    return x, y


class Model(nn.Module):
    def __init__(self, architecture, width):
        super().__init__()
        if architecture == "mlp":
            self.early = nn.Sequential(nn.Flatten(), nn.Linear(36, 24), nn.Tanh())
        else:
            self.early = nn.Sequential(nn.Conv2d(1, 4, 3), nn.Tanh(), nn.Flatten(),
                                       nn.Linear(64, 24), nn.Tanh())
        self.bottleneck = nn.Linear(24, width)
        self.head = nn.Linear(width, 2)

    def features(self, x):
        early = self.early(x)
        return early, self.bottleneck(early)

    def forward(self, x):
        return self.head(self.features(x)[1])


def probe_prediction(h_fit, y_fit, h_evaluate):
    """Refit intercept and unregularized OLS in double precision at each snapshot."""
    h_fit, y_fit, h_evaluate = h_fit.double(), y_fit.double(), h_evaluate.double()
    center_h, center_y = h_fit.mean(0), y_fit.mean(0)
    # For the optimum calibration score, the envelope derivative holds the
    # minimizing readout fixed. The calibration and test probes share this fit.
    with torch.no_grad():
        beta = torch.linalg.lstsq(h_fit - center_h, y_fit - center_y, driver="gelsd").solution
        intercept = center_y - center_h @ beta
    return h_evaluate @ beta + intercept


def r2(y, prediction):
    y = y.double()
    return 1 - (y - prediction).square().sum(0) / (y - y.mean(0)).square().sum(0)


@torch.no_grad()
def snapshot(model, data, weight):
    x, y = data["train"]
    train_mse = (model(x) - y).square().mean(0)
    x_fit, y_fit = data["fit"]
    x_test, y_test = data["test"]
    fit_layers, test_layers = model.features(x_fit), model.features(x_test)
    scores = {}
    for name, h_fit, h_test in zip(("early", "bottleneck"), fit_layers, test_layers):
        scores[name] = r2(y_test, probe_prediction(h_fit, y_fit, h_test)).tolist()
    return {"train_weighted_mse": float(weight @ train_mse),
            "train_factor_mse": train_mse.tolist(),
            "test_factor_mse": (model(x_test) - y_test).square().mean(0).tolist(),
            "test_probe_r2": scores}


def gradient(model, scalar):
    params = tuple(model.parameters())
    grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).double()
                      for p, g in zip(params, grads)])


def fork_forecast(model, data, batch):
    x, y = data["train"]
    minibatch_mse = (model(x[batch]) - y[batch]).square().mean(0)
    train_mse = (model(x) - y).square().mean(0)
    x_fit, y_fit = data["fit"]
    h_fit = model.features(x_fit)[1]
    fit_r2 = r2(y_fit, probe_prediction(h_fit, y_fit, h_fit))
    loss_grads = torch.stack([gradient(model, loss) for loss in minibatch_mse])
    full_grads = torch.stack([gradient(model, loss) for loss in train_mse])
    probe_grads = torch.stack([gradient(model, score) for score in fit_r2])
    predictions = {}
    for name, w in WEIGHTS.items():
        weight = torch.tensor([w, 1 - w], dtype=torch.float64)
        delta = -LR * (weight @ loss_grads)
        predictions[name] = {"train_weighted_mse": float(weight @ full_grads @ delta),
                             "train_factor_mse": (full_grads @ delta).tolist(),
                             "test_probe_r2_from_fit": (probe_grads @ delta).tolist()}
    return {"minibatch_factor_grad_gram": (loss_grads @ loss_grads.T).tolist(),
            "fit_r2_by_minibatch_factor_grad_dot": (probe_grads @ loss_grads.T).tolist(),
            "predicted_changes": predictions}


def train_step(model, opt, x, y, batch, weight):
    opt.zero_grad(set_to_none=True)
    ((model(x[batch]) - y[batch]).square().mean(0) @ weight).backward()
    opt.step()


@torch.no_grad()
def tested_b_score(model, data):
    x_fit, y_fit = data["fit"]
    x_test, y_test = data["test"]
    h_fit, h_test = model.features(x_fit)[1], model.features(x_test)[1]
    return float(r2(y_test, probe_prediction(h_fit, y_fit, h_test))[1])


def sweep_weight(model, data, batch, forecast):
    # The prediction is obtained at the fork before any branch update.
    dot_a, dot_b = forecast["fit_r2_by_minibatch_factor_grad_dot"][1]
    slope_a, slope_b = -LR * dot_a, -LR * dot_b
    root = slope_b / (slope_b - slope_a) if slope_b != slope_a else None
    predicted_root = root if root is not None and 0 <= root <= 1 else None
    initial = tested_b_score(model, data)
    x, y = data["train"]

    def step_change(w):
        arm = copy.deepcopy(model)
        opt = torch.optim.SGD(arm.parameters(), lr=LR)
        train_step(arm, opt, x, y, batch, torch.tensor([w, 1 - w]))
        return tested_b_score(arm, data) - initial

    changes = [step_change(w) for w in SWEEP_WEIGHTS]
    brackets = [[w, w] for w, change in zip(SWEEP_WEIGHTS, changes) if change == 0]
    for left, right, low, high in zip(SWEEP_WEIGHTS, SWEEP_WEIGHTS[1:], changes, changes[1:]):
        if low * high < 0:
            for _ in range(10):
                mid = (left + right) / 2
                mid_change = step_change(mid)
                if mid_change == 0:
                    left = right = mid
                    break
                if low * mid_change < 0:
                    right = mid
                else:
                    left, low = mid, mid_change
            brackets.append([left, right])
    return {"predicted_endpoint_changes_b": [slope_b, slope_a], "predicted_root": predicted_root,
            "test_r2_b_changes": changes, "test_root_brackets": sorted(brackets)}


def warm_start(seed, architecture, width):
    rng = torch.Generator().manual_seed(seed)
    data = {name: pictures(n, rng) for name, n in (("train", 512), ("fit", 768), ("test", 1024))}
    x, y = data["train"]
    batches = torch.randint(len(y), (WARM_STEPS + OBSERVE[-1], BATCH), generator=rng)
    torch.manual_seed(seed + 97000)
    model = Model(architecture, width)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    balanced = torch.tensor([0.5, 0.5])
    for batch in batches[:WARM_STEPS]:
        train_step(model, opt, x, y, batch, balanced)
    return model, data, batches


def run_one(seed, architecture, width, threshold_only=False):
    model, data, batches = warm_start(seed, architecture, width)
    forecast = fork_forecast(model, data, batches[WARM_STEPS])
    threshold = sweep_weight(model, data, batches[WARM_STEPS], forecast)
    result = {"seed": seed, "architecture": architecture, "width": width,
              "fork_forecast": forecast, "weight_sweep_b": threshold}
    if threshold_only:
        return result
    x, y = data["train"]
    arms = {}
    for name, w in WEIGHTS.items():
        arm = copy.deepcopy(model)
        opt = torch.optim.SGD(arm.parameters(), lr=LR)
        weight = torch.tensor([w, 1 - w])
        timeline = {0: snapshot(arm, data, weight)}
        for step, batch in enumerate(batches[WARM_STEPS:], start=1):
            train_step(arm, opt, x, y, batch, weight)
            if step in OBSERVE:
                timeline[step] = snapshot(arm, data, weight)
        arms[name] = timeline
    return {**result, "arms": arms}


def describe(values):
    mean = statistics.mean(values)
    return {"mean": mean, "se": statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None,
            "min": min(values), "max": max(values), "positive": sum(x > 0 for x in values), "n": len(values)}


def summarize(group):
    out = {}
    for arm in WEIGHTS:
        measures = []
        for run in group:
            path = run["arms"][arm]
            first, end = path[0], path[OBSERVE[-1]]
            baseline_end = run["arms"]["balanced"][OBSERVE[-1]]
            target = {"train_weighted_mse_change": end["train_weighted_mse"] - first["train_weighted_mse"]}
            pred = run["fork_forecast"]["predicted_changes"][arm]
            for i, factor in enumerate(("a", "b")):
                for layer in ("early", "bottleneck"):
                    key = f"{layer}_r2_{factor}"
                    terminal = end["test_probe_r2"][layer][i]
                    target[key + "_change"] = terminal - first["test_probe_r2"][layer][i]
                    target[key + "_vs_balanced"] = terminal - baseline_end["test_probe_r2"][layer][i]
                actual = path[1]["test_probe_r2"]["bottleneck"][i] - first["test_probe_r2"]["bottleneck"][i]
                forecast = pred["test_probe_r2_from_fit"][i]
                target[f"first_r2_{factor}_sign_hit"] = int(forecast * actual > 0)
                target[f"first_r2_{factor}_abs_error"] = abs(forecast - actual)
            actual = path[1]["train_weighted_mse"] - first["train_weighted_mse"]
            target["first_train_weighted_mse_sign_hit"] = int(pred["train_weighted_mse"] * actual > 0)
            measures.append(target)
        out[arm] = {key: describe([row[key] for row in measures]) for key in measures[0]}
    out["weight_sweep_b"] = summarize_sweeps(group)
    return out


def summarize_sweeps(group):
    sweeps = [run["weight_sweep_b"] for run in group]
    matched = [(s["predicted_root"], statistics.mean(s["test_root_brackets"][0])) for s in sweeps
               if s["predicted_root"] is not None and len(s["test_root_brackets"]) == 1]
    root_errors = [abs(pred - actual) for pred, actual in matched]
    baseline_errors = [abs(0.5 - actual) for _, actual in matched]
    return {
        "n": len(sweeps), "n_predicted_root": sum(s["predicted_root"] is not None for s in sweeps),
        "n_observed_crossing": sum(bool(s["test_root_brackets"]) for s in sweeps),
        "n_observed_multiple": sum(len(s["test_root_brackets"]) > 1 for s in sweeps),
        "n_existence_agrees": sum((s["predicted_root"] is not None) == bool(s["test_root_brackets"])
                                  for s in sweeps),
        "fixed_half_errors_on_matched": describe(baseline_errors) if matched else None,
        "matched_single_root_errors": describe(root_errors) if root_errors else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--threshold-holdout-seeds", nargs="*", type=int, default=THRESHOLD_HOLDOUT_SEEDS)
    parser.add_argument("--output", type=Path, default=Path("results/feature_competition.json"))
    args = parser.parse_args()
    all_seeds = list(args.seeds) + list(args.threshold_holdout_seeds)
    if len(set(all_seeds)) != len(all_seeds):
        parser.error("main and threshold holdout seeds must be distinct")
    torch.set_num_threads(1)
    runs, summary, holdout_runs, holdout_summary = [], {}, [], {}
    for architecture in ARCHITECTURES:
        for width in WIDTHS:
            group = [run_one(seed, architecture, width) for seed in args.seeds]
            runs.extend(group)
            key = f"{architecture}_w{width}"
            summary[key] = summarize(group)
            if args.threshold_holdout_seeds:
                holdout = [run_one(seed, architecture, width, threshold_only=True)
                           for seed in args.threshold_holdout_seeds]
                holdout_runs.extend(holdout)
                holdout_summary[key] = summarize_sweeps(holdout)
            print(f"{architecture} width {width}: {len(group)} paired seeds, "
                  f"{len(args.threshold_holdout_seeds)} fresh threshold seeds", flush=True)
    result = {"config": {"torch": torch.__version__, "device": "cpu", "seeds": list(args.seeds),
                         "architecture": ARCHITECTURES, "bottleneck_widths": WIDTHS,
                         "train_fit_test_n": [512, 768, 1024], "minibatch_with_replacement": BATCH,
                         "sgd_lr": LR, "factor_a_weight": WEIGHTS, "warm_steps": WARM_STEPS,
                         "observed_steps_after_fork": OBSERVE, "factor_order": ["a", "b"],
                         "one_step_sweep_first_factor_weights": SWEEP_WEIGHTS,
                         "bisection_steps_per_sign_crossing": 10, "threshold_holdout_seeds": args.threshold_holdout_seeds,
                         "forecast": "First-order step from actual minibatch; R2 gradient from independent OLS fit set."},
              "summary": summary, "runs": runs,
              "threshold_holdout_summary": holdout_summary, "threshold_holdout_runs": holdout_runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
