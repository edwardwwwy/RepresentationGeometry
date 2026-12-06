"""Prospectively check first-step forecasts at two nested probe sample sizes.

Run python -m experiments.depth_precision predict, then the same module with
evaluate. The two stages share checkpoint and source hashes. Evaluation compares
all four combinations at fixed horizons, keeping all six layer/factor cells.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, grad

from .depth_forecast import LayerProbe
from .depth_run import Hidden, ROOT, filehash, fingerprint, params_of, save, schedule
from .depth_task import checkpoint, make_split


SEEDS = tuple(range(9201, 9205))
ARCHS = ("plain", "residual")
ARMS = ("favor", "fast")
HORIZONS = (1, 8, 32)
SIZES = {"calibration": {"small": (384, 384), "large": (3072, 3072)},
         "evaluation": {"small": (512, 1024), "large": (3072, 6144)}}
# Both roles use fresh independent streams, and small samples are exact prefixes.
SPLIT_OFFSETS = {"calibration": (2_100_000, 2_200_000), "evaluation": (2_300_000, 2_400_000)}
EXPECTATION = ("If finite probe sampling is the primary limitation, enlarging both calibration and evaluation "
               "should reduce forecast MAE relative to zero-change MAE preferentially at step 1. "
               "Compare MAE ratios at 1, 8, 32; also hold evaluation size fixed when varying calibration.")


def source_hashes():
    files = ("depth_precision.py", "depth_task.py", "depth_forecast.py", "depth_run.py", "depth_eval.py")
    return {name: filehash(ROOT / "experiments" / name) for name in files}


def nested_probes(net, seed, role):
    hidden = Hidden(net)

    def features(params, x):
        return functional_call(hidden, {"network." + k: v for k, v in params.items()}, (x,))

    sizes = SIZES[role]
    fit, test = [make_split(seed + offset, count)
                 for offset, count in zip(SPLIT_OFFSETS[role], sizes["large"])]
    return {size: LayerProbe(features, tuple(t[:n_fit] for t in fit), tuple(t[:n_test] for t in test))
            for size, (n_fit, n_test) in sizes.items()}


def gradients(net, x, y, params, arm):
    lr, w = schedule(arm, 1)

    def displacement_potential(p):
        mse_a, mse_b = (functional_call(net, p, (x,)) - y).square().mean(0)
        return -lr * (w * mse_a + (1 - w) * mse_b)

    return grad(displacement_potential)(params)


def predict(path):
    forecasts = []
    for arch in ARCHS:
        for seed in SEEDS:
            net, (x, y) = checkpoint(arch, seed)
            params = params_of(net)
            cal = nested_probes(net, seed, "calibration")
            for arm in ARMS:
                velocity = gradients(net, x, y, params, arm)
                slopes = {size: probe.jvp(params, velocity).tolist() for size, probe in cal.items()}
                forecasts.append(dict(arch=arch, seed=seed, arm=arm, checkpoint=fingerprint(params), slopes=slopes))
    save(path, {"seeds": SEEDS, "archs": ARCHS, "arms": ARMS, "horizons": HORIZONS,
                "sizes_fit_test": SIZES, "split_seed_offsets": SPLIT_OFFSETS, "expectation": EXPECTATION,
                "torch": str(torch.__version__), "source_sha256": source_hashes(), "runs": forecasts})
    print("frozen predictions", filehash(path), flush=True)


def observe(net, data, origin, probes, baseline, arm):
    net.load_state_dict(origin)
    x, y = data
    lr, w = schedule(arm, 1)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    delta = {size: {} for size in probes}
    for t in range(1, max(HORIZONS) + 1):
        opt.zero_grad(set_to_none=True)
        mse_a, mse_b = (net(x) - y).square().mean(0)
        (w * mse_a + (1 - w) * mse_b).backward()
        opt.step()
        if t in HORIZONS:
            with torch.no_grad():
                for size, probe in probes.items():
                    score = probe.score(dict(net.named_parameters()))
                    delta[size][str(t)] = (score - baseline[size]).tolist()
    return delta


def summarize(records):
    result = {}
    for cal_size in SIZES["calibration"]:
        for eval_size in SIZES["evaluation"]:
            combo = f"cal_{cal_size}_eval_{eval_size}"
            result[combo] = {}
            for t in HORIZONS:
                obs = np.asarray([r["observed"][eval_size][str(t)] for r in records])
                pred = t * np.asarray([r["slopes"][cal_size] for r in records])
                mae = float(np.abs(obs - pred).mean())
                zero_mae = float(np.abs(obs).mean())
                signs, counts = np.unique(np.sign(obs), return_counts=True)
                result[combo][str(t)] = dict(
                    n_cells=int(obs.size), mae=mae, zero_mae=zero_mae,
                    mae_over_zero=mae / zero_mae if zero_mae else None,
                    sign_accuracy=float((np.sign(pred) == np.sign(obs)).mean()),
                    observed_majority_sign=int(signs[counts.argmax()]),
                    observed_majority_rate=float(counts.max() / obs.size),
                    observed_sign_counts={str(int(s)): int(n) for s, n in zip(signs, counts)})
    return result


def evaluate(path, output):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["torch"] != str(torch.__version__) or frozen["source_sha256"] != source_hashes():
        raise ValueError("Frozen prediction code or runtime changed")
    rows = {(r["arch"], r["seed"], r["arm"]): r for r in frozen["runs"]}
    keys = {(a, s, b) for a in ARCHS for s in SEEDS for b in ARMS}
    if rows.keys() != keys or len(frozen["runs"]) != len(keys):
        raise ValueError("Incomplete or duplicate predictions")
    records = []
    for arch in ARCHS:
        for seed in SEEDS:
            net, data = checkpoint(arch, seed)
            origin = params_of(net)
            probes = nested_probes(net, seed, "evaluation")
            with torch.no_grad():
                baseline = {size: probe.score(origin) for size, probe in probes.items()}
            for arm in ARMS:
                row = rows[arch, seed, arm]
                if row["checkpoint"] != fingerprint(origin):
                    raise ValueError("Rebuilt checkpoint differs from forecast")
                observed = observe(net, data, origin, probes, baseline, arm)
                records.append({**row, "observed": observed})
    by_seed = {str(seed): summarize([r for r in records if r["seed"] == seed]) for seed in SEEDS}
    # The companion prediction file holds slopes. Keep raw observed endpoints for audit.
    save(output, {"prediction_sha256": filehash(path), "source_sha256": source_hashes(),
                  "observed_majority_baseline": "Hindsight modal sign of actual cells in this group/horizon.",
                  "pooled": summarize(records), "by_seed": by_seed,
                  "outcomes": [{k: r[k] for k in ("arch", "seed", "arm", "observed")} for r in records]})
    print("evaluated", len(records), "runs", filehash(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "evaluate"))
    parser.add_argument("--dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pred = args.dir / "depth_precision_predictions.json"
    if args.stage == "predict":
        predict(pred)
    else:
        evaluate(pred, args.dir / "depth_precision.json")
