"""After the sample-size experiment, score its frozen slopes for 32-step events.

Run python -m experiments.depth_precision_events. Requires the original frozen
slopes and observed outcomes at steps 1, 8 and 32. Both inputs are read only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .depth_eval import STEPS, aggregate, evaluate_run
from .depth_precision import ARCHS, ARMS, HORIZONS, SEEDS, SIZES, nested_probes, source_hashes
from .depth_run import ROOT, filehash, fingerprint, params_of, save, schedule
from .depth_task import checkpoint


def by_key(rows):
    keys = {(a, s, b) for a in ARCHS for s in SEEDS for b in ARMS}
    indexed = {(r["arch"], r["seed"], r["arm"]): r for r in rows}
    if indexed.keys() != keys or len(indexed) != len(rows):
        raise ValueError("Incomplete inputs")
    return indexed


def trajectories(net, data, origin, probes, initial, arm):
    net.load_state_dict(origin)
    x, y = data
    lr, w = schedule(arm, 1)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    delta = {size: [torch.zeros_like(score).numpy()] for size, score in initial.items()}
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        mse_a, mse_b = (net(x) - y).square().mean(0)
        (w * mse_a + (1 - w) * mse_b).backward()
        opt.step()
        with torch.no_grad():
            params = dict(net.named_parameters())
            for size, probe in probes.items():
                delta[size].append((probe.score(params) - initial[size]).numpy())
    return {size: np.stack(vals) for size, vals in delta.items()}


def run(directory):
    pred_path = directory / "depth_precision_predictions.json"
    ref_path = directory / "depth_precision.json"
    frozen = json.loads(pred_path.read_text(encoding="utf-8"))
    original = json.loads(ref_path.read_text(encoding="utf-8"))
    if (frozen["torch"] != str(torch.__version__) or frozen["source_sha256"] != source_hashes()
            or original["source_sha256"] != source_hashes() or original["prediction_sha256"] != filehash(pred_path)):
        raise ValueError("Input sources, runtime or original forecast no longer match")
    slopes, previous = by_key(frozen["runs"]), by_key(original["outcomes"])
    time = np.arange(STEPS + 1)[:, None, None]
    assessed = {f"cal_{c}_eval_{e}": [] for c in SIZES["calibration"] for e in SIZES["evaluation"]}
    rows = []
    checks = 0
    for arch in ARCHS:
        for seed in SEEDS:
            net, data = checkpoint(arch, seed)
            origin = params_of(net)
            probes = nested_probes(net, seed, "evaluation")
            with torch.no_grad():
                initial = {size: probe.score(origin) for size, probe in probes.items()}
            for arm in ARMS:
                key = (arch, seed, arm)
                if fingerprint(origin) != slopes[key]["checkpoint"]:
                    raise ValueError(f"Checkpoint mismatch for {key}")
                obs = trajectories(net, data, origin, probes, initial, arm)
                for size, sequence in obs.items():
                    for t in HORIZONS:
                        if not np.array_equal(sequence[t], previous[key]["observed"][size][str(t)]):
                            raise ValueError(f"Prior observations differ for {key}, {size}, step {t}")
                        checks += sequence[t].size
                forecasts, actual, same_cell = {}, {}, {}
                for c in SIZES["calibration"]:
                    pred = time * np.asarray(slopes[key]["slopes"][c])
                    for e in SIZES["evaluation"]:
                        combo = f"cal_{c}_eval_{e}"
                        score = evaluate_run(pred, obs[e])
                        assessed[combo].append(score)
                        forecasts[c], actual[e] = score["forecast"], score["observed"]
                        same_cell[combo] = score["predicted_cell_outcome"]
                rows.append(dict(arch=arch, seed=seed, arm=arm, forecast_events=forecasts,
                                 observed_events=actual, nominated_observation=same_cell,
                                 observed_delta={e: a.tolist() for e, a in obs.items()}))
    summary = {}
    for combo, scores in assessed.items():
        pooled = aggregate(scores)
        at_32 = pooled.pop("by_horizon")[str(STEPS)]
        pooled["cell_event_confusion"] = at_32["event_confusion"]
        summary[combo] = pooled
    save(directory / "depth_precision_events.json", {
        "status": "Post-hoc event scoring after reviewing the numeric precision results. "
                  "Frozen slopes and the main experiment's event definition were reused.",
        "prediction_sha256": filehash(pred_path), "precision_sha256": filehash(ref_path),
        "event_code_sha256": filehash(Path(__file__)), "source_sha256": source_hashes(),
        "previous_endpoint_cells_matched_exactly": checks, "summary": summary, "runs": rows})
    print(f"Verified {checks} prior scalar endpoints exactly; scored {len(rows)} runs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.dir)
