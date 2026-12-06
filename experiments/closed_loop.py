"""Evaluate direction-of-change predictions against archived PAW/WAM closed-loop outcomes.

Usage: python experiments/closed_loop.py --source path/to/suite2_wam_full.json
Uses Python's standard library. The report stores the SHA-256 of the input archive.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path.home() / ".gemini/antigravity/scratch/paw_wam_research/results/suite2_wam_full.json"
REFERENCE = "wam_opd"
SPLITS = ("id_success", "ood_success")
METHODS = ("video_only", "action_only", "tf_joint", "whiten_opd", "unstopped_e2e", "paw_diff", "paw_jvp")
ABLATIONS = ("student_self_pullback", "ablation_no_iso", "ablation_high_sigma", "ablation_clean_mix")
# Positive always means a predicted improvement. The physical R² is the fixed encoder inverse's
# reconstruction score on task coordinates, distinct from the separately fitted linear probe.
PREDICTORS = {"pullback_act_rmse": -1, "raw_latent_rmse": -1, "r2_ctrl": 1}


def sign(x, margin=0):
    if abs(x) <= margin + 1e-12:
        return 0
    return 1 if x > 0 else -1


def ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and abs(values[ordered[start]] - values[ordered[end]]) < 1e-12:
            end += 1
        for idx in ordered[start:end]:
            result[idx] = (start + end - 1) / 2
        start = end
    return result


def score(predictions, outcomes, margin_pp):
    observed = [sign(value, margin_pp) for value in outcomes]
    correct = sum(p == y for p, y in zip(predictions, observed) if y != 0)
    denominator = sum(y != 0 for y in observed)
    by_direction = {}
    recall = []
    for value, label in ((1, "improve"), (-1, "decline")):
        n_actual = observed.count(value)
        hits = sum(p == y == value for p, y in zip(predictions, observed))
        by_direction[label] = {"hits": hits, "actual": n_actual}
        if n_actual:
            recall.append(hits / n_actual)
    return {"hits": correct, "n_nontied": denominator, "outcome_ties_excluded": len(outcomes) - denominator,
            "prediction_ties_on_nontied_outcomes": sum(p == 0 and y != 0 for p, y in zip(predictions, observed)),
            "accuracy": correct / denominator if denominator else None, "by_actual_direction": by_direction,
            "balanced_accuracy": statistics.mean(recall) if len(recall) == 2 else None}


def read_raw(method, metric, n_seeds):
    vals = method[metric]["raw"]
    if len(vals) != n_seeds or not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Invalid per-seed series in {metric}")
    if not math.isclose(statistics.mean(vals), method[metric]["mean"], abs_tol=1e-10):
        raise ValueError(f"Inconsistent published mean for {metric}")
    return vals


def paired_measurements(candidate, baseline, n_seeds):
    contrasts = {}
    for key in (*PREDICTORS, *SPLITS):
        c = read_raw(candidate, key, n_seeds)
        b = read_raw(baseline, key, n_seeds)
        scale = 100 if key in SPLITS else 1
        deltas = [(x - y) * scale for x, y in zip(c, b)]
        avg = statistics.mean(deltas)
        entry = {"reference_mean": scale * statistics.mean(b), "candidate_mean": scale * statistics.mean(c),
                 "delta": avg, "paired_seed_deltas": deltas}
        if key in SPLITS and n_seeds == 3:
            # Two-sided 95% Student-t interval on paired post-training-seed differences, df=2.
            half = 4.302652729696142 * statistics.stdev(deltas) / math.sqrt(n_seeds)
            entry["paired_t95_pp"] = [avg - half, avg + half]
        contrasts[key] = entry
    return contrasts


def evaluate(rows, method_set):
    scores = {}
    for split in SPLITS:
        scores[split] = {}
        for predictor in (*PREDICTORS, "always_improve"):
            all_predictions, all_outcomes = [], []
            task_scores = {}
            for task, by_method in rows.items():
                methods = [by_method[m] for m in method_set]
                outcome = [m[split]["delta"] for m in methods]
                signal = ([m[predictor]["delta"] * PREDICTORS[predictor] for m in methods]
                          if predictor in PREDICTORS else [1] * len(methods))
                predictions = list(map(sign, signal))
                rho = None
                if len(set(ranks(signal))) > 1 and len(set(ranks(outcome))) > 1:
                    rho = statistics.correlation(ranks(signal), ranks(outcome))
                task_scores[task] = {"zero_margin": score(predictions, outcome, 0), "spearman": rho}
                all_predictions.extend(predictions)
                all_outcomes.extend(outcome)
            scores[split][predictor] = {"by_task": task_scores, "zero_margin": score(all_predictions, all_outcomes, 0),
                                        "sensitivity_ignore_up_to_2pp": score(all_predictions, all_outcomes, 2)}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT / "results/closed_loop.json")
    args = parser.parse_args()
    source = args.source.read_bytes()
    archive = json.loads(source)
    seeds = archive["seeds"]
    if len(set(seeds)) != len(seeds) or archive["default_lora_rank"] != 4:
        raise ValueError("Expected unique matched seed IDs and rank 4")
    rows = {}
    for task in ("cabinet", "handover"):
        data = archive["tasks"][task]
        methods = data["main_methods"]
        if set(methods) != set(METHODS) | {REFERENCE} or set(data["ablations"]) != set(ABLATIONS):
            raise ValueError("Source no longer matches fixed method roster")
        baseline = methods[REFERENCE]
        rows[task] = {}
        for name in (*METHODS, *ABLATIONS):
            m = methods[name] if name in METHODS else data["ablations"][name]
            rows[task][name] = paired_measurements(m, baseline, len(seeds))
    result = {
        "source_name": args.source.name, "source_sha256": hashlib.sha256(source).hexdigest(),
        "reference": REFERENCE, "seeds": seeds, "rank": 4, "evaluation_steps": "1v/1a",
        "primary_methods": METHODS, "sensitivity_extra_methods": ABLATIONS,
        "protocol": [
            "Retrospective, fixed no-fit rule. Predict improvement when teacher action discrepancy declines.",
            "Use matched seed-level candidate minus reference differences. Give each task/method one vote in each split after averaging seeds.",
            "Predictor ties (absolute tolerance 1e-12) count as misses on non-tied outcomes. Exclude tied outcomes; report the count. Additional practical tie margin of ±2 percentage points.",
            "Raw latent RMSE reduction, always predicting improvement, and increased exact task-coordinate R² provide comparison rules.",
            "Primary includes every nonreference main method once. Sensitivity adds all four ablations, each once. Exclude teacher/base, rank sweep and integration variants.",
            "Success means/deltas use percent/percentage points. Other measures use native units. Positive stored deltas always mean candidate minus reference.",
            "Success labels use closed-loop trajectories. The offline proxy compares two frozen teacher action outputs on expert histories, changing only the supplied world latent.",
            "Split scores and within-task Spearman correlations are descriptive. Methods share data and initialization, ID/OOD share policies. No independent-trial or pooled correlation inference.",
            "Three paired post-training/evaluation seeds use one teacher and base student per task. Per-seed 160 episodes/split. Approximate paired-t intervals are descriptive and unadjusted.",
        ],
        "primary": evaluate(rows, METHODS),
        "sensitivity_with_ablations": evaluate(rows, (*METHODS, *ABLATIONS)), "paired_measurements": rows,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
