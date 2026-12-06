"""One-step measurements with equal budgets on the actual training gradient."""

import argparse
import json
from pathlib import Path

import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

if __package__:
    from .digits import SEEDS, LR, Q, DigitNet, datasets, group_grads, pretrain
    from .geometry import frames_for_step, slope
else:
    from digits import SEEDS, LR, Q, DigitNet, datasets, group_grads, pretrain
    from geometry import frames_for_step, slope


@torch.no_grad()
def losses(model, data, w, factor):
    return [F.cross_entropy(model(x, w, factor)[0], data[2]).item() for x in data[:2]]


def run(arch, seed, data):
    torch.manual_seed(seed)
    model = DigitNet(arch)
    pretrain(model, data['source'], seed)
    _, cal = group_grads(model, data['cal'])
    major, minor = group_grads(model, data['adapt'])
    step = (1 - Q) * major + Q * minor
    base_train = losses(model, data['adapt'], None, None)
    base_test = losses(model, data['test'], None, None)
    rng = torch.Generator().manual_seed(seed + 44000)
    frames = {rank: frames_for_step(step, cal, rank) for rank in (1, 2, 4)}
    random = [torch.linalg.qr(torch.randn(step.shape[1], 2, generator=rng))[0]
              for _ in range(24)]

    def measure(w, measure_train):
        # At B=0 this is exactly a simultaneous two-factor SGD step.
        b = -LR * step @ w
        test = losses(model, data['test'], w, b)
        obs = dict(budget=slope(step, step, w), forecast=slope(cal, step, w),
                   group_energy=slope(cal, cal, w),
                   test_gain=base_test[1] - test[1], test_major_gain=base_test[0] - test[0])
        if measure_train:
            train = losses(model, data['adapt'], w, b)
            obs['train_joint_gain'] = (1-Q)*(base_train[0]-train[0]) + Q*(base_train[1]-train[1])
            obs['effective_step_norm'] = (b @ w.T).norm().item()
        return obs

    mirrors = {rank: {name: measure(pair[name], True) for name in ('plus', 'minus')}
               for rank, pair in frames.items()}
    arms = [measure(w, False) for w in random]
    scores = {k: float(spearmanr([a[k] for a in arms], [a['test_gain'] for a in arms]).statistic)
              for k in ('budget', 'forecast', 'group_energy')}
    return dict(arch=arch, seed=seed, cohort='original' if seed in SEEDS else 'new',
                rank_pairs=mirrors, random_arms=arms, random_spearman=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, _ = datasets()
    rows = []
    for arch in ('cnn', 'transformer'):
        for seed in (*SEEDS, *range(101, 109)):
            rows.append(run(arch, seed, data))
            print(arch, seed, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(lr=LR, q=Q, random_per_seed=24, runs=rows), indent=2,
                              allow_nan=False), encoding='utf-8')
    tmp.replace(args.out)
