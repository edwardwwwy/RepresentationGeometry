"""Predict stroke-balance readout after matching two loss derivatives on digits.

Run from the repository root with python -m experiments.matched_readout.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .digits import DigitNet, Q, datasets, pretrain


def split_calibration(data):
    return (tuple(x[:100] for x in data), tuple(x[100:] for x in data))


def classification_loss(model, data, conflict_only=False):
    aligned, conflict, labels = data
    conflict_ce = F.cross_entropy(model(conflict)[0], labels)
    if conflict_only:
        return conflict_ce
    return (1 - Q) * F.cross_entropy(model(aligned)[0], labels) + Q * conflict_ce


def stroke_features(model, data):
    aligned, conflict, _ = data
    # Both views contain the same central glyph. Pairing removes side imbalance.
    glyph = aligned[:, 0, 1:9, 1:9]
    balance = glyph[:, :4].mean((1, 2)) - glyph[:, 4:].mean((1, 2))
    hidden = model(torch.cat([aligned, conflict]))[1]
    return hidden, balance.repeat(2)


def stroke_r2(model, fit, evaluate):
    features, balance = stroke_features(model, fit)
    heldout, target = stroke_features(model, evaluate)
    center = features.mean(0)
    design = features - center
    gram = design.T @ design
    penalty = 0.01 * gram.diag().mean()
    identity = torch.eye(gram.shape[0], dtype=gram.dtype)
    weights = torch.linalg.solve(gram + penalty * identity, design.T @ (balance - balance.mean()))
    error = (heldout - center) @ weights + balance.mean() - target
    return 1 - error.square().sum() / (target - target.mean()).square().sum()


def scores(model, data, fit, validate):
    return {
        'train_ce': classification_loss(model, data['adapt']).item(),
        'cal_conflict_ce': classification_loss(model, data['cal'], conflict_only=True).item(),
        'test_conflict_ce': classification_loss(model, data['test'], conflict_only=True).item(),
        'cal_r2': stroke_r2(model, fit, validate).item(),
        'test_r2': stroke_r2(model, data['probe'], data['test']).item(),
    }


def run(arch, seed, data, radii):
    torch.manual_seed(seed)
    model = DigitNet(arch)
    pretrain(model, data['source'], seed)
    model.double()
    samples = {name: (a.double(), b.double(), y) for name, (a, b, y) in data.items()}
    fit, validate = split_calibration(samples['cal'])
    weight = model.layer.weight.requires_grad_(True)
    original = weight.detach().clone()

    def gradient(value):
        return torch.autograd.grad(value, weight)[0].detach().flatten()

    train = gradient(classification_loss(model, samples['adapt']))
    conflict = gradient(classification_loss(model, samples['cal'], conflict_only=True))
    readout = gradient(stroke_r2(model, fit, validate))
    # Include only identifiable constraint directions (also handles collinearity).
    constraints = torch.stack([train, conflict])
    _, singular, right = torch.linalg.svd(constraints, full_matrices=False)
    basis = right[singular > torch.finfo(train.dtype).eps * max(constraints.shape) * singular[0]]

    def project_out(vector):
        return vector - basis.T @ (basis @ vector)

    residual = project_out(readout)
    if train.norm() == 0 or residual.norm() < 1e-12:
        raise ValueError('No common descent or identified stroke direction at this checkpoint.')
    rng = torch.Generator().manual_seed(61000 + seed)
    random = project_out(torch.randn(train.shape, dtype=train.dtype, generator=rng))
    directions = {'target': residual / residual.norm(), 'random': random / random.norm()}
    row = dict(arch=arch, seed=seed, loss_rank=len(basis),
               r2_gradient_norm=readout.norm().item(),
               r2_residual_fraction=(residual.norm() / readout.norm()).item(), pairs=[])

    with torch.no_grad():
        row['base'] = scores(model, samples, fit, validate)
        common = -train / train.norm()
        for radius in radii:
            scale = radius * original.norm() / 2**0.5
            for mode, direction in directions.items():
                pair = dict(radius=radius, mode=mode, arms={})
                for name, sign in [('plus', 1), ('minus', -1)]:
                    update = scale * (common + sign * direction)
                    weight.copy_(original + update.view_as(weight))
                    pair['arms'][name] = dict(
                        weight_norm=update.norm().item(),
                        pred_train_ce=train.dot(update).item(),
                        pred_cal_conflict_ce=conflict.dot(update).item(),
                        pred_cal_r2=readout.dot(update).item(),
                        **scores(model, samples, fit, validate),
                    )
                row['pairs'].append(pair)
        weight.copy_(original)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(201, 207)))
    parser.add_argument('--arch', nargs='+', choices=('cnn', 'transformer'),
                        default=['cnn', 'transformer'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, parts = datasets()
    radii = [0.001, 0.01]
    protocol = dict(torch=str(torch.__version__), seeds=args.seeds, arch=args.arch, radii=radii,
                    q=Q, cal_fit=100, cal_validation=100, ridge_trace_multiplier=0.01,
                    counts={k: len(v) for k, v in parts.items()},
                    split_sha256={k: hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()
                                  for k, v in parts.items()})
    runs = []
    for arch in args.arch:
        for seed in args.seeds:
            runs.append(run(arch, seed, data, radii))
            print(arch, seed, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + '.tmp')
    temp.write_text(json.dumps(dict(protocol=protocol, runs=runs), indent=2, allow_nan=False),
                    encoding='utf-8')
    temp.replace(args.out)


if __name__ == '__main__':
    main()
