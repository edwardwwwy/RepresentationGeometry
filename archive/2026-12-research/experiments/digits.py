"""Paired, rank-constrained layer updates on counterfactual handwritten digits."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

if __package__:
    from .geometry import mirror_frames, slope
else:
    from geometry import mirror_frames, slope


SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
Q = 0.2
LR = 0.04
RANK = 2


def datasets():
    data = load_digits()
    x = torch.tensor(data.images, dtype=torch.float32) / 16
    y = torch.tensor(data.target, dtype=torch.long)
    rest = np.arange(len(y))
    parts = {}
    for name, n in [('source', 850), ('cal', 200), ('adapt', 300), ('probe', 150)]:
        part, rest = train_test_split(rest, train_size=n, stratify=data.target[rest],
                                      random_state=309)
        parts[name] = part
    parts['test'] = rest
    out = {}
    for name, ids in parts.items():
        a = torch.zeros(len(ids), 1, 10, 10)
        a[:, 0, 1:9, 1:9] = x[ids]
        b = a.clone()
        # Two never-overlapping corner bars, outside the digit pixels.
        left = y[ids] % 2 == 0
        for images, flag in ((a, left), (b, ~left)):
            images[flag, 0, :5, 0] = 1
            images[~flag, 0, :5, -1] = 1
        out[name] = (a, b, y[ids])
    return out, parts


class DigitNet(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        if arch == 'cnn':
            self.stem = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GELU())
            self.layer = nn.Linear(32, 24)
            self.pool = nn.Linear(25 * 24, 48)
        elif arch == 'transformer':
            self.stem = nn.Conv2d(1, 32, 2, stride=2)
            self.pos = nn.Parameter(torch.randn(1, 25, 32) * 0.1)
            self.norm1 = nn.LayerNorm(32)
            self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm2 = nn.LayerNorm(32)
            self.hidden = nn.Linear(32, 64)
            self.layer = nn.Linear(64, 32)
            self.pool = nn.Linear(32, 48)
        else:
            raise ValueError(arch)
        self.head = nn.Linear(48, 10)

    def forward(self, x, frame=None, factor=None):
        h = self.stem(x).flatten(2).transpose(1, 2)
        if self.arch == 'transformer':
            h = h + self.pos
            n = self.norm1(h)
            h = h + self.attn(n, n, n, need_weights=False)[0]
            inputs = F.gelu(self.hidden(self.norm2(h)))
        else:
            inputs = h
        z = self.layer(inputs)
        if frame is not None:
            z = z + (inputs @ frame) @ factor.T
        if self.arch == 'transformer':
            z = (h + z).mean(1)
        else:
            z = F.gelu(z).flatten(1)
        representation = F.gelu(self.pool(z))
        return self.head(representation), representation


def pretrain(model, source, seed):
    a, b, y = source
    rng = torch.Generator().manual_seed(seed + 974)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(240):
        ids = torch.randint(len(y), (64,), generator=rng)
        aligned = torch.rand(64, generator=rng) < 0.97
        x = torch.where(aligned[:, None, None, None], a[ids], b[ids])
        opt.zero_grad()
        F.cross_entropy(model(x)[0], y[ids]).backward()
        opt.step()
    model.eval().requires_grad_(False)


def group_grads(model, data):
    model.layer.weight.requires_grad_(True)
    grads = []
    for x in data[:2]:
        loss = F.cross_entropy(model(x)[0], data[2])
        grads.append(torch.autograd.grad(loss, model.layer.weight)[0].detach())
    model.layer.weight.requires_grad_(False)
    return grads


@torch.no_grad()
def evaluate(model, test, probe, frame=None, factor=None, with_probe=False):
    results, embeddings = {}, []
    for name, image in zip(('major', 'minor'), test[:2]):
        logits, z = model(image, frame, factor)
        results[name] = F.cross_entropy(logits, test[2]).item()
        results[name + '_acc'] = (logits.argmax(1) == test[2]).float().mean().item()
        embeddings.append(z)
    results['joint'] = (1 - Q) * results['major'] + Q * results['minor']
    if with_probe:
        # Fixed regularization, centered ridge; fit only on aligned probe images.
        train_z = model(probe[0], frame, factor)[1].double()
        labels = F.one_hot(probe[2], 10).double()
        mean_z, mean_y = train_z.mean(0), labels.mean(0)
        centered = train_z - mean_z
        cov = centered.T @ centered
        penalty = 0.01 * cov.trace() / cov.shape[0]
        coef = torch.linalg.solve(cov + penalty * torch.eye(cov.shape[0]), centered.T @ (labels - mean_y))
        score = (embeddings[1].double() - mean_z) @ coef + mean_y
        results['probe_minor_acc'] = (score.argmax(1) == test[2]).double().mean().item()
        # A coordinate-dependent descriptive measure, invariant to isotropic scale.
        a, b = embeddings
        results['cue_displacement'] = ((a - b).square().sum() /
                                       (a - a.mean(0)).square().sum()).item()
    return results


def run(arch, seed, data, on_checkpoint=None):
    torch.manual_seed(seed)
    model = DigitNet(arch)
    pretrain(model, data['source'], seed)
    major, minor = group_grads(model, data['cal'])
    joint = (1 - Q) * major + Q * minor
    frames = mirror_frames(major, minor, Q, RANK)
    top = frames['top']
    # Recover the complementary isometry. Flipping only one partner column
    # yields a sham frame with exactly the same joint budget as either mirror.
    partner = (frames['plus'] - frames['minus']) / 2**0.5
    signs = torch.tensor([1., -1.])
    frames['mixed'] = (top + partner * signs) / 2**0.5
    rng = torch.Generator().manual_seed(3000 + seed)
    frames['random'] = torch.linalg.qr(torch.randn(top.shape, generator=rng))[0]
    adapt = data['adapt']
    # Use the full independent adaptation split for step 1. Later steps share
    # paired minibatches across all five arms.
    indices = [torch.arange(len(adapt[2]))]
    indices.extend(torch.randint(len(adapt[2]), (64,), generator=rng) for _ in range(39))
    major_a, minor_a = group_grads(model, adapt)
    joint_a = (1 - Q) * major_a + Q * minor_a
    major_t, minor_t = group_grads(model, data['test'])
    base = evaluate(model, data['test'], data['probe'], with_probe=True)
    if on_checkpoint is not None:
        on_checkpoint('base', model, None, None)
    angles = []
    for degree in (0, 2, 5, 10, 22.5, 45, 67.5, 90):
        theta = np.deg2rad(degree)
        pp = np.cos(theta).item() * top + np.sin(theta).item() * partner
        pm = np.cos(theta).item() * top - np.sin(theta).item() * partner
        angles.append(dict(degrees=degree, budget=slope(joint, joint, pp),
                           mirror_budget=slope(joint, joint, pm),
                           gap=slope(minor, joint, pp) - slope(minor, joint, pm)))
    arms = {}
    for name, frame in frames.items():
        a = frame.detach().clone().requires_grad_()
        b = torch.zeros(model.layer.out_features, RANK, requires_grad=True)
        opt = torch.optim.SGD([a, b], lr=LR)
        diag = dict(cal_joint=slope(joint, joint, frame), cal_minor=slope(minor, joint, frame),
                    adapt_joint=slope(joint_a, joint_a, frame),
                    test_minor_from_adapt=slope(minor_t, joint_a, frame),
                    test_major_from_adapt=slope(major_t, joint_a, frame))
        metrics = {}
        for step, ids in enumerate(indices, 1):
            opt.zero_grad()
            x = torch.cat((adapt[0][ids], adapt[1][ids]))
            logits = model(x, a, b)[0]
            la, lb = (F.cross_entropy(l, adapt[2][ids]) for l in logits.chunk(2))
            ((1 - Q) * la + Q * lb).backward()
            opt.step()
            if step in (1, 8, 40):
                metrics[str(step)] = evaluate(model, data['test'], data['probe'], a, b, step == 40)
        arms[name] = dict(diagnostics=diag, steps=metrics)
        if on_checkpoint is not None:
            on_checkpoint(name, model, a.detach(), b.detach())
    return dict(arch=arch, seed=seed, baseline=base, angles=angles, arms=arms)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--arch', nargs='+', default=['cnn', 'transformer'])
    cli.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    cli.add_argument('--threads', type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data, parts = datasets()
    meta = dict(versions={p: version(p) for p in ('torch', 'numpy', 'scikit-learn')},
                python=platform.python_version(), device='cpu', threads=args.threads,
                seeds=list(args.seeds), rank=RANK, lr=LR, q=Q, split_seed=309,
                counts={k: len(v) for k, v in parts.items()},
                split_sha256={k: hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()
                              for k, v in parts.items()})
    runs = []
    for arch in args.arch:
        for seed in args.seeds:
            start = time.perf_counter()
            runs.append(run(arch, seed, data))
            print(f'{arch} seed {seed} complete ({time.perf_counter()-start:.1f}s)', flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(args.out.suffix + '.tmp')
    tmp.write_text(json.dumps(dict(protocol=meta, runs=runs), indent=2), encoding='utf-8')
    tmp.replace(args.out)


if __name__ == '__main__':
    main()
