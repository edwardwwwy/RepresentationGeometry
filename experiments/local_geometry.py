"""Test a local directional forecast for a frozen teacher's action on unseen worlds.

Run from the repository root: python experiments/local_geometry.py
Each seed draws new source, adaptation, calibration and test histories. No held-out
action gradient enters the update or the forecast. Only the last matrix can adapt.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

if __package__:
    from .geometry import frames_for_step, slope
else:
    from geometry import frames_for_step, slope


MINORITY = 0.25
RANK = 2
WIDTH = 24
STEPS = (0.10, 1.0, 4.0)
SEEDS = (7101, 7102, 7103, 7104, 7105, 7106)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.leg = nn.Sequential(nn.Conv2d(12, 12, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(12, 12, 3, padding=1))

    def forward(self, x):
        return F.gelu(x + self.leg(x))


class WorldModel(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.is_transformer = architecture == "transformer"
        if self.is_transformer:
            self.patches = nn.Conv2d(1, WIDTH, 2, stride=2)
            self.pos = nn.Parameter(torch.randn(1, 16, WIDTH) * 0.1)
            self.block = nn.TransformerEncoderLayer(WIDTH, 3, 48, dropout=0.,
                                                    batch_first=True, norm_first=True)
            self.feature_head = nn.Linear(16 * WIDTH, WIDTH)
        else:
            layers = [nn.Conv2d(1, 12, 3, padding=1), nn.GELU()]
            if architecture == "resnet":
                layers += [Residual(), Residual()]
            else:
                layers += [nn.Conv2d(12, 12, 3, padding=1), nn.GELU()]
            self.conv = nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten(),
                                      nn.Linear(12 * 4 * 4, WIDTH))
        self.world_head = nn.Linear(WIDTH, 6)

    def features(self, image):
        if self.is_transformer:
            tokens = self.patches(image).flatten(2).transpose(1, 2)
            return self.feature_head(self.block(tokens + self.pos).flatten(1))
        return self.conv(image)

    def forward(self, image):
        return self.world_head(self.features(image))


def sample(generator, n, group):
    """A camera encodes history; two kinds of worlds acquire different drifts."""
    state = torch.randn(n, 6, generator=generator)
    if group == "source":
        tag = torch.randint(2, (n,), generator=generator)
    else:
        tag = torch.full((n,), int(group == "minority"))
    history = torch.column_stack([state, 2. * tag - 1])
    # Fixed orthonormal sensor templates; camera noise is independent per frame.
    fixed_rng = torch.Generator().manual_seed(530)
    sensor = torch.linalg.qr(torch.randn(64, 7, generator=fixed_rng)).Q
    image = (3. * history @ sensor.T + 0.025 * torch.randn(n, 64, generator=generator))
    base = 0.8 * state + 0.15 * state.roll(1, dims=1)
    world = base.clone()
    if group != "source":
        # One shared dynamics correction and one whose sign depends on regime.
        signed = 1. if group == "majority" else -1.6
        world[:, 0] += 0.80 * state[:, 2] + signed * 0.80 * state[:, 3]
        world[:, 1] += 0.55 * state[:, 4] + signed * 0.45 * state[:, 5]
    return image.view(-1, 1, 8, 8), history, world


def teacher(history, z):
    """Fixed two-action head conditioning on world and a direct history route."""
    u = z[:, :2] + 0.15 * z[:, 2:4] + 0.20 * history[:, 4:6]
    return torch.tanh(u) + 0.20 * u


def features(model, batch):
    image, history, world = batch
    with torch.no_grad():
        x = model.features(image)
        base = model.world_head(x)
    return x, history, world, base


def risk(data, delta, kind):
    x, history, world, base = data
    estimate = base + x @ delta.T
    if kind == "world":
        return (estimate - world).square().mean()
    return (teacher(history, estimate) - teacher(history, world)).square().mean()


def grad(data, kind):
    delta = torch.zeros(6, WIDTH, requires_grad=True)
    return torch.autograd.grad(risk(data, delta, kind), delta)[0]


def weighted(first, second):
    return (1. - MINORITY) * first + MINORITY * second


def run(arch, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(83121 + seed)
    source = sample(generator, 1200, "source")
    adapt, calibration, test = [
        [sample(generator, n, group) for group in ("majority", "minority")]
        for n in (256, 256, 1536)]
    model = WorldModel(arch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0001)
    for _ in range(90):
        indices = torch.randint(len(source[0]), (64,), generator=generator)
        loss = (model(source[0][indices]) - source[2][indices]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    adapt, calibration, test = [[features(model, b) for b in split]
                                for split in (adapt, calibration, test)]
    # SGD step on world loss only. At initialization, Delta W = B @ A, B = 0:
    # training B with a fixed row frame A gives exactly -lr * step @ A.T @ A.
    step = weighted(*[grad(group, "world") for group in adapt])
    probe = grad(calibration[1], "action")
    cov = weighted(*[group[0].T @ group[0] / len(group[0]) for group in adapt])
    lipschitz = 2. * torch.linalg.eigvalsh(cov)[-1].item() / 6.
    mirrors = frames_for_step(step, probe, RANK)
    rng = torch.Generator().manual_seed(15573 + seed)
    random_frames = [torch.linalg.qr(torch.randn(WIDTH, RANK, generator=rng)).Q
                     for _ in range(24)]
    zero = torch.zeros_like(step)
    base_action = [risk(group, zero, "action").item() for group in test]
    base_world = weighted(*[risk(group, zero, "world").item() for group in test])

    def measure(frame, relative_lr):
        lr = relative_lr / lipschitz
        delta = -lr * (step @ frame) @ frame.T
        action_gains = [base - risk(group, delta, "action").item()
                        for group, base in zip(test, base_action)]
        world_gain = base_world - weighted(*[risk(group, delta, "world").item()
                                              for group in test])
        return dict(forecast=lr * slope(probe, step, frame),
                    total_only=lr * slope(step, step, frame),
                    group_only=lr * slope(probe, probe, frame),
                    minority_gain=action_gains[1], majority_gain=action_gains[0],
                    heldout_joint_world_gain=world_gain, matrix_step_norm=delta.norm().item())

    by_step = []
    for relative_lr in STEPS:
        paired = {side: measure(mirrors[side], relative_lr) for side in ("plus", "minus")}
        arms = [measure(frame, relative_lr) for frame in random_frames]
        obs = np.array([arm["minority_gain"] for arm in arms])
        pred = np.array([arm["forecast"] for arm in arms])
        ranks = {key: float(spearmanr([arm[key] for arm in arms], obs).statistic)
                 for key in ("forecast", "total_only", "group_only")}
        by_step.append(dict(relative_lr=relative_lr, learning_rate=relative_lr/lipschitz,
                            paired=paired, random_arms=arms, rank_correlation=ranks,
                            sign_correct=int(sum((pred > 0) == (obs > 0))),
                            observed_worsening=int(sum(obs < 0)),
                            worsening_recalled=int(sum((obs < 0) & (pred < 0)))))
    return dict(architecture=arch, seed=seed, test_base_action=base_action,
                test_base_world=base_world, step_results=by_step)


def summarize(rows):
    result = []
    for arch in sorted({row["architecture"] for row in rows}):
        selected = [row for row in rows if row["architecture"] == arch]
        for index, relative_lr in enumerate(STEPS):
            cells = [row["step_results"][index] for row in selected]
            pairs = [cell["paired"] for cell in cells]
            weaker = sum(c["observed_worsening"] for c in cells)
            correct = sum(c["sign_correct"] for c in cells)
            n = sum(len(c["random_arms"]) for c in cells)
            rho = {score: float(np.median([c["rank_correlation"][score] for c in cells]))
                   for score in ("forecast", "total_only", "group_only")}
            result.append(dict(architecture=arch, relative_lr=relative_lr, seeds=len(selected),
                random_arms=n, spearman_median_across_seeds=rho,
                random_sign_accuracy=correct/n, always_improve_accuracy=1-weaker/n,
                random_worsen_count=weaker, random_worsen_recalled=sum(c["worsening_recalled"] for c in cells),
                paired_order_correct=sum(p["plus"]["minority_gain"] > p["minus"]["minority_gain"] for p in pairs),
                matched_budget_max_relative_error=max(abs(p["plus"]["total_only"]-p["minus"]["total_only"])
                                                      / p["plus"]["total_only"] for p in pairs),
                mirror_mean_minority_gain={side: float(np.mean([p[side]["minority_gain"] for p in pairs]))
                                           for side in ("plus","minus")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results/local_geometry.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for architecture in ("cnn", "resnet", "transformer"):
        for seed in SEEDS:
            rows.append(run(architecture, seed))
            print(architecture, seed, flush=True)
    payload = dict(architecture_test="synthetic source-trained world predictors",
                   forecast="independent calibration subgroup action loss gradient paired with adaptation world gradient",
                   seed_unit="independent initialization and all data draws; directions within a seed are dependent",
                   steps_relative_to_full_world_hessian=STEPS,
                   subgroup_mixture_weight=MINORITY, rank=RANK, sizes_per_group=[256,256,1536],
                   summary=summarize(rows), runs=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(args.out)
