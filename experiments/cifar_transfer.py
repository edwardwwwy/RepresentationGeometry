"""Evaluate paired rank-two adapters on a grayscale-to-colour CIFAR-10 shift."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

try:
    from .geometry import mirror_frames, slope
except ImportError:
    from geometry import mirror_frames, slope


VEHICLES = (0, 1, 8, 9)
Q = 0.20
RANK = 2
STEPS = (0, 1, 5, 20, 100)
PARTITION_SEED = 240612


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(24, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(40, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48),
            nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pointwise = nn.Conv2d(48, 64, 1)
        self.head = nn.Linear(64, 10)

    def classify_tokens(self, tokens, weight):
        hidden = F.linear(tokens, weight, self.pointwise.bias).relu()
        return self.head(hidden.mean(dim=1))

    def forward(self, images):
        activations = self.pointwise(self.stem(images)).relu().mean(dim=(2, 3))
        return self.head(activations)


def split_training(labels):
    generator = np.random.default_rng(PARTITION_SEED)
    parts = [[], [], []]
    for label in range(10):
        indices = generator.permutation(np.flatnonzero(labels == label))
        for pool, group in zip(parts, np.split(indices, [3000, 3500])):
            pool.extend(group.tolist())
    return [np.asarray(pool, dtype=np.int64) for pool in parts]


def load_data(root, device, source_colour):
    train = CIFAR10(root=root, train=True, download=False)
    test = CIFAR10(root=root, train=False, download=False)
    labels = np.asarray(train.targets)
    source, calibration, adaptation = split_training(labels)
    assert len(np.unique(np.concatenate((source, calibration, adaptation)))) == len(train)

    def materialize(data, targets, selection, grayscale=False):
        images = torch.from_numpy(data[selection]).to(device).permute(0, 3, 1, 2).float().div_(255)
        if grayscale:
            coeff = torch.tensor([.299, .587, .114], device=device).view(1, 3, 1, 1)
            images = (images * coeff).sum(dim=1, keepdim=True).expand(-1, 3, -1, -1)
        return ((images - .5) / .25).contiguous(memory_format=torch.channels_last), torch.as_tensor(
            targets[selection], dtype=torch.long, device=device
        )

    pools = {
        "source": materialize(train.data, labels, source, grayscale=source_colour == "gray"),
        "calibration": materialize(train.data, labels, calibration),
        "adaptation": materialize(train.data, labels, adaptation),
        "test": materialize(test.data, np.asarray(test.targets), np.arange(len(test))),
    }
    digest = {name: hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
              for name, idx in zip(("source", "calibration", "adaptation"), (source, calibration, adaptation))}
    return pools, digest


def fit_source(model, pool, seed, steps):
    images, labels = pool
    generator = torch.Generator(device=images.device).manual_seed(701 + seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    model.train()
    for step in range(steps):
        ids = torch.randint(len(labels), (160,), device=images.device, generator=generator)
        logits = model(images[ids])
        loss = F.cross_entropy(logits, labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval().requires_grad_(False)


@torch.no_grad()
def split_features(model, pool):
    images, labels = pool
    tokens = torch.cat([model.stem(batch).flatten(2).transpose(1, 2).contiguous()
                        for batch in images.split(256)])
    vehicles = torch.isin(labels, torch.tensor(VEHICLES, device=labels.device))
    return {"animals": (tokens[~vehicles], labels[~vehicles]),
            "vehicles": (tokens[vehicles], labels[vehicles])}


def group_gradient(model, weight, group):
    grad = torch.zeros_like(weight)
    tokens, labels = group
    for x, y in zip(tokens.split(256), labels.split(256)):
        loss = F.cross_entropy(model.classify_tokens(x, weight), y, reduction="sum")
        grad += torch.autograd.grad(loss, weight)[0].detach()
    return grad / len(labels)


@torch.no_grad()
def evaluate(model, weight, groups):
    metrics = {}
    for name, (tokens, labels) in groups.items():
        logits = torch.cat([model.classify_tokens(x, weight) for x in tokens.split(512)])
        metrics[name] = {"ce": F.cross_entropy(logits, labels).item(),
                         "acc": (logits.argmax(1) == labels).float().mean().item()}
    return metrics


def fit_adapter(model, base, frame, groups, batches, evaluation, lr):
    # Both factors train. At initialization the B derivative is the only nonzero one.
    a = frame.T.contiguous().clone().requires_grad_()
    b = torch.zeros(base.shape[0], frame.shape[1], device=base.device, requires_grad=True)
    optimizer = torch.optim.SGD([a, b], lr=lr)
    history = {0: evaluate(model, base, evaluation)}
    for step, (animal_ids, vehicle_ids) in enumerate(batches, 1):
        weight = base + b @ a
        loss = 0
        for group, indices, mix in (("animals", animal_ids, 1 - Q), ("vehicles", vehicle_ids, Q)):
            tokens, labels = groups[group]
            logits = model.classify_tokens(tokens[indices], weight)
            loss = loss + mix * F.cross_entropy(logits, labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in STEPS:
            history[step] = evaluate(model, base + b @ a, evaluation)
    return history


def run_seed(seed, pools, source_steps, lr):
    device = pools["source"][0].device
    torch.manual_seed(seed)
    model = SmallCNN().to(device, memory_format=torch.channels_last)
    fit_source(model, pools["source"], seed, source_steps)
    frozen = {key: split_features(model, pools[key]) for key in ("calibration", "adaptation", "test")}
    base = model.pointwise.weight[:, :, 0, 0].detach().contiguous()
    full = base.clone().requires_grad_()
    gradients = {name: group_gradient(model, full, group)
                 for name, group in frozen["calibration"].items()}
    joint = (1 - Q) * gradients["animals"] + Q * gradients["vehicles"]
    frames = mirror_frames(gradients["animals"], gradients["vehicles"], Q, RANK)
    generator = torch.Generator(device=device).manual_seed(seed + 15001)
    frames["random"] = torch.linalg.qr(torch.randn(base.shape[1], RANK, generator=generator, device=device))[0]
    generator.manual_seed(seed + 25001)
    batches = [tuple(torch.randint(len(frozen["adaptation"][group][1]), (128,),
                                   generator=generator, device=device)
                     for group in ("animals", "vehicles")) for _ in range(max(STEPS))]
    calibration = {
        name: {"joint": slope(joint, joint, frame),
               **{group: slope(grad, joint, frame) for group, grad in gradients.items()}}
        for name, frame in frames.items()
    }
    traces = {name: fit_adapter(model, base, frame, frozen["adaptation"], batches, frozen["test"], lr)
              for name, frame in frames.items()}
    return {"seed": seed, "calibration_slopes": calibration, "test": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Parent of torchvision's cifar-10-batches-py")
    parser.add_argument("--output", type=Path, default=Path("results/cifar_transfer.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    parser.add_argument("--source-steps", type=int, default=360)
    parser.add_argument("--source-colour", choices=("gray", "rgb"), default="gray")
    parser.add_argument("--lr", type=float, default=.08)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    device = torch.device(args.device)
    pools, digest = load_data(args.data, device, args.source_colour)
    result = {
        "dataset": "torchvision.datasets.CIFAR10 verified python batches",
        "partition_seed": PARTITION_SEED, "partition_sha256_int64_le": digest,
        "source_colour": args.source_colour, "source_steps": args.source_steps,
        "source_batch": 160, "per_group_batch": 128,
        "lr": args.lr, "rank": RANK, "vehicle_weight": Q, "checkpoint_steps": STEPS,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "seeds": args.seeds, "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        run = run_seed(seed, pools, args.source_steps, args.lr)
        result["runs"].append(run)
        result["elapsed_seconds"] = time.perf_counter() - start
        interim = args.output.with_suffix(".tmp")
        interim.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(interim, args.output)
        print(f"seed {seed} complete after {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
