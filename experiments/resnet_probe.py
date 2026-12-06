"""Test the first exact-budget LoRA step inside an ImageNet ResNet-18."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from .geometry import frames_for_step, slope


VEHICLE_IDS = (0, 1, 8, 9)
WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
GROUP_WEIGHT = .20
STEP_SIZE = .05
READOUT_REG = .10


def select_pools(labels, seed):
    """Independently redraw three mutually disjoint sets within each seed."""
    random = np.random.default_rng(seed)
    pools = {k: [] for k in ("readout", "calibration", "step")}
    for label in range(10):
        ids = random.permutation(np.flatnonzero(labels == label))
        pools["readout"].extend(ids[:128])
        if label in VEHICLE_IDS:
            pools["calibration"].extend(ids[128:192])
        pools["step"].extend(ids[192:224])
    pools = {k: np.asarray(v, dtype=np.int64) for k, v in pools.items()}
    assert len(np.unique(np.concatenate(list(pools.values())))) == sum(map(len, pools.values()))
    return pools


class ResidualNetwork:
    def __init__(self, device):
        self.weights = ResNet18_Weights.IMAGENET1K_V1
        # torchvision checks the official name hash on download. Verify cached bytes too.
        self.net = resnet18(weights=self.weights, progress=False).eval().requires_grad_(False)
        weight_path = Path(torch.hub.get_dir()) / "checkpoints" / self.weights.url.rsplit("/", 1)[1]
        if hashlib.sha256(weight_path.read_bytes()).hexdigest() != WEIGHT_SHA256:
            raise ValueError("ImageNet checkpoint SHA-256 mismatch")
        self.net.fc = nn.Identity()
        self.net.to(device, memory_format=torch.channels_last)
        self.device = device
        self.transform = self.weights.transforms()
        self.block = self.net.layer4[0]
        self.base = self.block.downsample[0].weight.detach()[:, :, 0, 0].contiguous()

    def before_projection(self, images):
        n = self.net
        z = n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(images)))))))
        residual = self.block.bn2(self.block.conv2(self.block.relu(self.block.bn1(self.block.conv1(z)))))
        # A stride-two 1x1 projection sees precisely the even spatial indices.
        return z[:, :, ::2, ::2], residual

    def after_projection(self, sampled, residual, matrix):
        projected = self.block.downsample[1](F.conv2d(sampled, matrix[:, :, None, None]))
        features = self.net.layer4[1](F.relu(projected + residual))
        return self.net.avgpool(features).flatten(1)

    @torch.no_grad()
    def cache(self, dataset, indices, batch=64):
        # Store each image's float32 features exactly once on the selected device.
        n = len(indices)
        sampled = torch.empty((n, 256, 7, 7), device=self.device, memory_format=torch.channels_last)
        residual = torch.empty((n, 512, 7, 7), device=self.device, memory_format=torch.channels_last)
        pooled = torch.empty(n, 512, device=self.device)
        raw = torch.from_numpy(dataset.data)
        for offset in range(0, n, batch):
            cut = slice(offset, min(offset + batch, n))
            images = raw[indices[cut]].permute(0, 3, 1, 2).to(self.device)
            images = self.transform(images).contiguous(memory_format=torch.channels_last)
            x, main = self.before_projection(images)
            sampled[cut], residual[cut] = x, main
            pooled[cut] = self.after_projection(sampled[cut], residual[cut], self.base)
            if offset == 0:
                torch.testing.assert_close(pooled[cut], self.net(images), atol=.0001, rtol=.0001)
        labels = torch.as_tensor(np.asarray(dataset.targets)[indices], device=self.device, dtype=torch.long)
        return sampled, residual, pooled, labels


def fit_readout(features, labels):
    mean = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(.01)
    x = (features - mean) / scale
    coefficient = torch.zeros(512, 10, device=x.device, requires_grad=True)
    bias = torch.zeros(10, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficient, bias], max_iter=45, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-6, tolerance_change=1e-8)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(x @ coefficient + bias, labels) + .5 * READOUT_REG * coefficient.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        w = coefficient / scale[:, None]
        b = bias - mean @ w
    return w, b


def gradient(network, cache, ids, readout, mixed):
    x, residual, _, labels = cache
    w, b = readout
    weight = network.base.clone().requires_grad_()
    grad = torch.zeros_like(weight)
    vehicles = torch.isin(labels[ids], torch.tensor(VEHICLE_IDS, device=ids.device))
    if mixed:
        groups = ((ids[vehicles], GROUP_WEIGHT), (ids[~vehicles], 1 - GROUP_WEIGHT))
    else:
        assert vehicles.all()
        groups = ((ids, 1.),)
    for rows, group_weight in groups:
        for chunk in rows.split(64):
            features = network.after_projection(x[chunk], residual[chunk], weight)
            loss = F.cross_entropy(features @ w + b, labels[chunk], reduction="sum")
            grad += torch.autograd.grad(loss, weight)[0] * (group_weight / len(rows))
    return grad


@torch.no_grad()
def score(network, cache, readout, matrix=None):
    x, residual, pooled, labels = cache
    w, b = readout
    if matrix is None:
        logits = pooled @ w + b
    else:
        logits = torch.cat([network.after_projection(a, c, matrix) @ w + b
                            for a, c in zip(x.split(96), residual.split(96))])
    loss = F.cross_entropy(logits, labels, reduction="none")
    correct = (logits.argmax(1) == labels).double()
    vehicles = torch.isin(labels, torch.tensor(VEHICLE_IDS, device=labels.device))
    result = {group: {"ce": loss[mask].double().mean().item(), "accuracy": correct[mask].mean().item()}
              for group, mask in (("vehicle", vehicles), ("animal", ~vehicles))}
    result["mixture_ce"] = GROUP_WEIGHT * result["vehicle"]["ce"] + (1 - GROUP_WEIGHT) * result["animal"]["ce"]
    return result


def run_seed(seed, pools, image_ids, train, test, network):
    ids = {k: torch.tensor(np.searchsorted(image_ids, v), device=network.device) for k, v in pools.items()}
    readout = fit_readout(train[2][ids["readout"]], train[3][ids["readout"]])
    actual = gradient(network, train, ids["step"], readout, mixed=True)
    calibration = gradient(network, train, ids["calibration"], readout, mixed=False)
    frames = frames_for_step(actual, calibration, 2)
    data = {"seed": seed,
            "split_sha256_le64": {k: hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for k, v in pools.items()},
            "step_gradient_norm_sq": actual.square().sum().item(),
            "before": score(network, test, readout), "frames": {}}
    for name, frame in frames.items():
        # Literal SGD on B at B=0, A=frame.T, LoRA scale 1. The A step is zero.
        updated = network.base - STEP_SIZE * (actual @ frame) @ frame.T
        data["frames"][name] = {"actual_budget": slope(actual, actual, frame),
                                "calibration_vehicle_slope": slope(calibration, actual, frame),
                                "test": score(network, test, readout, updated)}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/resnet_probe.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tick = time.perf_counter()
    device = torch.device(args.device)
    network = ResidualNetwork(device)
    train = CIFAR10(root=args.data, train=True, download=False)
    test = CIFAR10(root=args.data, train=False, download=False)
    seeds = range(101, 106)
    pools = {s: select_pools(np.asarray(train.targets), s) for s in seeds}
    ids = np.unique(np.concatenate([v for selection in pools.values() for v in selection.values()]))
    train_cache = network.cache(train, ids)
    test_cache = network.cache(test, np.arange(len(test)))
    print(f"Cached {len(ids)} training images and {len(test)} test images", flush=True)
    result = {"weights": network.weights.name, "url": network.weights.url, "sha256": WEIGHT_SHA256,
              "adapted_layer": "layer4.0.downsample.0", "rank": 2, "step_size": STEP_SIZE,
              "vehicle_weight": GROUP_WEIGHT, "readout_l2": READOUT_REG,
              "readout_images_per_class": 128, "calibration_images_per_vehicle_class": 64,
              "step_images_per_class": 32, "seeds": list(seeds),
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "runs": []}
    for seed in seeds:
        result["runs"].append(run_seed(seed, pools[seed], ids, train_cache, test_cache, network))
        print(f"Finished seed {seed} after {time.perf_counter() - tick:.1f}s", flush=True)
    result["elapsed_seconds"] = time.perf_counter() - tick
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
