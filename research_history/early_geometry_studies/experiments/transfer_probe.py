"""Probe the original frozen digit encoders on Fashion-MNIST garment labels."""

import argparse
import copy
import gzip
import hashlib
import json
import os
import struct
import urllib.request
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import digits
else:
    import digits


REVISION = "b2617bb6d3ffa2e429640350f613e3291e10b141"
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
ARMS = ("base", "plus", "minus", "top", "random")
RIDGE = 0.01
SPLIT_SEED = 73201


def fetch_idx(name, local, cache):
    path = local / name if local is not None and (local / name).exists() else cache / name
    url = f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{REVISION}/data/fashion/{name}"
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
    if hashlib.md5(payload).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Invalid Fashion-MNIST checksum: {name}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
    data = gzip.decompress(payload)
    dimensions = data[3]
    if data[:3] != b"\x00\x00\x08" or dimensions not in (1, 3):
        raise ValueError(f"Invalid IDX header in {name}")
    shape = struct.unpack_from(">" + "I" * dimensions, data, offset=4)
    values = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dimensions).reshape(shape)
    return values, hashlib.sha256(payload).hexdigest()


def prepare(local, cache, device):
    arrays, hashes = {}, {}
    for name in CHECKSUMS:
        arrays[name], hashes[name] = fetch_idx(name, local, cache)
    train_y = arrays["train-labels-idx1-ubyte.gz"]
    rng = np.random.default_rng(SPLIT_SEED)
    ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(train_y == c), 600, replace=False)
                                  for c in range(10)]))

    def canvas(values):
        images = torch.tensor(values, device=device).float().unsqueeze(1) / 255
        reduced = F.interpolate(images, size=(8, 8), mode="area")
        return F.pad(reduced, (1, 1, 1, 1))

    train_x = canvas(arrays["train-images-idx3-ubyte.gz"][ids])
    test_x = canvas(arrays["t10k-images-idx3-ubyte.gz"])
    left, right = test_x.clone(), test_x.clone()
    left[:, 0, :5, 0] = 1
    right[:, 0, :5, -1] = 1
    train_y = torch.tensor(train_y[ids]).long()
    test_y = torch.tensor(arrays["t10k-labels-idx1-ubyte.gz"]).long()
    return ((train_x, train_y), ({"clean": test_x, "left": left, "right": right}, test_y),
            {"source_revision": REVISION, "gzip_sha256": hashes,
             "training_indices_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()})


@torch.inference_mode()
def probe(model, frame, factor, training, testing):
    x, y = training
    test_images, targets = testing
    # Keep the original CPU digit training untouched.
    evaluation_model = copy.deepcopy(model).eval().to(x.device)
    if frame is not None:
        frame, factor = frame.to(x.device), factor.to(x.device)

    def encode(images):
        return torch.cat([evaluation_model(batch, frame, factor)[1].cpu()
                          for batch in images.split(256)]).double()

    train_z = encode(x)
    mean_z = train_z.mean(0)
    scale = train_z.std(0, correction=0).clamp_min(1e-8)
    standardized = (train_z - mean_z) / scale
    labels = F.one_hot(y, 10).double()
    mean_y = labels.mean(0)
    gram = standardized.T @ standardized
    coef = torch.linalg.solve(gram + (len(y) * RIDGE) * torch.eye(len(scale), dtype=torch.float64),
                              standardized.T @ (labels - mean_y))
    metrics = {}
    for name, images in test_images.items():
        scores = ((encode(images) - mean_z) / scale) @ coef + mean_y
        predictions = scores.argmax(dim=1)
        counts = torch.bincount(10 * targets + predictions, minlength=100).reshape(10, 10)
        metrics[name] = dict(accuracy=counts.diag().sum().item() / len(targets),
                             per_class=(counts.diag() / counts.sum(1).double()).tolist(),
                             confusion_counts=counts.tolist())
    return metrics


def summarize(runs):
    summary = {}
    for arch in dict.fromkeys(row["arch"] for row in runs):
        rows = [row["arms"] for row in runs if row["arch"] == arch]
        means = {name: {} for name in ARMS}
        for name in ARMS:
            for condition in ("clean", "left", "right"):
                entries = [arms[name][condition] for arms in rows]
                means[name][condition] = dict(
                    accuracy=float(np.mean([entry["accuracy"] for entry in entries])),
                    per_class=np.mean([entry["per_class"] for entry in entries], axis=0).tolist(),
                )
        differences = np.array([arms["plus"]["clean"]["accuracy"] - arms["minus"]["clean"]["accuracy"]
                                for arms in rows])
        summary[arch] = dict(arm_means=means, clean_mean_plus_minus=float(differences.mean()),
                             wins=int(sum(differences > 0)), ties=int(sum(differences == 0)),
                             losses=int(sum(differences < 0)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="optional local folder of official compressed IDX files")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "fashion-mnist")
    parser.add_argument("--out", type=Path, default=Path("results/transfer_probe.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--arch", choices=("cnn", "transformer"), nargs="+", default=["cnn", "transformer"])
    parser.add_argument("--seeds", type=int, nargs="+", default=digits.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, test, source = prepare(args.data, args.cache, args.device)
    digit_data, _ = digits.datasets()
    result = dict(protocol=dict(ridge=RIDGE, training_per_class=600, train_selection_seed=SPLIT_SEED,
                                test_count=len(test[1]), resize="28x28 to 8x8 area then zero pad",
                                arms=ARMS, seeds=args.seeds, arch=args.arch, mark="rows 0:5 at x=0 or 9",
                                training_device="cpu", feature_device=args.device, threads=args.threads,
                                torch=torch.__version__, numpy=np.__version__, **source), runs=[])
    for arch in args.arch:
        for seed in args.seeds:
            arms = {}

            def record(name, model, frame, factor):
                if name in ARMS:
                    arms[name] = probe(model, frame, factor, train, test)

            replay = digits.run(arch, seed, digit_data, on_checkpoint=record)
            digit_ce = {a: replay["arms"][a]["steps"]["40"]["minor"] for a in ARMS if a != "base"}
            result["runs"].append(dict(arch=arch, seed=seed, arms=arms, digit_replay_ce=digit_ce))
            print(f"{arch} {seed} completed", flush=True)
    result["summary"] = summarize(result["runs"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    temp = args.out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(args.out)


if __name__ == "__main__":
    main()
