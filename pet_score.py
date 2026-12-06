"""Evaluate locked models once on the official test panel and the write-intervention panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pet_cache import load_pet_cache
from pet_encoder import load_encoder
from pet_mechanism import match_write_test
from pet_train import arm_outputs, evaluate, make_arm


def score_study(directory=Path("replay/pet_study"), device=None):
    directory = Path(directory)
    choices = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    models = torch.load(directory / "selected.pt", map_location="cpu", weights_only=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    model = load_encoder(device)
    old = nn.Linear(192, 37).to(device).requires_grad_(False)
    old.load_state_dict(models["old"])
    base = nn.Linear(192, 1)
    base.load_state_dict(models["base"])
    test = load_pet_cache("test", device=device)
    cal = load_pet_cache("cal", device=device)
    arrays = {f"{role}_{key}": np.asarray(panel[key]) for role, panel in (("test", test), ("cal", cal))
              for key in ("ids", "rows", "breeds")}
    arrays["spectrum"] = models["spectrum"].numpy()
    seeds = choices["seeds"]
    arrays["seeds"] = seeds
    families = ["head", "free", "safe", "sham", "post", "lwf"]
    arrays["families"] = families
    test_results = {k: [] for k in ("old_logits", "iou", "bce", "write_rms")}
    calibration = {}
    for seed in seeds:
        s = str(seed)
        per_arm = {key: [] for key in test_results}
        for family in families:
            arm = choices["choices"][s][family]["arm"]
            state = models["states"][s][family]
            net = make_arm(base, arm, seed, projector=state.get("projector")).to(device)
            net.load_state_dict(state)
            output = evaluate(model, old, net, test)
            for key in per_arm:
                per_arm[key].append(output[key].numpy())
            if family == "free":
                counterfactuals = match_write_test(model, old, net, cal, models["basis"], models["shams"][s])
                for key, value in counterfactuals.items():
                    calibration.setdefault(key, []).append(value.numpy())
            if seed == seeds[0] and family in ("free", "head", "post"):
                # First official-test panel image in the pre-fixed order.
                with torch.no_grad():
                    _, logits, _ = arm_outputs(model, old, net, test["tokens"][:1].to(device))
                    grid = logits.reshape(1, 1, 14, 14)
                    mask = F.interpolate(grid, size=(224, 224), mode="bilinear", align_corners=False)
                    arrays[f"example_{family}"] = (mask[0, 0] >= 0).cpu().numpy()
        for key in per_arm:
            test_results[key].append(np.stack(per_arm[key]))
    arrays["example_truth"] = test["masks"][0].numpy()
    arrays.update({key: np.stack(rows) for key, rows in test_results.items()})
    arrays.update({f"cal_{key}": np.stack(rows) for key, rows in calibration.items()})
    np.savez_compressed(directory / "scores.npz", **arrays)
    return directory / "scores.npz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("replay/pet_study"))
    args = parser.parse_args()
    print(score_study(args.directory))
