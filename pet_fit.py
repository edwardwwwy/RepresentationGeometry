"""Fit the Oxford-IIIT Pet arms and freeze all choices on validation images."""

import json
from pathlib import Path

import torch

from pet_analysis import select_checkpoints
from pet_cache import load_pet_cache
from pet_encoder import load_encoder
from pet_geometry import fit_breed_head, sensitivity_basis, sham_basis
from pet_train import ARMS, prepare_seg_head, train_arm


SEEDS = (9131, 9132)


def _cpu_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def fit_study(output_dir=Path("replay/pet_study")):
    """Fit using only source, adaptation and validation panels; return selection metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    model = load_encoder(device)
    source, adapt, val = [load_pet_cache(role, device=device)
                          for role in ("source", "adapt", "val")]
    print(f"Fitting frozen breed head and common segmentation head on {device}", flush=True)
    old, breed_fit = fit_breed_head(model, source, val, device)
    del source
    base = prepare_seg_head(model, adapt)
    print("Estimating breed-logit patch sensitivities", flush=True)
    basis, spectrum = sensitivity_basis(model, old, adapt, device)
    shams = {str(seed): sham_basis(seed) for seed in SEEDS}
    identity = torch.eye(basis.shape[0], dtype=basis.dtype)
    safe = identity - basis @ basis.T
    selection = {"seeds": list(SEEDS), "choices": {}, "history": {}, "breed_fit": breed_fit}
    selected_states = {}
    for seed in SEEDS:
        key = str(seed)
        sham = identity - shams[key] @ shams[key].T
        histories, states = {}, {}
        for arm in ARMS:
            print(f"Fitting seed {seed}, arm {arm}", flush=True)
            run = train_arm(model, old, base, adapt, val, arm, seed,
                            projector={"safe": safe, "sham": sham}.get(arm))
            histories[arm], states[arm] = run["history"], run["states"]
        choices = select_checkpoints(histories)
        selection["choices"][key] = choices
        selection["history"][key] = histories
        selected_states[key] = {family: states[row["arm"]][row["epoch"]]
                                for family, row in choices.items()}
    weights = {"old": _cpu_state(old), "base": _cpu_state(base), "basis": basis,
               "spectrum": spectrum, "shams": shams, "states": selected_states}
    torch.save(weights, output_dir / "selected.pt")
    (output_dir / "selection.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved locked choices and weights to {output_dir}", flush=True)
    return selection


if __name__ == "__main__":
    fit_study()
