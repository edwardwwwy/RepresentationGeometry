"""Cache the frozen prefix of DeiT-Tiny for five Oxford-IIIT Pet panels."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from pet_data import _PANEL_SHA256, make_pet_panels
from pet_encoder import WEIGHTS_SHA256, load_encoder, penultimate_tokens


ROLES = ("source", "adapt", "cal", "val", "test")
_VIEW = "RGB-224x224-bicubic-ImageNet; trimap-nearest:1=fg,2=bg,3=ignore"


def _digest(tensor):
    return sha256(memoryview(tensor.contiguous().numpy())).hexdigest()


def _validate(cache, role):
    meta = cache["meta"]
    rows = cache["rows"].numpy().astype("<i8", copy=False)
    if (meta["role"] != role or meta["weights_sha256"] != WEIGHTS_SHA256 or meta["view"] != _VIEW
            or sha256(rows.tobytes()).hexdigest() != _PANEL_SHA256[role]):
        raise ValueError(f"{role}: incompatible split, image view or DeiT weights")
    if not (len(cache["ids"]) == len(rows) and cache["tokens"].shape == (len(rows), 197, 192)
            and cache["masks"].shape == (len(rows), 224, 224)):
        raise ValueError(f"{role}: incomplete feature cache")
    for field in ("tokens", "masks", "breeds"):
        if _digest(cache[field]) != meta[f"{field}_sha256"]:
            raise ValueError(f"{role}: checksum mismatch in {field}")
    if sha256("\n".join(cache["ids"]).encode()).hexdigest() != meta["names_sha256"]:
        raise ValueError(f"{role}: checksum mismatch in filenames")


def _build_panel(role, panel, model, path, device):
    rows = torch.from_numpy(panel.ids.copy())
    names = panel.image_names.tolist()
    tokens = torch.empty((len(rows), 197, 192), dtype=torch.float32)
    masks = torch.empty((len(rows), 224, 224), dtype=torch.uint8)
    breeds = torch.empty(len(rows), dtype=torch.long)
    start = 0
    with torch.no_grad():
        for rgb, breed, mask, official_row in DataLoader(panel, batch_size=48, shuffle=False):
            end = start + len(rgb)
            if not torch.equal(official_row, rows[start:end]):
                raise ValueError(f"{role}: unexpected image order")
            tokens[start:end] = penultimate_tokens(model, rgb.to(device)).cpu()
            masks[start:end], breeds[start:end] = mask, breed
            start = end
    if start != len(rows) or not torch.isfinite(tokens).all():
        raise ValueError(f"{role}: incomplete or nonfinite features")
    np.testing.assert_array_equal(breeds.numpy(), panel.breeds)
    cache = {"tokens": tokens, "masks": masks, "breeds": breeds, "rows": rows, "ids": names}
    meta = {"role": role, "view": _VIEW, "weights_sha256": WEIGHTS_SHA256,
            "panel_sha256": _PANEL_SHA256[role], "names_sha256": sha256("\n".join(names).encode()).hexdigest()}
    meta.update({f"{k}_sha256": _digest(cache[k]) for k in ("tokens", "masks", "breeds")})
    cache["meta"] = meta
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=role+"-", suffix=".partial", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(cache, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_pet_caches(roles=ROLES, cache_dir=Path("replay/pet_cache"), data_root="data",
                     device=None, rebuild=False):
    """Build missing panels with a single frozen backbone; return ordered role-to-path mapping."""
    roles = tuple(roles)
    if any(role not in ROLES for role in roles):
        raise ValueError(f"Choose from {ROLES}")
    paths = {role: Path(cache_dir) / (role + ".pt") for role in roles}
    missing = [role for role, path in paths.items() if rebuild or not path.is_file()]
    if missing:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        panels = make_pet_panels(data_root, download=True)
        model = load_encoder(device)
        for role in missing:
            _build_panel(role, panels[role], model, paths[role], device)
    return paths


def load_pet_cache(role, cache_dir=Path("replay/pet_cache"), data_root="data", device=None, rebuild=False):
    """Load one validated CPU tensor panel; extract it from the raw data if absent."""
    path = build_pet_caches((role,), cache_dir, data_root, device, rebuild)[role]
    cache = torch.load(path, map_location="cpu", weights_only=True)
    _validate(cache, role)
    return cache
