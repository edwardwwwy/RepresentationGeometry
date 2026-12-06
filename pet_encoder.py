"""Frozen ImageNet DeiT-Tiny split immediately before its last transformer block."""

import hashlib
from pathlib import Path

import timm
import torch


MODEL_NAME = "deit_tiny_patch16_224"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth"
WEIGHTS_SHA256 = "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97"


def load_encoder(device="cpu"):
    """Load the authors' 224px, single-CLS-token checkpoint (timm 1.0.22)."""
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_URL.rsplit("/", 1)[1]
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(checkpoint), hash_prefix=WEIGHTS_SHA256)
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected DeiT checkpoint contents: {checkpoint}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def penultimate_tokens(model, images):
    """Return CLS followed by 14×14 patch tokens after block 11, before final norm."""
    x = model.patch_embed(images)
    x = model._pos_embed(x)
    x = model.norm_pre(model.patch_drop(x))
    for block in model.blocks[:-1]:
        x = block(x)
    return x


def final_tokens(model, tokens):
    """Apply frozen block 12 and LayerNorm, preserving gradients to input tokens."""
    return model.norm(model.blocks[-1](tokens))
