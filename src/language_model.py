"""Frozen, revision-pinned Qwen2.5 base model for next-token experiments."""

import hashlib
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from project_paths import PROJECT_ROOT


MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
# Hashes cover the tokenization and weights used by the archived Qwen experiments.
FILES = {
    "config.json": "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def load_model(device=None):
    """Load official safetensors; GEOMETRY_QWEN_DIR optionally points to an offline copy."""
    override = os.environ.get("GEOMETRY_QWEN_DIR")
    local_copy = PROJECT_ROOT / "local_runs" / "model_weights" / "Qwen2.5-1.5B"
    if override:
        source = Path(override)
    elif local_copy.is_dir():
        source = local_copy
    else:
        source = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(FILES)))
    for name, expected in FILES.items():
        with (source / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {name} at {source}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=dtype, attn_implementation="sdpa",
    ).to(device).eval().requires_grad_(False)
    model.config.use_cache = False
    return model, tokenizer


def get_blocks(model):
    """Residual blocks in forward order; a forward hook observes post-block activations."""
    return model.model.layers
