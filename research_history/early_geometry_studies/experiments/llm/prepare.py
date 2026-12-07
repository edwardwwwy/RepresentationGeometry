"""Fetch or verify fixed Qwen2.5 and AG News files outside the project.

Run with the same PyTorch interpreter you plan to use for the experiments:

    python -m experiments.llm.prepare --root /path/to/cache --install-overlay
    python -m experiments.llm.prepare --root /path/to/cache --verify-only
    python -m experiments.llm.prepare --root /path/to/cache --verify-only --smoke

The optional overlay installs the five pinned LLM packages into ROOT/python.
It relies on an existing PyTorch environment with numpy, fsspec, requests,
packaging, PyYAML, tqdm, filelock, huggingface_hub and typing-extensions.
For later commands, prepend that directory to PYTHONPATH. On the experiment
host it is E:/Models/RepresentationGeo/python.
"""

import argparse
import csv
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen


MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CSV_REVISION = "555590db4219b1243abb1918effd6a7425a2d75f"
CSV_SOURCE = f"https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/{CSV_REVISION}/data/ag_news_csv/"
RUNTIME = ("transformers==4.57.3", "huggingface_hub==0.36.0", "tokenizers==0.22.1",
           "safetensors==0.7.0", "regex==2025.11.3")
MODEL_FILES = {
    "config.json": "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
# Both CSVs also match the MD5 constants in torchtext v0.18.0, datasets/ag_news.py.
DATA_FILES = {
    "train.csv": ("76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e", 30000),
    "test.csv": ("521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699", 1900),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"{path.name}: {path.stat().st_size:,} bytes, sha256={expected}")


def prepare(root, offline):
    model = root / "Qwen2.5-1.5B"
    data = root / "ag_news_csv"
    if not offline:
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL, revision=REVISION, local_dir=model,
                          allow_patterns=list(MODEL_FILES), max_workers=6)
        data.mkdir(parents=True, exist_ok=True)
    for name, expected in MODEL_FILES.items():
        verify(model / name, expected)
    for name, (expected, per_class) in DATA_FILES.items():
        path = data / name
        if not offline and not path.exists():
            temp = path.with_suffix(".part")
            with urlopen(CSV_SOURCE + name, timeout=60) as response, temp.open("wb") as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(chunk)
            verify(temp, expected)
            temp.replace(path)
        verify(path, expected)
        counts = Counter()
        with path.open(newline="", encoding="utf8") as stream:
            for label, title, description in csv.reader(stream):
                counts[int(label)] += 1
        if counts != {i: per_class for i in (1, 2, 3, 4)}:
            raise ValueError(f"Unexpected class counts in {path}: {counts}")
        print(f"AG News {name}: {dict(sorted(counts.items()))}")
    return model


def smoke(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, use_safetensors=True,
                                                 trust_remote_code=False, dtype=dtype,
                                                 attn_implementation="sdpa").eval().to(device)
    tokens = tokenizer("Classify this news article.", return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**tokens, use_cache=False).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite causal LM logits")
    print(f"{model.num_parameters():,} parameters; logits {list(logits.shape)}; {device}, {dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--install-overlay", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Read and validate existing files offline")
    parser.add_argument("--smoke", action="store_true", help="Load weights and run one causal forward pass")
    args = parser.parse_args()
    overlay = args.root / "python"
    if args.install_overlay:
        overlay.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
                        "--target", str(overlay), *RUNTIME], check=True)
    if overlay.is_dir():
        sys.path.insert(0, str(overlay.resolve()))
    model = prepare(args.root, args.verify_only)
    if args.smoke:
        smoke(model)


if __name__ == "__main__":
    main()
