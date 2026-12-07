"""Move the last answer-delimiter residual in a frozen causal language model."""

import json
from pathlib import Path

import numpy as np
import torch

from language_model import MODEL_ID, MODEL_REVISION, get_blocks, load_model
from language_prompts import make_rows
from project_paths import QWEN_RUNS


LAYER = 13  # Zero-based; the hook receives the output of the 14th block.
ARMS = ["clean", "height", "null0", "null1", "null2", "null3", "paired"]


def paired_indices(rows):
    """The opposite question uses the same fact, candidate names and wording frame."""
    keys = [(r["panel"], r["pair"], r["order"], r["fact_high"], r["ask_high"]) for r in rows]
    lookup = {key: i for i, key in enumerate(keys)}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate prompt conditions")
    return np.array([lookup[(*key[:-1], not key[-1])] for key in keys])


def estimate_directions(states, rows, opposite):
    """Fit on height donors only; reverse whole name-pair contributions for the controls."""
    fit_pairs = sorted({r["pair"] for r in rows if r["panel"] == "fit"})
    contrasts = []
    for pair in fit_pairs:
        high = [i for i, r in enumerate(rows) if r["panel"] == "fit" and r["pair"] == pair and r["ask_high"]]
        contrasts.append((states[high] - states[opposite[high]]).mean(axis=0))
    contrasts = np.stack(contrasts)
    direction = contrasts.mean(axis=0)
    rng = np.random.default_rng(1206)
    signs = []
    while len(signs) < 4:
        candidate = np.full(8, -1, dtype=np.float32)
        candidate[rng.choice(8, size=4, replace=False)] = 1
        if not any(np.array_equal(candidate, old) or np.array_equal(-candidate, old) for old in signs):
            signs.append(candidate)
    signs = np.stack(signs)
    nulls = signs @ contrasts / len(fit_pairs)
    lengths = np.linalg.norm(nulls, axis=1, keepdims=True)
    if np.any(lengths == 0) or np.linalg.norm(direction) == 0:
        raise ValueError("A zero direction cannot be scaled for the norm-matched comparison")
    nulls *= np.linalg.norm(direction) / lengths
    return direction, nulls, signs, fit_pairs


def _inputs(sequences, pad_id, device):
    longest = max(map(len, sequences))
    input_ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i, seq in enumerate(sequences):
        input_ids[i, -len(seq):] = torch.tensor(seq)
        mask[i, -len(seq):] = 1
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    return {key: value.to(device) for key, value in (
        ("input_ids", input_ids), ("attention_mask", mask), ("position_ids", positions))}


@torch.inference_mode()
def run_experiment(out_dir=QWEN_RUNS / "single_position", device=None, batch_size=8, row_builder=make_rows):
    """Capture the clean states, fit one contrast, and score all arms on every row."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(device)
    rows = row_builder(tokenizer)
    opposite = paired_indices(rows)
    sequences = tokenizer([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]
    batches = [(np.arange(i, min(i + batch_size, len(rows))),
                _inputs(sequences[i:i + batch_size], tokenizer.eos_token_id, model.device))
               for i in range(0, len(rows), batch_size)]
    # Left padding puts every actual answer delimiter at index -1.
    assert all((inputs["attention_mask"][:, -1] == 1).all() for _, inputs in batches)
    high_ids, low_ids = [torch.tensor([r[key] for r in rows], device=model.device)
                         for key in ("high_id", "low_id")]
    h = np.empty((len(rows), model.config.hidden_size), dtype=np.float32)
    shape = (len(ARMS), len(rows))
    margin, logp_high, logp_low, write_norm = [np.zeros(shape, dtype=np.float32) for _ in range(4)]
    top = np.empty(shape, dtype=np.int64)
    block = get_blocks(model)[LAYER]

    def evaluate(method, arm_index, indices, inputs, intervention=None):
        def hook(module, args, residual):
            clean = residual[:, -1].float()
            if method == "clean":
                h[indices] = clean.cpu().numpy()
                return None
            edited = intervention if method == "paired" else clean + intervention
            out = residual.clone()
            out[:, -1] = edited.to(out.dtype)
            write_norm[arm_index, indices] = (out[:, -1].float() - clean).norm(dim=-1).cpu().numpy()
            return out

        handle = block.register_forward_hook(hook)
        try:
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            handle.remove()
        r = torch.arange(len(indices), device=model.device)
        hi, lo = logits[r, high_ids[indices]], logits[r, low_ids[indices]]
        partition = torch.logsumexp(logits, dim=-1)
        margin[arm_index, indices] = (hi - lo).cpu().numpy()
        logp_high[arm_index, indices] = (hi - partition).cpu().numpy()
        logp_low[arm_index, indices] = (lo - partition).cpu().numpy()
        top[arm_index, indices] = logits.argmax(dim=-1).cpu().numpy()
        return logits

    for i, (indices, inputs) in enumerate(batches):
        clean_logits = evaluate("clean", 0, indices, inputs)
        if i == 0:
            zero = torch.zeros_like(torch.from_numpy(h[indices])).to(model.device)
            zero_logits = evaluate("zero", 0, indices, inputs, zero)
            noop_max_abs = (clean_logits - zero_logits).abs().max().item()
            torch.testing.assert_close(clean_logits, zero_logits, rtol=0, atol=0)

    direction, nulls, null_signs, donor_pairs = estimate_directions(h, rows, opposite)
    writes = dict(zip(ARMS[1:-1], [direction, *nulls]))
    signs = np.array([-1 if r["ask_high"] else 1 for r in rows], dtype=np.float32)
    for a, method in enumerate(ARMS[1:], start=1):
        for indices, inputs in batches:
            if method == "paired":
                replacement = h[opposite[indices]]
            else:
                replacement = signs[indices, None] * writes[method]
            evaluate(method, a, indices, inputs, torch.from_numpy(replacement).to(model.device))
        print(f"Scored {method}", flush=True)

    for row, token in zip(rows, top[0]):
        row["clean_top_token"] = tokenizer.decode([int(token)])
    for row, ids in zip(rows[:2], sequences[:2]):
        row["token_ids"] = ids
        row["token_pieces"] = tokenizer.convert_ids_to_tokens(ids)
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / "scores.npz", h=h, direction=direction, nulls=nulls, arms=ARMS,
                        margin=margin, top_id=top, logp_high=logp_high, logp_low=logp_low,
                        write_norm=write_norm, null_signs=null_signs, donor_pairs=donor_pairs,
                        opposite=opposite, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                        layer=LAYER, batch_size=batch_size, dtype=str(model.dtype),
                        noop_max_abs=noop_max_abs)
    return out_dir


if __name__ == "__main__":
    run_experiment()
