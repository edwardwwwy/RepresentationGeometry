"""Change the four-token suffix of a comparative question at decoder block 14."""

import json
from pathlib import Path

import numpy as np
import torch

from language_intervention import LAYER, _inputs, estimate_directions, paired_indices
from language_model import MODEL_ID, MODEL_REVISION, get_blocks, load_model
from language_suffix_prompts import make_suffix_rows
from project_paths import QWEN_RUNS


PANELS = ("height", "reword", "age", "bare")
FIT_PANELS = ("fit", "fit_reword", "fit_age", "fit_bare")
SITES = ("adjective", "question_end", "answer_word", "colon")
ARMS = ("clean", "colon", "word", "full", "source", "native",
        "null0", "null1", "null2", "null3", "source_reverse", "native_reverse",
        "fixed_colon", "fixed_all", "fixed_all_reverse",
        "null0_reverse", "null1_reverse", "null2_reverse", "null3_reverse")


def _unit(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("A fitted direction has zero length")
    return vectors / norms


def _fit(h, rows, opposite):
    # Source means and sign-flip controls use the same eight donors and seed
    # as the original single-site experiment, with the same signs at all sites.
    source, nulls = [], []
    for site in range(len(SITES)):
        mean, controls, signs, pairs = estimate_directions(h[:, site], rows, opposite)
        source.append(mean)
        nulls.append(_unit(controls))
    directions = [np.stack(source)]
    for panel in FIT_PANELS[1:]:
        idx = [i for i,r in enumerate(rows) if r["panel"] == panel and r["ask_high"]]
        if len(idx) != 32 or {rows[i]["pair"] for i in idx} != set(pairs):
            raise ValueError("Expected the same eight counterbalanced donors in each fit panel")
        directions.append((h[idx] - h[opposite[idx]]).mean(axis=0))
    return np.stack(directions), np.stack(nulls, axis=1), signs, pairs


@torch.inference_mode()
def run_suffix(out_dir=QWEN_RUNS / "four_position_edits", device=None, batch_size=8):
    """Use real paired token norms at each site; this diagnostic needs both questions."""
    if batch_size < 2 or batch_size % 2:
        raise ValueError("Use an even batch size to keep counterfactual pairs together")
    model, tokenizer = load_model(device)
    rows = make_suffix_rows(tokenizer)
    opposite = paired_indices(rows)
    sequences = tokenizer([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]
    for i, sequence in enumerate(sequences):
        other = sequences[opposite[i]]
        if (sequence[:-4] != other[:-4] or sequence[-4] == other[-4]
                or sequence[-3:] != other[-3:] or sequence[-4:] != list(rows[i]["suffix_ids"])):
            raise ValueError(f"Row {i}: only the question adjective may differ")

    batches = []
    for panel in (*FIT_PANELS, *PANELS):
        hi = np.array([i for i,r in enumerate(rows) if r["panel"] == panel and r["ask_high"]])
        ordered = np.column_stack((hi, opposite[hi])).ravel()
        for start in range(0, len(ordered), batch_size):
            idx = ordered[start:start + batch_size]
            inputs = _inputs([sequences[i] for i in idx], tokenizer.eos_token_id, model.device)
            if not torch.all(inputs["attention_mask"][:, -4:]):
                raise ValueError("Unexpected padding at an intervention site")
            batches.append((panel, idx, inputs))
    if sorted(np.concatenate([idx for _,idx,_ in batches]).tolist()) != list(range(len(rows))):
        raise ValueError("Missing or duplicate rows")

    n, width = len(rows), model.config.hidden_size
    h = np.empty((n, len(SITES), width), dtype=np.float32)
    margin = np.full((len(ARMS), n), np.nan, dtype=np.float32)
    top_id = np.full(margin.shape, -1, dtype=np.int64)
    write_norm = np.full((*margin.shape, len(SITES)), np.nan, dtype=np.float32)
    high_ids, low_ids = [torch.tensor([r[key] for r in rows], device=model.device)
                         for key in ("high_id", "low_id")]
    block = get_blocks(model)[LAYER]

    def forward(arm, idx, inputs, replacement=None, delta=None):
        a = ARMS.index(arm)

        def hook(module, args, residual):
            clean = residual[:, -4:].float()
            if arm == "clean":
                h[idx] = clean.cpu().numpy()
                write_norm[a, idx] = 0
                return None
            edited = clean + delta if replacement is None else replacement
            out = residual.clone()
            out[:, -4:] = edited.to(residual.dtype)
            actual = out[:, -4:].float() - clean
            write_norm[a, idx] = actual.norm(dim=-1).cpu().numpy()
            return out

        handle = block.register_forward_hook(hook)
        try:
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            handle.remove()
        local = torch.arange(len(idx), device=model.device)
        margin[a, idx] = (logits[local, high_ids[idx]] - logits[local, low_ids[idx]]).cpu().numpy()
        top_id[a, idx] = logits.argmax(-1).cpu().numpy()
        return logits

    full_max_abs, full_differing_logits = 0.0, 0
    for panel, idx, inputs in batches:
        clean = forward("clean", idx, inputs)
        if panel not in PANELS:
            continue
        actual = torch.from_numpy(h[idx]).to(model.device)
        paired = torch.from_numpy(h[opposite[idx]]).to(model.device)
        for arm, site in (("word", 0), ("colon", 3)):
            replacement = actual.clone()
            replacement[:, site] = paired[:, site]
            forward(arm, idx, inputs, replacement=replacement)
        full = forward("full", idx, inputs, replacement=paired)
        # Within this batch, every pair occupies two adjacent rows (high, low).
        perm = torch.arange(len(idx), device=model.device) ^ 1
        other_logits = clean[perm]
        error = (full - other_logits).abs()
        full_max_abs = max(full_max_abs, float(error.max()))
        full_differing_logits += int(torch.count_nonzero(error))
        torch.testing.assert_close(full, other_logits, atol=1e-4, rtol=1e-4)

    directions, nulls, signs, donors = _fit(h, rows, opposite)
    units = _unit(directions)
    natural_norm = np.linalg.norm(h[opposite] - h, axis=-1)
    for panel, idx, inputs in batches:
        if panel not in PANELS:
            continue
        orientation = np.array([-1 if rows[i]["ask_high"] else 1 for i in idx], dtype=np.float32)
        signed_norm = orientation[:, None, None] * natural_norm[idx, :, None]
        native = units[PANELS.index(panel)]
        vectors = (units[0], native, *nulls, -units[0], -native)
        for arm, field in zip(ARMS[4:12], vectors, strict=True):
            delta = torch.from_numpy(signed_norm * field).to(model.device)
            forward(arm, idx, inputs, delta=delta)
        # These three fields are determined wholly by the eight source donor pairs.
        fixed_colon = np.zeros_like(directions[0])
        fixed_colon[-1] = directions[0,-1]
        for arm, field in zip(ARMS[12:15], (fixed_colon, directions[0], -directions[0]), strict=True):
            delta = torch.from_numpy(orientation[:,None,None] * field).to(model.device)
            forward(arm, idx, inputs, delta=delta)
        # Post-hoc diagnostic: test each sign-flip control in both orientations.
        for arm, field in zip(ARMS[15:], nulls, strict=True):
            delta = torch.from_numpy(-signed_norm * field).to(model.device)
            forward(arm, idx, inputs, delta=delta)

    target = np.array([r["panel"] in PANELS for r in rows])
    height = np.array([r["panel"] == "height" for r in rows])
    if np.any(~np.isfinite(margin[:, target])) or not np.allclose(
            write_norm[3, target], natural_norm[target], atol=1e-5, rtol=1e-5):
        raise ValueError("Invalid scores or inconsistent paired write magnitudes")
    np.testing.assert_array_equal(margin[4,height], margin[5,height])
    np.testing.assert_array_equal(top_id[3,target], top_id[0,opposite[target]])
    if np.any(natural_norm[target] == 0):
        raise ValueError("Cannot compare relative rounding at a site with a zero write")
    matched = np.r_[4:12, 15:19]
    norm_relative_error = np.max(np.abs(write_norm[matched][:,target] / natural_norm[target] - 1))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / "scores.npz", arms=ARMS, panels=PANELS, sites=SITES,
                        h=h, directions=directions, nulls=nulls, null_signs=signs, donor_pairs=donors,
                        margin=margin, top_id=top_id, natural_norm=natural_norm, write_norm=write_norm,
                        opposite=opposite, model_id=MODEL_ID, model_revision=MODEL_REVISION,
                        layer=LAYER, dtype=str(model.dtype), batch_size=batch_size,
                        full_max_abs=full_max_abs, full_differing_logits=full_differing_logits,
                        norm_relative_error=norm_relative_error)
    print(f"{len(rows)} prompts, {target.sum()} held out. Full replay max logit error {full_max_abs:g}; "
          f"maximum relative norm error from rounding {norm_relative_error:.4%}.")
    return out_dir


if __name__ == "__main__":
    run_suffix()
