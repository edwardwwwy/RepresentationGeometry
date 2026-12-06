"""Construct rank-matched LoRA initializers on the first Qwen training batch."""

import torch
from torch.nn import functional as F

from ..geometry import frames_for_step, slope
from .common import Q, last_logits, pack, split_hash, stratified


def _qv_gradients(model, projections, rows, choice_ids, device, calibration=False):
    """Accumulate dL/dW = sum_tokens(dL/dy)^T x in float32 for frozen linear maps."""
    counts = [sum((y >= 2) == minor for _, y in rows) for minor in (False, True)]
    if calibration:
        if counts[0] or not counts[1]:
            raise ValueError("Vehicle-independent AG News calibration requires only minority labels 2,3.")
    elif min(counts) == 0:
        raise ValueError("The update batch must contain both groups.")
    factors = ([0., 1. / counts[1]] if calibration
               else [(1 - Q) / counts[0], Q / counts[1]])
    weights = torch.tensor(factors, dtype=torch.float32, device=device)
    gradients = {name: torch.zeros_like(layer.weight, device=device, dtype=torch.float32)
                 for name, layer in projections.items()}

    # A differentiable input lets autograd propagate cotangents through the frozen
    # network. Request only its derivative so model parameter .grad fields are untouched.
    embedding = []

    def watch_embedding(module, args, output):
        embedding[:] = [output.requires_grad_(True)]

    def capture(name):
        def watch_linear(module, args, output):
            activation = args[0].detach()

            def accumulate(delta):
                with torch.no_grad():
                    x = activation.reshape(-1, activation.size(-1)).float()
                    dy = delta.reshape(-1, delta.size(-1)).float()
                    gradients[name].addmm_(dy.T, x)

            output.register_hook(accumulate)

        return watch_linear

    handles = [model.get_input_embeddings().register_forward_hook(watch_embedding)]
    try:
        for name, layer in projections.items():
            handles.append(layer.register_forward_hook(capture(name)))
        with torch.enable_grad():
            for start in range(0, len(rows), 4):
                ids, mask, y = pack(rows[start:start + 4], device)
                logits = last_logits(model, ids, mask)
                nll = F.cross_entropy(logits, choice_ids[y], reduction="none")
                loss = (nll * weights[(y >= 2).long()]).sum()
                torch.autograd.grad(loss, embedding[0])
                embedding.clear()
    finally:
        for handle in handles:
            handle.remove()
        embedding.clear()
    return {name: gradient.to("cpu") for name, gradient in gradients.items()}


def init_qv_frames(model, pools, choice_ids, seed, rank, device):
    """Return (frames_by_named_module, JSON-ready statistics) for the frozen base.

    Each frame is a CPU float32 [in_features, rank] column isometry. For the
    usual trainable pair use A = frame.T and B = 0. The calibration slope and
    matched budget refer to SGD at LoRA scale one, not a coordinatewise Adam step.
    Call before replacing the original q_proj/v_proj modules with LoRA wrappers.
    """
    projections = {n: m for n, m in model.named_modules()
                   if n.endswith((".self_attn.q_proj", ".self_attn.v_proj"))}
    expected = 2 * model.config.num_hidden_layers
    if len(projections) != expected:
        raise ValueError(f"Expected {expected} Q/V projections, found {len(projections)}")
    first_batch = stratified(pools["train"], 4, seed * 1000 + 1)
    minor_calibration = [r for r in stratified(pools["cal"], 12, seed + 9000) if r[1] >= 2]
    training = model.training
    try:
        model.eval()
        step = _qv_gradients(model, projections, first_batch, choice_ids, device)
        target = _qv_gradients(model, projections, minor_calibration, choice_ids, device, calibration=True)
    finally:
        model.train(training)

    names = ("plus", "minus", "top")
    aggregate_s = dict.fromkeys(names, 0.)
    aggregate_t = dict.fromkeys(names, 0.)
    per_layer, result = {}, {}
    max_orth, max_gap = 0., 0.
    eye = torch.eye(rank, dtype=torch.float64)
    # Only the current layer's dense matrices need double precision. Limit
    # worker overhead for many moderately sized eigendecompositions on a laptop.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 6))
        for path in projections:
            g = step.pop(path).double()
            h = target.pop(path).double()
            result[path] = {k: u.float().contiguous() for k, u in frames_for_step(g, h, rank).items()}
            s, t = {}, {}
            for name in names:
                frame = result[path][name].double()
                s[name] = slope(g, g, frame)
                t[name] = slope(h, g, frame)
                aggregate_s[name] += s[name]
                aggregate_t[name] += t[name]
                max_orth = max(max_orth, (frame.T @ frame - eye).abs().max().item())
            max_gap = max(max_gap, abs(s["plus"] - s["minus"]))
            per_layer[path] = {"budget": s, "calibration_slope": t}
    finally:
        torch.set_num_threads(threads)
    stats = {"rank": rank, "num_projections": len(projections), "microbatch": 4,
             "first_batch_sha256": split_hash(first_batch),
             "calibration_sha256": split_hash(minor_calibration),
             "n_first_batch": len(first_batch), "n_minor_calibration": len(minor_calibration),
             "aggregate_budget": aggregate_s, "aggregate_calibration_slope": aggregate_t,
             "max_orth_error": max_orth, "max_layer_budget_gap": max_gap, "per_layer": per_layer}
    return result, stats
