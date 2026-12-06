"""Replay a learned patch write at matched per-image magnitude on calibration tokens."""

import torch

from pet_encoder import final_tokens
from pet_train import arm_outputs


def _remove_and_match(write, basis, original_norm):
    # The columns of basis are orthonormal channel directions shared by all patches.
    projected = write - (write @ basis) @ basis.T
    norm = torch.linalg.vector_norm(projected, dim=(1, 2), keepdim=True)
    if ((original_norm > 0) & (norm <= 1e-6 * original_norm)).any():
        raise ValueError("A nonzero write has no numerically resolved direction after projection")
    denominator = torch.where(original_norm == 0, torch.ones_like(norm), norm)
    return projected * (original_norm / denominator)


@torch.no_grad()
def match_write_test(model, old_head, free_net, cal, true_basis, sham_basis, batch_size=32):
    """Measure mean squared centered breed-logit change at equal patch-write RMS.

    Returns CPU tensors in calibration-panel order. A zero original write stays
    zero in every arm. A nonzero write annihilated by a projection cannot be
    replayed at its original magnitude and raises an explicit error.
    """
    if free_net.arm != "free":
        raise ValueError("Supply the unrestricted pre-block adapter")
    if true_basis.shape != sham_basis.shape:
        raise ValueError("True and sham bases must have the same channel dimension and rank")
    model.eval()
    old_head.eval()
    free_net.eval()
    device = next(model.parameters()).device
    tokens = cal["tokens"]
    bases = {"safe": true_basis.to(device=device, dtype=tokens.dtype),
             "sham": sham_basis.to(device=device, dtype=tokens.dtype)}
    for basis in bases.values():
        if basis.ndim != 2 or basis.shape[0] != tokens.shape[-1]:
            raise ValueError("Expected one basis vector per column in patch-channel coordinates")
        identity = torch.eye(basis.shape[1], device=device, dtype=basis.dtype)
        torch.testing.assert_close(basis.T @ basis, identity, rtol=1e-5, atol=2e-5)

    results = {key: [] for key in ("original", "safe", "sham", "rms_original", "rms_safe", "rms_sham")}
    for batch in tokens.split(batch_size):
        h = batch.to(device)
        baseline = old_head(final_tokens(model, h)[:, 0])
        write = free_net.proposed_delta(h)
        original_norm = torch.linalg.vector_norm(write, dim=(1, 2), keepdim=True)
        updates = {"original": write}
        for label, basis in bases.items():
            updates[label] = _remove_and_match(write, basis, original_norm)
        original_rms = write.square().mean((1, 2)).sqrt()
        for label, update in updates.items():
            rms = update.square().mean((1, 2)).sqrt()
            torch.testing.assert_close(rms, original_rms, atol=0, rtol=2e-5)
            logits, _, _ = arm_outputs(model, old_head, free_net, h, delta=update)
            change = logits - baseline
            change = change - change.mean(1, keepdim=True)
            results[label].append(change.square().mean(1).cpu())
            results["rms_" + label].append(rms.cpu())
    return {key: torch.cat(chunks) for key, chunks in results.items()}
