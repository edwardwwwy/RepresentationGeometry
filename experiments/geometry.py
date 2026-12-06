"""Equal-budget subspace pairs. Gradients are [output, input] matrices."""

import torch


def mirror_frames(g_major, g_minor, q, rank):
    """Return column frames of two mirrors and the leading joint-gradient frame.

    Use complement coordinates for the Procrustes problem. Even when the
    cross-block is rank deficient, thin SVD supplies an isometric completion.
    """
    if g_major.ndim != 2 or g_major.shape != g_minor.shape:
        raise ValueError("Expected two matrices of the same shape.")
    if not 0 < q < 1 or not 1 <= rank <= g_major.shape[1] // 2:
        raise ValueError("Need 0 < q < 1 and 1 <= rank <= input width / 2.")
    major, minor = g_major.detach().double(), g_minor.detach().double()
    return {key: value.to(g_major) for key, value in
            frames_for_step((1 - q) * major + q * minor, minor, rank).items()}


def frames_for_step(step_gradient, eval_gradient, rank):
    """Match the actual step budget, with a separate calibration subgroup."""
    if step_gradient.ndim != 2 or eval_gradient.shape != step_gradient.shape:
        raise ValueError("Expected step and evaluation gradients with the same matrix shape.")
    if not 1 <= rank <= step_gradient.shape[1] // 2:
        raise ValueError("Need 1 <= rank <= input width / 2.")
    joint, minor = step_gradient.detach().double(), eval_gradient.detach().double()
    _, eigvec = torch.linalg.eigh(joint.T @ joint)
    top = eigvec[:, -rank:].flip(1)
    complement = eigvec[:, :-rank]
    cross = minor.T @ joint
    cross = (cross + cross.T) / 2
    left, _, right_t = torch.linalg.svd(complement.T @ cross @ top, full_matrices=False)
    partner = complement @ (left @ right_t)
    frames = {"plus": (top + partner) / 2**0.5,
              "minus": (top - partner) / 2**0.5, "top": top}
    return {name: frame.to(step_gradient).contiguous() for name, frame in frames.items()}


def slope(eval_gradient, step_gradient, frame):
    """Predicted improvement per unit learning rate at B=0 (LoRA scale 1)."""
    return ((eval_gradient @ frame) * (step_gradient @ frame)).sum().item()
