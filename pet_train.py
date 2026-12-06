"""Train a patch adapter and a segmentation head on cached DeiT tokens."""

from copy import deepcopy
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from pet_encoder import final_tokens


ARMS = ("head", "free", "safe", "sham", "post", "lwf03", "lwf3")
DISTILL_WEIGHTS = {"lwf03": 0.3, "lwf3": 3.0}


def _batches(size, batch_size, generator=None):
    indices = (torch.arange(size) if generator is None
               else torch.randperm(size, generator=generator, device="cpu"))
    return indices.split(batch_size)


def _take(tensor, indices, device):
    return tensor.index_select(0, indices.to(tensor.device)).to(device)


def _pixel_logits(patch_logits, size):
    side = isqrt(patch_logits.shape[1])
    if side * side != patch_logits.shape[1]:
        raise ValueError("Expected a square patch grid")
    grid = patch_logits.reshape(-1, 1, side, side)
    return F.interpolate(grid, size=size, mode="bilinear", align_corners=False)[:, 0]


def _seg_loss(logits, masks):
    valid = masks != 255
    # Reduce within each image first, since unknown boundary areas differ.
    pixel_bce = F.binary_cross_entropy_with_logits(logits, (masks == 1).to(logits.dtype),
                                                   reduction="none")
    return (pixel_bce * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)


def _fg_iou(logits, masks):
    predicted = (logits >= 0) & (masks != 255)
    target = masks == 1
    intersection = (predicted & target).sum((1, 2))
    union = (predicted | target).sum((1, 2))
    # Panel construction excludes images with no true foreground.
    return intersection.float() / union


class PetArm(nn.Module):
    """A shared patch write and a linear foreground readout; CLS is never written."""

    def __init__(self, base_head, arm, projector):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Choose one of {ARMS}")
        self.arm = arm
        self.head = deepcopy(base_head).cpu().requires_grad_(True)
        dim = self.head.in_features
        if arm != "head":
            self.down = nn.Linear(dim, 8)
            self.up = nn.Linear(8, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        if arm in ("safe", "sham"):
            if projector is None or tuple(projector.shape) != (dim, dim):
                raise ValueError("Supply the d-by-d projector onto ALLOWED write directions")
            projector = projector.detach().to(device="cpu", dtype=self.head.weight.dtype).clone()
        elif projector is not None:
            raise ValueError("Only safe and sham arms take a projector")
        self.register_buffer("projector", projector)

    def proposed_delta(self, tokens):
        """Return B×patches×d writes; tokens include CLS at the first position."""
        patches = tokens[:, 1:]
        if self.arm == "head":
            return torch.zeros_like(patches)
        normalized = F.layer_norm(patches, (patches.shape[-1],))
        hidden = F.gelu(self.down(normalized))
        weight = self.up.weight
        if self.projector is not None:
            # Row-vector write y = hidden @ B.T @ P; project the small B once.
            weight = self.projector.T @ weight
        return F.linear(hidden, weight)


def make_arm(base_head, arm, seed, projector=None):
    """Return a CPU arm with the same initial down weights for every paired arm."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return PetArm(base_head, arm, projector)


def arm_outputs(model, old_head, net, h, delta=None):
    """Return breed logits, patch foreground logits and actual patch write.

    h always contains penultimate tokens. delta, if supplied, replaces the adapter
    write in the coordinates of its own insertion point, before or after block 12.
    """
    if net.arm == "post":
        h = final_tokens(model, h)
    update = net.proposed_delta(h) if delta is None else delta
    if update.shape != h[:, 1:].shape:
        raise ValueError("Expected one channel vector for each patch; omit CLS")
    if net.arm != "head" or delta is not None:
        h = torch.cat((h[:, :1], h[:, 1:] + update), dim=1)
    if net.arm != "post":
        h = final_tokens(model, h)
    return old_head(h[:, 0]), net.head(h[:, 1:]).squeeze(-1), update


@torch.no_grad()
def _frozen_features(model, cache, batch_size, select):
    device = next(model.parameters()).device
    chunks = []
    for rows in _batches(len(cache["tokens"]), batch_size):
        h = _take(cache["tokens"], rows, device)
        chunks.append(select(final_tokens(model, h)).contiguous())
    return torch.cat(chunks)


def prepare_seg_head(model, adapt, seed=9128, epochs=8, batch_size=32):
    """Fit the common segmentation-head starting point using adaptation masks only."""
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    features = _frozen_features(model, adapt, batch_size, lambda tokens: tokens[:, 1:])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = nn.Linear(features.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for rows in _batches(len(features), batch_size, generator):
            patches = _take(features, rows, device)
            masks = _take(adapt["masks"], rows, device)
            logits = _pixel_logits(head(patches), masks.shape[-2:])
            loss = _seg_loss(logits, masks).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return head.eval()


@torch.no_grad()
def evaluate(model, old_head, net, cache, batch_size=32):
    """Return aligned CPU tensors of per-image outcomes, in cache order."""
    model.eval()
    old_head.eval()
    net.eval()
    device = next(model.parameters()).device
    metrics = {name: [] for name in ("old_logits", "iou", "bce", "write_rms")}
    for rows in _batches(len(cache["tokens"]), batch_size):
        h, masks = (_take(cache[key], rows, device) for key in ("tokens", "masks"))
        old, patch_logits, update = arm_outputs(model, old_head, net, h)
        logits = _pixel_logits(patch_logits, masks.shape[-2:])
        metrics["old_logits"].append(old.cpu())
        metrics["iou"].append(_fg_iou(logits, masks).cpu())
        metrics["bce"].append(_seg_loss(logits, masks).cpu())
        metrics["write_rms"].append(update.square().mean((1, 2)).sqrt().cpu())
    return {key: torch.cat(chunks) for key, chunks in metrics.items()}


def train_arm(model, old_head, base, adapt, val, arm, seed, projector=None,
              epochs=8, batch_size=32):
    """Fit one arm and keep CPU checkpoints/validation outcomes for epochs 0..8."""
    model.eval().requires_grad_(False)
    old_head.eval().requires_grad_(False)
    device = next(model.parameters()).device
    net = make_arm(base, arm, seed, projector).to(device)
    groups = [{"params": net.head.parameters(), "lr": 0.001}]
    if arm != "head":
        groups.append({"params": list(net.down.parameters()) + list(net.up.parameters()),
                       "lr": 0.003})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    history, states = [], []
    teacher = None
    if arm in DISTILL_WEIGHTS:
        teacher = _frozen_features(model, adapt, batch_size,
                                   lambda h: F.softmax(old_head(h[:, 0]) / 2, dim=-1))

    def checkpoint(epoch):
        stats = evaluate(model, old_head, net, val, batch_size)
        entry = {key: stats[key].mean().item() for key in ("iou", "bce", "write_rms")}
        entry.update(epoch=epoch, old_ce=F.cross_entropy(stats["old_logits"],
                                                         val["breeds"].cpu()).item())
        history.append(entry)
        states.append({key: parameter.detach().cpu().clone() for key, parameter in net.state_dict().items()})

    checkpoint(0)
    for epoch in range(1, epochs + 1):
        net.train()
        for rows in _batches(len(adapt["tokens"]), batch_size, generator):
            h, masks = (_take(adapt[key], rows, device) for key in ("tokens", "masks"))
            old, patches, _ = arm_outputs(model, old_head, net, h)
            logits = _pixel_logits(patches, masks.shape[-2:])
            loss = _seg_loss(logits, masks).mean()
            if teacher is not None:
                distill = F.kl_div(F.log_softmax(old / 2, dim=-1), _take(teacher, rows, device),
                                   reduction="batchmean")
                loss = loss + DISTILL_WEIGHTS[arm] * 4 * distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        checkpoint(epoch)
    return {"history": history, "states": states}
