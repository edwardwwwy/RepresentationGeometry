"""Frozen breed readout and patch-channel sensitivities of a DeiT classifier."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from pet_encoder import final_tokens


@torch.no_grad()
def _cls_features(model, cache, device):
    # final_tokens includes the model's original final LayerNorm.
    return torch.cat([
        final_tokens(model, batch.to(device))[:, 0].cpu()
        for batch in cache["tokens"].split(48)
    ]).double().numpy()


def fit_breed_head(model, source, val, device):
    """Return frozen 37-way nn.Linear and validation NLL for each regularization setting."""
    train_x = _cls_features(model, source, device)
    val_x = _cls_features(model, val, device)
    train_y = source["breeds"].cpu().numpy()
    val_y = val["breeds"].cpu().numpy()
    np.testing.assert_array_equal(np.unique(train_y), np.arange(37))
    grid = [0.01, 0.1, 1.0, 10.0]
    losses, models = [], []
    for c in grid:
        reg = LogisticRegression(C=c, solver="lbfgs", max_iter=600)
        reg.fit(train_x, train_y)
        logits = reg.decision_function(val_x)
        losses.append(float((np.logaddexp.reduce(logits, 1) - logits[np.arange(len(val_y)), val_y]).mean()))
        models.append(reg)
    best = int(np.argmin(losses))
    chosen = models[best]
    head = torch.nn.Linear(train_x.shape[1], 37).requires_grad_(False)
    head.weight.copy_(torch.as_tensor(chosen.coef_))
    head.bias.copy_(torch.as_tensor(chosen.intercept_))
    return head.to(device).eval(), {"grid": grid, "val_nll": losses, "C": grid[best]}


def sensitivity_basis(model, head, adapt, device):
    """Top 32 channel directions of breed-logit sensitivity to individual patch tokens.

    Average outer products over 296 adaptation images, their patch positions, and
    four independent centered Rademacher logit contrasts per image. CLS is fixed.
    Returns a CPU float32 column basis and all descending float64 eigenvalues.
    """
    breed = adapt["breeds"].cpu().numpy()
    first = [np.flatnonzero(breed == label)[:8] for label in range(37)]
    if any(len(rows) != 8 for rows in first):
        raise ValueError("Sensitivity estimation needs eight images of every breed")
    # Keep original adaptation order when assigning each image its four contrasts.
    rows = np.sort(np.concatenate(first))
    generator = torch.Generator(device="cpu").manual_seed(9130)
    signs = torch.randint(2, (len(rows), 4, 37), generator=generator).float() * 2 - 1
    contrasts = (signs - signs.mean(-1, keepdim=True)) / np.sqrt(37)
    n_patches, width = adapt["tokens"].shape[1] - 1, adapt["tokens"].shape[2]
    moment = torch.zeros((width, width), device=device, dtype=torch.float64)
    with torch.enable_grad():
        for start in range(0, len(rows), 32):
            batch = adapt["tokens"][rows[start:start + 32]].to(device)
            patches = batch[:, 1:].detach().requires_grad_(True)
            tokens = torch.cat((batch[:, :1].detach(), patches), dim=1)
            logits = head(final_tokens(model, tokens)[:, 0])
            directions = contrasts[start:start + len(batch)].to(device)
            for j in range(4):
                gradient, = torch.autograd.grad((logits * directions[:, j]).sum(), patches,
                                                retain_graph=(j < 3))
                g = gradient.detach().reshape(-1, width).double()
                moment.addmm_(g.T, g)
    eigenvalues, eigenvectors = torch.linalg.eigh((moment / (len(rows) * n_patches * 4)).cpu())
    return eigenvectors[:, -32:].flip(1).float().contiguous(), eigenvalues.flip(0)


def sham_basis(seed):
    """Isotropic random 32-dimensional channel space sampled independently of images."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(192, 32, generator=generator, dtype=torch.float64)
    return torch.linalg.qr(matrix, mode="reduced").Q.float().contiguous()
