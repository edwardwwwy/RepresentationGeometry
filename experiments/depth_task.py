"""Shared two-factor image task and equal-width networks for depth experiments."""

import torch
from torch import nn


WIDTH = 64
WARM_STEPS = 80
TRAIN_SIZE = 384
LR = 0.08
DTYPE = torch.float64


def make_split(seed, n):
    """Render independent A and B symmetrically into the two halves of a 6x6 image.

    Each half has three 2x3 tiles with a common checkerboard. Their amplitudes
    are a weak direct observation of y, a sharper signed amplitude, and the
    sign itself. Pixel noise and signs are independent of both Gaussian factors.
    Returns flattened images and both targets, in CPU double precision.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    factors = torch.randn(n, 2, generator=rng, dtype=DTYPE)
    phase = 2 * torch.randint(2, (n, 2), generator=rng) - 1
    image = 0.55 * torch.randn(n, 6, 6, generator=rng, dtype=DTYPE)
    checker = torch.tensor([[1, -1, 1], [-1, 1, -1]], dtype=DTYPE)
    for i in range(2):
        col = slice(3 * i, 3 * i + 3)
        target, sign = factors[:, i], phase[:, i]
        for j, amplitude in enumerate((0.35 * target, sign * target, 0.8 * sign)):
            image[:, 2 * j:2 * j + 2, col] += amplitude[:, None, None] * checker
    return image.flatten(1), factors


class Network(nn.Module):
    def __init__(self, arch):
        super().__init__()
        if arch not in ("plain", "residual"):
            raise ValueError(f"Unknown architecture {arch!r}")
        self.arch = arch
        self.input_layer = nn.Linear(36, WIDTH, dtype=DTYPE, device="cpu")
        self.hidden = nn.ModuleList(nn.Linear(WIDTH, WIDTH, dtype=DTYPE, device="cpu") for _ in range(2))
        self.head = nn.Linear(WIDTH, 2, dtype=DTYPE, device="cpu")

    def features(self, x):
        h = self.input_layer(x).tanh()
        layers = [h]
        for layer in self.hidden:
            transformed = layer(h).tanh()
            h = h + 0.5 * transformed if self.arch == "residual" else transformed
            layers.append(h)
        return tuple(layers)

    def forward(self, x):
        return self.head(self.features(x)[-1])


def checkpoint(arch, seed):
    """Balanced full-batch SGD checkpoint with the same training set across backbones."""
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 401_000)
        net = Network(arch)
    x, y = make_split(seed + 701_000, TRAIN_SIZE)
    opt = torch.optim.SGD(net.parameters(), lr=LR)
    for _ in range(WARM_STEPS):
        opt.zero_grad(set_to_none=True)
        (net(x) - y).square().mean().backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    return net, (x, y)
