# -*- coding: utf-8 -*-
"""Step 2 of the fix plan: per-frame light curve, injected by FiLM.

Two defects, one model change
-----------------------------
**Channel 4 is a constant.**  ``make_input`` writes ``flux.mean()`` across the
whole 240x240 plane, so the network cannot tell frame 0 from frame 15.  Measured
on ``20211101_000000`` the 16 brightness values span 0.34-0.59 -- the mean keeps
48 % of the information the curve carries and discards the rest.  ``--flux`` below
replaces it with the frame's own value.

**A scalar cannot express a curve.**  Even with the right value in channel 4, the
first conv layer has to turn one number into a modulation, which is a lot to ask
of a 3x3 kernel.  FiLM gives the curve a direct, multiplicative route into every
block: an MLP over the whole 16-point window emits ``(gamma, beta)`` per block,
and the block computes ``h * (1 + gamma) + beta``.  That is how the sequence shape
- the rise, the dip, the phase - can reach the decoder.

Neither change touches the geometry, the loss, or the output head, so the
checkpoint stays comparable with the baseline at the same ``base``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Width of the light-curve window every checkpoint was trained on.
FLUX_DIM = 16
#: Block order whose widths define the FiLM output layout.
BLOCKS = ("e1", "e2", "e3", "bott", "d3", "d2", "d1")


class FiLMBlock(nn.Module):
    """``ConvBlock`` plus an optional per-channel affine modulation."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        )

    def forward(self, x, gamma=None, beta=None):
        h = self.net(x)
        if gamma is not None:
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return h


class FiLM(nn.Module):
    """Light-curve window -> ``(gamma, beta)`` for every block.

    ``gamma`` is emitted through ``tanh`` and scaled by 0.5, so the modulation is
    a bounded +-50 % gain around the identity.  Unbounded gains make a FiLM stack
    diverge in the first few hundred steps at this learning rate.
    """

    def __init__(self, widths: tuple[int, ...], dim: int = FLUX_DIM, hidden: int = 64):
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        n = 2 * sum(self.widths)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n),
        )

    def forward(self, cond: torch.Tensor):
        out = self.net(cond)
        gammas, betas, i = [], [], 0
        for w in self.widths:
            gammas.append(0.5 * torch.tanh(out[:, i:i + w]))
            i += w
            betas.append(out[:, i:i + w])
            i += w
        return gammas, betas


class SpotUNetV2(nn.Module):
    """5-channel U-Net with an optional FiLM route for the light curve."""

    def __init__(self, cin: int = 5, base: int = 32, film: bool = True,
                 flux_dim: int = FLUX_DIM):
        super().__init__()
        self.film_on = bool(film)
        self.e1 = FiLMBlock(cin, base)
        self.e2 = FiLMBlock(base, base * 2)
        self.e3 = FiLMBlock(base * 2, base * 4)
        self.bott = FiLMBlock(base * 4, base * 4)
        self.d3 = FiLMBlock(base * 8, base * 2)
        self.d2 = FiLMBlock(base * 4, base)
        self.d1 = FiLMBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)
        self.base_val = nn.Parameter(torch.zeros(1, 1, 1, 1))
        widths = (base, base * 2, base * 4, base * 4, base * 2, base, base)
        self.film = FiLM(widths, dim=flux_dim) if self.film_on else None

    def forward(self, x, cond=None):
        if self.film_on and cond is not None:
            g, b = self.film(cond)
        else:
            g = b = (None,) * len(BLOCKS)

        e1 = self.e1(x, g[0], b[0])
        e2 = self.e2(F.avg_pool2d(e1, 2), g[1], b[1])
        e3 = self.e3(F.avg_pool2d(e2, 2), g[2], b[2])
        bt = self.bott(F.avg_pool2d(e3, 2), g[3], b[3])
        bt = F.interpolate(bt, scale_factor=2, mode="nearest")
        d3 = self.d3(torch.cat([bt, e3], 1), g[4], b[4])
        d3 = F.interpolate(d3, scale_factor=2, mode="nearest")
        d2 = self.d2(torch.cat([d3, e2], 1), g[5], b[5])
        d2 = F.interpolate(d2, scale_factor=2, mode="nearest")
        d1 = self.d1(torch.cat([d2, e1], 1), g[6], b[6])
        return self.base_val + self.out(d1)


def save(path: str, model: SpotUNetV2, meta: dict | None = None) -> None:
    torch.save(dict(model=model.state_dict(), base=_base_of(model),
                    film=model.film_on, meta=meta or {}), path)


def _base_of(model: SpotUNetV2) -> int:
    return int(model.e1.net[0].out_channels)


def load(path: str, device: str = "cuda") -> SpotUNetV2:
    """Load a v2 checkpoint without needing the training script."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = SpotUNetV2(cin=int(ck["model"]["e1.net.0.weight"].shape[1]),
                     base=int(ck.get("base", 32)),
                     film=bool(ck.get("film", True))).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net
