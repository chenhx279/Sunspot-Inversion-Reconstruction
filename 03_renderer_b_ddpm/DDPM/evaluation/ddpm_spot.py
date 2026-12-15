# -*- coding: utf-8 -*-
"""Step 4 of the fix plan: a pixel-space DDPM over the whole 240x240 frame.

Why a diffusion model at all
----------------------------
Steps 1-3 fix *where* the darkening goes.  They cannot fix *how dark* it gets,
because a regression trained with a robust pixel loss on a field that is 99.5 %
quiet photosphere has its optimum at the conditional **median**.  Measured on the
delivered checkpoint: the deepest value anywhere on the rim-free disc is -0.40
against a -0.60 threshold, so no threshold choice can recover a spot mask
(``iou_best`` 0.014 with the threshold searched per frame).

A diffusion model samples ``p(x | c)`` instead of its mean, so a spot can come out
saturated.  This is the one structural advantage it has over the U-Net; it does
**not** help localisation, which is why it runs last.

Why *pixel-space* and not the project's original latent diffusion
-----------------------------------------------------------------
The failed STDiT3 route compressed the frame to a 30x30 latent, where a sunspot
occupies 28 of 900 cells and zeroing those cells changes the decoded image by only
1.6x the background change.  The condition was diluted before the network saw it.
Here the spot maps are concatenated at full resolution, so there is nothing to
dilute.

Design
------
* ``v``-prediction with a cosine schedule, ``T = 1000``.  ``v = sqrt(ab)*eps -
  sqrt(1-ab)*x0`` is numerically better behaved than ``eps`` near ``t = 0`` and
  needs no importance sampling to look right at low noise.
* The denoiser is the same 4-level U-Net as ``spot_unet_v2`` (so the architecture
  ablation is honest), widened to 6 input channels and given a time modulation.
* Both the time embedding and the 16-point light curve drive the blocks through
  the same ``h * (1 + gamma) + beta`` form; the two contributions are summed.
* Sampling is DDIM (deterministic), 50 steps by default.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from spot_unet_v2 import FLUX_DIM, FiLMBlock

#: Diffusion steps used in training.
T_STEPS = 1000


# ------------------------------------------------------------------ schedule
def cosine_schedule(t_steps: int = T_STEPS, s: float = 0.008):
    """``alpha_bar`` from the Nichol-Dhariwal cosine schedule."""
    steps = t_steps + 1
    f = torch.cos(((torch.arange(steps, dtype=torch.float64) / t_steps) + s)
                  / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab.clamp(1e-8, 0.9999).float()          # (T+1,)


# --------------------------------------------------------------------- model
class TimeEmb(nn.Module):
    """Sinusoidal embedding -> per-block ``(gamma, beta)``."""

    def __init__(self, widths: tuple[int, ...], dim: int = 128):
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        self.dim = dim
        n = 2 * sum(self.widths)
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.SiLU(),
            nn.Linear(dim * 2, n),
        )

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0)
                          * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
        out = self.net(emb)
        gammas, betas, i = [], [], 0
        for w in self.widths:
            gammas.append(0.5 * torch.tanh(out[:, i:i + w]))
            i += w
            betas.append(out[:, i:i + w])
            i += w
        return gammas, betas


class DDPMUNet(nn.Module):
    """6-channel conditional denoiser predicting ``v``."""

    def __init__(self, cin: int = 6, base: int = 32, flux_dim: int = FLUX_DIM):
        super().__init__()
        self.e1 = FiLMBlock(cin, base)
        self.e2 = FiLMBlock(base, base * 2)
        self.e3 = FiLMBlock(base * 2, base * 4)
        self.bott = FiLMBlock(base * 4, base * 4)
        self.d3 = FiLMBlock(base * 8, base * 2)
        self.d2 = FiLMBlock(base * 4, base)
        self.d1 = FiLMBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)
        widths = (base, base * 2, base * 4, base * 4, base * 2, base, base)
        self.time = TimeEmb(widths)
        self.flux = nn.Sequential(nn.Linear(flux_dim, 64), nn.SiLU(),
                                  nn.Linear(64, 64), nn.SiLU(),
                                  nn.Linear(64, 2 * sum(widths)))

    def _flux_mod(self, cond):
        out = self.flux(cond)
        gammas, betas, i = [], [], 0
        for w in self.time.widths:
            gammas.append(0.5 * torch.tanh(out[:, i:i + w]))
            i += w
            betas.append(out[:, i:i + w])
            i += w
        return gammas, betas

    def forward(self, x, t, cond):
        gt_, bt_ = self.time(t)
        gf_, bf_ = self._flux_mod(cond)
        g = [a + b for a, b in zip(gt_, gf_)]
        b = [a + b for a, b in zip(bt_, bf_)]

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
        return self.out(d1)


# ------------------------------------------------------------------ helpers
def make_input(cond_x: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
    """Concatenate the noisy frame with the 5 conditioning planes.

    ``cond_x`` is the ``(B, 5, H, W)`` tensor ``data_v2`` already builds -- the
    three spot maps, the disc mask and the frame's brightness -- so the diffusion
    model sees exactly the same conditioning as the U-Net variants.
    """
    return torch.cat([x_t, cond_x], dim=1)


def q_sample(x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor,
             ab: torch.Tensor):
    a = ab.to(x0.device)[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps, a


def v_target(x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor,
             ab: torch.Tensor):
    a = ab.to(x0.device)[t].view(-1, 1, 1, 1)
    return a.sqrt() * eps - (1 - a).sqrt() * x0, a


@torch.no_grad()
def ddim_sample(model, cond_x: torch.Tensor, cond_f: torch.Tensor,
                ab: torch.Tensor, steps: int = 50, seed: int | None = None,
                eta: float = 0.0) -> torch.Tensor:
    """Deterministic DDIM sampling from pure noise."""
    dev = cond_x.device
    ab = ab.to(dev)                       # callers may hold the schedule on CPU
    b = cond_x.shape[0]
    if seed is not None:
        g = torch.Generator(device=dev).manual_seed(int(seed))
        x = torch.randn((b, 1, cond_x.shape[2], cond_x.shape[3]),
                        device=dev, generator=g)
    else:
        x = torch.randn((b, 1, cond_x.shape[2], cond_x.shape[3]), device=dev)

    # ``ab`` holds T+1 entries, so the largest training timestep is len(ab)-2.
    # Deriving it instead of using the module-level T_STEPS keeps the sampler
    # usable with a shortened schedule for smoke tests.
    t_start = int(ab.numel()) - 2
    ts = torch.linspace(t_start, 0, steps + 1).round().long().tolist()
    ts = sorted(set(ts), reverse=True)
    for i, t in enumerate(ts):
        t_b = torch.full((b,), int(t), device=dev, dtype=torch.long)
        v = model(make_input(cond_x, x), t_b, cond_f)
        a = ab[t]
        # Invert v = sqrt(a) eps - sqrt(1-a) x0.
        x0 = a.sqrt() * x - (1 - a).sqrt() * v
        eps = a.sqrt() * v + (1 - a).sqrt() * x
        t_next = ts[i + 1] if i + 1 < len(ts) else 0
        a_next = ab[t_next]
        if eta > 0 and t_next > 0:
            sigma = eta * ((1 - a_next) / (1 - a)).sqrt() * (1 - a / a_next).sqrt()
        else:
            sigma = 0.0
        dir_xt = (1 - a_next - sigma ** 2).clamp(min=0).sqrt() * eps
        x = a_next.sqrt() * x0 + dir_xt
        if sigma > 0:
            x = x + sigma * torch.randn_like(x)
    return x


def save(path: str, model: DDPMUNet, meta: dict | None = None) -> None:
    torch.save(dict(model=model.state_dict(),
                    base=int(model.e1.net[0].out_channels),
                    meta=meta or {}), path)


def load(path: str, device: str = "cuda") -> DDPMUNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = DDPMUNet(cin=int(ck["model"]["e1.net.0.weight"].shape[1]),
                   base=int(ck.get("base", 32))).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net
