# -*- coding: utf-8 -*-
"""A separable rasteriser that is numerically identical to ``build_spot_mask``.

Why a second implementation
---------------------------
``opensora.datasets.spot_mask.build_spot_mask`` evaluates a full 2-D Gaussian per
group per frame::

    blob = exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * sigma**2))

For 186 windows x 16 frames x 15 groups that is 44,640 evaluations of a 240x240
``exp``.  Augmenting the tokens **per epoch** (which is the whole point of step 1
of the fix plan) would put that cost inside the training loop.

The Gaussian is separable::

    exp(-(dx**2 + dy**2) / 2s**2) = exp(-dx**2 / 2s**2) * exp(-dy**2 / 2s**2)

so one group costs two 1-D exponentials (2*240 values) plus a 240x240 outer
product, roughly 15x cheaper.  ``verify`` checks the two agree.

Nothing upstream is modified: ``build_spot_mask`` stays the reference, and this
module only claims to reproduce it.  Anything that needs the *authoritative*
geometry should keep calling upstream.
"""
from __future__ import annotations

import numpy as np

SPOT_TOKEN_DIM = 46
SPOT_N_MAX = 15
DISC_RADIUS_FRAC = 0.476
P99_PROJ_MSH = 5.0e5
P99_AREA = 1191.4254365671309
MIN_SIGMA = 0.55
MAX_SIGMA = 60.0
TAIL_EPS = 0.02


def raster(tokens: np.ndarray, grid: int, area_scale: float = 1.0,
           p99_area: float = P99_AREA, disc_radius_frac: float = DISC_RADIUS_FRAC,
           out: np.ndarray | None = None) -> np.ndarray:
    """Rasterise ``(T, 46)`` tokens into *unnormalised* ``(T, grid, grid)``.

    Identical to ``build_spot_mask(..., gain=1.0)`` up to float rounding: same
    projection, same sigma clipping, same ``TAIL_EPS`` sparsification.  The
    caller is responsible for the ``/ max()`` step, exactly as upstream does.
    """
    tokens = np.asarray(tokens, np.float32)
    if tokens.ndim == 1:
        tokens = tokens.reshape(-1, SPOT_TOKEN_DIM)
    t = tokens.shape[0]
    if out is None:
        out = np.zeros((t, grid, grid), np.float32)
    else:
        out.fill(0.0)

    radius = disc_radius_frac * grid
    centre = (grid - 1) / 2.0
    coord = np.arange(grid, dtype=np.float32)

    for f in range(t):
        row = tokens[f]
        acc = out[f]
        for g in range(SPOT_N_MAX):
            base = 1 + 3 * g
            area_n = float(row[base + 2])
            if area_n <= 0.0:
                continue
            lon = np.deg2rad(float(row[base + 0]) * 90.0)
            lat = np.deg2rad(float(row[base + 1]) * 90.0)
            mu = max(float(np.cos(lon) * np.cos(lat)), 1e-3)

            area_msh = (min(area_n, 3.0) ** 2) * p99_area
            projected = area_msh * mu * area_scale
            radius_px = radius * np.sqrt(projected / P99_PROJ_MSH)
            sigma = float(np.clip(radius_px, MIN_SIGMA, MAX_SIGMA))

            cx = centre - radius * float(np.cos(lat) * np.sin(lon))
            cy = centre - radius * float(np.sin(lat))
            inv = 1.0 / (2.0 * sigma * sigma)
            gx = np.exp(-((coord - cx) ** 2) * inv)
            gy = np.exp(-((coord - cy) ** 2) * inv)
            np.maximum(acc, (area_n * gy[:, None] * gx[None, :]).astype(np.float32),
                       out=acc)

    out[out < TAIL_EPS] = 0.0
    return out


def window_max(tokens: np.ndarray, grid: int, area_scale: float = 1.0) -> float:
    """Max of the unnormalised window map -- the divisor upstream applies."""
    return float(raster(tokens, grid, area_scale=area_scale).max())


def raster_normalised(tokens: np.ndarray, grid: int, divisor: float,
                      area_scale: float = 1.0) -> np.ndarray:
    """``raster(...) / (divisor + 1e-6)``, the exact form all callers use."""
    return raster(tokens, grid, area_scale=area_scale) / (divisor + 1e-6)


def verify(grid: int = 240, seed: int = 0, n_frames: int = 3) -> dict:
    """Compare against upstream ``build_spot_mask``; used by the test below."""
    from opensora.datasets.spot_mask import build_spot_mask

    rng = np.random.default_rng(seed)
    tok = np.zeros((n_frames, SPOT_TOKEN_DIM), np.float32)
    for g in range(3):
        tok[:, 1 + 3 * g + 0] = rng.uniform(-0.9, 0.9, n_frames)
        tok[:, 1 + 3 * g + 1] = rng.uniform(-0.9, 0.9, n_frames)
        tok[:, 1 + 3 * g + 2] = rng.uniform(0.2, 1.4, n_frames)

    ref = build_spot_mask(tok, n_frames, grid=grid, gain=1.0, area_scale=1.0)
    got = raster(tok, grid, area_scale=1.0)
    return dict(
        max_abs_diff=float(np.abs(ref - got).max()),
        identical=bool(np.array_equal(ref, got)),
        nonzero_ref=int((ref > 0).sum()),
        nonzero_got=int((got > 0).sum()),
    )
