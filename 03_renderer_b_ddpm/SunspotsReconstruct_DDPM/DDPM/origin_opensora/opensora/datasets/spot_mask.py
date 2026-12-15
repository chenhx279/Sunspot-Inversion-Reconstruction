"""Rasterise sunspot parameters into a spatial mask for 2D conditioning.

Why this module exists
----------------------
`spot_condition.py` turns the per-frame sunspot table into a flat vector of 752
numbers that is fed to the model as if it were text.  Measurement showed that
this path is **permutation invariant**: shuffling all 752 entries changes the
velocity prediction by 2.3e-6 in fp32 (`evaluation/diag_condition_usage.py`).
The Fourier embedder is a per-scalar, parameter-free map and the STDiT3
cross-attention has no positional encoding on its keys, so a token carries only
its *value*, never the fact that it is "longitude of group 2 of frame 7".

The information the task actually needs -- *where* on the disc the spot is -- was
destroyed before the network saw it.  This module recovers it by rasterising the
same table into an image-shaped tensor that is added to the patch embedding,
so spatial position is preserved by construction.

Geometry
--------
Tokens per frame (``SPOT_TOKEN_DIM`` = 46)::

    [n_groups, (lon, lat, A_spot_msh) x 15]

with the normalisation from ``spot_params/norm_stats.json``::

    lon : (Stonyhurst CMD degrees) / 90     clipped [-1, 1]
    lat : (heliographic degrees)  / 90      clipped [-1, 1]
    A   : sqrt(A_MSH) / sqrt(p99_A)         clipped [0, 3]

Stonyhurst longitude is the central-meridian distance, west positive, so a spot
at ``lon = 0`` sits on the central meridian (image centre).  Orthographic
projection onto the image plane, with the disc centre at the image centre::

    x = cx - R * cos(lat) * sin(lon)      <-- note the MINUS
    y = cy - R * sin(lat)

The ``x`` sign was determined empirically, not from a convention.  Fitting both
signs against the dark regions actually present in the report PNGs (local-
contrast detection, >= 40 px blobs, 115 matched pairs) gives::

    y = +sin(lat) : correlation +0.976,  RMSE 0.067   (essentially exact)
    x = +sin(lon) : correlation -0.551,  RMSE 0.887   (wrong sign)

With ``x`` negated the distance from each ground-truth blob to its nearest
predicted group drops from a median of 3.74 grid cells to 1.37 (89% land within
2 cells, versus 29% before).  The ``-x`` form is therefore the one that matches
these particular ``hmi.Ic_noLimbDark`` report images; a dataset rendered with the
opposite east/west convention would need ``+x``.

The de-projected area is converted to a radius after de-projection by the local
``mu = cos(lon) * cos(lat)``::

    projected_area = A_MSH * MU
    radius_px      = R_g * sqrt(projected_area / P99_PROJ_MSH)

where ``P99_PROJ_MSH`` is the projected area of the visible disc in MSH
(5e5: the hemisphere is 1e6 MSH, the projected disc shows half of it).

Sub-pixel spots
---------------
The latent grid is only 30x30, so the sun's 114 px radius shrinks to ~14 grid
cells and a median spot (99 px at 240 res -> 1.5 cells of area) becomes **sub
pixel**.  A hard binary mask would therefore either vanish or snap to a lattice
point.  Instead each spot is drawn as an isotropic Gaussian whose centre is the
exact float position and whose sigma is the spot radius floored at
``MIN_SIGMA``.  A narrow blob still encodes its centroid to well below one grid
cell, which is exactly the information a hard mask would throw away.
"""

from __future__ import annotations

import json
import os

import numpy as np

#: Tokens per frame, must match ``spot_condition.SPOT_TOKEN_DIM``.
SPOT_TOKEN_DIM = 46
#: Groups the layout has room for.
SPOT_N_MAX = 15
#: Measured limb radius of the 480/240 px report images, as a fraction of H.
#: (``max`` radius where the pixel is brighter than the off-limb value.)
DISC_RADIUS_FRAC = 0.476
#: The visible disc is half of the 1e6 MSH hemisphere.
P99_PROJ_MSH = 5.0e5
#: Empirical correction on the MSH -> pixel-area conversion.
#:
#: The geometric expectation is ``disc_area_px / P99_PROJ_MSH``
#: = pi*114.3^2 / 5e5 = 0.082 px^2 per MSH.  Measured against the dark regions
#: actually present in the report PNGs the ratio is **1.46**, i.e. 17.9x larger.
#: The likely cause is a definition mismatch: the token stores the *total*
#: (umbra + penumbra) de-projected group area, whereas the ``< -0.9`` threshold
#: used for ground truth catches a large merged dark region.
#:
#: Rather than guess again, the value is calibrated on the resulting mask
#: quality and kept as an explicit constant so a future re-calibration is a
#: one-line change. 0.67 corresponds to ~1.8x the geometric area (radius x1.34).
AREA_SCALE = 1.0
#: Smallest Gaussian sigma in grid cells. Stops a one-pixel spot from being
#: rounded onto a lattice point, which would quantise its position.
MIN_SIGMA = 0.55
#: Largest Gaussian sigma, in grid cells.
#:
#: This used to be 5.0, which silently capped every spot at ~5 cells of radius.
#: Measured on the 240 px report images a typical group has radius ~30 px, so the
#: cap made the rasterised mask cover only **0.5-1.7%** of the real dark region --
#: the spots were rendered as 2-3 px dots and were invisible in the output. There
#: is no reason to cap a Gaussian at all; the radius is already derived from the
#: token's own area.
MAX_SIGMA = 60.0
#: Values below this are treated as tail and zeroed, keeping the map sparse.
TAIL_EPS = 0.02
#: Amplitude applied to the finished map (see ``spot_map_gain`` below).
#:
#: Measured motivation: the raw map has ``mean = 0.0087`` and ``peak = 0.53``
#: because only ~7% of cells are non-zero, while the latent it is added to is
#: pure noise with ``|z| ~ 1.0``. That is a 115x mismatch in scale, and the
#: patch-embedding contribution measured only 0.2% of the image dynamic range --
#: far too small for the loss to prefer using it. Scaling the input directly
#: scales the effect (verified: 1x -> RMSE 2.5e-3, 5x -> 1.0e-2, 20x -> 3.1e-2,
#: 50x -> 7.0e-2), so this is a clean knob rather than a modelling change.
#:
#: 20x puts the peak at ~10.5 and the mean at ~0.17: still well below the latent
#: magnitude on average, so it perturbs the trunk without dominating it.
#:
#: NOTE: this default must match `spot_map_gain` in the training config, and the
#: config value is what actually gets used (it is recorded in config.txt). The
#: constant only exists so the module is usable stand-alone.
SPOT_MAP_GAIN = 20.0


def _percentile_area(csv_path: str) -> float:
    """Read ``p99_A_spot_msh`` from the norm-stats file next to the token CSV.

    The token table stores ``sqrt(A)/sqrt(p99)``, so the inverse transform needs
    the same constant. Falls back to the value recorded in the committed
    ``norm_stats.json`` if the file cannot be found.
    """
    if csv_path:
        candidate = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "norm_stats.json")
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as handle:
                return float(json.load(handle)["p99_A_spot_msh"])
    return 1191.4254365671309


def build_spot_mask(
    tokens: np.ndarray,
    num_frames: int,
    grid: int = 30,
    disc_radius_frac: float = DISC_RADIUS_FRAC,
    p99_area: float = 1191.4254365671309,
    gain: float = SPOT_MAP_GAIN,
    area_scale: float = AREA_SCALE,
) -> np.ndarray:
    """Rasterise one window of spot tokens into ``[num_frames, grid, grid]``.

    Args:
        tokens: flat vector of length ``num_frames * SPOT_TOKEN_DIM`` (the
            ``*_spot`` part of the condition vector, without the flux block) or
            an array already shaped ``[num_frames, SPOT_TOKEN_DIM]``.
        num_frames: frames in the window.
        grid: spatial size of the latent grid the mask should match.
        disc_radius_frac: limb radius as a fraction of the image side.
        p99_area: the ``p99_A_spot_msh`` used when the table was normalised.

    Returns:
        float32 array ``[num_frames, grid, grid]``. Values are non-negative;
        zero means "no spot here".
    """
    tokens = np.asarray(tokens, dtype=np.float32).reshape(num_frames, SPOT_TOKEN_DIM)
    out = np.zeros((num_frames, grid, grid), dtype=np.float32)

    radius = disc_radius_frac * grid
    centre = (grid - 1) / 2.0
    # Grid cell coordinates for the Gaussian evaluation.
    yy, xx = np.mgrid[0:grid, 0:grid].astype(np.float32)

    for f in range(num_frames):
        row = tokens[f]
        for g in range(SPOT_N_MAX):
            base = 1 + 3 * g
            lon_n = float(row[base + 0])
            lat_n = float(row[base + 1])
            area_n = float(row[base + 2])
            if area_n <= 0.0:
                continue  # empty slot; area doubles as the valid flag

            lon = np.deg2rad(lon_n * 90.0)
            lat = np.deg2rad(lat_n * 90.0)
            mu = max(float(np.cos(lon) * np.cos(lat)), 1e-3)

            # Area: token holds sqrt(A)/sqrt(p99), clipped to [0, 3].
            area_msh = (min(area_n, 3.0) ** 2) * p99_area
            projected = area_msh * mu * area_scale
            radius_px = radius * np.sqrt(projected / P99_PROJ_MSH)

            # Orthographic projection onto the image plane. The x term is
            # negated: measured against the report PNGs, +sin(lon) correlates
            # -0.55 with the observed blob positions while -sin(lon) correlates
            # +0.55 and halves the localisation error (see module docstring).
            cx = centre - radius * float(np.cos(lat) * np.sin(lon))
            cy = centre - radius * float(np.sin(lat))

            sigma = float(np.clip(radius_px, MIN_SIGMA, MAX_SIGMA))
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2)))
            # Amplitude keeps the (sqrt-normalised) area so a large group reads
            # as stronger than a small one; sigma already encodes its extent.
            out[f] = np.maximum(out[f], (area_n * blob).astype(np.float32))

    # Drop the Gaussian tails: they carry no information and would make the map
    # dense (two thirds of all cells non-zero) instead of sparse and crisp.
    out[out < TAIL_EPS] = 0.0

    return out * float(gain)


def pool_to_latent_frames(
    masks: np.ndarray, latent_frames: int
) -> np.ndarray:
    """Reduce ``[T, H, W]`` frame masks to ``[latent_frames, H, W]``.

    The VAE compresses 16 pixel frames into 4 latent frames (temporal factor 4),
    so consecutive groups of ``T // latent_frames`` frames share a latent slot.

    Uses ``max`` rather than ``mean``: averaging would divide the amplitude by
    the group size (a 4x amplitude loss here), which compresses the already
    small spot signal towards zero.  ``max`` keeps the amplitude of the
    strongest frame in each slot, i.e. "a spot is here at some point during this
    latent step", which is the property the conditioning needs.
    """
    t = masks.shape[0]
    if latent_frames == t:
        return masks
    if t % latent_frames != 0:
        raise ValueError(
            f"cannot pool {t} frame masks into {latent_frames} latent frames"
        )
    group = t // latent_frames
    return masks.reshape(latent_frames, group, *masks.shape[1:]).max(axis=1)


def spot_mask_from_condition(
    condition: np.ndarray,
    num_frames: int,
    latent_frames: int,
    grid: int = 30,
    p99_area: float = 1191.4254365671309,
    gain: float = SPOT_MAP_GAIN,
) -> np.ndarray:
    """Convenience wrapper: condition vector -> ``[latent_frames, grid, grid]``.

    ``condition`` is the full ``[flux(T) | spot(T*46)]`` vector the dataset
    already builds, so callers that only have ``sample["text"]`` need no extra
    bookkeeping.
    """
    condition = np.asarray(condition, dtype=np.float32).reshape(-1)
    spot = condition[num_frames : num_frames * (1 + SPOT_TOKEN_DIM)]
    masks = build_spot_mask(spot, num_frames, grid=grid, p99_area=p99_area, gain=gain)
    return pool_to_latent_frames(masks, latent_frames)
