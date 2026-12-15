# -*- coding: utf-8 -*-
"""Step 1 of the fix plan: mask augmentation.

The measured failure
--------------------
Feeding the *ground-truth* spot tokens to the delivered checkpoint scores
``iou_best = 0.093`` on windows the network was trained on, but only ``0.029`` on
held-out windows that contain **larger** spots and should therefore be easier.
That gap is memorisation: the model learned "this exact mask -> this exact image"
rather than a transferable ``mask -> darkening`` mapping.

What this module does
---------------------
Rewrites the 46-wide token rows of one window before they are rasterised, so the
network sees the same physical arrangement in a different position / size /
subset.  Three knobs, all drawn **once per window** so that the 16 frames stay
mutually coherent -- a per-frame jitter would teach the network that spots
teleport, which is not the invariance we want:

``--aug-shift``
    Rigid translation of every group on the disc, in token units (1.0 = 90
    degrees).  0.02 is ~1.8 degrees, i.e. about 2 px near disc centre.
``--aug-scale``
    Log-uniform multiplier on each group's area token, clipped to ``[1/x, x]``.
    ``sqrt(A)`` is the token, so the rendered radius scales with the multiplier.
``--aug-drop``
    Probability of deleting one randomly chosen group.

Token layout (must match ``opensora.datasets.spot_condition``)::

    [n_groups, (lon, lat, A_spot_msh) x 15]

``n_groups`` is *not* recomputed, because nothing downstream reads it -- measured:
setting it to arbitrary values leaves the rasterised mask bit-identical.  The
occupancy flag is ``A > 0``.
"""
from __future__ import annotations

import numpy as np

SPOT_TOKEN_DIM = 46
SPOT_N_MAX = 15


def augment_tokens(tokens: np.ndarray, rng: np.random.Generator,
                   shift: float = 0.0, scale: float = 2.0,
                   drop: float = 0.0) -> np.ndarray:
    """Return an augmented copy of one window's tokens, ``(T, 46)``.

    Only *non-geometric* knobs are enabled by default.  Both defaults were set by
    measurement, and both started out wrong:

    ``shift`` (default 0)
        Rigid translation of the whole window's spot pattern.  Measured at 0.02
        (about 2 px near disc centre), ``iou_best`` **monotonically degrades**
        inside a single 30-epoch run: 0.045 at epoch 6, 0.033 at 12, 0.011 at 18,
        0.008 at 24.  The reason is structural rather than a tuning problem: this
        task *is* a spatial-correspondence task, so moving the mask while leaving
        the target frame where it is deletes the only mapping the network has to
        learn, and it falls back to emitting the mean field.  Do not re-enable
        this without also moving the target.

    ``drop`` (default 0)
        Removing a group that is still visible in the ground truth.  That is label
        noise pointing in the wrong direction: it teaches the model to leave a
        real spot undarkened.  Measured at 0.25: ``iou_best`` 0.011 at epoch 6 and
        0.006 at 12, against 0.033 / 0.044 for no augmentation at all.

    ``scale`` (default 1.6) is the one that is actually safe, because it changes
    *how dark and how large* a spot is at a fixed position -- an intensity
    invariance the task genuinely has.

    Args:
        tokens: ``(T, 46)`` float array, one row per frame.
        rng: seeded generator, so a run is reproducible.
        shift: std of the rigid (d_lon, d_lat) jitter; 0 disables it.
        scale: log-uniform area multiplier is drawn from ``[1/scale, scale]``.
        drop: probability of removing one random group; 0 disables it.

    Returns:
        ``(T, 46)`` float32 array.  Rows with no group are left untouched.
    """
    out = np.array(tokens, dtype=np.float32, copy=True)
    if out.ndim == 1:
        out = out.reshape(-1, SPOT_TOKEN_DIM)
    if not out.size:
        return out

    # A window-wide rigid shift keeps the spot pattern's internal geometry and
    # its frame-to-frame motion intact: only the absolute position changes.
    if shift > 0:
        d_lon = float(rng.normal(0.0, shift))
        d_lat = float(rng.normal(0.0, shift))
    else:
        d_lon = d_lat = 0.0

    # One multiplier per group slot per window -- drawn from the window, not the
    # frame, for the same reason as above.
    if scale > 1.0:
        lo, hi = np.log(1.0 / scale), np.log(scale)
        mult = np.exp(rng.uniform(lo, hi, size=SPOT_N_MAX)).astype(np.float32)
    else:
        mult = np.ones(SPOT_N_MAX, np.float32)

    # Which slots are occupied anywhere in the window (the CSV repeats the same
    # groups across frames, so slot occupancy is stable).
    occupied = [g for g in range(SPOT_N_MAX)
                if np.any(out[:, 1 + 3 * g + 2] > 0)]
    victim = -1
    if drop > 0.0 and occupied and rng.random() < drop:
        victim = int(rng.choice(occupied))

    for g in range(SPOT_N_MAX):
        base = 1 + 3 * g
        area = out[:, base + 2]
        live = area > 0
        if not live.any():
            continue
        if g == victim:
            out[:, base:base + 3] = 0.0
            continue
        lon = out[:, base + 0] + d_lon
        lat = out[:, base + 1] + d_lat
        # Keep the group on the visible disc: |lon|,|lat| <= 1 is the token range
        # and 0.95 keeps the blob from being clipped by the limb.
        out[:, base + 0] = np.clip(lon, -0.95, 0.95)
        out[:, base + 1] = np.clip(lat, -0.95, 0.95)
        out[:, base + 2] = area * mult[g]
    return out


def empty_fraction(tokens: np.ndarray) -> float:
    """Share of frames with no group at all -- used to sanity-check ``--aug-drop``."""
    t = np.asarray(tokens, np.float32).reshape(-1, SPOT_TOKEN_DIM)
    if not t.size:
        return 1.0
    # Area tokens sit at columns 3, 6, ... 45 (1 + 3g + 2 for g in 0..14).
    occupied = (t[:, 3::3] > 0).any(axis=1)
    return float(1.0 - occupied.mean())
