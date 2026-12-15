"""Spot metrics for a single frame pair -- dependency-light on purpose.

Extracted from ``decide_spot_cond.frame_metrics`` so the full-resolution U-Net
does not have to import ``decide_spot_cond``, which pulls in the whole Open-Sora
registry (``collect_samples`` -> ``opensora.registry`` -> diffusion stack). The
U-Net only needs numpy + scipy, and the transferable bundle is much more robust
when that is actually true.

``decide_spot_cond`` re-exports this function, so there is one implementation.

Threshold note
--------------
``SPOT_THR = -0.98`` is the project's historical value and is kept as the default
for backward compatibility with the recorded result files. It is **a bad choice
for reporting**: it matches only the deepest ~73 pixels, which makes IoU collapse
to ~0 for a model that clearly works. Use ``thr=-0.60`` for anything you intend
to publish (see UNET_HANDOFF.md §6.1).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

#: Historical project threshold. Kept for reproducing old JSON files.
SPOT_THR = -0.98
#: A predicted blob must have at least this many pixels to count as a detection.
MIN_BLOB = 10
#: A detection is "localized" if its centroid is within this many pixels of truth.
LOC_RADIUS = 40.0


def frame_metrics(gt_img: np.ndarray, pred_img: np.ndarray,
                  thr: float = SPOT_THR) -> dict | None:
    """Spot-specific metrics for one frame pair, or None without a GT spot."""
    disk = ndimage.binary_fill_holes(gt_img > -0.98)
    if disk.sum() < 200:
        return None
    gt_spot = disk & (gt_img <= thr)
    if gt_spot.sum() < MIN_BLOB:
        return None

    out: dict = {"iou": 0.0, "contrast": float("nan"), "detect": 0.0,
                 "localized": 0.0, "centroid": float("nan"),
                 "gt_area": float(gt_spot.sum())}

    # Contrast: graded signal, defined even when the prediction has no blob.
    quiet = disk & ~ndimage.binary_dilation(gt_spot, iterations=3)
    if quiet.sum() > 50:
        out["contrast"] = float(pred_img[quiet].mean() - pred_img[gt_spot].mean())

    pred_spot = disk & (pred_img <= thr)
    if pred_spot.sum() >= MIN_BLOB:
        union = (gt_spot | pred_spot).sum()
        out["iou"] = float((gt_spot & pred_spot).sum() / union) if union else 0.0
        out["detect"] = 1.0
        gy, gx = np.nonzero(gt_spot)
        py, px = np.nonzero(pred_spot)
        out["centroid"] = float(np.hypot(gy.mean() - py.mean(),
                                         gx.mean() - px.mean()))
        # "Correct place", not just "a dark blob somewhere".
        out["localized"] = 1.0 if out["centroid"] <= LOC_RADIUS else 0.0
    return out
