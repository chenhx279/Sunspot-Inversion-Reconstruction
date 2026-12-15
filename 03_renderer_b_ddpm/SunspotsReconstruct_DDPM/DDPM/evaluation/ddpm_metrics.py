# -*- coding: utf-8 -*-
"""Honest spot metrics: rim-free, annulus-matched, with a self-selected threshold.

Why this module exists
----------------------
``spot_metrics.frame_metrics`` builds its disc as ``binary_fill_holes(gt > -0.98)``.
That keeps the \u2248300\u20131000 px limb ring, and the limb ring is the only place
a smooth regression actually crosses any dark threshold.  Its IoU is therefore a
score of "how well was the limb ring reproduced", not of sunspots.  Measured on
the delivered checkpoint: upstream IoU 0.19\u20130.33 while the model predicts
**zero** spot pixels inside the rim-free disc on 14 of 15 windows.

Three conventions are reported, and they are not interchangeable:

``iou`` / ``contrast``
    upstream, limb-inclusive.  Kept so old numbers can be reproduced.  Never
    cite these for sunspots.
``iou_inner`` / ``contrast_inner``
    disc eroded by ``RIM_ERODE`` px.  Honest, but ``contrast_inner`` still carries
    the centre-to-limb gradient because its quiet reference is the whole disc.
``iou_best`` / ``contrast_matched``
    **the two to report.**  ``iou_best`` picks the threshold per frame from the
    prediction's own percentiles, which separates "the spot is in the wrong
    place" from "it is in the right place but too shallow to cross a fixed
    threshold".  ``contrast_matched`` draws its quiet reference from the GT
    spot's own annulus, removing both the limb ring and the CLV gradient.

``corr_flat`` is a radial-profile-removed Pearson r.  It **needs its null**: every
frame shares a residual azimuthal pattern, so a prediction correlates at r \u2248 0.3
with *any other date's* ground truth.  Use ``corr_flat - corr_null``.
"""
from __future__ import annotations

import numpy as np

from ddpm_paths import DISC_FRAC, RES

#: Pixels of the disc rim to drop.  8 px of a 114 px radius deletes the ring and
#: nothing else.
RIM_ERODE = 8
#: Reporting threshold.  Must be applied to GT and prediction alike.
SPOT_THR = -0.60
#: Percentiles searched by ``iou_best``; taken from the prediction's own values
#: inside the rim-free disc.
BEST_PCTS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def disc_mask(res: int = RES, frac: float = DISC_FRAC) -> np.ndarray:
    yy, xx = np.mgrid[:res, :res]
    r = np.sqrt((yy - res / 2 + 0.5) ** 2 + (xx - res / 2 + 0.5) ** 2)
    return (r < frac * res).astype(np.float32)


class SpotScorer:
    """Rim-free spot metrics for one frame, with cached geometry."""

    def __init__(self, res: int = RES, erode: int = RIM_ERODE,
                 res_px: int = RES):
        from scipy import ndimage

        self.res = res
        self.disc = disc_mask(res)
        self.inner = self.disc > 0
        self.outer = self.disc == 0
        self.inner_eroded = ndimage.binary_erosion(self.inner, iterations=erode)
        self._radial = None

    # ------------------------------------------------------------- geometry
    def radial_index(self, binw: float = 4.0) -> np.ndarray:
        """Integer radius bin per pixel, ``-1`` outside the disc."""
        if self._radial is not None:
            return self._radial
        res = self.res
        yy, xx = np.mgrid[:res, :res]
        rr = np.sqrt((yy - res / 2 + 0.5) ** 2 + (xx - res / 2 + 0.5) ** 2)
        idx = np.floor(rr / binw).astype(np.int32)
        idx[~self.inner] = -1
        self._radial = idx
        return idx

    @staticmethod
    def _bin_mean(img: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        nbin = int(idx.max()) + 1
        mean = np.zeros(nbin, np.float32)
        cnt = np.bincount(idx[mask], minlength=nbin).astype(np.float32)
        s = np.bincount(idx[mask], weights=np.asarray(img, np.float32)[mask],
                        minlength=nbin).astype(np.float32)
        ok = cnt > 0
        mean[ok] = s[ok] / cnt[ok]
        return mean

    # -------------------------------------------------------------- masks
    def spots(self, img: np.ndarray, thr: float = SPOT_THR) -> np.ndarray:
        return (np.asarray(img) <= thr) & self.inner_eroded

    # ------------------------------------------------------------ metrics
    def contrast_inner(self, gt: np.ndarray, pred: np.ndarray,
                       thr: float = SPOT_THR) -> float | None:
        from scipy import ndimage

        g = self.spots(gt, thr)
        if not g.any():
            return None
        quiet = self.inner_eroded & ~ndimage.binary_dilation(g, iterations=3)
        if quiet.sum() < 50:
            return None
        return float(np.asarray(pred)[quiet].mean() - np.asarray(pred)[g].mean())

    def contrast_matched(self, gt: np.ndarray, pred: np.ndarray,
                         thr: float = SPOT_THR, binw: float = 4.0) -> float | None:
        """Contrast with the quiet reference taken from the spot's own annulus."""
        g = self.spots(gt, thr)
        if not g.any():
            return None
        idx = self.radial_index(binw)
        quiet_mask = self.inner_eroded & ~np.asarray(g)
        base = self._bin_mean(pred, quiet_mask, idx)
        ring = idx[g]
        good = base[ring] != 0
        if not good.any():
            return None
        return float(np.mean(base[ring][good] - np.asarray(pred)[g][good]))

    def corr_inner(self, gt: np.ndarray, pred: np.ndarray) -> float | None:
        a = np.asarray(gt)[self.inner_eroded]
        b = np.asarray(pred)[self.inner_eroded]
        if a.std() < 1e-8 or b.std() < 1e-8:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def corr_flat(self, gt: np.ndarray, pred: np.ndarray,
                  binw: float = 4.0) -> float | None:
        """Pearson r after removing each image's own radial profile."""
        idx = self.radial_index(binw)
        ga = self._bin_mean(gt, self.inner_eroded, idx)[idx]
        pa = self._bin_mean(pred, self.inner_eroded, idx)[idx]
        m = self.inner_eroded
        a = (np.asarray(gt, np.float32) - ga)[m]
        b = (np.asarray(pred, np.float32) - pa)[m]
        if a.std() < 1e-8 or b.std() < 1e-8:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def best_iou(self, gt: np.ndarray, pred: np.ndarray,
                 thr: float = SPOT_THR):
        """Best rim-free IoU over thresholds drawn from the prediction itself."""
        g = self.spots(gt, thr)
        if not g.any():
            return None, None
        arr = np.asarray(pred)
        vals = arr[self.inner_eroded]
        best = (None, None)
        for q in BEST_PCTS:
            t = float(np.percentile(vals, q))
            cand = self.inner_eroded & (arr <= t)
            union = int((cand | g).sum())
            if not union:
                continue
            iou = int((cand & g).sum()) / union
            if best[0] is None or iou > best[0]:
                best = (iou, t)
        return best

    def frame(self, gt: np.ndarray, pred: np.ndarray,
              thr: float = SPOT_THR) -> dict:
        """All conventions for one frame pair."""
        g = self.spots(gt, thr)
        p = self.spots(pred, thr)
        inter = int((g & p).sum())
        union = int((g | p).sum())
        iou_best, thr_best = self.best_iou(gt, pred, thr)
        return dict(
            gt_px=int(g.sum()),
            pred_px=int(p.sum()),
            inter_px=inter,
            # None, not 0: "nothing to find" is not "the model failed".
            iou=(inter / union) if (g.sum() and union) else None,
            coverage=(inter / int(g.sum())) if g.sum() else None,
            contrast_inner=self.contrast_inner(gt, pred, thr),
            contrast_matched=self.contrast_matched(gt, pred, thr),
            corr=self.corr_inner(gt, pred),
            corr_flat=self.corr_flat(gt, pred),
            iou_best=iou_best,
            thr_best=thr_best,
        )

    def best_frame(self, gt_windows: np.ndarray, thr: float = SPOT_THR) -> int:
        """Index of the frame with the most rim-free GT spot pixels."""
        return int(np.argmax([int(self.spots(f, thr).sum())
                              for f in np.asarray(gt_windows)]))


def aggregate(rows: list[dict]) -> dict:
    """Mean of each metric over windows, skipping frames with nothing to score."""
    out = {}
    for key in ("gt_px", "pred_px", "iou", "contrast_inner",
                "contrast_matched", "corr", "corr_flat", "iou_best", "psnr"):
        vals = [r[key] for r in rows
                if r.get(key) is not None and np.isfinite(r[key])]
        out[key] = float(np.mean(vals)) if vals else None
    out["n_windows"] = len(rows)
    out["n_scored"] = sum(1 for r in rows if r.get("iou_best") is not None)
    out["n_pred_nonzero"] = sum(1 for r in rows if r.get("pred_px", 0) > 0)
    return out
