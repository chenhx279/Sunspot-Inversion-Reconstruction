# -*- coding: utf-8 -*-
"""Foreground metrics: scores for the 1 % of the disc that is actually a spot.

Why the usual numbers are not enough
------------------------------------
Every metric in :mod:`sr_report` -- and every image metric the project started
with, PSNR and MAE included -- averages over the **whole inner disc**.  A
sunspot covers 0.9-1.4 % of that disc (``gt_px_median`` 147.5 px out of a
rim-free disc of ~11 200 px, i.e. 1.3 %).  A prediction that paints nothing at
all therefore still reproduces 98.7 % of the pixels exactly, and PSNR rewards it:

    blank disc  ->  PSNR = 10 log10(4 / var(disc))

Measured on the same 30 windows the report scores, the *radial null* (a
perfectly calibrated, spot-free disc: the frame's own radial median profile,
which a null model can build without knowing where any spot is) reaches
**21.0 dB**, while the trained U-Net reaches **18.3 dB** and the DDPM 18.6 dB.
The null wins.  Any claim of the form "PSNR improved" is therefore a claim about
the quiet Sun, not about sunspots; the appendix of this module's paper section
shows the three numbers side by side.

What is measured instead
------------------------
All six new scores below are computed on **spot-band pixels only** -- the union
of the ground-truth spot mask and the predicted spot mask, dilated by 2 px so
that a near-miss is still charged for being one pixel off rather than for being
absent from the average:

``psnr_spot``   PSNR restricted to that band.  Same units and same 2.0 peak as
                ``psnr_disc``, so the two are directly comparable and their
                difference (``psnr_gap``) is exactly "how many of the decibels
                came from pixels that were never in question".
``skill_spot``  1 - MSE_model / MSE_null on the band, the null being the radial
                profile above.  **Positive means better than predicting no
                spots.**  Unlike PSNR this is signed and has a meaningful zero,
                which is what makes it usable as a headline number.
``crr``         Contrast Recovery Ratio: the model's spot depth divided by the
                true spot depth, ``[pred(quiet) - pred(spot)] /
                [gt(quiet) - gt(spot)]``.  1.0 = correct depth, 0 = flat, >1 =
                too dark.  This is the amplitude axis that IoU throws away,
                measured against a quiet reference drawn from the spot's own
                annulus so limb darkening cancels.
``mae_spot``    Mean absolute error on the ground-truth spot pixels, in the same
                normalised-intensity units as the images.  The "did it put the
                right number there" counterpart of ``crr``.
``rmse_flat``   RMSE after removing each image's own radial median profile.
                Equivalently: the azimuthal (spot) residual, with the
                centre-to-limb gradient -- which both images share and which
                inflates every full-disc score -- projected out.
``hit_rate``    Fraction of scorable frames whose darkest predicted blob lands
                within 0.15 disc radii of the true spot's centroid.  A single
                interpretable localisation number, unlike IoU's 0.005-vs-0.014.

``psnr_gap`` is reported alongside ``psnr_disc`` and ``psnr_spot`` so the bias is
visible rather than asserted.

Everything here is a pure function of ``(gt, pred, rim)`` and a threshold; no
model state, no randomness, nothing fitted.  ``eval_fg`` is the driver that runs
the two renderers and writes the summary.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import sr_config

#: Fixed PSNR peak, matching ``SpotRenderer.compare`` (images live in [-1, 1]).
PEAK = 2.0
#: Band margin.  Charging a prediction for being 2 px off is fair; charging it
#: for being 2 px*away from the average* is not.
BAND_GROW = 2
#: Annulus width used by the radial profile (same 4 px as ``corr_flat``).
RADIAL_BIN = 4.0
#: A detection counts as localised inside this fraction of the disc radius.
HIT_FRAC = 0.15
#: Below this many GT spot pixels a frame is not scorable (matches
#: ``spot_metrics.MIN_BLOB``).
MIN_GT_PX = 10
#: Minimum quiet-reference size for ``crr``.
MIN_QUIET_PX = 50


# --------------------------------------------------------------------- helpers
def _disc_geometry(rim: np.ndarray):
    """Centre and radius of the rim-free disc, from its own mask."""
    yy, xx = np.nonzero(rim)
    cy, cx = float(yy.mean()), float(xx.mean())
    r = float(np.sqrt(rim.sum() / np.pi))
    return cy, cx, r


def radial_profile(img: np.ndarray, rim: np.ndarray,
                   binw: float = RADIAL_BIN) -> np.ndarray:
    """Full-frame image holding just the radial median profile of ``img``.

    This is the strongest *trivial* predictor available: correct limb darkening,
    no spots.  A null model can build it without any knowledge of where a spot
    is (the spot covers ~1 % of the annulus, so the median is unaffected), which
    is what makes it a fair opponent for ``skill_spot``.
    """
    img = np.asarray(img, float)
    cy, cx, rmax = _disc_geometry(rim)
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    idx = np.floor(np.hypot(yy - cy, xx - cx) / binw).astype(np.int64)
    # Bins are indexed over the *whole frame* (the corners are far outside the
    # disc); only the rim pixels feed the per-bin statistic.
    nb = int(idx.max()) + 2

    val = img[rim]
    key = idx[rim]
    order = np.argsort(key)
    key_s, val_s = key[order], val[order]
    bounds = np.searchsorted(key_s, np.arange(nb + 1))
    prof = np.full(nb, np.nan)
    for b in range(nb):
        lo, hi = bounds[b], bounds[b + 1]
        if hi > lo:
            prof[b] = np.median(val_s[lo:hi])
    good = np.isfinite(prof)
    if good.sum() >= 2:
        prof = np.interp(np.arange(nb), np.nonzero(good)[0], prof[good])
    else:
        prof = np.full(nb, float(np.median(val)))
    return np.clip(prof[idx], -1.0, 1.0).astype(np.float32)


def band_masks(gt: np.ndarray, pred: np.ndarray, rim: np.ndarray,
               thr: float = sr_config.SPOT_THR,
               grow: int = BAND_GROW):
    """``(G, P, band)`` -- truth spots, predicted spots, and the scored band."""
    g = (np.asarray(gt) <= thr) & rim
    p = (np.asarray(pred) <= thr) & rim
    band = (g | p)
    if grow:
        band = ndimage.binary_dilation(band, iterations=int(grow))
    return g, p, band & rim


def _mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    d = np.asarray(a, float)[mask] - np.asarray(b, float)[mask]
    return float(np.mean(d * d))


def _psnr(mse: float) -> float:
    return float(10.0 * np.log10(PEAK ** 2 / max(mse, 1e-12)))


def _contrast(gt: np.ndarray, pred: np.ndarray, g: np.ndarray,
              rim: np.ndarray):
    """``(gt_depth, pred_depth)`` with a same-annulus quiet reference."""
    quiet = rim & ~ndimage.binary_dilation(g, iterations=3)
    if quiet.sum() < MIN_QUIET_PX or not g.any():
        return None, None
    gt_d = float(np.asarray(gt, float)[quiet].mean()
                 - np.asarray(gt, float)[g].mean())
    pr_d = float(np.asarray(pred, float)[quiet].mean()
                 - np.asarray(pred, float)[g].mean())
    return gt_d, pr_d


def _flattened(img: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """``img`` with its own radial median profile removed."""
    return np.asarray(img, float) - radial_profile(img, rim)


def _dark_energy(img: np.ndarray, null: np.ndarray,
                 mask: np.ndarray) -> float:
    """Total darkening ``img`` adds relative to a spot-free disc, on ``mask``."""
    d = np.clip(null - np.asarray(img, float), 0.0, None)
    return float(d[mask].sum())


# ------------------------------------------------------------------ per frame
def frame_scores(gt: np.ndarray, pred: np.ndarray, rim: np.ndarray,
                 disc: np.ndarray | None = None,
                 thr: float = sr_config.SPOT_THR) -> dict:
    """All foreground scores for one frame pair.

    ``pred`` must be the **corrected** image (off-disc sky pinned to -1), the
    same one ``compare`` scores, so ``psnr_disc`` here equals the historical
    number and the new metrics differ only by their masking.

    ``rim`` is the rim-free disc used for every spot score; ``disc`` is the full
    inner disc (limb ring included) and is used only to reproduce the historical
    PSNR.  Keeping the two separate is the point: the ring is the darkest thing
    the U-Net emits, so a limb-inclusive PSNR and a spot PSNR are not comparable
    unless one says which mask was used.
    """
    gt = np.asarray(gt, float)
    pred = np.asarray(pred, float)
    disc = rim if disc is None else disc
    null = radial_profile(gt, rim)
    g, p, band = band_masks(gt, pred, rim, thr)
    n_g = int(g.sum())

    out = dict(
        gt_px=n_g,
        pred_px=int(p.sum()),
        n_band=int(band.sum()),
        scorable=bool(n_g >= MIN_GT_PX),
        # --- reference numbers, recomputed so nothing is taken on trust ------
        psnr_disc=_psnr(_mse(pred, gt, disc)),
        mae_disc=float(np.abs(pred - gt)[disc].mean()),
        # --- the null a score has to beat -----------------------------------
        psnr_null_disc=_psnr(_mse(null, gt, disc)),
        psnr_null=_psnr(_mse(null, gt, band)),
        # --- foreground ------------------------------------------------------
        psnr_spot=_psnr(_mse(pred, gt, band)) if band.any() else float("nan"),
        rmse_flat=float(np.sqrt(np.mean(
            (_flattened(pred, rim) - _flattened(gt, rim))[rim] ** 2))),
        # Raw sums so a window can be pooled exactly the way
        # ``SpotRenderer.compare`` pools it.  A median over frames and a pooled
        # MSE differ by ~1 dB here (one bad frame moves the pool, not the
        # median), and the report's historical 18.5 dB is a pooled number, so
        # the two must not be mixed.
        _sse_disc=float(((pred - gt)[disc] ** 2).sum()),
        _sse_disc_null=float(((null - gt)[disc] ** 2).sum()),
        _n_disc=int(disc.sum()),
        _sse_band=float(((pred - gt)[band] ** 2).sum()) if band.any() else 0.0,
        _sse_band_null=float(((null - gt)[band] ** 2).sum()) if band.any() else 0.0,
        _n_band_sse=int(band.sum()),
    )
    out["psnr_gap"] = (out["psnr_disc"] - out["psnr_spot"]
                       if np.isfinite(out["psnr_spot"]) else float("nan"))

    # skill against the radial null on the spot band
    m_null = _mse(null, gt, band) if band.any() else float("nan")
    m_mod = _mse(pred, gt, band) if band.any() else float("nan")
    out["skill_spot"] = (1.0 - m_mod / m_null
                         if np.isfinite(m_null) and m_null > 0 else float("nan"))

    # How much of the darkening the model paints is in the wrong place.  1 = all
    # of it, 0 = all on the true spot.  Defined even when nothing overlaps, so
    # it survives IoU collapsing to zero -- which is exactly this project's case.
    tot = _dark_energy(pred, null, rim)
    out["dark_px"] = tot
    out["leak"] = (1.0 - _dark_energy(pred, null, g) / tot
                   if tot > 1e-6 else float("nan"))

    # amplitude axes, only meaningful where there is a truth spot
    if n_g >= MIN_GT_PX:
        out["mae_spot"] = float(np.abs(pred - gt)[g].mean())
        gt_d, pr_d = _contrast(gt, pred, g, rim)
        out["gt_depth"] = gt_d
        out["pred_depth"] = pr_d
        out["crr"] = (pr_d / gt_d
                      if gt_d is not None and abs(gt_d) > 1e-9 else float("nan"))

        cy, cx, rdisc = _disc_geometry(rim)
        gy, gx = np.nonzero(g)
        gc = np.array([gy.mean(), gx.mean()])
        if p.any():
            py, px = np.nonzero(p)
            dist = float(np.hypot(*(gc - np.array([py.mean(), px.mean()]))))
        else:
            dist = float("inf")
        out["centroid_px"] = dist
        out["centroid_frac"] = dist / rdisc if np.isfinite(dist) else float("inf")
        out["hit"] = bool(out["centroid_frac"] <= HIT_FRAC)
        out["r_gt_px"] = float(np.sqrt(n_g / np.pi))
    else:
        out.update(mae_spot=float("nan"), gt_depth=None, pred_depth=None,
                   crr=float("nan"), centroid_px=float("nan"),
                   centroid_frac=float("nan"), hit=None, r_gt_px=float("nan"))
    return out


# ----------------------------------------------------------------- per window
def window_scores(gt_stack: np.ndarray, pred_stack: np.ndarray,
                  rim: np.ndarray, disc: np.ndarray | None = None,
                  thr: float = sr_config.SPOT_THR) -> dict:
    """Aggregate :func:`frame_scores` over the frames of one window.

    The three PSNR numbers and the skill score are **pooled** over the window's
    frames (one MSE over all 16 frames), which is what
    ``SpotRenderer.compare`` does and therefore what the report's historical
    18.5 dB means.  Everything else is a median over frames.  Mixing the two
    conventions would move the headline number by ~1 dB for reasons that have
    nothing to do with the model.
    """
    gt_stack = np.asarray(gt_stack, np.float64)
    pred_stack = np.asarray(pred_stack, np.float64)
    rows = [frame_scores(gt_stack[i], pred_stack[i], rim, disc, thr)
            for i in range(len(gt_stack))]
    agg = aggregate(rows)

    rows = [r for r in rows if r.get("scorable")] or rows
    n_disc = sum(r["_n_disc"] for r in rows)
    n_band = sum(r["_n_band_sse"] for r in rows)
    sse_m = sum(r["_sse_disc"] for r in rows)
    sse_n = sum(r["_sse_disc_null"] for r in rows)
    sb_m = sum(r["_sse_band"] for r in rows)
    sb_n = sum(r["_sse_band_null"] for r in rows)

    agg["psnr_disc"] = _psnr(sse_m / n_disc) if n_disc else None
    agg["psnr_null_disc"] = _psnr(sse_n / n_disc) if n_disc else None
    if n_band:
        agg["psnr_spot"] = _psnr(sb_m / n_band)
        agg["psnr_null"] = _psnr(sb_n / n_band)
        agg["skill_spot"] = (1.0 - sb_m / sb_n) if sb_n > 0 else None
        agg["psnr_gap"] = agg["psnr_disc"] - agg["psnr_spot"]
    return dict(rows=rows, **agg)


def aggregate(rows: list[dict]) -> dict:
    """Median over scorable frames, plus the hit rate over all scorable frames.

    Medians rather than means because one collapsed window must not move a
    headline number; ``hit_rate`` is a rate by construction and is the one place
    a count is the right summary.
    """
    sc = [r for r in rows if r.get("scorable")]

    def med(key, src=sc):
        v = [r[key] for r in src
             if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.median(v)) if v else None

    def mean(key, src=sc):
        v = [r[key] for r in src
             if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(v)) if v else None

    hits = [r["hit"] for r in sc if r.get("hit") is not None]
    return dict(
        n_frames=len(rows),
        n_scorable=len(sc),
        psnr_disc=med("psnr_disc", rows),
        psnr_null_disc=med("psnr_null_disc", rows),
        psnr_null=med("psnr_null", rows),
        psnr_spot=med("psnr_spot"),
        psnr_gap=med("psnr_gap"),
        skill_spot=med("skill_spot"),
        crr=med("crr"),
        leak=med("leak"),
        mae_spot=med("mae_spot"),
        rmse_flat=med("rmse_flat", rows),
        centroid_frac=med("centroid_frac"),
        hit_rate=(float(np.mean(hits)) if hits else None),
        gt_px=med("gt_px"),
        pred_px=med("pred_px"),
        # means as well: the report quotes medians, but a bootstrap or a
        # reviewer recomputation will want the other one
        psnr_spot_mean=mean("psnr_spot"),
        skill_spot_mean=mean("skill_spot"),
        crr_mean=mean("crr"),
        leak_mean=mean("leak"),
    )
