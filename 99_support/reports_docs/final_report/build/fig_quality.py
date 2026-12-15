# -*- coding: utf-8 -*-
"""Reproduce the edge-artefact experiment: naive resize vs NaN-aware convolution.

The claim in the report is that a naive ``cv2.resize`` after ``nan_to_num(0)``
fabricates a dark ring on the solar limb, which a threshold segmentation then
reports as spots.  This script performs that comparison on one real 4096x4096
HMI frame and writes both the numbers and the panel used in Fig. 4.

Outputs
-------
``final_report/figs/fig04_quality.png``
``final_report/figs/fig04_quality.json``
"""
import json
import os
import sys

import numpy as np
import cv2
import astropy.io.fits as fits
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "final_report", "figs")
FITS = os.path.join(ROOT, "solar_dataset", "processed", "03_preprocessed_fits",
                    "train", "hmi.Ic_noLimbDark_720s.20140101_000000_TAI.1.continuum.fits")

from fstyle import (C_BLUE, C_RED, C_GRAY, C_ORANGE, panel_label, save,  # noqa: E402
                    pretty, thin_cbar)


def load_frame(path):
    with fits.open(path, memmap=False) as h:
        for hd in h:
            if hd.data is not None and getattr(hd.data, "ndim", 0) == 2:
                return np.asarray(hd.data, np.float32)
    raise SystemExit(f"no 2-D image in {path}")


def bad_mask(d):
    m = ~np.isfinite(d) | (d == 0) | (d > 1.5)
    return m


def resize_nan_aware(img, mask, out=512):
    """Normalised convolution: interpolate I*w and w, then divide."""
    valid = (~mask).astype(np.float32)
    filled = np.where(mask, 0.0, img).astype(np.float32)
    num = cv2.resize(filled, (out, out), interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid, (out, out), interpolation=cv2.INTER_AREA)
    with np.errstate(invalid="ignore", divide="ignore"):
        out_img = num / np.where(den > 1e-6, den, np.nan)
    return out_img


def resize_naive(img, out=512):
    filled = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    return cv2.resize(filled, (out, out), interpolation=cv2.INTER_AREA)


def radial_profile(img):
    n = img.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    rho = np.hypot(y - (n - 1) / 2, x - (n - 1) / 2) / (n / 2)
    nb = 60
    idx = np.clip((rho * nb).astype(int), 0, nb - 1)
    med = np.full(nb, np.nan)
    for k in range(nb):
        v = img[idx == k]
        v = v[np.isfinite(v)]
        if v.size:
            med[k] = np.median(v)
    return (np.arange(nb) + 0.5) / nb, med


def main():
    d = load_frame(FITS)
    mask = bad_mask(d)
    print("frame", d.shape, "bad fraction", float(mask.mean()))

    good = resize_nan_aware(d, mask)
    naive = resize_naive(d)

    def quiet(img):
        n = img.shape[0]
        y, x = np.mgrid[0:n, 0:n]
        rho = np.hypot(y - (n - 1) / 2, x - (n - 1) / 2) / (n / 2)
        inner = rho < 0.75
        v = img[inner]
        v = v[np.isfinite(v)]
        return float(np.median(v))

    i0g, i0n = quiet(good), quiet(naive)
    dg = good - i0g
    dn = naive - i0n

    stats = dict(
        bad_fraction=float(mask.mean()),
        i0_good=i0g, i0_naive=i0n,
        min_good=float(np.nanmin(dg)), min_naive=float(np.nanmin(dn)),
        frac_below_good=float(np.nanmean(dg < -0.15)),
        frac_below_naive=float(np.nanmean(dn < -0.15)),
    )

    # annulus counts: where does a -0.15 threshold fire?
    n = good.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    rho = np.hypot(y - (n - 1) / 2, x - (n - 1) / 2) / (n / 2)
    rim = (rho >= 0.995) & (rho <= 1.005)
    stats["rim_pixels"] = int(rim.sum())
    stats["rim_naive_dark"] = int(np.sum(dn[rim] < -0.15))
    stats["rim_good_dark"] = int(np.sum(dg[rim] < -0.15))
    stats["interior_naive_dark"] = int(np.sum((dn < -0.15) & (rho < 0.99)))
    stats["interior_good_dark"] = int(np.sum((dg < -0.15) & (rho < 0.99)))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    fig = plt.figure(figsize=(6.0, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.30,
                          left=0.055, right=0.985, top=0.86, bottom=0.16)

    v = 0.30
    for j, (img, ttl) in enumerate([(dg, "NaN-aware convolution"), (dn, "Naive resize + zero fill")]):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(np.clip(img, -v, v), cmap="RdBu_r",
                       norm=TwoSlopeNorm(0.0, -v, v), origin="lower")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(ttl, fontsize=8.2)
        panel_label(ax, f"({chr(97 + j)})", x=-0.10, y=1.02)
        if j == 1:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            thin_cbar(cb, r"$\Delta I/I_0$")

    ax = fig.add_subplot(gs[0, 2])
    r1, p1 = radial_profile(dg)
    r2, p2 = radial_profile(dn)
    ax.axhline(0, color=C_GRAY, lw=0.6, ls=":")
    ax.axhline(-0.15, color=C_ORANGE, lw=0.8, ls="--")
    ax.plot(r1, p1, "-", color=C_BLUE, lw=1.3, label="NaN-aware")
    ax.plot(r2, p2, "-", color=C_RED, lw=1.3, label="naive resize")
    ax.set_xlim(0.90, 1.06)
    ax.set_ylim(-0.30, 0.06)
    ax.set_xlabel(r"Normalised heliocentric distance $\rho$", fontsize=8)
    ax.set_ylabel(r"Radial median $\Delta I/I_0$", fontsize=8)
    ax.legend(loc="lower left", fontsize=6.8)
    ax.annotate("spurious dark ring", xy=(0.998, float(np.median(p2[56:60]))),
                xytext=(0.945, -0.26), fontsize=7, color=C_RED,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C_RED))
    ax.text(0.99, -0.145, r"$\Delta I = -0.15$ threshold", ha="right", va="bottom",
            fontsize=6.4, color=C_ORANGE)
    panel_label(ax, "(c)", x=-0.20, y=1.02)
    ax.set_title("Radial profile (same frame, two treatments)", fontsize=8.0)

    save(fig, os.path.join(OUT, "fig04_quality.png"))
    with open(os.path.join(OUT, "fig04_quality.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
