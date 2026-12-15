# -*- coding: utf-8 -*-
"""Renderer comparison: fig09 (image grid) and fig10 (quantitative), English."""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from fstyle import (C_BLUE, C_RED, C_GREEN, C_ORANGE, C_PURPLE, C_GRAY,
                    panel_label, pretty, thin_cbar, save)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "figs")

WINDOWS = ["20240214_120000", "20240117_120000", "20240125_120000"]
SR_DIR = os.path.join(ROOT, "SunspotsReconstruct", "out")
DDPM_DIR = os.path.join(ROOT, "SunspotsReconstruct_DDPM", "out")


def _metrics():
    """Read both 30-window summaries instead of hard-coding their numbers.

    The DDPM figures below move whenever the sampler changes (``seed_avg``
    changes how much spot area one sample paints), so the source of truth has to
    be the summary the renderer itself wrote.
    """
    out = {}
    for tag, path in (
            ("unet", os.path.join(SR_DIR, "figures30", "summary30.json")),
            ("ddpm", os.path.join(DDPM_DIR, "figures30", "summary30.json"))):
        with open(path, "r", encoding="utf-8") as fh:
            s = json.load(fh)
        out[tag] = dict(
            pred_px_median=float(s["pred_px_median"]),
            iou_best=float(s["iou_best_mean"]),
            contrast_matched=float(s["contrast_matched_mean"]),
            corr_excess=float(s["corr_flat_mean"]) - float(s["corr_null_mean"]),
            gt_px_median=float(s["gt_px_median"]),
            n_reaching_thr=s.get("n_reaching_thr"),
            n_windows=int(s["n_windows"]),
        )
    return out


def _load(win):
    a = np.load(os.path.join(SR_DIR, "batch10", win, "reconstruction.npz"),
                allow_pickle=True)
    p = os.path.join(DDPM_DIR, f"cmp3_{win}", "reconstruction.npz")
    if not os.path.exists(p):
        p = os.path.join(DDPM_DIR, "cmp3", "reconstruction.npz")
    b = np.load(p, allow_pickle=True)
    return a, b


def fig_grid():
    data = [(w, *_load(w)) for w in WINDOWS]
    fig = plt.figure(figsize=(6.0, 4.7))
    gs = GridSpec(3, 4, figure=fig, hspace=0.10, wspace=0.06,
                  left=0.125, right=0.995, top=0.885, bottom=0.125)
    titles = ["Ground truth (HMI $\\rightarrow$ 240$^2$)", "Input spot mask",
              "U-Net reconstruction", "Pixel-space DDPM"]
    cols = [C_GRAY, C_GRAY, C_BLUE, C_RED]
    for j, t in enumerate(titles):
        fig.text(0.125 + (j + 0.5) * (0.87 / 4), 0.925, t, ha="center", va="bottom",
                 fontsize=7.4, color=cols[j], fontweight="bold")

    last_im = None
    for i, (win, a, b) in enumerate(data):
        gt = a["gt"]; mask = a["masks"]
        k = int(np.argmax((gt < -0.15).reshape(gt.shape[0], -1).sum(1)))
        ims = [gt[k], mask[k], a["images"][k], b["images"][k]]
        for j, im in enumerate(ims):
            ax = fig.add_subplot(gs[i, j])
            if j == 1:
                ax.imshow(im, cmap="magma", vmin=0,
                          vmax=max(1e-6, mask[k].max()), interpolation="nearest")
            else:
                # Shared scale keyed to the physical anchors in the colorbar
                # (sky = -1, quiet Sun = 0): everything at or above a quiet
                # patch renders white, so sunspot darkening is what shows up.
                im_artist = ax.imshow(im, cmap="gray", vmin=-1.20, vmax=0.05,
                                      interpolation="antialiased")
                if j == 0:
                    last_im = im_artist
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
        fig.text(0.014, 0.885 - (i + 0.5) * (0.76 / 3), f"{win}\nframe {k + 1:02d}",
                 ha="left", va="center", fontsize=6.4)

    cax = fig.add_axes([0.30, 0.045, 0.40, 0.016])
    cb = fig.colorbar(last_im, cax=cax, orientation="horizontal")
    thin_cbar(cb, "Normalised intensity  (sky = $-1$, quiet Sun $\\approx 0$, "
                  "spot $<-0.6$)", ticksize=6, labelsize=6.4)
    save(fig, os.path.join(OUT, "fig09_render_grid.png"))


def fig_metrics():
    m = _metrics()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5),
                             gridspec_kw={"width_ratios": [1, 1.5]})
    fig.subplots_adjust(left=0.10, right=0.985, top=0.83, bottom=0.19, wspace=0.34)

    ax = axes[0]
    labs = ["truth", "U-Net", "DDPM"]
    vals = [m["unet"]["gt_px_median"], m["unet"]["pred_px_median"],
            m["ddpm"]["pred_px_median"]]
    ax.bar(labs, vals, color=[C_GRAY, C_BLUE, C_RED], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(1, 460)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.14, f"{v:g}", ha="center", fontsize=7)
    ax.set_ylabel("Median dark pixels ($-0.60$ thr.)", fontsize=8)
    ax.set_title("Amplitude: can a dark pixel be drawn?", fontsize=7.8)
    ax.text(0.5, 0.06,
            "U-Net too shallow / DDPM crosses thr.\nbut only "
            f"{vals[2] / vals[0] * 100:.0f}% of the true area",
            transform=ax.transAxes, ha="center", fontsize=6.6, color=C_GRAY,
            linespacing=1.5)
    pretty(ax)
    panel_label(ax, "(a)", x=-0.30, y=1.10, fontsize=8)

    ax = axes[1]
    metrics = ["IoU$_{\\rm best}$", "contrast$_{\\rm matched}$",
               "corr$_{\\rm flat}-$null"]
    unet = [m["unet"]["iou_best"], m["unet"]["contrast_matched"],
            m["unet"]["corr_excess"]]
    ddpm = [m["ddpm"]["iou_best"], m["ddpm"]["contrast_matched"],
            m["ddpm"]["corr_excess"]]
    x = np.arange(len(metrics))
    ax.bar(x - 0.19, unet, 0.36, color=C_BLUE, label="U-Net")
    ax.bar(x + 0.19, ddpm, 0.36, color=C_RED, label="DDPM")
    ax.axhline(0, color="k", lw=0.7)
    for i, (u, d) in enumerate(zip(unet, ddpm)):
        ax.text(i - 0.19, u + 0.0008, f"{u:+.3f}", ha="center", fontsize=6.4)
        ax.text(i + 0.19, d + (0.0008 if d >= 0 else -0.0020), f"{d:+.3f}",
                ha="center", fontsize=6.4)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=7)
    top = max(0.020, 1.35 * max(unet + ddpm))
    ax.set_ylim(-0.0045, top)
    ax.set_ylabel(f"Metric value ({m['ddpm']['n_windows']} windows, 2024)",
                  fontsize=8)
    ax.set_title("Localisation: is the spot in the right place?", fontsize=7.8)
    ax.legend(loc="upper right", ncol=2, fontsize=6.6)
    ax.text(0.02, 0.74,
            "IoU and contrast $\\approx$ 0 for both;\nonly corr$_{\\rm flat}$ "
            "excess separates them", transform=ax.transAxes, fontsize=6.6,
            color=C_GRAY, linespacing=1.5)
    pretty(ax)
    panel_label(ax, "(b)", x=-0.14, y=1.10, fontsize=8)
    save(fig, os.path.join(OUT, "fig10_render_metrics.png"))


if __name__ == "__main__":
    fig_grid()
    fig_metrics()
