# -*- coding: utf-8 -*-
"""Kepler-17 extension figures: Fig.11 (windows + both renderers) and Fig.12 (metrics)."""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from fstyle import (C_BLUE, C_RED, C_GREEN, C_ORANGE, C_GRAY, C_PURPLE,
                    pretty, thin_cbar, save)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "final_report", "figs")
K17 = os.path.join(ROOT, "data_package", "work")


def load(folder):
    with open(os.path.join(folder, "cases.json"), encoding="utf-8") as fh:
        rows = json.load(fh)
    z = np.load(os.path.join(folder, "cases.npz"))
    for i, r in enumerate(rows):
        r["_pred"] = z[f"pred_{i}"]
        r["_mask"] = z[f"mask_{i}"]
        r["_z"] = z[f"z_{i}"]
    return rows


def fig11():
    unet = load(os.path.join(K17, "cases"))
    ddpm = load(os.path.join(K17, "cases_ddpm"))
    picks = [0, 9, 12]
    fig = plt.figure(figsize=(6.0, 5.1))
    gs = GridSpec(len(picks), 4, figure=fig, hspace=0.16, wspace=0.06,
                  left=0.095, right=0.995, top=0.90, bottom=0.115,
                  width_ratios=[1.55, 1, 1, 1])

    heads = ["Kepler-17 light curve", "spot mask (input)", "U-Net", "pixel DDPM"]
    for j, h in enumerate(heads):
        x0 = 0.095 + sum([1.55, 1, 1, 1][:j]) * (0.90 / 4.55) + 0.5 * (0.90 / 4.55) * [1.55, 1, 1, 1][j]
        fig.text(x0, 0.935, h, ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold", color=[C_ORANGE, C_GRAY, C_BLUE, C_RED][j])

    last = None
    for i, k in enumerate(picks):
        u, d = unet[k], ddpm[k]
        ax = fig.add_subplot(gs[i, 0])
        y = np.array(u["deficit"], float) * 1e3
        t = np.arange(len(y))
        ax.plot(t, y, "-", color=C_ORANGE, lw=1.0)
        ax.plot(t, y, "o", ms=1.5, color=C_ORANGE)
        ax.axhline(0, color=C_GRAY, lw=0.5, ls=":")
        ax.set_ylabel("deficit (10$^{-3}$)", fontsize=7.4)
        ax.text(0.03, 0.87, f"{u['window']}\namp = {u['amp']*1e3:.1f}e-3",
                transform=ax.transAxes, fontsize=6.4, va="top")
        pretty(ax)
        if i < len(picks) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("frame (12 h)", fontsize=7.4)
        ax.tick_params(labelsize=7)

        for j, (img, cmap, vmin, vmax, interp) in enumerate([
                (d["_mask"], "magma", 0, max(1e-6, float(np.max(d["_mask"]))),
                 "nearest"),
                (u["_pred"], "gray", -1.20, 0.05, "antialiased"),
                (d["_pred"], "gray", -1.20, 0.05, "antialiased")], start=1):
            ax = fig.add_subplot(gs[i, j])
            last = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax,
                             interpolation=interp)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if j >= 2:
                n = u["pred_px"] if j == 2 else d["pred_px"]
                # quiet disk now renders white, so the label needs dark text
                ax.text(0.03, 0.04, f"{n} px", transform=ax.transAxes,
                        fontsize=6.2, color="k")

    cax = fig.add_axes([0.60, 0.035, 0.30, 0.016])
    cb = fig.colorbar(last, cax=cax, orientation="horizontal")
    cb.set_label("normalised intensity (sky = −1, quiet disk ≈ 0)", fontsize=6.2)
    thin_cbar(cb)
    save(fig, os.path.join(OUT, "fig11_kepler17.png"))


def fig12():
    unet = load(os.path.join(K17, "cases"))
    ddpm = load(os.path.join(K17, "cases_ddpm"))
    pu = np.array([c["pred_px"] for c in unet], float)
    pd_ = np.array([c["pred_px"] for c in ddpm], float)
    mi = np.array([c["min_inner"] for c in ddpm], float)
    sat = np.array([c["token_sat"] for c in unet], float) * 100
    amp = np.array([c["amp"] for c in unet], float)
    r2u = np.array([c["flux_r2"] for c in unet], float)
    r2d = np.array([c["flux_r2"] for c in ddpm], float)
    fname_u = np.array([c["window"] for c in unet])

    fig = plt.figure(figsize=(6.0, 3.3))
    gs = GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.36,
                  left=0.085, right=0.985, top=0.90, bottom=0.135)

    # (a) per-window dark pixels
    ax = fig.add_subplot(gs[0, 0])
    idx = np.arange(len(pu))
    ax.bar(idx - 0.2, pu, 0.4, color=C_BLUE, label="U-Net")
    ax.bar(idx + 0.2, pd_, 0.4, color=C_RED, label="DDPM")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("dark pixels", fontsize=7.4)
    ax.set_xlabel("window index", fontsize=7.4)
    ax.set_title("Dark pixels per window", fontsize=8)
    ax.legend(fontsize=6.2, loc="upper left", ncol=2)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.30, 1.04, "(a)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    # (b) deepest in-disk value
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(idx, mi, "o", ms=3.0, color=C_RED)
    ax.axhline(-0.60, color=C_GRAY, ls="--", lw=0.9)
    ax.text(0.98, -0.60, "threshold", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=6.2, color=C_GRAY)
    ax.set_ylim(float(mi.min()) - 0.15, float(max(mi.max(), -0.60)) + 0.15)
    ax.set_ylabel("deepest pixel", fontsize=7.4)
    ax.set_xlabel("window index", fontsize=7.4)
    ax.set_title("DDPM always crosses it", fontsize=8)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.32, 1.04, "(b)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    # (c) amplitude vs solar calibration
    ax = fig.add_subplot(gs[0, 2])
    ax.hist(amp * 1e3, bins=10, color=C_ORANGE, alpha=0.85)
    for v, lab in [(0.25, "AMP_IDENT"), (1.15, "PINN max")]:
        ax.axvline(v, color=C_GRAY, ls="--", lw=0.9)
        ax.text(v, ax.get_ylim()[1] * 0.92, lab, rotation=90, fontsize=5.8,
                ha="right", va="top", color=C_GRAY)
    ax.set_xlabel("window amplitude (10$^{-3}$)", fontsize=7.4)
    ax.set_ylabel("windows", fontsize=7.4)
    ax.set_title("20/20 out of solar domain", fontsize=8)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.30, 1.04, "(c)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    # (d) token saturation
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(sat, bins=[0, 10, 30, 50, 70, 90, 100], color=C_PURPLE, alpha=0.85)
    ax.set_xlabel("saturated token slots (%)", fontsize=7.4)
    ax.set_ylabel("windows", fontsize=7.4)
    ax.set_title("U-Net masks hit the cap", fontsize=8)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.30, 1.04, "(d)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    # (e) flux fit R2 parity
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(r2u, r2d, s=12, color=C_GREEN, alpha=0.8, lw=0)
    lo, hi = 0.45, 1.01
    ax.plot([lo, hi], [lo, hi], "--", color=C_GRAY, lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("U-Net run $R^2$", fontsize=7.4)
    ax.set_ylabel("DDPM run $R^2$", fontsize=7.4)
    ax.set_title("Same PINN stage", fontsize=8)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.34, 1.04, "(e)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    # (f) summary bars
    ax = fig.add_subplot(gs[1, 2])
    labs = ["U-Net\nmedian", "DDPM\nmedian"]
    vals = [float(np.median(pu)), float(np.median(pd_))]
    ax.bar(labs, vals, color=[C_BLUE, C_RED], width=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02 * max(vals), f"{v:.0f}", ha="center", fontsize=7)
    ax.set_ylabel("dark pixels", fontsize=7.4)
    ax.set_ylim(0, max(vals) * 1.45)
    ax.set_title("Median dark-pixel count", fontsize=8)
    ax.tick_params(labelsize=6.6)
    pretty(ax)
    ax.text(-0.36, 1.04, "(f)", transform=ax.transAxes, fontsize=8.6, fontweight="bold")

    save(fig, os.path.join(OUT, "fig12_kepler17_metrics.png"))


if __name__ == "__main__":
    fig11()
    fig12()
