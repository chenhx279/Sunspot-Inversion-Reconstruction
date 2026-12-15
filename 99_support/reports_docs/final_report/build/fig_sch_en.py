# -*- coding: utf-8 -*-
"""Schematic figures (English): Fig.1 roadmap, Fig.2 pipeline, Fig.13 outlook."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from fstyle import (C_BLUE, C_GRAY, C_GREEN, C_ORANGE, C_PURPLE, C_RED,
                    C_TEAL, save)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figs")
_BOXES = []


def _box(ax, x, y, w, h, text, ec=C_BLUE, fc="white", fs=7.0, bold=False,
         lw=0.9, ls="-", align="center"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.28,rounding_size=0.7",
                           linewidth=lw, edgecolor=ec, facecolor=fc,
                           linestyle=ls, zorder=2)
    ax.add_patch(patch)
    ha = "center" if align == "center" else "left"
    tx = x + w / 2 if align == "center" else x + 1.6
    t = ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs,
                zorder=3, linespacing=1.62,
                fontweight="bold" if bold else "normal")
    _BOXES.append((ax, t, x, y, w, h, text.replace("\n", " ")[:24]))


def audit(ax, tag):
    ax.figure.canvas.draw()
    r = ax.figure.canvas.get_renderer()
    bad = 0
    for (a, t, x, y, w, h, label) in _BOXES:
        if a is not ax:
            continue
        bb = t.get_window_extent(renderer=r)
        p0 = ax.transData.transform((x, y))
        p1 = ax.transData.transform((x + w, y + h))
        bw, bh = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
        if bb.width > bw * 0.99 or bb.height > bh * 0.98:
            bad += 1
            print(f"  OVERFLOW {tag}: {label} "
                  f"text={bb.width:.0f}x{bb.height:.0f} box={bw:.0f}x{bh:.0f}")
    print(f"  {tag}: {bad} overflow")


def _arrow(ax, p0, p1, color=C_GRAY, lw=0.9, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=9,
                                linewidth=lw, color=color, linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}", zorder=1,
                                shrinkA=2, shrinkB=2))


# ------------------------------------------------------------------ Fig. 1
def fig1():
    fig, ax = plt.subplots(figsize=(6.0, 3.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    stages = [
        (1.0, "Stage 1  Dataset construction", [
            "HMI continuum images\n4096² FITS, 24 h cadence",
            "Quality screening +\nNaN-aware downsampling → 512²",
            "Quiet-Sun reference I₀,\nΔI, disk-integrated F(t)",
            "Spot truth (umbra/penumbra)\nMSH, geometry B₀, L₀",
        ]),
        (34.3, "Stage 2  Light curve → parameters", [
            "Light-curve window\nΔF_rel(t), 56×24 h / 16×12 h",
            "Source count N\nBIC / AIC model comparison",
            "Amortised prior →\nper-window PINN refinement",
            "(CMD, λ, A_u, A_p)\nR², Fisher 1σ",
        ]),
        (67.6, "Stage 3  Parameters → image", [
            "Parameter → mask\nrasterisation (T, 240, 240)",
            "Conditioning\nmask concat + per-frame flux",
            "Renderer\nU-Net / pixel-space DDPM",
            "Reconstructed disk\n240×240 + validity flags",
        ]),
    ]
    w, h = 31.2, 7.4
    for x0, title, items in stages:
        ax.add_patch(Rectangle((x0 - 0.8, 3.2), w + 1.6, 50.2,
                               facecolor="#F5F7F9", edgecolor="none", zorder=0))
        ax.text(x0 + w / 2, 51.6, title, ha="center", va="center",
                fontsize=6.8, fontweight="bold")
        ys = [39.4, 27.6, 15.8, 4.0]
        for yy, t in zip(ys, items):
            _box(ax, x0, yy, w, h, t, ec=C_BLUE, fs=6.7)
        for i in range(3):
            _arrow(ax, (x0 + w / 2, ys[i]), (x0 + w / 2, ys[i + 1] + h))
    for x0 in (32.2, 65.5):
        _arrow(ax, (x0, 24.0), (x0 + 1.1, 24.0), color=C_RED, lw=1.5)

    ax.text(50, 1.1, "Evaluation layer: rim-free IoU$_{best}$ · contrast$_{matched}$ · "
                     "corr$_{flat}$ − corr$_{null}$ · PSNR  —  each stage is scored "
                     "separately, so the error can be attributed",
            ha="center", va="center", fontsize=6.9, color=C_RED)
    audit(ax, "fig1")
    save(fig, os.path.join(OUT, "fig01_roadmap.png"))


# ------------------------------------------------------------------ Fig. 2
def fig2():
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    w, h = 22.0, 11.4
    xs = [1.0, 25.4, 49.8, 74.2]
    top = [
        "1  Raw FITS\n4096², 4724 frames\n2013–2026",
        "2  Header check\nQUALITY, D$_{Sun}$\nsaturation, off-disk",
        "3  NaN-aware resize\n4096² → 512²\nnormalised convolution",
        "4  Quiet reference I₀\nΔI, F$_{raw}$, F$_{bg}$\n(disk mean unusable)",
    ]
    bot = [
        "5  Spot truth\numbra/penumbra → MSH\n(λ, φ, γ)",
        "6  Master table\n+ sliding windows\n56×24 h, stride 1",
        "8  Light-curve dataset\nΔF$_{rel}$, bg$_{ok}$\ntruth + geometry",
        "9  Φ(μ) calibration\nfit on train block\ndecide on test block",
    ]
    for x, t in zip(xs, top):
        _box(ax, x, 48.0, w, h, t, ec=C_BLUE, fs=6.6)
    for x, t in zip(xs, bot):
        _box(ax, x, 30.0, w, h, t, ec=C_GREEN, fs=6.6)
    for i in range(3):
        _arrow(ax, (xs[i] + w + 1.5, 53.7), (xs[i + 1] - 1.5, 53.7))
    _arrow(ax, (xs[3] + w / 2, 47.6), (xs[3] + w / 2, 41.7))
    for i in range(3):
        _arrow(ax, (xs[3 - i] - 1.5, 35.7), (xs[2 - i] + w + 1.5, 35.7))

    _box(ax, 0.6, 5.5, 48.0, 21.5,
         "Quality control (whether the dataset is valid at all)\n"
         "· Downsample by normalised convolution, else limb\n"
         "   interpolation fakes spots (89 % 'detection' in minimum)\n"
         "· I₀ = disk median; the disk mean carries +8.5×10⁻⁴ DC bias\n"
         "· Baseline min_periods near full window + bg$_{ok}$ mask\n"
         "   (otherwise a 26× false deficit appears)\n"
         "· Truth longitude uses 2L₀ − lon$_{code}$, not lon$_{code}$",
         ec=C_RED, fs=5.9)

    _box(ax, 50.4, 5.5, 49.0, 21.5,
         "Reconstruction dataset (2021-11 to 2024-12)\n"
         "· 240×240 normalised intensity, 12 h cadence, 2256 frames\n"
         "· 16 frames = 7.5 d; 186 train / 84 validation windows\n"
         "· Time split + 55 d buffer, geometry fingerprint asserted\n"
         "· Per-group tokens: 1 + 3N$_{max}$ = 46 per frame\n"
         "   (CMD, latitude, area MSH; N$_{max}$ = 15, zero-padded)\n"
         "· Two z-score conventions kept separate (reference 0 vs 1)",
         ec=C_GREEN, fs=5.9)
    audit(ax, "fig2")
    save(fig, os.path.join(OUT, "fig02_pipeline.png"))


# ------------------------------------------------------------------ Fig. 13
def fig13():
    fig, ax = plt.subplots(figsize=(6.0, 3.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis('off')

    _box(ax, 0.8, 28.0, 24.0, 12.0, 'Observation\nΔF_rel(t_i)\nL_data', ec=C_BLUE, fs=6.6)
    _box(ax, 26.6, 28.0, 24.0, 12.0, 'Spot evolution ODE\nλ̇, φ̇, Ȧ, γ̇\nL_phys', ec=C_PURPLE, fs=6.6)
    _box(ax, 52.4, 28.0, 24.0, 12.0, 'Empirical priors\nband, A_u/A_p, tilt\nA>=0, periodic   L_reg', ec=C_ORANGE, fs=6.6)
    _box(ax, 78.6, 28.0, 20.4, 12.0, 'Total loss\nL = Σ w_i L_i', ec=C_RED, fs=6.6, bold=True)
    for x in (25.6, 51.4, 77.2):
        _arrow(ax, (x, 34.0), (x + 0.9, 34.0))

    _box(ax, 0.8, 3.0, 32.0, 21.0,
         'Verified in this work\n'
         '· forward model is differentiable\n'
         '· Fisher 1σ: pos ±82°, area ±21.7%\n'
         '· population relation r = 0.92\n'
         '· per-window position not identifiable',
         ec=C_BLUE, fs=6.0, align='left')
    _box(ax, 33.6, 3.0, 32.0, 21.0,
         'Next: physics-informed diffusion\n'
         '· mask position / intensity aug.\n'
         '· depth loss on truth pixels only\n'
         '· PINN params correct DDPM output\n'
         '· SFT equation: field → intensity',
         ec=C_GREEN, fs=6.0, align='left')
    _box(ax, 66.4, 3.0, 32.8, 21.0,
         'Transfer to stars\n'
         '· keep α_eff, Φ(μ) as priors\n'
         '· remove rotation modulation first\n'
         '· Kepler-17: 28-106x solar domain\n'
         '· no truth → report bounds only',
         ec=C_PURPLE, fs=6.0, align='left')
    audit(ax, 'fig13')
    save(fig, os.path.join(OUT, 'fig13_outlook.png'))


if __name__ == "__main__":
    fig1()
    fig2()
    fig13()
