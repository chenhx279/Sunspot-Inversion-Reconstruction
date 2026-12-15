# -*- coding: utf-8 -*-
"""Foreground-metric figure (fig13): why the disc PSNR is the wrong number.

Reads ``SunspotsReconstruct/out/metrics_fg/summary.json`` -- written by
``python -m SunspotsReconstruct.eval_fg`` -- so every value here is measured on
the same 30 windows the rest of chapter 4 uses.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from fstyle import C_BLUE, C_RED, C_GRAY, pretty, panel_label, save

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "figs")
SRC = os.path.join(ROOT, "SunspotsReconstruct", "out", "metrics_fg",
                   "summary.json")


def _load():
    with open(SRC, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    s = d["summary"]
    med = {k: v["median"] for k, v in s["renderers"].items()}
    win = {k: v["per_window"] for k, v in s["renderers"].items()}
    return s, med, win, d.get("frames", {})


def _minus(txt):
    return txt.replace("-", "\u2212")


def fig_fg():
    s, med, win, frames = _load()
    un, dd = med["unet"], med["ddpm"]
    null_disc = s["psnr_null_disc_median"]
    n_win = s["n_windows"]

    fig = plt.figure(figsize=(6.0, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.42,
                          left=0.145, right=0.985, top=0.875, bottom=0.125)

    # ---- (a) whole-disc PSNR: the null is the best model ------------------
    ax = fig.add_subplot(gs[0, 0])
    vals = [null_disc, un["psnr_disc"], dd["psnr_disc"]]
    cols = [C_GRAY, C_BLUE, C_RED]
    ax.bar(range(3), vals, 0.58, color=cols)
    ax.axhline(null_disc, color="k", ls="--", lw=0.9)
    for i, (v, c) in enumerate(zip(vals, cols)):
        txt = f"{v:.2f}"
        if i:
            txt += " " + _minus(f"({v - null_disc:+.2f})")
        ax.text(i, v + 0.07, txt, ha="center", fontsize=6.8,
                color=c, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["null", "U-Net", "DDPM"], fontsize=7.4)
    ax.set_xlim(-0.62, 2.62)
    ax.set_ylim(min(vals) - 0.55, max(vals) + 0.45)
    ax.set_ylabel("PSNR$_{\\rm disc}$ (dB)", fontsize=8)
    ax.set_title("A spot-free disc wins", fontsize=8)
    ax.text(0.5, 0.90, "dashed = null model", transform=ax.transAxes,
            ha="center", fontsize=6.2, color=C_GRAY)
    pretty(ax)
    panel_label(ax, "(a)", x=-0.32, y=1.06, fontsize=8)

    # ---- (b) the same comparison, restricted to the spot band ------------
    ax = fig.add_subplot(gs[0, 1])
    for tag, c, mk in (("unet", C_BLUE, "o"), ("ddpm", C_RED, "s")):
        rows = win[tag]
        x = np.array([r["psnr_null"] for r in rows])
        y = np.array([r["psnr_spot"] for r in rows])
        ax.scatter(x, y, s=8, color=c, marker=mk, alpha=0.75, lw=0)
        n_below = int((y < x).sum())
        ax.plot([], [], mk, color=c, ms=3.2,
                label=f"{'U-Net' if tag == 'unet' else 'DDPM'}: "
                      f"{n_below}/{len(rows)} below")
    lim = [6.0, 26.0]
    ax.plot(lim, lim, color="k", ls="--", lw=0.9)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("null, spot band (dB)", fontsize=8)
    ax.set_ylabel("model, spot band (dB)", fontsize=8)
    ax.set_title("Below the diagonal = worse", fontsize=8)
    ax.legend(loc="upper left", fontsize=5.9, handletextpad=0.5,
              borderpad=0.4, labelspacing=0.35)
    pretty(ax)
    panel_label(ax, "(b)", x=-0.30, y=1.06, fontsize=8)

    # ---- (c) signed foreground scores ------------------------------------
    # Stems + dots rather than bars: the three scores span -0.65 .. 1.00, so
    # bars would flatten skill_spot and crr into invisibility.
    ax = fig.add_subplot(gs[1, 0])
    metrics = ["skill$_{\\rm spot}$", "crr", "leak"]
    a_vals = [un["skill_spot"], un["crr"], un["leak"]]
    b_vals = [dd["skill_spot"], dd["crr"], dd["leak"]]
    x = np.arange(len(metrics))
    ax.axhline(0, color="k", lw=0.8)
    for off, vals, c, lbl, mk in ((-0.17, a_vals, C_BLUE, "U-Net", "o"),
                                  (0.17, b_vals, C_RED, "DDPM", "s")):
        ax.vlines(x + off, 0, vals, color=c, lw=1.0, alpha=0.9)
        ax.plot(x + off, vals, mk, color=c, ms=4.0, lw=0, label=lbl)
        for i, v in enumerate(vals):
            ax.text(i + off, v + (0.06 if v >= 0 else -0.09),
                    _minus(f"{v:+.2f}"), ha="center", fontsize=6.0,
                    color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.2)
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_ylim(-0.92, 1.30)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_ylabel("signed score", fontsize=8)
    ax.set_title("Both fail every foreground test", fontsize=8)
    ax.legend(loc="upper left", ncol=2, fontsize=6.2, handletextpad=0.3,
              columnspacing=0.8, borderpad=0.35)
    ax.text(0.02, 0.42, "skill: 1 = perfect,\n0 = no better than no spots\n"
                        "leak: 1 = all darkening misplaced",
            transform=ax.transAxes, fontsize=5.9, color=C_GRAY,
            ha="left", va="center", linespacing=1.55)
    pretty(ax)
    panel_label(ax, "(c)", x=-0.34, y=1.06, fontsize=8)

    # ---- (d) per-frame distribution --------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    lo, hi = -2.5, 0.6
    data, pos, colors, nclip = [], [], [], []
    for i, tag in enumerate(("unet", "ddpm")):
        v = np.array([r["skill_spot"] for r in frames.get(tag, [])
                      if r.get("skill_spot") is not None])
        nclip.append(int((v < lo).sum()))
        data.append(np.clip(v, lo, hi))
        pos.append(i)
        colors.append(C_BLUE if tag == "unet" else C_RED)
    bp = ax.boxplot(data, positions=pos, widths=0.40, showfliers=False,
                    patch_artist=True,
                    medianprops=dict(color="k", lw=1.1),
                    boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7),
                    capprops=dict(lw=0.7))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, v in enumerate(data):
        jit = rng.uniform(-0.12, 0.12, size=len(v))
        ax.scatter(np.full(len(v), pos[i]) + jit, v, s=3.8,
                   color=colors[i], alpha=0.5, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels(["U-Net", "DDPM"], fontsize=7.6)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(lo - 0.15, hi + 0.15)
    ax.set_ylabel("skill$_{\\rm spot}$ per frame", fontsize=8)
    ax.set_title("Most frames score below the null", fontsize=8)
    npos = [int((v > 0).sum()) for v in data]
    n = len(data[0])
    ax.text(0.5, 0.045,
            f"> 0: {npos[0]}/{n} (U-Net), {npos[1]}/{n} (DDPM);  "
            f"clipped at {lo:g}: {nclip[0]}, {nclip[1]}",
            transform=ax.transAxes, ha="center", fontsize=5.9, color=C_GRAY)
    pretty(ax)
    panel_label(ax, "(d)", x=-0.34, y=1.06, fontsize=8)

    fig.text(0.5, 0.972,
             f"{n_win} validation windows  |  threshold {s['threshold']:g}  |  "
             f"band = GT$\\cup$pred spots $+{s['band_grow']}$ px",
             ha="center", fontsize=6.4, color=C_GRAY)
    save(fig, os.path.join(OUT, "fig13_metrics_fg.png"))


if __name__ == "__main__":
    fig_fg()
