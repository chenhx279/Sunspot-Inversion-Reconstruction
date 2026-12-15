# -*- coding: utf-8 -*-
"""One figure that answers "what did the chain do with my light curve?".

Top row
    the input light curve, its PINN forward-model fit, and the activity bands
    the PINN was calibrated on -- so an out-of-domain window is visible at a
    glance instead of being buried in a JSON flag;

Bottom rows
    four evenly spaced frames, each as input mask / reconstruction / ground
    truth (when available) / contour overlay.
"""
from __future__ import annotations

import os

import numpy as np

from . import sr_config


def save_panel(path: str, window, pinn: dict, render: dict,
               comparison: dict | None = None, gt: np.ndarray | None = None,
               n_frames: int = 4, thr: float = sr_config.SPOT_THR,
               dpi: int = 170) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = window.T
    idx = np.unique(np.linspace(0, T - 1, min(n_frames, T)).round().astype(int))
    nrows = 1 + idx.size
    fig = plt.figure(figsize=(13.2, 2.9 + 2.45 * idx.size))
    gs = fig.add_gridspec(nrows, 4, height_ratios=[1.25] + [1.0] * idx.size,
                          hspace=0.28, wspace=0.05)

    # ------------------------------------------------------------ top: light curve
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(T)
    ax.plot(t, window.deficit, "o-", ms=4, lw=1.3, color="#1f4e79",
            label="input light curve  dF_rel")
    fit = pinn.get("_fit_deficit")
    if fit is not None and len(fit) == T:
        ax.plot(t, fit, "--", lw=1.6, color="#c00000",
                label=f"PINN forward fit  (R$^2$={pinn['flux_r2']:.3f})"
                if pinn.get("flux_r2") is not None else "PINN forward fit")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axhspan(-sr_config.PINN_DOMAIN_P90, sr_config.PINN_DOMAIN_P90,
               color="0.85", alpha=0.55, zorder=0,
               label=f"PINN calibration band  +-{sr_config.PINN_DOMAIN_P90:.1e}")
    ax.set_xlim(-0.4, T - 0.6)
    ax.set_ylabel("dF_rel  (darker > 0)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, loc="best", ncol=3, framealpha=0.9)
    ax.set_title(
        f"window {window.name}  |  preset {window.preset}  |  T={T} x "
        f"{window.step_hours:g} h = {window.span_days:.1f} d  |  "
        f"N={pinn['n']} ({pinn['source_model']})  |  "
        f"mask cells {render['mask_nonzero_cells']}",
        fontsize=10, pad=7)

    # ---------------------------------------------------------- bottom: frames
    inner = render["disc"] > 0
    for r, f in enumerate(idx):
        g = gt[f] if gt is not None else None
        cells = [fig.add_subplot(gs[1 + r, c]) for c in range(4)]

        cells[0].imshow(np.clip(render["masks"][f] / 0.30, 0.0, 1.0),
                        cmap="magma", vmin=0, vmax=1)
        cells[0].set_ylabel(f"frame {f}\n{window.timestamps[f][9:11]}:00",
                            fontsize=7.5, rotation=0, ha="right", va="center")
        if r == 0:
            cells[0].set_title("input spot mask (clipped at 0.30)", fontsize=9)

        cells[1].imshow(render["images"][f], cmap="gray", vmin=-1, vmax=0.2)
        if r == 0:
            cells[1].set_title("reconstruction (PINN params)", fontsize=9)

        if g is not None:
            cells[2].imshow(g, cmap="gray", vmin=-1, vmax=0.2)
        else:
            cells[2].imshow(np.full_like(render["images"][f], -1.0),
                            cmap="gray", vmin=-1, vmax=0.2)
            cells[2].text(0.5, 0.5, "no ground truth\nfor this window",
                          transform=cells[2].transAxes, ha="center",
                          va="center", fontsize=8, color="0.45")
        if r == 0:
            cells[2].set_title("ground truth", fontsize=9)

        ref = g if g is not None else render["images_raw"][f]
        cells[3].imshow(ref, cmap="gray", vmin=-1, vmax=0.2)
        true_spot = inner & (ref <= thr)
        pred_spot = inner & (render["images_raw"][f] <= thr)
        cells[3].imshow(np.where(true_spot, 1.0, np.nan), cmap="autumn",
                        alpha=0.75)
        cells[3].imshow(np.where(pred_spot, 1.0, np.nan), cmap="cool", alpha=0.5)
        if r == 0:
            cells[3].set_title(f"thr {thr:+.2f}: truth orange / pred cyan",
                               fontsize=9)

        for a in cells:
            a.set_xticks([])
            a.set_yticks([])

    fig.set_layout_engine("none")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_frame_pngs(folder: str, images: np.ndarray, timestamps,
                    dpi: int = 110) -> list[str]:
    """Write one PNG per reconstructed frame (``-1..0.2`` -> 0..255)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(folder, exist_ok=True)
    out = []
    for f in range(images.shape[0]):
        p = os.path.join(folder, f"frame_{f:02d}_{timestamps[f]}.png")
        fig = plt.figure(figsize=(2.4, 2.4))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.imshow(images[f], cmap="gray", vmin=-1, vmax=0.2)
        ax.set_axis_off()
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        out.append(p)
    return out
