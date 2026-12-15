"""Sample grid: 15 validation windows through the full-resolution spot U-Net.

Same four-column layout as ``figures/fig_spot_unet_final.png``::

    ground truth | prediction | input spot map | truth(orange) vs pred(cyan)

Differences from ``eval_spot_unet_final.py`` -- both deliberate:

1. **More rows.** ``--rows 15`` instead of 6, and the samples are spread evenly
   across the sorted-by-spot-area candidate list so the grid shows a range of
   spot sizes rather than only the fifteen biggest.
2. **Sky pinned.** ``fix_offdisc`` sets the off-disc region to its known constant
   -1.0. The retained checkpoint otherwise predicts a grey sky (-0.750 vs a true
   -1.000), which makes every panel look washed out. This touches no disc pixel,
   so IoU / contrast / coverage are bit-identical to the un-corrected numbers;
   only the sky and the global MAE change. See README 6.4.

Usage::

    source env.sh
    python evaluation/viz_spot_unet_samples.py --rows 15
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from train_spot_unet import RES, build_split, disc_mask  # noqa: E402
from load_spot_unet import fix_offdisc, load_any  # noqa: E402
from eval_spot_unet_final import predict, sweep  # noqa: E402

#: Threshold used for the masks drawn in the figure (matches the final report).
SHOW_THR = -0.60
#: A frame is only eligible if it has at least this many true spot pixels.
MIN_SPOT_PX = 250


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "spot_unet.pt"))
    ap.add_argument("--rows", type=int, default=15)
    ap.add_argument("--mask-scale", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(
        HERE, "figures", "fig_spot_unet_samples15.png"))
    ap.add_argument("--no-sky-fix", action="store_true",
                    help="show the raw prediction (grey sky) instead of the fixed one")
    args = ap.parse_args()

    root = os.environ.get("SUNSPOT_DATA_ROOT", "")
    spot_csv = os.environ.get("SUNSPOT_SPOT_CSV", "")
    if not root:
        raise SystemExit("SUNSPOT_DATA_ROOT is not set; run `source env.sh` first")

    X, F, Y, names = build_split(root, "validation", spot_csv, 16, RES,
                                 mask_scale=args.mask_scale)
    dm = disc_mask(RES)
    inner, outer = dm > 0, dm == 0

    model = load_any(args.ckpt)
    print(f"loaded {args.ckpt}")
    raw = predict(model, X, F, dm)

    # Metrics must be computed on the raw prediction (fix_offdisc is a no-op
    # inside the disc, but keep the order explicit so the numbers are obviously
    # independent of the display choice).
    rows = sweep(raw, Y, inner)
    shown = min(rows, key=lambda r: abs(r["thr"] - SHOW_THR))
    print(f"at thr {shown['thr']:+.2f}: IoU {shown['iou']:.3f}, "
          f"contrast {shown['contrast']:+.3f}, "
          f"coverage {100 * shown['coverage']:.0f}%")

    preds = raw if args.no_sky_fix else [
        np.stack([fix_offdisc(p[f], outer) for f in range(p.shape[0])]) for p in raw
    ]

    # ------------------------------------------------------------- selection
    # Rank every frame by true spot area, then sample evenly across that ranking
    # so the grid spans small to large spots instead of clustering at the top.
    cand = []
    for k in range(len(X)):
        for f in range(X[k].shape[0]):
            n = int(((Y[k][f] < SHOW_THR) & inner).sum())
            if n > MIN_SPOT_PX:
                cand.append((n, k, f))
    cand.sort(reverse=True)
    if len(cand) < args.rows:
        raise SystemExit(f"only {len(cand)} frames exceed {MIN_SPOT_PX} spot px; "
                         f"cannot draw {args.rows} rows")
    step = max(1, len(cand) // args.rows)
    picks = cand[::step][: args.rows]
    print(f"{len(cand)} eligible frames; showing {len(picks)} "
          f"(spot area {picks[0][0]} .. {picks[-1][0]} px)")

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(len(picks), 4, figsize=(13.6, 2.45 * len(picks)))
    if len(picks) == 1:
        axes = axes[None]
    for r, (_, k, f) in enumerate(picks):
        g = Y[k][f]
        p = preds[k][f]
        disk = ndimage.binary_fill_holes(g > -0.98) & inner
        gs = disk & (g <= SHOW_THR)
        ps = disk & (p <= SHOW_THR)

        ax = axes[r, 0]
        ax.imshow(g, cmap="gray", vmin=-1, vmax=0.2)
        # Put the label as a normal left-side ylabel. The earlier version used a
        # rotated label at x<0, which tight_layout then clipped.
        ax.set_ylabel(f"{names[k]}\nf{f}", fontsize=6.5, ha="center", va="center")
        if r == 0:
            ax.set_title("ground truth", fontsize=9.5)

        ax = axes[r, 1]
        ax.imshow(p, cmap="gray", vmin=-1, vmax=0.2)
        if r == 0:
            ax.set_title("prediction (full-res U-Net)", fontsize=9.5)
        ax.text(0.03, 0.96,
                f"IoU {((gs & ps).sum() / max((gs | ps).sum(), 1)):.2f}\n"
                f"GT cov {100 * (gs & ps).sum() / max(gs.sum(), 1):.0f}%",
                transform=ax.transAxes, va="top", fontsize=6.5, color="w",
                bbox=dict(fc="black", alpha=0.55, pad=2, lw=0))

        ax = axes[r, 2]
        ax.imshow(X[k][f], cmap="magma")
        if r == 0:
            ax.set_title("input: spot map", fontsize=9.5)

        ax = axes[r, 3]
        ax.imshow(g, cmap="gray", vmin=-1, vmax=0.2)
        ax.imshow(np.where(gs, 1, np.nan), cmap="autumn", alpha=0.7)
        ax.imshow(np.where(ps, 1, np.nan), cmap="cool", alpha=0.5)
        if r == 0:
            ax.set_title(f"truth (orange) vs pred (cyan), thr {SHOW_THR:+.2f}",
                         fontsize=9.5)

        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    sky_note = "raw prediction (grey sky)" if args.no_sky_fix else "sky pinned to -1.0"
    fig.suptitle(
        f"Full-resolution regression on {len(picks)} validation windows: "
        f"sunspots are reproduced\n"
        f"threshold {SHOW_THR:+.2f} -> IoU {shown['iou']:.2f}, "
        f"contrast {shown['contrast']:+.3f} (GT 0.807), "
        f"{100 * shown['coverage']:.0f}% of the true spot area covered   |   {sky_note}",
        fontsize=10.5, y=0.997)
    fig.tight_layout(rect=[0.055, 0, 1, 0.985])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=190)
    fig.savefig(args.out.replace(".png", ".pdf"))
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
