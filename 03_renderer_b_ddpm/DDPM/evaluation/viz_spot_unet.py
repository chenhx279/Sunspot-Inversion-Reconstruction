"""Render GT vs U-Net predictions to show how well spots are reproduced.

The numbers alone are easy to misread (a negative `contrast` next to a `localized`
of 0.29 looks contradictory), so this produces the picture that decides it: for a
handful of validation windows, ground truth beside prediction, with the GT and
predicted spot masks highlighted and the per-window metrics printed.

Layout per row:  GT frame | U-Net prediction | GT spots (red) vs predicted dark
blobs (cyan) | spot map that was fed in.

Usage::

    python ../evaluation/viz_spot_unet.py --ckpt out/spot_unet.pt --rows 6
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "sunspot-with-sora")
# ``train_spot_unet`` puts origin_opensora on sys.path by itself and works
# from both the full repo and the handoff bundle layout, so no manual
# path juggling is needed here.
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from spot_metrics import frame_metrics  # noqa: E402
from train_spot_unet import RES, SpotUNet, build_split, disc_mask, make_input  # noqa: E402
from load_spot_unet import load_any  # noqa: E402

SPOT_THR = -0.98


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "spot_unet.pt"))
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--gt-mask", action="store_true",
                    help="use the oracle (ground-truth derived) mask this checkpoint was trained on")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = os.environ.get("SUNSPOT_DATA_ROOT", "")
    spot_csv = os.environ.get("SUNSPOT_SPOT_CSV", "")
    if not root:
        raise SystemExit("SUNSPOT_DATA_ROOT is not set")

    va_x, va_f, va_y, va_names = build_split(root, "validation", spot_csv, 16, RES,
                                            gt_mask=args.gt_mask)
    dmask = disc_mask(RES)
    # ``load_any`` tolerates the 3-channel head of the retained checkpoint.
    model = load_any(args.ckpt, device="cuda")

    # Pick windows that actually contain a decent-sized spot, otherwise the
    # figure shows empty suns and proves nothing.
    cand = []
    for k in range(len(va_x)):
        maps, flux, img = va_x[k], va_f[k], va_y[k]
        best = 0.0
        for f in range(maps.shape[0]):
            g = (img[f] < -0.9) & (dmask > 0)
            best = max(best, g.sum())
        if best > 250:
            cand.append((best, k))
    cand.sort(reverse=True)
    picks = [k for _, k in cand[: args.rows]]
    print(f"{len(cand)} windows with a large spot; showing {len(picks)}")

    fig, axes = plt.subplots(len(picks), 4, figsize=(13.0, 3.05 * len(picks)))
    if len(picks) == 1:
        axes = axes[None]
    for r, k in enumerate(picks):
        maps, flux, img = va_x[k], va_f[k], va_y[k]
        f = int(np.argmax([((img[j] < -0.9) & (dmask > 0)).sum()
                           for j in range(maps.shape[0])]))
        xi = torch.from_numpy(make_input(maps, flux, f, dmask)[None]).cuda()
        with torch.no_grad():
            pred = model(xi)[0, 0].cpu().numpy()
        gt = img[f]
        disk = ndimage.binary_fill_holes(gt > SPOT_THR) & (dmask > 0)
        gs = disk & (gt <= SPOT_THR)
        ps = disk & (pred <= SPOT_THR)
        m = frame_metrics(gt, pred) or {}

        ax = axes[r, 0]
        ax.imshow(gt, cmap="gray", vmin=-1, vmax=0.15)
        ax.set_ylabel(f"{va_names[k]}\nf{f}", fontsize=7.5, rotation=0, ha="right", va="center")
        ax.set_title("ground truth" if r == 0 else "", fontsize=9)

        ax = axes[r, 1]
        ax.imshow(pred, cmap="gray", vmin=-1, vmax=0.15)
        ax.set_title("U-Net prediction" if r == 0 else "", fontsize=9)
        ax.text(0.02, 0.97,
                f"loc={m.get('localized', 0):.2f}\ncontrast={m.get('contrast', 0):+.3f}\n"
                f"iou={m.get('iou', 0):.3f}",
                transform=ax.transAxes, va="top", fontsize=7, color="w",
                bbox=dict(fc="black", alpha=0.55, pad=2, lw=0))

        ax = axes[r, 2]
        ax.imshow(gt, cmap="gray", vmin=-1, vmax=0.15)
        ax.imshow(np.where(gs, 1, np.nan), cmap="autumn", alpha=0.75)
        ax.imshow(np.where(ps, 1, np.nan), cmap="cool", alpha=0.55)
        ax.set_title("GT spots (red) vs predicted (cyan)" if r == 0 else "", fontsize=9)

        ax = axes[r, 3]
        ax.imshow(maps[f], cmap="magma")
        ax.set_title("input: spot map" if r == 0 else "", fontsize=9)

        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        ("Oracle-mask ceiling: what the architecture achieves when the spot map is correct\n"
         if args.gt_mask else
         "Full-resolution regression with the token-derived spot map\n")
        + "labels: loc = fraction of GT-spot frames with a predicted blob within 40 px",
        fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0.02, 0.0, 1, 0.965])
    out = args.out or os.path.join(
        HERE, "figures",
        "fig_spot_unet_oracle.png" if args.gt_mask else "fig_spot_unet.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".png", ".pdf"))
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
