"""Final evaluation + figure for the full-resolution spot model, at a sane threshold.

The trainer's built-in metrics use `SPOT_THR = -0.98`, which only matches the
12-odd deepest umbra pixels. Measured on the same weights, that threshold reports
IoU 0.000 / contrast -0.06 while -0.6 reports IoU 0.31 / contrast +0.73. This
script therefore:

  1. sweeps several thresholds so the choice is visible rather than assumed;
  2. validates the result against false positives (predicted dark area vs GT dark
     area, and how much of the GT region is covered), so "everything got darker"
     cannot pass as success;
  3. writes the comparison figure.

Usage::

    python ../evaluation/eval_spot_unet_final.py --ckpt out/spot_unet_v2.pt
"""
from __future__ import annotations

import argparse
import json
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

from train_spot_unet import (  # noqa: E402
    RES, SpotUNet, build_split, disc_mask, make_input,
)
from load_spot_unet import load_any  # noqa: E402

#: Thresholds swept for the report. -0.98 is what the original evaluator used.
THRESHOLDS = (-0.98, -0.9, -0.75, -0.6, -0.5)
#: Picked for the figure because it matches the visual extent of a sunspot.
SHOW_THR = -0.6


def load(ckpt, device="cuda"):
    # ``load_any`` handles both the retained 3-channel checkpoint
    # (``out/spot_unet.pt``) and single-channel ones, always returning 1 channel.
    return load_any(ckpt, device=device)


def predict(model, X, F, dm, device="cuda"):
    """Prediction for every frame of every window, in order."""
    out = []
    for k in range(len(X)):
        xi = torch.from_numpy(
            np.stack([make_input(X[k], F[k], f, dm) for f in range(X[k].shape[0])])
        ).to(device)
        with torch.no_grad():
            out.append(model(xi).cpu().numpy()[:, 0])
    return out


def sweep(preds, Y, inner):
    rows = []
    for thr in THRESHOLDS:
        ious, cons, covs, area_ratio, glob, gt_px = [], [], [], [], [], []
        for k in range(len(Y)):
            for f in range(Y[k].shape[0]):
                g, p = Y[k][f], preds[k][f]
                disk = ndimage.binary_fill_holes(g > -0.98) & inner
                gs = disk & (g <= thr)
                if gs.sum() < 50:            # no spot on this frame
                    continue
                ps = disk & (p <= thr)
                union = (gs | ps).sum()
                ious.append(float((gs & ps).sum()) / union if union else 0.0)
                covs.append(float((gs & ps).sum()) / gs.sum())
                area_ratio.append(ps.sum() / gs.sum())
                gt_px.append(float(gs.sum()))
                quiet = disk & ~ndimage.binary_dilation(gs, iterations=3)
                if quiet.sum() > 50:
                    cons.append(float(p[quiet].mean() - p[gs].mean()))
                glob.append(float(p[disk].mean() - g[disk].mean()))
        rows.append(dict(
            thr=thr,
            n=len(ious),
            gt_px=float(np.mean(gt_px)) if gt_px else float("nan"),
            iou=float(np.mean(ious)) if ious else float("nan"),
            contrast=float(np.mean(cons)) if cons else float("nan"),
            coverage=float(np.mean(covs)) if covs else float("nan"),
            area_ratio=float(np.median(area_ratio)) if area_ratio else float("nan"),
            brightness_bias=float(np.mean(glob)) if glob else float("nan"),
        ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "spot_unet.pt"))
    ap.add_argument("--mask-scale", type=float, default=1.0,
                    help=("must match the value the checkpoint was trained with; "
                          "1.0 for v2/v3, 10.0 for v4"))
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(HERE, "figures", "fig_spot_unet_final.png"))
    ap.add_argument("--json", default=os.path.join(HERE, "data", "spot_unet_final.json"))
    args = ap.parse_args()

    root = os.environ.get("SUNSPOT_DATA_ROOT", "")
    spot_csv = os.environ.get("SUNSPOT_SPOT_CSV", "")
    if not root:
        raise SystemExit("SUNSPOT_DATA_ROOT is not set; run `source ../env.sh` first")

    X, F, Y, names = build_split(root, "validation", spot_csv, 16, RES,
                                 mask_scale=args.mask_scale)
    dm = disc_mask(RES)
    inner = dm > 0

    model = load(args.ckpt)
    print(f"loaded {args.ckpt}")
    preds = predict(model, X, F, dm)

    rows = sweep(preds, Y, inner)
    print()
    print("=" * 88)
    print("THRESHOLD SWEEP   (same weights; GT +0.807 is the ceiling for contrast)")
    print("=" * 88)
    print(f"{'thr':>7}{'GT px':>8}{'IoU':>8}{'contrast':>10}"
          f"{'GT covered':>12}{'area pred/GT':>14}{'disc bias':>11}")
    for r in rows:
        print(f"{r['thr']:>7.2f}{r['gt_px']:>8.0f}{r['iou']:>8.3f}"
              f"{r['contrast']:>+10.3f}{100 * r['coverage']:>11.0f}%"
              f"{r['area_ratio']:>14.2f}{r['brightness_bias']:>+11.3f}")
    best = max(rows, key=lambda r: r["iou"] if not np.isnan(r["iou"]) else -1)
    print()
    print(f"best threshold by IoU: {best['thr']:+.2f}  "
          f"(IoU {best['iou']:.3f}, contrast {best['contrast']:+.3f}, "
          f"GT covered {100 * best['coverage']:.0f}%)")

    # The figure is drawn at SHOW_THR, so quote THAT row in the title. Earlier
    # versions printed SHOW_THR next to `best`'s numbers, which silently paired a
    # -0.60 label with -0.50 metrics.
    shown = min(rows, key=lambda r: abs(r["thr"] - SHOW_THR))

    # ---------------------------------------------------------------- figure
    cand = []
    for k in range(len(X)):
        for f in range(X[k].shape[0]):
            n = int(((Y[k][f] < SHOW_THR) & inner).sum())
            if n > 250:
                cand.append((n, k, f))
    cand.sort(reverse=True)
    picks = cand[:: max(1, len(cand) // args.rows)][: args.rows]
    print(f"\n{len(cand)} frames with a spot at {SHOW_THR:+.2f}; showing {len(picks)}")

    fig, axes = plt.subplots(len(picks), 4, figsize=(12.8, 3.05 * len(picks)))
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
        ax.set_ylabel(f"{names[k]}\nframe {f}", fontsize=7.5, rotation=0,
                      ha="right", va="center")
        if r == 0:
            ax.set_title("ground truth", fontsize=9.5)

        ax = axes[r, 1]
        ax.imshow(p, cmap="gray", vmin=-1, vmax=0.2)
        if r == 0:
            ax.set_title("prediction (full-res U-Net)", fontsize=9.5)
        ax.text(0.03, 0.96,
                f"IoU {((gs & ps).sum() / max((gs | ps).sum(), 1)):.2f}\n"
                f"GT cov {100 * (gs & ps).sum() / max(gs.sum(), 1):.0f}%",
                transform=ax.transAxes, va="top", fontsize=7, color="w",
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

    fig.suptitle(
        "Full-resolution regression: sunspots are reproduced\n"
        f"threshold {shown['thr']:+.2f} -> IoU {shown['iou']:.2f}, "
        f"contrast {shown['contrast']:+.3f} (GT {0.807:.3f}), "
        f"{100 * shown['coverage']:.0f}% of the true spot area covered",
        fontsize=10.5, y=0.996)
    fig.tight_layout(rect=[0.02, 0, 1, 0.958])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    fig.savefig(args.out.replace(".png", ".pdf"))
    plt.close(fig)

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(dict(checkpoint=args.ckpt, thresholds=rows,
                       best=best, show_thr=SHOW_THR), fh, indent=2)
    print(f"wrote {args.out}")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
