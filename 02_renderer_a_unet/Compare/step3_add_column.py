# -*- coding: utf-8 -*-
"""Step 3: append a 5th column (sunspot_Sora) to a copy of the reference figure.

The original file is never opened for writing.  It is copied byte for byte to
``out/fig2_lightcurve_to_image__unet_only.png`` and the comparison is a **new**
canvas that pastes those original pixels at x=0 and adds the new column to the
right.  So the left-hand four columns are literally the same pixels as the
figure the report already quotes, not a re-render that might differ in font
metrics or antialiasing.

Row alignment
-------------
The new column has to land on the same 15 rows as the existing image columns.
Those rectangles are not guessed: ``compare_common.row_bounds_px`` asks
matplotlib's ``GridSpec`` for them using the parameters recorded in
``viz_30.fig_lightcurve_to_image``, and rescales by the sub-pixel rounding
ratio between the nominal and the saved height.

Frames
------
sunspot_Sora's 4x causal VAE decodes 13 of the 16 input frames, so a row whose
representative frame is ``f >= 13`` has no exact counterpart.  Such rows show
the nearest frame that exists and are marked ``dagger`` in the panel, and the
column header says so.  Silently showing a different frame would misrepresent
the comparison.

Outputs
-------
``out/fig2_lightcurve_to_image__unet_only.png``      unchanged copy of the original
``out/fig2_lightcurve_to_image__unet_vs_sora.png``   the 5-column comparison
``out/sora_spot_summary.csv``                        per-row spot counts
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

import compare_common as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HEADER = "sunspot_Sora  (STDiT3-XL/2 video diffusion)"
GUTTER_PX = 26


# ------------------------------------------------------------------ disc helpers
def _disc() -> tuple[np.ndarray, np.ndarray]:
    """Same geometry as ``sr_unet.SpotRenderer`` and ``ddpm_metrics``."""
    from scipy import ndimage
    yy, xx = np.mgrid[:C.RES, :C.RES]
    r = np.sqrt((yy - C.RES / 2 + 0.5) ** 2 + (xx - C.RES / 2 + 0.5) ** 2)
    disc = r < C.DISC_FRAC * C.RES
    return disc, ndimage.binary_erosion(disc, iterations=C.RIM_ERODE)


def _spot_px(img: np.ndarray, inner_eroded: np.ndarray) -> tuple[int, float]:
    """Rim-free spot count at ``SPOT_THR`` and the deepest value on the disc."""
    return (int(((np.asarray(img) <= C.SPOT_THR) & inner_eroded).sum()),
            float(np.asarray(img)[inner_eroded].min()))


# ------------------------------------------------------------------- the strip
def _sanity_rows(bounds, height_px: int) -> None:
    """Fail loudly if the computed row rectangles cannot belong to this PNG.

    A silently mis-derived layout would still produce a picture -- just one whose
    rows do not line up with the original.  These three properties must hold for
    any GridSpec layout: strictly increasing from top to bottom, inside the image,
    equal heights.
    """
    prev_top = -1
    heights = []
    for top, bot in bounds:
        if not (0 <= top < bot <= height_px):
            raise SystemExit(f"row rectangle {top}..{bot} outside 0..{height_px}")
        if top <= prev_top:
            raise SystemExit(f"row starts are not increasing at y={top}; the "
                             f"GridSpec y-axis is probably flipped")
        prev_top = top
        heights.append(bot - top)
    if max(heights) - min(heights) > max(2, int(0.01 * np.mean(heights))):
        raise SystemExit(f"row heights are not uniform: {min(heights)}..{max(heights)}")


def _render_strip(row_bounds, col_px, height_px, frames_by_row, dpi):
    """A transparent RGBA strip, one panel per row, same pixel height as the canvas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w_in = col_px / dpi
    h_in = height_px / dpi
    fig = plt.figure(figsize=(w_in, h_in), dpi=dpi)
    fig.patch.set_alpha(0.0)

    for r, (top, bot) in enumerate(row_bounds):
        y_fig = (height_px - bot) / height_px
        h_fig = (bot - top) / height_px
        ax = fig.add_axes([0.0, y_fig, 1.0, h_fig])
        ax.set_facecolor("none")
        img, note = frames_by_row[r]
        ax.imshow(img, cmap="gray", vmin=C.VMIN, vmax=C.VMAX,
                  interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.text(0.03, 0.96, note, transform=ax.transAxes, va="top",
                fontsize=5.4, color="w",
                bbox=dict(fc="black", alpha=0.55, pad=1.6, lw=0))
        if r == 0:
            ax.set_title(HEADER + "\n13 of 16 frames decoded (4x causal VAE)",
                         fontsize=9.5)

    path = os.path.join(C.WORK, "_strip.png")
    fig.savefig(path, dpi=dpi, transparent=True)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gutter", type=int, default=GUTTER_PX,
                    help="blank pixels between the original and the new column")
    ap.add_argument("--out", default=os.path.join(
        C.OUT_DIR, "fig2_lightcurve_to_image__unet_vs_sora.png"))
    args = ap.parse_args(argv)

    from PIL import Image

    C.ensure_dirs()
    if not os.path.exists(C.REF_FIG):
        raise SystemExit(f"reference figure not found: {C.REF_FIG}")

    with open(os.path.join(C.IN_DIR, "index.json"), "r", encoding="utf-8") as fh:
        index = json.load(fh)["rows"]

    missing = [e["window"] for e in index
               if not os.path.exists(os.path.join(C.SORA_OUT,
                                                 e["window"] + ".npz"))]
    if missing:
        raise SystemExit(
            "no sora prediction for:\n  " + "\n  ".join(missing) +
            "\nrun step2 first (python step2_run_sora.py)")

    # ---- 1. an untouched copy of the original, so nothing can overwrite it
    unet_only = os.path.join(C.OUT_DIR, "fig2_lightcurve_to_image__unet_only.png")
    shutil.copyfile(C.REF_FIG, unet_only)

    orig = Image.open(C.REF_FIG).convert("RGB")
    W, H = orig.size

    # ---- 2. row rectangles of the original, rescaled to the saved pixel size
    rows_ref = len(index)
    bounds, col_nominal, h_nominal = C.row_bounds_px(rows_ref)
    sy = H / float(h_nominal)
    sx = W / float(int(round(C.FIG_SIZE_X * C.FIG_DPI)))
    bounds = [(int(round(t * sy)), int(round(b * sy))) for t, b in bounds]
    col_px = max(80, int(round(col_nominal * sx)))

    # ---- 3. pick the frame per row and measure it
    _, inner = _disc()
    frames_by_row, table = [], []
    for e in index:
        with np.load(os.path.join(C.SORA_OUT, e["window"] + ".npz")) as z:
            pred = np.asarray(z["pred"], dtype=np.float32)     # (T, 240, 240)
        if pred.ndim != 3:
            raise SystemExit(f"{e['window']}: pred has shape {pred.shape}, "
                             f"expected (T, H, W)")
        t = pred.shape[0]
        want = int(e["frame_reference"])
        use = min(want, t - 1)
        note = f"f{use}" if use == want else f"f{use}\u2020"
        frames_by_row.append((pred[use], note))
        s_px, s_min = _spot_px(pred[use], inner)
        table.append(dict(
            row=e["row"], window=e["window"],
            ref_frame=want, sora_frame=use, exact=int(use == want),
            gt_px=e["gt_px"], unet_pred_px=e["unet_pred_px"],
            sora_pred_px=s_px, sora_min_inner=round(s_min, 4),
            sora_frames=t,
        ))

    # ---- 4. render the new column and paste it on the copy
    _sanity_rows(bounds, H)
    strip_path = _render_strip(bounds, col_px, H, frames_by_row, C.FIG_DPI)
    canvas = Image.new("RGB", (W + args.gutter + col_px, H), "white")
    canvas.paste(orig, (0, 0))
    resample = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(strip_path) as s:
        strip = s.convert("RGBA")
        if strip.size != (col_px, H):
            strip = strip.resize((col_px, H), resample)
        canvas.paste(strip, (W + args.gutter, 0), strip)
    if os.path.exists(strip_path):
        os.remove(strip_path)
    # The left W pixels must still be the original; anything else means the
    # paste offset or the canvas size is wrong and the figure would silently lie.
    if canvas.crop((0, 0, W, H)).tobytes() != orig.tobytes():
        raise SystemExit("the original region of the canvas does not match the "
                         "reference figure; refusing to write it")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    canvas.save(args.out, dpi=(C.FIG_DPI, C.FIG_DPI))

    # ---- 5. numbers next to the picture
    csv_path = os.path.join(C.OUT_DIR, "sora_spot_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    n_spot_unet = sum(1 for r in table if (r["unet_pred_px"] or 0) > 0)
    n_spot_sora = sum(1 for r in table if r["sora_pred_px"] > 0)
    n_exact = sum(r["exact"] for r in table)

    print(f"original kept unchanged -> {unet_only}")
    print(f"comparison figure       -> {args.out}   ({os.path.getsize(args.out) / 1e6:.2f} MB)")
    print(f"spot table              -> {csv_path}")
    print(f"size {W}x{H} -> {canvas.size[0]}x{canvas.size[1]}   "
          f"column {col_px} px, gutter {args.gutter} px")
    print(f"rows {len(table)}   exact-frame rows {n_exact}/{len(table)}   "
          f"(dagger = sora decoded fewer frames than the row's frame index)")
    print()
    print(f"{'row':>3} {'window':<18}{'f':>4}{'sora f':>7}{'gt px':>7}"
          f"{'U-Net px':>10}{'sora px':>9}{'sora min':>10}")
    for r in table:
        mark = "" if r["exact"] else "\u2020"
        print(f"{r['row']:>3} {r['window']:<18}{r['ref_frame']:>4}"
              f"{r['sora_frame']:>6}{mark:<1}{r['gt_px']:>7}"
              f"{r['unet_pred_px']:>10}{r['sora_pred_px']:>9}"
              f"{r['sora_min_inner']:>10.3f}")
    print()
    print(f"windows with >=1 rim-free spot pixel at {C.SPOT_THR:+.2f}:  "
          f"U-Net {n_spot_unet}/{len(table)}   Sora {n_spot_sora}/{len(table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
