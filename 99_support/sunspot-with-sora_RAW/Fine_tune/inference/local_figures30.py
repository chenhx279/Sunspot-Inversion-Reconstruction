"""Thirty windows, end to end: figures in the ``SunspotsReconstruct/viz_30`` house style.

``local_preview.py`` stacks one row per sample (light curve | observation |
reconstruction); thirty of those are unreadable and the mean hides the windows
where the chain fails.  This module renders the two purpose-built figures of
``SunspotsReconstruct`` instead, with the same layout, column proportions,
header style, row labels, annotation box and two-line suptitle:

``fig1_light_curves.png``
    the 30 input curves on one grid, coloured by whether the reconstruction
    for that window is above the PSNR floor;
``fig2_lightcurve_to_image.png``
    **the headline figure** -- one row per window::

        light curve window | original image | reconstruction | |GT - pred| / 2

    The fourth column is this project's analogue of the spot map in
    ``viz_30.fig_lightcurve_to_image``: the per-pixel error of the
    reconstruction, on the same ``magma`` map so a hot pixel is a wrong pixel.

The arrays are the ones ``local_preview.py --save-arrays`` writes (one
representative frame per window, not all 16), so the plotting step needs no
model and no GPU:

    python Fine_tune/inference/local_preview.py --num-samples 30 \
        --output outputs/figures30/_preview30.png \
        --save-arrays outputs/figures30/_arrays
    python Fine_tune/inference/local_figures30.py \
        --arrays outputs/figures30/_arrays --out outputs/figures30
"""
import argparse
import csv
import json
import os
from pathlib import Path

# A parent process (e.g. a Jupyter kernel) may export an inline matplotlib
# backend that is unusable for a headless savefig script, so force Agg here.
os.environ["MPLBACKEND"] = "Agg"

import numpy as np

_NAVY = "#1f4e79"
_RED = "#c00000"
_GREY = "0.55"

#: Cadence of a window: 16 SDO/HMI continuum frames, one every 12 h.
CADENCE_HOURS = 12.0

#: Below this dB a row is coloured red in fig1: the light curve alone did not
#: pin the disc down, so the row is a failure of this chain, not of the display.
PSNR_FLOOR_DB = 14.0

#: Greyscale window used for both image columns, as in ``viz_30`` (the sky is
#: pinned to -1.0 by the VAE, so anything above it is real signal).
IMSHOW_VMIN, IMSHOW_VMAX = -1.0, 0.2

#: |GT - pred| / 2 saturates here; 0.5 means the two frames differ by a full
#: unit of the [-1, 1] range on that pixel.
DIFF_VMAX = 0.5

#: Frame rule shared with ``local_preview.pick_display_frame`` and
#: ``SunspotsReconstruct/viz_30.py``: a sunspot pixel is one at least this far
#: below the quiet sun, counted on the disc after eroding the limb ring away.
SPOT_THR = -0.60
RIM_ERODE = 8


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render the 30-window figures in the SunspotsReconstruct style."
    )
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--dpi", type=int, default=170)
    return parser.parse_args()


def load_cases(array_dir):
    """One record per ``<sequence>.npz`` -- metrics recomputed from the arrays."""
    cases = []
    for path in sorted(array_dir.glob("*.npz")):
        with np.load(path) as data:
            gt = np.asarray(data["ground_truth"], np.float32)
            pred = np.asarray(data["prediction"], np.float32)
            brightness = np.asarray(data["brightness"], np.float32).reshape(-1)
            frame = int(np.asarray(data["frame_index"]).reshape(-1)[0])
            spot_counts = (
                np.asarray(data["spot_counts"], np.int64).reshape(-1)
                if "spot_counts" in data.files
                else np.zeros(0, np.int64)
            )
        if gt.shape != pred.shape:
            raise ValueError(
                "{}: ground truth {} vs prediction {}".format(
                    path.name, gt.shape, pred.shape
                )
            )
        error = np.abs(gt - pred) / 2.0
        top = float(np.percentile(error, 99.5))
        cases.append(
            dict(
                sequence=path.stem,
                gt=gt[0],
                pred=pred[0],
                error=error[0],
                brightness=brightness,
                frame=frame,
                gt_spot_px=(
                    int(spot_counts[frame]) if frame < spot_counts.size else None
                ),
                n=int(brightness.size),
                span_days=(brightness.size - 1) * CADENCE_HOURS / 24.0,
                amp=float(np.ptp(brightness)),
                mae=float(np.mean(np.abs(gt - pred))),
                psnr=(
                    10.0 * np.log10(4.0 / float(np.mean((gt - pred) ** 2)))
                    if np.mean((gt - pred) ** 2) > 0
                    else float("inf")
                ),
                r=float(np.corrcoef(gt.reshape(-1), pred.reshape(-1))[0, 1]),
                err_p995=top,
            )
        )
    if not cases:
        raise SystemExit("no .npz windows under {}".format(array_dir))
    return cases


def _hours(case):
    return np.arange(case["n"], dtype=np.float64) * CADENCE_HOURS


# ---------------------------------------------------------------------- fig 1
def fig_light_curves(cases, path, dpi=170, label=""):
    """Input curves, coloured by whether the reconstruction clears the floor."""
    import matplotlib.pyplot as plt

    ncol = 5
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(13.4, 2.05 * nrow), sharex=True
    )
    axes = np.atleast_2d(axes)
    n_bad = sum(1 for c in cases if c["psnr"] < PSNR_FLOOR_DB)

    for k, case in enumerate(cases):
        ax = axes[k // ncol, k % ncol]
        t = _hours(case)
        y = case["brightness"]
        bad = case["psnr"] < PSNR_FLOOR_DB
        col = _RED if bad else _NAVY
        ax.axhline(0.0, color=_GREY, lw=0.7, zorder=1)
        ax.plot(t, y, "-o", ms=2.4, lw=1.1, color=col, zorder=3)
        ax.axvline(t[case["frame"]], color="0.35", lw=0.7, ls="--", zorder=2)
        ax.set_title(case["sequence"], fontsize=7, pad=2.5)
        ax.text(
            0.035,
            0.94,
            "amp {:.2f}   PSNR {:.1f} dB".format(case["amp"], case["psnr"])
            + ("  <floor" if bad else ""),
            transform=ax.transAxes,
            va="top",
            fontsize=5.6,
            color=col if bad else "0.25",
        )
        ax.tick_params(labelsize=5.4, length=1.6, pad=1.5)
        ax.set_xlim(t[0] - 8, t[-1] + 8)
        if k // ncol == nrow - 1:
            ax.set_xlabel("hours from window start", fontsize=6)
        if k % ncol == 0:
            ax.set_ylabel("brightness (z scored)", fontsize=6)
    for k in range(len(cases), nrow * ncol):
        axes[k // ncol, k % ncol].set_axis_off()

    fig.suptitle(
        (label + "\n" if label else "")
        + "The input light-curve windows "
        "({} windows, {:.1f} d each, {} h cadence)\n".format(
            len(cases), cases[0]["span_days"], int(CADENCE_HOURS)
        )
        + "navy = reconstruction above {:.0f} dB;  red = below it ({} of {} "
        "windows, the light curve did not pin the disc down);  "
        "dashed line = frame shown in fig2 (most GT sunspot pixels)".format(
            PSNR_FLOOR_DB, n_bad, len(cases)
        ),
        fontsize=9.5,
        y=0.998,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- fig 2
def fig_lightcurve_to_image(cases, path, dpi=170, row_in=1.78, split="validation",
                            label=""):
    """THE figure: light curve | original | reconstruction | error map, 30 rows."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    rows = len(cases)
    fig_h = row_in * rows + 0.95
    fig = plt.figure(figsize=(12.4, fig_h))
    gs = GridSpec(
        rows,
        4,
        figure=fig,
        width_ratios=[1.62, 1.0, 1.0, 1.0],
        left=0.068,
        right=0.996,
        bottom=0.016,
        top=1.0 - 0.72 / fig_h,
        hspace=0.10,
        wspace=0.035,
    )

    for r, case in enumerate(cases):
        # ---- column 1: the conditioning light curve -------------------------
        ax = fig.add_subplot(gs[r, 0])
        t = _hours(case)
        y = case["brightness"]
        bad = case["psnr"] < PSNR_FLOOR_DB
        col = _RED if bad else _NAVY
        ax.axhline(0.0, color=_GREY, lw=0.6, zorder=1)
        ax.plot(t, y, "-o", ms=2.1, lw=1.0, color=col, zorder=3)
        ax.axvline(t[case["frame"]], color="0.30", lw=0.75, ls="--", zorder=2)
        ax.set_xlim(t[0] - 9, t[-1] + 9)
        pad = 0.12 * max(np.ptp(y), 1e-9)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.set_ylabel(
            "{}\nf{:02d}".format(case["sequence"], case["frame"]),
            fontsize=6.0,
            ha="center",
            va="center",
            labelpad=4.5,
        )
        ax.tick_params(labelsize=5.0, length=1.5, pad=1.2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))
        ax.text(
            0.028,
            0.955,
            "amp {:.2f}".format(case["amp"]),
            transform=ax.transAxes,
            va="top",
            fontsize=5.4,
            color=col if bad else "0.22",
        )
        if r == 0:
            ax.set_title("light curve window (input)", fontsize=9.5)
        if r == rows - 1:
            ax.set_xlabel("hours from window start", fontsize=6)

        # ---- column 2: original image --------------------------------------
        ax_gt = fig.add_subplot(gs[r, 1])
        ax_gt.imshow(
            case["gt"], cmap="gray", vmin=IMSHOW_VMIN, vmax=IMSHOW_VMAX
        )
        if r == 0:
            ax_gt.set_title("original image (ground truth)", fontsize=9.5)

        # ---- column 3: reconstruction --------------------------------------
        ax_pred = fig.add_subplot(gs[r, 2])
        ax_pred.imshow(
            case["pred"], cmap="gray", vmin=IMSHOW_VMIN, vmax=IMSHOW_VMAX
        )
        ax_pred.text(
            0.03,
            0.96,
            "GT spot {} px\nMAE {:.3f}   PSNR {:.1f} dB\nr {:+.2f}".format(
                "-" if case["gt_spot_px"] is None else case["gt_spot_px"],
                case["mae"],
                case["psnr"],
                case["r"],
            ),
            transform=ax_pred.transAxes,
            va="top",
            fontsize=6.2,
            color="w",
            bbox=dict(fc="black", alpha=0.55, pad=2, lw=0),
        )
        if r == 0:
            ax_pred.set_title("reconstruction (light curve only)", fontsize=9.5)

        # ---- column 4: where the reconstruction is wrong --------------------
        ax_err = fig.add_subplot(gs[r, 3])
        ax_err.imshow(case["error"], cmap="magma", vmin=0.0, vmax=DIFF_VMAX)
        ax_err.text(
            0.03,
            0.96,
            "|dI|/2 p99.5 {:.2f}".format(case["err_p995"]),
            transform=ax_err.transAxes,
            va="top",
            fontsize=6.2,
            color="w",
            bbox=dict(fc="black", alpha=0.55, pad=2, lw=0),
        )
        if r == 0:
            ax_err.set_title("error  |GT - reconstruction| / 2", fontsize=9.5)

        for axis in (ax_gt, ax_pred, ax_err):
            axis.set_xticks([])
            axis.set_yticks([])

    per_window_psnr = float(np.mean([c["psnr"] for c in cases]))
    per_window_r = float(np.mean([c["r"] for c in cases]))
    fig.suptitle(
        (label + "  |  " if label else "")
        + "Light curve -> solar disc, one row per window "
        "({} {} windows)\n".format(rows, split)
        + "columns 2-4 show, per window, the frame with the most ground-truth "
        "sunspot pixels (dashed line on the light curve)   |   mean PSNR "
        "{:.1f} dB, mean Pearson r {:+.2f}   |   greyscale window [-1, 0.2], "
        "error map saturates at {:.2f}".format(
            per_window_psnr, per_window_r, DIFF_VMAX
        ),
        fontsize=10.0,
        y=0.9985,
    )
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def write_summary(cases, path_json, path_csv):
    rows = [
        dict(
            sequence=c["sequence"],
            frame=c["frame"],
            gt_spot_px=c["gt_spot_px"],
            mae=c["mae"],
            psnr_db=c["psnr"],
            pearson_r=c["r"],
            err_p995=c["err_p995"],
            brightness_amp=c["amp"],
        )
        for c in cases
    ]
    summary = {
        "num_windows": len(rows),
        "frame_rule": (
            "argmax over the frames the model also produced of the rim-free "
            "sunspot pixel count (value <= {:.2f}, disc rim eroded by {} px), "
            "as in SunspotsReconstruct/viz_30.py".format(SPOT_THR, RIM_ERODE)
        ),
        "cadence_hours": CADENCE_HOURS,
        "psnr_floor_db": PSNR_FLOOR_DB,
        "mean_mae": float(np.mean([r["mae"] for r in rows])),
        "mean_psnr_db": float(np.mean([r["psnr_db"] for r in rows])),
        "mean_pearson_r": float(np.mean([r["pearson_r"] for r in rows])),
        "windows_below_psnr_floor": int(
            sum(1 for r in rows if r["psnr_db"] < PSNR_FLOOR_DB)
        ),
        "windows": rows,
    }
    Path(path_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(path_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main():
    args = parse_args()
    cases = load_cases(args.arrays)
    args.out.mkdir(parents=True, exist_ok=True)
    label = args.label
    fig_light_curves(
        cases, args.out / "fig1_light_curves.png", dpi=args.dpi, label=label
    )
    fig_lightcurve_to_image(
        cases,
        args.out / "fig2_lightcurve_to_image.png",
        dpi=args.dpi,
        split=args.split,
        label=label,
    )
    summary = write_summary(
        cases, args.out / "summary30.json", args.out / "summary30.csv"
    )
    print(
        "Mean over {} windows: MAE {:.4f}, PSNR {:.2f} dB, Pearson r {:+.3f}".format(
            summary["num_windows"],
            summary["mean_mae"],
            summary["mean_psnr_db"],
            summary["mean_pearson_r"],
        )
    )
    print(
        "{} of {} windows below the {:.0f} dB floor".format(
            summary["windows_below_psnr_floor"],
            summary["num_windows"],
            PSNR_FLOOR_DB,
        )
    )
    print("Saved figures to {}".format(args.out.resolve()))


if __name__ == "__main__":
    main()
