# -*- coding: utf-8 -*-
"""Shared paths, window list and geometry for the Compare scripts.

Nothing here is recomputed by hand that could be read from disk instead:

* the 15 windows and the representative frame of each row come from
  ``SunspotsReconstruct/out/figures15_rising_s2/summary15.json``, so this
  comparison cannot drift away from the figure it extends;
* the row rectangles of that figure are recomputed with matplotlib's own
  ``GridSpec`` using the parameters recorded in ``viz_30.fig_lightcurve_to_image``,
  so the new column lines up with the existing rows instead of being eyeballed.
"""
from __future__ import annotations

import json
import os

# ----------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.path.dirname(HERE)

SR_DIR = os.path.join(SANDBOX, "SunspotsReconstruct")
SORA_DIR = os.path.join(SANDBOX, "sunspot_Sora")
SORA_LOCAL = os.path.join(SORA_DIR, "transfer_unpacked")

#: The reference figure set that this comparison extends.
REF_SET = "figures15_rising_s2"
REF_DIR = os.path.join(SR_DIR, "out", REF_SET)
REF_JSON = os.path.join(REF_DIR, "summary15.json")
REF_FIG = os.path.join(REF_DIR, "fig2_lightcurve_to_image.png")

#: sunspot_Sora assets (the unpacked transfer tree is the one documented to run
#: on this machine: see ``transfer_unpacked/LOCAL_INFERENCE.md``).
SORA_REPO = os.path.join(SORA_LOCAL, "sunspot-with-sora")
SORA_CKPT = os.path.join(SORA_LOCAL, "weights",
                         "epoch799-global_step4000", "ema.pt")
SORA_CFG = os.path.join(SORA_REPO, "Fine_tune", "configs", "train",
                        "evaluate.py")
SORA_VAE = os.path.join(SORA_LOCAL, "saved-model", "OpenSora-VAE-v1.3")
SORA_SPOT_CSV = os.path.join(SORA_LOCAL, "spot_params",
                             "spot_params_tokens.csv")
SORA_DATA = os.path.join(SORA_LOCAL, "sunspot-with-sora-reproduce",
                         "dataset_report_v2")

WORK = os.path.join(HERE, "work")
IN_DIR = os.path.join(WORK, "inputs")
SORA_OUT = os.path.join(WORK, "sora_pred")
OUT_DIR = os.path.join(HERE, "out")

#: Where the reference windows live inside the dataset (all 15 are training
#: windows; ``_probe_split`` in the gallery reports the same thing).
BRIGHT_DIR = os.path.join(SORA_DATA, "training", "brightness", "L16-S8")

# ---------------------------------------------------------------- figure geometry
#: Verbatim from ``SunspotsReconstruct/viz_30.py::fig_lightcurve_to_image``.
#: The reference PNG was rendered with these numbers; reusing them is what makes
#: a pasted column land on the same rows.
FIG_DPI = 190
FIG_ROW_IN = 1.78
FIG_SIZE_X = 12.4
FIG_HEADER_IN = 0.72
GRID = dict(left=0.068, right=0.996, bottom=0.016, hspace=0.10, wspace=0.035)
#: width_ratios of the existing four columns: light curve + three images.
GRID_RATIOS = (1.62, 1.0, 1.0, 1.0)

#: Same constants as ``sr_unet.SpotRenderer`` / ``sr_config`` / ``ddpm_metrics``.
RES = 240
DISC_FRAC = 0.476
RIM_ERODE = 8
SPOT_THR = -0.60
#: Display window used by every image column of the reference figure.
VMIN, VMAX = -1.0, 0.2

#: sunspot_Sora takes 16 pixel frames but its 4x causal VAE decodes only 13.
SORA_NUM_FRAMES = 16


def ensure_dirs() -> None:
    for d in (WORK, IN_DIR, SORA_OUT, OUT_DIR):
        os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------- window list
def reference_rows() -> list[dict]:
    """``[{window, frame, gt_px, pred_px, ...}]`` in figure row order."""
    with open(REF_JSON, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data["windows"] if isinstance(data, dict) else data
    keep = ("window", "frame", "gt_px", "pred_px", "iou", "iou_best",
            "contrast_matched", "amp", "n")
    return [{k: r.get(k) for k in keep} for r in rows]


def windows() -> list[str]:
    return [r["window"] for r in reference_rows()]


def bright_npz(stem: str) -> str:
    return os.path.join(BRIGHT_DIR, stem + ".npz")


# ------------------------------------------------------------------ figure layout
def row_bounds_px(n_rows: int) -> tuple[list[tuple[int, int]], int, int]:
    """``([(top, bottom), ...]``, ``width_px``, ``height_px``) of the reference PNG.

    The PNG was saved by ``fig.savefig(path, dpi=190)`` with no ``bbox_inches``,
    so its pixel size is ``round(figsize * dpi)``.  The row rectangles are read
    from matplotlib's ``GridSpec`` for the *same* figure size, then rescaled by
    the tiny rounding ratio (the saved height is e.g. 5253 px for 5253.5).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig_h_in = FIG_ROW_IN * n_rows + 0.95
    fig_w_in = FIG_SIZE_X
    nominal_w = int(round(fig_w_in * FIG_DPI))
    nominal_h = int(round(fig_h_in * FIG_DPI))

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    gs = GridSpec(n_rows, len(GRID_RATIOS), figure=fig,
                  width_ratios=list(GRID_RATIOS),
                  left=GRID["left"], right=GRID["right"],
                  bottom=GRID["bottom"],
                  top=1.0 - FIG_HEADER_IN / fig_h_in,
                  hspace=GRID["hspace"], wspace=GRID["wspace"])
    # Ask each SubplotSpec for its own box instead of unpacking
    # ``get_grid_positions``: the tuple order there has changed between
    # matplotlib versions, and a silent swap would misplace every row.
    # Column 2 is the reconstruction panel, a plain 240x240 image column.
    rows = []
    for r in range(n_rows):
        x0, y0, w, h = gs[r, 2].get_position(fig).bounds
        rows.append((int(round(nominal_h - (y0 + h) * nominal_h)),
                     int(round(nominal_h - y0 * nominal_h))))
    col_px = int(round(gs[0, 2].get_position(fig).bounds[2] * nominal_w))
    plt.close(fig)
    return rows, col_px, nominal_h


def png_size(path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size
