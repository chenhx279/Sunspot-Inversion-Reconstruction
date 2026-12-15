"""Shared plotting style and metric helpers for the evaluation figures.

Everything here is written to match the numbers produced by
``Fine_tune/eval/evaluate_checkpoints.py`` exactly, so figures and tables agree
with each other and with the training logs:

* frames live in [-1, 1], so ``data_range=2.0`` for PSNR/SSIM;
* the model decodes 13 of 16 frames, so metrics compare ``min(gt_T, pred_T)``
  frames, which is the same rule the evaluator uses;
* ``mean_image`` / ``temporal_mean`` are the two trivial anchors.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

#: Root of the project (…/Sunspots_Sora).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, "evaluation")
FIG_DIR = os.path.join(EVAL_DIR, "figures")
TABLE_DIR = os.path.join(EVAL_DIR, "tables")
DATA_DIR = os.path.join(EVAL_DIR, "data")

#: Sunspots are clamped to the darkest value by the dataset's DN/s mapping, and
#: the off-disc background reaches the same floor -- so a plain threshold cannot
#: separate them without first restricting to the solar disc.
SPOT_DARK_THRESHOLD = -0.98

# --------------------------------------------------------------------- style
# Colour-blind-safe, print-friendly palette (Okabe-Ito).
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#7F7F7F"
C_SKY = "#56B4E9"

PALETTE = [C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_SKY]


def set_paper_style(base_font: float = 9.0) -> None:
    """Configure matplotlib for publication-quality output."""
    rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 330,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": base_font,
        "axes.titlesize": base_font + 1,
        "axes.labelsize": base_font,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#000000",
        "grid.alpha": 0.10,
        "grid.linewidth": 0.5,
        "xtick.labelsize": base_font - 1,
        "ytick.labelsize": base_font - 1,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": base_font - 1,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "lines.linewidth": 1.4,
    })


def ensure_dirs() -> None:
    for d in (FIG_DIR, TABLE_DIR, DATA_DIR):
        os.makedirs(d, exist_ok=True)


def savefig(fig, name: str, also_pdf: bool = True) -> str:
    """Save to ``evaluation/figures/<name>.png`` (+ .pdf for vector inclusion)."""
    ensure_dirs()
    png = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(png)
    if also_pdf:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    plt.close(fig)
    return png


# ------------------------------------------------------------------- metrics
def frame_psnr_ssim(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Per-frame PSNR/SSIM/MAE over the shared frame count.

    Args:
        gt, pred: ``[C, T, H, W]`` arrays in [-1, 1].

    Returns:
        dict with mean ``psnr``, ``ssim``, ``mae`` and the per-frame lists.
    """
    t = min(gt.shape[1], pred.shape[1])
    psnrs, ssims, maes = [], [], []
    for i in range(t):
        g = np.transpose(gt[:, i], (1, 2, 0))
        p = np.transpose(pred[:, i], (1, 2, 0))
        psnrs.append(float(sk_psnr(g, p, data_range=2.0)))
        ssims.append(float(sk_ssim(g, p, data_range=2.0, channel_axis=2)))
        maes.append(float(np.abs(g - p).mean()))
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "mae": float(np.mean(maes)),
        "psnr_per_frame": psnrs,
        "ssim_per_frame": ssims,
        "mae_per_frame": maes,
        "num_frames": t,
    }


def spot_masks(gt_gray: np.ndarray, pred_gray: np.ndarray):
    """Disc-restricted sunspot masks.

    The disc is recovered by filling the dark holes of the bright mask: spots and
    the off-disc background share the same darkest value, so the limb is the only
    reliable boundary. Identical to the evaluator's ``_disk_mask``.
    """
    from scipy import ndimage
    disk = ndimage.binary_fill_holes(gt_gray > SPOT_DARK_THRESHOLD)
    gt_spot = disk & (gt_gray <= SPOT_DARK_THRESHOLD)
    pred_spot = disk & (pred_gray <= SPOT_DARK_THRESHOLD)
    union = (gt_spot | pred_spot).sum()
    iou = float((gt_spot & pred_spot).sum()) / union if union else 0.0
    return disk, gt_spot, pred_spot, iou


def load_metrics(folder: str) -> list[dict] | None:
    """Read ``evaluation_*/metrics.json`` / ``eval_results/.../metrics.json``."""
    path = os.path.join(folder, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else [data]


# --------------------------------------------------------------- run layout
#: (label, output dir, checkpoint sub-path, colour) for every run that has
#: numbers worth plotting. Ordered chronologically so trend lines read left→right.
STAGE_RUNS = [
    ("Stage 1\n(frozen backbone)", "0000-Sunspot_STDiT3-XL-2", C_SKY),
    ("Stage 2\n(full fine-tune)", "0001-Sunspot_STDiT3-XL-2", C_BLUE),
    ("Stage 3\n(low LR, cosine)", "0002-Sunspot_STDiT3-XL-2", C_GREEN),
]


def tensorboard_loss(tb_dir: str, tag: str = "loss") -> tuple[np.ndarray, np.ndarray]:
    """Read a scalar from a tensorboard event dir → (steps, values).

    Falls back to an empty array when the reader is unavailable, so plotting can
    still proceed from parsed logs.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return np.array([]), np.array([])
    if not os.path.isdir(tb_dir):
        return np.array([]), np.array([])
    acc = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags().get("scalars", []):
        return np.array([]), np.array([])
    ev = acc.Scalars(tag)
    return np.array([e.step for e in ev]), np.array([e.value for e in ev])


def smooth(y: np.ndarray, window: int = 25) -> np.ndarray:
    """Centred moving average that keeps the array length (edge-clamped)."""
    if len(y) < window:
        return y
    pad = window // 2
    ypad = np.pad(y, pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(ypad, kernel, mode="valid")[: len(y)]
