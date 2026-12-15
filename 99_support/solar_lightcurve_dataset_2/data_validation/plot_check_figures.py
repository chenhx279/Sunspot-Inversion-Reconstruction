"""
数据集2 训练前检查图生成脚本
================================
生成两张检查图到 data_validation/:
  1. dataset2_check_lightcurves.png — 光变曲线统计图(时序/直方图/箱线/样本数)
  2. dataset2_check_samples.png    — 样本图(Raw原始 / Preprocessed预处理 / Flux Window)

运行方式(在 solar_lightcurve_dataset_2 目录下):
    python data_validation/plot_check_figures.py
"""

import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits

# =====================================================================
# 路径配置
# =====================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data_validation")
IDX_PATH = os.path.join(PROJECT_ROOT, "06_dataset_index", "dataset_index.jsonl")
NPZ_PATH = os.path.join(PROJECT_ROOT, "04_processed_data", "flux_sequences.npz")
IMG_ROOT = os.path.join(PROJECT_ROOT, "05_preprocessed_image")
RAW_ROOT = os.path.join(PROJECT_ROOT, "01_raw_fits")

SEG_NAMES = ["01_data", "02_data", "03_data", "04_data", "05_data"]
SEG_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
SEG_LABELS = ["01: 2013 Max", "02: 2015 Decline", "03: 2019-20 Min",
              "04: 2023 Rise", "05: 2026 Max (Val)"]

SAMPLES_PER_SEG = 2  # 每个段抽样样本数
RANDOM_SEED = 42

# =====================================================================
# 图 1: 光变曲线统计图
# =====================================================================
def plot_lightcurves():
    """生成 dataset2_check_lightcurves.png"""
    d = np.load(NPZ_PATH, allow_pickle=True)
    with open(IDX_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) F_norm time series
    for s, c, lb in zip(SEG_NAMES, SEG_COLORS, SEG_LABELS):
        fn = d[f"{s}_F_norm"]
        axes[0, 0].plot(np.arange(len(fn)), fn, color=c, alpha=0.7,
                        label=f"{lb} (n={len(fn)})")
    axes[0, 0].set_title("Light Curves F_norm by Segment (z-score)")
    axes[0, 0].set_xlabel("Frame Index (1 frame / 24h)")
    axes[0, 0].set_ylabel("F_norm")
    axes[0, 0].legend(fontsize=8)

    # (b) F_norm histogram
    for s, c, lb in zip(SEG_NAMES, SEG_COLORS, SEG_LABELS):
        fn = d[f"{s}_F_norm"]
        axes[0, 1].hist(fn, bins=60, alpha=0.5, color=c, label=lb, density=True)
    axes[0, 1].set_title("F_norm Distribution Histogram")
    axes[0, 1].set_xlabel("F_norm")
    axes[0, 1].legend(fontsize=8)

    # (c) F_raw boxplot
    raws = [d[f"{s}_F_raw"] for s in SEG_NAMES]
    bp = axes[1, 0].boxplot(raws, tick_labels=SEG_LABELS, patch_artist=True)
    for patch, c in zip(bp["boxes"], SEG_COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    axes[1, 0].set_title("F_raw Distribution by Segment")
    axes[1, 0].set_ylabel("F_raw (DN·pixel/s)")
    axes[1, 0].tick_params(axis="x", labelsize=8)

    # (d) Sample counts
    train = sum(1 for s in samples if s["split"] == "train")
    val = sum(1 for s in samples if s["split"] == "validate")
    axes[1, 1].bar(["Train", "Validation"], [train, val],
                   color=["#2ca02c", "#9467bd"])
    axes[1, 1].set_title("Data Pair Samples (Window N=16)")
    for i, v in enumerate([train, val]):
        axes[1, 1].text(i, v + 20, str(v), ha="center")
    axes[1, 1].set_ylabel("Samples")

    fig.suptitle("Dataset 2 Pre-training Check — Light Curves & Data Pair Statistics",
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(DATA_DIR, "dataset2_check_lightcurves.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print("saved:", out)


# =====================================================================
# 图 2: 样本图(Raw / Preprocessed / Flux Window)
# =====================================================================
def pick_samples():
    """从每个段随机抽 SAMPLES_PER_SEG 个样本"""
    with open(IDX_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    random.seed(RANDOM_SEED)
    pick = []
    for seg in SEG_NAMES:
        seg_samples = [s for s in samples if s["segment_id"] == seg]
        for s in random.sample(seg_samples, min(SAMPLES_PER_SEG, len(seg_samples))):
            pick.append(s)
    return pick


def plot_samples():
    """生成 dataset2_check_samples.png"""
    pick = pick_samples()
    n = len(pick)
    row_inch = 3.5

    # --- 列布局(英寸) ---
    margin_l = 0.15
    raw_w = 3.0          # 第一列: raw 原始图像
    gap = 0.12
    proc_w = 3.0         # 第二列: 预处理图像
    curve_w = 3.87       # 第三列: 光变曲线窗口
    margin_r = 0.15
    fig_w = margin_l + raw_w + gap + proc_w + gap + curve_w + margin_r
    fig_h = row_inch * n
    fig = plt.figure(figsize=(fig_w, fig_h))

    col0 = margin_l / fig_w
    col1 = (margin_l + raw_w + gap) / fig_w
    col2 = (margin_l + raw_w + gap + proc_w + gap) / fig_w
    col3 = (fig_w - margin_r) / fig_w
    raw_frac = raw_w / fig_w
    proc_frac = proc_w / fig_w
    curve_frac = curve_w / fig_w

    top_margin = 0.030
    bottom_margin = 0.010
    row_frac = (1 - top_margin - bottom_margin) / n
    inner_gap = 0.09

    for row, s in enumerate(pick):
        y1 = 1 - top_margin - row * row_frac
        y0 = y1 - row_frac * (1 - inner_gap)
        seg = s["segment_id"]
        stem = os.path.basename(s["image_path"])[:-4]

        # 第一列: raw 原始图像(4096x4096, DN/s 原始值, 显示用 p1~p99 增强)
        raw_path = os.path.join(RAW_ROOT, seg, stem + ".fits")
        with fits.open(raw_path) as hdul:
            ext = hdul[1] if len(hdul) > 1 else hdul[0]
            raw = ext.data.astype(np.float32)

        ax0 = fig.add_axes([col0, y0, raw_frac, row_frac * (1 - inner_gap)])
        vmin = np.nanpercentile(raw, 1)
        vmax = np.nanpercentile(raw, 99)
        ax0.imshow(raw, cmap="gray", vmin=vmin, vmax=vmax, aspect="equal")
        ax0.set_title(f"{seg} {s['target_T_REC'][:8]} Raw", fontsize=8.5, pad=2)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # 第二列: 预处理后图像(512x512, [0,1])
        proc = np.load(os.path.join(IMG_ROOT, s["image_path"]))
        ax1 = fig.add_axes([col1, y0, proc_frac, row_frac * (1 - inner_gap)])
        ax1.imshow(proc, cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax1.set_title("Preprocessed", fontsize=8.5, pad=2)
        ax1.set_xticks([])
        ax1.set_yticks([])

        # 第三列: 光变曲线窗口
        ax2 = fig.add_axes([col2, y0, curve_frac, row_frac * (1 - inner_gap)])
        win = np.array(s["flux_window"])
        ax2.plot(win, "o-", markersize=3.5, linewidth=1.2, color="#1f77b4")
        ax2.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)
        ax2.set_ylim(-3.5, 3.5)
        ax2.set_xlim(-0.5, 15.5)
        ax2.set_xticks([0, 4, 8, 12, 15])
        ax2.tick_params(labelsize=7, length=2)
        ax2.set_title("Flux window N=16", fontsize=8.5, pad=2)

    fig.text(0.5, 0.994,
             "Dataset 2 Pre-training Check — Raw / Preprocessed / Flux Window",
             ha="center", va="top", fontsize=13, fontweight="bold")

    out = os.path.join(DATA_DIR, "dataset2_check_samples.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print("saved:", out)


# =====================================================================
# 主入口
# =====================================================================
if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    plot_lightcurves()
    plot_samples()
    print("完成! 两张检查图已输出到:", DATA_DIR)
