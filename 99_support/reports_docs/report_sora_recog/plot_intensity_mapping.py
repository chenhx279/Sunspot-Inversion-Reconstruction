# -*- coding: utf-8 -*-
"""
图像强度映射可视化
==================

`rebuild_dataset_v2.py` 把 4096×4096 NoLD FITS 的**像元强度**线性映射到 480×480
uint8 灰度：

    v = clip((I - VLO) / (VHI - VLO) * 255, 0, 255)
    VLO = MEAN_P - 3·STD_P = 0.8920
    VHI = MEAN_P + 3·STD_P = 1.1173      (MEAN_P=1.004625, STD_P=0.037551)

输出 6 个子图：
  1) 映射曲线本身 + 关键物理量的落点
  2) 日面像元强度直方图（实测，对数纵轴）+ 映射窗口
  3) 映射后的灰度直方图
  4) 真实帧对照：原图 vs 映射后的模型输入
  5) 黑子局部放大：本影/半影是否被压平
  6) 不同映射方案的对比（说明为什么黑子亮度分层丢失）

用法
----
    python plot_intensity_mapping.py
    python plot_intensity_mapping.py --frame 20241029_000000
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = r"F:\project_2026"
OUT_DIR = os.path.join(PROJ, "report_sora_recog")
RAW12 = r"f:\DATA\2020.1.1(5a)@12h"
AU_M = 1.495978707e11

# 映射常数（与 rebuild_dataset_v2.py 一致）
MEAN_P = 1.004625
STD_P = 0.037551
VLO = MEAN_P - 3 * STD_P      # 0.8920
VHI = MEAN_P + 3 * STD_P      # 1.1173

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 关键物理量（HMI 6173 Å 连续谱，DN/s，1 AU 归一化）
LANDMARKS = [
    (0.30,  "本影 ~0.30",  "#8c0000"),
    (0.70,  "半影 ~0.70",  "#c05000"),
    (0.85,  "日面边缘 ~0.85", "#666666"),
    (0.9408, "p1 (2%分位)", "#2e7d32"),
    (1.000, "宁静区 ~1.00", "#1565c0"),
    (1.0629, "p99",        "#2e7d32"),
    (1.1173, "VHI",        "#999999"),
]


def load_frame(ts):
    """读一帧 4096 FITS，返回 (日面像元强度数组, 全图数组)。"""
    from astropy.io import fits
    p = os.path.join(RAW12, f"hmi.Ic_noLimbDark_720s.{ts}_TAI.3.continuum.fits")
    with fits.open(p) as h:
        hd = dict(h[1].header)
        a = h[1].data.astype(np.float32)
    ny, nx = a.shape
    xr = (np.arange(nx, dtype=np.float32) - (hd["CRPIX1"] - 1)) ** 2
    yr = (np.arange(ny, dtype=np.float32) - (hd["CRPIX2"] - 1)) ** 2
    rs = hd["RSUN_OBS"] / hd["CDELT1"]
    m = (xr[None, :] + yr[:, None]) <= np.float32(rs * rs)
    disk = a[m]
    disk = disk[np.isfinite(disk)]
    return disk, a, hd, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="20241029_000000",
                    help="用于示例的帧时间戳")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    disk, img, hd, m = load_frame(args.frame)
    print(f"帧 {args.frame}：日面像元 {disk.size:,}  "
          f"强度 {disk.min():.4f} ~ {disk.max():.4f}")

    fig = plt.figure(figsize=(18, 19))
    gs = fig.add_gridspec(3, 2, hspace=0.30, wspace=0.22,
                          left=0.07, right=0.97, top=0.945, bottom=0.045,
                          height_ratios=[1.0, 1.05, 1.0])

    fig.suptitle(
        "图像强度映射（rebuild_dataset_v2.py）\n"
        f"v = clip((I − VLO)/(VHI − VLO) × 255, 0, 255)，"
        f"VLO = {VLO:.4f}，VHI = {VHI:.4f}"
        f"（= 全局逐像元 mean_p ± 3·std_p，mean_p={MEAN_P:.6f}, std_p={STD_P:.6f}）",
        fontsize=15, y=0.982)

    # ---------------- 1) 映射曲线 ----------------
    ax = fig.add_subplot(gs[0, 0])
    I = np.linspace(0.0, 1.35, 2000)
    V = np.clip((I - VLO) / (VHI - VLO) * 255, 0, 255)
    ax.plot(I, V, lw=2.6, color="#1565c0", label="映射曲线")
    ax.axvspan(0, VLO, color="#ffcdd2", alpha=0.45, lw=0)
    ax.axvspan(VHI, 1.35, color="#c8e6c9", alpha=0.45, lw=0)
    ax.axvspan(VLO, VHI, color="#e3f2fd", alpha=0.55, lw=0)
    ax.text(VLO / 2, 128, "全部压成 v=0\n（含本影+半影）", ha="center", va="center",
            fontsize=9, color="#b71c1c", weight="bold")
    ax.text((VHI + 1.35) / 2, 60, "全部压成\nv=255", ha="center", va="center",
            fontsize=9, color="#1b5e20")
    ax.text((VLO + VHI) / 2, 232, "线性区间\n4.04% 像元", ha="center", va="center",
            fontsize=9, color="#0d47a1")
    for x, lab, c in LANDMARKS:
        if x <= 1.35:
            ax.axvline(x, color=c, ls="--", lw=1.1, alpha=0.8)
            ax.annotate(lab, xy=(x, 0), xytext=(x, -16), rotation=90,
                        fontsize=7.5, color=c, ha="center", va="top")
    ax.set_xlabel("像元强度 I（DN/s，1 AU 归一化）", fontsize=10)
    ax.set_ylabel("PNG 灰度值 v（uint8）", fontsize=10)
    ax.set_xlim(0, 1.35)
    ax.set_ylim(-40, 275)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title("① 映射函数与关键物理量的落点", fontsize=11.5)
    ax.legend(fontsize=9, loc="center right")

    # ---------------- 2) 像元强度直方图 ----------------
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, 1.35, 400)
    ax.hist(disk, bins=bins, color="#1565c0", alpha=0.75, log=True)
    ax.axvspan(0, VLO, color="#ffcdd2", alpha=0.45, lw=0)
    ax.axvspan(VHI, 1.35, color="#c8e6c9", alpha=0.45, lw=0)
    for x, lab, c in [(VLO, "VLO", "#b71c1c"), (VHI, "VHI", "#1b5e20")]:
        ax.axvline(x, color=c, ls="--", lw=1.6)
    n_lo = int((disk < VLO).sum())
    n_hi = int((disk > VHI).sum())
    ax.annotate(f"< VLO\n{n_lo:,} px\n({n_lo/disk.size*100:.2f}%)",
                xy=(VLO, 1e5), xytext=(0.55, 3e5), fontsize=8.5, color="#b71c1c",
                arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.0))
    ax.annotate(f"> VHI\n{n_hi:,} px\n({n_hi/disk.size*100:.2f}%)",
                xy=(VHI, 1e4), xytext=(1.18, 1e4), fontsize=8.5, color="#1b5e20",
                arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.0))
    ax.set_xlabel("像元强度 I（DN/s）", fontsize=10)
    ax.set_ylabel("像元数（对数）", fontsize=10)
    ax.set_xlim(0, 1.35)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(f"② 日面像元强度分布（实测，{disk.size/1e6:.1f}M px）", fontsize=11.5)

    # ---------------- 3) 灰度直方图 ----------------
    ax = fig.add_subplot(gs[1, 0])
    g = np.clip((disk - VLO) / (VHI - VLO) * 255, 0, 255)
    ax.hist(g, bins=np.arange(-0.5, 256.5, 1), color="#6a1b9a", alpha=0.8, log=True)
    ax.axvline(0, color="#b71c1c", ls="--", lw=1.4)
    ax.axvline(255, color="#1b5e20", ls="--", lw=1.4)
    p0 = (g == 0).mean() * 100
    p255 = (g == 255).mean() * 100
    ax.text(12, ax.get_ylim()[1] * 0.25, f"v=0\n{p0:.2f}%", fontsize=9,
            color="#b71c1c", weight="bold")
    ax.text(210, ax.get_ylim()[1] * 0.25, f"v=255\n{p255:.2f}%", fontsize=9,
            color="#1b5e20", weight="bold")
    n_uniq = len(np.unique(g.astype(np.uint8)))
    ax.set_xlabel("PNG 灰度值 v", fontsize=10)
    ax.set_ylabel("像元数（对数）", fontsize=10)
    ax.set_xlim(-2, 257)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(f"③ 映射后灰度分布：{n_uniq} 个灰度级（非二值化）", fontsize=11.5)

    # ---------------- 4) 真实帧对照 ----------------
    ax = fig.add_subplot(gs[1, 1])
    v_img = np.where(m, img, np.nan)
    h, w = v_img.shape
    st = 8
    small = v_img[::st, ::st]
    ax.imshow(small, cmap="gray", vmin=0.35, vmax=1.10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("④ 未截断原图（vmin=0.35, vmax=1.10 显示）", fontsize=11.5)

    # ---------------- 5) 黑子放大：映射前 vs 映射后 ----------------
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 0], wspace=0.08)

    ys, xs = np.nonzero(m & (img < 0.90) & np.isfinite(img))
    if len(ys):
        cy, cx = int(np.median(ys)), int(np.median(xs))
        half = 260
        y0, y1 = max(0, cy - half), min(h, cy + half)
        x0, x1 = max(0, cx - half), min(w, cx + half)
        crop = img[y0:y1, x0:x1]
        cm = m[y0:y1, x0:x1]

        a1 = fig.add_subplot(inner[0])
        a1.imshow(np.where(cm, crop, np.nan), cmap="gray", vmin=0.35, vmax=1.10)
        a1.contour(cm & (crop < 0.70), levels=[0.5], colors="orange", linewidths=0.7)
        a1.contour(cm & (crop < 0.30), levels=[0.5], colors="red", linewidths=0.9)
        a1.set_xticks([]); a1.set_yticks([])
        a1.set_title("原图（未截断）\n橙=半影<0.70  红=本影<0.30", fontsize=9)

        a2 = fig.add_subplot(inner[1])
        gv = np.clip((crop - VLO) / (VHI - VLO) * 255, 0, 255)
        a2.imshow(np.where(cm, gv, np.nan), cmap="gray", vmin=0, vmax=255)
        n_dark = int((cm & (crop < VLO)).sum())
        a2.set_xticks([]); a2.set_yticks([])
        a2.set_title(f"映射后（模型输入）\n本影/半影同为 v=0（{n_dark} px）", fontsize=9)
        fig.text(0.268, 0.014,
                 "⑤ 黑子局部：VLO=0.8920 把本影(0.30)与半影(0.70)压成同一灰度 0 "
                 "→ 亮度分层不可恢复",
                 ha="center", fontsize=9.5, color="#b71c1c", weight="bold")
    else:
        fig.text(0.268, 0.15, "该帧无黑子", ha="center")

    # ---------------- 6) 方案对比 ----------------
    ax = fig.add_subplot(gs[2, 1])
    ax.set_yscale("log")
    cnt, edges = np.histogram(disk, bins=bins)
    ax.bar(edges[:-1], cnt, width=np.diff(edges), align="edge",
           color="#90a4ae", alpha=0.55, label="原始强度分布")
    ax.axvspan(VLO, VHI, color="#1565c0", alpha=0.16, lw=0)
    ax.axvspan(0.30, 1.30, color="#2e7d32", alpha=0.10, lw=0)
    ax.axvline(VLO, color="#1565c0", ls="-", lw=1.6)
    ax.axvline(VHI, color="#1565c0", ls="-", lw=1.6)
    ax.axvline(0.30, color="#2e7d32", ls="--", lw=1.3)
    ax.set_xlabel("像元强度 I（DN/s）", fontsize=10)
    ax.set_ylabel("像元数（对数）", fontsize=10)
    ax.set_xlim(0, 1.35)
    ax.set_ylim(1, cnt.max() * 3)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title("⑥ 若要恢复黑子亮度分层，需把下限降到 ~0.30", fontsize=11.5)
    ax.annotate(f"当前 [{VLO:.4f}, {VHI:.4f}]\n黑子全部落在左侧",
                xy=(0.75, cnt.max() * 0.35), fontsize=8.5, color="#1565c0",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#1565c0", lw=0.8, alpha=0.9))
    ax.annotate("若用 [0.30, 1.30]\n可覆盖黑子，但米粒对比度被压缩",
                xy=(1.0, cnt.max() * 0.05), fontsize=8.5, color="#2e7d32",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#2e7d32", lw=0.8, alpha=0.9))

    out = os.path.join(args.out_dir, "intensity_mapping.png")
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    plt.close(fig)
    print(f"✓ {out}  ({os.path.getsize(out)/1e6:.1f} MB)")

    # 控制台摘要
    print(f"\n映射区间 ({VLO:.4f}, {VHI:.4f})  宽 {VHI-VLO:.4f}")
    print(f"  黑子 (<VLO)      : {(disk<VLO).mean()*100:.2f}%  → 全部 v=0")
    print(f"  饱和 (>VHI)      : {(disk>VHI).mean()*100:.2f}%  → 全部 v=255")
    print(f"  线性区间内       : {((disk>=VLO)&(disk<=VHI)).mean()*100:.2f}%")
    print(f"  灰度级数         : {n_uniq}")
    print(f"  每 0.01 DN/s 对应 {0.01/(VHI-VLO)*255:.2f} 个灰度级")


if __name__ == "__main__":
    main()
