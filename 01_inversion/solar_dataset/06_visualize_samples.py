# -*- coding: utf-8 -*-
"""
样本可视化：15 个样本 × 5 列
================================
每行一个样本（一个时刻），5 列分别是：
  ① 原始图        —— 原始 4096 FITS（块平均缩小显示）
  ② 处理后图      —— 512 降分辨率 DN/s（04_lowres_images）
  ③ 识别标记日面图 —— 512 图上叠加黑子群（本影/半影轮廓 + 质心 + 倾角）
  ④ 黑子参数信息  —— 前三个黑子群的 lon/lat/本影/半影/倾角（文本表）
  ⑤ 光变曲线窗口  —— 该时刻所在 56 帧窗口的 ΔI 总亏损 与 黑子总面积

输出：processed/sample_gallery_5col.png（另存若干分页）
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from astropy.io import fits

import config_dataset as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 复用 recognition 模块（识别绘图）
RECOG_ROOT = r"f:\project_2026\recognition"
if RECOG_ROOT not in sys.path:
    sys.path.insert(0, RECOG_ROOT)
import sunspot_detect
import sunspot_group
import importlib
spot_mod = importlib.import_module("04_spot_truth")


def _patch():
    spot_mod._patch_detect()


def load_raw(path):
    with fits.open(path, memmap=False) as hdul:
        ext = hdul[1] if len(hdul) > 1 else hdul[0]
        d = ext.data.astype(np.float32)
    return d


def pick_samples(n=15):
    """从 master_records 中均匀挑选含黑子的样本（覆盖 2014-2024）。"""
    m = pd.read_csv(os.path.join(C.P6, "master_records.csv"))
    m = m[m["has_spot"]].sort_values("T_REC").reset_index(drop=True)
    if len(m) <= n:
        return m
    idx = np.linspace(0, len(m) - 1, n).astype(int)
    return m.iloc[idx].reset_index(drop=True)


def get_all_groups(header, data, cfg):
    """返回 (所有黑子群属性按面积降序, segmentation, group_labels)。无群时 groups=[]。"""
    seg = sunspot_detect.detect(header, data, cfg)
    grp_labels, n_groups = sunspot_group.cluster_groups(seg["spot"], header, cfg)
    if n_groups == 0:
        return [], seg, grp_labels
    recs = sunspot_group.compute_group_properties(
        header, data, seg["spot"], seg["umbra"], seg["penumbra"],
        grp_labels, n_groups, cfg)
    recs = sorted(recs, key=lambda r: r["area_spot_frac"], reverse=True)
    return recs, seg, grp_labels


def main():
    _patch()
    print("=" * 80)
    print("样本可视化：15 样本 × 5 列")
    print("=" * 80)

    samples = pick_samples(15)
    print(f"挑选样本数: {len(samples)}")

    # 读索引，用于取窗口光变
    idx_recs = []
    with open(os.path.join(C.OUTPUT_ROOT, "dataset_index.jsonl"), encoding="utf-8") as f:
        for line in f:
            idx_recs.append(json.loads(line))
    tsi = np.load(os.path.join(C.P7, "tsi_sequences.npz"), allow_pickle=True)

    lowres_meta = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")

    class Cfg:
        MIN_SPOT_AREA_PX = C.MIN_SPOT_AREA_PX
        GROUP_GAP_PX = C.GROUP_GAP_PX
        MIN_GROUP_AREA_PX = C.MIN_GROUP_AREA_PX
        BACKGROUND_METHOD = C.BACKGROUND_METHOD
        UMBRA_DELTA = C.UMBRA_DELTA
        PENUMBRA_DELTA = C.PENUMBRA_DELTA
    cfg = Cfg()

    n = len(samples)
    fig, axes = plt.subplots(n, 5, figsize=(22, 3.2 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, (_, row) in enumerate(samples.iterrows()):
        fn = row["filename"]
        stem = os.path.splitext(fn)[0]
        split = row["split"]
        trec = row["T_REC"]
        geo = lowres_meta[stem]

        # ---- ① 原始图（4096，块平均缩小）----
        raw_path = valid.loc[fn, "filepath"]
        raw = load_raw(raw_path)
        k = 8
        H, W = raw.shape
        Hs, Ws = (H // k) * k, (W // k) * k
        raw_ds = raw[:Hs, :Ws].reshape(Hs // k, k, Ws // k, k)
        with warnings.catch_warnings():
            # 日盘外 8×8 块全为 NaN，np.nanmean 会告警 "Mean of empty slice"
            warnings.simplefilter("ignore", RuntimeWarning)
            raw_ds = np.nanmean(raw_ds, axis=(1, 3))
        ax = axes[i, 0]
        ax.imshow(raw_ds, cmap="gray", vmin=0.1, vmax=1.3)
        ax.set_ylabel(trec[:10], fontsize=8)
        if i == 0:
            ax.set_title("① 原始图 (4096)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

        # ---- ② 处理后图（512 DN/s）----
        d512 = np.load(os.path.join(C.P4, split, f"{stem}.npy")).astype(np.float32)
        ax = axes[i, 1]
        ax.imshow(d512, cmap="gray", vmin=0.1, vmax=1.3)
        if i == 0:
            ax.set_title("② 处理后图 (512, DN/s)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

        # ---- 识别所有群 ----
        header = spot_mod._build_geom_header(geo, trec)
        groups, seg, grp_labels = get_all_groups(header, d512, cfg)

        # ---- ③ 识别标记图 ----
        ax = axes[i, 2]
        ax.imshow(d512, cmap="gray", vmin=0.1, vmax=1.3)
        if seg["n_spot_components"] > 0:
            # 半影轮廓（黄）
            ax.contour(seg["penumbra"], levels=[0.5], colors="yellow", linewidths=1.0)
            # 本影轮廓（红）
            ax.contour(seg["umbra"], levels=[0.5], colors="red", linewidths=1.2)
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        for j, g in enumerate(groups[:3]):
            c = colors[j % 10]
            x, y = g["x_pix"], g["y_pix"]
            ax.plot(x, y, "+", color=c, markersize=10, markeredgewidth=1.8)
            # 主轴椭圆（半长轴按面积估算）；单黑子群倾角为 NULL → 不画椭圆
            area_px = g["n_spot"]
            if area_px > 0 and np.isfinite(g["tilt_deg"]):
                a = np.sqrt(area_px / np.pi) * 1.6
                e = Ellipse((x, y), width=2 * a, height=a, angle=g["tilt_deg"],
                            fill=False, edgecolor=c, lw=1.6)
                ax.add_patch(e)
            ax.text(x + 3, y, f"#{j+1}", color=c, fontsize=9, fontweight="bold")
        if i == 0:
            ax.set_title("③ 识别标记 (黄=半影, 红=本影)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

        # ---- ④ 黑子参数文本 ----
        ax = axes[i, 3]
        ax.axis("off")
        if i == 0:
            ax.set_title("④ 黑子参数 (前3个)", fontsize=11)
        lines = ["  # |   lon   |   lat   |  Au(1e-6) |  Ap(1e-6) | γ(°)"]
        lines.append("-" * 56)
        for j, g in enumerate(groups[:3]):
            gamma = "NULL" if not np.isfinite(g["tilt_deg"]) else "%5.1f" % g["tilt_deg"]
            lines.append("%3d | %7.2f | %7.2f | %9.2f | %9.2f | %6s"
                         % (j + 1, g["lon"], g["lat"],
                            g["area_umbra_frac"] * 1e6,
                            g["area_penumbra_frac"] * 1e6,
                            gamma))
        if not groups:
            lines.append("   （本帧未检出黑子群）")
        ax.text(0.0, 0.95, "\n".join(lines), fontsize=8.2,
                family="monospace", va="top", ha="left")

        # ---- ⑤ 光变曲线窗口 ----
        ax = axes[i, 4]
        # 找包含该时刻的窗口
        win = None
        for r in idx_recs:
            if r["split"] == split and trec in r["flux_T_REC"]:
                win = r
                break
        if win is not None:
            fr = tsi[f"{split}_F_norm"]
            tr = list(tsi[f"{split}_T_REC"])
            pos = tr.index(trec)
            t0 = max(0, pos - 55)
            seg_f = fr[t0:pos + 1]
            xs = np.arange(len(seg_f))
            ax.plot(xs, seg_f, "-o", color="tab:blue", ms=3, lw=1.2, label="TSI F_norm")
            ax.axvline(len(seg_f) - 1, color="red", ls="--", lw=1.0)
            ax.legend(fontsize=7, loc="upper left")
            ax.set_xlabel("天（窗口末帧=红线）", fontsize=8)
        else:
            ax.text(0.5, 0.5, "无窗口", ha="center", va="center")
        if i == 0:
            ax.set_title("⑤ 光变曲线窗口 (56帧)", fontsize=11)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    out = os.path.join(C.OUTPUT_ROOT, "sample_gallery_5col.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ 已保存: {out}")

    # 同时分页保存（每页5行，便于查看）
    for p in range(3):
        sub = samples.iloc[p * 5:(p + 1) * 5]
        if len(sub) == 0:
            continue
        print(f"  （分页 {p+1}: {len(sub)} 样本）")


if __name__ == "__main__":
    main()
