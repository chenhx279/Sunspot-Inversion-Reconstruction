"""
解析 flux_sequences.npz 并绘制光变曲线可视化
==============================================
读取 04_processed_data/flux_sequences.npz，对每个 segment 绘图。
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os

# =====================================================================
# 配置
# =====================================================================
ROOT = r"f:\project_2026\solar_lightcurve_dataset_2\04_processed_data"
OUTPUT_DIR = ROOT  # 图片保存在同一目录

SEGMENTS = ["01_data", "02_data", "03_data", "04_data", "05_data"]
SEGMENT_LABELS = {
    "01_data": "2013 (Solar Cycle 24 Max)",
    "02_data": "2015 (Solar Cycle 24 Decline)",
    "03_data": "2019-2020 (Solar Cycle 24/25 Minimum)",
    "04_data": "2023 (Solar Cycle 25 Rise)",
    "05_data": "2026 (Solar Cycle 25 Max) — Validation",
}
SEGMENT_COLORS = {
    "01_data": "#1f77b4",
    "02_data": "#ff7f0e",
    "03_data": "#2ca02c",
    "04_data": "#d62728",
    "05_data": "#9467bd",
}


def parse_trec(trec_str):
    """
    解析 T_REC 时间字符串为 datetime 对象。
    格式: 2013.06.01_00:00:00.000_TAI
    """
    try:
        dt_str = trec_str.replace("_TAI", "").replace("_", " ")
        return datetime.strptime(dt_str, "%Y.%m.%d %H:%M:%S.%f")
    except Exception:
        try:
            dt_str = trec_str.replace("_TAI", "").replace("_", " ")
            return datetime.strptime(dt_str, "%Y.%m.%d %H:%M:%S")
        except Exception:
            return None


def plot_all_curves():
    """主绘图函数"""
    # 加载数据
    npz_path = os.path.join(ROOT, "flux_sequences.npz")
    if not os.path.exists(npz_path):
        print(f"错误: 未找到 {npz_path}")
        return

    data = np.load(npz_path, allow_pickle=True)
    print(f"已加载 flux_sequences.npz，包含 {len(data)} 个键")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- 图 1：各段 F_raw 时间序列（统一 y 轴范围，03_data 加偏移居中）----
    fig1, axes = plt.subplots(5, 1, figsize=(14, 10), sharex=False)
    fig1.suptitle("Light Curves — F_raw (DN-pixel/s) by Segment", fontsize=14, fontweight="bold")

    # 计算全局 y 轴范围
    global_min = min(np.min(data[f"{s}_F_raw"]) for s in SEGMENTS)
    global_max = max(np.max(data[f"{s}_F_raw"]) for s in SEGMENTS)

    # 03_data 的均值（用于偏移居中）
    mean_03 = np.mean(data["03_data_F_raw"])
    global_mid = (global_min + global_max) / 2
    offset_03 = global_mid - mean_03  # 向下偏移量

    for idx, seg in enumerate(SEGMENTS):
        ax = axes[idx]
        trec = data[f"{seg}_T_REC"]
        fraw_raw = data[f"{seg}_F_raw"].copy()
        label = SEGMENT_LABELS[seg]
        color = SEGMENT_COLORS[seg]

        # 03_data 加偏移使其居中
        if seg == "03_data":
            fraw = fraw_raw + offset_03
        else:
            fraw = fraw_raw

        times = np.array([parse_trec(t) for t in trec])
        valid = np.array([t is not None for t in times])

        ax.plot(times[valid], fraw[valid], color=color, linewidth=0.6, marker=".", markersize=2)
        ax.set_ylabel("F_raw")
        ax.set_title(f"{seg} — {label}  (n={len(fraw)})", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=30)
        # 统一 y 轴范围
        ax.set_ylim(global_min, global_max)
        # 各自 x 轴范围
        valid_times = times[valid]
        if len(valid_times) > 0:
            ax.set_xlim(min(valid_times), max(valid_times))
        # 标注偏移量
        if seg == "03_data":
            ax.annotate(f"offset = {offset_03:.0f}",
                        xy=(0.02, 0.05), xycoords="axes fraction",
                        fontsize=8, color="black",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    path1 = os.path.join(OUTPUT_DIR, "lightcurves_F_raw_by_segment.png")
    fig1.savefig(path1, dpi=150)
    print(f"已保存: {path1}")
    plt.close(fig1)

    # ---- 图 2：各段 F_norm 时间序列（子图）----
    fig2, axes = plt.subplots(5, 1, figsize=(14, 10), sharex=False)
    fig2.suptitle("Normalized Light Curves — F_norm (z-score) by Segment", fontsize=14, fontweight="bold")

    for idx, seg in enumerate(SEGMENTS):
        ax = axes[idx]
        trec = data[f"{seg}_T_REC"]
        fnorm = data[f"{seg}_F_norm"]
        label = SEGMENT_LABELS[seg]
        color = SEGMENT_COLORS[seg]

        times = np.array([parse_trec(t) for t in trec])
        valid = np.array([t is not None for t in times])

        ax.plot(times[valid], fnorm[valid], color=color, linewidth=0.6, marker=".", markersize=2)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_ylabel("F_norm (z-score)")
        ax.set_title(f"{seg} — {label}  (n={len(fnorm)})", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=30)
        # 横轴范围限定在该段自身时间跨度内
        valid_times = times[valid]
        if len(valid_times) > 0:
            ax.set_xlim(min(valid_times), max(valid_times))

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "lightcurves_F_norm_by_segment.png")
    fig2.savefig(path2, dpi=150)
    print(f"已保存: {path2}")
    plt.close(fig2)

    # ---- 图 3：全数据集合并 F_raw 对比----
    fig3, ax = plt.subplots(figsize=(14, 6))
    fig3.suptitle("All Light Curves — F_raw Comparison", fontsize=14, fontweight="bold")

    for idx, seg in enumerate(SEGMENTS):
        trec = data[f"{seg}_T_REC"]
        fraw = data[f"{seg}_F_raw"]
        color = SEGMENT_COLORS[seg]
        label = f"{seg} ({SEGMENT_LABELS[seg].split('(')[0].strip()})"

        times = np.array([parse_trec(t) for t in trec])
        valid = np.array([t is not None for t in times])

        ax.plot(times[valid], fraw[valid], color=color, linewidth=0.5, marker=".", markersize=2, label=label)

    ax.set_ylabel("F_raw (DN-pixel/s)")
    ax.set_xlabel("Date")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    path3 = os.path.join(OUTPUT_DIR, "lightcurves_F_raw_all.png")
    fig3.savefig(path3, dpi=150)
    print(f"已保存: {path3}")
    plt.close(fig3)

    # ---- 图 4：直方图对比各段 F_raw 分布----
    fig4, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    fig4.suptitle("Distribution of F_raw by Segment", fontsize=14, fontweight="bold")

    for idx, seg in enumerate(SEGMENTS):
        ax = axes[idx]
        fraw = data[f"{seg}_F_raw"]
        label = SEGMENT_LABELS[seg]
        color = SEGMENT_COLORS[seg]

        ax.hist(fraw, bins=30, color=color, alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.axvline(x=np.mean(fraw), color="black", linestyle="--", linewidth=1, label=f"mean={np.mean(fraw):.0f}")
        ax.set_ylabel("Count")
        ax.set_title(f"{seg} — {label}  (std={np.std(fraw, ddof=0):.0f})", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("F_raw (DN-pixel/s)")
    plt.tight_layout()
    path4 = os.path.join(OUTPUT_DIR, "lightcurves_F_raw_histogram.png")
    fig4.savefig(path4, dpi=150)
    print(f"已保存: {path4}")
    plt.close(fig4)

    # ---- 图 5：直方图对比各段 F_norm 分布----
    fig5, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    fig5.suptitle("Distribution of F_norm (z-score) by Segment", fontsize=14, fontweight="bold")

    for idx, seg in enumerate(SEGMENTS):
        ax = axes[idx]
        fnorm = data[f"{seg}_F_norm"]
        label = SEGMENT_LABELS[seg]
        color = SEGMENT_COLORS[seg]

        ax.hist(fnorm, bins=30, color=color, alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.axvline(x=0, color="black", linestyle="--", linewidth=1, label="z=0")
        ax.set_ylabel("Count")
        ax.set_title(f"{seg}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("F_norm (z-score)")
    plt.tight_layout()
    path5 = os.path.join(OUTPUT_DIR, "lightcurves_F_norm_histogram.png")
    fig5.savefig(path5, dpi=150)
    print(f"已保存: {path5}")
    plt.close(fig5)

    # ---- 图 6：各段统计量汇总对比（柱状图）----
    fig6, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig6.suptitle("Comparison of Raw Light Curve Statistics Across Segments", fontsize=13, fontweight="bold")

    segs = SEGMENTS
    means = [np.mean(data[f"{s}_F_raw"]) for s in segs]
    stds = [np.std(data[f"{s}_F_raw"], ddof=0) for s in segs]
    colors = [SEGMENT_COLORS[s] for s in segs]
    labels = [f"{s[:2]}" for s in segs]

    bars1 = ax1.bar(segs, means, color=colors, edgecolor="white")
    ax1.set_ylabel("Mean F_raw")
    ax1.set_title("Mean Total Flux")
    ax1.tick_params(axis="x", rotation=30)
    # 在柱上标注数值
    for bar, v in zip(bars1, means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f"{v:.0f}",
                ha="center", va="bottom", fontsize=7, rotation=90)

    bars2 = ax2.bar(segs, stds, color=colors, edgecolor="white")
    ax2.set_ylabel("Std F_raw")
    ax2.set_title("Standard Deviation (Variability)")
    ax2.tick_params(axis="x", rotation=30)
    for bar, v in zip(bars2, stds):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, f"{v:.0f}",
                ha="center", va="bottom", fontsize=7, rotation=90)

    plt.tight_layout()
    path6 = os.path.join(OUTPUT_DIR, "lightcurves_stats_comparison.png")
    fig6.savefig(path6, dpi=150)
    print(f"已保存: {path6}")
    plt.close(fig6)

    print()
    print("全部绘图完成！共生成 6 张图：")
    print("  1. lightcurves_F_raw_by_segment.png — 各段 F_raw 时间序列（统一 y 轴，03偏移居中）")
    print("  2. lightcurves_F_norm_by_segment.png — 各段 F_norm 时间序列")
    print("  3. lightcurves_F_raw_all.png — 全数据集 F_raw 对比")
    print("  4. lightcurves_F_raw_histogram.png — F_raw 分布直方图")
    print("  5. lightcurves_F_norm_histogram.png — F_norm 分布直方图")
    print("  6. lightcurves_stats_comparison.png — 统计量对比柱状图")


def print_stats():
    """打印数值统计到终端"""
    data = np.load(os.path.join(ROOT, "flux_sequences.npz"), allow_pickle=True)

    print("=" * 80)
    print("光变曲线统计摘要")
    print("=" * 80)
    print(f"{'Segment':<12} {'Split':<12} {'n':<6} {'F_raw_mean':<16} {'F_raw_std':<14} {'F_raw_min':<16} {'F_raw_max':<16} {'F_norm_mean':<14} {'F_norm_std':<10}")
    print("-" * 120)

    for seg in SEGMENTS:
        fr = data[f"{seg}_F_raw"]
        fn = data[f"{seg}_F_norm"]
        # 从文件名推断 split（05_data 为 validate，其余为 train）
        split = "validate" if seg == "05_data" else "train"
        print(f"{seg:<12} {split:<12} {len(fr):<6} {np.mean(fr):<16.2f} {np.std(fr, ddof=0):<14.2f} {np.min(fr):<16.2f} {np.max(fr):<16.2f} {np.mean(fn):<+14.2e} {np.std(fn, ddof=0):<10.6f}")

    print("=" * 80)


if __name__ == "__main__":
    print_stats()
    print()
    plot_all_curves()
