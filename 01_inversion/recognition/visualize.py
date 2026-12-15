"""
可视化模块：在太阳图像上叠加黑子群标注，并生成整帧报表图。
==================================
图像量统一用**相对光度 ΔI/I0**（I0 = 日面内中位数）显示：
宁静区 ≈ 0，黑子为负（本影最暗可到 -0.8 以下），便于跨数据集比较。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import ndimage

if __package__ in (None, ""):        # 脚本 / 扁平模块运行（向后兼容）
    from config import OUTPUT_DIR
else:                                # 作为 recognition 包导入
    from .config import OUTPUT_DIR

# 相对光度显示范围（无量纲）：下限覆盖最暗本影，上限略高于光斑/米粒
REL_VMIN = -0.60
REL_VMAX = 0.25


def _display_downsample(shape):
    """为绘图选择整数降采样步长（>1600 px 时按块抽样，兼顾清晰度与内存）。"""
    return max(1, int(np.ceil(max(shape) / 1600.0)))


def group_boundary_overlay(group_labels, step, colors):
    """把群标签图变成"彩色边界"RGBA 图层（只画轮廓，不遮挡图像细节）。"""
    from matplotlib.colors import to_rgba
    lab = group_labels[::step, ::step]
    if lab.max() == 0:
        return None
    boundary = lab != ndimage.grey_erosion(lab, footprint=np.ones((3, 3), dtype=bool))
    rgba = np.zeros(lab.shape + (4,), dtype=float)
    lut = np.array([to_rgba(c) for c in colors])
    rgba[...] = lut[lab % len(lut)]
    rgba[..., 3] = boundary.astype(float)
    return rgba


def overlay_groups(data, records, group_labels, filename, title="", output_dir=None,
                   display=None, i0=None, thresholds=None):
    """
    保存一张叠加图：相对光度图像 + 每个黑子群的彩色轮廓、质心与倾角标注。

    参数
    ----
    data      : 原始强度数组（DN/s），仅在 display 缺省时用于显示
    records   : `sunspot_group.analyze` 返回的群记录列表
    group_labels : 群标签整图（0=背景）
    display   : 相对光度 ΔI/I0 图像；给出时按 REL_VMIN~REL_VMAX 显示
    i0        : 宁静区基准光度（写入标题）
    thresholds: (本影阈值, 半影阈值)，写入标题
    """
    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    step = _display_downsample(data.shape)
    src = display if display is not None else data
    if display is not None:
        vmin, vmax = REL_VMIN, REL_VMAX
        clim_label = r"$\Delta I/I_0$"
        nan_fill = REL_VMIN          # 日面外（NaN）填成最暗端，避免与宁静区同色
    else:
        vmin, vmax = 0.0, 1.5
        clim_label = "I  (DN/s)"
        nan_fill = 0.0
    img = np.nan_to_num(src[::step, ::step], nan=nan_fill)

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")

    n_groups = int(group_labels.max())
    colors = [plt.cm.tab10(i % 10) for i in range(max(n_groups, 1))]
    rgba = group_boundary_overlay(group_labels, step, colors)
    if rgba is not None:
        ax.imshow(rgba, origin="lower")

    for rec in records:
        gid = rec["group_id"]
        c = colors[(gid - 1) % len(colors)]
        x, y = rec["x_pix"] / step, rec["y_pix"] / step
        ax.plot(x, y, "+", color=c, markersize=7, mew=1.4)
        n_comp = rec.get("n_components", 1)
        tilt = rec["tilt_deg"]
        # 单黑子群没有"群轴"，倾角为 NULL → 用 — 占位
        tilt_txt = "—" if not np.isfinite(tilt) else f"{tilt:.0f}°"
        ax.text(x, y, f"G{gid}({n_comp})\n{tilt_txt}",
                color=c, fontsize=7, ha="left", va="bottom")

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label(clim_label, fontsize=9)

    head = title or "Sunspot groups"
    sub = f"n_groups={n_groups}"
    if i0 is not None:
        sub += f"   I0={i0:.4f} DN/s"
    if thresholds is not None:
        sub += (f"   ΔI/I0 thresholds: umbra<{thresholds[0]:.2f}, "
                f"penumbra<{thresholds[1]:.2f}")
    ax.set_title(f"{head}\n{sub}", fontsize=10)
    ax.set_xlabel("x (pixel, 0-indexed)", fontsize=8)
    ax.set_ylabel("y (pixel, 0-indexed)", fontsize=8)

    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def overlay_on_disk(record, ax, color):
    """在已有轴上加一个群的质心（多黑子群另加主轴椭圆，供子图使用）。"""
    x, y = record["x_pix"], record["y_pix"]
    tilt = record["tilt_deg"]
    if np.isfinite(tilt):            # 单黑子群无群轴 → 不画椭圆
        axe = Ellipse((x, y), width=60, height=20, angle=tilt,
                      fill=False, edgecolor=color, lw=1.5)
        ax.add_patch(axe)
    ax.plot(x, y, "+", color=color, markersize=6)
