"""
5 分段代表性样本可视化
==================================
从 5 个活动周分段各取一个含黑子的代表性帧，生成一张综合报表图：
  第1列：原始太阳图像（无任何标记）
  第2列：太阳图像 + 黑子群质心/倾斜角叠加
  第3列：识别参数（经纬度、本影/半影/黑子面积 MSH、群倾角）
输出：data_validation/sample_gallery.png
用法：python plot_samples.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.gridspec import GridSpec

if __package__ in (None, ""):        # 脚本 / 扁平模块运行（向后兼容）
    import config
    import load_data
    import sunspot_detect
    import sunspot_group
else:                                # 作为 recognition 包导入
    from . import config, load_data, sunspot_detect, sunspot_group

# 中文字体（与 config.py 保持一致）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False


SEG_IDS = [1, 2, 3, 4, 5]
MAX_SCAN = 30          # 每段最多扫描帧数，直到找到有黑子的帧
DESIRED_MIN_GROUPS = 1  # 至少需要的黑子群数


def find_sample_frame(seg_id, config, max_scan=MAX_SCAN, min_groups=DESIRED_MIN_GROUPS):
    """在分段内扫描，返回第一个含 >=min_groups 个黑子群的帧路径。"""
    seg_cfg = config.SEGMENTS[seg_id]
    seg_dir = os.path.join(config.FITS_ROOT, seg_cfg["dir"])
    paths = load_data.list_segment_fits(seg_dir)
    for path in paths[:max_scan]:
        try:
            loaded = load_data.load_with_mask(path)
            seg = sunspot_detect.detect(loaded["header"], loaded["data"], config)
            if seg["n_spot_components"] >= min_groups:
                return path
        except Exception:
            continue
    return None


def process_path(path, config):
    """处理一帧，返回 (records, segmentation)。"""
    loaded = load_data.load_with_mask(path)
    data = loaded["data"]
    header = loaded["header"]
    seg = sunspot_detect.detect(header, data, config)
    records, group_labels, n_groups = sunspot_group.analyze(
        header, data, seg, config)
    return records, seg, header, data, loaded["t_rec"]


def build_gallery(fig, samples):
    """
    samples: list of dict {seg_id, label, records, seg, header, data, path}
    布局：5 行 x 3 列（原始图 | 叠加图 | 参数文本）。
    """
    n = len(samples)
    gs = GridSpec(n, 3, width_ratios=[1, 1, 1.1], wspace=0.0, hspace=0.25)

    for i, sp in enumerate(samples):
        ax_orig = fig.add_subplot(gs[i, 0])
        ax_img = fig.add_subplot(gs[i, 1])
        ax_txt = fig.add_subplot(gs[i, 2])
        ax_txt.axis("off")

        header = sp["header"]
        data = sp["data"]
        records = sp["records"]

        # ---- 裁剪窗口（三列共用同一区域） ----
        cx = header["CRPIX1"] - 1.0
        cy = header["CRPIX2"] - 1.0
        rsun_s = float(header.get("RSUN_OBS", 976.0))
        px_arcsec = abs(header.get("CDELT1", 0.504))
        half = int(rsun_s / px_arcsec * 1.05)
        x0, x1 = max(0, int(cx - half)), min(data.shape[1], int(cx + half))
        y0, y1 = max(0, int(cy - half)), min(data.shape[0], int(cy + half))
        crop = np.nan_to_num(data[y0:y1, x0:x1], nan=np.nanmin(data))

        # ---- 第1列：原始图（无标记） ----
        ax_orig.imshow(crop, cmap="gray", origin="lower",
                       vmin=0.0, vmax=1.5)
        ax_orig.set_title("原始图像", fontsize=9)
        ax_orig.axis("off")

        # ---- 第2列：叠加图 ----
        ax_img.imshow(crop, cmap="gray", origin="lower",
                      vmin=0.0, vmax=1.5)
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        for rec in records:
            gid = rec["group_id"]
            c = colors[gid % 10]
            # 像素坐标转为裁剪子图坐标
            px = rec["x_pix"] - x0
            py = rec["y_pix"] - y0
            tilt = rec["tilt_deg"]
            # 主轴长轴与本影/半影大小挂钩（面积 MSH -> 相对尺度）
            # 除以 2e6 把 MSH 换算回「投影占比当量」，仅为保持原有椭圆尺寸标定
            spot_size = max(rec["area_spot_msh"], 0.0) / 2e6
            axis_l = 40 + 120 * np.sqrt(spot_size / (spot_size + 2e-4))
            axe = Ellipse((px, py), width=axis_l, height=axis_l * 0.3,
                          angle=tilt, fill=False, edgecolor=c, lw=1.5)
            ax_img.add_patch(axe)
            ax_img.plot(px, py, "+", color=c, markersize=8)
            ax_img.text(px, py, f"G{gid}\n{tilt:.0f}°", color=c,
                        fontsize=7, ha="left", va="bottom")
        ax_img.set_title("识别叠加", fontsize=9)
        ax_img.axis("off")

        # ---- 第3列：识别参数（仅显示 G1~G3） ----
        lines = []
        for rec in records:
            gid = rec["group_id"]
            if gid > 3:   # 只保留 G1~G3
                continue
            lines.append(
                f"G{gid}: lon={rec['lon']:+.2f}°  lat={rec['lat']:+.2f}°  (HGS)\n"
                f"    umbra={rec['area_umbra_msh']:.2f} MSH  "
                f"penumbra={rec['area_penumbra_msh']:.2f} MSH\n"
                f"    spot={rec['area_spot_msh']:.2f} MSH\n"
                f"    tilt={rec['tilt_deg']:.1f}°  "
                f"(N_umb={rec['n_umbra']}, N_pen={rec['n_penumbra']})"
            )
        text = f"检测到 {len(records)} 个黑子群\n\n"
        text += "\n\n".join(lines)
        ax_txt.text(0.01, 0.99, text, transform=ax_txt.transAxes,
                    fontsize=7.5, va="top", ha="left")


def main():
    samples = []
    for seg_id in SEG_IDS:
        label = config.SEGMENTS[seg_id]["label"]
        path = find_sample_frame(seg_id, config)
        if path is None:
            print(f"[skip] seg{seg_id} 未找到含黑子的帧")
            continue
        records, seg, header, data, t_rec = process_path(path, config)
        samples.append({
            "seg_id": seg_id, "label": label, "records": records,
            "seg": seg, "header": header, "data": data,
            "t_rec": t_rec, "path": path,
        })
        print(f"[ok] seg{seg_id} {label}: {path.split(os.sep)[-1]}, "
              f"{len(records)} 群")

    if not samples:
        print("没有可用的样本。")
        return

    fig = plt.figure(figsize=(14, 3.2 * len(samples)))
    build_gallery(fig, samples)
    out = os.path.join(config.OUTPUT_DIR, "sample_gallery.png")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    # 显式收紧列间距、放大行间距（不用 tight_layout，避免覆盖设置）
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.01,
                        wspace=0.0, hspace=0.25)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存图表：{out}")


if __name__ == "__main__":
    main()
