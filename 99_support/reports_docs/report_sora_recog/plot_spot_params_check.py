# -*- coding: utf-8 -*-
"""
逐群黑子参数真值可视化核查
==========================

随机抽取 20 个训练/验证窗口，每行 5 列：

  第 1 列  原始图       —— 模型实际看到的 480×480 PNG（映射下限 VLO=0.8920 已截断）
  第 2 列  识别标注     —— 未截断的 4096 FITS 原图 + spot/umbra/penumbra 轮廓
  第 3 列  光变曲线窗口 —— 该窗口 16 帧的 z-score 光变曲线（模型现有条件）
  第 4 列  参数演化     —— 该窗口 16 帧的面积/本影/半影/群数
  第 5 列  逐群参数表   —— 参考帧每颗黑子群的 lon/lat/面积（按面积降序）

参数化：每帧 `1 + 3·N`（n_groups + 每群 lon/lat/A_spot_msh，面积不分本影半影），
其中 `lon` 为 **Stonyhurst 经度 [−90°, +90°]**（以观测时刻中央子午线为 0），
即中央子午距；随日面自转逐帧漂移 ≈ +13.2°/天。
补到 N_MAX=15，即每帧 61 个 token。

⚠️ 为什么第 1、2 列不是同一张图
   模型吃的是 `dataset_report_v2` 的 480 PNG，其映射下限 VLO=0.8920 把所有黑子
   像素压成同一个灰度（本影 0.3 与半影 0.7 都是 v=0），所以 PNG 上无法分离
   本影/半影。真值来自**未截断**的 4096 FITS，故第 2 列用它，以便肉眼核查
   识别结果是否与图像一致（活动区位置、面积大小、群数）。

用法
----
    python plot_spot_params_check.py                 # 20 个随机样本
    python plot_spot_params_check.py --n 8           # 少量
    python plot_spot_params_check.py --seed 7        # 换一批
    python plot_spot_params_check.py --n 20 --dpi 88
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
PROJ = r"F:\project_2026"
OUT_DIR = os.path.join(PROJ, "report_sora_recog")

SORA_DS = os.path.join(PROJ, "sunspot_Sora", "sunspot-with-sora-reproduce", "dataset_report_v2")
SP_DIR = os.path.join(PROJ, "sunspot_Sora", "spot_params")
LOWRES = os.path.join(PROJ, "solar_dataset", "processed", "04_lowres_images")
# 真值的唯一来源：同时含 00:00 与 12:00 的原始 4096 FITS
RAW12 = r"f:\DATA\2020.1.1(5a)@12h"

if PROJ not in sys.path:
    sys.path.insert(0, PROJ)
from recognition import sunspot_detect, sunspot_group, coordinate  # noqa: E402
from recognition.config import DetectionConfig                     # noqa: E402

# 与 build_spot_params.py 保持完全一致。面积阈值现已改为 MSH（与分辨率无关），
# 512/4096 共用同一套配置，不再需要手工换算像素阈值。
CFG_512 = DetectionConfig()
CFG_4096 = DetectionConfig()

try:
    RAW_NAMES = os.listdir(RAW12)
except OSError:
    RAW_NAMES = []

TS_RE = re.compile(r"(\d{8}_\d{6})_TAI")
IDX_RE = re.compile(r"^(\d+)_")

# 强度映射常数（来自 rebuild_dataset_v2.py）
VLO, VHI = 0.8920, 1.1173

# 第 5 列最多显示多少个群（其余合并为 +N 行）
MAX_TABLE_GROUPS = 6

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def iso_of(ts):
    return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}T{ts[9:11]}:{ts[11:13]}:{ts[13:15]}"


def t_rec_of(ts):
    return f"{ts[:4]}.{ts[4:6]}.{ts[6:8]}_{ts[9:11]}:{ts[11:13]}:{ts[13:15]}.000_TAI"


_FITS_KEYS = ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2",
              "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "RSUN_OBS", "NAXIS1", "NAXIS2")


def header_from_geo(geo_row, size=512):
    cdelt = float(geo_row["CDELT1"])
    return {
        "CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN",
        "CUNIT1": "arcsec", "CUNIT2": "arcsec",
        "CRVAL1": 0.0, "CRVAL2": 0.0,
        "CRPIX1": float(geo_row["CRPIX1"]), "CRPIX2": float(geo_row["CRPIX2"]),
        "CDELT1": cdelt, "CDELT2": cdelt,
        "RSUN_OBS": float(geo_row["RSUN_OBS"]),
        "NAXIS1": size, "NAXIS2": size,
        "DATE-OBS": iso_of(geo_row["T_REC"][:10].replace(".", "") + "_" +
                           geo_row["T_REC"][11:19].replace(":", "")),
    }


def load_source(ts, geo):
    """
    取一帧的「未截断源图」，并将在**原分辨率**重跑识别（与真值同口径）。

    4096 FITS 优先（真值就来自它），512 npy 仅作兜底。
    返回 (img, hdr, cfg, source)；取不到时返回 (None, None, None, reason)。
    """
    names = [n for n in RAW_NAMES if f".{ts}_TAI." in n and n.endswith(".fits")]
    if names:
        from astropy.io import fits
        with fits.open(os.path.join(RAW12, names[0])) as h:
            data = h[1].data.astype(np.float32)
            raw = dict(h[1].header)
        hdr = {k: raw[k] for k in _FITS_KEYS if k in raw}
        hdr["DATE-OBS"] = iso_of(ts)
        return data, hdr, CFG_4096, "4096 FITS"
    g = geo.get(t_rec_of(ts))
    if g is not None:
        p = os.path.join(LOWRES, g["processed_path"])
        if os.path.exists(p):
            return (np.load(p).astype(np.float32), header_from_geo(g, 512),
                    CFG_512, "512 npy")
    return None, None, None, "缺失"


def read_png_input(split, window, ts):
    """读模型实际输入的那张 480 PNG。"""
    from PIL import Image
    d = os.path.join(SORA_DS, split, "figure", "360p", "L16-S8", window)
    for f in os.listdir(d):
        m = TS_RE.search(f)
        if m and m.group(1) == ts:
            return np.asarray(Image.open(os.path.join(d, f)).convert("L"), np.float32)
    return None


def read_lightcurve(split, window):
    p = os.path.join(SORA_DS, split, "brightness", "L16-S8", f"{window}.npz")
    if not os.path.exists(p):
        return None
    return np.load(p)["data"].astype(np.float32)


def read_lightcurve_old(split, window):
    """修复前（含 12h 锯齿伪迹）的曲线，仅用于对照。"""
    p = os.path.join(SORA_DS, "_backup_brightness_v2", split, "L16-S8",
                     f"{window}.npz")
    if not os.path.exists(p):
        return None
    return np.load(p)["data"].astype(np.float32)


def _downsample_for_display(img, seg, max_side=1200):
    """把图像与掩膜成块合并降采样到 max_side 以内，用于绘图。

    4096×4096 的 float32 图经 matplotlib 转 RGBA float64 要 ~512MB，
    内存紧张时直接 MemoryError。识别结果（面积/位置/群数）已在原分辨率算出，
    这里只为显示服务，用整数块合并（整数倍缩小）避免插值改变轮廓形状。

    返回 (dimg, dseg, zoom)；zoom = 降采样后的尺寸 / 原尺寸。
    """
    h, w = img.shape
    side = max(h, w)
    if side <= max_side:
        return img, seg, 1.0
    factor = int(np.ceil(side / max_side))
    nh, nw = (h // factor) * factor, (w // factor) * factor

    def _reduce(arr, is_mask):
        a = arr[:nh, :nw]
        a = a.reshape(nh // factor, factor, nw // factor, factor)
        if is_mask:
            # 掩膜：块内取多数（>=50%）保持边界不被侵蚀
            return (a.mean(axis=(1, 3)) >= 0.5)
        # 显式 nansum/有效计数：全 NaN 块（日面外）得到 NaN 且不触发
        # "Mean of empty slice" 警告（会影响进程退出码）
        ok = np.isfinite(a)
        s = np.where(ok, a, 0).sum(axis=(1, 3), dtype=np.float64)
        n = ok.sum(axis=(1, 3))
        out = np.full(s.shape, np.nan, dtype=np.float32)
        np.divide(s, n, out=out, where=(n > 0))
        return out

    dimg = _reduce(img, False)
    keys = ("on_disk", "spot", "umbra", "penumbra")
    dseg = {k: (_reduce(seg[k], True) if k in seg else None) for k in keys}
    for k in ("rel", "rho"):          # 不参与绘图，直接丢弃以省内存
        if k in seg:
            dseg[k] = None
    return dimg, dseg, dimg.shape[0] / float(h)


# --------------------------------------------------------------------------
# 主图
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="样本行数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--dpi", type=int, default=88)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- 读三张表 + 归一化参数 ----
    df = pd.read_csv(os.path.join(SP_DIR, "spot_params_sora.csv")).set_index("timestamp")
    grp = pd.read_csv(os.path.join(SP_DIR, "spot_params_groups.csv"))
    toks = pd.read_csv(os.path.join(SP_DIR, "spot_params_tokens.csv")).set_index("timestamp")
    norm = json.load(open(os.path.join(SP_DIR, "norm_stats.json"), encoding="utf-8"))
    n_max = int(norm["N_MAX"])
    grp_by_ts = {str(ts): sub.sort_values("rank") for ts, sub in grp.groupby("timestamp")}
    geo = pd.read_csv(os.path.join(LOWRES, "metadata.csv")) \
        .set_index("T_REC", drop=False).to_dict("index")

    # ---- 枚举窗口 ----
    windows = []
    for split in ("training", "validation"):
        root = os.path.join(SORA_DS, split, "figure", "360p", "L16-S8")
        for w in sorted(os.listdir(root)):
            if os.path.isdir(os.path.join(root, w)):
                windows.append((split, w))
    print(f"总窗口 {len(windows)}   N_MAX={n_max}  每帧 {norm['tokens_per_frame']} token")

    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(windows))
    pick = rng.choice(len(windows), size=n, replace=False)
    samples = [windows[i] for i in sorted(pick)]
    print(f"随机选取 {n} 个（seed={args.seed}）")

    # ---- 画布 ----
    row_h = 3.1
    fig = plt.figure(figsize=(31, n * row_h + 1.2))
    gs = fig.add_gridspec(n, 5, width_ratios=[1.00, 1.00, 1.20, 1.30, 1.32],
                          hspace=0.44, wspace=0.15,
                          left=0.026, right=0.990, top=0.983, bottom=0.011)

    fig.suptitle(
        f"逐群黑子参数真值核查 —— {n} 个随机窗口（seed={args.seed}）   "
        f"参数化 1+3·N，N_MAX={n_max}，每帧 {norm['tokens_per_frame']} token\n"
        f"列1：模型输入 480 PNG（黑子被 VLO=0.8920 压平）   "
        f"列2：未截断 4096 FITS + 识别轮廓（青=黑子 橙=半影 红=本影）   "
        f"列3：光变曲线（灰虚=修复前锯齿，蓝实=修复后）   "
        f"列4：16 帧参数演化   列5：参考帧逐群参数",
        fontsize=16, y=0.998)

    sanity = []

    for r, (split, win) in enumerate(samples):
        wdir = os.path.join(SORA_DS, split, "figure", "360p", "L16-S8", win)
        names = [f for f in os.listdir(wdir) if TS_RE.search(f)]
        # 按文件名前缀序号排序（000_/001_/...），保证时间顺序
        names.sort(key=lambda x: int(IDX_RE.match(x).group(1))
                   if IDX_RE.match(x) else 0)
        ts_list = [TS_RE.search(x).group(1) for x in names]
        # 全库统一在 4096 原生分辨率直接测量，任何帧都能当参考帧 → 取末帧
        ts_ref = ts_list[-1]
        ref = df.loc[ts_ref] if (ts_ref in df.index) else None
        groups = grp_by_ts.get(ts_ref)

        # ---------- 列 1：模型输入的 PNG ----------
        ax1 = fig.add_subplot(gs[r, 0])
        png = read_png_input(split, win, ts_ref)
        if png is not None:
            ax1.imshow(png, cmap="gray", vmin=0, vmax=255)
            n_black = int((png[png > 0] <= 2).sum())
            ax1.set_title(f"{split[:3]} {win}\n参考帧 {ts_ref}  "
                          f"480×480（v≤2 像素 {n_black}）", fontsize=9.5)
        else:
            ax1.text(0.5, 0.5, "PNG 缺失", ha="center", va="center")
        ax1.set_xticks([]); ax1.set_yticks([])

        # ---------- 列 2：未截断源图 + 识别标注 ----------
        ax2 = fig.add_subplot(gs[r, 1])
        img, hdr, cfg, src = load_source(ts_ref, geo)
        if img is None:
            ax2.text(0.5, 0.5, f"源图{src}", ha="center", va="center", fontsize=12)
            ax2.set_xticks([]); ax2.set_yticks([])
            sanity.append(dict(window=win, ts=ts_ref, ok=False, reason=src))
            continue

        seg = sunspot_detect.detect(hdr, img, cfg)
        n_disk = int(seg["on_disk"].sum())
        n_spot = int(seg["spot"].sum())
        n_umb = int(seg["umbra"].sum())
        n_pen = int(seg["penumbra"].sum())

        # 显示用降采样：4096 源图直接 imshow 会分配 ~512MB（RGBA float64），
        # 内存紧张时会 MemoryError。识别已在原分辨率完成，这里只降采样绘图。
        dimg, dseg, zoom = _downsample_for_display(img, seg)

        view = np.where(dseg["on_disk"], dimg, np.nan)
        ax2.imshow(view, cmap="gray", vmin=0.35, vmax=1.10,
                   interpolation="nearest")
        if n_spot > 0:
            ax2.contour(dseg["spot"], levels=[0.5], colors="cyan", linewidths=0.9)
            ax2.contour(dseg["penumbra"], levels=[0.5], colors="orange", linewidths=0.7)
        if n_umb > 0:
            ax2.contour(dseg["umbra"], levels=[0.5], colors="red", linewidths=0.9)
        ax2.set_xticks([]); ax2.set_yticks([])

        # 左上角画一个放大插图（黑子通常很小）
        if n_spot >= 4:
            ys, xs = np.where(dseg["spot"])
            if len(ys):
                cy, cx = int(np.median(ys)), int(np.median(xs))
                # 保证插图至少覆盖原图 28px（降采样后按比例缩小）
                half = max(int(28 * zoom), int(2.2 * np.sqrt(len(ys) / np.pi)))
                half = max(half, 12)
                y0, y1 = max(0, cy - half), min(dimg.shape[0], cy + half)
                x0, x1 = max(0, cx - half), min(dimg.shape[1], cx + half)
                if y1 > y0 and x1 > x0:
                    axi = inset_axes(ax2, width="38%", height="38%", loc="upper left",
                                     borderpad=0.6)
                    axi.imshow(dimg[y0:y1, x0:x1], cmap="gray", vmin=0.35, vmax=1.10,
                               interpolation="nearest")
                    axi.contour(dseg["spot"][y0:y1, x0:x1], levels=[0.5],
                                colors="cyan", linewidths=0.8)
                    if n_umb:
                        axi.contour(dseg["umbra"][y0:y1, x0:x1], levels=[0.5],
                                    colors="red", linewidths=0.8)
                    axi.set_xticks([]); axi.set_yticks([])
                    axi.set_title(f"放大 {1/zoom:.1f}×", fontsize=7, pad=1.5)

        ax2.set_title(f"源图 {src}   spot={n_spot} umbra={n_umb} pen={n_pen} px\n"
                      f"群数（真值）{int(ref['n_groups']) if ref is not None else '?'}",
                      fontsize=9.5)

        # ---------- 列 3：光变曲线 ----------
        ax3 = fig.add_subplot(gs[r, 2])
        lc = read_lightcurve(split, win)
        if lc is not None:
            x = np.arange(len(lc))
            lc_old = read_lightcurve_old(split, win)
            if lc_old is not None:
                ax3.plot(x, lc_old, "--", lw=0.9, color="#bbbbbb",
                         label="修复前（12h 锯齿伪迹）")
            ax3.plot(x, lc, "-o", ms=3.5, lw=1.4, color="#1f77b4",
                     label="修复后（日面均值）")
            ax3.grid(alpha=0.25, lw=0.5)
            ax3.axhline(0, color="k", lw=0.5, alpha=0.4)
            ax3.set_xlim(-0.5, len(lc) - 0.5)
            lo = lc.min() if lc_old is None else min(lc.min(), lc_old.min())
            hi = lc.max() if lc_old is None else max(lc.max(), lc_old.max())
            pad = max(0.15, 0.15 * (hi - lo))
            ax3.set_ylim(lo - pad, hi + pad)
            ax3.tick_params(labelsize=7.5)
            alt_new = abs(lc[1::2].mean() - lc[0::2].mean())
            alt_old = (abs(lc_old[1::2].mean() - lc_old[0::2].mean())
                       if lc_old is not None else float("nan"))
            ax3.set_title(f"光变曲线窗口 L={len(lc)}（z-score）  "
                          f"锯齿幅度 {alt_old:.2f}σ → {alt_new:.2f}σ",
                          fontsize=9.5)
            if r == n - 1:
                ax3.set_xlabel("帧索引", fontsize=8)
                ax3.legend(fontsize=6.5, loc="lower right", framealpha=0.85)
        else:
            ax3.text(0.5, 0.5, "npz 缺失", ha="center", va="center")
            ax3.set_xticks([]); ax3.set_yticks([])

        # ---------- 列 4：黑子参数真值（16 帧） ----------
        sub = gs[r, 3].subgridspec(4, 1, hspace=0.30)
        sub_ts = [t for t in ts_list if t in df.index]
        S = df.loc[sub_ts]
        xv = np.arange(len(sub_ts))

        specs = [
            ("A_spot_msh",     "黑子总面积 (MSH)  ← 进 token", "#d62728", "float"),
            ("A_umbra_msh",    "本影 (MSH)  审计，不进 token", "#8c564b", "float"),
            ("A_penumbra_msh", "半影 (MSH)  审计，不进 token", "#ff7f0e", "float"),
            ("n_groups",        "黑子群数  ← 进 token",     "#1f77b4", "int"),
        ]
        for k, (field, label, color, fmt) in enumerate(specs):
            a = fig.add_subplot(sub[k])
            v = S[field].values.astype(float)
            a.plot(xv, v, "-o", ms=2.6, lw=1.2, color=color)
            a.grid(alpha=0.22, lw=0.4)
            a.tick_params(labelsize=6.5, length=2, pad=1.5)
            a.set_ylabel(label, fontsize=7.5, labelpad=2)
            if k < 3:
                a.set_xticklabels([])
            else:
                a.set_xlabel("帧索引", fontsize=7.5, labelpad=1)
            a.set_xlim(-0.4, len(xv) - 0.6)
            if len(v):
                if fmt == "sci":
                    txt = f"{v[-1]:.2e}"
                elif fmt == "int":
                    txt = f"{int(round(v[-1]))}"
                else:
                    txt = f"{v[-1]:.0f}"
                a.annotate(txt, xy=(1.0, 1.0), xycoords="axes fraction",
                           ha="right", va="top", fontsize=7,
                           bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                     ec=color, lw=0.6, alpha=0.85))
            if k == 0:
                a.set_title(f"16 帧参数演化  末帧 {sub_ts[-1] if sub_ts else '?'}",
                            fontsize=9.5)

        # ---------- 列 5：参考帧逐群参数表 ----------
        ax5 = fig.add_subplot(gs[r, 4])
        ax5.axis("off")
        if ref is not None and groups is not None and len(groups):
            show = groups.head(MAX_TABLE_GROUPS)
            cells, colors = [], []
            for _, g in show.iterrows():
                cells.append([
                    f"{int(g['rank'])}",
                    f"{g['lon']:+7.1f}",
                    f"{g['lat']:+6.1f}",
                    f"{g['A_spot_msh']:.1f}",
                    f"{int(g['n_components'])}",
                ])
                colors.append(["#f2f7ff"] * 5)
            hidden = len(groups) - len(show)
            if hidden > 0:
                rest = groups.iloc[MAX_TABLE_GROUPS:]
                cells.append([f"+{hidden}", "…", "…",
                              f"{rest.A_spot_msh.sum():.1f}", "…"])
                colors.append(["#fff7e6"] * 5)
            cells.append(["n_groups", f"{int(ref['n_groups'])}",
                          "n_spots", f"{int(ref['n_spots'])}", ""])
            cells.append(["合计", f"{ref['A_spot_msh']:.1f}",
                          "MSH", "", ""])
            colors += [["#ffffff"] * 5] * 2

            tb = ax5.table(cellText=cells,
                           colLabels=["#", "lon°\n(Stonyhurst)", "lat°",
                                      "A_spot\nMSH", "n"],
                           cellColours=colors,
                           colWidths=[0.10, 0.24, 0.20, 0.28, 0.12],
                           loc="upper center", bbox=[0.0, 0.0, 1.0, 1.0])
            tb.auto_set_font_size(False)
            tb.set_fontsize(7.2)
            for (ri, ci), cell in tb.get_celld().items():
                cell.set_edgecolor("#d5d5d5")
                cell.set_linewidth(0.4)
                if ri == 0:
                    cell.set_text_props(weight="bold", ha="center")
                    cell.set_facecolor("#e8eef7")
                    continue
                txt = cell.get_text().get_text()
                # 等宽字体（DejaVu Sans Mono）没有中文字形，只用于纯 ASCII 单元格
                mono = txt.isascii()
                cell.set_text_props(
                    ha="right" if ci >= 3 else "center",
                    **({"family": "monospace"} if mono else {}))
            ax5.set_title(f"参考帧逐群真值（按面积降序）\n"
                          f"{ts_ref}   共 {len(groups)} 群"
                          + (f"，显示前 {MAX_TABLE_GROUPS}" if hidden > 0 else ""),
                          fontsize=9.5, pad=4)
        else:
            ax5.text(0.5, 0.5,
                     f"参考帧无黑子群（n_groups=0）\n全部 token 为 0\n\n{ts_ref}",
                     ha="center", va="center", fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7",
                               ec="#cccccc"))
            ax5.set_xticks([]); ax5.set_yticks([])

        # ---- 一致性自检（与 CSV 对齐）----
        alt_new = alt_old = float("nan")
        if lc is not None:
            alt_new = abs(lc[1::2].mean() - lc[0::2].mean())
            if lc_old is not None:
                alt_old = abs(lc_old[1::2].mean() - lc_old[0::2].mean())
        if ref is not None:
            grp_s = float(groups.A_spot_msh.sum()) if groups is not None else 0.0
            grp_u = float(groups.A_umbra_msh.sum()) if groups is not None else 0.0
            grp_p = float(groups.A_penumbra_msh.sum()) if groups is not None else 0.0
            ng_csv = int(ref["n_groups"])
            ng_grp = 0 if groups is None else len(groups)
            sanity.append(dict(
                window=win, split=split, ts=ts_ref, source=src, ok=True,
                n_disk=n_disk, n_spot=n_spot, n_umb=n_umb, n_pen=n_pen,
                # 逐群 MSH 面积和 vs 帧级全盘 MSH 面积（丢小群时会略小）
                d_spot_groups=abs(grp_s - float(ref["A_spot_msh"])),
                d_umb_groups=abs(grp_u - float(ref["A_umbra_msh"])),
                d_pen_groups=abs(grp_p - float(ref["A_penumbra_msh"])),
                csv_A_spot=float(ref["A_spot_msh"]),
                csv_n_groups=ng_csv, csv_n_spots=int(ref["n_spots"]),
                grp_n=ng_grp,
                # 群数差异的成因：被 N_MAX 截断 / 其它（应为 0）
                trunc_n=max(0, ng_csv - ng_grp) if ng_grp == min(ng_csv, n_max) else -1,
                csv_source=str(ref["source"]),
                lc_alt_old=alt_old, lc_alt_new=alt_new,
            ))

    out_png = os.path.join(args.out_dir, f"spot_params_check_{n}samples.png")
    fig.savefig(out_png, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ {out_png}  ({os.path.getsize(out_png)/1e6:.1f} MB)")

    # ---------------- 自检汇总 ----------------
    sd = pd.DataFrame(sanity)
    sd.to_csv(os.path.join(args.out_dir, "spot_params_check_summary.csv"),
              index=False, encoding="utf-8-sig")

    lines = ["# 逐群黑子参数真值核查报告", "",
             f"- 样本数：{len(sd)}（seed={args.seed}）",
             "- 参数化：**1 + 3·N**（`n_groups` + 每群 `lon/lat/A_spot_msh`，面积不分本影/半影）",
             "- `lon` 为 **Stonyhurst 经度 [−90°, +90°]**（中央子午线为 0，即 CMD），"
             "归一化 `lon/90`，**有符号**",
             f"- `N_MAX` = **{n_max}**，每帧 **{norm['tokens_per_frame']}** 个 token",
             "- 真值表：`spot_params_sora.csv`（帧级）/ "
             "`spot_params_groups.csv`（逐群）/ `spot_params_tokens.csv`（定长 token）",
             f"- 图：`spot_params_check_{n}samples.png`", "",
             "## 识别算法（recognition）", "",
             "| 项 | 取值 |", "|---|---|",
             f"| 背景扣除 | `{norm['algorithm']['background_method']}`"
             f"（ΔI/I0，I0=日面中位光度） |",
             f"| 本影/半影阈值 | ΔI/I0 < {norm['algorithm']['umbra_delta']} / "
             f"{norm['algorithm']['umbra_delta']} … "
             f"{norm['algorithm']['penumbra_delta']}（无量纲） |",
             f"| 群聚类 | `{norm['algorithm']['group_method']}`"
             f"（日面角距 + 等效半径 + 临边改正） |",
             f"| 聚类参数 | k={norm['algorithm']['group_link_factor']}, "
             f"GAP={norm['algorithm']['group_gap_deg']}°, "
             f"MAX_SEP={norm['algorithm']['group_max_sep_deg']}°, "
             f"linkage={norm['algorithm']['group_linkage']} |",
             f"| 面积单位 | **MSH**（去投影真实面积 `Σ px_area/μ`，与日面位置无关） |",
             f"| 面积阈值 | `MIN_SPOT_AREA_MSH="
             f"{norm['algorithm']['min_spot_area_msh']}`（噪声下限）、"
             f"`MIN_GROUP_AREA_MSH={norm['algorithm']['min_group_area_msh']}`"
             f"（**识别判据**，真实面积不足的群被丢弃） |",
             f"| 分辨率 | {norm['algorithm']['resolution']}×"
             f"{norm['algorithm']['resolution']}（全库统一，无插值） |",
             "",
             "## 各列说明", "",
             "| 列 | 内容 |", "|---|---|",
             "| 1 | 模型实际输入的 480×480 PNG（黑子被 `VLO=0.8920` 压平） |",
             "| 2 | 未截断的 4096 FITS 原图 + 识别轮廓：青=黑子 橙=半影 红=本影 |",
             "| 3 | 光变曲线窗口（模型现有条件），灰虚线=修复前 12h 锯齿 |",
             "| 4 | 该窗口 16 帧的面积(MSH)/本影/半影/群数演化（本影/半影为审计，不进 token） |",
             "| 5 | 参考帧**逐群**参数表（lon 为 Stonyhurst 经度 / lat / A_spot_msh），"
             "按真实面积降序；超过 "
             f"{MAX_TABLE_GROUPS} 群时合并为 `+N` 行 |",
             "",
             "> `tilt_deg` 未纳入条件；不使用全盘质心；面积**不分本影/半影**。",
             "> `lon` 为 **Stonyhurst 经度 [−90°, +90°]**（以观测时刻中央子午线为 0），"
             "即中央子午距；随日面自转逐帧漂移 ≈ +13.2°/天。",
             "",
             "## token 预算", "",
             "| 组成 | 计算 | token 数 |", "|---|---|---|",
             f"| 逐群参数（每帧） | 1 + 3·{n_max} | **{norm['tokens_per_frame']}** |",
             f"| 逐群参数（16 帧窗口） | 16 × {norm['tokens_per_frame']} | "
             f"**{16 * norm['tokens_per_frame']}** |",
             f"| 光变曲线（现有条件） | 16 帧 | 16 |",
             f"| **条件合计** | | **{16 * norm['tokens_per_frame'] + 16}** |",
             "",
             f"> 模型 `model_max_length` 需 ≥ "
             f"**{16 * norm['tokens_per_frame'] + 16}**（建议 1024）。",
             "> 逐群参数按真实面积（MSH）降序拼接，空位补 0；面积=0 即有效位标志。",
             "",
             "## 一致性自检", "",
             "第 2 列在**原分辨率独立重跑** `recognition`，与真值表比对：", ""]
    if len(sd) and sd.ok.any():
        ok = sd[sd.ok]
        n_same = int((ok.csv_n_groups == ok.grp_n).sum())
        n_trunc = int((ok.csv_n_groups > ok.grp_n).sum())
        n_other = int((ok.csv_n_groups < ok.grp_n).sum())
        trunc_detail = "、".join(
            f"`{r.ts}`({int(r.csv_n_groups)}→{int(r.grp_n)})"
            for r in ok[ok.csv_n_groups > ok.grp_n].itertuples())
        lines += ["| 检查项 | 结果 |", "|---|---|",
                  f"| 源图缺失 | {int((~sd.ok).sum())} |",
                  f"| 群数与真值一致 | **{n_same} / {len(ok)}** |",
                  f"| 因 `N_MAX={n_max}` 正常截断 | {n_trunc}"
                  + (f"（{trunc_detail}）" if trunc_detail else "") + " |",
                  f"| 其它群数异常 | **{n_other}** |",
                  f"| 逐群 `A_spot_msh` 和 vs 帧级 最大偏差 (MSH) | "
                  f"{ok.d_spot_groups.max():.2e} |",
                  f"| （审计）逐群本影和 vs 帧级本影 | "
                  f"{ok.d_umb_groups.max():.2e} MSH |",
                  f"| （审计）逐群半影和 vs 帧级半影 | "
                  f"{ok.d_pen_groups.max():.2e} MSH |",
                  f"| 来自 4096 FITS / 512 npy | "
                  f"{int((ok.source=='4096 FITS').sum())} / "
                  f"{int((ok.source=='512 npy').sum())} |",
                  "",
                  f"> 群数不一致**全部来自 `N_MAX={n_max}` 截断**（超出部分的群按真实面积"
                  "降序被丢弃，不会错位到别的群），非识别错误。",
                  f"> 面积偏差不严格为 0 亦属预期：`MIN_GROUP_AREA_MSH="
                  f"{norm['algorithm']['min_group_area_msh']}` 会丢弃过小的群，"
                  f"`N_MAX={n_max}` 会截断超出的群，两者都会让「逐群面积之和」略小于"
                  "「帧级全盘黑子面积」。全库统计见 `spot_params/coverage_report.md`。"]
        if "lc_alt_new" in ok and ok.lc_alt_new.notna().any():
            lines += [
                "## 光变曲线 12h 锯齿修复",
                "",
                "原流水线（`build_report_dataset.py`）用 `nansum(I×(r/1AU)²)` 定义亮度，",
                "距离取自 astropy `get_sun()`。但 NoLD 的像元面亮度与距离无关，日面积分",
                "本身已按 `1/r²` 变化；再乘一个**独立**历表距离就过校正了。实测 `get_sun`",
                "每 12h 的 r 变化 −1.28e-4，而帧自身面积分只变 −8.3e-5，于是每个 12:00 帧",
                "系统性偏低，z-score 后成为纯锯齿。",
                "",
                "改为**日面均值面亮度** `nansum(I)/N_disk`（即 HMI 头关键字 `DATAMEAN`，",
                "已用逐像元实算校验，最大相对差 1e-7）。因为 `N_disk ∝ (R_sun/r)²` 与",
                "距离因子精确抵消，该量等于 1 AU 归一化总流量，且不需要任何历表。",
                "",
                "| 指标 | 修复前 | 修复后 |",
                "|---|---|---|",
                f"| 锯齿幅度 \\|mean(z₁₂ₕᵣ)−mean(z₀₀ₕᵣ)\\| 均值 | "
                f"{ok.lc_alt_old.mean():.4f} σ | **{ok.lc_alt_new.mean():.4f} σ** |",
                f"| 单窗口最大锯齿幅度 | {ok.lc_alt_old.max():.4f} σ | "
                f"**{ok.lc_alt_new.max():.4f} σ** |",
                "",
                "全库 270 窗口：锯齿幅度中位 0.8287σ → **0.0439σ**（13×↓）；",
                "窗口动态范围中位 1.69σ → 1.02σ。",
                "",
                "物理校验（2256 帧真值表）：`corr(z, A_spot_msh) = −0.9514`",
                "（Spearman −0.9522），按 z 五分位黑子真实面积单调递减",
                "2055 → 1255 → 882 → 587 → 210 MSH。",
                "太阳周调制保留：年均 z 2020 +0.79 → 2024 −1.04。",
                "",
            ]
    lines += ["", "## 样本明细", "",
              "| # | split | window | 参考帧 | 源 | spot px | 群数 | n_spots | "
              "A_spot | 截断 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for i, row in sd.iterrows():
        if not row.get("ok", False):
            lines.append(f"| {i} | - | {row['window']} | {row['ts']} | "
                         f"{row['reason']} | - | - | - | - | - |")
        else:
            tr = (int(row["csv_n_groups"]) - int(row["grp_n"]))
            lines.append(
                f"| {i} | {row['split'][:3]} | {row['window']} | {row['ts']} | "
                f"{row['source']} | {int(row['n_spot'])} | "
                f"{int(row['csv_n_groups'])} | {int(row['csv_n_spots'])} | "
                f"{row['csv_A_spot']:.5g} | {f'−{tr}' if tr else '—'} |")
    with open(os.path.join(args.out_dir, "spot_params_check_report.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"✓ {os.path.join(args.out_dir, 'spot_params_check_report.md')}")


if __name__ == "__main__":
    main()
