# -*- coding: utf-8 -*-
"""
plot_gallery.py —— 十样本三列可视化（原始图 / 预测标记图 / 光变曲线窗口）
=========================================================================
产出
----
    out/fig_gallery.png :  10 行 × 3 列
        ① 原始图          —— 该窗代表性帧的 512² HMI 连续谱（未加任何标注）
                              ⚠️ 关闭逐图"显示归一化"：不再用 vmax=中位 把日面裁成
                              纯白，而是改用与 recognition/sample_gallery.png 完全
                              一致的**固定灰阶映射**：gray vmin=0.0 / vmax=1.5
                              （DN/s 绝对刻度，不做逐图分位/中位拉伸）
        ② 预测标记图      —— 同一帧 + PINN 预测（红）与真值（绿）圈/中心 + 放大插图
                              （此处仍用"黑子增强拉伸"，与①相同的固定灰阶映射）
        ③ 光变曲线窗口    —— 56 帧观测 vs PINN 拟合（虚线标出①②所用帧）

坐标换算
--------
经纬度 → 像素使用 `recognition.coordinate.pix_to_helio` 的**解析逆映射**
`helio_to_pix`，往返误差 < 1e-12 度（见 `selfcheck` 输出）。

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" plot_gallery.py [--n 10]
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_PROJECT = os.path.dirname(_HERE)
if os.path.basename(_PROJECT) == "solar_dataset":
    _PROJECT = os.path.dirname(_PROJECT)
sys.path.insert(0, _PROJECT)

import config_lc as C
from evaluate_lc import _nan_arr, angular_distance, per_window

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

META = os.path.join(C.PROC, "04_lowres_images", "metadata.csv")
LOWRES = os.path.join(C.PROC, "04_lowres_images")
ZOOM = 88          # 放大插图边长（像素）
# 统一灰阶映射：与 recognition/plot_samples.py 产出的 sample_gallery.png 一致，
# 使用 DN/s 绝对刻度的固定范围（不做逐图分位/中位拉伸）。
IMG_VMIN = 0.0
IMG_VMAX = 1.5


# ---------------------------------------------------------------- 坐标
def helio_to_pix(lon, lat, B0, L0, P, cx, cy, px_arcsec, rsun_arcsec):
    """
    日面经纬度 (Stonyhurst, deg) → 512 图像素坐标 (0-indexed, col/row)。
    `recognition.coordinate.pix_to_helio` 的解析逆映射。
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    b0, p = np.radians(B0), np.radians(P)
    dl = np.radians(lon - L0)
    xh = np.cos(np.radians(lat)) * np.sin(dl)
    yh = np.sin(np.radians(lat))
    A = np.sqrt(np.maximum(0.0, 1.0 - xh * xh))
    ratio = np.clip(yh / np.maximum(A, 1e-12), -1.0, 1.0)
    psi = np.clip(np.arcsin(ratio) - b0, -np.pi / 2, np.pi / 2)
    yr = A * np.sin(psi)
    xi = xh * np.cos(p) - yr * np.sin(p)
    eta = xh * np.sin(p) + yr * np.cos(p)
    x = cx + xi * rsun_arcsec / px_arcsec
    y = cy - eta * rsun_arcsec / px_arcsec
    return x, y


def geom(meta_row):
    """从 metadata 行取像素几何（cx, cy, px_arcsec, rsun_arcsec, R_disk_px）。"""
    px = float(meta_row["CDELT1"])          # 角秒/像素（已含 CUNIT 换算，实测口径）
    rs = float(meta_row["RSUN_OBS"])        # 角秒
    cx = float(meta_row["CRPIX1"]) - 1.0
    cy = float(meta_row["CRPIX2"]) - 1.0
    return dict(cx=cx, cy=cy, px_arcsec=px, rsun_arcsec=rs, R_px=rs / px)


# ---------------------------------------------------------------- 数据
def load_all():
    recs = json.load(open(os.path.join(C.OUT_DIR, "pred_phi.json"), encoding="utf-8"))
    wins = {}
    with open(C.WINDOWS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                w = json.loads(line)
                wins[w["sample_id"]] = w
    meta = pd.read_csv(META)
    meta["T_REC"] = meta["T_REC"].astype(str)
    mmap = meta.set_index("T_REC").to_dict("index")
    return recs, wins, mmap


def pick_samples(recs, n=10):
    """测试块中按拟合 R² 排序后等间隔取 n 个窗（代表性覆盖）。"""
    rows = [(r, per_window(r)) for r in recs if r["split"] == C.SPLIT_VALID]
    rows = [(r, m) for r, m in rows if np.isfinite(m["r2"])]
    rows.sort(key=lambda x: x[1]["r2"])
    idx = np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)
    return [rows[i] for i in idx]


def display_frame(w, rec):
    """
    选该窗用于展示的帧：优先"真值面积最大且位于可见日面 (μ>0.3)"，
    否则退化为观测亏损最大帧。
    """
    has = np.asarray(w["dom_has"], dtype=bool)
    au = _nan_arr(w["dom_au"]); ap = _nan_arr(w["dom_ap"])
    mu = _nan_arr(w["mu_dom"])
    area = np.nan_to_num(au + ap)
    ok = has & np.isfinite(mu) & (mu > 0.3)
    if ok.any():
        score = np.where(ok, area, -1.0)
        return int(np.nanargmax(score))
    return int(np.nanargmax(np.abs(_nan_arr(rec["dF_obs"]))))


# ---------------------------------------------------------------- 绘图
def _show(ax, img, vmin, vmax, title, fs=9):
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=fs)
    ax.set_xticks([]); ax.set_yticks([])


def draw_markers(ax, g, xp, yp, rp, xt, yt, rt, lw=1.2, ms=7, labels=True):
    """在轴上画预测（红实线）与真值（绿虚线）双圈 + 中心十字。"""
    if np.isfinite(xt) and np.isfinite(yt) and rt > 0:
        ax.add_patch(Circle((xt, yt), rt, fill=False, ec="#00b050",
                            ls="--", lw=lw))
        ax.plot([xt], [yt], "+", color="#00b050", ms=ms, mew=lw + 0.3)
    if np.isfinite(xp) and np.isfinite(yp) and rp > 0:
        ax.add_patch(Circle((xp, yp), rp, fill=False, ec="red", ls="-", lw=lw))
        ax.plot([xp], [yp], "x", color="red", ms=ms, mew=lw + 0.3)


def fig_gallery(recs, wins, mmap, n=10, tag="phi"):
    sel = pick_samples(recs, n)
    fig, axes = plt.subplots(len(sel), 3, figsize=(13.5, 2.35 * len(sel)),
                             gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.55]))
    if len(sel) == 1:
        axes = axes[None, :]

    for i, (r, m) in enumerate(sel):
        w = wins[r["sample_id"]]
        jf = display_frame(w, r)
        tr = str(w["T_REC"][jf])
        mr = mmap.get(tr)

        dF = _nan_arr(r["dF_obs"]) * 1e5
        hat = _nan_arr(r["dF_hat"]) * 1e5
        t = np.arange(len(dF))

        # ---------- 图像 ----------
        if mr is None:
            for c in (0, 1):
                axes[i, c].axis("off")
                axes[i, c].text(0.5, 0.5, "无对应图像", ha="center", va="center",
                                fontsize=8)
            med = None
        else:
            p = os.path.join(LOWRES, mr["processed_path"].replace("/", os.sep))
            if not os.path.exists(p):
                for c in (0, 1):
                    axes[i, c].axis("off")
                    axes[i, c].text(0.5, 0.5, "图像文件缺失", ha="center",
                                    va="center", fontsize=8)
                med = None
            else:
                img = np.load(p).astype(np.float32)
                g = geom(mr)

                # ① 原始图：与 recognition/sample_gallery.png 相同的固定灰阶映射
                _show(axes[i, 0], img, IMG_VMIN, IMG_VMAX,
                      f"① 原始图  {tr[:10]}" +
                      ("" if i else "   (512² HMI 连续谱, gray 0.0–1.5 DN/s)"))

                # ② 预测标记：沿用①的固定灰阶映射
                _show(axes[i, 1], img, IMG_VMIN, IMG_VMAX, "② 预测标记")
                ax2 = axes[i, 1]
                # 日面轮廓
                ax2.add_patch(Circle((g["cx"], g["cy"]), g["R_px"], fill=False,
                                     ec="0.4", lw=0.5, ls=":"))
                xt, yt, rt = np.nan, np.nan, np.nan
                xp, yp, rp = np.nan, np.nan, np.nan
                at = _nan_arr(w["dom_au"]) + _nan_arr(w["dom_ap"])
                apd = _nan_arr(r["au_pred"][0]) + _nan_arr(r["ap_pred"][0])
                if bool(w["dom_has"][jf]) and np.isfinite(w["dom_lon"][jf]):
                    xt, yt = helio_to_pix(w["dom_lon"][jf], w["dom_lat"][jf],
                                          w["B0"][jf], w["L0"][jf], w["P"][jf],
                                          g["cx"], g["cy"], g["px_arcsec"], g["rsun_arcsec"])
                    rt = g["R_px"] * np.sqrt(max(at[jf], 0.0))
                xp, yp = helio_to_pix(r["lon_pred"][0][jf], r["lat_pred"][0][jf],
                                      w["B0"][jf], w["L0"][jf], w["P"][jf],
                                      g["cx"], g["cy"], g["px_arcsec"], g["rsun_arcsec"])
                rp = g["R_px"] * np.sqrt(max(apd[jf], 0.0))
                draw_markers(ax2, g, xp, yp, max(rp, 3.0), xt, yt, max(rt, 3.0))

                # 位置误差（球面角距）
                if np.isfinite(xt):
                    dpos = angular_distance(r["lon_pred"][0][jf], r["lat_pred"][0][jf],
                                            w["dom_lon"][jf], w["dom_lat"][jf])
                    ar = apd[jf] / at[jf] if at[jf] > 0 else np.nan
                    tt = (f"② 预测标记 (红=PINN, 绿=真值)   "
                          f"位置差 {dpos:.1f}°  面积比 {ar:.2f}")
                else:
                    tt = "② 预测标记 (红=PINN)"
                ax2.set_title(tt, fontsize=9)
                if i == 0:
                    ax2.plot([], [], "r-", label="PINN 预测")
                    ax2.plot([], [], "--", color="#00b050", label="真值")
                    ax2.legend(fontsize=7, loc="lower left", framealpha=0.75)

                # 放大插图（以真值位置为中心；无真值则以预测为中心）
                cen_x = xt if np.isfinite(xt) else xp
                cen_y = yt if np.isfinite(yt) else yp
                if np.isfinite(cen_x):
                    x0 = int(np.clip(cen_x - ZOOM / 2, 0, img.shape[1] - ZOOM))
                    y0 = int(np.clip(cen_y - ZOOM / 2, 0, img.shape[0] - ZOOM))
                    crop = img[y0:y0 + ZOOM, x0:x0 + ZOOM]
                    ax2.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), ZOOM, ZOOM,
                                            fill=False, ec="yellow", lw=0.9))
                    axin = ax2.inset_axes([0.60, 0.02, 0.385, 0.385])
                    axin.imshow(crop, cmap="gray", vmin=IMG_VMIN, vmax=IMG_VMAX,
                                interpolation="nearest")
                    draw_markers(axin, None,
                                 xp - x0, yp - y0, max(rp, 1.6),
                                 xt - x0, yt - y0, max(rt, 1.6),
                                 lw=1.0, ms=5)
                    axin.set_xticks([]); axin.set_yticks([])
                    axin.set_title(f"放大 {ZOOM}px", fontsize=6, pad=1.5)

        # ---------- 光变曲线 ----------
        ax3 = axes[i, 2]
        ax3.axhline(0, color="0.85", lw=0.6)
        ax3.plot(t, dF, "k.-", ms=3.2, lw=0.9, label="观测 ΔF")
        ax3.plot(t, hat, "r-", lw=1.5, label="PINN 拟合")
        ax3.axvline(jf, color="tab:blue", ls="--", lw=1.0)
        ax3.set_xlim(-1, len(dF))
        ax3.set_ylabel("ΔF (1e-5)", fontsize=8)
        ax3.tick_params(labelsize=7)
        ax3.set_title(f"③ 光变曲线窗口  {r['sample_id']}  (R²={m['r2']:.3f})",
                      fontsize=9)
        if i == 0:
            ax3.legend(fontsize=7, loc="best")
        if i == len(sel) - 1:
            ax3.set_xlabel("窗口内帧序号（天）", fontsize=8)

    fig.suptitle("光变曲线 PINN 十样本：原始图 / 预测标记 / 光变曲线窗口\n"
                 "（虚线 = 同行①②所用帧；2017–2021 太阳活动极小期）",
                 fontsize=13, y=0.9995)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    p = os.path.join(C.OUT_DIR, "fig_gallery.png")
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {p}  ({os.path.getsize(p)/1024:.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    recs, wins, mmap = load_all()
    print(f"预测记录 {len(recs)}，窗口 {len(wins)}，图像元数据 {len(mmap)}")
    print("生成十样本三列图 ...")
    fig_gallery(recs, wins, mmap, n=args.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
