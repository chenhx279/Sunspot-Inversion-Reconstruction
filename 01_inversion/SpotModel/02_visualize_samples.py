# -*- coding: utf-8 -*-
"""
SpotModel 可视化：五个样本 × (日面图 | 光变曲线窗口)
================================================================
布局：5 行 × 2 列
  左列：t=0 时刻的日面投影图（真实尺度），含
        - 日面圆盘 + 经纬网格（Stonyhurst 投影）
        - 黑子的本影/半影同心圆投影椭圆
        - 54 天内黑子中心的自转轨迹（可见部分）
        - 一片放大 inset（看清同心圆结构）
  右列：54 天（≈2 个自转周）光变曲线窗口，**五个样本共用纵轴**以便横向比较

前向模型（01_单黑子光变曲线物理模型_v1.md §4.3 式 M2）：
    ell(t) = beta - [ c_u*(r_u/R)^2 + c_p*(r_p/R)^2 ]
                   * max{ 0, cos(phi) * cos(dlam0 - omega_syn * t) }
面积以"占日面面积的比例"计，故 r/R = sqrt(A)。

投影（正交投影，见 §4.2）：
    x = cos(phi) * sin(dlam)          (右为日面西)
    y = sin(phi)                      (上为日面北)
    mu = cos(phi) * cos(dlam)
黑子小圆投影为椭圆：径向半轴 = r*mu，切向半轴 = r

运行： python 02_visualize_samples.py
输出： fig_samples_5x2.png
"""
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# =====================================================================
# 一、常数（与 01_单黑子光变曲线物理模型_v1.md §5 完全一致）
# =====================================================================
BETA = 7.07e-4            # 中位数基准偏差 (DN/s)
C_U = 0.465               # 本影有效对比度
C_P = 0.214               # 半影有效对比度
T_SYN = 27.2753           # 会合自转周期 (d)
OMEGA_SYN = 360.0 / T_SYN  # 13.199 °/day
WIN = 54.0                # 观测窗长 (d) ≈ 2 个自转周
UNIT = 1e-4               # 光变曲线纵轴单位 (DN/s)

# =====================================================================
# 二、前向模型
# =====================================================================
def delta_lambda(t, dlam0, omega=OMEGA_SYN):
    """相对中央子午线的经度差（随时间单调减小）。"""
    return dlam0 - omega * np.asarray(t, dtype=float)


def mu_of(t, phi_deg, dlam0):
    """投影因子 mu = cos(phi) * cos(dlam - L0)。"""
    return np.cos(np.radians(phi_deg)) * np.cos(np.radians(delta_lambda(t, dlam0)))


def light_curve(t, phi_deg, dlam0, Au0, Ap0):
    """
    光变曲线（单位 DN/s），面积参数为"正视面积占日面比例"。
        ell(t) = beta - (c_u*Au0 + c_p*Ap0) * max(0, mu)
    """
    m = np.maximum(0.0, mu_of(t, phi_deg, dlam0))
    return BETA - (C_U * Au0 + C_P * Ap0) * m


def disk_xy(dlam_deg, phi_deg):
    """日面经纬度 -> 归一化视平面坐标 (x 右为日面西, y 上为日面北)。"""
    phi = np.radians(phi_deg)
    return np.cos(phi) * np.sin(np.radians(dlam_deg)), np.sin(phi)


def spot_ellipse(phi_deg, dlam_deg, r_norm, **kw):
    """
    黑子（日面小圆，角半径 r_norm）在视平面上的投影椭圆。
      径向半轴 a_r = r*mu,  切向半轴 a_t = r
    """
    phi = np.radians(phi_deg)
    lam = np.radians(dlam_deg)
    x = np.cos(phi) * np.sin(lam)
    y = np.sin(phi)
    m = np.cos(phi) * np.cos(lam)
    rho = np.hypot(x, y)

    if rho < 1e-9:                      # 恰在日面中心 -> 正圆
        a_r, a_t, ang = r_norm * m, r_norm, 0.0
    else:
        a_r, a_t = r_norm * m, r_norm
        ang = np.degrees(np.arctan2(y / rho, x / rho))
    return Ellipse((x, y), width=2 * a_r, height=2 * a_t, angle=ang, **kw)


# =====================================================================
# 三、日面绘制
# =====================================================================
DISK_FC = "#F7F1E1"      # 日面（无临边昏暗 -> 均匀）
DISK_EC = "#B08D57"
GRID_C = "#CFC4AC"
MERID_C = "#9C8558"
TRACK_C = "#C0504D"
PEN_C = "#8A8A8A"
UMB_C = "#1C1C1C"


def draw_disk_and_grid(ax, lw_grid=0.5):
    """日面圆盘 + 经纬网格（纬线/经线，Stonyhurst 投影）。"""
    ax.add_patch(Circle((0, 0), 1.0, facecolor=DISK_FC, edgecolor=DISK_EC,
                        lw=1.3, zorder=1))

    # 纬线 phi = const
    dl = np.linspace(-90, 90, 361)
    for p in (-60, -30, 0, 30, 60):
        x, y = disk_xy(dl, np.full_like(dl, p))
        ax.plot(x, y, color=GRID_C, lw=lw_grid, zorder=2,
                ls="-" if p != 0 else "--")
    # 经线 dlam = const
    ph = np.linspace(-90, 90, 361)
    for l in (-60, -30, 30, 60):
        x, y = disk_xy(np.full_like(ph, l), ph)
        ax.plot(x, y, color=GRID_C, lw=lw_grid, zorder=2)
    # 中央子午线
    x, y = disk_xy(np.zeros_like(ph), ph)
    ax.plot(x, y, color=MERID_C, lw=0.9, ls="--", zorder=2)


def draw_track(ax, phi_deg, dlam0, n=800):
    """54 天内黑子中心的自转轨迹（仅画可见部分）。"""
    t = np.linspace(0, WIN, n)
    dl = delta_lambda(t, dlam0)
    dl_w = ((dl + 180.0) % 360.0) - 180.0     # 折到 [-180,180]
    keep = np.abs(dl_w) <= 90.0
    if not np.any(keep):
        return
    x, y = disk_xy(dl_w[keep], np.full(keep.sum(), phi_deg))
    ax.plot(x, y, color=TRACK_C, lw=1.1, ls=":", alpha=0.85, zorder=3)


def draw_spot(ax, phi_deg, dlam_deg, Au0, Ap0, clip=True, zorder=6):
    """同心圆黑子：先半影（外）后本影（内）。"""
    r_u, r_p = np.sqrt(Au0), np.sqrt(Ap0)
    for r, fc, ec, zo in [(r_p, PEN_C, "#5E5E5E", zorder),
                          (r_u, UMB_C, "#000000", zorder + 1)]:
        e = spot_ellipse(phi_deg, dlam_deg, r, facecolor=fc, edgecolor=ec,
                         lw=0.7, zorder=zo)
        if clip:
            e.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
        ax.add_patch(e)


# =====================================================================
# 四、五个样本（参数初值各不相同）
# =====================================================================
SAMPLES = [
    dict(name="S1  基准单黑子",
         lam0=-45.0, phi=+15.0, Au=1.0e-3, Ap=2.0e-3),
    dict(name="S2  高纬黑子",
         lam0=-45.0, phi=+38.0, Au=1.0e-3, Ap=2.0e-3),
    dict(name="S3  大面积黑子",
         lam0=-45.0, phi=+15.0, Au=2.5e-3, Ap=5.0e-3),
    dict(name="S4  经度相位平移",
         lam0=-80.0, phi=+15.0, Au=1.0e-3, Ap=2.0e-3),
    dict(name="S5  南半球过境",
         lam0=+0.0, phi=-20.0, Au=1.5e-3, Ap=3.0e-3),
]


# =====================================================================
# 五、主图
# =====================================================================
def main():
    t = np.linspace(0.0, WIN, 2001)

    # ---- 统一纵轴（便于横向比较）----
    ymin = min(light_curve(t, s["phi"], s["lam0"], s["Au"], s["Ap"]).min()
               for s in SAMPLES)
    y0 = (ymin * 1.18) / UNIT
    y1 = (BETA / UNIT) * 2.0

    fig, axes = plt.subplots(5, 2, figsize=(13.5, 16.5),
                             gridspec_kw=dict(width_ratios=[1.0, 1.65],
                                              hspace=0.42, wspace=0.16))

    for i, s in enumerate(SAMPLES):
        axd, axl = axes[i, 0], axes[i, 1]
        dlam0, phi, Au0, Ap0 = s["lam0"], s["phi"], s["Au"], s["Ap"]

        # ============ 左：日面图（t = 0，真实尺度）============
        draw_disk_and_grid(axd)
        draw_track(axd, phi, dlam0)
        draw_spot(axd, phi, dlam0, Au0, Ap0)

        # 标出 t=0 的黑子中心
        cx, cy = disk_xy(dlam0, phi)
        axd.plot([cx], [cy], marker="o", ms=3.2, mfc="none",
                 mec=TRACK_C, mew=1.2, zorder=9)

        axd.set_xlim(-1.18, 1.18)
        axd.set_ylim(-1.18, 1.18)
        axd.set_aspect("equal")
        axd.set_xticks([]); axd.set_yticks([])
        for sp in axd.spines.values():
            sp.set_visible(False)

        # ---- 放大 inset（放在离黑子最远的角）----
        r_p = np.sqrt(Ap0)
        half = 3.2 * r_p
        axin = axd.inset_axes([0.02 if cx > 0 else 0.70,
                               0.02 if cy > 0 else 0.70, 0.28, 0.28])
        # 视角：以黑子为中心
        axin.add_patch(Circle((0, 0), 1.0, facecolor=DISK_FC,
                              edgecolor=DISK_EC, lw=0.8, zorder=1))
        e = spot_ellipse(phi, dlam0, r_p, facecolor=PEN_C,
                         edgecolor="#5E5E5E", lw=0.6, zorder=3)
        e.set_clip_path(Circle((0, 0), 1.0, transform=axin.transData))
        axin.add_patch(e)
        e = spot_ellipse(phi, dlam0, np.sqrt(Au0), facecolor=UMB_C,
                         edgecolor="#000000", lw=0.6, zorder=4)
        e.set_clip_path(Circle((0, 0), 1.0, transform=axin.transData))
        axin.add_patch(e)
        axin.set_xlim(cx - half, cx + half)
        axin.set_ylim(cy - half, cy + half)
        axin.set_aspect("equal")
        axin.set_xticks([]); axin.set_yticks([])
        for sp in axin.spines.values():
            sp.set_color("#666666"); sp.set_linewidth(0.8)
        mag = 2.36 / (2 * half)
        axin.text(0.5, 0.04, f"×{mag:.0f}", transform=axin.transAxes,
                  ha="center", va="bottom", fontsize=7, color="#333333")

        axd.set_title(s["name"], fontsize=10.5, pad=6)
        axd.text(0.02, 0.965,
                 f"$\\lambda_0$={dlam0:+.0f}°,  $\\varphi$={phi:+.0f}°\n"
                 f"$A_u^0$={Au0 * 1e3:.1f},  $A_p^0$={Ap0 * 1e3:.1f}  "
                 r"($\times10^{-3}$)",
                 transform=axd.transAxes, fontsize=8.5, va="top",
                 color="#333333",
                 bbox=dict(fc="white", ec="#CCCCCC", alpha=0.85,
                           boxstyle="round,pad=0.3"))

        # ============ 右：光变曲线窗口（54 天）============
        ell = light_curve(t, phi, dlam0, Au0, Ap0) / UNIT
        visible = np.abs(delta_lambda(t, dlam0)) <= 90.0

        # 不可见区间（黑子在背面）底色
        axl.fill_between(t, y0, y1, where=~visible, color="0.90",
                         lw=0, zorder=0)
        # β 基准线
        axl.axhline(BETA / UNIT, color="#2E7D32", lw=1.0, ls="--",
                    zorder=2, label=r"$\beta$")
        # 曲线
        axl.plot(t, ell, color="#1F4E9C", lw=1.9, zorder=4,
                 label=r"$\ell(t)$")
        axl.fill_between(t, BETA / UNIT, ell, where=(ell < BETA / UNIT),
                         color="#1F4E9C", alpha=0.15, zorder=3)
        # t=0
        axl.axvline(0, color=TRACK_C, lw=1.0, ls=":", zorder=5)

        axl.set_xlim(0, WIN)
        axl.set_ylim(y0, y1)
        axl.set_xlabel("时间 $t$  [day]", fontsize=9.5)
        axl.set_ylabel(r"$\ell$  [$10^{-4}$ DN/s]", fontsize=9.5)
        axl.grid(alpha=0.25, lw=0.6)
        axl.tick_params(labelsize=9)
        axl.legend(fontsize=8.5, loc="lower right", framealpha=0.9)

        # 峰值深度
        depth = BETA / UNIT - float(np.min(ell))
        axl.set_title(r"峰值深度 $%.1f\times10^{-4}$ DN/s" % depth,
                      fontsize=10)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fig_samples_5x2.png")
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor="white")
    print(f"图已保存 -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
