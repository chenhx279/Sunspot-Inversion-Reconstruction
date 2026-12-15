# -*- coding: utf-8 -*-
"""
像素级诊断：边缘伪检出的物理机制
==================================
针对太阳活动低年（2018-2020）的帧，检查：
  1. ΔI 的径向噪声剖面   —— 噪声是否随 rho 增大而爆增
  2. 检出像素的 rho 与其 ΔI 值 —— 是否落在噪声带内
  3. 检出连通域的像素数分布 —— 是否绝大多数是 1-2 px 的量化下限
  4. 边缘局部图 + 标记
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, r"f:\project_2026\solar_dataset")
sys.path.insert(0, r"f:\project_2026\recognition")
import config_dataset as C
import importlib
spot_mod = importlib.import_module("04_spot_truth")
import coordinate
import sunspot_detect
from scipy import ndimage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    spot_mod._patch_detect()
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")

    class Cfg:
        MIN_SPOT_AREA_PX = C.MIN_SPOT_AREA_PX
        GROUP_GAP_PX = C.GROUP_GAP_PX
        MIN_GROUP_AREA_PX = C.MIN_GROUP_AREA_PX
        BACKGROUND_METHOD = C.BACKGROUND_METHOD
        UMBRA_DELTA = C.UMBRA_DELTA
        PENUMBRA_DELTA = C.PENUMBRA_DELTA
    cfg = Cfg()

    # 挑活动低年样本
    sel = valid[valid.index.str.contains("20190615|20190715|20190815")].head(3)
    if len(sel) == 0:
        sel = valid[valid.index.str.contains("2019")].head(3)
    print("=" * 84)
    print("像素级诊断：边缘伪检出机制")
    print("=" * 84)

    fig, axes = plt.subplots(len(sel), 3, figsize=(16, 5.0 * len(sel)))
    if len(sel) == 1:
        axes = axes.reshape(1, -1)

    for i, (fn, row) in enumerate(sel.iterrows()):
        stem = os.path.splitext(fn)[0]
        split = row["split"]
        d = np.load(os.path.join(C.P4, split, f"{stem}.npy")).astype(np.float32)
        hdr = spot_mod._build_geom_header(lowres[stem], row["T_REC"])
        ny, nx = d.shape

        rho = coordinate.normalized_radius(hdr, ny, nx)
        on_disk = coordinate.disk_mask(hdr, ny, nx, data=d)
        i0 = float(np.nanmedian(d[on_disk]))
        dI = d - i0

        seg = sunspot_detect.detect(hdr, d, cfg)
        lab, n = ndimage.label(seg["spot"], structure=np.ones((3, 3), bool))
        sizes = ndimage.sum(seg["spot"], lab, index=np.arange(1, n + 1)) if n else np.array([])

        print(f"\n--- {row['T_REC'][:10]}  I0={i0:.4f}  检出连通域 n={n} ---")
        if n:
            print(f"  连通域像素数: min={sizes.min():.0f} 中位={np.median(sizes):.0f} "
                  f"max={sizes.max():.0f}  |  面积<=2px 的个数={int((sizes<=2).sum())} "
                  f"({100*(sizes<=2).mean():.1f}%)")
            # 各连通域的 rho 与 ΔI
            coms = ndimage.center_of_mass(seg["spot"], lab, index=np.arange(1, n + 1))
            rhos = np.array([rho[int(round(cy)), int(round(cx))] for cy, cx in coms])
            dvals = np.array([dI[lab == k].min() for k in range(1, n + 1)])
            order = np.argsort(rhos)
            print(f"  {'#':>3} {'像素数':>7} {'rho':>7} {'minΔI':>8}")
            for k in order[-12:]:
                print(f"  {k+1:>3} {sizes[k]:>7.0f} {rhos[k]:>7.3f} {dvals[k]:>8.3f}")
            print(f"  rho>0.9 的连通域: {int((rhos>0.9).sum())}/{n}  "
                  f"（其中<=2px: {int(((rhos>0.9)&(sizes<=2)).sum())}）")
        else:
            print("  无检出")

        # 径向噪声剖面：按 rho 分环统计 ΔI 的 std（用中位绝对偏差×1.4826 稳健估计）
        print(f"  径向 ΔI 稳健噪声剖面 σ(rho) = 1.4826*MAD:")
        print(f"    {'rho区间':>12} {'中位ΔI':>10} {'σ(ΔI)':>10} {'σ/I0':>9} {'阈-0.15/σ':>10}")
        for lo in [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
            hi = lo + (0.3 if lo < 0.3 else (0.2 if lo < 0.5 else (0.2 if lo < 0.7 else (0.1 if lo < 0.8 else (0.05 if lo < 0.9 else (0.05 if lo < 0.95 else (0.03 if lo < 0.98 else 0.02)))))))
            m = on_disk & (rho >= lo) & (rho < hi)
            if m.sum() < 20:
                continue
            v = dI[m]
            sig = 1.4826 * np.median(np.abs(v - np.median(v)))
            print(f"    [{lo:.2f},{hi:.2f}) {np.median(v):>10.4f} {sig:>10.4f} "
                  f"{sig/i0:>9.4f} {0.15/sig if sig>0 else np.inf:>10.1f}")

        # --- 绘图 ---
        ax = axes[i, 0]
        ax.imshow(d, cmap="gray", vmin=0.1, vmax=1.3)
        ax.contour(seg["spot"], levels=[0.5], colors="red", linewidths=1.0)
        ax.set_title(f"{row['T_REC'][:10]}  检出域 n={n}  (红=检出)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[i, 1]
        im = ax.imshow(dI, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        ax.contour(seg["spot"], levels=[0.5], colors="k", linewidths=0.8)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("ΔI = I - I0  (红=暗)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        # 边缘放大
        ax = axes[i, 2]
        g = coordinate.disk_geometry(hdr)
        R = 1.0 / g["rho_per_px"]
        cx, cy = g["cx"], g["cy"]
        x0 = int(max(0, cx - R - 12)); x1 = int(min(nx, cx - R * 0.75))
        y0 = int(max(0, cy - 40)); y1 = int(min(ny, cy + 40))
        if x1 - x0 > 5 and y1 - y0 > 5:
            sub = d[y0:y1, x0:x1]
            ax.imshow(sub, cmap="gray", vmin=0.1, vmax=1.3,
                      extent=(x0, x1, y1, y0), interpolation="nearest")
            subm = seg["spot"][y0:y1, x0:x1]
            if subm.any():
                ax.contour(subm.astype(float), levels=[0.5], colors="red",
                           linewidths=1.4, extent=(x0, x1, y1, y0))
        ax.set_title("西边缘放大 (红=检出)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    out = os.path.join(C.OUTPUT_ROOT, "diag_edge_zoom.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\n✓ 图已存: {out}")


if __name__ == "__main__":
    main()
