# -*- coding: utf-8 -*-
"""
诊断：日面边缘（大 rho）误检为黑子的比例
==========================================
对 master_records 中每条检测记录，由 (lon, lat, B0, L0) 反算其
日心角距 rho = arccos(mu)，统计 rho 分布与面积分布的关系。

mu = cos(rho) = sin(B0)sin(lat) + cos(B0)cos(lat)cos(lon - L0)
（B0 = 日面中心日面纬度，L0 = 日面中心 Carrington 经度）

输出：processed/diag_edge_contamination.txt + 图
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"f:\project_2026\solar_dataset")
import config_dataset as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def rho_from_record(lon, lat, B0, L0):
    """由日面经纬度与 B0/L0 反算归一化日心距 rho (0=中心, 1=边缘)。"""
    b0 = np.deg2rad(B0)
    b = np.deg2rad(lat)
    dl = np.deg2rad(lon - L0)
    mu = np.sin(b0) * np.sin(b) + np.cos(b0) * np.cos(b) * np.cos(dl)
    mu = np.clip(mu, -1.0, 1.0)
    return np.arccos(mu) / (np.pi / 2.0)


def main():
    m = pd.read_csv(os.path.join(C.P6, "master_records.csv"))
    spot = m[m["has_spot"]].copy()
    print("=" * 82)
    print(f"总帧数 {len(m)}  检出黑子帧 {len(spot)}  检出率 {100*len(spot)/len(m):.1f}%")
    print("=" * 82)

    spot["rho"] = rho_from_record(spot["lon"].values, spot["lat"].values,
                                  spot["B0"].values, spot["L0"].values)

    # --- 1. rho 分布 ---
    print("\n[1] 检出黑子的日心距 rho 分布（rho>0.9 即距边缘 <10% 半径）")
    bins = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
    cnt, _ = np.histogram(spot["rho"], bins=bins)
    print(f"  {'rho 区间':>12} | {'帧数':>6} | {'占比':>7} | {'中位面积(Au)':>12} | {'中位面积(Ap)':>12}")
    print("  " + "-" * 68)
    for i in range(len(bins) - 1):
        sel = spot[(spot["rho"] >= bins[i]) & (spot["rho"] < bins[i + 1])]
        frac = 100 * cnt[i] / len(spot)
        au = sel["area_umbra_frac"].median() * 1e6 if len(sel) else np.nan
        ap = sel["area_penumbra_frac"].median() * 1e6 if len(sel) else np.nan
        print(f"  [{bins[i]:.2f},{bins[i+1]:.2f}) | {cnt[i]:>6d} | {frac:>6.1f}% | {au:>12.2f} | {ap:>12.2f}")

    # --- 2. 面积随 rho 的变化（面积用均匀日面度量；投影会使边缘看似更小）---
    print("\n[2] 面积 vs rho：若边缘区面积普遍极小 → 疑似噪声")
    for lo, hi in [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0)]:
        sel = spot[(spot["rho"] >= lo) & (spot["rho"] < hi)]
        if len(sel) == 0:
            continue
        a_spot = sel["area_spot_frac"] * 1e6
        a_umb = sel["area_umbra_frac"] * 1e6
        print(f"  rho in [{lo:.2f},{hi:.2f})  n={len(sel):>4d}  "
              f"A_spot 中位={a_spot.median():>8.2f} 均值={a_spot.mean():>8.2f}  "
              f"A_umbra 中位={a_umb.median():>7.2f}  "
              f"本影占黑子比中位={100*(sel['area_umbra_frac']/sel['area_spot_frac'].replace(0,np.nan)).median():>5.1f}%")

    # --- 3. 疑似误检：大 rho + 极小面积 + 极短寿命 ---
    print("\n[3] 疑似边缘噪声候选（rho>0.85 且 A_spot < 5e-6 且 A_umbra≈0）")
    susp = spot[(spot["rho"] > 0.85) &
                (spot["area_spot_frac"] < 5e-6) &
                (spot["area_umbra_frac"] < 1e-6)]
    print(f"  候选数 {len(susp)}  占检出帧 {100*len(susp)/len(spot):.1f}%")
    if len(susp):
        yr = pd.to_datetime(susp["T_REC"].str[:10]).dt.year.value_counts().sort_index()
        print("  按年分布：", dict(yr))

    # --- 4. 按年的边缘占比（验证最小值期是否更严重）---
    print("\n[4] 各年检出中 rho>0.85 的比例（太阳活动低年信噪比差 → 预期更高）")
    spot["year"] = pd.to_datetime(spot["T_REC"].str[:10]).dt.year
    g = spot.groupby("year").apply(
        lambda d: pd.Series({
            "n": len(d),
            "frac_rho>0.85": 100 * (d["rho"] > 0.85).mean(),
            "med_A_spot(1e-6)": d["area_spot_frac"].median() * 1e6,
        }), include_groups=False)
    print(g.to_string(float_format=lambda x: f"{x:.1f}"))

    txt = os.path.join(C.OUTPUT_ROOT, "diag_edge_contamination.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("rho 分区间统计\n")
        f.write(spot["rho"].describe().to_string())
    print(f"\n✓ 摘要已存: {txt}")


if __name__ == "__main__":
    main()
