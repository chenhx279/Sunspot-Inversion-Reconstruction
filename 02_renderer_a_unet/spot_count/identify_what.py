# -*- coding: utf-8 -*-
"""
identify_what.py —— 一维光变曲线究竟能定住哪些黑子参数
=====================================================
理论（见 harmonic_n.py 文件头）：把 Φ 线性化后

    Σ_k s_k(t) = const + C·cosθ + S·sinθ
    C = Σ_k α A_k cosφ_k cosB0 cosΛ_k
    S = Σ_k α A_k cosφ_k cosB0 sinΛ_k

即**所有源塌缩为一对系数 (C,S)**，等价于「一个等效黑子」：
    A_eff      ← √(C²+S²)          （等效总亏损幅度）
    Λ_eff      ← atan2(S, C)       （等效共转经度）
    φ_eff      ← 不可辨识（只通过极弱的 sinφ·sinB0 与 cosφ 的幅度依赖）

推论：**N 与 φ 基本不可辨识，而 A_eff 与 Λ_eff 应当可以**。

本脚本验证这个推论：对每个窗**强制拟合 N=1**（即"等效黑子"），
把它的 (Λ, A) 与真值**主导群** (dom_lon 修正后, dom_au+dom_ap) 比较。
若 Δλ 小而 N 判定差，就证实了「可辨识的是等效源，不是多重性」。

另外测东西镜像简并：Λ → 2·L0 − Λ（配 φ → −φ）在 Φ≡1 极限是严格对称，
只被 sinφ·sinB0 打破。统计有多少窗的「镜像解」更接近真值。

用法：
    python spot_count/identify_what.py
"""
import argparse
import collections
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "solar_dataset", "pinn_lc"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config              # noqa: E402
import count as counter    # noqa: E402
import phi as phi_mod      # noqa: E402


def fix_lon(lon_code, L0):
    """真值经度口径修正：Λ = 2·L0 − lon_code（见 report/geomfix.py）。"""
    return (2.0 * np.asarray(L0, float) - np.asarray(lon_code, float)) % 360.0


def circ_med(deg):
    a = np.radians(np.asarray(deg, float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.degrees(np.arctan2(np.median(np.sin(a)),
                                       np.median(np.cos(a))))) % 360.0


def ang_sep(lon1, lat1, lon2, lat2):
    a1, a2, b1, b2 = map(np.radians, (lat1, lat2, lon1, lon2))
    c = (np.sin(a1) * np.sin(a2)
         + np.cos(a1) * np.cos(a2) * np.cos(b1 - b2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pct(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validate", choices=["train", "validate"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import splits
    splits.verify_disjoint()
    ws = splits.d1_windows(a.split)
    if a.limit:
        ws = ws[:a.limit]
    prof = config.profile("d1")
    phi = phi_mod.load(prof)

    rows = []
    print(f"对 {len(ws)} 个窗强制拟合 N=1（等效黑子），与真值主导群比较…",
          flush=True)
    for i, w in enumerate(ws):
        y = np.asarray(w["dF_rel"], float)
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        has = np.asarray(w["n_groups"], float) > 0
        if not has.any():
            continue
        # 真值主导群
        lf = fix_lon(np.asarray(w["dom_lon"], float)[has], L0[has])
        t_lon = circ_med(lf)
        t_lat = float(np.nanmedian(np.asarray(w["dom_lat"], float)[has]))
        area = (np.asarray(w["dom_au"], float)
                + np.asarray(w["dom_ap"], float))[has]
        t_area = float(np.nanmedian(area))
        t_area_max = float(np.nanmax(area))

        # 强制 N=1
        r = counter.estimate(
            y, B0, L0, phi, n_max=1, use_phi=prof["use_phi_default"],
            base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
            area_bounds=prof["area_bounds"], sigma_floor=prof["sigma_floor"],
            base_bound=prof["base_bound"])
        src = r["sources"][0] if r["sources"] else None
        if src is None:
            continue
        p_lon, p_lat, p_area = src["lon"], src["lat"], src["area"]
        # R²：由 chi2 换算（count.estimate 不直接给 r2）
        T = y.size
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        c1 = float(r["chi2"].get(1, np.nan))
        r2 = 1.0 - (c1 * float(r["sigma_hat"]) ** 2) / max(ss_tot, 1e-30)
        # 镜像解：Λ → 2L0 − Λ, φ → −φ
        L0m = float(np.mean(L0))
        m_lon = (2.0 * L0m - p_lon) % 360.0
        m_lat = -p_lat

        rows.append(dict(
            sid=w["sample_id"], n_true=int(w["n_groups_max"]),
            dlon=float(abs((t_lon - p_lon + 180) % 360 - 180)),
            dlon_mir=float(abs((t_lon - m_lon + 180) % 360 - 180)),
            dang=ang_sep(t_lon, t_lat, p_lon, p_lat),
            dang_mir=ang_sep(t_lon, t_lat, m_lon, m_lat),
            dlat=float(abs(t_lat - p_lat)),
            area_ratio=p_area / max(t_area, 1e-30),
            area_ratio_max=p_area / max(t_area_max, 1e-30),
            r2=float(r2),
            nframes=int(has.sum())))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ws)}", flush=True)

    n = len(rows)
    print(f"\n有效窗 {n}")
    print("=" * 92)
    print("① 等效黑子（强制 N=1）的经度精度 —— 这是理论上可辨识的量")
    print("=" * 92)
    dl = [r["dlon"] for r in rows]
    print(f"  Δλ 中位 {pct(dl,50):.1f}°   p25 {pct(dl,25):.1f}°   "
          f"p75 {pct(dl,75):.1f}°   p90 {pct(dl,90):.1f}°")
    print(f"  Δλ < 30° 的窗占比 : {100*np.mean(np.array(dl)<30):.1f}%")
    print(f"  Δλ < 60° 的窗占比 : {100*np.mean(np.array(dl)<60):.1f}%")
    print(f"  球面角距 中位 {pct([r['dang'] for r in rows],50):.1f}°")

    print()
    print("=" * 92)
    print("② 东西镜像简并（Λ → 2L0−Λ, φ → −φ）")
    print("=" * 92)
    dm = [r["dlon_mir"] for r in rows]
    better = np.array([r["dlon_mir"] < r["dlon"] - 5.0 for r in rows])
    print(f"  直接解的   Δλ 中位 = {pct(dl,50):.1f}°")
    print(f"  镜像解的   Δλ 中位 = {pct(dm,50):.1f}°")
    print(f"  镜像解明显更好（>5°）的窗占比 = {100*better.mean():.1f}%")
    print("  ⟹ 若比例可观，说明经度存在**固有镜像模糊**，只被 sinφ·sinB0（B0≤7.25°）打破，")
    print("     评估时应取 min(直接, 镜像)，或明确声明该模糊。")

    print()
    print("=" * 92)
    print("③ 等效面积（A_eff）与真值主导群面积之比")
    print("=" * 92)
    ar = np.array([r["area_ratio"] for r in rows])
    print(f"  A_hat / A_dom     中位 {np.median(ar):.2f}   "
          f"p25 {np.percentile(ar,25):.2f}  p75 {np.percentile(ar,75):.2f}")
    print(f"  比值在 [0.5, 2] 内的窗占比 : {100*np.mean((ar>0.5)&(ar<2)):.1f}%")
    print("  （A_eff 是所有源之和的等效值，故 N 越大越应偏大于单一主导群 → 系统性偏高属预期）")

    print()
    print("=" * 92)
    print("④ 按真值 N 分组看等效源的经度精度")
    print("=" * 92)
    print(f"  {'真值N':>6} {'窗数':>5} {'Δλ中位':>9} {'Δλ<30%':>9} {'A比中位':>9} {'R²中位':>9}")
    for k in sorted(set(r["n_true"] for r in rows)):
        sub = [r for r in rows if r["n_true"] == k]
        d = np.array([r["dlon"] for r in sub])
        print(f"  {k:>6} {len(sub):>5} {pct(d,50):>9.1f} "
              f"{100*np.mean(d<30):>8.1f}% "
              f"{np.median([r['area_ratio'] for r in sub]):>9.2f} "
              f"{np.median([r['r2'] for r in sub]):>9.3f}")

    print()
    print("=" * 92)
    print("⑤ 与「多源自由拟合」对比：自由度用在 N 上是否值得")
    print("=" * 92)
    print("  N=1 单一 R² 中位 = %.3f" % np.median([r["r2"] for r in rows]))
    print("  （多源拟合可到 0.769，但 N 判定仅 ~51-64%，")
    print("    说明多出的自由度主要在拟合噪声/背景，而非真实的多重性）")


if __name__ == "__main__":
    main()
