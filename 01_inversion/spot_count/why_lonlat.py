# -*- coding: utf-8 -*-
"""
why_lonlat.py —— 经纬度精度不足的定量诊断
========================================
不猜，用 Fisher 信息矩阵算每个参数的理论误差下界（Cramér–Rao bound），
再与实测误差对比：

  实测 ≈ Fisher 1σ  → 已到信息极限，改模型也没用
  实测 ≫ Fisher 1σ  → 优化/初值有问题，值得改

理论（把 Φ 线性化，Φ(μ) ≈ μ）：

    s = A·[sin φ sin B0 + cos φ cos B0 cos(CMD)]

    ∂s/∂CMD = −A cos φ cos B0 sin(CMD)
    ∂s/∂φ   =  A[cos φ sin B0 − sin φ cos B0 cos(CMD)]
    ∂s/∂A   =  Φ(μ)

三条直接可见的结论：
  · **经度在日面中心不可辨识**：CMD→0 时 sin(CMD)→0，∂s/∂CMD→0。
  · **纬度在临边不可辨识**：|CMD|→90° 时 cos(CMD)→0，且 ∂s/∂φ、
    ∂s/∂A 同时趋 0。
  · **纬度与面积强简并**：cos φ ≈ 1−φ²/2，φ 变化几度与 A 变化百分之几等效；
    唯一打破它的是 sin φ sin B0 项，而 B0 ≤ 7.25° ⇒ 该项系数 ≤ 0.126。

用法：
    python spot_count/why_lonlat.py
    python spot_count/why_lonlat.py --limit 60
"""
import argparse
import collections
import json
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
import phi as phi_mod      # noqa: E402
from phi_lc import PhiCalib   # noqa: E402


def pct(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def model(lon, lat, A, B0, L0, phi, use_phi):
    """单源正演（逐帧）。lon/lat 为度。"""
    b = np.radians(lat)
    d2r = math.pi / 180.0
    mu = (math.sin(b) * np.sin(B0 * d2r)
          + math.cos(b) * np.cos(B0 * d2r) * np.cos(lon * d2r - L0 * d2r))
    return A * phi(mu, use_phi=use_phi)


def fisher_sigma(lon, lat, A, B0, L0, sigma, phi, use_phi,
                 eps=(0.5, 0.5, 1e-3)):
    """
    数值 Jacobian → Fisher = JᵀJ/σ² → 协方差 = F⁻¹ → 各参数 1σ。
    返回 (sigma_lon, sigma_lat, sigma_logA, cond)。
    """
    base = model(lon, lat, A, B0, L0, phi, use_phi)
    J = np.zeros((base.size, 3))
    J[:, 0] = (model(lon + eps[0], lat, A, B0, L0, phi, use_phi) - base) / eps[0]
    J[:, 1] = (model(lon, lat + eps[1], A, B0, L0, phi, use_phi) - base) / eps[1]
    dA = A * eps[2]
    J[:, 2] = ((model(lon, lat, A + dA, B0, L0, phi, use_phi) - base) / dA
               * A)      # ∂s/∂lnA
    F = (J.T @ J) / max(sigma ** 2, 1e-30)
    try:
        C = np.linalg.inv(F)
        sv = np.linalg.svd(F, compute_uv=False)
        cond = float(sv[0] / max(sv[-1], 1e-30))
        return (float(np.sqrt(max(C[0, 0], 0))), float(np.sqrt(max(C[1, 1], 0))),
                float(np.sqrt(max(C[2, 2], 0))), cond)
    except np.linalg.LinAlgError:
        return (np.inf, np.inf, np.inf, np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default=os.path.join(_HERE, "_why_lonlat.json"))
    a = ap.parse_args()

    import splits
    splits.verify_disjoint()
    ws = splits.d1_windows(splits.TEST)
    if a.limit:
        ws = ws[:a.limit]
    recs = json.load(open(os.path.join(_ROOT, "report", "inference_results.json"),
                          encoding="utf-8"))
    by = {r["sample_id"]: r for r in recs}

    prof = config.profile("d1")
    phi = phi_mod.load(prof)
    cal = PhiCalib()
    rows = []
    print(f"对 {len(ws)} 个测试窗计算 Fisher 误差下界…", flush=True)
    for i, w in enumerate(ws):
        r = by.get(w["sample_id"])
        if not r or not r.get("sources"):
            continue
        B0 = np.asarray(w["B0"], float)
        L0 = np.asarray(w["L0"], float)
        sig = float(r.get("sigma") or 1.05e-5)
        # 取最可见的那个预测源（μ 最大的帧的 CMD/lat）
        s0 = max(r["sources"], key=lambda s: s.get("mu") or 0.0)
        # 用"该源最可见时刻"的位置做 Fisher 局部线性化
        cmd = float(s0.get("cmd", s0.get("lon", 0.0)))
        lat = float(s0.get("lat", 0.0))
        A = float(s0.get("area", 1e-5))
        # 逐帧 CMD（该源固定 Λ，CMD 随 L0 变）
        lam = float(s0.get("lon", 0.0))
        cmd_t = (lam - L0 + 180.0) % 360.0 - 180.0
        slon, slat, sla, cond = fisher_sigma(cmd_t, lat, A, B0, L0, sig,
                                             phi, prof["use_phi_default"])
        # 可辨识性指标：|CMD| 的中位（越接近 0 越难定经度）
        vis = np.abs(cmd_t) < 90
        cmd_med = float(np.median(np.abs(cmd_t[vis]))) if vis.any() else 90.0
        nvis = int(vis.sum())
        rows.append(dict(sid=w["sample_id"], lat=lat, cmd=cmd, A=A,
                         n_vis=nvis, cmd_abs_med=cmd_med,
                         f_lon=slon, f_lat=slat, f_logA=sla, cond=cond,
                         dlon=(r["match"] or {}).get("dlon"),
                         dlat=(r["match"] or {}).get("dlat")))
        if (i + 1) % 60 == 0:
            print(f"  {i+1}/{len(ws)}", flush=True)

    n = len(rows)
    print(f"\n有效 {n} 窗")
    print("=" * 94)
    print("① 实测误差 vs Fisher 理论下界（Cramér–Rao）")
    print("=" * 94)
    dl = np.array([r["dlon"] for r in rows if r["dlon"] is not None], float)
    df = np.array([r["f_lon"] for r in rows], float)
    da = np.array([r["dlat"] for r in rows if r["dlat"] is not None], float)
    df2 = np.array([r["f_lat"] for r in rows], float)
    ok = np.isfinite(df) & (df < 1e4)
    print(f"  经度：实测 Δlon 中位 {np.median(dl):7.1f}°    "
          f"Fisher 1σ 中位 {np.median(df[ok]):7.1f}°    "
          f"比值 {np.median(dl)/max(np.median(df[ok]),1e-9):.2f}")
    ok2 = np.isfinite(df2) & (df2 < 1e4)
    print(f"  纬度：实测 Δlat 中位 {np.median(da):7.1f}°    "
          f"Fisher 1σ 中位 {np.median(df2[ok2]):7.1f}°    "
          f"比值 {np.median(da)/max(np.median(df2[ok2]),1e-9):.2f}")
    print("  （比值 ≈ 1 说明已达信息极限；≫1 说明优化还有余地）")

    print()
    print("=" * 94)
    print("② 经度误差 vs 黑子离日面中心的距离（理论：CMD→0 时不可辨识）")
    print("=" * 94)
    print(f"  {'|CMD|中位':>12} {'窗数':>5} {'Δlon中位':>9} {'Fisher σ_lon':>13} {'比值':>7}")
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 91)):
        m = np.array([lo <= r["cmd_abs_med"] < hi for r in rows])
        if not m.any():
            continue
        sub = [r for r, mm in zip(rows, m) if mm and r["dlon"] is not None]
        if not sub:
            continue
        fs = np.median([r["f_lon"] for r, mm in zip(rows, m) if mm])
        d = np.median([r["dlon"] for r in sub])
        print(f"  {f'{lo}-{hi}':>12} {m.sum():>5} {d:>8.1f}° {fs:>12.1f}° "
              f"{d/max(fs,1e-9):>6.2f}")

    print()
    print("=" * 94)
    print("③ 经度误差 vs 窗内可见帧数（可见帧少 ⇒ 调制弧段短）")
    print("=" * 94)
    print(f"  {'可见帧':>10} {'窗数':>5} {'Δlon中位':>9} {'Fisher σ_lon':>13}")
    for lo, hi in ((1, 5), (6, 15), (16, 30), (31, 60)):
        m = np.array([lo <= r["n_vis"] <= hi for r in rows])
        if not m.any():
            continue
        sub = [r for r, mm in zip(rows, m) if mm and r["dlon"] is not None]
        fs = np.median([r["f_lon"] for r, mm in zip(rows, m) if mm])
        d = np.median([r["dlon"] for r in sub]) if sub else float("nan")
        print(f"  {f'{lo}-{hi}':>10} {m.sum():>5} {d:>8.1f}° {fs:>12.1f}°")

    print()
    print("=" * 94)
    print("④ 纬度：与面积的简并（cos φ ≈ 1−φ²/2 与 A 不可分）")
    print("=" * 94)
    print(f"  {'|lat|':>10} {'窗数':>5} {'Δlat中位':>9} {'Fisher σ_lat':>13} "
          f"{'cos差异/1°':>11}")
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 45)):
        m = np.array([lo <= abs(r["lat"]) < hi for r in rows])
        if not m.any():
            continue
        sub = [r for r, mm in zip(rows, m) if mm and r["dlat"] is not None]
        fs = np.median([r["f_lat"] for r, mm in zip(rows, m) if mm])
        d = np.median([r["dlat"] for r in sub]) if sub else float("nan")
        mid = (lo + hi) / 2.0
        dcos = abs(math.cos(math.radians(mid + 1)) - math.cos(math.radians(mid)))
        print(f"  {f'{lo}-{hi}':>10} {m.sum():>5} {d:>8.1f}° {fs:>12.1f}° "
              f"{dcos*100:>10.2f}%")
    print("  （cos 每 1° 变化仅 ~1%，与面积 A 的百分比变化完全等价）")

    print()
    print("=" * 94)
    print("⑤ Fisher 矩阵条件数（越大 = 参数间越简并）")
    print("=" * 94)
    conds = np.array([r["cond"] for r in rows if np.isfinite(r["cond"])], float)
    print(f"  条件数：中位 {np.median(conds):.2e}  p25 {np.percentile(conds,25):.2e}  "
          f"p75 {np.percentile(conds,75):.2e}")
    print("  经验：>1e6 说明至少一对参数方向几乎不可分辨")

    if a.json:
        json.dump(rows, open(a.json, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"\n明细 → {a.json}")


if __name__ == "__main__":
    main()
