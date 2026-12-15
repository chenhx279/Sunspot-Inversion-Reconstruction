# -*- coding: utf-8 -*-
"""identifiability.py —— 参数可辨识性量化
==============================================
把正演视为映射 F: q ∈ R^4 → dF ∈ R^T（单帧时 T=1，整窗 T=56）。
在**真值参数附近**求 Jacobian J，则：

    · Fisher 信息 ≈ JᵀJ / σ²
    · 条件数 cond(JᵀJ) 越大 → 参数越难分辨
    · 每个参数的**可辨识度** ∝ 1/√(JᵀJ)_ii（即该方向的局部标准差下限）

对整窗（T=56）与单帧（T=1）分别算，就能回答：
    "位置到底能不能从光变曲线里看出来？"

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" identifiability.py
"""
import os
import sys
import json
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
import data_lc as D
from phi_lc import PhiCalib
from geometry_lc import mu_from_angles, carrington


def dF_model(lon, lat, aspot, B0, L0, pc, use_phi=True):
    """标量正演（numpy 版，供数值微分）。"""
    mu = (np.sin(np.deg2rad(lat)) * np.sin(np.deg2rad(B0))
          + np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(B0))
          * np.cos(np.deg2rad(lon - L0)))
    if not use_phi:
        phi = np.ones_like(mu)
    else:
        phi = 1.0 - np.clip(1.0 - mu, 0, None) ** pc.shape[0]
    return pc.alpha_eff * aspot * phi


def jacobian_window(w, pc, use_phi=True):
    """
    在真值附近对 (lon, lat, log_area) 求整窗 Jacobian（T×3）。
    用 log_area 使三个参数尺度可比。
    """
    a = D.to_arrays(w)
    has = a["truth"]["has"]
    lon = a["truth"]["lon"].astype(float)
    lat = a["truth"]["lat"].astype(float)
    asp = (a["truth"]["au"] + a["truth"]["ap"]).astype(float)
    B0, L0 = a["B0"].astype(float), a["L0"].astype(float)
    m = has & np.isfinite(lon) & np.isfinite(lat) & np.isfinite(asp) & (asp > 0)
    if m.sum() < 3:
        return None, None
    lon, lat, asp, B0, L0 = lon[m], lat[m], asp[m], B0[m], L0[m]

    eps = np.array([1e-3, 1e-3, 1e-2])          # lon(°), lat(°), log_area
    base = dF_model(lon, lat, asp, B0, L0, pc, use_phi)
    J = np.zeros((len(lon), 3))
    J[:, 0] = (dF_model(lon + eps[0], lat, asp, B0, L0, pc, use_phi) - base) / eps[0]
    J[:, 1] = (dF_model(lon, lat + eps[1], asp, B0, L0, pc, use_phi) - base) / eps[1]
    J[:, 2] = (dF_model(lon, lat, asp * np.exp(eps[2]), B0, L0, pc, use_phi)
               - base) / eps[2]
    return J, base


def main():
    pc = PhiCalib()
    wins = D.load_windows(only_clean_n1=True)
    print("=" * 78)
    print("参数可辨识性（Fisher 信息 / Jacobian）")
    print("=" * 78)
    print(f"Φ: {pc.summary()}   σ_obs={C.SIGMA_OBS:.2e}")
    print(f"窗口 {len(wins)}")

    for use_phi in (True, False):
        label = "Φ(μ)" if use_phi else "Φ≡1"
        Js, oks = [], 0
        for w in wins:
            J, _ = jacobian_window(w, pc, use_phi=use_phi)
            if J is None:
                continue
            Js.append(J)
            oks += 1
        if not Js:
            print(f"\n[{label}] 无有效窗口")
            continue
        # 逐窗：Fisher = JᵀJ/σ²
        sd_lon, sd_lat, sd_loga = [], [], []
        cond, n_sing = [], 0
        for J in Js:
            F = (J.T @ J) / (C.SIGMA_OBS ** 2)
            if np.linalg.matrix_rank(F) < 3:
                n_sing += 1                      # 位置灵敏度为 0（Φ≡1 即如此）
                continue
            try:
                cov = np.linalg.inv(F)
            except np.linalg.LinAlgError:
                n_sing += 1
                continue
            d = np.sqrt(np.clip(np.diag(cov), 0, None))
            sd_lon.append(d[0]); sd_lat.append(d[1]); sd_loga.append(d[2])
            ev = np.linalg.eigvalsh(F)
            cond.append(float((ev[-1] / max(ev[0], 1e-30)) ** 0.5))
        print(f"\n[{label}]  可解窗数 {len(sd_lon)} / 奇异窗 {n_sing}")
        if not sd_lon:
            print("   ⚠️ **位置灵敏度恒为 0**（Φ 与位置无关）⇒ 位置**完全不可辨识**；")
            print("      此时 Fisher 矩阵奇异（仅面积方向有信息），故无法给出 1σ。")
            continue
        print(f"   可辨识度（参数 1σ 下界，中位）：")
        print(f"     经度      {np.median(sd_lon):10.3f} °")
        print(f"     纬度      {np.median(sd_lat):10.3f} °")
        print(f"     log(面积) {np.median(sd_loga):10.3f}  "
              f"→ 面积相对不确定度 ≈ {100*np.median(sd_loga):.1f}%")
        print(f"   Jacobian 条件数中位 = {np.median(cond):.2e}")

    # ---- 结论 ----
    print("\n" + "=" * 78)
    print("结论")
    print("=" * 78)
    print("· 若经/纬度的 1σ 下界 ≫ 10°，则**位置不可辨识**（光变曲线只约束面积）。")
    print("· 条件数极大 ⇒ 参数近简并（面积与位置相互补偿）。")


if __name__ == "__main__":
    main()
