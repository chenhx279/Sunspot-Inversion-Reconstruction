# -*- coding: utf-8 -*-
"""量化经度—面积的乘性简并：Jacobian 列之间的夹角。"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config_lc as C, data_lc as D
from phi_lc import PhiCalib
from identifiability import jacobian_window

pc = PhiCalib()
wins = D.load_windows(only_clean_n1=True)
cos_lonA, cos_lonlat, cos_latA = [], [], []
Jy_norm = []
for w in wins:
    J, base = jacobian_window(w, pc, use_phi=True)
    if J is None or len(J) < 3:
        continue
    n = lambda v: v / (np.linalg.norm(v) + 1e-30)
    jl, jb, ja = n(J[:,0]), n(J[:,1]), n(J[:,2])
    cos_lonA.append(abs(float(jl @ ja)))
    cos_lonlat.append(abs(float(jl @ jb)))
    cos_latA.append(abs(float(jb @ ja)))
    # 观测信号幅度 vs 噪声
    Jy_norm.append(float(np.sqrt((J[:,0]**2).mean())))

cos_lonA = np.array(cos_lonA)
print("="*72)
print("Jacobian 列间 |cos| （1.0 = 完全平行 = 完全简并）")
print("="*72)
print(f"  |cos(∂dF/∂lon , ∂dF/∂logA)| : 中位 {np.median(cos_lonA):.3f}  p90 {np.percentile(cos_lonA,90):.3f}  max {cos_lonA.max():.3f}")
print(f"  |cos(∂dF/∂lon , ∂dF/∂lat)|  : 中位 {np.median(cos_lonlat):.3f}")
print(f"  |cos(∂dF/∂lat , ∂dF/∂logA)| : 中位 {np.median(cos_latA):.3f}")

# 经度方向的信号强度 vs 噪声
s_lon = np.array(Jy_norm)
print()
print("="*72)
print("经度方向的信号强度（每窗 |∂dF/∂lon| rms）vs 噪声 σ")
print("="*72)
print(f"  |∂dF/∂lon|_rms: 中位 {np.median(s_lon):.3e}   p90 {np.percentile(s_lon,90):.3e}")
print(f"  噪声 σ_obs = {C.SIGMA_OBS:.3e}")
print(f"  → 单帧信噪比(经度通道) ≈ {np.median(s_lon)/C.SIGMA_OBS:.3f}  (每度经度位移)")
# 整窗 56 帧累积
print(f"  → 整窗 56 帧累积后 ≈ {np.median(s_lon)/C.SIGMA_OBS*np.sqrt(56):.2f}  (每度经度位移)")

# 面积方向
JyA = []
for w in wins:
    J, _ = jacobian_window(w, pc, use_phi=True)
    if J is None or len(J)<3: continue
    JyA.append(float(np.sqrt((J[:,2]**2).mean())))
print()
print(f"  |∂dF/∂logA|_rms: 中位 {np.median(JyA):.3e} → 单帧 SNR(面积通道) ≈ {np.median(JyA)/C.SIGMA_OBS:.2f}")
print(f"  → 经度通道比面积通道弱 {np.median(JyA)/np.median(s_lon):.1f} 倍")
