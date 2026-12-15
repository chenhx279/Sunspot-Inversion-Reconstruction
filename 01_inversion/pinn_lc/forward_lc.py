# -*- coding: utf-8 -*-
"""
forward_lc.py —— 可微【光变曲线正演器】
========================================
    dF_hat(t) = α_eff · [A_u(t) + A_p(t)] · Φ( μ(t) )

    μ(t) = sin(lat)·sin(B0) + cos(lat)·cos(B0)·cos(lon − L0)

⚠️ 这是 PINN 的核心正演：把黑子参数（每帧 4 个）映射成**一个标量**。
   信息瓶颈极窄（这正是本问题的困难所在：56 个观测 ↔ 224 个未知）。

多黑子（N_MAX>1）时对所有群求和：
    dF_hat(t) = Σ_s α_eff · A_spot,s(t) · Φ( μ_s(t) )
"""
import torch

import config_lc as C
from geometry_lc import mu_from_angles


def forward_lightcurve(q, B0, L0, phi_calib, use_phi=True, n_max=1):
    """
    参数 → 光变曲线。

    参数
    ----
    q      : dict，含
             lon (n_max, T), lat (n_max, T), au (n_max, T), ap (n_max, T)
    B0, L0 : (T,) 逐帧观测几何角（度）
    phi_calib : PhiCalib 实例
    use_phi: bool，False 时 Φ≡1（纯面积消融）
    n_max  : 黑子数

    返回
    ----
    dF_hat : (T,) 预测的相对通量亏损
    """
    dF = torch.zeros_like(B0)
    for s in range(n_max):
        lon = q["lon"][s]
        lat = q["lat"][s]
        a_spot = q["au"][s] + q["ap"][s]
        mu = mu_from_angles(lon, lat, B0, L0)
        dF = dF + phi_calib.forward(mu, a_spot, use_phi=use_phi)
    return dF
