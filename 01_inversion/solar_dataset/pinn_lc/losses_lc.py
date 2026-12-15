# -*- coding: utf-8 -*-
"""
losses_lc.py —— 光变曲线 PINN 的损失
======================================
    L = λ_data·L_data + λ_ode·L_ode + λ_smooth·L_smooth + λ_reg·L_reg

各项含义与实测依据（见 `config_lc.py` 顶部）
--------------------------------------------
L_data    : 归一化数据残差。⚠️ 单帧 SNR≈1.4 ⇒ 用**噪声方差**归一，项数才对
L_ode     : 共转经度守恒 dφ/dt ≈ +1.31 °/day（实测，15 个单群段）
L_smooth  : 面积/纬度的时间曲率（抑制逐帧抖动；观测噪声主导时必须强）
L_reg     : 活动带 |lat|≤40°、本影/半影比 ≈0.33、半球一致性

⚠️ 真值（黑子识别结果）**不进入损失**：本模块是逐窗独立反演，把该窗真值
   放进该窗损失等于把答案喂给求解器（循环论证），既不能衡量光变曲线的
   信息量（那应做可辨识性分析），也不构成泛化证据。真值仅用于评估与相位锚。

⚠️ 本问题**欠定**（56 观测 ↔ 224 未知），故 L_ode / L_smooth 不是"锦上添花"，
   而是可解性的必要条件。
"""
import math

import torch

import config_lc as C
from geometry_lc import wrap180


def data_loss(dF_hat, dF_obs, sigma=C.SIGMA_OBS, weight=None):
    """χ² 型数据残差：mean( ((dF_hat-dF_obs)/σ)² )。"""
    r = (dF_hat - dF_obs) / max(sigma, 1e-12)
    r2 = r * r
    if weight is not None:
        return (r2 * weight).sum() / weight.sum().clamp(min=1.0)
    return r2.mean()


def ode_loss(q, t, dt_mean=None):
    """
    共转经度守恒：dφ/dt ≈ DROT_RESIDUAL（° / day）。
    φ = lon − 2·L0 由 model 直接给出 dphi（相对窗口起点），故只需其一阶差分。
    """
    if dt_mean is None:
        dt_mean = (t[-1] - t[0]) / max(len(t) - 1, 1)
    if q["dphi"].shape[-1] < 2:
        return torch.zeros((), device=q["dphi"].device)
    d = (q["dphi"][:, 1:] - q["dphi"][:, :-1]) / max(dt_mean, 1e-6)
    return ((d - C.DROT_RESIDUAL) ** 2).mean() / (10.0 ** 2)   # 除以尺度归一


def smooth_loss(q, t):
    """时间二阶差分（曲率）—— 参数应缓慢演化，不该逐帧抖动。"""
    total = 0.0
    n = 0
    dt = (t[-1] - t[0]) / max(len(t) - 1, 1)
    for k in ("au", "ap", "lat"):
        v = q[k]
        if v.shape[-1] < 3:
            continue
        total = total + ((v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) ** 2).mean()
        n += 1
    if n == 0:
        return torch.zeros((), device=q["lat"].device)
    return total / n / (dt ** 4)


def reg_loss(q, hemi=True):
    """
    物理先验正则（系数全部实测标定）。

    hemi : 是否施加半球一致性。**单源**应施加（少数活动区同时跨赤道）；
           **多源**必须关闭（pipeline 里 hemi=(n==1)），否则会把不同半球的
           两个黑子强行压到同一侧。
    """
    lat = q["lat"]
    au, ap = q["au"], q["ap"]

    # ① 活动带
    l_band = torch.nn.functional.softplus(lat.abs() - C.LAT_MAX).mean()

    # ② 本影/半影比（只在有面积时约束，用 where 避免 0×∞）
    a_tot = au + ap
    has = a_tot > 1e-8
    ratio = au / a_tot.clamp(min=1e-8)
    l_ratio = torch.where(has, (ratio - C.AREA_RATIO).abs() / 0.5,
                          torch.zeros_like(ratio)).mean()

    # ③ 半球一致性（同窗内纬度同号）—— 多源时关闭
    if hemi:
        lat_zone = torch.sign(lat.mean(dim=-1, keepdim=True) + 1e-9)
        l_hemi = torch.where(has, torch.relu(-lat * lat_zone) / C.LAT_MAX,
                             torch.zeros_like(a_tot)).mean()
    else:
        l_hemi = torch.zeros((), device=lat.device)

    total = C.LAM_BAND * l_band + C.LAM_RATIO * l_ratio + C.LAM_HEMI * l_hemi
    return total, dict(band=l_band.detach(), ratio=l_ratio.detach(),
                       hemi=l_hemi.detach())


def separation_loss(q, min_sep_deg=None):
    """
    源间角距惩罚：任一对源在**任一帧**的球面角距若小于 min_sep，按平方惩罚。

    为什么需要：数据项对"两个源靠在一起"几乎没有阻力（靠拢后两者等价于
    一个较大的源），实测会塌缩成一个。这里给结构性的推开力。

    ⚠️ 用 arccos 时须 clamp 到 [−1,1]，否则重合点梯度为 NaN（实测出现过）。
    """
    lon = q["lon"]                                           # (K, T)
    lat = q["lat"]
    K = lon.shape[0]
    if K < 2:
        return torch.zeros((), device=lon.device)
    thr = float(C.MIN_SEP_DEG if min_sep_deg is None else min_sep_deg)
    d2r = math.pi / 180.0
    loss = 0.0
    cnt = 0
    for i in range(K):
        for j in range(i + 1, K):
            bi, bj = lat[i] * d2r, lat[j] * d2r
            dl = (lon[i] - lon[j]) * d2r
            c = (torch.sin(bi) * torch.sin(bj)
                 + torch.cos(bi) * torch.cos(bj) * torch.cos(dl))
            ang = torch.acos(c.clamp(-1.0 + 1e-7, 1.0 - 1e-7)) / d2r
            short = torch.relu(thr - ang) / thr
            loss = loss + (short ** 2).mean()
            cnt += 1
    return loss / max(cnt, 1)


def area_prior_loss(q, area_seed):
    """
    面积软先验：只在**窗口首帧**把面积拉向种子（初值来自匹配滤波），
    防止多源时某个源被压到 0 面积或被放大到吃掉全部亏损。
    用 log 空间相对偏差，尺度无关。
    """
    if not area_seed:
        return torch.zeros((), device=q["au"].device)
    a_tot = (q["au"] + q["ap"])[:, 0]                        # (K,)
    a0 = torch.as_tensor([max(float(v), 1e-12) for v in area_seed],
                         dtype=a_tot.dtype, device=a_tot.device)
    k = min(a_tot.shape[0], a0.shape[0])
    if k == 0:
        return torch.zeros((), device=a_tot.device)
    lr = torch.log(a_tot[:k].clamp(min=1e-12)) - torch.log(a0[:k])
    return (lr ** 2).mean()
