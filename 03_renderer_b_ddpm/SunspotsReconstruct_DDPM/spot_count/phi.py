# -*- coding: utf-8 -*-
"""
phi.py —— 对比度函数 Φ(μ)（numpy 实现，无 torch 依赖）
========================================================
    dF = α_eff · A_spot · Φ(μ),      Φ(1) = 1
    μ = sin(lat)sin(B0) + cos(lat)cos(B0)cos(lon − L0)

Φ 的常数部分与 α_eff 不可分，故固定 Φ(1)=1，尺度全在 α_eff 里。
形态来自 `solar_dataset/processed/08_lightcurve/phi_calib.json`
（在 d1 训练块标定：sat 形式，q=1.9152）。
"""
import json
import os

import numpy as np

import config

#: 是否对背面（μ≤0）做遮挡截断。**必须为 True**：背面黑子不可见、贡献为 0。
#: 置 False 仅用于复现旧的（有 bug 的）行为，不应在生产中使用。
OCCLUDE = True


class Phi:
    """Φ(μ) 的 numpy 实现。"""

    def __init__(self, form="sat", shape=(1.9151772235443452,), alpha_eff=1.0,
                 source=""):
        self.form = form
        self.shape = list(shape)
        self.alpha_eff = float(alpha_eff)
        self.source = source

    def __call__(self, mu, use_phi=True):
        """
        对比度函数。μ = 日心角余弦（μ>0 在可见日面，μ<0 在背面）。

        ⚠️ **遮挡必须建模**：背面（μ<0）的黑子完全不可见，贡献为 0。
           历史上未做该截断，Φ(μ<0) 变成**负值**（如 μ=−0.87 → Φ=−2.33），
           等价于「黑子把日面照亮」，让优化器用假的负光源去吸掉基线漂移，
           于是反演跑出大量背面解（实测 parametric 族 32.7% 的窗如此）。
           现统一在对日面外/背面截断为 0。
        """
        mu = np.asarray(mu, dtype=float)
        if not use_phi or self.form == "const":
            # 常量 Φ 同样遵守遮挡：可见日面为 1，背面为 0
            return np.where(mu > 0.0, 1.0, 0.0) if OCCLUDE else np.ones_like(mu)
        if self.form == "sat":
            v = 1.0 - np.clip(1.0 - mu, 0.0, None) ** self.shape[0]
        elif self.form == "linear":
            v = 1.0 + self.shape[0] * (mu - 1.0)
        elif self.form == "quad":
            v = (1.0 + self.shape[0] * (mu - 1.0)
                 + self.shape[1] * (mu * mu - 1.0))
        elif self.form == "power":
            v = np.clip(mu, 1e-3, None) ** self.shape[0]
        else:
            raise ValueError(f"未知 Φ 形式: {self.form}")
        if OCCLUDE:
            # 背面/日面外：完全不可见 → 0（不是负值）
            v = np.where(mu > 0.0, np.clip(v, 0.0, None), 0.0)
        return v

    def summary(self):
        return (f"Φ form={self.form} shape={self.shape} "
                f"α_eff={self.alpha_eff:.4g} ({self.source or 'n/a'})")


def load(prof):
    """
    按 profile 构建 Φ。
    d1 → 读 phi_calib.json；d2 → 沿用 d1 形态，但 α_eff 用 profile 指定值。
    """
    if prof.get("phi_json"):
        with open(prof["phi_json"], encoding="utf-8") as f:
            d = json.load(f)
        alpha = prof["alpha_eff"]
        if alpha is None:
            alpha = float(d["params"]["alpha_eff"])
        return Phi(d["form"], d["params"]["shape"], alpha,
                   source=os.path.basename(prof["phi_json"]))
    # d2：无标定 → 沿用 d1 形态
    alpha = prof["alpha_eff"] if prof["alpha_eff"] is not None else 1.0
    return Phi("sat", (1.9151772235443452,), alpha, source="d1 shape (uncalibrated)")


def mu_from_angles(lon, lat, B0r, L0d):
    """
    单源 μ(t)。lon/lat/L0d 单位为度，B0r 为弧度。
    返回 (n_src, T)。
    """
    lon = np.atleast_1d(np.asarray(lon, float))
    lat = np.atleast_1d(np.asarray(lat, float))
    d2r = np.pi / 180.0
    b = lat * d2r
    return (np.sin(b)[:, None] * np.sin(B0r)[None, :]
            + np.cos(b)[:, None] * np.cos(B0r)[None, :]
            * np.cos(lon[:, None] * d2r - L0d[None, :] * d2r))


def template(lon, lat, B0r, L0d, phi, use_phi=True):
    """
    单源模板 (n_src, T) = α_eff · Φ(μ)。
    ⚠️ 单位约定：B0r 为**弧度**，L0d 与 lon/lat 为**度**。
    """
    mu = mu_from_angles(lon, lat, B0r, L0d)
    return phi.alpha_eff * phi(mu, use_phi=use_phi)
