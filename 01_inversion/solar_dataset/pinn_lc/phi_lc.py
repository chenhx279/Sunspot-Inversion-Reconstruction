# -*- coding: utf-8 -*-
"""
phi_lc.py —— 对比度函数 Φ(μ)
==============================
从 `processed/08_lightcurve/phi_calib.json` 读取**在训练块标定**的 Φ 形状。

标定模型（见 `09_calibrate_phi.py`）：
    Φ(μ) = 1 + c1·(μ−1) + c2·(μ²−1)      （quad 形式，Φ(1)=1）
    dF_hat = α_eff · A_spot · Φ(μ)

⚠️ Φ 的常数部分与 α_eff 不可分，故**固定 Φ(1)=1**，尺度全在 α_eff 里。
⚠️ Φ 是否使用必须做成**开关**：可辨识性消融需要跑 "Φ≡1（纯面积）" 作对照。
"""
import json
import os
import torch

import config_lc as C


class PhiCalib:
    """Φ(μ) 的可微查表/解析实现。"""

    def __init__(self, path=C.PHI_CALIB):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.form = d["form"]
        self.shape = list(d["params"]["shape"])
        self.alpha_eff = float(d["params"]["alpha_eff"])
        self.dyn_range = float(d.get("phi_dynamic_range", 0.0))
        self.identifiability = d.get("identifiability", {})
        self.raw = d

    def phi(self, mu, use_phi=True):
        """
        μ → Φ(μ)。use_phi=False 时返回常数 1（用于消融对照）。
        """
        if not use_phi:
            return torch.ones_like(mu)
        if self.form == "const":
            return torch.ones_like(mu)
        if self.form == "linear":
            c1 = self.shape[0]
            return 1.0 + c1 * (mu - 1.0)
        if self.form == "quad":
            c1, c2 = self.shape[0], self.shape[1]
            return 1.0 + c1 * (mu - 1.0) + c2 * (mu * mu - 1.0)
        if self.form == "power":
            p = self.shape[0]
            return torch.clamp(mu, min=1e-3) ** p
        if self.form == "sat":
            q = self.shape[0]
            return 1.0 - torch.clamp(1.0 - mu, min=0.0) ** q
        raise ValueError(f"未知 Φ 形式: {self.form}")

    def forward(self, mu, a_spot, use_phi=True):
        """dF_hat = α_eff · A_spot · Φ(μ)。"""
        return self.alpha_eff * a_spot * self.phi(mu, use_phi=use_phi)

    def summary(self):
        return (f"Φ form={self.form} shape={self.shape} α_eff={self.alpha_eff:.4f} "
                f"动态范围={self.dyn_range:.3f}")


if __name__ == "__main__":
    pc = PhiCalib()
    print(pc.summary())
    print(json.dumps(pc.identifiability, ensure_ascii=False, indent=2))
