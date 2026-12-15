# -*- coding: utf-8 -*-
"""
sora_bridge —— 本项目（PINN_IC / d1,d2）与 sunspot_Sora 之间的格式桥

用途：本项目先用 PINN 从光变曲线反演黑子参数，再把「光变曲线窗口 + 黑子参数」
按 sunspot_Sora 的条件格式喂给它的扩散模型做日面图像重建。

模块
----
format                : sunspot_Sora 格式的常量与纯函数（唯一真源）
export_dataset        : 本项目窗口 → sunspot_Sora 的 L16-S8 npz 数据集
export_spot_params    : 黑子参数（真值或 PINN 输出）→ 46 维 token CSV
"""
from . import format as F          # noqa: F401

__all__ = ["F"]
