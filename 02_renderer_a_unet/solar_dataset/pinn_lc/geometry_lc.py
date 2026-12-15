# -*- coding: utf-8 -*-
"""
geometry_lc.py —— 光变曲线反演所需的几何
==========================================
只需要一个量：**黑子到日面中心的角距余弦 μ**。

    μ = sin(lat)·sin(B0) + cos(lat)·cos(B0)·cos(lon − L0)

（P 是位置角/自转 roll，不改变标量角距，故 μ 与 P 无关。）

μ=1 → 黑子在日面正中心；μ=0 → 在黑子正好落在日面边缘（不可见）。
Φ(μ) 随 μ 变化是**位置可观测性的唯一来源**。

另提供共转经度换算 φ = lon − 2·L0（本数据集实测守恒量）。
"""
import torch


def mu_from_angles(lon, lat, B0, L0):
    """
    黑子位置 → 中心角距余弦 μ。

    lon, lat, B0, L0 : 同形状张量（单位：度）
    返回：μ，同形状（无量纲，∈[-1,1]）
    """
    d2r = 3.141592653589793 / 180.0
    b = lat * d2r
    b0 = B0 * d2r
    dl = (lon - L0) * d2r
    return torch.sin(b) * torch.sin(b0) + torch.cos(b) * torch.cos(b0) * torch.cos(dl)


def carrington(lon, L0):
    """Stonyhurst 经度 → 共转经度 φ = lon − 2·L0（本数据集实测守恒量）。"""
    return (lon - 2.0 * L0) % 360.0


def from_carrington(phi, L0):
    """共转经度 → Stonyhurst 经度。"""
    return (phi + 2.0 * L0) % 360.0


def wrap180(a):
    """把角度归一到 [-180, 180)。"""
    return (a + 180.0) % 360.0 - 180.0
