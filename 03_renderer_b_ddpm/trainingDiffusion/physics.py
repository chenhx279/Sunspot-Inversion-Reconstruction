"""
physics.py — 黑子 → 光度欠缺 物理模型（Foukal & Lean 2003）与可微算子
=======================================================================
物理背景（论文：Sunspots and Total Solar Irradiance Variations, Foukal & Lean 2003）:
    ΔF/F = -Σᵢ qᵢ · Aᵢ / A⊙
    本影 q_umbra ≈ -0.67，半影 q_penumbra ≈ -0.16（近似线性面积模型）。

本项目用法（PINN 软约束，方案 0 — 辅助一致性损失）:
    1. soft_spot_area : 从预测图像 x0 提取黑子软面积占比（sigmoid 软掩膜，可微）
    2. deficit_from_flux : 从光变曲线 z-score 窗口推导目标"欠缺度"
    3. compute_phys_loss : 组合两者，输出物理一致性损失 + 诊断信息

关键设计:
    - 条件信号 flux 是 z-score 标准化（每段均值 0、标准差 1），绝对亮度已被抹掉，
      因此物理约束采用「形状/相对一致性」而非绝对量残差 —— 与条件信息量严格匹配。
    - 归一化对齐（batch 内 z-score）保证 pred/target 量级一致，λ 只需温和取值。
    - 全部算子可微，梯度经 x0_pred → pred_noise → UNet → Encoder 完整回传。
"""

import torch
import torch.nn.functional as F

# 论文有效系数（本影/半影面积加权，供预测侧使用）
Q_UMBRA = -0.67
Q_PENUMBRA = -0.16


def soft_spot_area(
    img01: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 0.40,
    sharpness: float = 8.0,
) -> torch.Tensor:
    """
    从 [0,1] 图像提取黑子软面积占日面比例。

    Args:
        img01: [B,1,H,W] ∈ [0,1]（预处理固定映射 [0,1.5] DN/s → [0,1]）
        mask:  [B,1,H,W] 1=有效像素（日面内）
        tau: 黑子强度阈值（低于该值判为黑子；光球典型 ~0.5-0.7，黑子 ~0.15-0.5）
        sharpness: sigmoid 锐度（越大越接近硬阈值）

    Returns:
        [B] 黑子面积 / 日面面积 比例（∈ [0,1]）
    """
    # sigmoid 软掩膜：低于 tau 的像素 → 1（黑子），高于 → 0（光球）
    soft = torch.sigmoid((tau - img01) * sharpness)          # [B,1,H,W]
    area = (soft * mask).sum(dim=(1, 2, 3))                  # [B]
    disk = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)            # [B]
    return area / disk


def deficit_from_flux(
    flux: torch.Tensor,
    coeff: float = 1.0,
) -> torch.Tensor:
    """
    从光变曲线窗口推导目标"欠缺度"（正值越大 = 越暗 = 黑子越多）。

    Args:
        flux: [B, N] z-score 标准化光变曲线窗口（图像对应最后一帧 flux[:, -1]）
        coeff: 平滑系数（softplus 斜率）

    Returns:
        [B] 欠缺度 = softplus(-coeff · z_last)，z 越小（越暗）值越大，恒为正
    """
    z = flux[:, -1]                                          # 当前帧（与图像同刻）
    return F.softplus(-coeff * z)


def calibrate_spot_flux_coeff(
    flux: torch.Tensor,
    area_frac: torch.Tensor,
    q_eff: float = 0.3,
) -> float:
    """
    离线标定：从真实数据 (flux 窗口, 真实黑子面积占比) 用最小二乘估计
    「flux z-score → 物理欠缺」的线性系数 coeff，使
        q_eff · area_frac ≈ coeff · (-z_last)₊

    Args:
        flux:      [N_samples, N_window] z-score 光变曲线
        area_frac: [N_samples] 真实黑子面积占比（由真实图像计算）
        q_eff:    加权有效系数（默认 0.3，介于本影/半影之间）

    Returns:
        coeff (float)：标定系数，供 deficit_from_flux 使用
    """
    z = flux[:, -1]
    neg = torch.clamp(-z, min=0.0)                           # 只取暗于均值的部分
    num = (q_eff * area_frac * neg).sum()
    den = (neg ** 2).sum().clamp(min=1e-8)
    return (num / den).item()


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """batch 内 z-score 归一化（含退化保护）。"""
    mu = x.mean()
    sd = x.std().clamp(min=1e-6)
    return (x - mu) / sd


def compute_phys_loss(
    x0: torch.Tensor,
    mask: torch.Tensor,
    flux: torch.Tensor,
    tau: float = 0.40,
    sharpness: float = 8.0,
    coeff: float = 1.0,
    q_eff: float = 0.3,
):
    """
    PINN 物理一致性损失（方案 0）：
        L_phys = MSE( zscore(q_eff · area_frac(x0)),  zscore(deficit_from_flux(flux)) )

    语义：预测图像的物理投影（黑子面积 → 光度欠缺）必须与
          光变曲线条件蕴含的欠缺形状一致。

    Args:
        x0:   [B,1,H,W] 预测干净图像 ∈ [-1,1]
        mask: [B,1,H,W] 1=有效像素
        flux: [B,N] z-score 光变曲线窗口
        其余为物理超参数

    Returns:
        (L_phys [0-dim tensor], 诊断 dict)
    """
    img01 = (x0 + 1.0) / 2.0                                 # [-1,1] → [0,1]
    area_frac = soft_spot_area(img01, mask, tau, sharpness)  # [B]
    pred_deficit = q_eff * area_frac                          # [B]（负，黑子使亮度降低）

    tgt_deficit = deficit_from_flux(flux, coeff)              # [B]（正，欠缺度）

    # 归一化对齐（形状一致性，见模块 docstring）
    L_phys = F.mse_loss(
        _normalize(pred_deficit),
        _normalize(tgt_deficit),
    )

    diag = {
        "area_frac": area_frac.mean().item(),
        "pred_deficit": pred_deficit.mean().item(),
        "tgt_deficit": tgt_deficit.mean().item(),
    }
    return L_phys, diag
