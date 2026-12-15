"""
Fourier Encoder — 替代 Open-Sora 文本编码器
==============================================
将光变曲线(窗口长度可配置, 数据集2为 16)通过傅里叶特征映射编码为条件嵌入向量，
注入扩散模型的 Cross-Attention 层。

参考: Tancik et al. "Fourier Features Let Networks Learn
       High Frequency Functions" (NeurIPS 2020)

PPT Slide 6: "采用 Fourier Encoder 替代原模型文本编码过程"
"""

import torch
import torch.nn as nn
import math


class FourierEncoder(nn.Module):
    """
    输入: flux_window  [B, input_dim]   (z-score 标准化光变曲线, 数据集2为32)
    输出: condition     [B, cond_dim]   (条件嵌入向量)
    """

    def __init__(
        self,
        input_dim: int = 32,
        cond_dim: int = 512,
        num_frequencies: int = 64,
        hidden_dim: int = 256,
        scale: float = 10.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.scale = scale

        # 傅里叶特征: 对每个输入值计算 sin(Bx) 和 cos(Bx)
        # B 矩阵: [num_frequencies, 1], 从 N(0, scale²) 采样（固定，不训练）
        B = torch.randn(num_frequencies, 1) * scale
        self.register_buffer("B", B)

        fourier_dim = input_dim * num_frequencies * 2  # sin + cos

        # MLP 投影: fourier features → hidden → cond_dim
        self.proj = nn.Sequential(
            nn.Linear(fourier_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cond_dim),
            nn.LayerNorm(cond_dim),
        )

    def forward(self, flux: torch.Tensor) -> torch.Tensor:
        """
        Args:
            flux: [B, input_dim] 光变曲线窗口 (数据集2为16)
        Returns:
            cond: [B, cond_dim] 条件嵌入
        """
        B = flux.shape[0]

        # flux: [B, input_dim] → [B, input_dim, 1] 与 B: [num_freq, 1] 做矩阵乘
        # → [B, input_dim, num_freq]
        proj = torch.matmul(flux.unsqueeze(-1), self.B.T)  # [B, input_dim, num_freq]

        # sin & cos
        fourier = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        # → [B, input_dim, num_freq * 2]

        fourier = fourier.reshape(B, -1)  # [B, input_dim * num_freq * 2]

        return self.proj(fourier)  # [B, cond_dim]
