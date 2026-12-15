"""
条件扩散模型 — 受 Open-Sora 2.0 启发的 DiT-style 架构
========================================================
核心组件:
  - FourierEncoder: 光变曲线 → 条件嵌入
  - ConditionalUNet: 带 Cross-Attention 的 U-Net 去噪器
  - GaussianDiffusion: DDPM 噪声调度 + DDIM/DDPM 采样

架构对齐 PPT Slide 4-6:
  原 Open-Sora 文本编码器 → 替换为 FourierEncoder
  原 Cross-Attention 注入文本 → 注入光变曲线条件
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional
from fourier_encoder import FourierEncoder


# =====================================================================
# 时间步嵌入（正弦位置编码风格）
# =====================================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B] → embedding: [B, dim]"""
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=t.device).float() / half
        )
        args = t.float().unsqueeze(1) * freq.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# =====================================================================
# Cross-Attention 块（对齐 Open-Sora 的 Spatial Transformer）
# =====================================================================

class CrossAttentionBlock(nn.Module):
    """
    自注意力（空间）+ 交叉注意力（光变曲线条件）+ FFN
    注入到 U-Net bottleneck，类似 Stable Diffusion 的 SpatialTransformer。
    使用 LayerNorm 简化 4D↔3D 转换。
    """

    def __init__(self, channels: int, cond_dim: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels

        # Self-attention (spatial)
        self.norm1 = nn.LayerNorm(channels)
        self.self_attn = nn.MultiheadAttention(
            channels, num_heads, batch_first=True
        )

        # Cross-attention (condition from flux)
        self.norm2 = nn.LayerNorm(channels)
        self.cross_attn = nn.MultiheadAttention(
            channels, num_heads, batch_first=True
        )

        # FFN
        self.norm3 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(channels * 4, channels),
            nn.Dropout(0.1),
        )

        # Condition projection (cond_dim → channels)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x:    [B, C, H, W]  空间特征
        cond: [B, cond_dim] 光变曲线条件
        """
        B, C, H, W = x.shape

        # 展平为序列: [B, C, H, W] → [B, H*W, C]
        x_seq = x.reshape(B, C, H * W).permute(0, 2, 1)  # [B, N, C]

        # --- Self-Attention (LayerNorm 直接在序列上) ---
        x_seq = x_seq + self.self_attn(
            self.norm1(x_seq), self.norm1(x_seq), self.norm1(x_seq)
        )[0]

        # --- Cross-Attention ---
        cond_kv = self.cond_proj(cond).unsqueeze(1)  # [B, 1, C]
        x_seq = x_seq + self.cross_attn(
            self.norm2(x_seq), cond_kv, cond_kv
        )[0]

        # --- FFN ---
        x_seq = x_seq + self.ffn(self.norm3(x_seq))

        # 恢复空间形状
        return x_seq.permute(0, 2, 1).reshape(B, C, H, W)


# =====================================================================
# U-Net 基本块
# =====================================================================

class ResBlock(nn.Module):
    """残差块 + 时间嵌入调制"""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.dropout = nn.Dropout(dropout)

        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        h = self.dropout(h)
        return h + self.shortcut(x)


# =====================================================================
# 条件 U-Net
# =====================================================================

class ConditionalUNet(nn.Module):
    """
    带 Cross-Attention 条件的 U-Net 去噪器。
    bottleneck 处通过 CrossAttentionBlock 注入光变曲线条件。
    支持梯度检查点以节省显存。
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mult: tuple = (1, 2, 4, 8, 8),
        cond_dim: int = 512,
        time_dim: int = 256,
        dropout: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.base_channels = base_channels
        self.use_checkpoint = use_checkpoint
        self.num_levels = len(channel_mult)
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # --- Encoder ---
        self.enc_blocks = nn.ModuleList()
        ch = base_channels
        self.enc_channels = [ch]

        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            self.enc_blocks.append(
                nn.ModuleDict(
                    {
                        "res1": ResBlock(ch, out_ch, time_dim, dropout),
                        "res2": ResBlock(out_ch, out_ch, time_dim, dropout),
                        "down": (
                            nn.Conv2d(out_ch, out_ch, 4, 2, 1)
                            if i < self.num_levels - 1
                            else nn.Identity()
                        ),
                    }
                )
            )
            ch = out_ch
            self.enc_channels.append(ch)

        # --- Bottleneck (Cross-Attention) at 16×16 = 256 tokens ---
        self.bottleneck_res1 = ResBlock(ch, ch, time_dim, dropout)
        self.cross_attn = CrossAttentionBlock(ch, cond_dim, num_heads=4)
        self.bottleneck_res2 = ResBlock(ch, ch, time_dim, dropout)

        # --- Decoder ---
        self.dec_blocks = nn.ModuleList()
        rev_mult = list(reversed(channel_mult))
        for i in range(self.num_levels):
            skip_ch = base_channels * rev_mult[i]
            if i < self.num_levels - 1:
                out_ch = base_channels * rev_mult[i + 1]
            else:
                out_ch = base_channels

            self.dec_blocks.append(
                nn.ModuleDict(
                    {
                        "res1": ResBlock(ch + skip_ch, out_ch, time_dim, dropout),
                        "res2": ResBlock(out_ch, out_ch, time_dim, dropout),
                        "up": (
                            nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
                            if i < self.num_levels - 1
                            else nn.Identity()
                        ),
                    }
                )
            )
            ch = out_ch

        # --- Output ---
        self.out_norm = nn.GroupNorm(32, ch)
        self.out_conv = nn.Conv2d(ch, in_channels, 3, padding=1)

    def _resblock_forward(self, block, h, t_emb):
        """单个 ResBlock 的前向，供 checkpoint 使用"""
        return block(h, t_emb)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """
        x:    [B, 1, H, W]  噪声图像
        t:    [B]            时间步
        cond: [B, cond_dim]  光变曲线条件
        """
        t_emb = self.time_embed(t)
        skips = []

        h = self.init_conv(x)
        skips.append(h)

        # Encoder（使用梯度检查点节省显存）
        for block in self.enc_blocks:
            if self.use_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    self._resblock_forward, block["res1"], h, t_emb,
                    use_reentrant=False,
                )
                h = torch.utils.checkpoint.checkpoint(
                    self._resblock_forward, block["res2"], h, t_emb,
                    use_reentrant=False,
                )
            else:
                h = block["res1"](h, t_emb)
                h = block["res2"](h, t_emb)
            skips.append(h)
            h = block["down"](h)

        # Bottleneck
        h = self.bottleneck_res1(h, t_emb)
        h = self.cross_attn(h, cond)
        h = self.bottleneck_res2(h, t_emb)

        # Decoder
        for i, block in enumerate(self.dec_blocks):
            skip = skips[-(i + 1)]
            h = torch.cat([h, skip], dim=1)
            if self.use_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    self._resblock_forward, block["res1"], h, t_emb,
                    use_reentrant=False,
                )
                h = torch.utils.checkpoint.checkpoint(
                    self._resblock_forward, block["res2"], h, t_emb,
                    use_reentrant=False,
                )
            else:
                h = block["res1"](h, t_emb)
                h = block["res2"](h, t_emb)
            h = block["up"](h)

        return self.out_conv(F.silu(self.out_norm(h)))


# =====================================================================
# DDPM 扩散过程
# =====================================================================

class GaussianDiffusion:
    """
    DDPM 噪声调度器，支持 DDPM 和 DDIM 采样。
    β 从 β_start 线性插值到 β_end（共 T 步）。
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        self.num_timesteps = num_timesteps

        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # alphas_cumprod_prev: ᾱ_{t-1}, 其中 ᾱ_{-1} = 1.0
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0]), alphas_cumprod[:-1]]
        )

        self.register("betas", betas)
        self.register("alphas", alphas)
        self.register("alphas_cumprod", alphas_cumprod)
        self.register("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )

        # DDPM posterior 系数（预计算）
        # posterior_mean_coef_x0 = √(ᾱ_{t-1}) * β_t / (1 - ᾱ_t)
        self.register(
            "posterior_mean_coef_x0",
            torch.sqrt(alphas_cumprod_prev) * betas / (1.0 - alphas_cumprod),
        )
        # posterior_mean_coef_xt = √(α_t) * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        self.register(
            "posterior_mean_coef_xt",
            torch.sqrt(alphas) * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        # posterior_variance = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)  (clipped to β_t)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_variance = torch.clamp(posterior_variance, min=1e-20)
        self.register("posterior_variance", posterior_variance)
        self.register("posterior_log_variance", torch.log(posterior_variance))

    def register(self, name: str, tensor: torch.Tensor):
        self.__dict__[name] = tensor

    def to(self, device):
        for name in [
            "betas", "alphas", "alphas_cumprod", "alphas_cumprod_prev",
            "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
            "posterior_mean_coef_x0", "posterior_mean_coef_xt",
            "posterior_variance", "posterior_log_variance",
        ]:
            self.__dict__[name] = self.__dict__[name].to(device)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """前向扩散: x0 → xt"""
        sqrt_alpha = self._gather(self.sqrt_alphas_cumprod, t)
        sqrt_one_minus = self._gather(self.sqrt_one_minus_alphas_cumprod, t)
        sqrt_alpha = sqrt_alpha[:, None, None, None]
        sqrt_one_minus = sqrt_one_minus[:, None, None, None]
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    @staticmethod
    def _gather(tensor: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        按时间步 t 索引预计算系数。
        注意：t 为 int64（索引），必须显式返回 float32 ——
        不能用 .to(t.dtype)，否则 float 系数会被截断成 0/1，破坏全部扩散数值。
        """
        return tensor.gather(-1, t.long()).float()

    def _pred_x0(self, xt: torch.Tensor, t: torch.Tensor, pred_noise: torch.Tensor):
        """从 xt 和预测噪声恢复 x0"""
        sqrt_alpha_cumprod = self._gather(self.sqrt_alphas_cumprod, t)
        sqrt_one_minus = self._gather(self.sqrt_one_minus_alphas_cumprod, t)
        return (xt - sqrt_one_minus[:, None, None, None] * pred_noise) / \
               sqrt_alpha_cumprod[:, None, None, None].clamp(min=1e-8)

    def predict_x0(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        pred_noise: torch.Tensor,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        公开接口：从 xt 与预测噪声恢复干净图像 x0（可带 [-1,1] 裁剪）。

        供训练时的物理一致性损失（PINN 方案0）与采样流程复用；
        裁剪在推理采样中保持默认开启，训练物理损失时可用 clip=False 保留梯度域。
        """
        x0 = self._pred_x0(xt, t, pred_noise)
        if clip_denoised:
            x0 = torch.clamp(x0, -1.0, 1.0)
        return x0

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        DDPM 单步去噪: xt → xt-1。
        使用正确的 posterior 均值公式。
        """
        pred_noise = model(x, t, cond)

        # 预测 x0
        pred_x0 = self._pred_x0(x, t, pred_noise)
        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Posterior 均值: μ = coef_x0 * x̂_0 + coef_xt * x_t
        coef_x0 = self._gather(self.posterior_mean_coef_x0, t)[:, None, None, None]
        coef_xt = self._gather(self.posterior_mean_coef_xt, t)[:, None, None, None]
        mean = coef_x0 * pred_x0 + coef_xt * x

        # t=0 时不加噪声
        mask = (t > 0).float()[:, None, None, None]
        log_var = self._gather(self.posterior_log_variance, t)[:, None, None, None]
        noise = torch.randn_like(x)
        return mean + mask * torch.exp(0.5 * log_var) * noise

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float = 0.0,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        DDIM 单步采样（支持跳过步骤）。
        eta=0 → 确定性 DDIM；eta=1 → DDPM。

        Args:
            t: 当前时间步 [B]
            t_prev: 上一个时间步 [B]（可以 < t-1 实现跳跃）
        """
        pred_noise = model(x, t, cond)
        pred_x0 = self._pred_x0(x, t, pred_noise)
        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, -1, 1)

        alpha_cumprod = self._gather(self.alphas_cumprod, t)[:, None, None, None]
        alpha_cumprod_prev = self._gather(self.alphas_cumprod_prev, t_prev)[:, None, None, None]

        # sigma_t = eta * sqrt((1-ᾱ_{t-1})/(1-ᾱ_t) * (1-ᾱ_t/ᾱ_{t-1}))
        sigma = (
            eta
            * torch.sqrt(
                (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod).clamp(min=1e-8)
                * (1.0 - alpha_cumprod / alpha_cumprod_prev.clamp(min=1e-8))
            )
        )

        # 确定性方向指向 x0
        pred_dir = torch.sqrt(1.0 - alpha_cumprod_prev - sigma ** 2) * pred_noise

        # 随机性方向
        x_prev = (
            torch.sqrt(alpha_cumprod_prev) * pred_x0
            + pred_dir
            + sigma * torch.randn_like(x)
        )
        return x_prev

    @torch.no_grad()
    def ddim_sample_loop(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        image_size: int = 512,
        batch_size: int = 1,
        device: str = "cuda",
        ddim_steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        DDIM 完整采样循环。
        ddim_steps=50 → 50 步确定性采样（比 1000 步 DDPM 快 20 倍）。
        """
        model.eval()
        shape = (batch_size, 1, image_size, image_size)
        x = torch.randn(shape, device=device)

        # 均匀采样时间步
        timesteps = torch.linspace(
            self.num_timesteps - 1, 0, ddim_steps, device=device
        ).long()
        timesteps_prev = torch.cat(
            [timesteps[1:], torch.tensor([-1], device=device)]
        )
        # t_prev=-1 对应 ᾱ_{-1}=1，修正为 0
        timesteps_prev = torch.clamp(timesteps_prev, min=0)

        for i in range(ddim_steps):
            t_batch = torch.full((batch_size,), timesteps[i], device=device, dtype=torch.long)
            t_prev_batch = torch.full((batch_size,), timesteps_prev[i], device=device, dtype=torch.long)
            x = self.ddim_sample(model, x, t_batch, cond, t_prev_batch, eta=eta)

        return torch.clamp(x, -1, 1)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        image_size: int = 512,
        batch_size: int = 1,
        device: str = "cuda",
    ) -> torch.Tensor:
        """完整 DDPM 采样: 随机噪声 → 图像（1000 步，慢但保真度高）"""
        model.eval()
        shape = (batch_size, 1, image_size, image_size)
        x = torch.randn(shape, device=device)

        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t_batch, cond)

        return torch.clamp(x, -1, 1)


# =====================================================================
# 顶层模型包装
# =====================================================================

class SolarDiffusionModel(nn.Module):
    """
    完整模型: FourierEncoder + ConditionalUNet
    对齐 PPT Slide 6 架构图
    """

    def __init__(
        self,
        flux_dim: int = 32,
        cond_dim: int = 512,
        unet_base_channels: int = 64,
        num_timesteps: int = 1000,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.encoder = FourierEncoder(
            input_dim=flux_dim, cond_dim=cond_dim
        )
        self.unet = ConditionalUNet(
            in_channels=1,
            base_channels=unet_base_channels,
            cond_dim=cond_dim,
            use_checkpoint=use_checkpoint,
        )
        self.diffusion = GaussianDiffusion(num_timesteps=num_timesteps)

    def forward(
        self,
        x0: torch.Tensor,
        flux: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        训练时:
          x0: [B, 1, H, W]  干净图像
          flux: [B, flux_dim] 光变曲线 (数据集2为32)
          t: [B] 或 None     (None 时随机采样)
        返回: {"loss": ..., "pred_noise": ...}
        """
        B = x0.shape[0]
        device = x0.device

        if t is None:
            t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=device)

        noise = torch.randn_like(x0)
        xt = self.diffusion.q_sample(x0, t, noise)

        cond = self.encoder(flux)
        pred_noise = self.unet(xt, t, cond)

        return {"pred_noise": pred_noise, "noise": noise, "xt": xt, "t": t}

    @property
    def device(self):
        return next(self.parameters()).device
