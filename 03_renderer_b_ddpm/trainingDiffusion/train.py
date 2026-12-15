"""
三阶段训练脚本 — 对齐 PPT Slide 8
===================================
Stage 1 (1.5h): 冻结 UNet，随机初始化 Cross-Attention + Fourier Encoder
Stage 2 (21.5h): 继承 EMA 权重，解冻全部参数
Stage 3 (28h): 继承 EMA 权重，降噪精调

支持:
  - 断点续训 (--resume)
  - 梯度累积 (--grad_accum_steps)
  - DDIM 快速验证
  - WandB/TensorBoard 日志
  - 混合精度 (AMP)
  - EMA 权重平滑

用法:
  python train.py --dataset_root f:/project_2026/solar_lightcurve_dataset_2
  python train.py --resume checkpoints/stage2_step005000.pt
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from collections import OrderedDict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import SolarImageDataset
from model import SolarDiffusionModel
from physics import compute_phys_loss


# =====================================================================
# 日志配置
# =====================================================================

def setup_logging(output_dir: str) -> logging.Logger:
    logger = logging.getLogger("SolarDiffusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # 控制台
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S"
    ))
    logger.addHandler(ch)

    # 文件
    fh = logging.FileHandler(os.path.join(output_dir, "training.log"))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    ))
    logger.addHandler(fh)

    return logger


# =====================================================================
# 配置
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Solar Diffusion — 3-Stage Training")
    # 数据
    p.add_argument("--dataset_root", type=str,
                   default=r"f:\project_2026\solar_lightcurve_dataset_2")
    p.add_argument("--config", type=str, default=None,
                   help="JSON 配置文件路径（覆盖命令行参数）")
    # 模型
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cond_dim", type=int, default=512)
    p.add_argument("--flux_dim", type=int, default=32,
                   help="光变曲线窗口长度 (数据集2为32, 对应32天物理跨度)")
    p.add_argument("--unet_base_channels", type=int, default=64)
    p.add_argument("--num_timesteps", type=int, default=1000)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    # 训练控制
    p.add_argument("--output_dir", type=str,
                   default=r"f:\project_2026\training\checkpoints")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_accum_steps", type=int, default=1,
                   help="梯度累积步数（模拟更大 batch_size）")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    # 日志 & 保存
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--save_interval", type=int, default=2000)
    p.add_argument("--val_interval", type=int, default=500)
    p.add_argument("--val_ddim_steps", type=int, default=50,
                   help="验证时 DDIM 采样步数")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="solar-diffusion")
    # 断点续训
    p.add_argument("--resume", type=str, default=None,
                   help="从 checkpoint 恢复训练")
    # 阶段控制（手动覆盖）
    p.add_argument("--stage", type=int, default=0,
                   help="起始阶段 (0=全部, 1/2/3=单阶段)")
    p.add_argument("--stage1_steps", type=int, default=2000)
    p.add_argument("--stage2_steps", type=int, default=30000)
    p.add_argument("--stage3_steps", type=int, default=40000)
    # PINN 物理约束（方案0：辅助一致性损失）
    p.add_argument("--phys_lambda", type=float, default=0.1,
                   help="物理一致性损失权重 (0=关闭)")
    p.add_argument("--phys_warmup_steps", type=int, default=2000,
                   help="物理权重线性 warmup 步数")
    p.add_argument("--phys_t_thresh", type=int, default=500,
                   help="仅当 t < 阈值 时施加物理损失（大噪声时 predict_x0 不可靠）")
    p.add_argument("--phys_tau", type=float, default=0.40,
                   help="黑子强度阈值（低于该值判为黑子）")
    p.add_argument("--phys_sharpness", type=float, default=8.0,
                   help="黑子软掩膜 sigmoid 锐度")
    p.add_argument("--phys_coeff", type=float, default=1.0,
                   help="deficit_from_flux softplus 斜率")
    p.add_argument("--phys_q_eff", type=float, default=0.3,
                   help="本影/半影加权有效系数 (Foukal & Lean 2003)")
    return p.parse_args()


def load_config(args):
    """从 JSON 配置文件加载参数，命令行参数优先级更高。"""
    if args.config is not None and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        defaults = vars(args).copy()
        for k, v in config.items():
            if k in defaults:
                defaults[k] = v
        args = argparse.Namespace(**defaults)
    return args


# =====================================================================
# EMA（指数移动平均）
# =====================================================================

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = OrderedDict()
        self.backup = OrderedDict()
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name].mul_(self.decay).add_(
                        param.data, alpha=1.0 - self.decay
                    )

    def apply(self):
        """将 EMA 权重写入模型，备份原始权重。"""
        self.backup = {}
        for name, param in self.model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        """恢复原始权重。"""
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, state: dict):
        self.shadow = state["shadow"]
        self.decay = state["decay"]


# =====================================================================
# 指标计算
# =====================================================================

@torch.no_grad()
def compute_metrics(pred: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor):
    """MAE & PSNR（仅计算有效像素）"""
    m = mask.bool()
    valid = m.sum()
    if valid == 0:
        return {"mae": float("nan"), "psnr": float("nan"), "n_valid": 0}

    diff = (pred - target)[m]
    mae = diff.abs().mean().item()
    mse = (diff ** 2).mean().item()
    data_range = target[m].max().item() - target[m].min().item()
    if data_range < 1e-8:
        data_range = 2.0
    psnr = 20 * np.log10(data_range) - 10 * np.log10(max(mse, 1e-12))

    return {"mae": mae, "psnr": psnr, "n_valid": int(valid)}


# =====================================================================
# 验证
# =====================================================================

@torch.no_grad()
def validate(model: SolarDiffusionModel, diffusion, device: str,
             args, logger: logging.Logger, val_loader: DataLoader = None):
    """验证: 使用 DDIM 快速采样，计算 MAE/PSNR"""
    model.eval()

    if val_loader is None:
        val_ds = SolarImageDataset(
            os.path.join(args.dataset_root, "06_dataset_index", "dataset_index.jsonl"),
            os.path.join(args.dataset_root, "05_preprocessed_image"),
            split="validate",
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=min(args.num_workers, 2), pin_memory=True
        )

    mae_list, psnr_list = [], []
    max_val_batches = getattr(args, "max_val_batches", 4)  # 默认只验证 4 个 batch

    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= max_val_batches:
            break

        images = batch["image"].to(device) * 2.0 - 1.0
        masks = batch["mask"].to(device)
        flux = batch["flux"].to(device)

        cond = model.encoder(flux)

        # 使用 DDIM 快速采样
        x = torch.randn_like(images)
        ddim_steps = min(args.val_ddim_steps, diffusion.num_timesteps)
        timesteps = torch.linspace(
            diffusion.num_timesteps - 1, 0, ddim_steps, device=device
        ).long()
        timesteps_prev = torch.cat(
            [timesteps[1:], torch.tensor([-1], device=device)]
        )
        timesteps_prev = torch.clamp(timesteps_prev, min=0)

        for i in range(ddim_steps):
            t_batch = torch.full(
                (images.shape[0],), timesteps[i], device=device, dtype=torch.long
            )
            t_prev_batch = torch.full(
                (images.shape[0],), timesteps_prev[i], device=device, dtype=torch.long
            )
            x = diffusion.ddim_sample(
                model.unet, x, t_batch, cond, t_prev_batch, eta=0.0
            )

        # 映射回 [0,1]
        pred = torch.clamp((x + 1.0) / 2.0, 0, 1)
        target = (images + 1.0) / 2.0

        m = compute_metrics(pred, target, masks)
        if not np.isnan(m["mae"]):
            mae_list.append(m["mae"])
            psnr_list.append(m["psnr"])

    model.train()

    result = {
        "mae": np.mean(mae_list) if mae_list else float("nan"),
        "psnr": np.mean(psnr_list) if psnr_list else float("nan"),
        "n_batches": len(mae_list),
    }
    return result


# =====================================================================
# 训练循环
# =====================================================================

def train_stage(
    model: SolarDiffusionModel,
    diffusion,
    dataloader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    ema: EMA,
    device: str,
    stage: int,
    total_steps: int,
    start_step: int,
    args,
    logger: logging.Logger,
    wandb_run=None,
):
    """单个训练阶段的循环"""
    model.train()
    step = start_step
    total_loss = 0.0
    total_phys = 0.0
    best_val_psnr = -float("inf")
    grad_accum = args.grad_accum_steps

    logger.info(f"Stage {stage}: steps {start_step}→{total_steps}, "
                f"grad_accum={grad_accum}, lr={optimizer.param_groups[0]['lr']:.2e}")

    pbar = None
    try:
        from tqdm import tqdm
        pbar = tqdm(total=total_steps, desc=f"Stage {stage}", unit="step",
                    initial=start_step)
    except ImportError:
        pass

    optimizer.zero_grad()
    data_iter = iter(dataloader)

    while step < total_steps:
        # 获取下一个 batch
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        flux = batch["flux"].to(device)

        # 将图像映射到 [-1, 1]
        images = images * 2.0 - 1.0

        with autocast('cuda' if device == 'cuda' else 'cpu'):
            t = torch.randint(
                0, diffusion.num_timesteps, (images.shape[0],), device=device
            )
            noise = torch.randn_like(images)
            xt = diffusion.q_sample(images, t, noise)
            cond = model.encoder(flux)
            pred_noise = model.unet(xt, t, cond)

            # Masked MSE loss
            loss = F.mse_loss(pred_noise * masks, noise * masks)

            # ---- PINN 物理一致性损失（方案0，Stage 2+ 启用）----
            phys_loss = torch.zeros((), device=device)
            if stage >= 2 and args.phys_lambda > 0:
                # 权重线性 warmup（跨阶段全局步数）
                phys_w = args.phys_lambda * min(
                    1.0, step / max(1, args.phys_warmup_steps)
                )
                if phys_w > 0:
                    # 仅对低噪声步样本施加（大噪声时 predict_x0 不可靠）
                    sel = t < args.phys_t_thresh
                    if sel.any():
                        x0_pred = diffusion.predict_x0(
                            xt[sel], t[sel], pred_noise[sel],
                            clip_denoised=True,
                        ).float()  # fp32 保证物理算子数值稳定
                        phys_loss, _ = compute_phys_loss(
                            x0_pred,
                            masks[sel],
                            flux[sel],
                            tau=args.phys_tau,
                            sharpness=args.phys_sharpness,
                            coeff=args.phys_coeff,
                            q_eff=args.phys_q_eff,
                        )
                        loss = loss + phys_w * phys_loss

        # 梯度累积缩放
        loss = loss / grad_accum
        scaler.scale(loss).backward()

        total_loss += loss.item() * grad_accum
        total_phys += phys_loss.item()

        # 梯度累积步
        if (step + 1) % grad_accum == 0 or (step + 1 >= total_steps):
            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            ema.update()
            if scheduler is not None:
                scheduler.step()

        step += 1

        if pbar is not None:
            pbar.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")
            pbar.update(1)

        # --- 日志 ---
        if step % args.log_interval == 0:
            avg = total_loss / args.log_interval
            avg_phys = total_phys / args.log_interval
            gpu_mem = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"[S{stage}] step {step}/{total_steps} | "
                f"loss={avg:.6f} | phys={avg_phys:.4e} | lr={lr:.2e} | GPU={gpu_mem:.1f}GB"
            )
            if wandb_run is not None:
                wandb_run.log({
                    "train/loss": avg,
                    "train/phys_loss": avg_phys,
                    "train/lr": lr,
                    "train/step": step,
                    "train/stage": stage,
                })
            total_loss = 0.0
            total_phys = 0.0
            torch.cuda.reset_peak_memory_stats()

        # --- 保存 checkpoint ---
        if step % args.save_interval == 0:
            ema.apply()
            ckpt_path = os.path.join(
                args.output_dir, f"stage{stage}_step{step:06d}.pt"
            )
            torch.save({
                "step": step,
                "stage": stage,
                "model_state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "scaler": scaler.state_dict(),
                "ema": ema.state_dict(),
                "args": vars(args),
            }, ckpt_path)
            ema.restore()
            logger.info(f"  ✓ checkpoint → {os.path.basename(ckpt_path)}")

            # 只保留最近 5 个 checkpoint
            _cleanup_old_checkpoints(args.output_dir, keep=5)

        # --- 验证 ---
        if step % args.val_interval == 0:
            ema.apply()
            val_metrics = validate(model, diffusion, device, args, logger, val_loader)
            ema.restore()
            logger.info(
                f"  [Val] MAE={val_metrics['mae']:.4f}, "
                f"PSNR={val_metrics['psnr']:.2f} dB"
            )
            if wandb_run is not None:
                wandb_run.log({
                    "val/mae": val_metrics["mae"],
                    "val/psnr": val_metrics["psnr"],
                    "val/step": step,
                    "val/stage": stage,
                })

            # 保存最佳模型
            if val_metrics["psnr"] > best_val_psnr:
                best_val_psnr = val_metrics["psnr"]
                ema.apply()
                torch.save({
                    "step": step,
                    "stage": stage,
                    "model_state": model.state_dict(),
                    "best_psnr": best_val_psnr,
                    "args": vars(args),
                }, os.path.join(args.output_dir, f"stage{stage}_best.pt"))
                ema.restore()
                logger.info(f"  ★ 最佳模型 (PSNR={best_val_psnr:.2f} dB)")

    if pbar is not None:
        pbar.close()

    return step, best_val_psnr


def _cleanup_old_checkpoints(output_dir: str, keep: int = 5):
    """只保留最近 N 个 checkpoint。"""
    ckpts = sorted(
        [f for f in os.listdir(output_dir) if f.endswith(".pt") and "step" in f],
        key=lambda x: os.path.getmtime(os.path.join(output_dir, x)),
    )
    for f in ckpts[:-keep]:
        os.remove(os.path.join(output_dir, f))


# =====================================================================
# 阶段配置
# =====================================================================

STAGE_CONFIG = {
    1: {
        "name": "Stage 1: 冻结 UNet，训练 Cross-Attention + Fourier Encoder",
        "lr_factor": 1.0,
        "freeze_unet": True,
        "warmup_steps": 0,
    },
    2: {
        "name": "Stage 2: 继承 EMA 权重，解冻全部参数",
        "lr_factor": 0.5,
        "freeze_unet": False,
        "warmup_steps": 1000,
    },
    3: {
        "name": "Stage 3: 继承 EMA 权重，降噪精调",
        "lr_factor": 0.1,
        "freeze_unet": False,
        "warmup_steps": 0,
    },
}


# =====================================================================
# 主入口
# =====================================================================

def main():
    args = parse_args()
    args = load_config(args)

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    # 日志
    logger = setup_logging(args.output_dir)
    logger.info("=" * 60)
    logger.info("Solar Diffusion — 三阶段训练")
    logger.info(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"设备: {device}")

    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    logger.info("=" * 60)

    # WandB（可选）
    wandb_run = None
    '''
    if args.use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                config=vars(args),
                dir=args.output_dir,
            )
            logger.info("WandB 已启用")
        except ImportError:
            logger.warning("wandb 未安装，跳过。pip install wandb")
    '''
    
    # ==================== 数据集 ====================
    jsonl_path = os.path.join(
        args.dataset_root, "06_dataset_index", "dataset_index.jsonl"
    )
    image_root = os.path.join(args.dataset_root, "05_preprocessed_image")

    train_ds = SolarImageDataset(jsonl_path, image_root, split="train")
    val_ds = SolarImageDataset(jsonl_path, image_root, split="validate")
    logger.info(f"训练样本: {len(train_ds)}, 验证样本: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=True,
    )
    

    # ==================== 模型 ====================
    model = SolarDiffusionModel(
        flux_dim=args.flux_dim,
        cond_dim=args.cond_dim,
        unet_base_channels=args.unet_base_channels,
        num_timesteps=args.num_timesteps,
    ).to(device)

    diffusion = model.diffusion
    diffusion.to(device)

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"总参数: {total_p/1e6:.1f}M, 可训练: {trainable_p/1e6:.1f}M")

    ema = EMA(model, decay=args.ema_decay)
    scaler = GradScaler('cuda' if device == 'cuda' else 'cpu')

    # ==================== 断点续训 ====================
    start_stage = 1
    global_step = 0
    ckpt = None

    if args.resume:
        logger.info(f"从 checkpoint 恢复: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_stage = ckpt.get("stage", 1)
        global_step = ckpt.get("step", 0)
        logger.info(f"  恢复: stage={start_stage}, step={global_step}")

    if args.stage > 0:
        start_stage = args.stage
        global_step = 0

    # ==================== 执行各阶段 ====================
    stage_steps_map = {
        1: args.stage1_steps,
        2: args.stage2_steps,
        3: args.stage3_steps,
    }

    for stage in range(start_stage, 4):
        cfg = STAGE_CONFIG[stage]
        total_steps = stage_steps_map[stage]

        logger.info("")
        logger.info("=" * 60)
        logger.info(cfg["name"])
        logger.info(f"预计步数: {total_steps}, LR factor: {cfg['lr_factor']}")
        logger.info("=" * 60)

        # 冻结/解冻 UNet
        if cfg["freeze_unet"]:
            for name, param in model.named_parameters():
                if "unet" in name and "cross_attn" not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        else:
            for param in model.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"可训练参数: {trainable/1e6:.1f}M")

        # 优化器
        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr * cfg["lr_factor"],
            weight_decay=0.01,
            betas=(0.9, 0.999),
        )

        # 学习率调度
        if cfg["warmup_steps"] > 0:
            warmup = LinearLR(
                optimizer, start_factor=0.1, total_iters=cfg["warmup_steps"]
            )
            cosine = CosineAnnealingLR(
                optimizer, T_max=total_steps - cfg["warmup_steps"]
            )
            scheduler = SequentialLR(
                optimizer, [warmup, cosine], milestones=[cfg["warmup_steps"]]
            )
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

        # 如果从 checkpoint 恢复，加载优化器状态
        if args.resume and ckpt is not None and stage == start_stage:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                if ckpt.get("scheduler") and scheduler:
                    scheduler.load_state_dict(ckpt["scheduler"])
                scaler.load_state_dict(ckpt["scaler"])
                logger.info("  优化器/scheduler/scaler 状态已恢复")
            except Exception as e:
                logger.warning(f"  无法恢复优化器状态: {e}")

        # 训练
        final_step, best_psnr = train_stage(
            model, diffusion, train_loader, val_loader,
            optimizer, scheduler, scaler, ema, device,
            stage=stage,
            total_steps=total_steps,
            start_step=0,
            args=args,
            logger=logger,
            wandb_run=wandb_run,
        )

        # 保存阶段结束 checkpoint
        ema.apply()
        torch.save({
            "step": final_step,
            "stage": stage,
            "model_state": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict(),
            "ema": ema.state_dict(),
            "best_psnr": best_psnr,
            "args": vars(args),
        }, os.path.join(args.output_dir, f"stage{stage}_final.pt"))
        ema.restore()
        logger.info(f"Stage {stage} 完成 ✓ (best PSNR={best_psnr:.2f} dB)")

    logger.info("")
    logger.info("=" * 60)
    logger.info("全部训练完成！")
    logger.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    # Windows 多进程保护：避免子进程递归导入导致页面文件不足
    import multiprocessing
    multiprocessing.freeze_support()
    main()
