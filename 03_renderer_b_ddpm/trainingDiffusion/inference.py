"""
推理/采样脚本 — 从光变曲线重建太阳图像
=========================================
加载训练好的 checkpoint，通过 DDIM/DDPM 迭代去噪生成太阳光球图像。

用法:
  python inference.py                                         \
    --checkpoint checkpoints/stage3_final.pt                  \
    --dataset_root f:/project_2026/solar_lightcurve_dataset_2 \
    --output_dir ./generated_images                           \
    --num_samples 16 --ddim_steps 50
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import SolarImageDataset
from model import SolarDiffusionModel


def parse_args():
    p = argparse.ArgumentParser(description="Solar Diffusion — Inference")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--dataset_root", type=str,
                   default=r"f:\project_2026\solar_lightcurve_dataset_2")
    p.add_argument("--output_dir", type=str,
                   default=r"f:\project_2026\training\generated")
    p.add_argument("--num_samples", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--cond_dim", type=int, default=512)
    p.add_argument("--flux_dim", type=int, default=32,
                   help="光变曲线窗口长度 (数据集2为32, 对应32天物理跨度)")
    p.add_argument("--unet_base_channels", type=int, default=64)
    p.add_argument("--num_timesteps", type=int, default=1000)
    p.add_argument("--ddim_steps", type=int, default=50,
                   help="DDIM 采样步数（50=快速, 0=使用完整DDPM）")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def generate(
    model: SolarDiffusionModel,
    flux: torch.Tensor,
    image_size: int = 512,
    ddim_steps: int = 50,
) -> torch.Tensor:
    """
    从光变曲线生成图像。
    flux: [B, flux_dim] (数据集2为32)
    返回: [B, 1, H, W] 值域 [-1, 1]
    """
    diffusion = model.diffusion
    device = flux.device
    B = flux.shape[0]

    cond = model.encoder(flux)
    x = torch.randn(B, 1, image_size, image_size, device=device)

    if ddim_steps > 0:
        # DDIM 快速采样
        timesteps = torch.linspace(
            diffusion.num_timesteps - 1, 0, ddim_steps, device=device
        ).long()
        timesteps_prev = torch.cat(
            [timesteps[1:], torch.tensor([-1], device=device)]
        )
        timesteps_prev = torch.clamp(timesteps_prev, min=0)

        for i in tqdm(range(ddim_steps), desc="DDIM Sampling", total=ddim_steps):
            t_batch = torch.full((B,), timesteps[i], device=device, dtype=torch.long)
            t_prev_batch = torch.full((B,), timesteps_prev[i], device=device, dtype=torch.long)
            x = diffusion.ddim_sample(model.unet, x, t_batch, cond, t_prev_batch, eta=0.0)
    else:
        # 完整 DDPM 采样
        for t in tqdm(reversed(range(diffusion.num_timesteps)),
                      desc="DDPM Sampling", total=diffusion.num_timesteps):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            x = diffusion.p_sample(model.unet, x, t_batch, cond)

    return torch.clamp(x, -1, 1)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # ==================== 加载模型 ====================
    model = SolarDiffusionModel(
        flux_dim=args.flux_dim,
        cond_dim=args.cond_dim,
        unet_base_channels=args.unet_base_channels,
        num_timesteps=args.num_timesteps,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"已加载 checkpoint: {args.checkpoint}")
    print(f"  训练步数: {ckpt.get('step', 'N/A')}, Stage: {ckpt.get('stage', 'N/A')}")
    print(f"  DDIM 步数: {args.ddim_steps}" if args.ddim_steps > 0 else "  完整 DDPM 采样")

    # ==================== 数据集（取 val 集样本） ====================
    jsonl_path = os.path.join(
        args.dataset_root, "06_dataset_index", "dataset_index.jsonl"
    )
    image_root = os.path.join(args.dataset_root, "05_preprocessed_image")

    val_ds = SolarImageDataset(jsonl_path, image_root, split="validate")
    print(f"验证集样本: {len(val_ds)}")

    # 取前 num_samples 个
    indices = range(min(args.num_samples, len(val_ds)))
    flux_list, image_list, mask_list, sample_ids = [], [], [], []

    for idx in indices:
        batch = val_ds[idx]
        flux_list.append(batch["flux"])
        image_list.append(batch["image"])
        mask_list.append(batch["mask"])
        sample_ids.append(val_ds.samples[idx].get("sample_id", f"sample_{idx:04d}"))

    # ==================== 生成 ====================
    print(f"生成 {len(flux_list)} 张图像...")

    all_generated = []
    for i in range(0, len(flux_list), args.batch_size):
        flux_batch = torch.stack(flux_list[i: i + args.batch_size]).to(device)
        gen = generate(
            model, flux_batch,
            image_size=512,
            ddim_steps=args.ddim_steps,
        )
        all_generated.append(gen.cpu())

    all_generated = torch.cat(all_generated, dim=0)  # [N, 1, H, W]
    all_generated = (all_generated + 1.0) / 2.0       # [-1,1] → [0,1]
    all_generated = torch.clamp(all_generated, 0, 1)

    # ==================== 保存 ====================
    print(f"保存到 {args.output_dir} ...")

    for i in range(all_generated.shape[0]):
        img = all_generated[i, 0].numpy()  # (H, W)
        sid = sample_ids[i]
        np.save(os.path.join(args.output_dir, f"{sid}_gen.npy"), img)

    # 同时保存一个汇总 .npz
    np.savez_compressed(
        os.path.join(args.output_dir, "generated.npz"),
        images=all_generated[:, 0].numpy(),
        sample_ids=np.array(sample_ids),
    )

    # ==================== 快速评估 ====================
    print("\n--- 快速评估 (生成 vs 真实) ---")
    for i in range(min(5, all_generated.shape[0])):
        gen = all_generated[i, 0]
        real = image_list[i].squeeze(0)
        msk = mask_list[i].squeeze(0).bool()

        gen_valid = gen[msk]
        real_valid = real[msk]

        if gen_valid.numel() > 0:
            mae = (gen_valid - real_valid).abs().mean().item()
            mse = ((gen_valid - real_valid) ** 2).mean().item()
            data_range = real_valid.max() - real_valid.min()
            if data_range < 1e-8:
                data_range = 1.0
            psnr = 20 * np.log10(data_range) - 10 * np.log10(max(mse, 1e-12))
            print(f"  {sample_ids[i]}: MAE={mae:.4f}, PSNR={psnr:.2f} dB")

    print(f"\n完成。图像已保存到 {args.output_dir}")


if __name__ == "__main__":
    main()
