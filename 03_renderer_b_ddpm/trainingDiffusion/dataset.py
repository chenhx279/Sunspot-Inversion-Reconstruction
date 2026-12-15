"""
数据集加载器 — 从 JSONL 索引懒加载 .npy 太阳图像与光变曲线
============================================================
每个样本: (flux_window[32], image[512×512], mask[512×512])
数据集2: 帧间24h采样, 窗口32 = 32天物理跨度
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class SolarImageDataset(Dataset):
    """读取 dataset_index.jsonl，按需加载 .npy 图像，不做文件复制。"""

    def __init__(self, jsonl_path: str, image_root: str, split: str = "train"):
        self.image_root = Path(image_root)
        self.samples = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec["split"] == split:
                    self.samples.append(rec)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]

        # ---------- 图像 & 掩膜 ----------
        img = np.load(self.image_root / rec["image_path"]).astype(np.float32)
        msk = np.load(self.image_root / rec["mask_path"])   # bool: True=无效

        # NaN → 0（扩散模型需要干净输入，loss 由 mask 屏蔽）
        img = np.nan_to_num(img, nan=0.0)

        # ---------- 光变曲线 ----------
        flux = np.array(rec["flux_window"], dtype=np.float32)  # (32,)

        # ---------- 转 tensor ----------
        return {
            "image": torch.from_numpy(img).unsqueeze(0),       # (1, H, W)
            "mask":  torch.from_numpy(~msk).unsqueeze(0).float(),  # (1, H, W), 1=有效
            "flux":  torch.from_numpy(flux),                    # (32,)
        }
