太阳光球图像条件扩散模型训练方案设计报告

> **—— 基于 Fourier Encoder + Conditional U-Net 的三阶段训练策略**

---

## 1. 项目背景与目标

本项目以 **SDO/HMI** 白光连续谱强度图像为数据源，探索利用扩散生成模型从一维光变曲线（集成通量时间序列）重建二维太阳光球图像的可行性。核心思想受 **Open-Sora 2.0** 架构启发：将原模型的文本编码器替换为**傅里叶特征编码器（Fourier Encoder）**，将文本条件替换为光变曲线条件，实现"光变曲线 → 太阳图像"的条件生成。

**目标任务**：给定一段长度为 $N=32$ 的标准化光变曲线窗口 $\mathbf{f} \in \mathbb{R}^{32}$，生成对应时刻的太阳光球连续谱强度图像 $\mathbf{I} \in \mathbb{R}^{512 \times 512}$。

**数据概况**：

|  分段  |   年份   |   活动周相位   | 原始文件 | 通过帧数 | 数据集划分 |
| :-----: | :-------: | :-------------: | :------: | :------: | :--------: |
| 01_data |   2013   |   第24周峰年   |   268   |   263   |   训练集   |
| 02_data |   2015   |  第24周下降期  |   251   |   241   |   训练集   |
| 03_data | 2019-2020 | 第24/25周极小期 |   249   |   241   |   训练集   |
| 04_data |   2023   |  第25周上升期  |   266   |   260   |   训练集   |
| 05_data |   2026   |   第25周峰年   |   242   |   232   |   验证集   |

SDO/HMI 720s 采样连续谱图像（4096×4096，0.504角秒/像素），经像素级坏点剔除、日面裁切、缩放到 512×512 并归一化至 $[0,1]$ 后，以滑动窗口 $N=32$ 构建训练数据对。

| 数据集         | 样本数         |
| -------------- | -------------- |
| 训练集         | 881            |
| 验证集         | 201            |
| **合计** | **1082** |

---

## 2. 模型架构设计

### 2.1 总体架构

```
光变曲线 [B, 32]  →  FourierEncoder  →  cond [B, 512]
                                                    ↓
噪声图像 [B, 1, 512, 512]  →  ConditionalUNet  →  预测噪声 [B, 1, 512, 512]
                                    ↑
                            时间步 t [B]
```

模型由三大核心组件构成：

| 组件                        | 功能                               |
| --------------------------- | ---------------------------------- |
| **FourierEncoder**    | 光变曲线 → 条件嵌入向量           |
| **ConditionalUNet**   | 带 Cross-Attention 的 U-Net 去噪器 |
| **GaussianDiffusion** | DDPM 噪声调度 + DDIM/DDPM 双模采样 |

顶层由 `SolarDiffusionModel` 统一包装。

### 2.2 Fourier Encoder（条件编码器）

将 32 点一维光变曲线 $\mathbf{f} \in \mathbb{R}^{B \times 32}$ 映射为 $D=512$ 维条件嵌入，注入 U-Net 的 Cross-Attention 层。

编码过程分为两步：

1. **傅里叶特征映射（Fourier Feature Mapping）**

   参考 Tancik 等（NeurIPS 2020），使用固定的随机高斯矩阵 $\mathbf{B} \in \mathbb{R}^{64 \times 1}$（从 $\mathcal{N}(0, 10^2)$ 采样）对每个输入值计算正弦和余弦投影：

   $$
   \gamma(v) = [\sin(v \cdot b_1), \cos(v \cdot b_1), \ldots, \sin(v \cdot b_{64}), \cos(v \cdot b_{64})]
   $$

   输出维度：$32 \times 64 \times 2 = 4096$。
2. **MLP 投影**

   `4096 → 256 → 256 → 512`，含 SiLU 激活和 LayerNorm。

### 2.3 Conditional U-Net（去噪网络）

| 参数              | 值              |
| ----------------- | --------------- |
| 输入通道          | 1（灰度图）     |
| base_channels     | 64              |
| channel_mult      | (1, 2, 4, 8, 8) |
| 下采样层级        | 5 级            |
| Bottleneck 分辨率 | 16×16          |
| 时间嵌入维度      | 256             |
| Dropout           | 0.1             |

**关键组件：**

- **ResBlock**：GroupNorm → SiLU → Conv2d → 时间嵌入调制 → Conv2d，带残差连接和 Dropout。
- **CrossAttentionBlock**（Bottleneck 处，通道数 512，$16\times16=256$ tokens）：
  - Self-Attention（空间自注意力，4 heads）
  - Cross-Attention（条件嵌入作为 Key/Value）
  - FFN（Linear → SiLU → Linear）
  - 使用 LayerNorm + 残差连接

### 2.4 Gaussian Diffusion（扩散调度器）

| 参数           | 值                                                    |
| -------------- | ----------------------------------------------------- |
| 总步数$T$    | 1000                                                  |
| $\beta$ 调度 | 线性，$[10^{-4}, 0.02]$                             |
| 预计算系数     | $\alpha_t$, $\bar{\alpha}_t$, posterior 均值/方差 |

**两种采样模式：**

| 模式 | 步数               | 特点                                                 |
| ---- | ------------------ | ---------------------------------------------------- |
| DDPM | 1000 步            | 完整迭代，保真度最高，速度慢                         |
| DDIM | 可配置（如 50 步） | 跳跃采样，$\eta=0$ 确定性 / $\eta=1$ 退化为 DDPM |

训练阶段使用 DDPM 前向扩散 + 反向预测噪声。验证和推理阶段默认使用 50 步 DDIM 快速采样。

### 2.5 模型规模

| 组件                        | 参数量           |
| --------------------------- | ---------------- |
| FourierEncoder              | 1.2 M            |
| ConditionalUNet             | 66.5 M           |
| — 其中 CrossAttentionBlock | 3.4 M            |
| **总计**              | **67.7 M** |

---

## 3. 三阶段训练策略

> 对齐 PPT Slide 8 方案：Stage 1 预训练编码器 → Stage 2 全参数优化 → Stage 3 降噪精调

### 3.1 Stage 1：条件编码器预训练

- **目标**：让随机初始化的 FourierEncoder 和 CrossAttentionBlock 学会从光变曲线提取有意义的条件信号
- **策略**：冻结 U-Net 除 CrossAttentionBlock 外的所有参数
- **可训练参数**：~4.6 M（占总参数 6.8%）
- **学习率**：$1 \times 10^{-4}$，Cosine 退火
- **步数**：2,000 steps
- **预计耗时**：~1.5 h @ A100 (batch=4)

### 3.2 Stage 2：全参数联合优化

- **目标**：解冻全部参数，让 U-Net 学习去噪能力
- **策略**：继承 Stage 1 的 EMA 权重，解冻所有参数
- **学习率**：$5 \times 10^{-5}$（Stage 1 的 0.5 倍）
- **Warmup**：前 1,000 步线性 warm-up（start_factor=0.1）
- **步数**：30,000 steps
- **预计耗时**：~21.5 h @ A100

### 3.3 Stage 3：降噪精调

- **目标**：以极低学习率精调模型，进一步提升图像质量
- **策略**：继承 Stage 2 的 EMA 权重，全参数训练
- **学习率**：$1 \times 10^{-5}$（基础学习率的 0.1 倍），Cosine 退火
- **步数**：40,000 steps
- **预计耗时**：~28 h @ A100

### 3.4 阶段配置汇总

|                 |      Stage 1      |  Stage 2  | Stage 3 |
| --------------- | :----------------: | :--------: | :-----: |
| 冻结 UNet       | ✅（除 CrossAttn） |     ❌     |   ❌   |
| LR factor       |        1.0        |    0.5    |   0.1   |
| Warmup          |         无         | 1000 steps |   无   |
| 训练步数        |       2,000       |   30,000   | 40,000 |
| 预计耗时 (A100) |       1.5 h       |   21.5 h   |  28 h  |

---

## 4. 损失函数与评估指标

### 4.1 Masked MSE Loss

训练时使用带掩膜的均方误差损失，仅计算太阳日面有效像素：

$$
\mathcal{L} = \frac{1}{|\mathcal{M}|} \sum_{(i,j) \in \mathcal{M}} (\hat{\boldsymbol{\epsilon}}_{i,j} - \boldsymbol{\epsilon}_{i,j})^2
$$

- $\mathcal{M}$：有效像素掩膜（日面内）
- $\hat{\boldsymbol{\epsilon}}$：模型预测噪声
- $\boldsymbol{\epsilon}$：真实添加的噪声

掩膜排除了日面外背景和 NaN 像素对损失的贡献。

### 4.2 评估指标

**MAE（平均绝对误差）**：

$$
\text{MAE} = \frac{1}{|\mathcal{M}|} \sum_{(i,j) \in \mathcal{M}} |\hat{\mathbf{I}}_{i,j} - \mathbf{I}_{i,j}|
$$

**PSNR（峰值信噪比）**：

$$
\text{PSNR} = 20\log_{10}(\text{range}) - 10\log_{10}(\text{MSE})
$$

> PPT Slide 10：PSNR 在 10–20 dB 之间即可识别部分原始结构。

---

## 5. 关键技术实现

### 5.1 混合精度训练（AMP）

使用 PyTorch 的自动混合精度（`torch.amp`），FP16 执行前向/反向传播，FP32 存储权重。配合 GradScaler 防止小梯度下溢。

### 5.2 EMA 权重平滑

对训练中的模型参数维护指数移动平均（decay=0.9999），验证和 checkpoint 保存时使用 EMA 权重，显著提升采样质量和训练稳定性。

### 5.3 梯度累积

支持 `--grad_accum_steps` 参数。当显存不足时，可通过累积多个 mini-batch 的梯度来模拟更大的有效 batch_size。

> 例：`--batch_size 1 --grad_accum_steps 4` 等效于 batch_size=4

### 5.4 梯度裁剪

`clip_grad_norm_` 限制梯度范数 ≤ 1.0，防止训练不稳定。

### 5.5 断点续训

Checkpoint 保存完整训练状态（模型权重、EMA 阴影、优化器、scheduler、scaler），支持 `--resume` 从任意中断点恢复。

### 5.6 DDIM 快速验证

验证阶段不运行完整 1000 步 DDPM，改用 50 步 DDIM（η=0，确定性模式）快速评估 MAE/PSNR，大幅减少验证耗时。

### 5.7 日志与监控

| 方式   | 说明                                   |
| ------ | -------------------------------------- |
| 控制台 | 实时输出 loss、学习率、GPU 显存占用    |
| 文件   | `training.log` 记录完整训练历史      |
| WandB  | 可选集成，`--use_wandb` 启用实验跟踪 |

### 5.8 Checkpoint 管理

- 每 2,000 步保存一次 checkpoint
- 自动清理，只保留最近 5 个
- 每阶段跟踪验证集最佳 PSNR，单独保存最佳模型

---

## 6. 推理流程

### 6.1 采样过程

输入光变曲线 $\mathbf{f} \in \mathbb{R}^{32}$，输出重建图像 $\hat{\mathbf{I}} \in \mathbb{R}^{512 \times 512}$：

1. FourierEncoder 编码：$\mathbf{f} \to \mathbf{c} \in \mathbb{R}^{512}$
2. 采样初始噪声：$\mathbf{x}_T \sim \mathcal{N}(0, \mathbf{I})$
3. 以 $\mathbf{c}$ 为条件，DDIM/DDPM 逐步去噪（50 或 1000 步）
4. 映射回 $[0,1]$：$\hat{\mathbf{I}} = (\mathbf{x}_0 + 1) / 2$

### 6.2 输出

- 逐帧 `.npy` 文件
- 汇总 `.npz` 压缩包
- 控制台输出每帧 MAE / PSNR

---

## 7. 超参数配置

为适配不同硬件环境，提供三套预置配置：

| 参数               |    config_a100    |   config_default   |  config_small_gpu  |
| ------------------ | :----------------: | :----------------: | :----------------: |
| 适用显存           |      ≥ 40 GB      |     16–24 GB     |      8–12 GB      |
| batch_size         |         8         |         4         |         1         |
| grad_accum_steps   |         1         |         1         |         4         |
| 有效 batch_size    |         8         |         4         |         4         |
| lr                 | $2\times10^{-4}$ | $1\times10^{-4}$ | $5\times10^{-5}$ |
| cond_dim           |        512        |        512        |        256        |
| unet_base_channels |         64         |         64         |         32         |
| 参数量             |       67.7 M       |       67.7 M       |       18.5 M       |

所有配置均支持通过 JSON 文件覆盖默认值，命令行参数优先级高于配置文件。

---

## 8. 文件结构

```
training/
├── train.py                  # 三阶段训练主脚本
├── model.py                  # 模型定义（U-Net + Diffusion）
├── fourier_encoder.py        # Fourier Encoder 编码器
├── dataset.py                # 数据集加载器
├── inference.py              # 推理/采样脚本
├── run_train.ps1             # Windows 自动启动脚本
├── config_default.json       # 默认配置
├── config_a100.json          # 大显存配置
├── config_small_gpu.json     # 小显存配置
├── test_imports.py           # 导入验证
├── test_model_quick.py       # 模型前向测试
├── test_dataset.py           # 数据集加载测试
├── checkpoints/              # 模型输出目录
└── generated/                # 推理输出目录
```

---

## 9. 使用说明

### 9.1 环境要求

- Python ≥ 3.10
- PyTorch ≥ 2.0 + CUDA 12.x
- NumPy, tqdm（可选：wandb）

### 9.2 训练启动

> 以下命令在 `project_2026` 根目录下运行。

```bash
# 方式 1：小显存 GPU（RTX 4060 8GB 推荐）
python training/train.py --config training/config_small_gpu.json

# 方式 2：默认配置（batch_size=4, ~16GB 显存）
python training/train.py --config training/config_default.json

# 方式 3：A100/4090 大显存
python training/train.py --config training/config_a100.json

# 方式 4：命令行覆盖参数
python training/train.py --config training/config_default.json --batch_size 6 --lr 0.0002

# 方式 5：断点续训
python training/train.py --resume training/checkpoints/stage2_step005000.pt
```

### 9.3 快速验证（10 步试跑）

```bash
python training/train.py --config training/config_default.json --stage 1 --stage1_steps 10 --log_interval 5
```

### 9.4 推理启动

```bash
python training/inference.py \
    --checkpoint training/checkpoints/stage3_final.pt \
    --num_samples 16 \
    --ddim_steps 50
```

---

## 10. 已知问题与注意事项

### 10.1 Windows 多进程问题

使用 `num_workers > 0` 时可能触发 **WinError 1455**（页面文件太小）：

| 方案 | 操作                                    |
| ---- | --------------------------------------- |
| 临时 | `--num_workers 0`（数据在主进程加载） |
| 根本 | 增大 Windows 虚拟内存至 16 GB 以上      |
| 替代 | 在 Linux 云服务器上运行                 |

### 10.2 显存不足（OOM）

按优先级尝试：

1. 减小 batch_size + 启用梯度累积：`--batch_size 1 --grad_accum_steps 4`
2. 使用小模型配置：`--config config_small_gpu.json`（18.5M 参数）

### 10.3 云算力部署

- vGPU-32GB / A100 均可满足需求
- 上传 `training/` 及数据集 `05_preprocessed_image/` + `06_dataset_index/`
- 通过 `--dataset_root` 指定云上数据路径
