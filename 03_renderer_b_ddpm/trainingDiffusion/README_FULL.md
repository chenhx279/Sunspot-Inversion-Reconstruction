# training/ 训练代码说明文档

> 项目：太阳光变曲线 → 太阳光球图像重建（条件扩散模型）
> 数据集：`solar_lightcurve_dataset_2`（24h 采样，窗口 N=32，训练 2718 / 验证 322）
> 配套文档：`training_design_report.md`（模型架构与训练策略的设计报告）

---

## 1. 文件结构

```
training/
├── train.py                  # 三阶段训练主脚本（入口）
├── model.py                  # 模型定义（FourierEncoder + ConditionalUNet + GaussianDiffusion）
├── fourier_encoder.py        # Fourier Encoder 条件编码器
├── dataset.py                # 数据集加载器（懒加载 .npy）
├── inference.py              # 推理 / 采样脚本
├── physics.py                # ⭐ PINN 物理约束算子（黑子→光度欠缺，方案 0）
├── run_train.ps1             # Windows 一键启动脚本
├── config_default.json       # 默认配置（batch=4，16–24GB 显存）
├── config_a100.json          # 5090-32GB 适配配置（batch=8，缩短版步数）
├── config_small_gpu.json     # 小显存配置（batch=1 + accum=8，8GB 可用）
├── config_rtx5090.json       # Linux 云服务器 5090 配置（完整步数 + bf16）
├── training_design_report.md # 设计报告（架构 / 三阶段策略 / 评估）
├── checkpoints/              # 训练输出（checkpoint、best、training.log）
├── checkpoints_old_dataset1/ # 旧数据集1 checkpoint 归档（32 维 flux，勿用）
└── generated/                # 推理输出目录（可选）
```

---

## 2. 模块说明

### 2.1 `model.py` — 模型定义

| 组件 | 说明 |
| --- | --- |
| `SinusoidalTimeEmbedding` | 扩散时间步正弦位置嵌入 |
| `CrossAttentionBlock` | 自注意力 + 交叉注意力（光变曲线条件作 K/V）+ FFN，注入 U-Net bottleneck |
| `ResBlock` | 残差块 + 时间嵌入调制（GroupNorm→SiLU→Conv→时间调制→Conv） |
| `ConditionalUNet` | 输入 1 通道灰度图，base=64，channel_mult=(1,2,4,8,8)，bottleneck 16×16 |
| `GaussianDiffusion` | T=1000 线性 β 调度；`q_sample` 前向加噪、`predict_x0` 从噪声还原、DDPM/DDIM 双模采样 |

**关键方法（物理约束用到）**：
- `diffusion.q_sample(x0, t, noise)` → 前向扩散加噪
- `diffusion.predict_x0(xt, t, pred_noise, clip_denoised=True)` → 由预测噪声还原干净图像 x0（训练中供物理损失使用）
- `diffusion.ddim_sample_loop(...)` → 50 步 DDIM 确定性采样（验证/推理默认）

**已知 bug 修复（2026-08-07）**：`_gather` 原实现 `.to(t.dtype)` 在 t 为 int64 时会把 float32 系数截断成 0/1，破坏全部扩散数值；已改为 `.long()` 索引 + `.float()` 返回。⚠️ 旧 checkpoint 均在该 bug 下训练/采样，新代码下需重新评估。

### 2.2 `fourier_encoder.py` — 条件编码器

- 输入：光变曲线窗口 `[B, flux_dim]`（dataset_2 为 32）
- 固定随机高斯矩阵 → sin/cos 傅里叶特征映射（32×64×2 = 4096 维）→ MLP → 条件嵌入 `[B, cond_dim=512]`
- 参考 Tancik et al. NeurIPS 2020（NeRF 傅里叶特征）

### 2.3 `dataset.py` — 数据集加载

- 读取 `06_dataset_index/dataset_index.jsonl`，按 `split`（train/validate）筛选
- 每个样本：`image` (1,512,512) ∈ [0,1]（固定物理范围映射 DN/s÷1.5）、`mask` (1,512,512) 1=有效像素、`flux` (32,) z-score 光变曲线窗口
- **时间对应关系：图像对应 flux 窗口最后一帧**（`flux_T_REC[-1] == target_T_REC`）——物理约束目标取 `flux[:, -1]`
- 图像 NaN 用 `nan_to_num` 置 0，损失由 mask 屏蔽

### 2.4 `physics.py` — ⭐ PINN 物理约束（方案 0，2026-08-07 新增）

**物理模型**（Foukal & Lean 2003）：黑子造成光度欠缺

$$\Delta F/F = -\sum_i q_i\, A_i / A_\odot,\qquad q_{\text{umbra}}\approx-0.67,\ q_{\text{penumbra}}\approx-0.16$$

**设计思路**（Raissi et al. 2019 PINN 软约束）：在 masked-MSE 噪声损失后追加一致性项，物理以软约束 + 权重调度介入，不改变主干 DDPM 优化动力学。

| 函数 | 作用 |
| --- | --- |
| `soft_spot_area(img01, mask, tau, sharpness)` | sigmoid 软掩膜提取黑子面积占日面比例（可微） |
| `deficit_from_flux(flux, coeff)` | 由 flux 窗口末帧推导目标欠缺度 `softplus(-coeff·z)` |
| `calibrate_spot_flux_coeff(flux, area_frac)` | 离线最小二乘标定「flux z-score → 物理欠缺」线性系数 |
| `compute_phys_loss(x0, mask, flux, ...)` | 组合上述，输出 z-score 归一化后的 MSE 一致性损失 + 诊断 dict |

> 因为 flux 是 z-score 标准化（绝对亮度被抹掉），物理约束采用**形状/相对一致性**（batch 内 z-score 后 MSE），而非绝对量残差。

### 2.5 `inference.py` — 推理

从 checkpoint 加载模型，用 50 步 DDIM 采样生成图像。

```bash
python inference.py --checkpoint checkpoints/stage3_best.pt --num_samples 16 --ddim_steps 50
```

---

## 3. 训练启动

### 3.1 快速开始

```powershell
# 方式 1：5090-32GB / 4090-24GB（config_a100.json 为缩短步数版）
python train.py --config config_a100.json

# 方式 2：默认配置（batch=4，16–24GB）
python train.py --config config_default.json

# 方式 3：小显存（batch=1 + 累积 8，8GB）
python train.py --config config_small_gpu.json

# 方式 4：Linux 云服务器（完整三阶段 + bf16，需改 dataset_root）
python train.py --config config_rtx5090.json

# 方式 5：命令行覆盖
python train.py --config config_default.json --batch_size 6 --lr 0.0002

# 方式 6：断点续训
python train.py --resume checkpoints/stage2_step005000.pt

# 方式 7：10 步冒烟测试
python train.py --config config_default.json --stage 1 --stage1_steps 10 --log_interval 5
```

### 3.2 启用 / 配置 PINN 物理约束

物理项**默认开启**（Stage 2 起生效，Stage 1 禁用），主要参数：

```powershell
python train.py --config config_a100.json `
    --phys_lambda 0.1          # 物理损失权重（0 = 关闭）
    --phys_warmup_steps 2000   # 权重线性 warmup 步数
    --phys_t_thresh 500        # 仅 t<500 的低噪声步激活（大噪声 predict_x0 不可靠）
    --phys_tau 0.40            # 黑子强度阈值（低于判为黑子）
    --phys_sharpness 8.0       # 软掩膜 sigmoid 锐度
    --phys_coeff 1.0           # deficit_from_flux softplus 斜率
    --phys_q_eff 0.3           # 本影/半影加权有效系数
```

日志与 wandb 中可观察 `train/phys_loss`（物理项数值）与 `train/loss`（总损失）。

### 3.3 三阶段策略（STAGE_CONFIG）

| | Stage 1 预训练 | Stage 2 优化 | Stage 3 降噪精调 |
| --- | --- | --- | --- |
| train.py 实际 | 全参数预热（`freeze_unet=False`） | 继承 EMA，LR×0.5，warmup 1000 | 继承 EMA，LR×0.1 |
| 步数（default） | 2,000 | 30,000 | 40,000 |
| 步数（a100/5090） | 1,000 | 15,000 | 20,000 |
| PINN 物理项 | ❌ 禁用 | ✅ 启用 | ✅ 启用 |

> ⚠️ `STAGE_CONFIG[1]` 实际为 `freeze_unet=False`（全参数预热），与头部注释/设计报告的"冻结 UNet"描述不一致——修改时注意。

---

## 4. 完整参数表（train.py）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--dataset_root` | `f:/project_2026/solar_lightcurve_dataset_2` | 数据集根目录 |
| `--config` | None | JSON 配置路径（命令行参数优先） |
| `--image_size` | 512 | 图像尺寸 |
| `--batch_size` | 4 | 批大小 |
| `--lr` | 1e-4 | 学习率 |
| `--cond_dim` | 512 | 条件嵌入维度 |
| `--flux_dim` | 32 | 光变曲线窗口长度（⚠️ 与索引必须一致） |
| `--unet_base_channels` | 64 | U-Net 基础通道数 |
| `--num_timesteps` | 1000 | 扩散总步数 |
| `--ema_decay` | 0.9999 | EMA 衰减 |
| `--output_dir` | `training/checkpoints` | checkpoint 输出目录 |
| `--num_workers` | 4 | 数据加载线程（Windows 建议 0） |
| `--seed` | 42 | 随机种子 |
| `--grad_accum_steps` | 1 | 梯度累积 |
| `--max_grad_norm` | 1.0 | 梯度裁剪阈值 |
| `--log_interval` | 50 | 日志间隔 |
| `--save_interval` | 2000 | checkpoint 保存间隔（保留最近 5 个） |
| `--val_interval` | 500 | 验证间隔 |
| `--val_ddim_steps` | 50 | 验证 DDIM 步数 |
| `--use_wandb` | False | 启用 wandb |
| `--resume` | None | 断点续训路径 |
| `--stage` | 0 | 起始阶段（0=全部） |
| `--stage1/2/3_steps` | 2000/30000/40000 | 各阶段步数 |
| **`--phys_lambda`** | **0.1** | **物理损失权重（0=关闭）** |
| **`--phys_warmup_steps`** | **2000** | **物理权重 warmup 步数** |
| **`--phys_t_thresh`** | **500** | **物理项激活的噪声上限 t** |
| **`--phys_tau`** | **0.40** | **黑子强度阈值** |
| **`--phys_sharpness`** | **8.0** | **软掩膜锐度** |
| **`--phys_coeff`** | **1.0** | **deficit_from_flux 斜率** |
| **`--phys_q_eff`** | **0.3** | **本影/半影加权系数** |

**粗体 = PINN 物理约束新增参数。**

---

## 5. 配置文件对比

| 配置 | 适用 | batch | grad_accum | 有效 batch | 步数(S1/S2/S3) | AMP |
| --- | --- | --- | --- | --- | --- | --- |
| `config_default.json` | 16–24GB | 4 | 1 | 4 | 2000/30000/40000 | fp16 |
| `config_a100.json` | 5090-32GB / 4090-24GB | 8 | 1 | 8 | **1000/15000/20000** | fp16 |
| `config_small_gpu.json` | 8GB | 1 | 8 | 8 | 2000/30000/40000 | fp16 |
| `config_rtx5090.json` | Linux 云 5090 | 8 | 1 | 8 | 2000/15000/15000 | **bf16(auto)** |

> `config_a100.json` 实为 **5090-32GB 缩短步数版**（快速出结果）；完整步数用 `config_rtx5090.json`（Linux）。`config_rtx5090.json` 的 `dataset_root` 需改为云上实际路径。

---

## 6. 输出与日志

- **checkpoint**：`checkpoints/stage{N}_step{M:06d}.pt`（含 model/EMA/optimizer/scheduler/scaler，完整支持 `--resume`）；每 2000 步保存，自动清理至最近 5 个
- **最佳模型**：`checkpoints/stage{N}_best.pt`（按验证 PSNR 保存 EMA 权重）
- **训练日志**：`checkpoints/training.log`
- **日志字段**：`loss`（总）、`phys_loss`（物理项）、`lr`、GPU 显存；验证输出 MAE / PSNR

---

## 7. 已知问题与注意事项

1. **旧 checkpoint 不兼容**：dataset_1（flux_dim=32）的 checkpoint 无法加载，已归档至 `checkpoints_old_dataset1/`；且其训练/采样基于已修复的 `_gather` bug，行为需重新评估
2. **Windows 多进程**：`num_workers > 0` 可能触发 WinError 1455 → 用 `--num_workers 0` 或增大虚拟内存
3. **OOM 处理**：减 batch + 梯度累积 → 换 `config_small_gpu.json`
4. **修改 flux 窗口必须同步**：`train.py`/`inference.py` 的 `--flux_dim`、`fourier_encoder.py` 的 `input_dim`、`model.py` 的 `flux_dim`、索引 `window_size` 四处一致（当前为 32）
5. **物理约束超参**：`tau` 需与图像归一化匹配（图像 ∈[0,1]，DN/s÷1.5；光球典型 ~0.5–0.7）；若物理项数值量级异常，先观察 `train/phys_loss` 与 `phys_*` 默认值
