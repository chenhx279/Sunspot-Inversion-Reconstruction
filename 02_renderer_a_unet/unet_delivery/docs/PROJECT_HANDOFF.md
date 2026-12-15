# 交接文档（训练完成后 · 权威版）

> **读者**：把这批文件搬到别处后，接手本项目的 AI 助手或开发者。
> **状态**：三阶段训练已全部完成，评估与图表已生成，结论已收敛。
> **最后更新**：2026-11-19
> **本文档优先于** `HANDOFF.md` 与 `PROJECT_STATUS.md` —— 那两份是**训练前**写的，里面
> 所有「尚未训练」「等待开训」的表述都已过期，但它们的**环境搭建细节仍然有效**。

---

## 0. 30 秒速览

| 项 | 值 |
|---|---|
| 任务 | 从**白光光变曲线 + 黑子参数**重建**太阳光球图像** |
| 模型 | `Sunspot_STDiT3-XL/2`，1.204 B 参数（日志按 1024 进制显示为 "1.12 B"） |
| 条件 | `[16 光变曲线] + [16×46 黑子参数] = 752` token，padding 到 1024 |
| 目标 | `[16,480,480]` → VAE → latent `[16,4,30,30]`（16 通道 / 4 帧 / 30×30，解码只还原 **13 帧**） |
| 数据 | `dataset_report_v2`：**186 训练 / 84 验证** 窗口，2256 唯一帧，2021-11 ~ 2024-12 |
| 训练 | 3 阶段共 **21000 步**（2000 + 15000 + 4000） |
| 最终权重 | `outputs/0004-Sunspot_STDiT3-XL-2/epoch799-global_step4000/ema.pt`（4.5 GB） |
| 核心结论 | **PSNR 20.12 dB，未超过 mean-image 基线的 21.20 dB**；但黑子**检出率** 47.4% vs 基线 17.2%，是唯一明确胜出的维度 |
| 根本限制 | **条件 token 没有位置编码**，模型对 752 维条件的**顺序完全不变换敏感**（fp32 置换后输出变化 2.3e-6 ≈ 0）。黑子参数只能当整体统计量用，**原理上无法**决定黑子位置 → 详见 **§3.6** |

---

## 1. 一句话结论

这个模型**学会了"哪里有黑子"，但没有学会"黑子长什么形状、在哪里"**。全域 PSNR
输了基线 1.08 dB，原因是归一化把黑子核压成了与盘外背景相同的常数，模型输出任何
接近均值的图像都能拿到高分；而在"是否产生黑子"这个二值判断上，模型 47.4% 的检出率
显著高于两个平凡基线（17.2% / 36.1%）。**继续堆训练步数无效**，瓶颈在数据归一化
与目标函数，不在优化。

更根本的单点原因是 **§3.6**：条件 token 没有位置身份。Fourier 编码器是逐标量的
无参数映射，STDiT3 的 cross-attention 对 key 序列也没有位置编码，所以
"第 3 帧第 1 群的经度 = 0.42" 和 "第 11 帧第 5 群的面积 = 0.42" 对网络是同一个
输入。**黑子的空间布局信息在进入网络前就已经被丢掉了**，这不是训练不足。

---

## 2. 训练过程（实际发生了什么）

### 2.1 三个阶段

| 阶段 | 起始权重 | 步数 | lr | 说明 |
|---|---|---|---|---|
| Stage 1 | Open-Sora STDiT3 官方权重 | 2000 | 5e-5 | 冻结骨干，只训 16 通道适配头 |
| Stage 2 | Stage 1 的 EMA | 15000 | 2e-5（warmup 500） | 全量微调 |
| Stage 3 | Stage 2 的 EMA | 500 + 3500 | 2e-5，cosine | 低学习率收敛 |

Stage 3 分两次跑：
- 第一次只跑了 **500 步**就中断，权重落在 `outputs/0002-*/epoch99-global_step500`
- 续训跑了 **3500 步**（2000→4000 中转了两次），权重落在 `outputs/0003-*` 和 `outputs/0004-*`

**目录编号不是阶段编号**，这是最容易踩的坑：

| 目录 | 实际内容 |
|---|---|
| `0000-*` | Stage 1（2000 步） |
| `0001-*` | Stage 2（15000 步） |
| `0002-*` | Stage 3 第一次尝试，只到 500 步 |
| `0003-*` | Stage 3 续训，500 → 2000 步 |
| `0004-*` | Stage 3 续训，2000 → 4000 步 ← **最终权重在这里** |

每个目录里：
- `epoch{N}-global_step{M}/` = 可恢复的完整 checkpoint（`model` + `optimizer` + `ema.pt` + `lr_scheduler`），**每个约 12 GB**
- `ema_history/ema_step{M}.pt` = 纯 EMA 权重快照（2.3 GB），用于评估曲线

### 2.2 loss 轨迹与"loss 为什么不动"

| 阶段 | 首 | 末 | Δ |
|---|---|---|---|
| Stage 1 | 2.160 | 1.650 | −0.510 |
| Stage 2 | 1.630 | 1.270 | −0.360 |
| Stage 3 | 1.240 | 1.239 | **−0.001** |

Stage 3 的 2000 步里 loss 完全平坦，这不是训练坏了，是**目标函数到顶了**：

- 目标是 flow-matching 的速度 MSE，标签是 `x0 − noise`（**注意符号，不是 `noise − x0`**）
- 完全不学习（预测 `v=0`）时 loss = **1.712**
- 模型做到 **1.242**，只**削减了 27.5% 的方差**
- 按噪声区间分解，理论上限是：t→0 时 40.7%，t→1 时 59.3%

| t 区间 | 模型 | 预测 v=0 | 削减比例 |
|---|---|---|---|
| [0.0, 0.2) | 1.394 | 1.714 | 18.6% |
| [0.2, 0.4) | 1.348 | 1.709 | 21.1% |
| [0.4, 0.6) | 1.254 | 1.711 | 26.7% |
| [0.6, 0.8) | 1.137 | 1.712 | 33.6% |
| [0.8, 1.0] | 1.078 | 1.715 | 37.2% |

**续训实验证伪了"LR 是瓶颈"这个假设**：续训时把 cosine 地平线从 2000 重锚到 4000，
LR 从地板 2e-13 跳回 1.04e-05（峰值的 52%），跑满 2000 步后 PSNR 只从 20.120 变成
20.125（+0.005 dB）。所以优化器已经无事可做。

---

## 3. 评估结果（全部为 cfg_scale = 1.0，84 个验证窗口）

### 3.1 主表：图像质量

| Run | PSNR↑ | SSIM↑ | MAE↓ | vs mean-img |
|---|---|---|---|---|
| Stage 1 (2k) | 9.99 | −0.0051 | 0.5267 | −11.21 |
| Stage 2 (2k) | 19.35 | 0.2900 | 0.1654 | −1.85 |
| Stage 2 (6k) | **20.18** | **0.2891** | 0.1592 | −1.01 |
| Stage 2 (10k) | 20.16 | 0.2826 | 0.1587 | −1.04 |
| Stage 2 (15k) | 20.15 | 0.2790 | 0.1595 | −1.05 |
| Stage 3 (0.5k) | 20.13 | 0.2777 | 0.1600 | −1.06 |
| Stage 3 (2k) | 20.12 | 0.2773 | 0.1603 | −1.08 |
| Stage 3 (3k) | 20.14 | 0.2778 | 0.1596 | −1.06 |
| Stage 3 (4k) | 20.12 | 0.2768 | 0.1601 | −1.07 |
| *mean image* | *21.20* | *0.3060* | *0.1412* | — |
| *temporal mean* | *30.39* | *0.7314* | *0.0322* | — |

最佳点出现在 **Stage 2 的 6000 步**（20.18 dB），之后全程在 20.12–20.18 之间抖动。

### 3.2 黑子形态表（这是模型唯一明确胜出的地方）

圆盘半径 **112 px**，所以距离列的参考尺度是 112。

| Run | 检出率↑ | 质心误差↓ | Hausdorff↓ | ASD↓ | spot_mae↓ |
|---|---|---|---|---|---|
| Stage 2 (2k) | **62.3%** | 64.0 | 133.2 | 70.5 | 0.697 |
| Stage 2 (6k) | 49.1% | 52.6 | 134.3 | 66.8 | 0.693 |
| Stage 2 (15k) | 48.0% | 54.4 | 135.7 | 67.1 | 0.693 |
| Stage 3 (4k) | 47.4% | 52.4 | 133.7 | 65.7 | 0.688 |
| *mean image* | *17.2%* | *44.8* | *130.4* | *66.0* | *0.843* |
| *temporal mean* | *36.1%* | *50.8* | *126.8* | *67.1* | *0.727* |

**怎么读这张表**：

1. **检出率是唯一有意义的胜利**：模型 47.4% vs temporal-mean 36.1% vs mean-image 17.2%。
   训练早期的 62.3% 更高但 PSNR 更差 —— 那是"到处乱放黑子"的假阳性。
2. **三个距离列基本等于随机**：Hausdorff 约 134 px，而圆盘半径才 112 px。
   这意味着"当模型决定放一个黑子时，它放的位置和大小基本是随机的"。
3. **spot_mae 模型更好（0.688 vs 0.843）**，但注意 3.3 节的警告。

### 3.3 三个必须知道的指标陷阱

**（a）`spot_iou` 恒为 0，对所有方法都没有区分度**

阈值是 −0.98，而数据集把黑子核**和盘外背景**钳到同一个下界。IoU > 0 需要几乎
精确命中饱和值。实测：模型 1.77e-06，mean_image 0.0，temporal_mean 0.0。
**不要再把这个 0 当作模型失败的证据**，它是归一化造成的指标失真。

**（b）spot-region PSNR 没有意义，不要加这个指标**

实测 GT 黑子掩膜内的像素分布：

```
mean = −0.993    std = 0.0047    min = −1.000    max = −0.980
```

标准差只有 **0.005** —— 黑子内部是一个近乎常数的斑块。任何"spot-region PSNR"
都只是在衡量"能否复现一个常数"，模型只要输出 −0.99 就满分。**这就是为什么最终
选择了几何指标（检出率/质心/HD/ASD）而不是灰度指标。**

**（c）不要让采样从 GT 的 latent 出发 —— 这是曾经真实发生的 bug**

`evaluation/collect_samples.py` 早期版本写的是：

```python
z = vae.encode(gt)              # ← 把答案的隐变量当扩散起点，等于泄题
samples = scheduler.sample(model, ..., z, ...)
```

正确写法（官方 `inference.py` 与 `evaluate_checkpoints.py` 都是这样）是纯噪声：

```python
z = vae.encode(gt)              # 只用来取形状
torch.manual_seed(0)
z = torch.randn_like(z)         # 纯噪声起点
```

这个泄漏让 20 个样本的 PSNR 虚高 **+2.95 dB**（20.64 → 17.69），
检出率虚高到 100%。**已修复**，修复后 20 样本均值 20.47 dB，
与全量 84 窗口的 20.12 dB 一致。

### 3.4 CFG 尺度：零成本 +2.27 dB

调度器默认 `cfg_scale=4.0`，但模型训练时 `class_dropout_prob` 只有 0.1 / 0.2。
指导过强会把采样推离数据均值。同一个 checkpoint（`ema_step8000`）实测：

| guidance | PSNR | MAE |
|---|---|---|
| 4.0 | 17.93 | 0.2210 |
| 2.5 | 19.50 | 0.1788 |
| 1.5 | 20.07 | 0.1630 |
| **1.0** | **20.20** | **0.1592** |

**所有报告数字必须用 cfg=1.0**。之前记录的 PSNR 13.3 dB / MAE 0.104 是 cfg=4.0
下的旧结果，**已作废**。

### 3.5 采样噪声：为什么可视化里的重建图"看起来都一样"

这是一个**真实存在过的图注幻觉**，也是本项目最重要的方法论教训之一。

**现象**：`fig_inference_grid` 里 20 个不同日期的重建图肉眼几乎无法区分，
而对应的原始日面图差异明显。

**根因（两个叠加）**

1. **代码 bug**：`collect_samples.py` 在**每个样本的循环体内**重置
   `torch.manual_seed(0)`，导致 20 个样本用的是**完全相同的初始噪声**。
2. **模型本身条件弱**：即使改变光变曲线，输出几乎不变。

**定量证据**（同一窗口，50 步采样，cfg=1.0，全部为 RMSE）

| 干预 | RMSE | 含义 |
|---|---|---|
| 换噪声种子（条件不变） | **0.1618** | 噪声主导输出 |
| 换光变曲线（种子不变） | **0.0241** | 条件影响只有噪声的 1/7 |
| 光变全部置零（种子不变） | **0.0024** | 条件基本被忽略 |
| 换窗口但种子相同 | **0.0074** | 所以图看起来一样 |
| （参照）GT 两窗口之间差异 | 0.0798 | — |

**结论**：这个模型实际上是一个**弱条件的随机生成器**——输出主要由噪声抽样
决定，光变条件只贡献了很小的偏移。这与它打不过 `mean_image` 是同一件事的
两种表现。

**PSNR 对种子极其敏感**（同一窗口 4 个种子）：

| 窗口 | seed0 | seed1 | seed2 | seed3 | 均值 | 标准差 | 极差 |
|---|---|---|---|---|---|---|---|
| 0 | 15.92 | 20.36 | 26.20 | 17.61 | 20.02 | 3.90 | **10.28** |
| 20 | 25.77 | 22.75 | 18.23 | 26.56 | 23.33 | 3.27 | 8.33 |
| 40 | 19.27 | 15.36 | 13.00 | 17.35 | 16.24 | 2.33 | 6.27 |
| 60 | 26.92 | 21.75 | 17.60 | 26.13 | 23.10 | 3.73 | 9.31 |

**单个种子的 PSNR 极差可达 10 dB**。因此：

- `evaluation/results/` 里的 9 组数字是**同一固定种子**下的**配对比较**，
  **checkpoint 之间的相对差异仍然有效**（每个 checkpoint 面对相同噪声）。
- 但**绝对 PSNR 有约 ±2 dB 的系统不确定度**。不要把 20.12 与 21.20 的
  1.08 dB 差距当成高精度结论；它确实存在（配对条件下稳定复现），
  但幅度在噪声量级内。
- 复现命令：`python evaluation/diag_seed_variance.py`（需要 GPU）。

**已做的修复**

- `collect_samples.py`：种子改为 `seed + 997*k + s`，即**每个窗口不同**，
  并对每个窗口**平均 4 次独立噪声抽样**（`--seed-avg 4`），
  使重建图成为"条件均值估计"而不是单次抽样。
- 图注已注明 "reconstruction = mean of 4 independent noise draws"。
- `evaluate_checkpoints.py` 保留固定种子（为了配对可比性），
  但**加了显式注释警告**，并推荐用 `diag_seed_variance.py` 量化不确定度。

### 3.6 根本原因：条件 token 没有位置身份（架构级缺陷）

**这是整个项目最重要的结论，比 3.3–3.5 都更根本。**

**现象**：黑子参数（每帧 46 个 token：`n_groups` + 15×`(lon, lat, A_spot_msh)`）
明明以 752 维条件向量送进了模型，但重建图里的黑子既不在指定经度、也不在指定
纬度，`spot_iou` 恒为 0。看起来"条件完全没用上"。

**决定性实验**（`evaluation/diag_condition_usage.py`，同一 latent、同一 timestep，
只改条件向量，测 `||v' - v|| / ||v||`）：

| 条件干预 | fp32 | bf16 | 含义 |
|---|---|---|---|
| 同一条件跑两遍 | **0** | **0** | 数值底 |
| **随机置换全部 752 维** | **2.3e-06** | 0.0343 | **等于零** |
| **对 752 维排序**（保值丢序） | **2.4e-06** | 0.0336 | **等于零** |
| 只置换 spot 部分 | — | 0.0338 | 等于零 |
| 帧顺序反转 | — | 0.0344 | 等于零 |
| 光变曲线置零 | 4.4e-04 | 0.0344 | 很弱 |
| **黑子块置零** | **0.0571** | 0.0704 | 真实效应 |
| 全部置零 | — | 0.0741 | — |
| 换一个窗口的条件 | — | 0.0473 | — |

**结论**：模型对条件 token 的顺序**完全不变换敏感**（fp32 下 2.3e-6 是纯浮点
噪声）。bf16 下看到的 0.034 全部是 bf16 归约顺序噪声，不是信息。

**机制**（代码位置）：

1. `origin_opensora/opensora/models/text_encoder/fourier.py`
   `FourierFeatureEmbedder.forward` 是**逐标量、无参数**的映射：
   `x -> [cos(x·f_1), sin(x·f_1), …, cos(x·f_127), sin(x·f_127)]`。
   它只编码**数值**，不含 token 下标。
2. `FourierFeatureEncoder.encode` 把结果 reshape 成 `[B, 752, 256]`，
   **没有任何位置编码相加**。
3. `STDiT3.encode_text` 用 `masked_select` 把有效 token 摊平成一条序列，
   `MultiHeadCrossAttention`（`xformers BlockDiagonalMask`）对 key 序列做
   注意力——**key 无位置编码**，输出是对 key 的置换不变求和。

因此 `"第 3 帧，第 1 群的经度" = 0.42` 与 `"第 11 帧，第 5 群的面积" = 0.42`
对网络来说是**同一个输入**。模型只看到"一个装有 272 个非零数字的袋子"
（752 维里 63.8% 是精确的 0 填充）。

**这意味着**：

- 黑子条件**只能**作为整体统计量（黑子总量/活动水平）被使用，
  **原理上不可能**知道"这个黑子在日面哪个位置"。所以 `spot_iou = 0`
  **不只是**阈值失真（3.3 节），更是**架构决定的信息丢失**。
- 增大模型、延长训练、调学习率**都无法修复**。这是信息论层面的丢失。
- 也解释了 3.5 节：条件敏感度（RMSE 0.024）只有噪声敏感度（0.162）的 1/7。

**公平的补充**：黑子块确实影响输出（置零 → 图像 RMSE 0.070），
所以不是"完全无视条件"。但：
- 这个影响是**整体强度**层面的，不是空间布局层面的；
- **0.070 只有模型总误差 0.287 的 1/4**。即使条件被 100% 正确利用，
  误差也只能从 0.287 降到 ~0.28，**PSNR 提升不会超过 1 dB**。

**真正的修复方向（需要改架构 + 重训，成本高）**

1. **给条件 token 加位置编码**（最小改动）：在 `FourierFeatureEncoder.encode`
   里加一个可学习的 `pos_embed[752, 256]`，让模型能区分 token 身份。
   ⚠️ 但这会让 `y_embedder` 输入分布变化，**必须从头重训**。
2. **改 2D 条件图**（最推荐）：把黑子参数光栅化成 `H×W` 的掩膜图
   （每帧一张，通道 = 本影/半影/面积），走 `x_embedder_cond` 的
   i2v/v2v 条件通路，而不是当成"文本"。这样空间位置天然对齐，
   且可以用 i2v 的 SDEdit 约束。`STDiT3` 已经有 `mask_index`/`cond` 通路，
   改动量中等。
3. **改成分割/回归任务**：既然输入已经是精确的黑子参数表，
   直接用 U-Net 从参数回归日面图，比扩散模型更合适，
   也更容易拿到 `spot_iou > 0`。
4. **先改数据归一化**（见 8.2 ①），否则即使条件修好了，
   黑子的动态范围仍然只有 0.02，指标依然测不出来。

**复现命令**（需要 GPU，约 3 分钟）：

```bash
cd Sunspots_Sora/sunspot-with-sora && source ../env.sh
python ../evaluation/diag_condition_usage.py \
    --ckpt ../outputs/0004-Sunspot_STDiT3-XL-2/epoch799-global_step4000/ema.pt \
    --steps 20
# 结果写 evaluation/data/condition_usage.json
```

---

## 4. 交付物清单

### 4.1 目录结构

```
Sunspots_Sora/
├── env.sh                       ★ 唯一路径源头，任何 shell 都要先 source
├── PROJECT_HANDOFF.md           ★ 本文档（权威，训练后）
├── HANDOFF.md                   ⚠ 训练前写的，环境细节有效，结论过期
├── PROJECT_STATUS.md            ⚠ 同上
├── evaluation/                  ★ 评估与图表（453 MB）
│   ├── README.md                评估管线说明
│   ├── common.py                统一作图风格 + 指标函数
│   ├── collect_samples.py       推理 20 个窗口并缓存 npz
│   ├── fig_inference_grid.py    四列 20 样本图 ← 用户指定要的那张
│   ├── fig_training_curves.py   loss + PSNR 趋势
│   ├── fig_analysis.py          热力图 / 残差 / 径向 / 分布 / CFG 消融
│   ├── make_tables.py           5 张表（md + csv + tex）
│   ├── run_evaluations.sh       9 个规范评估点
│   ├── make_all.sh              一键跑完整管线
│   ├── results/  (55 MB)        9 个评估点的 metrics.json
│   ├── data/     (128 MB)       20 个样本缓存 sample_NN.npz
│   ├── figures/  (8 MB)         5 组图 × (png + pdf)
│   └── tables/   (44 KB)        5 张表 × (md + csv + tex)
├── sunspot-with-sora/           训练代码（6.8 MB，不含权重）
│   ├── run_stage.sh             ★ 启动某一阶段训练
│   ├── eval_stage.sh            快速评估最新实验目录
│   ├── Fine_tune/
│   │   ├── configs/train/       ★ fine_tune_stage{1,2,3}.py + evaluate{,_cfg}.py
│   │   ├── eval/                ★ evaluate_checkpoints.py（含新增的形态指标）
│   │   ├── inference/           inference.py（官方推理脚本）
│   │   └── datasets/ vae/ utils/
│   ├── origin_opensora/         Open-Sora 主体（3.9 MB）
│   │   └── opensora/            models/ datasets/ schedulers/ scripts/train.py
│   └── colossalai_stub/         单卡 colossalai 替身（180 KB）
├── sunspot-with-sora-reproduce/
│   └── dataset_report_v2/       ★ 数据集（491 MB）
├── outputs/                     ★ 权重（161 GB，只搬最终那个）
├── models/                      官方预训练权重（4.6 GB）
├── spot_params/                 黑子参数 CSV（4 MB）
└── logs/                        训练日志（2.4 MB，含完整 loss 轨迹）
```

### 4.2 转移包（已完成，共 7.3 GB / 7 个包）

打包目录：**`/root/autodl-tmp/Prog/transfer_packages/`**（与 `Sunspots_Sora/` 同级）
打包脚本：`/root/autodl-tmp/Prog/transfer_packages/make_transfer_packages.sh`
说明文档：`/root/autodl-tmp/Prog/transfer_packages/README_TRANSFER.md`
校验和：`/root/autodl-tmp/Prog/transfer_packages/SHA256SUMS`

| 包 | 体积 | 内容 | 必需性 |
|---|---|---|---|
| `01_code_and_docs.tar.zst` | 46 MB | 三份交接文档、`env.sh`、全部源码、`spot_params/`、`logs/`、评估脚本 | **必需** |
| `02_evaluation_results.tar.zst` | 270 MB | `evaluation/{figures,tables,results,data}` + `eval_results/` | **必需** |
| `03_weights_final.tar.zst` | 2.2 GB | `ema.pt`（4.5 GB 解压后）+ `running_states.json` + `sampler` | **必需**（推理） |
| `04_vae_v1.3.tar.zst` | 393 MB | OpenSora-VAE-v1.3（16 通道） | **必需**（推理） |
| `05_dataset_v2.tar.zst` | 283 MB | 186 训练 / 84 验证窗口 + 光变曲线 | **必需**（评估/重训） |
| `06_base_stdit3_OPTIONAL.tar.zst` | 4.2 GB | 预训练 STDiT3 底座 | 仅重训需要 |
| `07_reproduce_scripts.tar.zst` | 204 KB | 原始数据集构建脚本 + 原仓库 README/requirements | 建议保留 |

**已验证**（不是"应该没问题"）：
- `03` 完整解压 → `torch.load` 成功：**977 keys / 1.2038 B 参数**，
  `x_embedder.proj.weight` 为 `(1152, 16, 1, 2, 2)`（16 通道适配头确实在），
  `y_embedder.y_embedding` 缓冲区存在。
- `05` 窗口数核对：**186 训练 / 84 验证**，与训练时一致。
- `02` 确认**不含** `final_seed0_buggy/`（buggy 缓存）也不含 `__pycache__`。
- 全部 7 个包 `tar -tf` 均能完整读取（669 / 487 / 5 / 4 / 5679 / 1 / 90 条目）。

**有意不打包**：

| 未打包 | 体积 | 原因 |
|---|---|---|
| `outputs/` 中间 checkpoint | **161 GB** | 20+ 个中间权重；仅保留最终 `ema.pt`（已入 `03`）。其余可由 `06`+训练复现 |
| `evaluation/data/samples/final_seed0_buggy/` | 131 MB | §3.5 那个 bug 的备份。**留着会让接收方误以为是有效结果** |
| `wandb/` | 51 MB | offline 本地日志，无信息价值 |
| `sunspot-with-sora-reproduce/data_report_v2/` | 409 MB | 原始下载批次缓存，与 `dataset_report_v2` 冗余 |
| `__pycache__` / `*.egg-info` / `colossalai_stub/build` | — | 构建产物 |
| `outputs/*/epoch*/optimizer/` | 4.5 GB × N | 仅续训需要 |

> ⚠️ **纠正一个旧说法**：本节早期版本写"saved-model/ 是旧的，被 models/ 取代"。
> **这是错的**——`models/OpenSora-VAE-v1.3` 是一个**符号链接**，
> 指向 `../saved-model/OpenSora-VAE-v1.3`，两者是**同一份文件**。
> 转移包里直接打包实体目录 `saved-model/`（避免符号链接在 Windows 上解压失败）。

如果只想要**结论和图表**，`02` 一个包就够（270 MB，含所有 png/pdf/表格）。


---

## 5. 工程文件说明（那些非直觉的地方）

### 5.1 `env.sh` —— 唯一路径源头

```bash
source /root/autodl-tmp/Prog/Sunspots_Sora/env.sh
```

它导出 `SUNSPOT_ROOT` / `SUNSPOT_DATA_ROOT` / `SUNSPOT_SPOT_CSV` /
`SUNSPOT_STDIT_CKPT` / `SUNSPOT_VAE_CKPT` / `SUNSPOT_CKPT_ROOT` /
`SUNSPOT_STAGE1_CKPT` / `SUNSPOT_STAGE2_CKPT`，以及缓存目录
（`HF_HOME`、`PIP_CACHE_DIR`、`TORCH_HOME`）和 `WANDB_MODE=offline`。

**换机器只改这一个文件。** 所有脚本都从环境变量读路径，没有硬编码。

### 5.2 `colossalai_stub/` —— 为什么不用官方 colossalai

用户明确要求**不要装官方 colossalai**。`colossalai_stub/` 是一个单卡替身，
提供 `colossalai.launch`、`booster.boost()`、`DistCoordinator`、`HybridAdam`、
`CosineAnnealingWarmupLR` 等训练脚本需要的 API，但内部直接调 PyTorch。

已修复的三个坑（都在这个目录里）：
1. `dist_coordinator.is_master` 原本是 `@property`，调用时报
   `TypeError: 'bool' object is not callable` → 改成方法
2. `HybridAdam` 缺 `get_working_to_master_map()` → 加了一个返回 `{id(p): p}` 的
   恒等映射（`update_ema` 需要）
3. `model_sharding` 会把参数压平成 1-D，导致 EMA 与实时参数形状不匹配
   （294912 vs 256）→ `world_size == 1` 时直接 return

### 5.3 `origin_opensora/` 里改过的地方

**`opensora/utils/ckpt_utils.py`** —— 三处修复：
1. `adapt_16ch_vae(state_dict)` 加了守卫：如果 `x_embedder.proj.weight` 不存在
   或 `shape[1] != 4`，原样返回
2. **`load_checkpoint` / `load_checkpoint_exclude_layers` 现在对 `.safetensors`
   也应用 `adapt_16ch`**（原来只对 `.pt` 生效）
3. `model_sharding`：`world_size == 1` 时 no-op

第 2 条是个隐蔽 bug：如果不修，16 通道适配头会被**静默丢弃并随机初始化**，
Stage 1 的 loss 下降幅度会从 −0.474 掉到 −0.042。诊断脚本：
`scripts_local/diagnose_adapt_16ch.py`、`compare_adapt_16ch.py`。

**`opensora/models/text_encoder/fourier.py`** —— `null()` 方法的 2-D 分支返回
`self.y_embedder.y_embedding`（而不是全零），因为训练时 `CaptionEmbedder.token_drop`
正是用这个 buffer 替换 caption 的。返回零会让 CFG 的有条件/无条件分支看到不同输入。

### 5.4 训练配置的关键参数

`Fine_tune/configs/train/fine_tune_stage3.py` 里几个**必须保持**的值：

```python
text_encoder = dict(
    type="fourier",
    mapping_size=256,        # ← 必须与 stage1/2 一致！
    model_max_length=1024,   # >= 16*(1+46) = 752
)
batch_size = 32              # 186 seq / 32 = 5 steps/epoch
use_cosine_scheduler = True  # 必须配 max_steps，否则地平线算错
```

**`mapping_size` 是个陷阱**：它决定 `y_embedder` 的输入维度。如果 Stage 3 写成
1024 而 Stage 2 是 256，继承下来的 `y_embedder` 会因为形状不匹配被丢弃并随机
初始化，条件编码器等于从头训。这个错误曾经真实发生并修复。

### 5.5 续训机制（`--load`）

```bash
./run_stage.sh 3 --max-steps 4000 \
    --load "$SUNSPOT_CKPT_ROOT/0004-Sunspot_STDiT3-XL-2/epoch799-global_step2000"
```

`train.py` 里有一段专门处理 cosine 地平线：

```python
if max_steps > 0 and use_cosine_scheduler and lr_scheduler is not None:
    ... candidate.total_steps = max_steps   # 重锚
```

日志会打印 `Re-pinning cosine horizon: total_steps 2000 -> 4000`。
**没有这段，续训时 LR 会一直停在上一次运行的终点（2e-13，等于冻结）**，
看起来就像"训练不收敛"。

### 5.6 启动必须 detach

```bash
setsid nohup ./run_stage.sh 3 ... > /root/autodl-tmp/stage3.log 2>&1 &
```

`run_stage.sh` 里已经 `trap '' HUP` 且用直接重定向（不用 `| tee`）。
**历史事故**：早期用 `| tee` 管道，终端清理时 SIGHUP 把训练杀在第 33 步。

---

## 6. 如何复现

### 6.1 完整复现（需要 GPU，约 26 小时）

```bash
source /root/autodl-tmp/Prog/Sunspots_Sora/env.sh
cd sunspot-with-sora

./run_stage.sh 1                      # 2000 步，约 1 小时
SUNSPOT_STAGE1_CKPT=<stage1>/ema.pt ./run_stage.sh 2     # 15000 步，约 8.3 小时
SUNSPOT_STAGE2_CKPT=<stage2>/ema.pt ./run_stage.sh 3 --max-steps 4000   # 约 14 小时
```
全部加 `setsid nohup ... &` 并重定向到日志。

### 6.1b 实测吞吐与重训工期预算（给下一个要改架构的人）

**从日志与 checkpoint 时间戳反推的真实数字**（A800-80GB，bf16，单卡）：

| 阶段 | 日志 | `batch_size` | 实测 | 步数 | 墙钟 |
|---|---|---|---|---|---|
| Stage 1 | `logs/stage1_20261118_075051.log` | **4** | **1.84 s/it** | 2 000 | **63 min** |
| Stage 2 | `logs/stage2_20261118_090347.log` | **4** | **2.15 s/it** | 15 000 | **8 h 35 min** |
| Stage 3 | `logs/stage3_20261119_075152.log` | **32** | **12.58 s/it** | 4 500 | **16 h 15 min** |
| 合计 | | | | 21 500 | **≈ 26 h** |

> ⚠️ **stage1/2 与 stage3 差 6 倍，不是配置写错**：`fine_tune_stage1/2.py` 里是
> `batch_size = 4`，`fine_tune_stage3.py` 里是 `batch_size = 32`。
> 按**样本**算反而 stage3 更省：0.54 s/样本（bs=4）vs **0.39 s/样本**（bs=32）。
> 以后估时间**一律按 s/样本**：**≈ 0.39 s/样本 @ bs=32**。

**改架构后重训的时间预算**

| 方案 | 步数 @ bs=32 | GPU 时间 |
|---|---|---|
| 冒烟验证（只验证 `spot_iou` 能否 > 0） | 1 000 | **3.5 h** |
| 论文级（≈ 当前配方总样本量 212k） | 6 625 | **23 h** |
| 完整三阶段同配方 | 21 500 等效 | **≈ 26 h** |

**工程改动量**（不含 GPU 时间）：

| 任务 | 估时 |
|---|---|
| CSV → 240×240 掩膜（纯几何，无需 4096 原始数据） | 2–4 h |
| 接入 `STDiT3` 的 `x_embedder_cond` 通路（零初始化，起步即恒等） | 3–6 h |
| 同步改 `evaluate_checkpoints.py` / `inference.py` / `collect_samples.py` | 2–3 h |
| 盘外背景与黑子核同值的问题（`datasets/utils.py`） | 1 h |
| **调试（永远会被低估）** | **4–8 h** |

**结论：② 从零做到有可信结果 ≈ 3–4 天日历时间（其中 GPU 约 15–30 h）。**
如果只做冒烟验证判断"这条路通不通"，**1 天工程 + 3.5 h GPU** 就够。

### 6.2 只重建图表（不需要 GPU，需要已有样本缓存）

```bash
cd evaluation
./make_all.sh        # 会自动跳过已存在的评估
```

单独重建某一个：
```bash
python fig_inference_grid.py --tag final --per-figure 10
python fig_training_curves.py
python fig_analysis.py --tag final
python make_tables.py --tag final
```

### 6.3 重新跑评估（需要 GPU，每个 checkpoint 约 2.5 分钟）

```bash
cd evaluation
./run_evaluations.sh --force
```

---

## 7. 环境（换机器需要重建）

| 组件 | 版本 | 备注 |
|---|---|---|
| Python | 3.10.22 | conda env 名 `sunspot` |
| torch / torchvision | 2.2.2+cu121 / 0.17.2+cu121 | **不要升级**（用户明确要求） |
| colossalai | 0.4.1+stub | 仓库内替身，**不是官方版** |
| flash_attn | 0.0.0.stub | 占位桩，从 `colossalai_stub/flash_attn` 拷进 site-packages |
| xformers | 0.0.25.post1 | `opensora/models/layers/blocks.py` 硬依赖 |
| numpy | 1.26.4 | 必须 pin，2.x 会破坏依赖 |
| diffusers | 0.29.0 | |
| transformers | 4.40.2 | |
| mmengine | 0.10.7 | |
| 其他 | timm, seaborn 0.13.2, tensorboard 2.21.0, rotary_embedding_torch 0.5.3, av, ftfy, scikit-image, scipy | |

硬件：**A800-80GB**（sm_80）。训练峰值显存 24.3 GB，12.4–13.7 s/it（batch 32）。

网络注意事项：
- `huggingface.co` 不可达 → 用 `HF_ENDPOINT=https://hf-mirror.com`（已在 env.sh）
- `github.com` 不可达 → flash_attn 只能用桩

---

## 8. 已知问题与建议的下一步

### 8.1 不要做的事

- ❌ **不要再加训练步数**。已经证明：LR 从 2e-13 恢复到峰值 52% 跑 2000 步，
  PSNR 只 +0.005 dB。loss 已贴在目标函数上限。
- ❌ **不要用 spot_iou 或 spot-region PSNR 作为主指标**（见 3.3 节）。
- ❌ **不要用 `cfg_scale=4.0`**，会白白损失 2.27 dB。
- ❌ **不要在采样时从 `vae.encode(gt)` 出发**，那是数据泄漏。

### 8.2 真正有效的方向（按性价比排序）

**① ~~改数据归一化~~ —— ❌ 已实测推翻，不要做**

旧版本这里写的是"归一化把黑子核与盘外背景钳到同一个下界 −0.98，黑子动态范围
只剩 0.02"。**实测证明这个结论是错的**，必须纠正，否则接手的人会浪费一次完整的
数据集重建 + 重训。

实测（`SunObservationDataset` 输出的归一化张量，`transform_name="center"`）：

| 区域 | 归一化值 |
|---|---|
| 盘外背景 | **−1.0000**（精确常数） |
| 光球（安静区中位数） | **−0.3353** |
| 黑子核 | **−0.9961** |
| **黑子 vs 光球对比度** | **0.6608**（不是 0.02！） |

数据源是 **8-bit PNG（480×480）**，但完全够用：黑子核灰度 0–3，光球中位数 85，
分离度充足（189 个灰度级，spread 85 级）。**不需要重新下载 FITS，不需要重建数据集。**

"动态范围 0.02" 的来源搞错了：那是 `spot_masks()` **以 −0.98 为阈值**筛出的
像素子集，再统计该子集的 std —— 选择本身就把范围截成了 [−1.000, −0.980]，
std 必然只有 0.005。**这是循环论证，不是数据缺陷。**

**唯一真实且廉价的问题是**：盘外背景（−1.0000）与黑子核（−0.9961）几乎同值。
模型必须在 latent 里学到"暗 = 盘内黑子，暗 = 盘外太空"。修法很便宜（**不需要
重建数据集**）：把盘外背景填成一个不与黑子冲突的值（如 0.0），或按圆盘外接框
裁切。改动在 `datasets/utils.py::get_transforms_video`，约 1 小时。

**①' 真正要做的是：把黑子条件变成 2D 掩膜图（见 3.6 节方案 2）**

黑子参数 CSV（`lon/lat/A_spot_msh`）**已经足够**光栅化成 240×240 掩膜，
**不需要本地 4096 原始数据**（那份数据在用户 Windows 机器上，未随仓库迁移）。
纯几何绘制，秒级完成。

**② 加强条件信号**

现在 16 个标量光变曲线 + 46 token/帧黑子参数，要预测 30×30×4 的 latent。
信息量偏少。可以考虑：
- 引入磁流图或黑子位置先验
- 把黑子参数从 46 token 扩到更细的粒度
- 多尺度条件（全局 + 局部）

> ⚠️ **但先看 3.6 节**：多加 token **不会有帮助**，因为条件 token 没有位置
> 编码，模型对它们的顺序完全不敏感。不修 3.6 的架构缺陷，"加强条件信号"
> 只是往袋子里多扔几个数字。

**③ 换评价范式**

如果目标是"黑子形态"，应该把任务重新定义成**分割**而不是**重建**：
预测黑子掩膜，用 Dice / IoU 评价（在改进归一化后 IoU 才有意义）。
现在的几何指标（检出率 47.4%）已经暗示这条路可行。

### 8.3 当前代码的已知小问题

1. `evaluation/data/samples/final_first20/` 和 `final_leaked/` 是**历史遗留的
   错误缓存**（前者是前 20 个窗口不具代表性，后者是数据泄漏版本）。
   两者**已删除**。当前有效的是 `final/`。
2. `fig_analysis.py` 的 per-frame PSNR 热力图与残差图用的是 `final/` 缓存，
   已随采样修复而更新。
3. `evaluation/results/` 里 9 个评估点**全部已用新指标重算**（含形态指标），
   时间戳 2026-11-19 18:xx。
4. `wandb/` 目录是 offline 模式的本地日志，可以删。
5. `__pycache__/` 可以删。
6. `evaluation/data/samples/final_seed0_buggy/`（131 MB）是 3.5 节那个
   "所有窗口共用同一噪声" bug 的备份缓存，**仅用于对照**，迁移前可删。

### 8.4 关于"以前的重建图能看出黑子"这件事

如果接手的人（或用户）记得**曾经有一版推理结果能清楚重建黑子**，那是
`evaluation/data/samples/final_leaked/`，也就是**数据泄漏版本**，
**已删除**。它"看起来对"的原因只有一个：

```python
z = vae.encode(gt)      # 把真值的隐变量当作扩散起点
samples = scheduler.sample(model, ..., z, ...)   # 于是输出约等于真值
```

不是模型学会了，而是**我们给了它答案**。量化证据：

| 版本 | 采样起点 | PSNR | 黑子检出率 | 状态 |
|---|---|---|---|---|
| `final_leaked` | `vae.encode(gt)` | 20.64 | **100%** | 已删除（假） |
| `final_first20` | `randn_like` | 17.69 | 47% | 已删除（前 20 窗口不代表） |
| `final_seed0_buggy` | `randn_like`，但 20 窗口同种子 | 20.47 | 47% | 仅备份 |
| **`final`（当前）** | `randn_like`，每窗口不同种子 ×4 平均 | **21.12** | 47% | **有效** |

另外 `sunspot-with-sora/assets/synthetic_result.jpg` 是**原论文/原仓库作者的
示意图**，**不是**本项目的复现结果，不要拿它当本仓库的输出。

---

## 9. 一句话给下一个 AI

> 这个项目已经把能训的都训完了。**不要再调学习率、不要再加步数、不要换优化器**，
> 那些都试过了，无效。如果要让指标变好，只能动数据归一化（让黑子不再是常数）或
> 重新定义任务（改成分割）。如果你只是想理解或展示结果，
> `evaluation/` 目录里有全部 5 组图和 5 张表，`PROJECT_HANDOFF.md` 第 3 节有全部数字。
